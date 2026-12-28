"""Motor walk-forward causal.

En cada decisión la estrategia recibe solo las filas con inicio estrictamente
anterior a ``decision_ts - info_lag_hours`` (``visible_history``) y el estado
real de la batería. El motor ejecuta la decisión en ``BatteryBESS`` y sigue; el
precio realizado de lo ejecutado se usa después, en ``backtest.settlement``.

Cadencias
---------
* ``day``: decide a las 00:00 locales de ``d`` (a la 01:00 si no existen),
  planifica ``[d, d+1]`` y ejecuta los 92, 96 o 100 cuartos de ``d``.
* ``interval``: decide al inicio de cada intervalo y ejecuta solo ese.
* ``receding``: igual, pero planifica desde ese intervalo hasta el fin de ``d+1``.
* ``receding_hour``: lo mismo al inicio de cada hora, y ejecuta la hora completa.

El horizonte se corta al final de la evaluación, igual que en
``solve_rolling_oracle``: con frontera terminal fija, el SoC termina donde
comenzó y todas las corridas por MILP comparten exactamente las mismas
fronteras.
"""

from __future__ import annotations

import copy
import datetime as dt
from dataclasses import dataclass
from typing import Any, Dict, Final, Iterator, List, Literal, Protocol, Tuple

import numpy as np
import pandas as pd

from data.schema import HOUR, TZ_LOCAL, Freq, freq_step, local_day_start_utc, validate_canonical_df
from physics.battery import BatteryBESS

Cadence = Literal["day", "interval", "receding", "receding_hour"]
ONE_DAY: Final[dt.timedelta] = dt.timedelta(days=1)
PLAN_TOL_MW: Final[float] = 1e-6  # holgura del solver; más que esto es un plan infactible


class PlanExecutionError(RuntimeError):
    """La batería no pudo ejecutar un plan que se declaró exacto."""


@dataclass(frozen=True)
class DecisionWindow:
    """Un instante de decisión y los intervalos que abarca.

    Attributes:
        day: Día local al que pertenece la decisión.
        decision_ts: Instante de decisión (UTC).
        target: Inicio de cada intervalo del horizonte (UTC).
        n_execute: Primeros intervalos del horizonte que se ejecutan.
    """

    day: dt.date
    decision_ts: pd.Timestamp
    target: pd.DatetimeIndex
    n_execute: int


@dataclass(frozen=True)
class SystemState:
    """Estado real al decidir.

    Attributes:
        soc_mwh: SoC heredado de lo ya ejecutado.
        net_power_mw: Última potencia neta aplicada.
        memory: Lo que la estrategia devolvió en su decisión anterior.
    """

    soc_mwh: float
    net_power_mw: float
    memory: Any = None


@dataclass(frozen=True)
class Decision:
    """Potencias pedidas para los intervalos a ejecutar.

    Attributes:
        charge_mw: Carga AC pedida.
        discharge_mw: Descarga AC pedida.
        signal_usd_mwh: Precio pronosticado (u observado) que motivó cada paso.
        exact: True si el plan ya es factible y debe ejecutarse tal cual; False
            si es un pedido a potencia nominal que la batería recorta.
        memory: Estado propio que la estrategia quiere recibir en la próxima
            decisión. Las estrategias no guardan estado entre corridas.
    """

    charge_mw: np.ndarray
    discharge_mw: np.ndarray
    signal_usd_mwh: np.ndarray
    exact: bool
    memory: Any = None


class DispatchPolicy(Protocol):
    """Estrategia de despacho."""

    @property
    def cadence(self) -> Cadence: ...

    def decide(self, window: DecisionWindow, history_df: pd.DataFrame, state: SystemState) -> Decision:
        """Decide con la historia visible en ``window.decision_ts`` y el estado real."""
        ...


# ---------------------------------------------------------------------------
# Información y calendario
# ---------------------------------------------------------------------------
def infer_freq(prices: pd.DataFrame) -> Freq:
    """Resolución de una serie canónica."""
    return "15min" if len(prices) > 1 and prices.index[1] - prices.index[0] == freq_step("15min") else "1h"


def visible_history(prices: pd.DataFrame, decision_ts: pd.Timestamp, info_lag_hours: int) -> pd.DataFrame:
    """Filas con inicio estrictamente anterior a ``decision_ts - info_lag_hours``."""
    cutoff = decision_ts - pd.Timedelta(hours=info_lag_hours)
    return prices.iloc[: int(prices.index.searchsorted(cutoff, side="left"))]


def evaluation_slice(prices: pd.DataFrame, start_eval: dt.date, end_eval: dt.date) -> pd.DataFrame:
    """Filas de los días locales ``[start_eval, end_eval]``.

    Raises:
        ValueError: Rango invertido o que la serie no cubre completo.
    """
    start, stop = local_day_start_utc(start_eval), local_day_start_utc(end_eval + ONE_DAY)
    step = freq_step(infer_freq(prices))
    if start >= stop or prices.index[0] > start or prices.index[-1] < stop - step:
        available = prices.index[[0, -1]].tz_convert(TZ_LOCAL).strftime("%Y-%m-%d %H:%M")
        raise ValueError(
            f"La serie no cubre completos los días {start_eval} a {end_eval} "
            f"(disponible: {available[0]} a {available[1]})."
        )
    begin, end = (int(prices.index.searchsorted(instant)) for instant in (start, stop))
    return prices.iloc[begin:end]


def decision_windows(
    prices: pd.DataFrame, start_eval: dt.date, end_eval: dt.date, cadence: Cadence
) -> Iterator[DecisionWindow]:
    """Decisiones del rango, en orden. Los límites salen del calendario local, no de contar 96 filas."""
    index = pd.DatetimeIndex(evaluation_slice(prices, start_eval, end_eval).index)
    for offset in range((end_eval - start_eval).days + 1):
        day = start_eval + offset * ONE_DAY
        begin, end, horizon = (
            int(index.searchsorted(local_day_start_utc(day + ahead * ONE_DAY))) for ahead in (0, 1, 2)
        )
        if cadence == "day":
            yield DecisionWindow(day, index[begin], index[begin:horizon], end - begin)
            continue
        size = int(HOUR / (index[1] - index[0])) if cadence == "receding_hour" else 1
        for position in range(begin, end, size):
            stop = position + 1 if cadence == "interval" else horizon
            yield DecisionWindow(day, index[position], index[position:stop], size)


# ---------------------------------------------------------------------------
# Ejecución
# ---------------------------------------------------------------------------
def execute_powers(
    battery: BatteryBESS, charge_mw: np.ndarray, discharge_mw: np.ndarray, dt_h: float, exact: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aplica potencias pedidas a la batería, que las recorta a lo físicamente posible.

    Returns:
        Carga aplicada, descarga aplicada y SoC al final de cada paso.

    Raises:
        PlanExecutionError: Con ``exact``, algún recorte supera ``PLAN_TOL_MW``.
    """
    steps = [
        battery.step(float(charge), float(discharge), dt_h, mode="clip")
        for charge, discharge in zip(charge_mw, discharge_mw)
    ]
    applied_charge = np.array([step.charge_mw for step in steps])
    applied_discharge = np.array([step.discharge_mw for step in steps])
    if exact:
        gap = np.abs((applied_discharge - applied_charge) - (discharge_mw - charge_mw))
        if gap.max() > PLAN_TOL_MW:
            raise PlanExecutionError(
                f"El plan excede los límites físicos en {gap.max():.3g} MW (paso {int(gap.argmax())})."
            )
    return applied_charge, applied_discharge, np.array([step.soc_next_mwh for step in steps])


def run_walk_forward(
    prices: pd.DataFrame,
    policy: DispatchPolicy,
    battery: BatteryBESS,
    start_eval: dt.date,
    end_eval: dt.date,
    *,
    info_lag_hours: int = 0,
) -> pd.DataFrame:
    """Recorre ``[start_eval, end_eval]`` decidiendo y ejecutando sin mirar el futuro.

    Args:
        prices: Serie canónica (15 min o 1 h) con la historia previa y el rango
            de evaluación.
        policy: Estrategia.
        battery: Parámetros y SoC inicial; no se modifica.
        start_eval: Primer día local evaluado.
        end_eval: Último día local evaluado (inclusive).
        info_lag_hours: Desfase entre la operación y la publicación del precio.

    Returns:
        Una fila por intervalo (UTC): ``timestamp_local``, ``forecast_usd_mwh``,
        ``charge_mw``, ``discharge_mw``, ``soc_start_mwh`` y ``soc_end_mwh``. El
        SoC es continuo en todo el rango. No contiene precios realizados.

    Raises:
        ValueError: Rango no cubierto, desfase negativo o decisión de otro largo.
        InsufficientHistoryError: Falta historia para alguna decisión.
    """
    if info_lag_hours < 0:
        raise ValueError("info_lag_hours debe ser >= 0.")
    freq = infer_freq(prices)
    validate_canonical_df(prices, expected_freq=freq)
    dt_h = float(freq_step(freq) / HOUR)
    evaluated = evaluation_slice(prices, start_eval, end_eval)
    simulator = copy.deepcopy(battery)
    initial_soc = simulator.soc_mwh
    parts: Dict[str, List[np.ndarray]] = {name: [] for name in ("forecast", "charge", "discharge", "soc")}
    memory: Any = None
    for window in decision_windows(prices, start_eval, end_eval, policy.cadence):
        decision = policy.decide(
            window,
            visible_history(prices, window.decision_ts, info_lag_hours),
            SystemState(simulator.soc_mwh, simulator.last_net_power_mw, memory),
        )
        memory = decision.memory
        requested = (decision.charge_mw, decision.discharge_mw, decision.signal_usd_mwh)
        if {len(values) for values in requested} != {window.n_execute}:
            raise ValueError(f"La decisión del {window.day} no trae exactamente {window.n_execute} intervalos.")
        charge, discharge, soc = execute_powers(
            simulator, decision.charge_mw, decision.discharge_mw, dt_h, decision.exact
        )
        for name, values in zip(parts, (decision.signal_usd_mwh, charge, discharge, soc)):
            parts[name].append(values)
    soc_end = np.concatenate(parts["soc"])
    return pd.DataFrame(
        {
            "timestamp_local": evaluated["timestamp_local"],
            "forecast_usd_mwh": np.concatenate(parts["forecast"]),
            "charge_mw": np.concatenate(parts["charge"]),
            "discharge_mw": np.concatenate(parts["discharge"]),
            "soc_start_mwh": np.concatenate(([initial_soc], soc_end[:-1])),
            "soc_end_mwh": soc_end,
        },
        index=evaluated.index,
    )
