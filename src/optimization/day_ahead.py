"""Planificador day-ahead: el MILP de la Fase 3 alimentado con precios pronosticados.

Reutiliza sin cambios la formulación, la auditoría numérica y los backends de
``oracle_milp``. Lo único que cambia es el precio que ve el optimizador: aquí es
un pronóstico, por lo que el plan sí es implementable.

Con escenarios, el plan sigue siendo uno solo (*here-and-now*) y ``RiskAversion`` dice cuánto pesa la cola de
pérdidas. El riesgo se mide sobre los pasos que se ejecutan: el resto del horizonte entra con su precio medio,
porque se vuelve a decidir en la ventana siguiente.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Final, Optional

import numpy as np
import pandas as pd

from data.schema import assemble_canonical_df
from optimization.degradation import DegradationConfig
from optimization.oracle_milp import (
    ENERGY_TOL_MWH,
    OracleOptions,
    _make_context,
    _solve_audited,
    _window_problem,
)
from physics.battery import BatteryBESS

FORECAST_NODE: Final[str] = "PRONOSTICO"
MEAN_TOL_USD_MWH: Final[float] = 1e-6
ROLLING_OPTIONS: Final[OracleOptions] = OracleOptions(terminal_mode="fixed", backend="highspy")


@dataclass(frozen=True)
class RiskAversion:
    """Peso de la cola de pérdidas en el objetivo ``(1 - weight) E + weight CVaR``.

    Attributes:
        weight: 0 = neutral al riesgo (solo importa el precio medio); 1 = solo el CVaR.
        level: Nivel del CVaR: 0.90 es la utilidad media del peor 10 % de los escenarios.
    """

    weight: float = 0.0
    level: float = 0.90

    def __post_init__(self) -> None:
        if not (0.0 <= self.weight <= 1.0 and 0.0 < self.level < 1.0):
            raise ValueError("Se requiere 0 <= weight <= 1 y 0 < level < 1.")


@dataclass(frozen=True)
class DayAheadPlan:
    """Primeros pasos de una ventana resuelta.

    Attributes:
        charge_mw: Carga AC de los pasos a ejecutar.
        discharge_mw: Descarga AC de los pasos a ejecutar.
        segments_mwh: Energía por tramo de profundidad al terminar esos pasos;
            es el estado que hereda la ventana siguiente.
    """

    charge_mw: np.ndarray
    discharge_mw: np.ndarray
    segments_mwh: np.ndarray


def _deviations(scenarios: np.ndarray, price: np.ndarray, n_execute: int) -> np.ndarray:
    """Desvío de cada escenario respecto del precio medio; cero en los pasos que no se ejecutan."""
    if scenarios.ndim != 2 or scenarios.shape[1] != n_execute:
        raise ValueError(f"Los escenarios deben tener {n_execute} pasos (forma recibida: {scenarios.shape}).")
    if np.abs(scenarios.mean(axis=0) - price[:n_execute]).max() > MEAN_TOL_USD_MWH:
        raise ValueError("La media de los escenarios no coincide con el precio que ve el optimizador.")
    deviations = np.zeros((len(scenarios), price.size))
    deviations[:, :n_execute] = scenarios - scenarios.mean(axis=0)
    return deviations


class DayAheadPlanner:
    """Resuelve una ventana a la vez y traspasa el estado, igual que ``solve_rolling_oracle``.

    Args:
        battery: Aporta parámetros y el SoC terminal de cada ventana (su SoC
            actual). Se copia: el planificador nunca la modifica.
        degradation: Costo de desgaste que ve el optimizador.
        options: ``terminal_mode`` no puede ser ``cyclic``.
        risk: Aversión al riesgo; solo actúa si ``plan`` recibe escenarios.
    """

    def __init__(
        self,
        battery: BatteryBESS,
        degradation: DegradationConfig,
        options: OracleOptions = ROLLING_OPTIONS,
        risk: RiskAversion = RiskAversion(),
    ) -> None:
        if options.terminal_mode == "cyclic":
            raise ValueError("El plan day-ahead requiere terminal_mode='fixed' o 'value_fn'.")
        self._battery = copy.deepcopy(battery)
        self._degradation = degradation
        self._options = options
        self._risk = risk

    def plan(
        self,
        target_timestamps: pd.DatetimeIndex,
        price_usd_mwh: np.ndarray,
        n_execute: int,
        soc_mwh: float,
        net_power_mw: float,
        segments_mwh: Optional[np.ndarray],
        scenarios_usd_mwh: Optional[np.ndarray] = None,
    ) -> DayAheadPlan:
        """Optimiza la ventana completa y devuelve sus primeros ``n_execute`` pasos.

        Args:
            target_timestamps: Inicio de cada intervalo de la ventana (UTC).
            price_usd_mwh: Precio pronosticado por intervalo.
            n_execute: Pasos que se ejecutarán antes de volver a decidir.
            soc_mwh: SoC real al decidir.
            net_power_mw: Última potencia neta aplicada (para la rampa).
            segments_mwh: Reparto por tramo heredado; ``None`` = libre (primera
                ventana).
            scenarios_usd_mwh: Precio de cada escenario en los pasos que se
                ejecutan, ``(S, n_execute)``; su media debe ser ``price_usd_mwh``.

        Raises:
            ValueError: El reparto heredado no suma el SoC real, o los
                escenarios no promedian el precio.
            OracleInfeasibleError: Sin despacho factible.
            OracleSolveError: Sin óptimo o auditoría fallida.
        """
        energy = soc_mwh - self._battery.soc_min_mwh
        if segments_mwh is not None and abs(float(segments_mwh.sum()) - energy) > ENERGY_TOL_MWH:
            raise ValueError(
                f"El reparto por tramos ({segments_mwh.sum():.6f} MWh) no corresponde al SoC real "
                f"({energy:.6f} MWh sobre el mínimo)."
            )
        forecast = assemble_canonical_df(target_timestamps, FORECAST_NODE, price_usd_mwh)
        ctx = _make_context(forecast, self._battery, self._degradation, self._options)
        problem = _window_problem(ctx, 0, len(forecast), energy, segments_mwh, net_power_mw)
        if scenarios_usd_mwh is not None:
            problem = replace(
                problem,
                price_deviation=_deviations(scenarios_usd_mwh, problem.price, n_execute),
                risk_weight=self._risk.weight,
                tail=1.0 - self._risk.level,
            )
        _, solution, _ = _solve_audited(problem, self._options)
        net = solution.discharge[:n_execute] - solution.charge[:n_execute]
        return DayAheadPlan(
            charge_mw=np.maximum(-net, 0.0),
            discharge_mw=np.maximum(net, 0.0),
            segments_mwh=np.clip(solution.segments[n_execute], 0.0, ctx.costs.caps_mwh),
        )
