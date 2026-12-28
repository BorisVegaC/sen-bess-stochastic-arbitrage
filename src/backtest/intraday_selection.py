"""Elección del control intradiario (Fase 4B.3), solo con precios anteriores al holdout.

Protocolo, fijado antes de evaluar el holdout:

1. ``CALIBRATION`` ajusta los decaimientos y el primer LightGBM. ``EVALUATION`` compara candidatos **por su neto** con
   ``R_rep`` de 100k, nunca por su error: la lección de la Fase 4B.2 es que un pronóstico mejor en promedio puede rendir
   menos. Todo candidato se evalúa así fuera de la muestra con que se ajustó.
2. **Parsimonia.** Las opciones van de la más simple a la más compleja y gana la primera cuyo neto diario no es
   significativamente menor que el de la mejor (varianza de Newey-West con 14 rezagos, 5 %).
3. Se elige una sola familia de decaimiento, una sola configuración de LightGBM y un solo controlador para todas las
   barras y desfases, sumando el neto diario de las celdas: están en la misma moneda.
4. Con lo elegido se vuelve a calibrar usando todo lo previo al holdout, y se congela.
5. Los días que donan escenarios al piloto estocástico se eligen por el **ingreso de un plan**: el CRPS entre el
   ingreso que prevén los escenarios y el realizado por el plan determinístico, que no los usó.
"""

from __future__ import annotations

import datetime as dt
from typing import Final, List, Tuple

import numpy as np
import pandas as pd

from backtest.diagnostics import Span
from backtest.model_selection import VALIDATION
from backtest.probabilistic import crps
from backtest.scenario_selection import simplest_not_worse
from data.schema import HOUR, local_day_start_utc
from forecasting.intraday import ONE_DAY, QUARTERS, DayAheadBase, Decay
from forecasting.intraday_scenarios import DONORS, ScenarioNowcaster
from forecasting.nowcast import NowcastConfig
from optimization.degradation import DegradationConfig
from optimization.receding import RecedingPlanner
from physics.battery import BatteryBESS

CALIBRATION: Final[Span] = (VALIDATION[0], dt.date(2025, 3, 15))
EVALUATION: Final[Span] = (dt.date(2025, 3, 16), VALIDATION[1])
LAGS: Final[Tuple[int, ...]] = (0, 1, 6, 24)  # horas entre la operación y la publicación del precio
DECAYS: Final[Tuple[Decay, ...]] = ("geometrico", "por_horizonte", "nivel_y_pico")
NOWCASTS: Final[Tuple[NowcastConfig, ...]] = (
    NowcastConfig(longest=16, recalibration_days=28),
    NowcastConfig(longest=16, recalibration_days=7),
    NowcastConfig(longest=96, recalibration_days=28),
)
LINEAR, BOOSTED = "mpc_ar_da", "mpc_lgbm_now"
CONTROLLERS: Final[Tuple[str, ...]] = (LINEAR, BOOSTED)
RISK_WEIGHTS: Final[Tuple[float, ...]] = (0.2, 0.4)
N_SCENARIOS: Final[int] = 50
SCORED_EVERY: Final[int] = 12  # cuartos entre decisiones con que se puntúan los escenarios


def most_profitable(nets: np.ndarray) -> int:
    """Primera opción cuyo neto no es significativamente menor que el de la mejor.

    Args:
        nets: Neto diario, ``(días, opciones)``, de la más simple a la más compleja.
    """
    return simplest_not_worse(-np.asarray(nets))


def plan_income_scores(
    forecaster: ScenarioNowcaster,
    base: DayAheadBase,
    prices: np.ndarray,
    soc_mwh: pd.Series,
    degradation: DegradationConfig,
    near_hours: int,
    span: Span,
) -> np.ndarray:
    """CRPS diario del ingreso del plan determinístico previsto por los escenarios [USD/MW] (apta para un proceso hijo).

    Args:
        forecaster: Nowcast con sus escenarios.
        base: Day-ahead vigente.
        prices: Precio realizado sobre ``base.index``.
        soc_mwh: SoC al comenzar cada intervalo en la corrida determinística de ese mismo nowcast.
        degradation: Desgaste que ve el plan.
        near_hours: Grilla del plan.
        span: Días a puntuar.
    """
    battery = BatteryBESS()
    planner = RecedingPlanner(battery, degradation, near_hours)
    by_day: List[float] = []
    for number in range((span[1] - span[0]).days + 1):
        day = span[0] + number * ONE_DAY
        start, end, after = (local_day_start_utc(day + ahead * ONE_DAY) for ahead in (0, 1, 2))
        scores = []
        for stamp in pd.date_range(start, end, freq=SCORED_EVERY * HOUR / QUARTERS, inclusive="left"):
            target = pd.date_range(stamp, min(after, base.index[-1] + HOUR / QUARTERS), freq=HOUR / QUARTERS,
                                   inclusive="left")
            left = int(target.searchsorted(end))
            nowcast = forecaster.predict(stamp, target, pd.DataFrame())
            sold = planner.sales(target, nowcast, float(soc_mwh[stamp]))[:left]
            first = int((stamp - base.index[0]) / (HOUR / QUARTERS))
            predicted = forecaster.scenarios(day, target[:left]) @ sold / battery.power_max_mw
            realized = float(prices[first : first + left] @ sold) / battery.power_max_mw
            scores.append(float(crps(predicted[None, :, None], np.array([[realized]]))[0, 0]))
        by_day.append(float(np.mean(scores)))
    return np.array(by_day)


__all__ = ["BOOSTED", "CALIBRATION", "CONTROLLERS", "DECAYS", "DONORS", "EVALUATION", "LAGS", "LINEAR", "NOWCASTS",
           "N_SCENARIOS", "RISK_WEIGHTS", "most_profitable", "plan_income_scores"]
