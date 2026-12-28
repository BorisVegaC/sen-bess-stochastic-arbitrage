"""Elección de los modelos de la Fase 4B.1 con validación walk-forward previa al holdout.

El protocolo quedó fijado antes de evaluar la grilla:

1. Cada configuración pronostica ``VALIDATION`` decidiendo día a día, solo con lo publicado.
2. **Filtro.** Se descartan las que ordenan las horas del día significativamente peor que la mejor: test pareado
   sobre el Spearman diario, varianza de Newey-West con 14 rezagos, 5 %.
3. **Elección.** Entre las demás gana la de mayor neto de validación con el MILP y ``R_rep`` de 100k.

El Spearman tiene poco ruido porque usa todos los días, pero no ve la amplitud: un pronóstico que exagera los
diferenciales puede ordenar bien las horas y perder dinero en desgaste. El neto ve todo, pero descansa en pocos días.
Por eso uno filtra y el otro decide.

Nada de este módulo lee precios desde ``HOLDOUT[0]``: quien lo usa debe entregarlos ya cortados.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from itertools import product
from typing import Dict, Final, List, Sequence, Tuple

import numpy as np
import pandas as pd

from backtest.baseline_runs import RunSpec, dispatch_baseline
from backtest.diagnostics import WINDOWS, Span
from backtest.inference import mean_test
from backtest.metrics import daily_table
from backtest.settlement import settle
from backtest.walk_forward import evaluation_slice
from forecasting.interface import PriceForecaster
from forecasting.learned import BoostingConfig, LearConfig, ModelConfig
from physics.battery import BatteryBESS

HOLDOUT: Final[Span] = WINDOWS["517d"]
VALIDATION: Final[Span] = (dt.date(2025, 1, 15), dt.date(2025, 7, 14))
SELECTION_RREP: Final[float] = 100_000.0
HAC_LAGS: Final[int] = 14
REJECTION_LEVEL: Final[float] = 0.05
FINAL_RECALIBRATION_DAYS: Final[Dict[str, int]] = {"lear": 1, "lgbm": 7}  # la grilla usa 7 y 28, por costo

LEAR_GRID: Final[Tuple[ModelConfig, ...]] = tuple(
    LearConfig(transform, window, penalty, weekly_mean)
    for weekly_mean, window, penalty, transform in product(
        (False, True), (84, 182, None), ("bic", "cv"), ("crudo", "asinh+sinh", "asinh+duan")
    )
)
BOOSTING_GRID: Final[Tuple[ModelConfig, ...]] = tuple(
    BoostingConfig(transform, window, loss, leaves)
    for window, leaves, (loss, transform) in product(
        (182, None), (7, 15, 31), (("l2", "crudo"), ("huber", "crudo"), ("l2", "asinh+sinh"), ("l2", "asinh+duan"))
    )
)
GRIDS: Final[Dict[str, Tuple[ModelConfig, ...]]] = {"lear": LEAR_GRID, "lgbm": BOOSTING_GRID}


def fit_groups(configs: Sequence[ModelConfig]) -> List[List[int]]:
    """Posiciones de las configuraciones que comparten ajuste: solo difieren en cómo vuelven de ``asinh``."""
    groups: Dict[ModelConfig, List[int]] = {}
    for position, config in enumerate(configs):
        key = config if config.transform == "crudo" else replace(config, transform="asinh+sinh")
        groups.setdefault(key, []).append(position)
    return list(groups.values())


def not_worse_than_best(skill: np.ndarray) -> np.ndarray:
    """Modelos que ordenan las horas del día sin ser significativamente peores que el de mayor Spearman medio.

    Args:
        skill: Spearman diario, ``(días, modelos)``. Los días sin orden que acertar son NaN en todos.
    """
    best = int(np.argmax(np.nanmean(skill, axis=0)))
    keep = np.ones(skill.shape[1], dtype=bool)
    for model in range(skill.shape[1]):
        difference = skill[:, best] - skill[:, model]
        test = mean_test(difference[np.isfinite(difference)], HAC_LAGS)
        keep[model] = test is None or test.mean <= 0.0 or test.p_value >= REJECTION_LEVEL
    return keep


def choose(skill: np.ndarray, net: np.ndarray) -> int:
    """Modelo de mayor neto entre los que pasan el filtro de orden.

    Args:
        skill: Spearman diario, ``(días, modelos)``.
        net: Neto diario [USD], ``(días, modelos)``.
    """
    return int(np.argmax(np.where(not_worse_than_best(skill), net.sum(axis=0), -np.inf)))


def daily_net(spec: RunSpec, prices: pd.DataFrame, forecaster: PriceForecaster) -> np.ndarray:
    """Neto diario de despachar un pronóstico, sin guardar la corrida (apta para un proceso hijo)."""
    battery = BatteryBESS()
    dispatch = dispatch_baseline(spec, prices, forecaster)
    market = evaluation_slice(prices, spec.start_eval, spec.end_eval)
    settlement = settle(market, dispatch, battery, spec.degradation())
    return daily_table(settlement.ledger, battery)["pnl_daily_net_usd"].to_numpy()
