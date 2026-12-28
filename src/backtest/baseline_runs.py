"""Corridas de la Fase 4A: catálogo de estrategias, ejecución y liquidación.

Una tarea (``RunSpec``) decide a una resolución y produce una o dos corridas:

* ``15min``: decide y se liquida a 15 min.
* ``1h``: decide a 1 h. El mismo despacho se liquida a precio horario (``1h``) y,
  mantenido constante dentro de cada hora, a precios de 15 min (``1h->15min``).

Batería y degradación son los defaults del repo; solo ``R_rep`` es parámetro.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from typing import Any, Dict, Final, Literal, Optional, Tuple, cast

import numpy as np
import pandas as pd

from backtest.metrics import daily_table, summarize
from backtest.policies import (
    DEFAULT_QUANTILES,
    ForecastMilpPolicy,
    QuantileRulePolicy,
    ReactiveLagPolicy,
    ScenarioMilpPolicy,
)
from backtest.settlement import RECONCILIATION_TOL_USD, ReconciliationError, Settlement, hold_hourly_dispatch, settle
from backtest.walk_forward import DispatchPolicy, evaluation_slice, run_walk_forward
from data.schema import CMG_COLUMN, Freq
from forecasting.baselines import SLOT_FORECASTERS, PerfectForesight
from forecasting.interface import PriceForecaster, ScenarioForecaster
from optimization.day_ahead import DayAheadPlanner, RiskAversion
from optimization.degradation import DegradationConfig, nmc_xu2018
from physics.battery import BatteryBESS

Track = Literal["techo", "day_ahead", "real_time"]

ENGINE_VERSION: Final[int] = 1  # subir si un cambio de código altera el resultado de alguna corrida
HELD: Final[str] = "1h->15min"
RESOLUTIONS: Final[Dict[Freq, Tuple[str, ...]]] = {"15min": ("15min",), "1h": ("1h", HELD)}  # decide -> liquida
ORACLE: Final[str] = PerfectForesight.name
RULE: Final[str] = "rule_quantile_28d"
REACTIVE: Final[str] = "reactive_lag1"
BASELINES: Final[Dict[str, Track]] = {
    ORACLE: "techo",
    "persist_d1": "day_ahead",
    "persist_d7": "day_ahead",
    "sma_7d": "day_ahead",
    "dow_4w": "day_ahead",
    RULE: "day_ahead",
    REACTIVE: "real_time",
}
# La regla compara el pronóstico de dow_4w con sus umbrales: no emite uno propio y no informa error de pronóstico
NOT_REPORTED: Final[Dict[str, Dict[str, None]]] = {RULE: {"mae": None, "rmse": None, "wape": None}}


@dataclass(frozen=True)
class RunSpec:
    """Parámetros que determinan por completo una tarea.

    Attributes:
        node: Barra.
        start_eval: Primer día local evaluado.
        end_eval: Último día local evaluado (inclusive).
        replacement_cost_usd_per_mwh: ``R_rep``.
        info_lag_hours: Desfase entre operación y publicación del precio.
        model: Clave de ``BASELINES``, o el nombre de un modelo day-ahead cuyo pronóstico se entrega aparte.
        freq: Resolución a la que se decide.
        data_sha256: Huella de los precios usados (ver ``price_fingerprint``).
        quantiles: Umbrales de las estrategias por cuantiles.
    """

    node: str
    start_eval: dt.date
    end_eval: dt.date
    replacement_cost_usd_per_mwh: float
    info_lag_hours: int
    model: str
    freq: Freq
    data_sha256: str
    quantiles: Tuple[float, float] = DEFAULT_QUANTILES

    @property
    def uses_quantiles(self) -> bool:
        return self.model in (RULE, REACTIVE)

    @property
    def label(self) -> str:
        """Nombre del modelo, con sus cuantiles si no son los de defecto."""
        if not self.uses_quantiles or self.quantiles == DEFAULT_QUANTILES:
            return self.model
        return f"{self.model}_q{self.quantiles[0]!r}-{self.quantiles[1]!r}"

    def degradation(self) -> DegradationConfig:
        """Desgaste que ve el optimizador y con que se liquida (``xu_kirschen_pwl``)."""
        return nmc_xu2018(replacement_cost_usd_per_mwh=self.replacement_cost_usd_per_mwh)

    def risk(self) -> RiskAversion:
        """Aversión al riesgo del despacho; neutral salvo en las corridas con escenarios."""
        return RiskAversion()

    @property
    def track(self) -> Track:
        """Con qué estrategias se compara."""
        return BASELINES.get(self.model, "day_ahead")

    def own_policy(self, battery: BatteryBESS, forecaster: Optional[PriceForecaster]) -> Optional[DispatchPolicy]:
        """Estrategia propia de una fase posterior; ``None`` si es una de las que arma ``build_policy``."""
        return None

    def shared_identity(self) -> Dict[str, Any]:
        """Lo que dos corridas deben tener en común para poder compararse."""
        battery = {name: value for name, value in vars(BatteryBESS()).items() if not name.startswith("_")}
        return {
            "engine_version": ENGINE_VERSION,
            "node": self.node,
            "start_eval": self.start_eval.isoformat(),
            "end_eval": self.end_eval.isoformat(),
            "info_lag_hours": self.info_lag_hours,
            "data_sha256": self.data_sha256,
            "battery": battery,
            "degradation": asdict(self.degradation()),
        }

    def identity(self, resolution: str) -> Dict[str, Any]:
        """Parámetros de una de sus corridas; ``--resume`` solo reutiliza una idéntica."""
        return {
            **self.shared_identity(),
            "model": self.model,
            "quantiles": list(self.quantiles) if self.uses_quantiles else None,
            "resolution": resolution,
        }


@dataclass(frozen=True)
class SettledRun:
    """Una corrida liquidada y conciliada, lista para guardar.

    Attributes:
        report: Parámetros, métricas y conciliación (serializable a JSON).
        daily: Serie por día local.
        ledger: Serie por intervalo.
    """

    report: Dict[str, Any]
    daily: pd.DataFrame
    ledger: pd.DataFrame


def price_fingerprint(prices: pd.DataFrame) -> str:
    """SHA-256 de los instantes y precios de una serie."""
    digest = hashlib.sha256(pd.DatetimeIndex(prices.index).as_unit("ns").asi8.tobytes())
    digest.update(prices[CMG_COLUMN].to_numpy(dtype=np.float64).tobytes())
    return digest.hexdigest()


def build_policy(
    spec: RunSpec,
    prices: pd.DataFrame,
    battery: BatteryBESS,
    degradation: DegradationConfig,
    forecaster: Optional[PriceForecaster] = None,
) -> DispatchPolicy:
    """Estrategia de ``spec.model``, o el MILP con ``forecaster`` si se entrega. ``prices`` solo llega al oráculo."""
    own = spec.own_policy(battery, forecaster)
    if own is not None:
        return own
    if spec.model == REACTIVE:
        return ReactiveLagPolicy(battery, spec.quantiles)
    if spec.model == RULE:
        return QuantileRulePolicy(SLOT_FORECASTERS["dow_4w"], battery, spec.quantiles)
    if forecaster is None:
        forecaster = PerfectForesight(prices) if spec.model == ORACLE else SLOT_FORECASTERS[spec.model]
    planner = DayAheadPlanner(battery, degradation, risk=spec.risk())
    if spec.risk().weight > 0.0:
        return ScenarioMilpPolicy(cast(ScenarioForecaster, forecaster), planner)
    return ForecastMilpPolicy(forecaster, planner)


def dispatch_baseline(
    spec: RunSpec, prices: pd.DataFrame, forecaster: Optional[PriceForecaster] = None
) -> pd.DataFrame:
    """Decide y ejecuta todo el rango; ``prices`` debe tener la resolución ``spec.freq``."""
    battery = BatteryBESS()
    policy = build_policy(spec, prices, battery, spec.degradation(), forecaster)
    return run_walk_forward(
        prices, policy, battery, spec.start_eval, spec.end_eval, info_lag_hours=spec.info_lag_hours
    )


def _settled_run(
    spec: RunSpec, resolution: str, realized: pd.DataFrame, settlement: Settlement, elapsed_s: float
) -> SettledRun:
    battery = BatteryBESS()
    daily = daily_table(settlement.ledger, battery)
    report = {
        "track": spec.track,
        "label": spec.label,
        "identity": spec.identity(resolution),
        "summary": {**summarize(settlement, daily, battery), **NOT_REPORTED.get(spec.model, {})},
        "reconciliation": {
            "identity": "neto_usd = ingreso_usd - vom_usd - desgaste_usd",
            "tolerance_usd": RECONCILIATION_TOL_USD,
            "residuals_usd": settlement.residuals_usd,
        },
        "n_imputed_intervals": int(realized["is_imputed"].sum()),
        "elapsed_s": elapsed_s,
        "versions": {name: version(name) for name in ("highspy", "numpy", "pandas", "pyomo")},
    }
    return SettledRun(report, daily, settlement.ledger)


def run_baseline(
    spec: RunSpec, quarter: pd.DataFrame, hourly: pd.DataFrame, forecaster: Optional[PriceForecaster] = None
) -> Dict[str, SettledRun]:
    """Ejecuta una tarea completa.

    Args:
        spec: Parámetros.
        quarter: Serie canónica de 15 min, con la historia previa y hasta ``end_eval``.
        hourly: Media horaria de esos mismos cuartos.
        forecaster: Pronóstico de un modelo que no está en ``BASELINES``, a la resolución ``spec.freq``.

    Returns:
        Resolución de liquidación -> corrida.

    Raises:
        InsufficientHistoryError: Falta historia para alguna decisión.
        FeasibilityError: El despacho viola una restricción física.
        ReconciliationError: Alguna liquidación no concilia.
    """
    started = time.perf_counter()
    battery, degradation = BatteryBESS(), spec.degradation()
    prices = quarter if spec.freq == "15min" else hourly
    dispatch = dispatch_baseline(spec, prices, forecaster)
    markets = {spec.freq: evaluation_slice(prices, spec.start_eval, spec.end_eval)}
    settlements = {spec.freq: settle(markets[spec.freq], dispatch, battery, degradation)}
    if spec.freq == "1h":
        markets[HELD] = evaluation_slice(quarter, spec.start_eval, spec.end_eval)
        held = hold_hourly_dispatch(dispatch, markets[HELD], battery)
        settlements[HELD] = settle(markets[HELD], held, battery, degradation)
        gap = abs(settlements[HELD].neto_usd - settlements["1h"].neto_usd)
        if not gap < RECONCILIATION_TOL_USD:  # el precio horario es la media de sus cuartos
            raise ReconciliationError(f"El despacho horario liquidado a 15 min difiere en {gap:.3g} USD del de 1 h.")
    elapsed = time.perf_counter() - started
    return {
        resolution: _settled_run(spec, resolution, markets[resolution], settlement, elapsed)
        for resolution, settlement in settlements.items()
    }
