"""Corridas de la Fase 4B.3: control intradiario a 15 min con el mismo motor, liquidación y formato de la Fase 4A."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Final, Optional, cast

from backtest.baseline_runs import Track
from backtest.forecast_store import ForecastRunSpec
from backtest.policies import ReactiveWearPolicy, RecedingPolicy, ScenarioRecedingPolicy
from backtest.walk_forward import DispatchPolicy
from forecasting.interface import PriceForecaster, ScenarioForecaster
from optimization.day_ahead import RiskAversion
from optimization.receding import TIE_BREAK, RecedingPlanner
from physics.battery import BatteryBESS

REACTIVE_WEAR: Final[str] = "reactive_rrep"
NEAR_HOURS: Final[int] = 2  # con 4 el neto de validación no cambia (ver ARCHITECTURE.md)
CONTROLLER_VERSION: Final[int] = 1  # subir si un cambio de código altera el despacho de algún controlador


@dataclass(frozen=True)
class IntradayRunSpec(ForecastRunSpec):
    """Corrida que decide dentro del día.

    ``reactive_rrep`` no usa pronóstico; los demás modelos despachan el suyo con horizonte móvil.

    Attributes:
        near_hours: Horas a resolución de 15 min; 0 = decide al inicio de cada hora y opera a potencia constante.
        risk_weight: Peso del CVaR 90 % del ingreso de lo que queda del día; 0 = determinístico.
        n_scenarios: Escenarios de cada decisión; solo se usan con ``risk_weight`` positivo.
    """

    near_hours: int = NEAR_HOURS
    risk_weight: float = 0.0
    n_scenarios: int = 0

    @property
    def uses_quantiles(self) -> bool:
        """Ver ``RunSpec``."""
        return self.model == REACTIVE_WEAR

    @property
    def track(self) -> Track:
        """Ver ``RunSpec.track``."""
        return "real_time"

    def risk(self) -> RiskAversion:
        """Ver ``RunSpec.risk``."""
        return RiskAversion(self.risk_weight)

    def own_policy(self, battery: BatteryBESS, forecaster: Optional[PriceForecaster]) -> Optional[DispatchPolicy]:
        """Ver ``RunSpec.own_policy``.

        Raises:
            ValueError: Falta el pronóstico de un modelo que lo necesita.
        """
        if self.model == REACTIVE_WEAR:
            return ReactiveWearPolicy(battery, self.degradation(), self.quantiles)
        if forecaster is None:
            raise ValueError(f"{self.model} requiere un pronóstico intradiario.")
        planner = RecedingPlanner(battery, self.degradation(), self.near_hours, self.risk(), self.n_scenarios)
        if self.risk_weight > 0.0:
            return ScenarioRecedingPolicy(cast(ScenarioForecaster, forecaster), planner)
        return RecedingPolicy(forecaster, planner, "receding" if self.near_hours else "receding_hour")

    def identity(self, resolution: str) -> Dict[str, Any]:
        """Ver ``RunSpec.identity``."""
        controller = {"controller_version": CONTROLLER_VERSION, "near_hours": self.near_hours, "tie_break": TIE_BREAK,
                      "risk_weight": self.risk_weight, "n_scenarios": self.n_scenarios}
        return {**super().identity(resolution), **controller}
