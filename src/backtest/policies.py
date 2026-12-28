"""Estrategias de despacho para el motor walk-forward.

* ``ForecastMilpPolicy``: pronóstico puntual + MILP de 48 h (day-ahead).
* ``ScenarioMilpPolicy``: el mismo MILP con escenarios del día y aversión al riesgo (day-ahead).
* ``QuantileRulePolicy``: pronóstico contra cuantiles móviles, sin MILP (day-ahead).
* ``ReactiveLagPolicy``: último precio publicado contra esos cuantiles, intervalo
  por intervalo (tiempo real; no comparable con las day-ahead).
* ``ReactiveWearPolicy``: la misma señal y los mismos cuantiles, pero solo usa la profundidad que se paga su desgaste.
* ``RecedingPolicy``: pronóstico intradiario + MILP hasta el fin de ``d+1``, re-resuelto en cada decisión.
* ``ScenarioRecedingPolicy``: el mismo, con escenarios de lo que queda del día y aversión al riesgo.

Las dos reglas piden potencia nominal y la batería la recorta a sus límites. Si
la señal cumple ambos umbrales a la vez (``Q_bajo == Q_alto``) no distingue
barato de caro y la batería queda en reposo.
"""

from __future__ import annotations

import datetime as dt
from typing import Final, Literal, Tuple, Union

import numpy as np
import pandas as pd

from backtest.walk_forward import Cadence, Decision, DecisionWindow, SystemState
from data.schema import CMG_COLUMN, local_day_start_utc
from forecasting.interface import InsufficientHistoryError, PriceForecaster, ScenarioForecaster, checked_predict
from forecasting.local_slots import ONE_DAY, history_slice, last_complete_day
from optimization.day_ahead import DayAheadPlanner
from optimization.degradation import DegradationConfig
from optimization.receding import QUARTERS, RecedingPlanner, cheapest_first
from physics.battery import BatteryBESS

QUANTILE_WINDOW_DAYS: Final[int] = 28
DEFAULT_QUANTILES: Final[Tuple[float, float]] = (0.25, 0.75)


def check_quantiles(quantiles: Tuple[float, float]) -> Tuple[float, float]:
    """Exige ``0 <= bajo < alto <= 1``."""
    low, high = quantiles
    if not 0.0 <= low < high <= 1.0:
        raise ValueError(f"Se requiere 0 <= cuantil bajo < cuantil alto <= 1 (valores: {low}, {high}).")
    return low, high


def trailing_quantiles(
    history_df: pd.DataFrame, day: dt.date, quantiles: Tuple[float, float], window_days: int = QUANTILE_WINDOW_DAYS
) -> Tuple[float, float]:
    """Cuantiles de los días ``day - window_days`` a ``day - 1`` publicados completos.

    Raises:
        InsufficientHistoryError: La historia no llega hasta ``day - window_days``
            o no hay ningún día de la ventana publicado.
    """
    first, last = day - window_days * ONE_DAY, min(day - ONE_DAY, last_complete_day(history_df))
    if last < first:
        raise InsufficientHistoryError(f"Ningún día de la ventana {first} a {day - ONE_DAY} está publicado.")
    low, high = np.quantile(history_slice(history_df, first, last).to_numpy(), quantiles)
    return float(low), float(high)


def threshold_powers(
    signal: np.ndarray, thresholds: Tuple[float, float], battery: BatteryBESS
) -> Tuple[np.ndarray, np.ndarray]:
    """Carga nominal si ``signal <= bajo`` y descarga nominal si ``signal >= alto``."""
    cheap, dear = signal <= thresholds[0], signal >= thresholds[1]
    return (
        np.where(cheap & ~dear, battery.power_max_mw, 0.0),
        np.where(dear & ~cheap, battery.discharge_power_max_mw, 0.0),
    )


class ForecastMilpPolicy:
    """Pronostica ``[d, d+1]``, optimiza con el MILP y ejecuta ``d``."""

    cadence: Cadence = "day"

    def __init__(self, forecaster: PriceForecaster, planner: Union[DayAheadPlanner, RecedingPlanner]) -> None:
        self._forecaster = forecaster
        self._planner = planner

    def decide(self, window: DecisionWindow, history_df: pd.DataFrame, state: SystemState) -> Decision:
        """Ver ``DispatchPolicy``. ``memory`` lleva el reparto por tramos de profundidad."""
        forecast = checked_predict(self._forecaster, window.decision_ts, window.target, history_df)
        plan = self._planner.plan(
            window.target, forecast, window.n_execute, state.soc_mwh, state.net_power_mw, state.memory
        )
        return Decision(
            plan.charge_mw, plan.discharge_mw, forecast[: window.n_execute], exact=True, memory=plan.segments_mwh
        )


class ScenarioMilpPolicy:
    """Optimiza un solo plan contra los escenarios de ``d`` y la media de ``d+1``, y ejecuta ``d``."""

    cadence: Cadence = "day"

    def __init__(self, forecaster: ScenarioForecaster, planner: Union[DayAheadPlanner, RecedingPlanner]) -> None:
        self._forecaster = forecaster
        self._planner = planner

    def _scenario_steps(self, window: DecisionWindow) -> int:
        """Intervalos del horizonte cubiertos por escenarios."""
        return window.n_execute

    def decide(self, window: DecisionWindow, history_df: pd.DataFrame, state: SystemState) -> Decision:
        """Ver ``DispatchPolicy``. ``memory`` lleva el reparto por tramos de profundidad."""
        mean = checked_predict(self._forecaster, window.decision_ts, window.target, history_df)
        paths = self._forecaster.scenarios(window.day, window.target[: self._scenario_steps(window)])
        plan = self._planner.plan(
            window.target, mean, window.n_execute, state.soc_mwh, state.net_power_mw, state.memory, paths
        )
        return Decision(
            plan.charge_mw, plan.discharge_mw, mean[: window.n_execute], exact=True, memory=plan.segments_mwh
        )


class QuantileRulePolicy:
    """Compara el pronóstico de ``d`` con cuantiles móviles de precios ya publicados."""

    cadence: Final[Cadence] = "day"

    def __init__(
        self,
        forecaster: PriceForecaster,
        battery: BatteryBESS,
        quantiles: Tuple[float, float] = DEFAULT_QUANTILES,
    ) -> None:
        self._forecaster = forecaster
        self._battery = battery
        self._quantiles = check_quantiles(quantiles)

    def decide(self, window: DecisionWindow, history_df: pd.DataFrame, state: SystemState) -> Decision:
        """Ver ``DispatchPolicy``."""
        target = window.target[: window.n_execute]
        forecast = checked_predict(self._forecaster, window.decision_ts, target, history_df)
        thresholds = trailing_quantiles(history_df, window.day, self._quantiles)
        charge, discharge = threshold_powers(forecast, thresholds, self._battery)
        return Decision(charge, discharge, forecast, exact=False)


class ReactiveLagPolicy:
    """Compara el último precio publicado (``pi_{t-1}`` sin desfase) con los cuantiles móviles de ``d``."""

    cadence: Final[Cadence] = "interval"

    def __init__(self, battery: BatteryBESS, quantiles: Tuple[float, float] = DEFAULT_QUANTILES) -> None:
        self._battery = battery
        self._quantiles = check_quantiles(quantiles)

    def decide(self, window: DecisionWindow, history_df: pd.DataFrame, state: SystemState) -> Decision:
        """Ver ``DispatchPolicy``. ``memory`` lleva los umbrales, que se fijan al comenzar cada día."""
        day, thresholds = state.memory or (None, None)
        if day != window.day:
            thresholds = trailing_quantiles(history_df, window.day, self._quantiles)
        signal = history_df[CMG_COLUMN].to_numpy()[-1:]
        charge, discharge = threshold_powers(signal, thresholds, self._battery)
        return Decision(charge, discharge, signal, exact=False, memory=(window.day, thresholds))


class ReactiveWearPolicy:
    """``ReactiveLagPolicy`` consciente de ``R_rep``: misma señal y mismos umbrales, otra profundidad.

    Un precio plano no genera arbitraje por sí solo: hace falta una referencia de cuánto valdrá la energía después. Se
    usa la que ya tenía la reactiva, sus cuantiles. Al cargar a ``p``, la energía se venderá a ``Q_alto``; al descargar
    a ``p``, se repondrá a ``Q_bajo``. Cada tramo de profundidad opera solo si ese ciclo paga pérdidas y desgaste:

    * cargar: ``eta_d * Q_alto - p / eta_c > costo del tramo``;
    * descargar: ``eta_d * p - Q_bajo / eta_c > costo del tramo``.

    Los tramos se usan del más barato al más caro, que es como los reparte el óptimo de Xu et al. Con desgaste nulo y un
    diferencial que cubra las pérdidas es exactamente ``ReactiveLagPolicy``.

    Args:
        battery: Parámetros físicos.
        degradation: Costo por tramo de profundidad.
        quantiles: Umbrales de precio.
    """

    cadence: Final[Cadence] = "interval"

    def __init__(
        self, battery: BatteryBESS, degradation: DegradationConfig, quantiles: Tuple[float, float] = DEFAULT_QUANTILES
    ) -> None:
        costs = degradation.segment_costs(battery.capacity_mwh, battery.soc_max_frac - battery.soc_min_frac)
        self._battery, self._quantiles = battery, check_quantiles(quantiles)
        self._caps = costs.caps_mwh
        self._cycle_cost = costs.c_cell_usd_per_mwh + degradation.vom_usd_per_mwh * battery.eta_discharge

    def decide(self, window: DecisionWindow, history_df: pd.DataFrame, state: SystemState) -> Decision:
        """Ver ``DispatchPolicy``. ``memory`` lleva el día, sus umbrales y la energía de cada tramo."""
        battery, hours = self._battery, 1.0 / QUARTERS
        stored = state.soc_mwh - battery.soc_min_mwh
        filled = cheapest_first(self._caps, stored)
        day, thresholds, segments = state.memory or (None, None, filled)
        if day != window.day:
            thresholds = trailing_quantiles(history_df, window.day, self._quantiles)
        (low, high), signal = thresholds, history_df[CMG_COLUMN].to_numpy()[-1:]
        charge, discharge = threshold_powers(signal, thresholds, battery)
        buy, sell = signal[0] / battery.eta_charge, signal[0] * battery.eta_discharge
        if charge[0] > 0.0:
            worth = battery.eta_discharge * high - buy > self._cycle_cost
            moved = cheapest_first(np.where(worth, self._caps - segments, 0.0), battery.eta_charge * charge[0] * hours)
            charge = np.array([moved.sum() / (battery.eta_charge * hours)])
            segments = segments + moved
        elif discharge[0] > 0.0:
            worth = sell - low / battery.eta_charge > self._cycle_cost
            moved = cheapest_first(np.where(worth, segments, 0.0), discharge[0] * hours / battery.eta_discharge)
            discharge = np.array([moved.sum() * battery.eta_discharge / hours])
            segments = segments - moved
        return Decision(charge, discharge, signal, exact=False, memory=(window.day, thresholds, segments))


class RecedingPolicy(ForecastMilpPolicy):
    """Control intradiario: en cada decisión vuelve a pronosticar y a optimizar hasta el fin de ``d+1``.

    Args:
        forecaster: Pronóstico de 15 min que se actualiza en cada decisión.
        planner: Horizonte móvil, con una grilla que corresponda a ``cadence``.
        cadence: ``receding`` decide cada 15 min; ``receding_hour``, cada hora y con potencia constante.
    """

    def __init__(
        self, forecaster: PriceForecaster, planner: RecedingPlanner, cadence: Literal["receding", "receding_hour"]
    ) -> None:
        super().__init__(forecaster, planner)
        self.cadence = cadence


class ScenarioRecedingPolicy(ScenarioMilpPolicy):
    """``RecedingPolicy`` con aversión al riesgo sobre lo que queda del día en curso; ``d+1`` entra con su media."""

    def __init__(self, forecaster: ScenarioForecaster, planner: RecedingPlanner) -> None:
        super().__init__(forecaster, planner)
        self.cadence = "receding"

    def _scenario_steps(self, window: DecisionWindow) -> int:
        """Intervalos del horizonte que pertenecen al día en curso."""
        return int(window.target.searchsorted(local_day_start_utc(window.day + ONE_DAY)))
