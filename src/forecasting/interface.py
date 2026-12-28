"""Contrato de los pronosticadores de CMg y verificación de su salida.

El motor de ``backtest`` solo conoce este contrato, de modo que un modelo nuevo
(Fase 4B) se conecta sin tocar el motor: basta un objeto con ``name`` y
``predict``.
"""

from __future__ import annotations

import datetime as dt
from typing import Protocol

import numpy as np
import pandas as pd


class InsufficientHistoryError(ValueError):
    """La historia visible no alcanza para el pronóstico o los cuantiles pedidos."""


class ForecastError(ValueError):
    """El pronóstico no trae exactamente un valor finito por intervalo del horizonte."""


class PriceForecaster(Protocol):
    """Pronóstico puntual de CMg.

    ``history_df`` contiene solo lo publicado al decidir. Una implementación
    causal no debe leer precios por ninguna otra vía.
    """

    @property
    def name(self) -> str: ...

    def predict(
        self, decision_ts: pd.Timestamp, target_timestamps: pd.DatetimeIndex, history_df: pd.DataFrame
    ) -> np.ndarray:
        """CMg esperado [USD/MWh] en cada intervalo de ``target_timestamps``.

        Args:
            decision_ts: Instante de decisión (UTC).
            target_timestamps: Inicio de cada intervalo a pronosticar (UTC, continuo).
            history_df: Serie canónica truncada a lo visible en ``decision_ts``.
        """
        ...


class ScenarioForecaster(PriceForecaster, Protocol):
    """Pronosticador que además entrega trayectorias equiprobables del día que se ejecuta.

    En esos intervalos, ``predict`` debe devolver la media de los escenarios.
    """

    def scenarios(self, day: dt.date, executed: pd.DatetimeIndex) -> np.ndarray:
        """CMg [USD/MWh] de cada escenario en los intervalos ``executed`` de ``day``, ``(S, intervalos)``."""
        ...


def checked_predict(
    forecaster: PriceForecaster,
    decision_ts: pd.Timestamp,
    target_timestamps: pd.DatetimeIndex,
    history_df: pd.DataFrame,
) -> np.ndarray:
    """Pronostica y verifica el resultado antes de que lo use una estrategia.

    Raises:
        ForecastError: Horizonte con duplicados o saltos, largo distinto del
            horizonte, o algún valor NaN o infinito.
    """
    steps = np.diff(target_timestamps.asi8)
    if len(target_timestamps) == 0 or (steps <= 0).any() or np.unique(steps).size > 1:
        raise ForecastError(f"{forecaster.name}: el horizonte está vacío o tiene duplicados, desorden o saltos.")
    values = np.asarray(forecaster.predict(decision_ts, target_timestamps, history_df), dtype=np.float64)
    if values.shape != (len(target_timestamps),):
        raise ForecastError(
            f"{forecaster.name}: pronóstico de forma {values.shape} para {len(target_timestamps)} intervalos."
        )
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size:
        raise ForecastError(
            f"{forecaster.name}: {bad.size} valores no finitos en la decisión de {decision_ts}, "
            f"el primero en {target_timestamps[bad[0]]}."
        )
    return values
