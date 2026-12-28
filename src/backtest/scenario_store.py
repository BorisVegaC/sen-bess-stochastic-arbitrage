"""Escenarios calculados una vez y reutilizados: generación día a día, tabla de medias y lectura en el motor.

Cada decisión reconstruye los precios que se conocían entonces con ``visible_history``. De las tablas de pronósticos
solo se usa lo pronosticado: el precio realizado que también guardan nunca entra, así que alterarlo no cambia nada.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from backtest.diagnostics import Span
from backtest.forecast_store import FORECAST, ForecastRunSpec, StoredForecaster, decision_table, with_residuals
from backtest.walk_forward import ONE_DAY, decision_windows, visible_history
from data.schema import local_day_start_utc
from forecasting.features import HOURS, daily_prices, publication_gap, slot_positions
from forecasting.local_slots import MINUTES_PER_DAY, slot_codes
from forecasting.quantiles import LEVELS, QuantileForecaster
from forecasting.scenarios import Issued, ScenarioConfig, day_scenarios, next_day_mean
from optimization.day_ahead import RiskAversion

QUANTILE_COLUMNS: Tuple[str, ...] = tuple(f"q{100 * level:02.0f}" for level in LEVELS)
HOUR_COLUMNS: Tuple[str, ...] = tuple(f"h{hour:02d}" for hour in range(HOURS))


class ScenarioBook(NamedTuple):
    """Escenarios de decisiones consecutivas.

    Attributes:
        first_day: Primera decisión.
        paths: Precio del día que se ejecuta, ``(decisiones, S, 24)`` por hora local [USD/MWh].
        next_mean: Precio esperado del día siguiente, ``(decisiones, 24)``.
    """

    first_day: dt.date
    paths: np.ndarray
    next_mean: np.ndarray


@dataclass(frozen=True)
class ScenarioRunSpec(ForecastRunSpec):
    """Corrida que despacha escenarios con aversión al riesgo.

    Attributes:
        risk_weight: Peso del CVaR en el objetivo.
        risk_level: Nivel del CVaR.
        scenario_sha256: Huella de los escenarios.
    """

    risk_weight: float = 0.0
    risk_level: float = 0.90
    scenario_sha256: str = ""

    def risk(self) -> RiskAversion:
        """Ver ``RunSpec.risk``."""
        return RiskAversion(self.risk_weight, self.risk_level)

    def identity(self, resolution: str) -> Dict[str, Any]:
        """Ver ``RunSpec.identity``."""
        risk = {"risk_weight": self.risk_weight, "risk_level": self.risk_level, "scenario_sha256": self.scenario_sha256}
        return {**super().identity(resolution), **risk}


# ---------------------------------------------------------------------------
# Lo pronosticado, por hora local
# ---------------------------------------------------------------------------
def issued_from_table(table: pd.DataFrame, horizon: int, columns: Sequence[str]) -> Issued:
    """Pronósticos de un horizonte ordenados por decisión y hora; de la hora repetida queda la primera pasada.

    Args:
        table: Filas con ``decision_date``, ``timestamp_utc`` y ``horizon_day``, de decisiones consecutivas.
        horizon: 0 = el día que se ejecuta, 1 = el siguiente.
        columns: Una columna para un pronóstico puntual, o una por cuantil.
    """
    rows = table[table["horizon_day"] == horizon]
    codes = slot_codes(pd.DatetimeIndex(rows["timestamp_utc"]))
    rows, codes = rows[codes < MINUTES_PER_DAY], codes[codes < MINUTES_PER_DAY]
    first = table["decision_date"].iloc[0]
    day = (rows["decision_date"] - first).dt.days.to_numpy()
    values = np.full((int((table["decision_date"].iloc[-1] - first).days) + 1, HOURS, len(columns)), np.nan)
    values[day, codes // 60] = rows[list(columns)].to_numpy(dtype=np.float64)
    return Issued(first.date(), horizon, values[..., 0] if len(columns) == 1 else values)


# ---------------------------------------------------------------------------
# Generación (aptas para un proceso hijo)
# ---------------------------------------------------------------------------
def quantile_days(prices: pd.DataFrame, num_leaves: int, info_lag_hours: int, span: Span) -> np.ndarray:
    """Cuantiles del día que se ejecuta en cada decisión de ``span``, ``(intervalos, niveles)``.

    Args:
        prices: Serie horaria canónica; puede terminar en ``span[1]``.
        num_leaves: Hojas por árbol.
        info_lag_hours: Desfase de publicación.
        span: Primera y última decisión.
    """
    model, parts = QuantileForecaster(num_leaves, info_lag_hours), []
    with threadpool_limits(1):
        for window in decision_windows(prices, *span, "day"):
            seen = visible_history(prices, window.decision_ts, info_lag_hours)
            parts.append(model.predict(window.decision_ts, window.target[: window.n_execute], seen))
    return np.vstack(parts)


def scenario_days(
    prices: pd.DataFrame,
    point: pd.DataFrame,
    quantiles: Optional[pd.DataFrame],
    info_lag_hours: int,
    span: Span,
    configs: Sequence[ScenarioConfig],
) -> List[ScenarioBook]:
    """Escenarios de cada decisión de ``span``, uno por configuración.

    Args:
        prices: Serie horaria canónica.
        point: Pronósticos puntuales emitidos en ``[d, d+1]``, desde antes de ``span``.
        quantiles: Cuantiles emitidos, con las columnas ``QUANTILE_COLUMNS``; ``None`` si ninguna los usa.
        info_lag_hours: Desfase de publicación.
        span: Primera y última decisión.
        configs: Generadores.
    """
    today, tomorrow = (issued_from_table(point, horizon, [FORECAST]) for horizon in (0, 1))
    levels = None if quantiles is None else issued_from_table(quantiles, 0, QUANTILE_COLUMNS)
    paths: List[List[np.ndarray]] = [[] for _ in configs]
    means = []
    for offset in range((span[1] - span[0]).days + 1):
        day = span[0] + offset * ONE_DAY
        seen = visible_history(prices, local_day_start_utc(day), info_lag_hours)
        known = daily_prices(seen, day - publication_gap(info_lag_hours) * ONE_DAY)
        for own, config in zip(paths, configs):
            own.append(day_scenarios(day, known, today, levels, config))
        means.append(next_day_mean(day, known, tomorrow, configs[0]))
    return [ScenarioBook(span[0], np.stack(own), np.stack(means)) for own in paths]


# ---------------------------------------------------------------------------
# Tablas
# ---------------------------------------------------------------------------
def mean_table(prices: pd.DataFrame, book: ScenarioBook) -> pd.DataFrame:
    """Esperanza de los escenarios en ``[d, d+1]``, con el mismo formato que un pronóstico de la Fase 4B.1."""
    last = book.first_day + (len(book.paths) - 1) * ONE_DAY
    table = decision_table(prices, book.first_day, last)
    row = (table["decision_date"] - pd.Timestamp(book.first_day)).dt.days.to_numpy()
    hour = slot_positions(pd.DatetimeIndex(table["timestamp_utc"]), HOURS)
    expected = np.where(table["horizon_day"] == 0, book.paths.mean(axis=1)[row, hour], book.next_mean[row, hour])
    return with_residuals(table, expected, prices)


def scenario_fingerprint(book: ScenarioBook) -> str:
    """SHA-256 de las trayectorias y de la media del día siguiente."""
    digest = hashlib.sha256(book.first_day.isoformat().encode())
    for values in (book.paths, book.next_mean):
        digest.update(np.ascontiguousarray(values, dtype=np.float64).tobytes())
    return digest.hexdigest()


def paths_to_table(book: ScenarioBook) -> pd.DataFrame:
    """Una fila por decisión y escenario, con el precio de cada hora local."""
    n_days, size, _ = book.paths.shape
    days = pd.date_range(book.first_day, periods=n_days, freq="D")
    return pd.concat([
        pd.DataFrame({"decision_date": np.repeat(days, size), "escenario": np.tile(np.arange(size), n_days)}),
        pd.DataFrame(book.paths.reshape(-1, HOURS), columns=list(HOUR_COLUMNS)),
    ], axis=1)


def paths_from_table(table: pd.DataFrame) -> Tuple[dt.date, np.ndarray]:
    """Inversa de ``paths_to_table``: primera decisión y trayectorias."""
    size = int(table["escenario"].max()) + 1
    return table["decision_date"].iloc[0].date(), table[list(HOUR_COLUMNS)].to_numpy().reshape(-1, size, HOURS)


# ---------------------------------------------------------------------------
# Lectura en el motor
# ---------------------------------------------------------------------------
class StoredScenarios(StoredForecaster):
    """``ScenarioForecaster`` que entrega los escenarios y la media ya calculados de cada decisión.

    Args:
        name: Nombre de la corrida.
        means: Salida de ``mean_table``.
        first_day: Primera decisión de ``paths``.
        paths: ``(decisiones, S, 24)``.
    """

    def __init__(self, name: str, means: pd.DataFrame, first_day: dt.date, paths: np.ndarray) -> None:
        super().__init__(name, means)
        self._first_day, self._paths = first_day, paths

    def scenarios(self, day: dt.date, executed: pd.DatetimeIndex) -> np.ndarray:
        """Ver ``ScenarioForecaster.scenarios``."""
        return np.asarray(self._paths[(day - self._first_day).days][:, slot_positions(executed, HOURS)])
