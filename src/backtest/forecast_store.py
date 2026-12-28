"""Pronósticos calculados una vez y reutilizados: generación por tramos, tabla con residuos y lectura en el motor.

Separa el ajuste de los modelos del despacho: el mismo pronóstico sirve para cualquier ``R_rep`` y sus residuos
alimentan los escenarios de la Fase 4B.2. Cada fila es un intervalo de ``[d, d+1]`` visto desde la decisión de
``d``, de modo que un mismo instante aparece dos veces: como ``d+1`` de una decisión y como ``d`` de la siguiente.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, Final, List, Sequence, Tuple

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from backtest.baseline_runs import RunSpec
from backtest.walk_forward import ONE_DAY, decision_windows, visible_history
from data.schema import CMG_COLUMN, TZ_LOCAL
from forecasting.features import CROSS_COLUMN
from forecasting.interface import ForecastError, checked_predict
from forecasting.learned import LearnedForecaster, ModelConfig, refit_day

FORECAST, ACTUAL, RESIDUAL = "forecast_usd_mwh", "actual_usd_mwh", "residual_usd_mwh"
CHUNK_DAYS: Final[int] = 28  # un tramo contiene ajustes completos de cualquier calendario de recalibración


@dataclass(frozen=True)
class ForecastRunSpec(RunSpec):
    """Corrida que despacha un pronóstico guardado.

    Attributes:
        forecast_sha256: Huella del pronóstico; ``--resume`` no reutiliza una corrida hecha con otro.
    """

    forecast_sha256: str = ""

    def identity(self, resolution: str) -> Dict[str, Any]:
        """Ver ``RunSpec.identity``."""
        return {**super().identity(resolution), "forecast_sha256": self.forecast_sha256}


def with_cross_node(own: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Precio de la barra y de la otra, en una sola tabla que el motor trunca de una vez.

    Raises:
        ValueError: Las dos series no cubren los mismos instantes.
    """
    if not own.index.equals(other.index):
        raise ValueError("Las series de ambas barras no cubren los mismos instantes.")
    return pd.DataFrame({CMG_COLUMN: own[CMG_COLUMN], CROSS_COLUMN: other[CMG_COLUMN]})


# ---------------------------------------------------------------------------
# Generación
# ---------------------------------------------------------------------------
def chunks(first: dt.date, last: dt.date) -> List[Tuple[dt.date, dt.date]]:
    """Tramos de ``[first, last]`` que comienzan en lunes, salvo el primero: ningún ajuste se calcula dos veces."""
    starts = [first]
    while (following := refit_day(starts[-1], CHUNK_DAYS) + CHUNK_DAYS * ONE_DAY) <= last:
        starts.append(following)
    return list(zip(starts, [*(start - ONE_DAY for start in starts[1:]), last]))


def forecast_days(
    prices: pd.DataFrame,
    configs: Sequence[ModelConfig],
    info_lag_hours: int,
    span: Tuple[dt.date, dt.date],
    end: dt.date,
) -> np.ndarray:
    """Pronostica las decisiones de ``span`` (apta para un proceso hijo).

    Args:
        prices: Salida de ``with_cross_node``, a 1 h o a 15 min.
        configs: Una configuración, o varias que solo difieran en cómo vuelven de ``asinh``: comparten ajuste.
        info_lag_hours: Desfase de publicación.
        span: Primer y último día de decisión.
        end: Último día con pronóstico; recorta el horizonte de la decisión de ``end``.

    Returns:
        ``(filas, configuraciones)``, en el orden de ``decision_table``.
    """
    base = LearnedForecaster(configs[0], info_lag_hours)
    models = [base, *(base.with_inverse(config.transform) for config in configs[1:])]
    parts = []
    with threadpool_limits(1):  # el paralelismo es por procesos; con un hilo el resultado es reproducible
        for window in decision_windows(prices, span[0], min(span[1] + ONE_DAY, end), "day"):
            if window.day <= span[1]:
                seen = visible_history(prices, window.decision_ts, info_lag_hours)
                parts.append(np.column_stack(
                    [checked_predict(model, window.decision_ts, window.target, seen) for model in models]
                ))
    return np.vstack(parts)


# ---------------------------------------------------------------------------
# Tabla
# ---------------------------------------------------------------------------
def decision_table(prices: pd.DataFrame, first: dt.date, last: dt.date) -> pd.DataFrame:
    """Decisión e intervalo de cada fila; ``horizon_day`` es 0 en el día que se ejecuta y 1 en el siguiente."""
    windows = list(decision_windows(prices, first, last, "day"))
    stamps = windows[0].target.append([window.target for window in windows[1:]])
    sizes = [len(window.target) for window in windows]
    return pd.DataFrame({
        "decision_date": np.repeat(pd.DatetimeIndex([window.day for window in windows]), sizes),
        "timestamp_utc": stamps,
        "timestamp_local": stamps.tz_convert(TZ_LOCAL),
        "horizon_day": np.concatenate([np.arange(size) >= window.n_execute for size, window in zip(sizes, windows)])
        .astype(np.int8),
    })


def with_residuals(table: pd.DataFrame, forecast: np.ndarray, prices: pd.DataFrame) -> pd.DataFrame:
    """Agrega pronóstico, precio realizado y residuo (realizado menos pronóstico)."""
    actual = prices[CMG_COLUMN].loc[pd.DatetimeIndex(table["timestamp_utc"])].to_numpy()
    return table.assign(**{FORECAST: forecast, ACTUAL: actual, RESIDUAL: actual - forecast})


def executed_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Las filas del día que se ejecuta: un solo pronóstico por instante."""
    return table[table["horizon_day"] == 0]


def cut_decisions(table: pd.DataFrame, first: dt.date, last: dt.date) -> pd.DataFrame:
    """Decisiones de ``[first, last]``, sin los intervalos posteriores a ``last``.

    Raises:
        ValueError: La tabla no tiene todas esas decisiones.
    """
    day = table["timestamp_local"].dt.tz_localize(None).dt.normalize()
    cut = table[table["decision_date"].between(pd.Timestamp(first), pd.Timestamp(last)) & (day <= pd.Timestamp(last))]
    if cut["decision_date"].nunique() != (last - first).days + 1:
        raise ValueError(f"Faltan decisiones entre {first} y {last}.")
    return cut.reset_index(drop=True)


def forecast_fingerprint(table: pd.DataFrame) -> str:
    """SHA-256 de las decisiones, los instantes y los pronósticos."""
    digest = hashlib.sha256()
    for name in ("decision_date", "timestamp_utc"):
        digest.update(pd.DatetimeIndex(table[name]).as_unit("ns").asi8.tobytes())
    digest.update(table[FORECAST].to_numpy(dtype=np.float64).tobytes())
    return digest.hexdigest()


class StoredForecaster:
    """``PriceForecaster`` que entrega lo que un modelo pronosticó en cada decisión.

    No mira ``history_df``: la causalidad se decidió al generar la tabla.

    Args:
        name: Nombre del modelo.
        table: Filas con ``decision_date``, ``timestamp_utc`` y ``forecast_usd_mwh``.
    """

    def __init__(self, name: str, table: pd.DataFrame) -> None:
        self.name = name
        stamps = pd.DatetimeIndex(table["timestamp_utc"]).as_unit("ns").asi8
        values = table[FORECAST].to_numpy(dtype=np.float64)
        self._decisions: Dict[dt.date, Tuple[np.ndarray, np.ndarray]] = {
            day.date(): (stamps[rows], values[rows]) for day, rows in table.groupby("decision_date").indices.items()
        }

    def predict(
        self, decision_ts: pd.Timestamp, target_timestamps: pd.DatetimeIndex, history_df: pd.DataFrame
    ) -> np.ndarray:
        """Ver ``PriceForecaster.predict``.

        Raises:
            ForecastError: La tabla no tiene esa decisión, o no todos sus intervalos.
        """
        day = decision_ts.tz_convert(TZ_LOCAL).date()
        stamps, values = self._decisions.get(day, (np.empty(0, dtype=np.int64), np.empty(0)))
        wanted = target_timestamps.as_unit("ns").asi8
        rows = np.searchsorted(stamps, wanted)
        if stamps.size == 0 or rows.max() >= stamps.size or not np.array_equal(stamps[rows], wanted):
            raise ForecastError(f"{self.name}: no hay un pronóstico guardado para toda la decisión del {day}.")
        return np.asarray(values[rows])
