"""Pronóstico intradiario a 15 min: el day-ahead vigente más una corrección con lo último publicado.

En cada cuarto de hora ``t`` se conoce el precio hasta ``s = t - 1 - desfase``. El pronóstico del intervalo
``t + k - 1`` (``k = 1`` es el que se va a despachar) es

``max(0, DA(t + k - 1) + corrección_k(t))``,

donde ``DA`` es el ensemble de la Fase 4B.1 extendido por bloque horario y la corrección depende del **residuo**
``r(s) = precio(s) - DA(s)`` y de otras variables observables en ``s``.

Qué day-ahead está vigente
--------------------------
La Fase 4B.1 emite dos versiones para cada día ``d``: una usa precios hasta ``d-1`` y otra hasta ``d-2``. La primera
solo puede calcularse cuando ``d-1`` está publicado completo, es decir, a las 00:00 de ``d`` más el desfase. Hasta ese
momento rige la segunda. Sin desfase siempre rige la primera, y con 24 h siempre la segunda.

Todo se indexa por posición en la grilla UTC de 15 min, que no tiene saltos: restar cuartos es exacto también en los
días de 23 y 25 horas.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from dataclasses import dataclass
from typing import Final, Literal, Mapping, NamedTuple, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from data.schema import HOUR, TZ_LOCAL, local_day_start_utc
from forecasting.interface import ForecastError

QUARTERS: Final[int] = 4
DAY_QUARTERS: Final[int] = 96
MAX_AHEAD: Final[int] = 2 * DAY_QUARTERS + QUARTERS  # dos días locales, uno de ellos de 25 horas
HORIZONS: Final[Tuple[int, ...]] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 144)  # cuartos adelante
GEOMETRIC_FIT: Final[int] = 32  # el decaimiento único se ajusta a las primeras 8 horas, donde hay señal
LEVEL_QUARTERS: Final[int] = 4  # la media de la última hora mide el nivel; el resto es el pico del último cuarto

Decay = Literal["geometrico", "por_horizonte", "nivel_y_pico"]
ONE_DAY: Final[dt.timedelta] = dt.timedelta(days=1)


# ---------------------------------------------------------------------------
# Day-ahead vigente
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DayAheadBase:
    """Las dos versiones del pronóstico day-ahead sobre la grilla de 15 min.

    Attributes:
        index: Inicio de cada cuarto de hora (UTC), desde la primera decisión.
        starts: Posición en que comienza cada día local, más el fin del último.
        paths: Versión -> ``(días, MAX_AHEAD)``: pronóstico emitido para ``[d, d+1]``; NaN pasado su fin. La versión 0
            usa precios hasta ``d-1`` y la 1 hasta ``d-2``.
        lag_quarters: Desfase de publicación.
    """

    index: pd.DatetimeIndex
    starts: np.ndarray
    paths: Tuple[np.ndarray, np.ndarray]
    lag_quarters: int

    @property
    def day(self) -> np.ndarray:
        """Número de día local de cada posición."""
        return np.repeat(np.arange(self.starts.size - 1), np.diff(self.starts))

    @property
    def version(self) -> np.ndarray:
        """Versión vigente al decidir en cada posición."""
        into_day = np.arange(len(self.index)) - self.starts[self.day]
        return np.where((self.lag_quarters < DAY_QUARTERS) & (into_day >= self.lag_quarters), 0, 1)

    def own(self, version: int) -> np.ndarray:
        """Pronóstico de cada posición emitido ese mismo día por esa versión: la referencia del residuo."""
        day = self.day
        return np.asarray(self.paths[version][day, np.arange(day.size) - self.starts[day]])

    def ahead(self, positions: np.ndarray, horizon: int) -> np.ndarray:
        """Pronóstico vigente en ``positions`` para ``horizon`` cuartos adelante; NaN si excede ``d+1``."""
        day = self.day[positions]
        offset = positions + horizon - 1 - self.starts[day]
        inside = offset < MAX_AHEAD
        rows = np.where(inside, offset, 0)
        chosen = np.where(self.version[positions] == 0, self.paths[0][day, rows], self.paths[1][day, rows])
        return np.where(inside, chosen, np.nan)

    def last_visible(self, positions: np.ndarray) -> np.ndarray:
        """Último cuarto publicado al decidir en ``positions``; negativo si es anterior a la grilla."""
        return np.asarray(positions - 1 - self.lag_quarters)


def day_ahead_base(tables: Mapping[int, pd.DataFrame], info_lag_hours: int, column: str) -> DayAheadBase:
    """Arma la base a partir de los pronósticos rolling de la Fase 4B.1.

    Args:
        tables: Desfase con que se emitió (0 y 24) -> filas con ``decision_date``, ``timestamp_utc`` y el pronóstico.
        info_lag_hours: Desfase de publicación del precio, entre 0 y 24 horas.
        column: Columna del pronóstico.

    Raises:
        ValueError: Desfase fuera de rango, o las tablas no cubren las mismas decisiones.
    """
    if not 0 <= info_lag_hours <= 24:
        raise ValueError("El desfase debe estar entre 0 y 24 horas.")
    days = [pd.DatetimeIndex(tables[lag]["decision_date"].unique()) for lag in (0, 24)]
    if not days[0].equals(days[1]):
        raise ValueError("Las dos versiones del pronóstico no cubren las mismas decisiones.")
    first, last = days[0][0].date(), days[0][-1].date()
    limits = [local_day_start_utc(first + number * ONE_DAY) for number in range((last - first).days + 2)]
    index = pd.date_range(limits[0], limits[-1], freq=HOUR / QUARTERS, inclusive="left")
    starts = np.array([int((limit - limits[0]) / (HOUR / QUARTERS)) for limit in limits])
    paths = tuple(_expanded(tables[lag], column, pd.DatetimeIndex(limits), first) for lag in (0, 24))
    return DayAheadBase(index, starts, (paths[0], paths[1]), QUARTERS * info_lag_hours)


def _expanded(table: pd.DataFrame, column: str, limits: pd.DatetimeIndex, first: dt.date) -> np.ndarray:
    """Pronóstico horario de cada decisión, repetido en sus cuatro cuartos."""
    day = (pd.DatetimeIndex(table["decision_date"]) - pd.Timestamp(first)).days.to_numpy()
    hour = ((pd.DatetimeIndex(table["timestamp_utc"]) - limits[day]) / HOUR).to_numpy().astype(np.int64)
    out = np.full((len(limits) - 1, MAX_AHEAD), np.nan)
    values = table[column].to_numpy(dtype=np.float64)
    for quarter in range(QUARTERS):
        out[day, QUARTERS * hour + quarter] = values
    return out


# ---------------------------------------------------------------------------
# Residuo observable
# ---------------------------------------------------------------------------
class Observed(NamedTuple):
    """Lo que se sabe del residuo al decidir en cada posición; NaN donde falta historia.

    Attributes:
        last: Residuo del último cuarto publicado, contra la versión del day-ahead vigente al decidir.
        level: Media de los últimos ``LEVEL_QUARTERS``.
    """

    last: np.ndarray
    level: np.ndarray


def trailing_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Media de cada valor y los ``window - 1`` anteriores; NaN hasta tener la ventana completa."""
    return pd.Series(values).rolling(window).mean().to_numpy()


def at(values: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """``values[positions]``, con NaN donde la posición es negativa."""
    return np.where(positions >= 0, values[np.maximum(positions, 0)], np.nan)


def observe(base: DayAheadBase, prices: np.ndarray) -> Observed:
    """Residuos visibles en cada decisión.

    Args:
        base: Day-ahead vigente.
        prices: Precio realizado sobre ``base.index``.
    """
    seen, version = base.last_visible(np.arange(len(base.index))), base.version
    last, level = [], []
    for number in (0, 1):
        residual = prices - base.own(number)
        last.append(at(residual, seen))
        level.append(at(trailing_mean(residual, LEVEL_QUARTERS), seen))
    return Observed(*(np.where(version == 0, *pair) for pair in (last, level)))


# ---------------------------------------------------------------------------
# Decaimiento del residuo
# ---------------------------------------------------------------------------
class DecayModel(NamedTuple):
    """Corrección lineal en lo observado.

    Attributes:
        kind: ``geometrico`` (``phi ** antigüedad``), ``por_horizonte`` (un coeficiente libre por horizonte) o
            ``nivel_y_pico`` (uno para el nivel de la última hora y otro para lo que el último cuarto se aparta de él).
        weights: ``(horizontes, 2)``: peso del nivel y peso del pico, donde el pico es ``último - nivel``.
        phi: Solo en ``geometrico``: decaimiento por cuarto de hora.
    """

    kind: Decay
    weights: np.ndarray
    phi: float = float("nan")

    def corrections(self, observed: Observed) -> np.ndarray:
        """Corrección [USD/MWh] de cada decisión y horizonte de ``HORIZONS``; cero donde falta historia."""
        parts = np.column_stack([observed.level, observed.last - observed.level])
        return np.nan_to_num(parts @ self.weights.T)


def fit_decay(kind: Decay, base: DayAheadBase, prices: np.ndarray, known: int) -> DecayModel:
    """Ajusta por mínimos cuadrados cómo se traspasa el residuo observado al error futuro del day-ahead.

    Args:
        kind: Familia.
        base: Day-ahead vigente.
        prices: Precio realizado sobre ``base.index``.
        known: Posición desde la cual ningún precio puede usarse.

    Raises:
        ValueError: No hay decisiones con historia antes de ``known``.
    """
    observed = observe(base, np.where(np.arange(prices.size) < known, prices, np.nan))
    pairs = []
    for horizon in HORIZONS:
        positions = np.arange(max(known - horizon + 1, 0))
        error = prices[positions + horizon - 1] - base.ahead(positions, horizon)
        table = np.column_stack([observed.level[positions], observed.last[positions], error])
        pairs.append(table[np.isfinite(table).all(axis=1)])
    if min(len(pair) for pair in pairs) < 2 * DAY_QUARTERS:
        raise ValueError("No hay historia suficiente para calibrar el decaimiento.")
    if kind == "nivel_y_pico":
        return DecayModel(kind, np.array([
            np.linalg.lstsq(np.column_stack([pair[:, 0], pair[:, 1] - pair[:, 0]]), pair[:, 2])[0] for pair in pairs]))
    cross, square = (np.array([(pair[:, 1] * pair[:, column]).sum() for pair in pairs]) for column in (2, 1))
    if kind == "por_horizonte":
        return DecayModel(kind, np.repeat((cross / square)[:, None], 2, axis=1))
    age = np.array(HORIZONS) + base.lag_quarters
    near = np.array(HORIZONS) <= GEOMETRIC_FIT

    def loss(phi: float) -> float:
        weight = phi ** age[near]
        return float((weight**2 * square[near] - 2.0 * weight * cross[near]).sum() / square[near].sum())

    phi = float(minimize_scalar(loss, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-6}).x)
    return DecayModel(kind, np.repeat((phi**age)[:, None], 2, axis=1), phi)


# ---------------------------------------------------------------------------
# Pronosticador
# ---------------------------------------------------------------------------
class IntradayForecaster:
    """``PriceForecaster`` de 15 min: day-ahead vigente más la corrección de cada decisión, interpolada por horizonte.

    No mira ``history_df``: qué se podía usar se decidió al calcular las correcciones.

    Args:
        name: Nombre del pronóstico.
        base: Day-ahead vigente.
        corrections: ``(posiciones, horizontes)`` [USD/MWh].
        horizons: Cuartos adelante de cada columna.
    """

    def __init__(
        self, name: str, base: DayAheadBase, corrections: np.ndarray, horizons: Sequence[int] = HORIZONS
    ) -> None:
        if corrections.shape != (len(base.index), len(horizons)):
            raise ValueError("Debe haber una corrección por decisión y horizonte.")
        self.name = name
        self._first = base.index[0]
        self._starts, self._paths, self._day, self._version = base.starts, base.paths, base.day, base.version
        self._corrections, self._horizons = corrections, np.asarray(horizons, dtype=np.float64)
        self._ahead = np.arange(1.0, MAX_AHEAD + 1.0)

    def predict(
        self, decision_ts: pd.Timestamp, target_timestamps: pd.DatetimeIndex, history_df: pd.DataFrame
    ) -> np.ndarray:
        """Ver ``PriceForecaster.predict``.

        Raises:
            ForecastError: La decisión está fuera de la grilla, o el horizonte excede ``d+1``.
        """
        position = int((decision_ts - self._first) / (HOUR / QUARTERS))
        size = len(target_timestamps)
        if not 0 <= position < self._day.size or target_timestamps[0] != decision_ts:
            raise ForecastError(f"{self.name}: no hay pronóstico para decidir en {decision_ts.tz_convert(TZ_LOCAL)}.")
        day = self._day[position]
        offset = position - self._starts[day]
        path = self._paths[self._version[position]][day, offset : offset + size]
        if path.size != size:
            raise ForecastError(f"{self.name}: el horizonte pasa del día siguiente a {decision_ts}.")
        correction = np.interp(self._ahead[:size], self._horizons, self._corrections[position])
        return np.asarray(np.maximum(path + correction, 0.0))


def intraday_fingerprint(base: DayAheadBase, corrections: np.ndarray, horizons: Sequence[int] = HORIZONS) -> str:
    """SHA-256 del day-ahead vigente y de las correcciones: identifica el pronóstico completo."""
    digest = hashlib.sha256(base.index.as_unit("ns").asi8[[0, -1]].tobytes())
    for values in (*base.paths, base.version, corrections, np.asarray(horizons)):
        digest.update(np.ascontiguousarray(values, dtype=np.float64).tobytes())
    return digest.hexdigest()


def realized(quarter: pd.Series, base: DayAheadBase) -> np.ndarray:
    """Precio de 15 min sobre la grilla de la base; NaN en lo que la serie aún no trae."""
    return np.asarray(quarter.reindex(base.index).to_numpy(dtype=np.float64))

