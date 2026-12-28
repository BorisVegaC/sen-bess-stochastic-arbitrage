"""Nowcast de LightGBM a 15 min: corrige el day-ahead vigente en las próximas horas con lo último publicado.

Un solo modelo por barra y desfase predice todos los horizontes, con el horizonte como variable. Aprende lo que le
falta a la corrección lineal (``DecayModel``): cuándo un pico se revierte antes o después de lo normal, según la hora,
la rampa y la volatilidad recientes. Pasado el último horizonte ajustado la corrección se desvanece hasta el day-ahead.

Cada ajuste usa solo precios ya publicados en su fecha programada y sirve hasta el siguiente, de modo que el pronóstico
de una decisión no depende de dónde comenzó el recorrido.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Final, List, NamedTuple, Tuple

import lightgbm as lgb
import numpy as np

from data.schema import TZ_LOCAL
from forecasting.boosting import fit_boosting
from forecasting.holidays_cl import is_non_working
from forecasting.intraday import (
    DAY_QUARTERS,
    HORIZONS,
    ONE_DAY,
    QUARTERS,
    DayAheadBase,
    DecayModel,
    at,
    observe,
    trailing_mean,
)

FEATURES: Final[Tuple[str, ...]] = (
    "hora", "cuarto", "horizonte", "residuo", "residuo_1h", "residuo_4h", "precio", "rampa_15min", "rampa_1h",
    "desv_2h", "ceros_4h", "da_objetivo", "da_cambio", "residuo_dia_previo", "no_laborable",
)


@dataclass(frozen=True)
class NowcastConfig:
    """Parámetros del nowcast.

    Attributes:
        longest: Último horizonte ajustado [cuartos]; más allá se empalma con el day-ahead.
        num_leaves: Hojas por árbol.
        recalibration_days: Cada cuántos días se reajusta.
    """

    longest: int = 16
    num_leaves: int = 15
    recalibration_days: int = 28

    @property
    def horizons(self) -> Tuple[int, ...]:
        return tuple(horizon for horizon in HORIZONS if horizon <= self.longest)


class Clock(NamedTuple):
    """Calendario local de cada posición de la grilla."""

    hour: np.ndarray
    quarter: np.ndarray
    non_working: np.ndarray


def clock(base: DayAheadBase) -> Clock:
    """Hora, cuarto y tipo de día de cada posición."""
    local = base.index.tz_convert(TZ_LOCAL)
    flags = is_non_working([local[0].date() + number * ONE_DAY for number in range(base.starts.size - 1)])
    return Clock(local.hour.to_numpy(), local.minute.to_numpy() // 15, flags[base.day])


class NowcastData:
    """Variables de todas las decisiones de una celda, calculadas de una vez.

    Args:
        base: Day-ahead vigente.
        prices: Precio realizado sobre ``base.index``; NaN en lo no disponible.
        decay: Corrección lineal que el modelo completa.
    """

    def __init__(self, base: DayAheadBase, prices: np.ndarray, decay: DecayModel) -> None:
        self.base, self.prices, self.clock = base, prices, clock(base)
        everywhere = np.arange(prices.size)
        self._seen, version = base.last_visible(everywhere), base.version
        observed = observe(base, prices)
        self.linear = decay.corrections(observed)
        residual = [prices - base.own(number) for number in (0, 1)]
        self._residual = np.where(version == 0, *residual)
        self._by_version = residual
        four = np.where(version == 0, *(at(trailing_mean(values, 4 * QUARTERS), self._seen) for values in residual))
        own = np.where(version == 0, *(at(base.own(number), self._seen) for number in (0, 1)))
        price, zero = at(prices, self._seen), np.where(np.isnan(prices), np.nan, prices <= 0.0)
        mean, square = trailing_mean(prices, 2 * QUARTERS), trailing_mean(prices**2, 2 * QUARTERS)
        self._state = np.column_stack([
            observed.last, observed.level, four, price, price - at(prices, self._seen - 1),
            price - at(prices, self._seen - QUARTERS), at(np.sqrt(np.maximum(square - mean**2, 0.0)), self._seen),
            at(trailing_mean(zero, 4 * QUARTERS), self._seen),
        ])
        self._own_seen = own

    def table(self, positions: np.ndarray, horizon: int) -> np.ndarray:
        """Variables de esas decisiones para un horizonte, en el orden de ``FEATURES``."""
        target = positions + horizon - 1
        inside = np.minimum(target, self.prices.size - 1)
        ahead = self.base.ahead(positions, horizon)
        back = -(-(target - self._seen[positions]) // DAY_QUARTERS) * DAY_QUARTERS  # el mismo cuarto, último visible
        version = self.base.version[positions]
        previous = np.where(version == 0, *(at(values, target - back) for values in self._by_version))
        return np.column_stack([
            self.clock.hour[inside], self.clock.quarter[inside], np.full(positions.size, horizon),
            self._state[positions], ahead, ahead - self._own_seen[positions], previous,
            self.clock.non_working[inside],
        ])

    def error(self, positions: np.ndarray, horizon: int) -> np.ndarray:
        """Lo que le falta a la corrección lineal para acertar; es el objetivo del ajuste."""
        column = HORIZONS.index(horizon)
        actual = self.prices[positions + horizon - 1]
        return np.asarray(actual - self.base.ahead(positions, horizon) - self.linear[positions, column])


def fit_nowcast(data: NowcastData, config: NowcastConfig, known: int) -> lgb.Booster:
    """Ajusta el modelo con decisiones y objetivos anteriores a la posición ``known``."""
    tables: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    for horizon in config.horizons:
        positions = np.arange(max(known - horizon + 1, 0))
        table, error = data.table(positions, horizon), data.error(positions, horizon)
        valid = np.isfinite(error) & np.isfinite(table[:, 3])
        tables.append(table[valid])
        targets.append(error[valid])
    rows_per_hour = QUARTERS * len(config.horizons)
    return fit_boosting(np.vstack(tables), np.concatenate(targets), "l2", config.num_leaves, rows_per_hour)


def nowcast_corrections(
    data: NowcastData, config: NowcastConfig, refit_day: int, days: Tuple[int, int]
) -> np.ndarray:
    """Correcciones de las decisiones de ``days``, con el modelo ajustado al comenzar ``refit_day``.

    Args:
        data: Variables de la celda.
        config: Parámetros.
        refit_day: Número de día del ajuste.
        days: Primer y último día (inclusive) que usan ese ajuste.

    Returns:
        ``(decisiones, horizontes de HORIZONS)`` [USD/MWh]; cero en los horizontes no ajustados.
    """
    starts, base = data.base.starts, data.base
    model = fit_nowcast(data, config, int(starts[refit_day]) - base.lag_quarters)
    positions = np.arange(starts[days[0]], starts[days[1] + 1])
    out = np.zeros((positions.size, len(HORIZONS)))
    for column, horizon in enumerate(config.horizons):
        learned = np.asarray(model.predict(data.table(positions, horizon)))
        out[:, column] = data.linear[positions, column] + learned
    return np.nan_to_num(out)


def refit_schedule(first: int, last: int, anchor: int, every: int) -> Dict[int, Tuple[int, int]]:
    """Día de ajuste -> primer y último día que lo usan, para las decisiones ``[first, last]``.

    Args:
        first, last: Números de día.
        anchor: Un día en que toca ajustar (los demás están a múltiplos de ``every``).
        every: Días entre ajustes.
    """
    blocks: Dict[int, Tuple[int, int]] = {}
    for day in range(first, last + 1):
        refit = day - (day - anchor) % every
        blocks[refit] = (blocks.get(refit, (day, day))[0], day)
    return blocks


def nowcast_block(
    base: DayAheadBase, prices: np.ndarray, decay: DecayModel, config: NowcastConfig, refit_day: int,
    days: Tuple[int, int],
) -> np.ndarray:
    """``nowcast_corrections`` a partir de los datos de la celda (apta para un proceso hijo)."""
    return nowcast_corrections(NowcastData(base, prices, decay), config, refit_day, days)
