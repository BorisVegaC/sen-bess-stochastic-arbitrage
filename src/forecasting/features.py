"""Variables causales de los modelos day-ahead: precios rezagados, resúmenes diarios y calendario.

La **brecha** es la distancia en días entre el día objetivo y el último día que se puede usar. Si se decide
a las 00:00 de ``d``:

===========  ==============  ================  ==========================
Desfase      Objetivo        Brecha            Días que entran
===========  ==============  ================  ==========================
0 h          ``d``           1                 ``d-1, d-2, d-3, d-7``
0 h          ``d+1``         2                 ``d-1, d-2, d-3, d-6, d-7``
24 h         ``d``           2                 ``d-2, d-3, d-4, d-7, d-8``
24 h         ``d+1``         3                 ``d-2, d-3, d-4, d-6, d-7``
===========  ==============  ================  ==========================

Ninguna función de este módulo recibe el instante de decisión: ``DailyPrices`` ya viene cortada en el último
día utilizable y pedir uno posterior es un error, no un valor.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Final, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from data.schema import CMG_COLUMN
from forecasting.holidays_cl import is_non_working
from forecasting.interface import InsufficientHistoryError
from forecasting.local_slots import MINUTES_PER_DAY, ONE_DAY, local_dates, slot_codes
from forecasting.transforms import PriceTransform

CROSS_COLUMN: Final[str] = "cmg_cruzado_usd_mwh"  # precio de la otra barra, en la misma historia ya truncada
HOURS: Final[int] = 24
WEEK: Final[int] = 7
BLOCK_HOURS: Final[int] = 3
DAYS_PER_YEAR: Final[float] = 365.25


# ---------------------------------------------------------------------------
# Precios por día y slot
# ---------------------------------------------------------------------------
class DailyPrices(NamedTuple):
    """Precios publicados, una fila por día local y una columna por slot (24 horas o 96 cuartos).

    La segunda pasada de la hora repetida de otoño no se usa.

    Attributes:
        first_day: Día de la primera fila.
        observed: NaN donde el slot no existe (00:00 al partir el horario de verano) o no está publicado.
        filled: Con esos huecos tomados del mismo slot del día previo más cercano.
    """

    first_day: dt.date
    observed: np.ndarray
    filled: np.ndarray

    def position(self, day: dt.date) -> int:
        """Fila de ``day``; puede ser posterior a la última."""
        return (day - self.first_day).days

    def day(self, position: int) -> dt.date:
        return self.first_day + int(position) * ONE_DAY

    def past(self, targets: np.ndarray, lag: int) -> np.ndarray:
        """Precios de ``lag`` días antes de cada día objetivo.

        Raises:
            InsufficientHistoryError: Alguno es anterior a la historia o posterior al último día utilizable.
        """
        rows = np.asarray(targets) - lag
        if rows.min() < 0 or rows.max() >= len(self.filled):
            raise InsufficientHistoryError(
                f"Se pidió un día entre {self.day(rows.min())} y {self.day(rows.max())}; los utilizables van de "
                f"{self.first_day} a {self.day(len(self.filled) - 1)}."
            )
        return np.asarray(self.filled[rows])


def daily_prices(history_df: pd.DataFrame, last_day: dt.date, column: str = CMG_COLUMN) -> DailyPrices:
    """Ordena por día y slot los precios visibles hasta ``last_day``; lo posterior se descarta.

    A un día le puede faltar como máximo una hora: la que no existe al partir el horario de verano o, con 24 h
    de desfase, la que aún no se publica al día siguiente de ese cambio.

    Raises:
        InsufficientHistoryError: No hay días hasta ``last_day``, o a alguno le falta más de una hora.
    """
    index = pd.DatetimeIndex(history_df.index)
    if len(index) < 2:
        raise InsufficientHistoryError("No hay historia visible en el instante de decisión.")
    minutes = int((index[1] - index[0]) / pd.Timedelta(minutes=1))
    codes, dates = slot_codes(index), local_dates(index)
    first = dates[0] if codes[0] == 0 else dates[0] + np.timedelta64(1, "D")  # un primer día parcial no sirve
    rows = (dates - first).astype(np.int64)
    n_days = (last_day - first.item()).days + 1
    keep = (codes < MINUTES_PER_DAY) & (rows >= 0) & (rows < n_days)
    if n_days < 1 or not keep.any():
        raise InsufficientHistoryError(f"La historia visible no llega hasta el {last_day}.")
    observed = np.full((n_days, MINUTES_PER_DAY // minutes), np.nan)
    observed[rows[keep], codes[keep] // minutes] = history_df[column].to_numpy(dtype=np.float64)[keep]
    absent = np.isnan(observed).sum(axis=1)
    if absent[0] > 0 or absent.max() * minutes > 60:
        worst = first.item() + int(np.argmax(absent)) * ONE_DAY
        raise InsufficientHistoryError(f"Al {worst} le faltan {absent.max() * minutes / 60:g} horas de precios.")
    return DailyPrices(first.item(), observed, pd.DataFrame(observed).ffill().to_numpy())


# ---------------------------------------------------------------------------
# Qué días entran
# ---------------------------------------------------------------------------
def publication_gap(info_lag_hours: int) -> int:
    """Días entre el de decisión y el último utilizable: 1 sin desfase, 2 con 24 h.

    Un desfase que no es múltiplo de 24 h deja un día a medio publicar, que tampoco se usa.
    """
    return 1 + math.ceil(info_lag_hours / HOURS)


def lag_days(gap: int) -> Tuple[int, ...]:
    """Rezagos, en días desde el objetivo: los tres más recientes y los de una semana atrás. Todos ``>= gap``."""
    weekly = (WEEK,) if gap == 1 else (WEEK, WEEK + 1)
    return tuple(sorted({gap, gap + 1, gap + 2, *(lag for lag in weekly if lag >= gap)}))


def summary_days(gap: int) -> Tuple[int, ...]:
    """Rezagos de los que se resume el día completo."""
    return tuple(sorted({gap, gap + 1, max(gap, WEEK)}))


def history_needed(gap: int) -> int:
    """Días previos que necesita un objetivo."""
    return max(*lag_days(gap), gap + WEEK - 1)


# ---------------------------------------------------------------------------
# Bloques de variables
# ---------------------------------------------------------------------------
def summarize_days(prices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Media, desviación, mínimo, máximo, P10, P90 y spread de cada día; aparte, su fracción de precios cero."""
    p10, p90 = np.quantile(prices, [0.1, 0.9], axis=1)
    levels = (prices.mean(axis=1), prices.std(axis=1), prices.min(axis=1), prices.max(axis=1), p10, p90, p90 - p10)
    return np.column_stack(levels), (prices == 0.0).mean(axis=1, keepdims=True)


def _in_blocks(prices: np.ndarray, hours: int) -> np.ndarray:
    """Media de cada bloque de ``hours`` horas."""
    return np.asarray(prices.reshape(len(prices), HOURS // hours, -1).mean(axis=2))


def weekly_mean(prices: DailyPrices, targets: np.ndarray, gap: int) -> np.ndarray:
    """Media por slot de los 7 últimos días utilizables."""
    return np.asarray(np.mean([prices.past(targets, gap + offset) for offset in range(WEEK)], axis=0))


def _annual_cycle(days: Sequence[dt.date]) -> np.ndarray:
    angle = 2.0 * np.pi * np.array([day.timetuple().tm_yday for day in days]) / DAYS_PER_YEAR
    return np.column_stack([np.sin(angle), np.cos(angle)])


def linear_features(
    prices: DailyPrices,
    cross: Optional[DailyPrices],
    targets: np.ndarray,
    gap: int,
    with_weekly_mean: bool,
    transform: PriceTransform,
) -> Tuple[np.ndarray, np.ndarray]:
    """Regresores de LEAR.

    Args:
        prices: Precios de la barra.
        cross: Precios de la otra barra, o ``None`` si no entra.
        targets: Filas de los días objetivo.
        gap: Brecha.
        with_weekly_mean: Agrega el perfil medio de los 7 últimos días.
        transform: Se aplica a todo lo que se mide en USD/MWh.

    Returns:
        Los comunes a todos los slots, ``(días, variables)``: 24 medias horarias de cada rezago, resúmenes y
        calendario. Aparte, los propios de cada slot, ``(slots, días, variables)``: con precios de 15 min, los
        rezagos de ese mismo cuarto; con precios horarios no hay, porque ya están entre los comunes.
    """
    lags = [prices.past(targets, lag) for lag in lag_days(gap)]
    if with_weekly_mean:
        lags.append(weekly_mean(prices, targets, gap))
    levels, plain = [_in_blocks(day, 1) for day in lags], []
    sources = [prices.past(targets, lag) for lag in summary_days(gap)]
    if cross is not None:
        recent = cross.past(targets, gap)
        levels.append(_in_blocks(recent, 1))
        sources.append(recent)
    for source in sources:
        summary, zeros = summarize_days(source)
        levels.append(summary)
        plain.append(zeros)
    days = [prices.day(position) for position in targets]
    plain += [np.eye(WEEK)[[day.weekday() for day in days]], is_non_working(days)[:, None], _annual_cycle(days)]
    own = np.stack(lags, axis=-1).swapaxes(0, 1) if prices.filled.shape[1] > HOURS else np.empty((HOURS, len(days), 0))
    return np.hstack([transform.forward(np.hstack(levels)), *plain]), transform.forward(own)


def tree_features(prices: DailyPrices, cross: Optional[DailyPrices], targets: np.ndarray, gap: int) -> np.ndarray:
    """Variables de LightGBM: una fila por día objetivo y slot, con la hora en la primera columna (categórica).

    Los árboles no notan una transformación monótona de sus variables, así que van en USD/MWh. La forma del día
    (desviación de su media y rango del slot) va explícita, porque un árbol no resta columnas.
    """
    n_days, slots = len(targets), prices.filled.shape[1]
    per_hour = slots // HOURS
    hour, part = np.divmod(np.arange(slots), per_hour)
    recent, average = prices.past(targets, gap), weekly_mean(prices, targets, gap)
    by_slot = [np.tile(hour, (n_days, 1)), *(prices.past(targets, lag) for lag in lag_days(gap)), average,
               np.std([prices.past(targets, gap + offset) for offset in range(WEEK)], axis=0),
               np.roll(recent, 1, axis=1), np.roll(recent, -1, axis=1)]
    for table in (recent, average):
        by_slot += [table - table.mean(axis=1, keepdims=True), rankdata(table, axis=1)]
    if per_hour > 1:
        by_slot += [np.tile(part, (n_days, 1)), np.repeat(_in_blocks(recent, 1), per_hour, axis=1)]
    by_day: List[np.ndarray] = [np.hstack(summarize_days(prices.past(targets, lag))) for lag in summary_days(gap)]
    by_day.append(_in_blocks(recent, BLOCK_HOURS))
    if cross is not None:
        other = cross.past(targets, gap)
        by_slot += [other, weekly_mean(cross, targets, gap)]
        by_day += [np.hstack(summarize_days(other)), _in_blocks(other, BLOCK_HOURS)]
    days = [prices.day(position) for position in targets]
    by_day += [np.array([[day.weekday()] for day in days]), is_non_working(days)[:, None], _annual_cycle(days)]
    return np.column_stack([*(table.ravel() for table in by_slot), np.repeat(np.hstack(by_day), slots, axis=0)])


def slot_positions(target_timestamps: pd.DatetimeIndex, slots: int) -> np.ndarray:
    """Columna de cada intervalo objetivo; la segunda pasada de una hora repetida usa la misma que la primera."""
    minutes = MINUTES_PER_DAY // slots
    return np.asarray((slot_codes(target_timestamps) % MINUTES_PER_DAY) // minutes)
