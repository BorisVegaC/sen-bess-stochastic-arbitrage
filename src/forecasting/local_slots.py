"""Alineación de días pasados por slot local ``(hora, minuto, fold)``.

Un día local tiene 92, 96 o 100 cuartos, así que un desplazamiento posicional
(``shift(96)``) corre el perfil una hora después de cada cambio de hora. Aquí
cada intervalo se identifica por su reloj de pared y su pasada (``fold`` = 1 es
la segunda pasada de la hora repetida de otoño):

* **Objetivo de 92 cuartos** (inicio de DST): no tiene 00:00-00:45, así que ese
  bloque del donante no se usa.
* **Objetivo de 100 cuartos** (fin de DST): 23:00-23:45 ``fold=0`` usa el bloque
  del donante; ``fold=1`` usa el ``fold=1`` del donante si existe y, si no, ese
  mismo bloque.
* **Donante de 92 cuartos** para un objetivo que sí tiene 00:00-00:45: el slot
  lo aportan los demás donantes; si no hay ninguno, el día previo más cercano
  que lo tenga. Nunca se rellena con otra hora.

Solo se usan días locales **completos**: uno parcialmente publicado no aporta.
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, Final, Sequence

import numpy as np
import pandas as pd

from data.schema import CMG_COLUMN, TZ_LOCAL, compute_dst_repeated_flag, local_day_start_utc
from forecasting.interface import InsufficientHistoryError

ONE_DAY: Final[dt.timedelta] = dt.timedelta(days=1)
MINUTES_PER_DAY: Final[int] = 24 * 60


def slot_codes(index_utc: pd.DatetimeIndex) -> np.ndarray:
    """Minuto del día local de cada intervalo, más 1440 si es la segunda pasada.

    El código es único dentro de un día local de cualquier duración.
    """
    local = index_utc.tz_convert(TZ_LOCAL)
    minute = np.asarray(local.hour * 60 + local.minute, dtype=np.int64)
    return np.asarray(minute + MINUTES_PER_DAY * compute_dst_repeated_flag(index_utc))


def local_dates(index_utc: pd.DatetimeIndex) -> np.ndarray:
    """Fecha local de cada intervalo (``datetime64[D]``)."""
    return np.asarray(index_utc.tz_convert(TZ_LOCAL).tz_localize(None).to_numpy().astype("datetime64[D]"))


def last_complete_day(history_df: pd.DataFrame) -> dt.date:
    """Último día local cuyos intervalos están todos en la historia (continua)."""
    if len(history_df) < 2:
        raise InsufficientHistoryError("No hay historia visible en el instante de decisión.")
    end = history_df.index[-1] + (history_df.index[-1] - history_df.index[-2])
    day: dt.date = end.tz_convert(TZ_LOCAL).date()
    return day - ONE_DAY


def history_slice(history_df: pd.DataFrame, first: dt.date, last: dt.date) -> pd.Series:
    """Precios de los días locales ``[first, last]``.

    Raises:
        InsufficientHistoryError: La historia no los contiene completos.
    """
    published, start = last_complete_day(history_df), local_day_start_utc(first)
    if history_df.index[0] > start or last > published:
        seen = history_df.index[[0, -1]].tz_convert(TZ_LOCAL)
        raise InsufficientHistoryError(
            f"Historia insuficiente: se requieren completos los días {first} a {last}, y lo visible va de "
            f"{seen[0]:%Y-%m-%d %H:%M} a {seen[1]:%Y-%m-%d %H:%M}."
        )
    begin, end = (
        int(history_df.index.searchsorted(instant)) for instant in (start, local_day_start_utc(last + ONE_DAY))
    )
    return history_df[CMG_COLUMN].iloc[begin:end]


def day_profiles(history_df: pd.DataFrame, first: dt.date, last: dt.date) -> Dict[dt.date, np.ndarray]:
    """Perfil código de slot -> precio de cada día en ``[first, last]``; NaN donde el día no tiene el slot."""
    prices = history_slice(history_df, first, last)
    index = pd.DatetimeIndex(prices.index)
    table = np.full(((last - first).days + 1, 2 * MINUTES_PER_DAY), np.nan)
    table[(local_dates(index) - np.datetime64(first, "D")).astype(np.int64), slot_codes(index)] = prices.to_numpy()
    return {first + dt.timedelta(days=number): row for number, row in enumerate(table)}


def project_profile(profile: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Valor del donante en cada slot; la segunda pasada recurre a la primera si el donante no la tiene."""
    exact = profile[codes]
    return np.where(np.isnan(exact), profile[codes % MINUTES_PER_DAY], exact)


def mean_by_slot(
    history_df: pd.DataFrame, donors: Dict[dt.date, np.ndarray], codes: np.ndarray
) -> np.ndarray:
    """Media por slot sobre los perfiles donantes que lo tienen.

    Un slot ausente en todos (un único donante de 92 cuartos) se toma del día
    previo más cercano que lo tenga.

    Raises:
        InsufficientHistoryError: No queda historia de dónde tomar el slot.
    """
    rows = np.vstack([project_profile(profile, codes) for profile in donors.values()])
    present = ~np.isnan(rows)
    count = present.sum(axis=0)
    mean = np.asarray(np.where(present, rows, 0.0).sum(axis=0) / np.maximum(count, 1))
    missing, day = count == 0, max(donors)
    while missing.any():
        day -= ONE_DAY
        mean[missing] = project_profile(day_profiles(history_df, day, day)[day], codes[missing])
        missing = np.isnan(mean)
    return mean


def forecast_by_slot(
    history_df: pd.DataFrame, target_timestamps: pd.DatetimeIndex, donors_by_day: Dict[dt.date, Sequence[dt.date]]
) -> np.ndarray:
    """Pronostica cada día objetivo con la media por slot de sus días donantes.

    Raises:
        InsufficientHistoryError: Algún día objetivo sin donantes, o donantes
            que la historia no contiene completos.
    """
    if not all(donors_by_day.values()):
        raise InsufficientHistoryError("Ningún día donante está publicado completo en el instante de decisión.")
    every = [day for donors in donors_by_day.values() for day in donors]
    profiles = day_profiles(history_df, min(every), max(every))
    dates, codes = local_dates(target_timestamps), slot_codes(target_timestamps)
    out = np.full(len(target_timestamps), np.nan)
    for day, donors in donors_by_day.items():
        rows = dates == np.datetime64(day, "D")
        out[rows] = mean_by_slot(history_df, {donor: profiles[donor] for donor in donors}, codes[rows])
    return out
