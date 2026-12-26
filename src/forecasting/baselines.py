"""Pronósticos de referencia: persistencias y medias por slot local.

Con ``d`` = día de decisión, los donantes de cada día objetivo son:

==============  =====================  =====================
Modelo          Para ``d``             Para ``d+1``
==============  =====================  =====================
``persist_d1``  ``d-1``                ``d-1``
``persist_d7``  ``d-7``                ``d-6``
``sma_7d``      ``d-7..d-1``           ``d-7..d-1``
``dow_4w``      ``d-7, -14, -21, -28``  ``d-6, -13, -20, -27``
==============  =====================  =====================

Desfase de publicación (``info_lag_hours`` > 0): los días aún no publicados
completos salen de la ventana, sin reemplazarlos por otros más antiguos. Así
``sma_7d`` con 24 h promedia ``d-7..d-2``. ``persist_d1``, que quedaría sin
donante, usa el último día completo publicado (``d-2``).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Callable, Dict, Final, List

import numpy as np
import pandas as pd

from data.schema import CMG_COLUMN, TZ_LOCAL
from forecasting.local_slots import forecast_by_slot, last_complete_day, local_dates

# (día objetivo, día de decisión, último día completo publicado) -> días donantes
DonorRule = Callable[[dt.date, dt.date, dt.date], List[dt.date]]


def _days_before(day: dt.date, offsets: range) -> List[dt.date]:
    return [day - dt.timedelta(days=offset) for offset in offsets]


@dataclass(frozen=True)
class SlotMeanForecaster:
    """Media por slot local de los días donantes de cada día objetivo.

    Attributes:
        name: Identificador del modelo.
        donor_rule: Donantes de cada día objetivo.
    """

    name: str
    donor_rule: DonorRule

    def predict(
        self, decision_ts: pd.Timestamp, target_timestamps: pd.DatetimeIndex, history_df: pd.DataFrame
    ) -> np.ndarray:
        """Ver ``PriceForecaster.predict``.

        Raises:
            InsufficientHistoryError: Falta algún día donante.
        """
        decision_day = decision_ts.tz_convert(TZ_LOCAL).date()
        published = last_complete_day(history_df)
        targets: List[dt.date] = np.unique(local_dates(target_timestamps)).tolist()
        donors = {day: self.donor_rule(day, decision_day, published) for day in targets}
        return forecast_by_slot(history_df, target_timestamps, donors)


class PerfectForesight:
    """**No causal**: entrega el precio realizado. Solo para el techo ex-post."""

    name: Final[str] = "oracle_48h_oos"

    def __init__(self, prices: pd.DataFrame) -> None:
        self._prices = prices[CMG_COLUMN]

    def predict(
        self, decision_ts: pd.Timestamp, target_timestamps: pd.DatetimeIndex, history_df: pd.DataFrame
    ) -> np.ndarray:
        """Precio realizado de cada intervalo (ignora ``history_df``)."""
        return self._prices.loc[target_timestamps].to_numpy(dtype=np.float64)


SLOT_FORECASTERS: Final[Dict[str, SlotMeanForecaster]] = {
    model.name: model
    for model in (
        SlotMeanForecaster("persist_d1", lambda target, decision, published: [published]),
        SlotMeanForecaster("persist_d7", lambda target, decision, published: _days_before(target, range(7, 8))),
        SlotMeanForecaster(
            "sma_7d",
            lambda target, decision, published: [
                day for day in _days_before(decision, range(1, 8)) if day <= published
            ],
        ),
        SlotMeanForecaster("dow_4w", lambda target, decision, published: _days_before(target, range(7, 29, 7))),
    )
}
