"""Feriados legales nacionales de Chile entre el 2024-07-15 y el 2026-12-31.

Lista fija, contrastada el 2026-12-27 con calendarios publicados: CNN Chile (2024); CNN Chile, 24horas,
BioBioChile y Chilevisión (2025); Wikipedia, CNN Chile y 24horas (2026). Las fuentes de un mismo año
coinciden en todas las fechas. Quedan fuera los feriados regionales (7 de junio en Arica, 20 de agosto en
Chillán) y el bancario del 31 de diciembre. Los de elecciones caen en domingo, así que no cambian
``is_non_working``.

El calendario se conoce con años de anticipación: usarlo no mira el futuro.
"""

from __future__ import annotations

import datetime as dt
from typing import Final, FrozenSet, Sequence, Tuple

import numpy as np

COVERAGE: Final[Tuple[dt.date, dt.date]] = (dt.date(2024, 7, 15), dt.date(2026, 12, 31))
HOLIDAYS: Final[FrozenSet[dt.date]] = frozenset(
    dt.date(year, *(int(part) for part in day.split("-")))
    for year, days in {
        2024: "07-16 08-15 09-18 09-19 09-20 10-12 10-27 10-31 11-01 11-24 12-08 12-25",
        2025: "01-01 04-18 04-19 05-01 05-21 06-20 06-29 07-16 08-15 09-18 09-19 10-12 10-31 11-01 11-16 12-08 "
              "12-14 12-25",
        2026: "01-01 04-03 04-04 05-01 05-21 06-21 06-29 07-16 08-15 09-18 09-19 10-12 10-31 11-01 12-08 12-25",
    }.items()
    for day in days.split()
)


def is_non_working(days: Sequence[dt.date]) -> np.ndarray:
    """True los sábados, domingos y feriados.

    Raises:
        ValueError: Algún día está fuera de ``COVERAGE``.
    """
    if days and not (COVERAGE[0] <= min(days) and max(days) <= COVERAGE[1]):
        raise ValueError(f"Los feriados solo están verificados entre {COVERAGE[0]} y {COVERAGE[1]}.")
    return np.array([day.weekday() >= 5 or day in HOLIDAYS for day in days], dtype=bool)
