"""Diagnóstico de corridas ya guardadas: ventanas, calendario, regret y concentración.

Solo opera sobre las series diarias; nunca vuelve a optimizar. Una ventana es un
recorte de la serie del rango completo: el desgaste ya viene devengado por día, así
que las sumas de un recorte no dependen de dónde empiece.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Dict, Final, List, NamedTuple, Sequence, Tuple

import numpy as np
import pandas as pd

Span = Tuple[dt.date, dt.date]

# Los 7 días posteriores al 2026-12-13 son CMg preliminar; el 2025-07-15 comienza el holdout de la Fase 4B
WINDOWS: Final[Dict[str, Span]] = {
    "861d": (dt.date(2024, 8, 12), dt.date(2026, 12, 20)),
    "854d": (dt.date(2024, 8, 12), dt.date(2026, 12, 13)),
    "524d": (dt.date(2025, 7, 15), dt.date(2026, 12, 20)),
    "517d": (dt.date(2025, 7, 15), dt.date(2026, 12, 13)),
}
SEASONS: Final[Dict[int, str]] = {1: "Q1 verano", 2: "Q2 otoño", 3: "Q3 invierno", 4: "Q4 primavera"}


class Period(NamedTuple):
    """Uno o más tramos de días contiguos.

    Attributes:
        kind: ``año``, ``trimestre`` o ``estación``.
        name: Etiqueta.
        spans: Primer y último día de cada tramo, en orden.
    """

    kind: str
    name: str
    spans: List[Span]


class RegretSplit(NamedTuple):
    """Partes que suman el regret de un modelo frente al techo.

    Attributes:
        volume: Menos energía descargada, al margen del techo.
        margin: Peor margen por MWh descargado: compra caro o vende barato.
        wear: Mayor desgaste (negativo si el modelo desgasta menos).
    """

    volume: np.ndarray
    margin: np.ndarray
    wear: np.ndarray


def cut_days(table: pd.DataFrame, first: dt.date, last: dt.date) -> pd.DataFrame:
    """Filas de los días ``[first, last]`` de una tabla con índice de fechas.

    Raises:
        ValueError: Rango invertido, o la tabla no tiene cada día exactamente una vez y en orden.
    """
    days = pd.date_range(first, last, freq="D")
    cut = table.loc[(table.index >= pd.Timestamp(first)) & (table.index <= pd.Timestamp(last))]
    if len(days) == 0 or len(cut) != len(days) or not (cut.index == days).all():
        raise ValueError(f"La tabla no tiene exactamente un registro por día entre {first} y {last}.")
    return cut


def calendar_periods(first: dt.date, last: dt.date) -> List[Period]:
    """Años, trimestres y estaciones de ``[first, last]``, recortados a ese rango.

    Una estación reúne el mismo trimestre de todos los años, cada uno como un tramo aparte.
    """
    days = pd.date_range(first, last, freq="D")

    def spans(key: pd.PeriodIndex) -> Dict[pd.Period, Span]:
        return {name: (group[0].date(), group[-1].date()) for name, group in days.groupby(key).items()}

    quarters = spans(days.to_period("Q"))
    seasons = {
        label: [span for quarter, span in quarters.items() if quarter.quarter == number]
        for number, label in SEASONS.items()
    }
    return [
        *(Period("año", str(year), [span]) for year, span in spans(days.to_period("Y")).items()),
        *(Period("trimestre", str(quarter), [span]) for quarter, span in quarters.items()),
        *(Period("estación", label, parts) for label, parts in seasons.items() if parts),
    ]


def split_regret(sums: np.ndarray) -> RegretSplit:
    """Descompone el regret a partir de sumas del período.

    Args:
        sums: Último eje: ingreso bruto, energía descargada y desgaste del techo,
            y los mismos tres del modelo.
    """
    gross_top, energy_top, wear_top, gross, energy, wear = np.moveaxis(sums, -1, 0)
    margin_top = gross_top / energy_top
    return RegretSplit((energy_top - energy) * margin_top, energy * margin_top - gross, wear - wear_top)


def top_days(n_days: int, fraction: float) -> int:
    """Número de días del ``fraction`` más extremo, redondeado hacia arriba."""
    return math.ceil(round(fraction * n_days, 9))


def top_sum(values: np.ndarray, days: Sequence[int], counts: np.ndarray) -> np.ndarray:
    """Suma de los días de mayor valor en cada réplica.

    Args:
        values: Una cifra por día.
        days: Cuántos días sumar; una columna del resultado por cada número.
        counts: Veces que aparece cada día, ``(réplicas, días)``; una fila de unos es la muestra original.
    """
    order = np.argsort(-values, kind="stable")
    drawn = np.cumsum(counts[:, order], axis=1)
    steps = -np.diff(values[order], append=0.0)  # suma por partes: evita diferenciar la matriz de réplicas
    return np.stack([np.minimum(drawn, limit) @ steps for limit in days], axis=-1)
