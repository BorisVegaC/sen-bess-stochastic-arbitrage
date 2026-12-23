"""Conteo rainflow ASTM E1049-85 (tres puntos) y costo de degradación por ciclos.

Convenciones
------------
* La serie es el SoC normalizado por ``E_nom`` y una profundidad ``delta`` = 1
  equivale a recorrer toda la capacidad nominal.
* ``count = 1.0`` es un ciclo completo (carga + descarga de profundidad
  ``delta``) y ``count = 0.5`` un medio ciclo residual.
* ``Phi(delta) = a * delta**b`` es la fracción de vida consumida por un ciclo
  **completo**; un medio ciclo consume ``Phi / 2``, sea de carga o descarga.

Series periódicas
-----------------
El conteo estándar deja medios ciclos residuales en los extremos. Si la
serie representa un perfil que se repite (``SoC_T = SoC_0``), E1049 indica
comenzar en un extremo máximo: así todo ciclo cierra. ``periodic=True`` aplica
esa rotación y es lo que corresponde comparar con un MILP de frontera cíclica.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, List, Literal, Protocol, Sequence, Tuple, Union

import numpy as np
import pandas as pd

Direction = Literal["charge", "discharge"]
SocSeries = Union[Sequence[float], np.ndarray, "pd.Series[float]"]

SOC_TOL: Final[float] = 1e-6


class FatigueParameters(Protocol):
    """Parámetros de fatiga que requiere el conteo (los cumple ``DegradationConfig``)."""

    @property
    def replacement_cost_usd_per_mwh(self) -> float: ...

    @property
    def stress_a(self) -> float: ...

    @property
    def stress_b(self) -> float: ...


@dataclass(frozen=True)
class Cycle:
    """Ciclo o medio ciclo contado.

    Attributes:
        depth: Profundidad ``delta`` (fracción de ``E_nom``).
        count: 1.0 (completo) o 0.5 (medio).
        start: Índice de inicio en la serie original.
        end: Índice de término en la serie original. En modo periódico puede
            ser menor que ``start`` si el tramo cruza la frontera.
        direction: Sentido del tramo contado; en un ciclo completo, el de su
            primera mitad.
    """

    depth: float
    count: float
    start: int
    end: int
    direction: Direction


@dataclass(frozen=True)
class RainflowResult:
    """Degradación por ciclos de una trayectoria de SoC.

    Attributes:
        cycles: Ciclos contados, en orden de cierre.
        equivalent_full_cycles: ``sum(count * depth)`` (base ``E_nom``).
        life_loss_fraction: ``sum(count * Phi(depth))``; 1.0 = fin de vida.
        cost_usd: ``R_rep * life_loss_fraction``.
        replacement_cost_usd: ``R_rep`` [USD] = costo por MWh * ``E_nom``.
    """

    cycles: Tuple[Cycle, ...]
    equivalent_full_cycles: float
    life_loss_fraction: float
    cost_usd: float
    replacement_cost_usd: float

    @property
    def n_full_cycles(self) -> int:
        """Cantidad de ciclos completos."""
        return sum(1 for c in self.cycles if c.count == 1.0)

    @property
    def n_half_cycles(self) -> int:
        """Cantidad de medios ciclos."""
        return sum(1 for c in self.cycles if c.count == 0.5)

    @property
    def max_depth(self) -> float:
        """Mayor profundidad observada (0 si no hay ciclos)."""
        return max((c.depth for c in self.cycles), default=0.0)


def _as_vector(series: SocSeries) -> np.ndarray:
    """Convierte a vector float64 y valida que sea 1D, finito y no vacío."""
    values = np.asarray(series, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("La serie debe ser 1D y no vacía.")
    if not np.isfinite(values).all():
        raise ValueError("La serie contiene NaN o infinitos.")
    return values


def reversal_indices(values: np.ndarray) -> np.ndarray:
    """Índices de los extremos locales, incluidos el primer y último punto.

    En una meseta se usa el primer punto que alcanza el extremo.
    """
    changes = np.flatnonzero(np.diff(values)) + 1  # descarta repeticiones consecutivas
    distinct = np.concatenate(([0], changes))
    if distinct.size < 3:
        return distinct
    slopes = np.sign(np.diff(values[distinct]))
    turning = np.flatnonzero(slopes[1:] != slopes[:-1]) + 1
    return distinct[np.concatenate(([0], turning, [distinct.size - 1]))]


def count_cycles(series: SocSeries, *, periodic: bool = False) -> List[Cycle]:
    """Cuenta ciclos con la regla de tres puntos de ASTM E1049-85 (§5.4.4).

    Args:
        series: Serie 1D (cualquier escala).
        periodic: Si True, la serie debe cerrar (último = primero) y se rota
            para comenzar en su máximo.

    Returns:
        Ciclos completos y medios ciclos residuales.

    Raises:
        ValueError: Serie inválida, o abierta con ``periodic=True``.
    """
    values = _as_vector(series)
    original = np.arange(values.size)
    if periodic and values.size > 1:
        if abs(values[-1] - values[0]) > SOC_TOL:
            raise ValueError("periodic=True exige que la serie termine donde comenzó.")
        n = values.size - 1
        original = np.roll(np.arange(n), -int(np.argmax(values[:n])))
        original = np.append(original, original[0])
        values = values[original]

    cycles: List[Cycle] = []

    def add(i: int, j: int, count: float) -> None:
        cycles.append(
            Cycle(
                depth=float(abs(values[j] - values[i])),
                count=count,
                start=int(original[i]),
                end=int(original[j]),
                direction="charge" if values[j] > values[i] else "discharge",
            )
        )

    stack: List[int] = []
    for point in reversal_indices(values):
        stack.append(int(point))
        while len(stack) >= 3:
            latest = abs(values[stack[-1]] - values[stack[-2]])
            previous = abs(values[stack[-2]] - values[stack[-3]])
            if latest < previous:
                break
            if len(stack) == 3:  # el rango previo contiene el punto inicial
                add(stack[0], stack[1], 0.5)
                del stack[0]
            else:
                add(stack[-3], stack[-2], 1.0)
                del stack[-3:-1]
    for i, j in zip(stack[:-1], stack[1:]):
        add(i, j, 0.5)
    return cycles


def compute_rainflow_degradation(
    soc_series: SocSeries,
    deg_config: FatigueParameters,
    e_nom_mwh: float,
    *,
    periodic: bool = False,
) -> RainflowResult:
    """Evalúa ``R_rep * sum(n_i * Phi(delta_i))`` sobre una trayectoria de SoC.

    Args:
        soc_series: SoC normalizado en ``[0, 1]`` relativo a ``E_nom``.
        deg_config: ``a``, ``b`` y costo de reemplazo [USD/MWh nominal].
        e_nom_mwh: Capacidad nominal [MWh].
        periodic: Ver ``count_cycles``.

    Raises:
        ValueError: SoC fuera de ``[0, 1]`` o parámetros inválidos.
    """
    values = _as_vector(soc_series)
    if values.min() < -SOC_TOL or values.max() > 1.0 + SOC_TOL:
        raise ValueError("El SoC debe estar normalizado en [0, 1] respecto de E_nom.")
    if not (np.isfinite(e_nom_mwh) and e_nom_mwh > 0.0):
        raise ValueError("e_nom_mwh debe ser finito y > 0.")
    if deg_config.stress_a < 0.0 or deg_config.stress_b <= 1.0:
        raise ValueError("Se requiere stress_a >= 0 y stress_b > 1 (función convexa).")
    cycles = count_cycles(values, periodic=periodic)
    depth = np.array([c.depth for c in cycles], dtype=np.float64)
    count = np.array([c.count for c in cycles], dtype=np.float64)
    loss = float(count @ (deg_config.stress_a * depth**deg_config.stress_b))
    replacement = deg_config.replacement_cost_usd_per_mwh * e_nom_mwh
    return RainflowResult(
        cycles=tuple(cycles),
        equivalent_full_cycles=float(count @ depth),
        life_loss_fraction=loss,
        cost_usd=replacement * loss,
        replacement_cost_usd=replacement,
    )
