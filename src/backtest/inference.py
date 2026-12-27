"""Inferencia sobre series diarias: bootstrap estacionario y test de media con varianza HAC.

* **Bootstrap.** Los días se remuestrean en bloques contiguos (Politis y Romano,
  1994). Una réplica se guarda como el número de veces que aparece cada día, y
  esos pesos sirven para todas las series del período: las comparaciones entre
  modelos, resoluciones y barras quedan pareadas por día.
* **HAC.** La media de un diferencial diario de utilidad sobre su error estándar
  de Newey-West (1987) es el estadístico de Diebold y Mariano (1995).
"""

from __future__ import annotations

from typing import Callable, Final, NamedTuple, Optional, Sequence

import numpy as np
from scipy import stats

LEVEL: Final[float] = 0.95
FLAT: Final[float] = 1e-12  # varianza relativa bajo la cual una serie se considera constante
Statistic = Callable[[np.ndarray], np.ndarray]


class Estimate(NamedTuple):
    """Valor en la muestra e intervalo de confianza; un elemento por serie."""

    value: np.ndarray
    low: np.ndarray
    high: np.ndarray


class MeanTest(NamedTuple):
    """Test bilateral de media nula con varianza HAC."""

    mean: float
    std_error: float
    t_stat: float
    p_value: float


def stationary_bootstrap(lengths: Sequence[int], mean_block: float, replicas: int, seed: Sequence[int]) -> np.ndarray:
    """Réplicas del bootstrap estacionario, como veces que aparece cada día.

    Args:
        lengths: Días de cada tramo contiguo del período. Los tramos se
            remuestrean por separado: ningún bloque salta de uno a otro.
        mean_block: Largo medio de los bloques, que es geométrico [días].
        replicas: Número de réplicas.
        seed: Semilla; la misma semilla y los mismos tramos dan las mismas réplicas.

    Returns:
        Matriz ``(replicas, sum(lengths))``; cada fila suma ``lengths`` en cada tramo.
    """
    if not lengths or min(lengths) < 1 or mean_block < 1.0 or replicas < 1:
        raise ValueError("Se requieren tramos no vacíos, bloques de al menos 1 día y alguna réplica.")
    rng, rows, parts = np.random.default_rng(seed), np.arange(replicas), []
    for length in lengths:
        restart = rng.random((length, replicas)) < 1.0 / mean_block
        draw = rng.integers(0, length, (length, replicas))
        counts, position = np.zeros((replicas, length)), draw[0]
        counts[rows, position] += 1.0
        for step in range(1, length):
            position = np.where(restart[step], draw[step], (position + 1) % length)  # el tramo es circular
            counts[rows, position] += 1.0
        parts.append(counts)
    return np.hstack(parts)


def percentile_interval(values: np.ndarray, level: float = LEVEL) -> np.ndarray:
    """Extremos del intervalo percentil a lo largo de las réplicas (primer eje)."""
    return np.asarray(np.quantile(values, [(1.0 - level) / 2.0, (1.0 + level) / 2.0], axis=0))


def estimate(counts: np.ndarray, daily: np.ndarray, statistic: Statistic) -> Estimate:
    """Estadístico que depende de los datos solo por sumas diarias, con su intervalo bootstrap.

    Args:
        counts: Salida de ``stationary_bootstrap``.
        daily: Sumandos por día, ``(días, ..., k)``.
        statistic: Función de las ``k`` sumas (último eje): una tasa, un cociente, una correlación.
    """
    low, high = percentile_interval(statistic(np.tensordot(counts, daily, axes=1)))
    return Estimate(statistic(daily.sum(axis=0)), low, high)


def ratio(sums: np.ndarray) -> np.ndarray:
    """Cociente de las dos primeras sumas."""
    return np.asarray(sums[..., 0] / sums[..., 1])


def correlation_moments(x: np.ndarray, y: np.ndarray, day: np.ndarray, n_days: int) -> np.ndarray:
    """Sumandos por día de la correlación entre ``x`` e ``y``; ``day`` es el número de día de cada par.

    Los pares con algún NaN no cuentan. Las series se centran antes de sumar,
    solo para no perder precisión.
    """
    valid = np.isfinite(x) & np.isfinite(y)
    a, b, day = x[valid] - x[valid].mean(), y[valid] - y[valid].mean(), day[valid]
    terms = (np.ones(a.size), a, b, a * a, b * b, a * b)
    return np.column_stack([np.bincount(day, term, n_days) for term in terms])


def correlation(sums: np.ndarray) -> np.ndarray:
    """Correlación de Pearson a partir de las sumas de ``correlation_moments``; NaN si una serie no varía."""
    n, x, y, xx, yy, xy = np.moveaxis(sums, -1, 0)
    spread_x, spread_y = n * xx - x * x, n * yy - y * y
    defined = (spread_x > FLAT * n * xx) & (spread_y > FLAT * n * yy)  # una serie constante deja solo redondeo
    scale = np.sqrt(np.where(defined, spread_x, 1.0) * np.where(defined, spread_y, 1.0))
    return np.where(defined, (n * xy - x * y) / scale, np.nan)


def newey_west_variance(values: np.ndarray, lags: int) -> float:
    """Varianza de largo plazo con el núcleo de Bartlett: ``g0 + 2 sum (1 - k / (lags + 1)) gk``."""
    centred = np.asarray(values, dtype=np.float64) - np.mean(values)
    n = centred.size
    if not 0 <= lags < n:
        raise ValueError(f"Los rezagos deben estar entre 0 y {n - 1} (valor: {lags}).")
    covariances = np.array([centred[k:] @ centred[: n - k] / n for k in range(lags + 1)])
    weights = 1.0 - np.arange(lags + 1) / (lags + 1.0)
    return float(covariances[0] + 2.0 * weights[1:] @ covariances[1:])


def mean_test(values: np.ndarray, lags: int) -> Optional[MeanTest]:
    """Contrasta que la media sea cero; ``None`` si la serie no varía.

    Con un diferencial diario de utilidad es el test de Diebold-Mariano, con la
    corrección de Harvey, Leybourne y Newbold (1997) para horizonte 1: divide por
    ``n - 1`` y usa la t de Student. Sin rezagos coincide con el test t usual.
    """
    n, mean, variance = len(values), float(np.mean(values)), newey_west_variance(values, lags)
    if variance <= 0.0:
        return None
    std_error = (variance / (n - 1)) ** 0.5
    return MeanTest(mean, std_error, mean / std_error, float(2.0 * stats.t.sf(abs(mean / std_error), n - 1)))


def holm(p_values: Sequence[float]) -> np.ndarray:
    """Valores p ajustados por comparaciones múltiples (Holm, 1979)."""
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(p.size)
    adjusted[order] = np.minimum(np.maximum.accumulate((p.size - np.arange(p.size)) * p[order]), 1.0)
    return adjusted
