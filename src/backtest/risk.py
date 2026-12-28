"""Riesgo de cola de una serie diaria de utilidad.

El CVaR es el de la **utilidad**, no el de la pérdida: la media del peor ``tail`` de los días. Más alto es mejor, y
negativo significa que esos días se pierde plata. Es la misma definición que optimiza el despacho (ver
``optimization.dispatch_problem``), con la fracción de observación que corresponda cuando ``tail * n`` no es entero.

Todas las funciones reciben ``counts``, las veces que aparece cada día en cada réplica del bootstrap; una fila de unos
es la muestra original.
"""

from __future__ import annotations

import numpy as np

from backtest.diagnostics import top_sum


def tail_mean(values: np.ndarray, tail: float, counts: np.ndarray) -> np.ndarray:
    """CVaR: media de la peor fracción ``tail`` de los días, una por réplica."""
    if not 0.0 < tail <= 1.0:
        raise ValueError("tail debe estar en (0, 1].")
    n = counts.sum(axis=1)
    if np.unique(n).size != 1:
        raise ValueError("Todas las réplicas deben tener el mismo número de días.")
    limit = tail * float(n[0])
    return np.asarray(-top_sum(-np.asarray(values, dtype=np.float64), [limit], counts)[:, 0] / limit)


def lower_quantile(values: np.ndarray, level: float, counts: np.ndarray) -> np.ndarray:
    """Menor utilidad diaria que deja al menos ``level`` de los días por debajo o igual, una por réplica."""
    order = np.argsort(values, kind="stable")
    drawn = np.cumsum(counts[:, order], axis=1)
    return np.asarray(np.asarray(values)[order][(drawn >= level * drawn[:, -1:] - 1e-9).argmax(axis=1)])


def volatility(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Desviación estándar diaria, una por réplica."""
    n = counts.sum(axis=1)
    centred = np.asarray(values, dtype=np.float64) - np.mean(values)
    return np.asarray(np.sqrt(np.maximum(counts @ centred**2 / n - (counts @ centred / n) ** 2, 0.0)))
