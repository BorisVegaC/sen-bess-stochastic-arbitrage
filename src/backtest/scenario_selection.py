"""Elección del generador de escenarios y del peso del riesgo (Fase 4B.2), con datos previos al holdout.

Protocolo, fijado antes de evaluar el holdout:

1. Los escenarios se puntúan en ``EVALUATION``: parte 60 días después de los primeros pronósticos rolling, porque
   ambos generadores necesitan errores pasados. El puntaje es el CRPS horario medio de cada día.
2. **Parsimonia.** Las opciones van de la más simple a la más compleja y gana la primera que no es significativamente
   peor que la mejor (test pareado, varianza de Newey-West con 14 rezagos, 5 %). Una opción más compleja tiene que
   demostrar que aporta.
3. Así se elige, en cada barra y desfase, el estrato de ``resid_boot`` y los parámetros de ``lgbm_q_schaake``. El
   generador es uno solo para las cuatro celdas: se compara el CRPS dividido por el MAE del ensemble en cada una.
4. El peso del riesgo de referencia es el **codo** de la frontera de validación: el punto más alejado de la recta que
   une el despacho neutral al riesgo con el de aversión máxima. No depende de unidades ni de una preferencia.
"""

from __future__ import annotations

import datetime as dt
from itertools import product
from typing import Final, Optional, Tuple

import numpy as np

from backtest.diagnostics import Span
from backtest.inference import mean_test
from backtest.model_selection import HAC_LAGS, REJECTION_LEVEL, VALIDATION
from forecasting.scenarios import Generator, ScenarioConfig, Stratum

EVALUATION: Final[Span] = (dt.date(2025, 3, 16), VALIDATION[1])
GENERATORS: Final[Tuple[Generator, ...]] = ("resid_boot", "lgbm_q_schaake", "mezcla")
STRATA: Final[Tuple[Stratum, ...]] = ("ninguno", "nivel", "volatilidad", "tipo_dia")
LEAVES: Final[Tuple[int, ...]] = (7, 15, 31)
CONFORMAL: Final[Tuple[Tuple[Optional[int], int], ...]] = ((None, 24), (None, 6), (60, 6))  # días y horas por bloque
QUANTILE_GRID: Final[Tuple[Tuple[int, ScenarioConfig], ...]] = tuple(
    (leaves, ScenarioConfig("lgbm_q_schaake", conformal_days=days, block_hours=hours))
    for leaves, (days, hours) in product(LEAVES, CONFORMAL)
)
RISK_WEIGHTS: Final[Tuple[float, ...]] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0)
TAIL: Final[float] = 0.10


def simplest_not_worse(scores: np.ndarray) -> int:
    """Primera columna cuyo puntaje no es significativamente mayor que el de la mejor.

    Args:
        scores: Puntaje diario (menor es mejor), ``(días, opciones)``, de la más simple a la más compleja.
    """
    best = int(np.argmin(scores.mean(axis=0)))
    for option in range(scores.shape[1]):
        test = mean_test(scores[:, option] - scores[:, best], HAC_LAGS)
        if test is None or test.mean <= 0.0 or test.p_value >= REJECTION_LEVEL:
            return option
    raise AssertionError("La mejor opción nunca es peor que sí misma.")


def knee(net: np.ndarray, tail_mean: np.ndarray) -> int:
    """Codo de la frontera: posición más alejada de la recta entre la primera y la última.

    Args:
        net: Neto de cada peso del riesgo, de menor a mayor peso.
        tail_mean: CVaR realizado de cada uno.

    Returns:
        La primera posición si ninguna mejora esa recta, o si la aversión máxima no reduce el riesgo.
    """
    cost, relief = net[0] - net[-1], tail_mean[-1] - tail_mean[0]
    if not (cost > 0.0 and relief > 0.0):
        return 0
    distance = (tail_mean - tail_mean[0]) / relief + (net - net[-1]) / cost  # vale 1 en ambos extremos
    return int(np.argmax(np.round(distance, 9)))
