"""LEAR: una regresión Lasso por slot del día (Lago et al., 2021, *Applied Energy* 293, 116983).

El ajuste tiene dos pasos, que pueden usar muestras distintas:

1. ``choose_penalties`` elige la penalización de cada slot en una grilla, con uno de dos criterios que solo ven
   la ventana de ajuste. ``bic``: ``n log(SRC / n) + log(n) k``, con ``k`` = coeficientes distintos de cero.
   ``cv``: validación cruzada con 5 bloques de días contiguos; repartir días al azar pondría vecinos casi
   iguales a ambos lados y elegiría una penalización demasiado baja.
2. ``fit_lear`` estima los coeficientes con esas penalizaciones. Cuesta unas 20 veces menos, así que puede
   repetirse todos los días aunque la elección sea semanal.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Final, Iterator, Literal, NamedTuple, Tuple

import numpy as np
from sklearn import config_context
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import lasso_path

Penalty = Literal["bic", "cv"]
PENALTY_GRID: Final[np.ndarray] = np.geomspace(1.0, 0.04, 16)  # fracción de la penalización que anula todo
CV_BLOCKS: Final[int] = 5
GRID_TOL, FIT_TOL = 1e-3, 1e-6  # brecha de dualidad admitida, relativa a la suma de cuadrados
_FLAT: Final[float] = 1e-9


class _SlotProblem(NamedTuple):
    """Regresión de un slot, ya estandarizada y centrada."""

    slot: int
    valid: np.ndarray
    design: np.ndarray
    target: np.ndarray
    intercept: float
    gram: np.ndarray


def _path(design: np.ndarray, target: np.ndarray, gram: np.ndarray, alphas: np.ndarray, tol: float) -> np.ndarray:
    """Coeficientes del Lasso para cada penalización, ``(variables, penalizaciones)``."""
    with warnings.catch_warnings(), config_context(skip_parameter_validation=True):
        # Con más variables que días puede quedar apenas sobre la tolerancia: no cambia la elección
        warnings.simplefilter("ignore", ConvergenceWarning)
        path: np.ndarray = lasso_path(design, target, alphas=alphas, precompute=gram, Xy=design.T @ target,
                                      check_input=False, tol=tol, max_iter=5000)[1]
    return path


def _full_penalty(problem: _SlotProblem) -> float:
    """Menor penalización que anula todos los coeficientes."""
    return float(np.abs(problem.design.T @ problem.target).max() / len(problem.target))


def _standardize(values: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray]:
    """Media y desviación; infinita si la columna no varía, para que esa variable no aporte nada."""
    spread = values.std(axis=axis)
    return values.mean(axis=axis), np.where(spread > _FLAT, spread, np.inf)


def _slot_problems(common: np.ndarray, own: np.ndarray, target: np.ndarray) -> Iterator[_SlotProblem]:
    """Regresión de cada slot; la parte común de la matriz de Gram se calcula una sola vez."""
    center, spread = _standardize(common, 0)
    own_center, own_spread = _standardize(own, 1)
    shared = (common - center) / spread
    gram_shared = shared.T @ shared
    for slot in range(target.shape[1]):
        mine = (own[slot] - own_center[slot]) / own_spread[slot]
        design, values = np.asfortranarray(np.hstack([shared, mine])), target[:, slot]
        valid = np.isfinite(values)
        if valid.all():
            mixed = shared.T @ mine
            gram = np.block([[gram_shared, mixed], [mixed.T, mine.T @ mine]])
        else:
            design, values = np.asfortranarray(design[valid]), values[valid]
            gram = design.T @ design
        intercept = float(values.mean())
        yield _SlotProblem(slot, valid, design, values - intercept, intercept, np.ascontiguousarray(gram))


def choose_penalties(common: np.ndarray, own: np.ndarray, target: np.ndarray, criterion: Penalty) -> np.ndarray:
    """Penalización de cada slot, como fracción de la que anula todos sus coeficientes.

    Args:
        common, own, target: Ver ``fit_lear``.
        criterion: ``bic`` o ``cv``.
    """
    chosen = np.ones(target.shape[1])
    for problem in _slot_problems(common, own, target):
        _, _, design, values, _, gram = problem
        n, alphas = len(values), PENALTY_GRID * _full_penalty(problem)
        if not alphas[0] > 0.0:  # objetivo constante, o ningún regresor varía
            continue
        if criterion == "bic":
            path = _path(design, values, gram, alphas, GRID_TOL)
            errors = ((values[:, None] - design @ path) ** 2).sum(axis=0)
            score = n * np.log(np.maximum(errors, _FLAT) / n) + np.log(n) * (path != 0.0).sum(axis=0)
        else:
            edges, score = np.linspace(0, n, CV_BLOCKS + 1).astype(int), np.zeros(alphas.size)
            for begin, end in zip(edges[:-1], edges[1:]):
                held, kept = design[begin:end], np.r_[0:begin, end:n]
                rest = np.ascontiguousarray(gram - held.T @ held)
                path = _path(np.asfortranarray(design[kept]), values[kept], rest, alphas, GRID_TOL)
                score += ((values[begin:end, None] - held @ path) ** 2).sum(axis=0)
        chosen[problem.slot] = PENALTY_GRID[int(np.argmin(score))]
    return chosen


@dataclass(frozen=True)
class LearFit:
    """Modelos ajustados, uno por slot.

    Attributes:
        common_center, common_spread: Estandarización de los regresores comunes.
        own_center, own_spread: La de los propios, por slot.
        intercepts: Uno por slot.
        coefficients: ``(slots, comunes + propios)``, sobre variables estandarizadas.
        residuals: ``(días, slots)``; NaN donde no hay objetivo.
    """

    common_center: np.ndarray
    common_spread: np.ndarray
    own_center: np.ndarray
    own_spread: np.ndarray
    intercepts: np.ndarray
    coefficients: np.ndarray
    residuals: np.ndarray

    def predict(self, common: np.ndarray, own: np.ndarray) -> np.ndarray:
        """Pronóstico de cada slot de un día.

        Args:
            common: Regresores comunes, ``(variables,)``.
            own: Regresores propios, ``(slots, variables)``.
        """
        shared = np.broadcast_to((common - self.common_center) / self.common_spread, (len(own), common.size))
        design = np.hstack([shared, (own - self.own_center) / self.own_spread])
        return np.asarray(self.intercepts + np.einsum("ij,ij->i", design, self.coefficients))


def fit_lear(common: np.ndarray, own: np.ndarray, target: np.ndarray, penalties: np.ndarray) -> LearFit:
    """Ajusta un Lasso por slot. Todo, incluida la estandarización, sale de estas filas.

    Args:
        common: Regresores comunes, ``(días, variables)``.
        own: Regresores propios, ``(slots, días, variables)``.
        target: ``(días, slots)``; las filas con NaN no entran en el modelo de ese slot.
        penalties: Salida de ``choose_penalties``.
    """
    coefficients = np.zeros((target.shape[1], common.shape[1] + own.shape[2]))
    intercepts, residuals = np.empty(target.shape[1]), np.full(target.shape, np.nan)
    for problem in _slot_problems(common, own, target):
        slot, valid, design, values, intercept, gram = problem
        alpha = penalties[slot] * _full_penalty(problem)
        if alpha > 0.0:
            coefficients[slot] = _path(design, values, gram, np.array([alpha]), FIT_TOL)[:, 0]
        intercepts[slot], residuals[valid, slot] = intercept, values - design @ coefficients[slot]
    return LearFit(*_standardize(common, 0), *_standardize(own, 1), intercepts, coefficients, residuals)
