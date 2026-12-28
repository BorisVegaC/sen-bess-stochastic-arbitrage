"""Evaluación de escenarios de precio: CRPS, pérdida pinball, cobertura, PIT y sesgo de la media.

Convención de ejes: ``samples`` es ``(casos, escenarios, horas)`` y ``actual`` es ``(casos, horas)``. Una hora que no
existe ese día es NaN en ambos y queda NaN en cada puntaje, para promediar sin contarla.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def crps(samples: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """CRPS de la distribución empírica de los escenarios [USD/MWh], ``(casos, horas)``.

    ``E|X - y| - E|X - X'| / 2``. Con un solo escenario es el error absoluto, así que se compara directamente con el
    MAE de un pronóstico puntual.
    """
    size = samples.shape[1]
    ordered = np.sort(samples, axis=1)
    weights = (2.0 * np.arange(1, size + 1) - size - 1.0)[None, :, None]
    spread = (weights * ordered).sum(axis=1) / size**2
    return np.asarray(np.abs(samples - actual[:, None]).mean(axis=1) - spread)


def sample_quantiles(samples: np.ndarray, levels: Sequence[float]) -> np.ndarray:
    """Cuantiles empíricos por hora, ``(casos, horas, niveles)``."""
    return np.moveaxis(np.quantile(samples, levels, axis=1), 0, -1)


def pinball(quantiles: np.ndarray, actual: np.ndarray, levels: Sequence[float]) -> np.ndarray:
    """Pérdida pinball de cada cuantil [USD/MWh], ``(casos, horas, niveles)``."""
    gap = actual[..., None] - quantiles
    return np.asarray(np.where(gap >= 0.0, np.asarray(levels) * gap, (np.asarray(levels) - 1.0) * gap))


def central_interval(samples: np.ndarray, nominal: float) -> Tuple[np.ndarray, np.ndarray]:
    """Extremos del intervalo central de cobertura ``nominal``, cada uno ``(casos, horas)``."""
    low, high = np.quantile(samples, [(1.0 - nominal) / 2.0, (1.0 + nominal) / 2.0], axis=1)
    return low, high


def covered(samples: np.ndarray, actual: np.ndarray, nominal: float) -> np.ndarray:
    """1 si el precio cayó dentro del intervalo central, extremos incluidos; 0 si no.

    Con precios exactamente cero el intervalo suele partir en cero: la cobertura puede superar la nominal sin que los
    escenarios sean demasiado anchos.
    """
    low, high = central_interval(samples, nominal)
    inside = ((actual >= low) & (actual <= high)).astype(np.float64)
    return np.where(np.isfinite(actual), inside, np.nan)


def randomized_pit(samples: np.ndarray, actual: np.ndarray, seed: int) -> np.ndarray:
    """Transformación integral de probabilidad, uniforme en ``[0, 1]`` si los escenarios están calibrados.

    Donde el precio empata con escenarios (casi siempre en cero) reparte al azar la probabilidad acumulada en ese
    punto. Sin eso el histograma mostraría un pico en cero aun con una calibración perfecta.
    """
    below = (samples < actual[:, None]).sum(axis=1)
    ties = (samples == actual[:, None]).sum(axis=1)
    draw = np.random.default_rng(seed).random(actual.shape)
    value = (below + draw * (ties + 1.0)) / (samples.shape[1] + 1.0)
    return np.where(np.isfinite(actual), value, np.nan)
