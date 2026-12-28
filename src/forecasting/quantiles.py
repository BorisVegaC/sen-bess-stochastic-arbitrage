"""LightGBM cuantílico: nueve cuantiles del precio de cada hora, con las variables y el calendario de la Fase 4B.1.

Se ajusta un modelo por cuantil sobre ``asinh(precio / escala)``. Un cuantil se conserva bajo cualquier
transformación creciente, así que volver con ``sinh`` no introduce sesgo: aquí no hace falta corregir como con la
media. Los modelos son independientes y pueden cruzarse; ``rearranged`` ordena los cuantiles de cada hora, lo que
nunca empeora la pérdida (Chernozhukov, Fernández-Val y Galichon, 2010).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, List, Sequence, Tuple

import numpy as np

from forecasting.boosting import fit_boosting
from forecasting.features import tree_features
from forecasting.learned import BoostingConfig, LearnedForecaster, Published
from forecasting.transforms import PriceTransform

LEVELS: Final[Tuple[float, ...]] = (0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95)


def rearranged(quantiles: np.ndarray) -> np.ndarray:
    """Cuantiles sin cruces: los mismos valores, ordenados a lo largo del último eje."""
    return np.sort(quantiles, axis=-1)


@dataclass(frozen=True)
class _QuantileModel:
    """Un modelo por cuantil para una brecha."""

    boosters: List[Any]
    transform: PriceTransform

    def predict(self, published: Published, position: int, gap: int, smearing: bool) -> np.ndarray:
        """Cuantiles de cada slot en USD/MWh, ``(slots, niveles)``, sin cruces y nunca negativos."""
        features = tree_features(*published, np.array([position]), gap)
        values = np.column_stack([np.asarray(booster.predict(features)) for booster in self.boosters])
        return np.maximum(rearranged(self.transform.inverse(values)), 0.0)


class QuantileForecaster(LearnedForecaster):
    """Igual que ``LearnedForecaster``, pero ``predict`` entrega ``(pasos, niveles)``.

    Args:
        num_leaves: Hojas por árbol.
        info_lag_hours: Desfase de publicación con que se cortó la historia que recibirá.
        levels: Niveles de los cuantiles, en orden.
        recalibration_days: Cada cuántos días se vuelve a ajustar.
    """

    def __init__(
        self, num_leaves: int, info_lag_hours: int, levels: Sequence[float] = LEVELS, recalibration_days: int = 7
    ) -> None:
        config = BoostingConfig("asinh+sinh", None, "quantile", num_leaves, recalibration_days)
        super().__init__(config, info_lag_hours)
        self._levels = tuple(levels)

    def _fit(self, gap: int) -> _QuantileModel:
        sample = self._sample(self._models.published, gap)
        features, target = tree_features(*sample.published, sample.rows, gap), sample.target.ravel()
        valid = np.isfinite(target)
        leaves = self._config.num_leaves  # type: ignore[union-attr]
        return _QuantileModel(
            [fit_boosting(features[valid], target[valid], "quantile", leaves, alpha=level) for level in self._levels],
            sample.transform,
        )
