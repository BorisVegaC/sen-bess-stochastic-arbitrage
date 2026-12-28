"""Transformación del precio antes de ajustar un modelo, y cómo volver a USD/MWh.

``asinh(p / escala)`` se comporta como el precio cerca de cero y como su logaritmo en los valores altos: modera
los picos sin perder los ceros. Al volver hay dos opciones:

* ``escala * sinh(z)`` invierte la transformación. Si los errores de ``z`` son simétricos entrega la
  **mediana**, que con cola derecha pesada queda bajo la esperanza.
* **Smearing de Duan (1983):** promedia ``escala * sinh(z + e)`` sobre los residuos ``e`` del ajuste. Estima
  la **esperanza** sin suponer una distribución, que es lo que maximiza un despacho neutral al riesgo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

MAD_TO_STD: Final[float] = 1.4826  # desviación estándar de una normal, en unidades de su MAD
IQR_TO_STD: Final[float] = 1.0 / 1.349


def robust_scale(prices: np.ndarray) -> float:
    """MAD de ``prices`` (los NaN no cuentan), llevada a unidades de desviación estándar.

    Si más de la mitad de los precios son iguales la MAD es cero: usa entonces el rango intercuartil, la
    desviación estándar o, con precios constantes, 1 USD/MWh.
    """
    values = np.asarray(prices, dtype=np.float64)
    values = values[np.isfinite(values)]
    low, middle, high = np.quantile(values, [0.25, 0.5, 0.75])
    candidates = (MAD_TO_STD * np.median(np.abs(values - middle)), IQR_TO_STD * (high - low), values.std())
    return next((float(scale) for scale in candidates if scale > 1e-9), 1.0)


@dataclass(frozen=True)
class PriceTransform:
    """Paso de USD/MWh a la escala del modelo y de vuelta.

    Attributes:
        scale: Divisor del precio [USD/MWh], positivo.
        asinh: Si es False solo divide, y el modelo ve el precio crudo.
    """

    scale: float
    asinh: bool = True

    def forward(self, prices: np.ndarray) -> np.ndarray:
        """USD/MWh -> escala del modelo."""
        scaled = np.asarray(prices) / self.scale
        return np.asarray(np.arcsinh(scaled) if self.asinh else scaled)

    def inverse(self, values: np.ndarray) -> np.ndarray:
        """Escala del modelo -> USD/MWh, sin corregir el sesgo."""
        return np.asarray(self.scale * (np.sinh(values) if self.asinh else np.asarray(values)))

    def smearing(self, predicted: np.ndarray, residuals: np.ndarray) -> np.ndarray:
        """Esperanza del precio según Duan (1983).

        Args:
            predicted: Un pronóstico por slot, en la escala del modelo.
            residuals: Residuos del ajuste, ``(observaciones, slots)``: cada slot usa los suyos. Los NaN no cuentan.
        """
        return np.asarray(np.nanmean(self.inverse(np.asarray(predicted) + np.asarray(residuals)), axis=0))
