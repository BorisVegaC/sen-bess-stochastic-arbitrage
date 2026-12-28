"""LightGBM global: un solo modelo para todos los slots del día, con la hora como variable categórica.

Juntar las horas da 24 filas por día (más de 4 mil desde el comienzo) en vez de 24 modelos con unos cientos
cada uno. La hora como categoría permite que cada árbol trate distinto a cada grupo de horas.
"""

from __future__ import annotations

from typing import Any, Dict, Final, Literal

import lightgbm as lgb
import numpy as np

Loss = Literal["l2", "huber", "quantile"]
TREES: Final[int] = 200
HOURS_PER_LEAF: Final[int] = 60
HUBER_DELTA: Final[float] = 1.35  # en desviaciones estándar robustas: eficiencia de 95 % con errores normales
PARAMETERS: Final[Dict[str, Any]] = {
    "learning_rate": 0.05, "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1, "max_bin": 63,
    "seed": 20240812, "deterministic": True, "force_col_wise": True, "num_threads": 1, "verbosity": -1,
}


def fit_boosting(
    features: np.ndarray, target: np.ndarray, loss: Loss, num_leaves: int, per_hour: int = 1, alpha: float = HUBER_DELTA
) -> lgb.Booster:
    """Ajusta el modelo; los mismos datos dan el mismo resultado.

    Args:
        features: Salida de ``tree_features``; la primera columna es la hora.
        target: Un valor por fila, en la escala robusta de la ventana: ``HUBER_DELTA`` está en esas unidades.
        loss: Pérdida.
        num_leaves: Hojas por árbol.
        per_hour: Filas por hora (4 con precios de 15 min), para exigir las mismas horas por hoja.
        alpha: Umbral de ``huber``, o nivel del cuantil con ``quantile``.
    """
    parameters = {**PARAMETERS, "objective": loss, "alpha": alpha, "num_leaves": num_leaves,
                  "min_data_in_leaf": HOURS_PER_LEAF * per_hour}
    data = lgb.Dataset(features, target, categorical_feature=[0], params=parameters, free_raw_data=True)
    return lgb.train(parameters, data, num_boost_round=TREES)
