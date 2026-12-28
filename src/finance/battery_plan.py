"""Capacidad de la batería a lo largo del proyecto: cuánto queda, cuándo se repone y cuánta vida sobra al final.

La capacidad se expresa como fracción de la nominal. Cada año se pierden ``soh_loss_per_life`` por la vida que consumen
los ciclos y ``calendar_loss`` por el paso del tiempo.

* ``bullet``: cuando la batería cruza ``soh_min`` se compra otra completa y la usada no vale nada. El cruce ocurre
  dentro del año y la nueva sigue desgastándose lo que reste de él, así que no se regala ni se pierde vida.
* ``modular``: cada ``augmentation_years`` se agregan módulos hasta volver a la capacidad nominal. Cada camada envejece
  por su cuenta y se retira al llegar a ``module_end_soh``. La pérdida de cada módulo se mide sobre su capacidad
  original, lo que es conservador: uno gastado cicla menos energía.
"""

from __future__ import annotations

from typing import Final, NamedTuple, Tuple

import numpy as np

from finance.assumptions import Assumptions

_TOL: Final[float] = 1e-9


class BatteryPlan(NamedTuple):
    """Evolución de la batería.

    Attributes:
        usable: Capacidad media disponible en cada año, ``(..., años)``.
        bought: Capacidad comprada en cada año, ``(..., años)``.
        remaining: Vida que queda al final, en baterías nuevas equivalentes, ``(...)``.
    """

    usable: np.ndarray
    bought: np.ndarray
    remaining: np.ndarray


def _area(age: np.ndarray) -> np.ndarray:
    """Integral de la parte fraccionaria de la edad, entre 0 y ``age``."""
    whole = np.floor(age + _TOL)
    return np.asarray(whole / 2.0 + np.maximum(age - whole, 0.0) ** 2 / 2.0)


def _bullet(loss: np.ndarray, plan: Assumptions) -> BatteryPlan:
    """Edad en "vidas": 0 = nueva, 1 = llegó a ``soh_min``."""
    years, span = loss.shape[-1], 1.0 - plan.soh_min
    age = np.zeros(loss.shape[:-1])
    usable, bought = np.empty_like(loss), np.zeros_like(loss)
    for year in range(years):
        end = age + loss[..., year] / span
        replaces = years - (year + 1) >= plan.final_years_without_replacement
        new = np.floor(end + _TOL) if replaces else np.zeros_like(end)
        step = np.where(end > age, end - age, 1.0)
        mean_age = np.where((new > 0.0) & (end > age), (_area(end) - _area(age)) / step, (age + end) / 2.0)
        usable[..., year] = np.maximum(1.0 - span * mean_age, 0.0)
        bought[..., year] = new
        age = np.maximum(end - new, 0.0)
    return BatteryPlan(usable, bought, np.asarray(np.maximum(1.0 - age, 0.0)))


def _modular(loss: np.ndarray, plan: Assumptions) -> BatteryPlan:
    """Camadas de módulos: tamaño original y capacidad relativa de cada una."""
    years, shape = loss.shape[-1], (*loss.shape[:-1], loss.shape[-1] + 1)
    size, soh = np.zeros(shape), np.zeros(shape)
    size[..., 0] = soh[..., 0] = 1.0
    usable, bought = np.empty_like(loss), np.zeros_like(loss)
    for year in range(years):
        start = (size * soh).sum(axis=-1)
        soh[..., : year + 1] = np.maximum(soh[..., : year + 1] - loss[..., year, None], 0.0)
        usable[..., year] = (start + (size * soh).sum(axis=-1)) / 2.0
        due = (year + 1) % plan.augmentation_years == 0
        if due and years - (year + 1) >= max(plan.final_years_without_replacement, 1):
            size = np.where((soh <= plan.module_end_soh + _TOL) & (size > 0.0), 0.0, size)
            bought[..., year] = np.maximum(1.0 - (size * soh).sum(axis=-1), 0.0)
            size[..., year + 1], soh[..., year + 1] = bought[..., year], 1.0
    left = np.maximum(soh - plan.module_end_soh, 0.0) / (1.0 - plan.module_end_soh)
    return BatteryPlan(usable, bought, np.asarray((size * left).sum(axis=-1)))


def plan_battery(life_per_year: np.ndarray, plan: Assumptions) -> BatteryPlan:
    """Capacidad y compras de cada año.

    Args:
        life_per_year: Vida por ciclos consumida en cada año, ``(..., años)``.
        plan: Supuestos de degradación y esquema de reposición.

    Raises:
        ValueError: ``life_per_year`` no trae un valor por año.
    """
    life = np.asarray(life_per_year, dtype=np.float64)
    if life.shape[-1:] != (plan.years,):
        raise ValueError(f"Se requiere la vida consumida en cada uno de los {plan.years} años.")
    loss = life * plan.soh_loss_per_life + plan.calendar_loss
    return _bullet(loss, plan) if plan.scheme == "bullet" else _modular(loss, plan)


def replacement_costs(plan: Assumptions) -> np.ndarray:
    """Costo de reponer un kWh nominal al final de cada año [USD/kWh]."""
    return np.asarray(plan.replacement_usd_kwh * (1.0 - plan.replacement_decline) ** np.arange(1, plan.years + 1))


__all__: Tuple[str, ...] = ("BatteryPlan", "plan_battery", "replacement_costs")
