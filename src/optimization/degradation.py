"""Configuración del costo de degradación y su discretización lineal por tramos.

Unidades
--------
* ``delta``: profundidad de ciclo como fracción de ``E_nom`` (``capacity_mwh``
  de ``BatteryBESS``), no de la capacidad utilizable.
* ``Phi(delta) = a * delta**b``: fracción de vida perdida por un ciclo
  completo (1.0 = fin de vida). ``a`` y ``b`` son adimensionales.
* ``replacement_cost_usd_per_mwh``: USD por MWh **nominal**. El costo total es
  ``R_rep = replacement_cost_usd_per_mwh * E_nom`` [USD].
* ``c_cell`` [USD/MWh]: costo de un ciclo completo por MWh recorrido **en las
  celdas** (lado DC). El término de Xu et al. divide por ``eta_dis`` porque
  allí multiplica la potencia de descarga en bornes; aquí esa conversión está
  en el balance de energía.
* ``vom_usd_per_mwh``: USD por MWh **AC** descargado.

El oráculo usa esta configuración y **no** ``degradation_cost_usd_per_mwh`` de
``BatteryBESS``, que es un costo lineal propio del simulador.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Final, Literal, Tuple

import numpy as np

DegradationMode = Literal["none", "linear_throughput", "xu_kirschen_pwl"]
CostSplit = Literal["symmetric_half_cycle", "discharge_only"]

DEGRADATION_MODES: Final[Tuple[DegradationMode, ...]] = (
    "none",
    "linear_throughput",
    "xu_kirschen_pwl",
)


@dataclass(frozen=True)
class SegmentCosts:
    """Tramos de profundidad y costo por MWh en celdas.

    Attributes:
        bounds: Límites ``delta_0 = 0 < ... < delta_J`` (fracción de ``E_nom``).
        caps_mwh: Energía de cada tramo [MWh].
        c_cell_usd_per_mwh: Costo de un ciclo completo [USD/MWh en celdas].
        charge_cost: Parte de ``c_cell`` imputada a la carga.
        discharge_cost: Parte de ``c_cell`` imputada a la descarga.
    """

    bounds: np.ndarray
    caps_mwh: np.ndarray
    c_cell_usd_per_mwh: np.ndarray
    charge_cost: np.ndarray
    discharge_cost: np.ndarray


@dataclass(frozen=True)
class DegradationConfig:
    """Parámetros de degradación por ciclos.

    ``a``, ``b`` y el costo de reemplazo se usan siempre en la evaluación
    ex-post con rainflow, incluso si ``mode="none"``; ``mode`` solo decide qué
    costo ve el optimizador.

    Attributes:
        mode: ``none`` (ignora el desgaste), ``linear_throughput`` (costo
            constante por MWh, calibrado en ``linear_ref_dod``) o
            ``xu_kirschen_pwl`` (convexo por tramos).
        replacement_cost_usd_per_mwh: Costo de reemplazo [USD/MWh nominal].
        stress_a: Coeficiente ``a`` de ``Phi``.
        stress_b: Exponente ``b > 1`` de ``Phi``.
        n_segments: Tramos ``J`` del modelo PWL.
        cost_split: ``symmetric_half_cycle`` (mitad a la carga y mitad a la
            descarga, como rainflow) o ``discharge_only`` (como Xu et al.).
        vom_usd_per_mwh: Costo variable no combustible [USD/MWh AC descargado].
        linear_ref_dod: Profundidad de calibración del costo lineal.
        name: Identificador del conjunto de parámetros.
        source: Procedencia de los coeficientes.
        is_illustrative: True si no proviene de una calibración publicada o OEM.
    """

    mode: DegradationMode
    replacement_cost_usd_per_mwh: float
    stress_a: float
    stress_b: float
    n_segments: int = 16
    cost_split: CostSplit = "symmetric_half_cycle"
    vom_usd_per_mwh: float = 0.0
    linear_ref_dod: float = 0.8
    name: str = "custom"
    source: str = "definido por el usuario"
    is_illustrative: bool = True

    def __post_init__(self) -> None:
        if self.mode not in DEGRADATION_MODES:
            raise ValueError(f"mode debe ser uno de {DEGRADATION_MODES}.")
        if self.cost_split not in ("symmetric_half_cycle", "discharge_only"):
            raise ValueError("cost_split debe ser 'symmetric_half_cycle' o 'discharge_only'.")
        for name in ("replacement_cost_usd_per_mwh", "stress_a", "vom_usd_per_mwh"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} debe ser finito y >= 0.")
        if not math.isfinite(self.stress_b) or self.stress_b <= 1.0:
            raise ValueError("stress_b debe ser finito y > 1 (convexidad estricta).")
        if self.n_segments < 1:
            raise ValueError("n_segments debe ser >= 1.")
        if not 0.0 < self.linear_ref_dod <= 1.0:
            raise ValueError("linear_ref_dod debe estar en (0, 1].")

    def with_mode(self, mode: DegradationMode) -> "DegradationConfig":
        """Copia con otro ``mode`` y los mismos parámetros físicos."""
        return replace(self, mode=mode)

    def stress(self, depth: np.ndarray) -> np.ndarray:
        """``Phi(delta)`` por ciclo completo."""
        return np.asarray(self.stress_a * np.asarray(depth, dtype=np.float64) ** self.stress_b)

    def linear_cost_usd_per_mwh(self) -> float:
        """Costo constante por MWh en celdas que iguala a rainflow en ``linear_ref_dod``."""
        ref = self.linear_ref_dod
        return float(self.replacement_cost_usd_per_mwh * self.stress_a * ref**self.stress_b / ref)

    def segment_costs(self, e_nom_mwh: float, max_depth: float = 1.0) -> SegmentCosts:
        """Discretiza el costo según ``mode``.

        En PWL, ``c_j = R_rep [Phi(d_j) - Phi(d_{j-1})] / [(d_j - d_{j-1}) E_nom]``:
        la cuerda de una función convexa, por lo que el costo PWL nunca es
        menor que el de rainflow y coincide en los límites de los tramos.

        Args:
            e_nom_mwh: Capacidad nominal [MWh].
            max_depth: Profundidad máxima alcanzable (``soc_max - soc_min``);
                los tramos se reparten en ``[0, max_depth]``.

        Raises:
            ValueError: Parámetros inválidos o costos no estrictamente crecientes.
        """
        if not (math.isfinite(e_nom_mwh) and e_nom_mwh > 0.0):
            raise ValueError("e_nom_mwh debe ser finito y > 0.")
        if not 0.0 < max_depth <= 1.0:
            raise ValueError("max_depth debe estar en (0, 1].")
        n = self.n_segments if self.mode == "xu_kirschen_pwl" else 1
        bounds = np.linspace(0.0, max_depth, n + 1)
        widths = np.diff(bounds)
        if self.mode == "none":
            c_cell = np.zeros(1)
        elif self.mode == "linear_throughput":
            c_cell = np.array([self.linear_cost_usd_per_mwh()])
        else:
            r_rep = self.replacement_cost_usd_per_mwh * e_nom_mwh
            c_cell = r_rep * np.diff(self.stress(bounds)) / (widths * e_nom_mwh)
            if r_rep * self.stress_a > 0.0 and not (np.diff(c_cell) > 0.0).all():
                raise ValueError("Los costos por tramo deben ser estrictamente crecientes.")
        charge_share = 0.5 if self.cost_split == "symmetric_half_cycle" else 0.0
        return SegmentCosts(
            bounds=bounds,
            caps_mwh=widths * e_nom_mwh,
            c_cell_usd_per_mwh=c_cell,
            charge_cost=charge_share * c_cell,
            discharge_cost=(1.0 - charge_share) * c_cell,
        )


def nmc_xu2018(
    mode: DegradationMode = "xu_kirschen_pwl",
    *,
    replacement_cost_usd_per_mwh: float = 300_000.0,
    n_segments: int = 16,
    cost_split: CostSplit = "symmetric_half_cycle",
    vom_usd_per_mwh: float = 0.0,
) -> DegradationConfig:
    """Celdas NMC 18650 según Xu et al. (2018).

    Fuente: B. Xu, J. Zhao, T. Zheng, E. Litvinov y D. S. Kirschen, "Factoring
    the Cycle Aging Cost of Batteries Participating in Electricity Markets",
    IEEE Trans. Power Syst., 2018, doi:10.1109/TPWRS.2017.2733339
    (arXiv:1707.04567), sección V-A:

    * ``Phi(delta) = 5.24e-4 * delta**2.03``, con ``delta`` en fracción y
      ``Phi`` en fracción de vida por ciclo. Control de unidades:
      ``1 / Phi(0.8)`` = 3000 ciclos, el valor que informa el paper.
    * ``R`` = 300 000 USD/MWh nominal (precio de esa época, no actual).

    Diferencia deliberada: el paper imputa todo el costo a la descarga
    (``cost_split="discharge_only"``); aquí se reparte en mitades para
    reproducir los medios ciclos de rainflow. En un ciclo cerrado son iguales.
    """
    return DegradationConfig(
        mode=mode,
        replacement_cost_usd_per_mwh=replacement_cost_usd_per_mwh,
        stress_a=5.24e-4,
        stress_b=2.03,
        n_segments=n_segments,
        cost_split=cost_split,
        vom_usd_per_mwh=vom_usd_per_mwh,
        name="nmc_xu2018",
        source="Xu et al. (2018), doi:10.1109/TPWRS.2017.2733339, sec. V-A",
        is_illustrative=False,
    )


def lfp_illustrative(
    mode: DegradationMode = "xu_kirschen_pwl",
    *,
    replacement_cost_usd_per_mwh: float = 150_000.0,
    cycles_at_full_dod: float = 6_000.0,
    stress_b: float = 1.3,
    n_segments: int = 16,
    cost_split: CostSplit = "symmetric_half_cycle",
    vom_usd_per_mwh: float = 0.0,
) -> DegradationConfig:
    """**ILUSTRATIVO**: marcador de posición para LFP, sin calibración alguna.

    Ningún valor por defecto proviene de una publicación ni de un fabricante:
    ``a = 1 / cycles_at_full_dod`` y ``b`` solo expresan la hipótesis de más
    ciclos y menor sensibilidad a la profundidad que NMC. No usar para
    decisiones de inversión hasta ajustar ``a`` y ``b`` a la curva
    ciclos-profundidad del OEM y ``R`` a una cotización vigente.
    """
    if not cycles_at_full_dod > 0.0:
        raise ValueError("cycles_at_full_dod debe ser > 0.")
    return DegradationConfig(
        mode=mode,
        replacement_cost_usd_per_mwh=replacement_cost_usd_per_mwh,
        stress_a=1.0 / cycles_at_full_dod,
        stress_b=stress_b,
        n_segments=n_segments,
        cost_split=cost_split,
        vom_usd_per_mwh=vom_usd_per_mwh,
        name="lfp_illustrative",
        source="ILUSTRATIVO: sin calibrar; reemplazar por curva OEM",
        is_illustrative=True,
    )
