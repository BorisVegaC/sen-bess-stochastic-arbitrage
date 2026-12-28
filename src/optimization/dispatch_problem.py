"""Problema de despacho en arreglos, independiente del solver.

Formulación (paso ``t = 0..T-1``, tramo ``j = 1..J``)
----------------------------------------------------
Variables: ``pc_t, pd_t`` [MW AC]; ``c_{j,t}, d_{j,t}`` [MWh en celdas];
``s_{j,t}`` [MWh] con ``e_t = E_min + sum_j s_{j,t}``; ``u_t`` binaria.

* ``sum_j c_{j,t} = eta_c * pc_t * dt``
* ``sum_j d_{j,t} = (pd_t / eta_d + aux) * dt + (1 - alpha) * e_t``
* ``s_{j,t+1} = s_{j,t} + c_{j,t} - d_{j,t}``,  ``0 <= s_{j,t} <= cap_j``

Al sumar en ``j`` se obtiene exactamente la dinámica de ``BatteryBESS``:
``e_{t+1} = alpha * e_t + eta_c * pc_t * dt - (pd_t / eta_d + aux) * dt``, con
``alpha = 1 - self_discharge_per_h * dt``. Autodescarga y auxiliares extraen
energía de los tramos y por tanto generan desgaste, igual que en rainflow.

Riesgo (opcional)
-----------------
Con escenarios de precio ``p_s`` el plan ``u`` sigue siendo uno solo, igual que su desgaste ``C(u)``. El ingreso
de cada escenario es ``pi_s(u) = pi(u) + delta_s(u)``, donde ``pi`` usa el precio medio y ``delta_s`` el desvío.
Se maximiza ``(1 - L) E[pi_s - C] + L CVaR[pi_s - C]``. Como ``C(u)`` no depende del escenario, sale del CVaR, y
el objetivo queda ``pi(u) - C(u) + L CVaR[delta_s(u)]``: el determinístico con el precio medio más un término que
es cero con ``L = 0``. Con ``CVaR`` = media de la peor fracción ``q`` de los escenarios (Rockafellar y Uryasev):

``CVaR[x] = max_v  v - sum_s z_s / (q S)``,  ``z_s >= v - x_s``,  ``z_s >= 0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

TerminalMode = Literal["cyclic", "fixed", "value_fn"]


class OracleSolveError(RuntimeError):
    """El solver no entregó una solución óptima utilizable."""


class OracleInfeasibleError(OracleSolveError):
    """El problema no tiene ningún despacho factible."""


@dataclass(frozen=True)
class DispatchProblem:
    """Datos numéricos de un despacho; energías en MWh **sobre** ``E_min``.

    Attributes:
        price: CMg por paso [USD/MWh].
        dt_h: Duración del paso [h].
        charge_ub: Potencia máxima de carga por paso [MW AC].
        discharge_ub: Potencia máxima de descarga por paso [MW AC].
        binary: Pasos con binaria de no simultaneidad.
        eta_charge: Eficiencia de carga.
        eta_discharge: Eficiencia de descarga.
        alpha: Retención de energía por paso.
        aux_mw: Consumo auxiliar en celdas [MW].
        base_mwh: ``E_min`` [MWh].
        segment_caps: Energía por tramo [MWh].
        charge_cost: Costo de carga por tramo [USD/MWh en celdas].
        discharge_cost: Costo de descarga por tramo [USD/MWh en celdas].
        vom: Costo variable [USD/MWh AC descargado].
        min_energy: Energía mínima por estado, ``T + 1`` valores.
        initial_energy: Energía inicial total.
        initial_segments: Reparto inicial por tramo; ``None`` = libre.
        terminal_mode: Condición de frontera final.
        terminal_energy: Energía final (solo ``fixed``).
        terminal_value: Valor de la energía final [USD/MWh] (solo ``value_fn``).
        ramp_mw_per_h: Límite de rampa de la potencia neta; ``None`` = sin límite.
        initial_net_mw: Potencia neta previa al primer paso [MW].
        price_deviation: Desvío de cada escenario respecto de ``price``, ``(S, T)``; ``None`` = sin riesgo. Un paso
            con desvío cero en todos entra por su precio medio.
        risk_weight: ``L``, peso del CVaR en ``[0, 1]``.
        tail: ``q``, fracción de los peores escenarios que promedia el CVaR (0.10 para el CVaR de 90 %).
    """

    price: np.ndarray
    dt_h: float
    charge_ub: np.ndarray
    discharge_ub: np.ndarray
    binary: np.ndarray
    eta_charge: float
    eta_discharge: float
    alpha: float
    aux_mw: float
    base_mwh: float
    segment_caps: np.ndarray
    charge_cost: np.ndarray
    discharge_cost: np.ndarray
    vom: float
    min_energy: np.ndarray
    initial_energy: float
    initial_segments: Optional[np.ndarray]
    terminal_mode: TerminalMode
    terminal_energy: float
    terminal_value: float
    ramp_mw_per_h: Optional[float]
    initial_net_mw: float
    price_deviation: Optional[np.ndarray] = None
    risk_weight: float = 0.0
    tail: float = 0.10

    @property
    def n_scenarios(self) -> int:
        """Escenarios que entran en el modelo: ninguno si el riesgo no pesa."""
        return 0 if self.price_deviation is None or self.risk_weight == 0.0 else len(self.price_deviation)

    @property
    def n_steps(self) -> int:
        """Cantidad de pasos ``T``."""
        return int(self.price.size)

    @property
    def n_segments(self) -> int:
        """Cantidad de tramos ``J``."""
        return int(self.segment_caps.size)


@dataclass(frozen=True)
class DispatchSolution:
    """Solución numérica de un ``DispatchProblem``.

    Attributes:
        charge: ``pc`` [MW AC].
        discharge: ``pd`` [MW AC].
        cell_charge: ``c`` con forma ``(T, J)`` [MWh].
        cell_discharge: ``d`` con forma ``(T, J)`` [MWh].
        segments: ``s`` con forma ``(T + 1, J)`` [MWh].
        objective: Costo neto minimizado [USD].
        mip_gap: Brecha relativa (0 en un LP).
        build_time_s: Tiempo de construcción del modelo.
        solve_time_s: Tiempo del solver.
    """

    charge: np.ndarray
    discharge: np.ndarray
    cell_charge: np.ndarray
    cell_discharge: np.ndarray
    segments: np.ndarray
    objective: float
    mip_gap: float
    build_time_s: float
    solve_time_s: float
