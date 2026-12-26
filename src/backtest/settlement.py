"""Liquidación ex-post de un despacho ejecutado: factibilidad, ingreso y desgaste.

* El ingreso usa siempre el precio **realizado** de cada intervalo.
* El desgaste sale de **un solo** conteo rainflow sobre la trayectoria continua
  de SoC de todo el rango. Contar día por día cortaría los ciclos que cruzan la
  medianoche y subestimaría su profundidad.
* ``neto = ingreso - VOM - desgaste`` se contrasta con ``evaluate_dispatch`` de
  la Fase 3, que parte solo de las potencias AC.

Desgaste por intervalo
----------------------
Para tener un neto diario hay que repartir ese conteo único en el tiempo. Un
medio ciclo de profundidad ``D`` cuesta ``R * Phi(D) / 2`` y se devenga a medida
que la trayectoria avanza: pasar de profundidad ``x`` a ``y`` carga
``R * (Phi(y) - Phi(x)) / 2``. La suma es exactamente el costo rainflow, y un día
de ciclos profundos carga más que uno de ciclos cortos con la misma energía.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, Final

import numpy as np
import pandas as pd

from backtest.walk_forward import execute_powers, infer_freq
from battery.rainflow import RainflowResult, compute_rainflow_degradation
from data.schema import CMG_COLUMN, HOUR, freq_step
from optimization.degradation import DegradationConfig
from optimization.oracle_milp import SIMULTANEITY_TOL_MW, evaluate_dispatch, upsample_hourly_power
from physics.battery import BatteryBESS

RECONCILIATION_TOL_USD: Final[float] = 1e-6
SOC_TOL_MWH: Final[float] = 1e-6
POWER_TOL_MW: Final[float] = 1e-6
_LEVEL_TOL: Final[float] = 1e-12  # redondeo al comparar niveles de SoC normalizado


class FeasibilityError(RuntimeError):
    """El despacho viola una restricción física en algún intervalo."""


class ReconciliationError(RuntimeError):
    """Dos vías independientes de liquidación no coinciden."""


@dataclass(frozen=True)
class Settlement:
    """Resultado económico de un despacho.

    Attributes:
        ledger: El despacho más ``cmg_usd_mwh``, ``ingreso_usd``, ``vom_usd`` y
            ``desgaste_usd`` por intervalo.
        rainflow: Conteo único sobre toda la trayectoria.
        ingreso_usd: ``sum(pi * (pd - pc) * dt)``.
        vom_usd: Costo variable sobre la energía AC descargada.
        desgaste_usd: Costo rainflow.
        neto_usd: ``ingreso - VOM - desgaste``.
        residuals_usd: Diferencias contra la vía independiente.
    """

    ledger: pd.DataFrame
    rainflow: RainflowResult
    ingreso_usd: float
    vom_usd: float
    desgaste_usd: float
    neto_usd: float
    residuals_usd: Dict[str, float]


def soc_path(dispatch: pd.DataFrame) -> np.ndarray:
    """Trayectoria de SoC con ``T + 1`` valores [MWh]."""
    return np.append(dispatch["soc_start_mwh"].iloc[0], dispatch["soc_end_mwh"].to_numpy())


# ---------------------------------------------------------------------------
# Factibilidad
# ---------------------------------------------------------------------------
def check_feasibility(dispatch: pd.DataFrame, battery: BatteryBESS, dt_h: float) -> None:
    """Verifica cada intervalo: potencias, no simultaneidad, SoC, continuidad y balance de energía.

    Raises:
        FeasibilityError: Con la restricción, el intervalo y la magnitud de la
            primera violación.
    """
    charge, discharge = dispatch["charge_mw"].to_numpy(), dispatch["discharge_mw"].to_numpy()
    start, end = dispatch["soc_start_mwh"].to_numpy(), dispatch["soc_end_mwh"].to_numpy()
    expected = (
        (1.0 - battery.self_discharge_per_h * dt_h) * start
        + battery.eta_charge * charge * dt_h
        - (discharge / battery.eta_discharge + battery.aux_load_mw) * dt_h
    )
    checks = {
        "potencia negativa": (-np.minimum(charge, discharge), 0.0),
        "carga sobre la potencia máxima": (charge - battery.power_max_mw, POWER_TOL_MW),
        "descarga sobre la potencia máxima": (discharge - battery.discharge_power_max_mw, POWER_TOL_MW),
        "carga y descarga simultáneas": (np.minimum(charge, discharge), SIMULTANEITY_TOL_MW),
        "SoC bajo el mínimo": (battery.soc_min_mwh - np.minimum(start, end), SOC_TOL_MWH),
        "SoC sobre el máximo": (np.maximum(start, end) - battery.soc_max_mwh, SOC_TOL_MWH),
        "SoC discontinuo": (np.abs(start - np.append(start[0], end[:-1])), SOC_TOL_MWH),
        "balance de energía": (np.abs(end - expected), SOC_TOL_MWH),
    }
    for name, (excess, tolerance) in checks.items():
        broken = np.flatnonzero(~(excess <= tolerance))  # la negación también atrapa NaN
        if broken.size:
            raise FeasibilityError(
                f"{name} en {dispatch['timestamp_local'].iloc[broken[0]]}: {excess[broken[0]]:.6g} "
                f"({broken.size} intervalos)."
            )


# ---------------------------------------------------------------------------
# Desgaste
# ---------------------------------------------------------------------------
def _accrue(wear: np.ndarray, first: int, travelled: np.ndarray, depth: float, config: DegradationConfig) -> None:
    """Devenga un medio ciclo; ``travelled`` es el avance desde su extremo inicial."""
    progress = np.minimum(np.maximum.accumulate(travelled), depth)
    progress[-1] = depth
    wear[first : first + progress.size - 1] += np.diff(config.stress(progress)) / 2.0


def _return_index(soc: np.ndarray, turn: int, sign: float, depth: float) -> int:
    """Primer punto después de ``turn`` en que la trayectoria desanda ``depth``."""
    width = 256
    while True:
        hits = np.flatnonzero(sign * (soc[turn] - soc[turn : turn + width]) >= depth - _LEVEL_TOL)
        if hits.size:
            return turn + int(hits[0])
        if turn + width >= soc.size:
            raise ReconciliationError("Un ciclo rainflow completo no se cierra dentro de la trayectoria.")
        width *= 4


def wear_by_step(soc: np.ndarray, rainflow: RainflowResult, config: DegradationConfig) -> np.ndarray:
    """Reparte el costo rainflow entre los intervalos que lo causaron (ver docstring del módulo).

    Args:
        soc: SoC normalizado por ``E_nom``, la misma serie que se contó.
        rainflow: Conteo no periódico de esa serie.
        config: Parámetros de fatiga.

    Returns:
        Costo por intervalo [USD]; suma ``rainflow.cost_usd``.
    """
    wear = np.zeros(soc.size - 1)
    for cycle in rainflow.cycles:
        sign = 1.0 if cycle.direction == "charge" else -1.0
        outbound = sign * (soc[cycle.start : cycle.end + 1] - soc[cycle.start])
        _accrue(wear, cycle.start, outbound, cycle.depth, config)
        if cycle.count == 1.0:
            back = _return_index(soc, cycle.end, sign, cycle.depth)
            _accrue(wear, cycle.end, sign * (soc[cycle.end] - soc[cycle.end : back + 1]), cycle.depth, config)
    return wear * rainflow.replacement_cost_usd


# ---------------------------------------------------------------------------
# Liquidación
# ---------------------------------------------------------------------------
def settle(
    prices: pd.DataFrame, dispatch: pd.DataFrame, battery: BatteryBESS, degradation: DegradationConfig
) -> Settlement:
    """Liquida ``dispatch`` a los precios realizados de ``prices``.

    El SoC inicial sale del despacho, así que también sirve para reliquidar un
    subrango de una corrida guardada sin volver a optimizar.

    Args:
        prices: Serie canónica realizada, con el mismo índice del despacho.
        dispatch: Salida de ``run_walk_forward`` (o un tramo contiguo de ella).
        battery: Parámetros físicos; no se modifica.
        degradation: Parámetros de fatiga y VOM.

    Raises:
        ValueError: Índices distintos.
        FeasibilityError: Algún intervalo es físicamente imposible.
        ReconciliationError: Algún residuo supera ``RECONCILIATION_TOL_USD``.
    """
    if not prices.index.equals(dispatch.index):
        raise ValueError("El despacho y los precios realizados deben tener el mismo índice.")
    dt_h = float(freq_step(infer_freq(prices)) / HOUR)
    check_feasibility(dispatch, battery, dt_h)

    price = prices[CMG_COLUMN].to_numpy(dtype=np.float64)
    charge, discharge = dispatch["charge_mw"].to_numpy(), dispatch["discharge_mw"].to_numpy()
    soc = soc_path(dispatch)
    normalized = np.clip(soc / battery.capacity_mwh, 0.0, 1.0)
    rainflow = compute_rainflow_degradation(normalized, degradation, battery.capacity_mwh)
    ledger = dispatch.assign(
        cmg_usd_mwh=price,
        ingreso_usd=price * (discharge - charge) * dt_h,
        vom_usd=degradation.vom_usd_per_mwh * discharge * dt_h,
        desgaste_usd=wear_by_step(normalized, rainflow, degradation),
    )
    gross, vom, accrued = (math.fsum(ledger[name]) for name in ("ingreso_usd", "vom_usd", "desgaste_usd"))
    net = gross - vom - rainflow.cost_usd

    replica = copy.deepcopy(battery)
    replica.reset(float(soc[0]))
    audit = evaluate_dispatch(prices, charge, discharge, replica, degradation)
    residuals = {
        "ingreso": abs(gross - audit.gross_revenue_usd),
        "vom": abs(vom - audit.vom_cost_usd),
        "desgaste": abs(rainflow.cost_usd - audit.rainflow.cost_usd),
        "desgaste_por_intervalo": abs(accrued - rainflow.cost_usd),
        "neto": abs(net - audit.net_profit_usd),
    }
    for name, residual in residuals.items():
        if not residual < RECONCILIATION_TOL_USD:  # también rechaza NaN
            raise ReconciliationError(
                f"No concilia '{name}': residuo de {residual:.3g} USD (máximo {RECONCILIATION_TOL_USD:g})."
            )
    return Settlement(ledger, rainflow, gross, vom, rainflow.cost_usd, net, residuals)


def hold_hourly_dispatch(hourly: pd.DataFrame, quarter: pd.DataFrame, battery: BatteryBESS) -> pd.DataFrame:
    """Despacho horario mantenido constante en los 4 cuartos de cada hora (``1h->15min`` de la Fase 3).

    Args:
        hourly: Despacho horario ejecutado.
        quarter: Serie realizada de 15 min del mismo rango.
        battery: Parámetros físicos; no se modifica.
    """
    replica = copy.deepcopy(battery)
    replica.reset(float(hourly["soc_start_mwh"].iloc[0]))
    charge, discharge, soc_end = execute_powers(
        replica,
        upsample_hourly_power(hourly["charge_mw"]),
        upsample_hourly_power(hourly["discharge_mw"]),
        float(freq_step("15min") / HOUR),
        exact=True,
    )
    return pd.DataFrame(
        {
            "timestamp_local": quarter["timestamp_local"],
            "forecast_usd_mwh": upsample_hourly_power(hourly["forecast_usd_mwh"]),
            "charge_mw": charge,
            "discharge_mw": discharge,
            "soc_start_mwh": np.append(hourly["soc_start_mwh"].iloc[0], soc_end[:-1]),
            "soc_end_mwh": soc_end,
        },
        index=quarter.index,
    )
