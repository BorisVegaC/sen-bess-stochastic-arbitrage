"""Planificador day-ahead: el MILP de la Fase 3 alimentado con precios pronosticados.

Reutiliza sin cambios la formulación, la auditoría numérica y los backends de
``oracle_milp``. Lo único que cambia es el precio que ve el optimizador: aquí es
un pronóstico, por lo que el plan sí es implementable.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Final, Optional

import numpy as np
import pandas as pd

from data.schema import assemble_canonical_df
from optimization.degradation import DegradationConfig
from optimization.oracle_milp import (
    ENERGY_TOL_MWH,
    OracleOptions,
    _make_context,
    _solve_audited,
    _window_problem,
)
from physics.battery import BatteryBESS

FORECAST_NODE: Final[str] = "PRONOSTICO"
ROLLING_OPTIONS: Final[OracleOptions] = OracleOptions(terminal_mode="fixed", backend="highspy")


@dataclass(frozen=True)
class DayAheadPlan:
    """Primeros pasos de una ventana resuelta.

    Attributes:
        charge_mw: Carga AC de los pasos a ejecutar.
        discharge_mw: Descarga AC de los pasos a ejecutar.
        segments_mwh: Energía por tramo de profundidad al terminar esos pasos;
            es el estado que hereda la ventana siguiente.
    """

    charge_mw: np.ndarray
    discharge_mw: np.ndarray
    segments_mwh: np.ndarray


class DayAheadPlanner:
    """Resuelve una ventana a la vez y traspasa el estado, igual que ``solve_rolling_oracle``.

    Args:
        battery: Aporta parámetros y el SoC terminal de cada ventana (su SoC
            actual). Se copia: el planificador nunca la modifica.
        degradation: Costo de desgaste que ve el optimizador.
        options: ``terminal_mode`` no puede ser ``cyclic``.
    """

    def __init__(
        self, battery: BatteryBESS, degradation: DegradationConfig, options: OracleOptions = ROLLING_OPTIONS
    ) -> None:
        if options.terminal_mode == "cyclic":
            raise ValueError("El plan day-ahead requiere terminal_mode='fixed' o 'value_fn'.")
        self._battery = copy.deepcopy(battery)
        self._degradation = degradation
        self._options = options

    def plan(
        self,
        target_timestamps: pd.DatetimeIndex,
        price_usd_mwh: np.ndarray,
        n_execute: int,
        soc_mwh: float,
        net_power_mw: float,
        segments_mwh: Optional[np.ndarray],
    ) -> DayAheadPlan:
        """Optimiza la ventana completa y devuelve sus primeros ``n_execute`` pasos.

        Args:
            target_timestamps: Inicio de cada intervalo de la ventana (UTC).
            price_usd_mwh: Precio pronosticado por intervalo.
            n_execute: Pasos que se ejecutarán antes de volver a decidir.
            soc_mwh: SoC real al decidir.
            net_power_mw: Última potencia neta aplicada (para la rampa).
            segments_mwh: Reparto por tramo heredado; ``None`` = libre (primera
                ventana).

        Raises:
            ValueError: El reparto heredado no suma el SoC real.
            OracleInfeasibleError: Sin despacho factible.
            OracleSolveError: Sin óptimo o auditoría fallida.
        """
        energy = soc_mwh - self._battery.soc_min_mwh
        if segments_mwh is not None and abs(float(segments_mwh.sum()) - energy) > ENERGY_TOL_MWH:
            raise ValueError(
                f"El reparto por tramos ({segments_mwh.sum():.6f} MWh) no corresponde al SoC real "
                f"({energy:.6f} MWh sobre el mínimo)."
            )
        forecast = assemble_canonical_df(target_timestamps, FORECAST_NODE, price_usd_mwh)
        ctx = _make_context(forecast, self._battery, self._degradation, self._options)
        _, solution, _ = _solve_audited(
            _window_problem(ctx, 0, len(forecast), energy, segments_mwh, net_power_mw), self._options
        )
        net = solution.discharge[:n_execute] - solution.charge[:n_execute]
        return DayAheadPlan(
            charge_mw=np.maximum(-net, 0.0),
            discharge_mw=np.maximum(net, 0.0),
            segments_mwh=np.clip(solution.segments[n_execute], 0.0, ctx.costs.caps_mwh),
        )
