"""Oráculo determinista: despacho óptimo con previsión perfecta del CMg.

**No implementable en operación**: ve precios futuros. ``solve_oracle`` es la
cota superior; ``solve_rolling_oracle`` limita la previsión a un horizonte
móvil. Ninguno debe usarse como estrategia en el backtest.

Binarias selectivas
-------------------
Con ``lambda_t >= 0`` cargar y descargar a la vez nunca conviene: reducir la
carga en ``x`` y la descarga en ``eta_c * eta_d * x`` deja igual el SoC, inyecta
más energía neta y desgasta menos. Solo se requieren binarias si:

* ``lambda_t < 0``;
* ``lambda_t = 0`` y ningún costo (desgaste o VOM) rompe el empate;
* hay rampa, porque el argumento anterior cambia la potencia neta.

La auditoría posterior no confía en este argumento: mide la simultaneidad y
re-resuelve con todas las binarias si se viola.
"""

from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Final, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from battery.rainflow import RainflowResult, compute_rainflow_degradation
from data.schema import CMG_COLUMN, HOUR, Freq, freq_step, validate_canonical_df
from optimization.backends import SOLVERS, Backend
from optimization.degradation import DegradationConfig, SegmentCosts
from optimization.dispatch_problem import (
    DispatchProblem,
    DispatchSolution,
    OracleInfeasibleError,
    OracleSolveError,
    TerminalMode,
)
from physics.battery import BatteryBESS

__all__ = [
    "DispatchEvaluation",
    "OracleInfeasibleError",
    "OracleOptions",
    "OracleResult",
    "OracleSolveError",
    "ReserveWindowConfig",
    "evaluate_dispatch",
    "solve_oracle",
    "solve_rolling_oracle",
    "upsample_hourly_power",
]

SIMULTANEITY_TOL_MW: Final[float] = 1e-7
ENERGY_TOL_MWH: Final[float] = 1e-5
ZERO_PRICE_TOL: Final[float] = 1e-5  # bajo esto, el solver no distingue el empate

PowerSeries = Union[Sequence[float], np.ndarray, "pd.Series[float]"]


# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReserveWindowConfig:
    """Reserva durante una ventana horaria local (``America/Santiago``).

    Sirve para medir el costo de oportunidad de comprometer Potencia de
    Suficiencia. Las magnitudes son del usuario: este módulo no codifica
    ningún parámetro del D.S. N° 70/2023.

    Attributes:
        energy_mwh: SoC absoluto mínimo durante toda la ventana, incluidos
            sus instantes inicial y final [MWh].
        available_discharge_mw: Potencia de descarga que debe quedar libre
            [MW]: ``pd <= pd_max - available_discharge_mw``.
        start_local: Inicio de la ventana (inclusive).
        end_local: Fin (exclusive); si es menor que el inicio cruza medianoche.
    """

    energy_mwh: float = 0.0
    available_discharge_mw: float = 0.0
    start_local: dt.time = dt.time(18, 0)
    end_local: dt.time = dt.time(22, 0)

    def __post_init__(self) -> None:
        for name in ("energy_mwh", "available_discharge_mw"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} debe ser finito y >= 0.")
        if self.start_local == self.end_local:
            raise ValueError("La ventana de reserva no puede tener duración nula.")

    def active_steps(self, timestamp_local: pd.Series) -> np.ndarray:
        """Pasos cuyo inicio local cae dentro de la ventana."""
        minutes = (timestamp_local.dt.hour * 60 + timestamp_local.dt.minute).to_numpy()
        start = self.start_local.hour * 60 + self.start_local.minute
        end = self.end_local.hour * 60 + self.end_local.minute
        if start < end:
            return np.asarray((minutes >= start) & (minutes < end))
        return np.asarray((minutes >= start) | (minutes < end))


@dataclass(frozen=True)
class OracleOptions:
    """Opciones de resolución.

    Attributes:
        terminal_mode: ``cyclic`` (``s_{j,T} = s_{j,0}``), ``fixed`` o ``value_fn``.
        terminal_soc: SoC final como fracción de ``E_nom`` (solo ``fixed``);
            ``None`` = SoC inicial.
        terminal_value_usd_per_mwh: Valor de la energía final (solo ``value_fn``).
        reserve: Reserva opcional por ventana horaria.
        force_all_binaries: Binarias en todos los pasos.
        lp_relaxation: Elimina las binarias y no re-resuelve; solo diagnóstico.
        backend: ``pyomo`` (defecto del proyecto) o ``highspy`` (vía rápida).
        mip_gap: Brecha relativa objetivo.
        time_limit_s: Límite por resolución [s].
    """

    terminal_mode: TerminalMode = "cyclic"
    terminal_soc: Optional[float] = None
    terminal_value_usd_per_mwh: float = 0.0
    reserve: Optional[ReserveWindowConfig] = None
    force_all_binaries: bool = False
    lp_relaxation: bool = False
    backend: Backend = "pyomo"
    mip_gap: float = 1e-6
    time_limit_s: Optional[float] = None

    def __post_init__(self) -> None:
        if self.terminal_mode not in ("cyclic", "fixed", "value_fn"):
            raise ValueError("terminal_mode debe ser 'cyclic', 'fixed' o 'value_fn'.")
        if self.backend not in SOLVERS:
            raise ValueError(f"backend debe ser uno de {tuple(SOLVERS)}.")
        if self.force_all_binaries and self.lp_relaxation:
            raise ValueError("force_all_binaries y lp_relaxation son excluyentes.")
        if self.terminal_soc is not None and self.terminal_mode != "fixed":
            raise ValueError("terminal_soc solo aplica con terminal_mode='fixed'.")
        if self.terminal_value_usd_per_mwh != 0.0 and self.terminal_mode != "value_fn":
            raise ValueError("terminal_value_usd_per_mwh solo aplica con terminal_mode='value_fn'.")
        if not np.isfinite(self.terminal_value_usd_per_mwh) or not self.mip_gap >= 0.0:
            raise ValueError("terminal_value_usd_per_mwh debe ser finito y mip_gap >= 0.")


# ---------------------------------------------------------------------------
# Resultados
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DispatchEvaluation:
    """Liquidación ex-post de una trayectoria de potencia, sin optimizar.

    Attributes:
        gross_revenue_usd: ``sum(lambda * (pd - pc) * dt)``.
        vom_cost_usd: VOM sobre la energía AC descargada.
        rainflow: Degradación de la trayectoria de SoC.
        net_profit_usd: Ingreso menos VOM y degradación rainflow.
        soc_mwh: Trayectoria de SoC, ``T + 1`` valores.
        bound_violation_mwh: Mayor exceso sobre los límites de SoC.
    """

    gross_revenue_usd: float
    vom_cost_usd: float
    rainflow: RainflowResult
    net_profit_usd: float
    soc_mwh: np.ndarray
    bound_violation_mwh: float


@dataclass(frozen=True)
class OracleResult:
    """Despacho óptimo y su conciliación económica.

    ``net_profit_milp_usd`` usa la degradación que vio el optimizador y
    ``net_profit_rainflow_usd`` la evaluada ex-post. Ninguna incluye
    ``terminal_value_usd``.

    Attributes:
        dispatch: Una fila por paso, indexada en UTC.
        segment_energy_mwh: Energía por tramo, forma ``(T + 1, J)``.
        gross_revenue_usd: Ingreso por arbitraje.
        vom_cost_usd: Costo variable.
        milp_degradation_cost_usd: Degradación según el modelo del optimizador.
        rainflow_degradation_cost_usd: Degradación ex-post.
        net_profit_milp_usd: Ingreso - VOM - degradación MILP.
        net_profit_rainflow_usd: Ingreso - VOM - degradación rainflow.
        terminal_value_usd: Valor asignado a la energía final.
        efc_rainflow: Ciclos equivalentes completos (base ``E_nom``).
        rainflow: Detalle de ciclos.
        simultaneous_max_mw: ``max_t min(pc_t, pd_t)``.
        solve_time_s: Construcción más resolución, sumando re-resoluciones.
        n_binaries_used: Binarias de la resolución final.
        mip_gap: Brecha relativa final (la mayor, en modo móvil).
        diagnostics: Auditoría numérica y trazabilidad.
    """

    dispatch: pd.DataFrame
    segment_energy_mwh: np.ndarray
    gross_revenue_usd: float
    vom_cost_usd: float
    milp_degradation_cost_usd: float
    rainflow_degradation_cost_usd: float
    net_profit_milp_usd: float
    net_profit_rainflow_usd: float
    terminal_value_usd: float
    efc_rainflow: float
    rainflow: RainflowResult
    simultaneous_max_mw: float
    solve_time_s: float
    n_binaries_used: int
    mip_gap: float
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Construcción del problema
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Context:
    """Datos constantes de una corrida, compartidos por todas las ventanas."""

    prices: pd.DataFrame
    dt_h: float
    battery: BatteryBESS
    costs: SegmentCosts
    vom: float
    options: OracleOptions
    reserve_active: np.ndarray
    min_energy: np.ndarray


def _infer_freq(prices: pd.DataFrame) -> Freq:
    """Resolución de una serie canónica (valida el esquema)."""
    if len(prices) < 2:
        raise ValueError("Se requieren al menos 2 observaciones.")
    freq: Freq = "15min" if prices.index[1] - prices.index[0] == freq_step("15min") else "1h"
    validate_canonical_df(prices, expected_freq=freq)
    return freq


def _make_context(
    prices: pd.DataFrame, battery: BatteryBESS, degradation: DegradationConfig, options: OracleOptions
) -> _Context:
    dt_h = float(freq_step(_infer_freq(prices)) / HOUR)
    if battery.self_discharge_per_h * dt_h > 1.0:
        raise ValueError("self_discharge_per_h * dt debe ser <= 1.")
    costs = degradation.segment_costs(battery.capacity_mwh, battery.soc_max_frac - battery.soc_min_frac)
    active = np.zeros(len(prices), dtype=bool)
    min_energy = np.zeros(len(prices) + 1)
    if options.reserve is not None:
        reserve = options.reserve
        if reserve.energy_mwh > battery.soc_max_mwh:
            raise ValueError(f"La reserva excede el SoC máximo ({battery.soc_max_mwh:g} MWh).")
        if reserve.available_discharge_mw > battery.discharge_power_max_mw:
            raise ValueError("La potencia reservada excede la potencia máxima de descarga.")
        active = reserve.active_steps(prices["timestamp_local"])
        required = max(reserve.energy_mwh - battery.soc_min_mwh, 0.0)
        min_energy[:-1][active] = required
        min_energy[1:][active] = required
        if min_energy[0] > battery.soc_mwh - battery.soc_min_mwh + 1e-9:
            raise OracleInfeasibleError(
                f"La serie comienza dentro de la ventana de reserva con SoC {battery.soc_mwh:g} MWh, "
                f"menor que los {reserve.energy_mwh:g} MWh exigidos."
            )
    return _Context(
        prices, dt_h, battery, costs, degradation.vom_usd_per_mwh, options, active, min_energy
    )


def _binary_steps(ctx: _Context, price: np.ndarray) -> np.ndarray:
    """Pasos que requieren binaria a priori (ver docstring del módulo)."""
    if ctx.options.lp_relaxation:
        return np.zeros(price.size, dtype=bool)
    if ctx.options.force_all_binaries or ctx.battery.ramp_rate_mw_per_h is not None:
        return np.ones(price.size, dtype=bool)
    costless = ctx.vom == 0.0 and float(ctx.costs.c_cell_usd_per_mwh.min()) <= ZERO_PRICE_TOL
    return np.asarray(price <= ZERO_PRICE_TOL if costless else price < 0.0)


def _window_problem(
    ctx: _Context,
    start: int,
    stop: int,
    initial_energy: float,
    initial_segments: Optional[np.ndarray],
    initial_net_mw: float,
) -> DispatchProblem:
    """Problema de los pasos ``[start, stop)`` desde el estado indicado."""
    battery, options = ctx.battery, ctx.options
    price = ctx.prices[CMG_COLUMN].to_numpy(dtype=np.float64)[start:stop]
    discharge_ub = np.full(price.size, battery.discharge_power_max_mw)
    if options.reserve is not None:
        discharge_ub[ctx.reserve_active[start:stop]] -= options.reserve.available_discharge_mw
    target = battery.soc_mwh if options.terminal_soc is None else options.terminal_soc * battery.capacity_mwh
    if options.terminal_mode == "fixed" and not (
        battery.soc_min_mwh - 1e-9 <= target <= battery.soc_max_mwh + 1e-9
    ):
        raise ValueError("terminal_soc está fuera de los límites de SoC de la batería.")
    return DispatchProblem(
        price=price,
        dt_h=ctx.dt_h,
        charge_ub=np.full(price.size, battery.power_max_mw),
        discharge_ub=discharge_ub,
        binary=_binary_steps(ctx, price),
        eta_charge=battery.eta_charge,
        eta_discharge=battery.eta_discharge,
        alpha=1.0 - battery.self_discharge_per_h * ctx.dt_h,
        aux_mw=battery.aux_load_mw,
        base_mwh=battery.soc_min_mwh,
        segment_caps=ctx.costs.caps_mwh,
        charge_cost=ctx.costs.charge_cost,
        discharge_cost=ctx.costs.discharge_cost,
        vom=ctx.vom,
        min_energy=ctx.min_energy[start : stop + 1],
        initial_energy=initial_energy,
        initial_segments=initial_segments,
        terminal_mode=options.terminal_mode,
        terminal_energy=min(max(target - battery.soc_min_mwh, 0.0), float(ctx.costs.caps_mwh.sum())),
        terminal_value=options.terminal_value_usd_per_mwh,
        ramp_mw_per_h=battery.ramp_rate_mw_per_h,
        initial_net_mw=initial_net_mw,
    )


# ---------------------------------------------------------------------------
# Resolución y auditoría
# ---------------------------------------------------------------------------
def _simultaneity(solution: DispatchSolution) -> np.ndarray:
    """``min(pc_t, pd_t)`` por paso [MW]."""
    return np.asarray(np.minimum(solution.charge, solution.discharge))


def _audit(problem: DispatchProblem, solution: DispatchSolution) -> Dict[str, float]:
    """Mide residuos de energía y cotas a partir de las potencias AC.

    Raises:
        OracleSolveError: Si algún residuo supera ``ENERGY_TOL_MWH``.
    """
    p = problem
    energy = p.base_mwh + solution.segments.sum(axis=1)
    expected = (
        p.alpha * energy[:-1]
        + p.eta_charge * solution.charge * p.dt_h
        - (solution.discharge / p.eta_discharge + p.aux_mw) * p.dt_h
    )
    top = p.base_mwh + p.segment_caps.sum()
    residuals = {
        "energy_balance_residual_mwh": float(np.abs(energy[1:] - expected).max()),
        "soc_bound_violation_mwh": float(max(p.base_mwh - energy.min(), energy.max() - top, 0.0)),
        "segment_bound_violation_mwh": float(
            max(-solution.segments.min(), (solution.segments - p.segment_caps).max(), 0.0)
        ),
        "reserve_violation_mwh": float(max((p.min_energy + p.base_mwh - energy).max(), 0.0)),
    }
    if max(residuals.values()) > ENERGY_TOL_MWH:
        raise OracleSolveError(f"La solución no supera la auditoría numérica: {residuals}.")
    return residuals


def _solve_audited(
    problem: DispatchProblem, options: OracleOptions
) -> Tuple[DispatchProblem, DispatchSolution, Dict[str, Any]]:
    """Resuelve y garantiza la no simultaneidad (salvo ``lp_relaxation``).

    Si la violación ocurre en un paso sin binaria se re-resuelve con todas. Si
    solo es holgura de integralidad, se fija la dirección de cada paso y se
    resuelve el LP resultante, que la elimina.
    """
    solve = SOLVERS[options.backend]
    solution = solve(problem, options.mip_gap, options.time_limit_s)
    elapsed = solution.build_time_s + solution.solve_time_s
    overlap = _simultaneity(solution)
    info: Dict[str, Any] = {
        "n_binaries_initial": int(problem.binary.sum()),
        "simultaneous_max_initial_mw": float(overlap.max()),
        "resolved_with_all_binaries": False,
        "polished_with_fixed_direction": False,
    }
    used, gap = problem, solution.mip_gap
    if not options.lp_relaxation:
        if (overlap[~problem.binary] > SIMULTANEITY_TOL_MW).any():
            used = replace(problem, binary=np.ones(problem.n_steps, dtype=bool))
            solution = solve(used, options.mip_gap, options.time_limit_s)
            elapsed += solution.build_time_s + solution.solve_time_s
            gap, overlap = solution.mip_gap, _simultaneity(solution)
            info["resolved_with_all_binaries"] = True
        if overlap.max() > SIMULTANEITY_TOL_MW:
            charging = solution.charge >= solution.discharge
            fixed = replace(
                used,
                charge_ub=np.where(charging, used.charge_ub, 0.0),
                discharge_ub=np.where(charging, 0.0, used.discharge_ub),
                binary=np.zeros(used.n_steps, dtype=bool),
            )
            solution = solve(fixed, options.mip_gap, options.time_limit_s)
            elapsed += solution.build_time_s + solution.solve_time_s
            info["polished_with_fixed_direction"] = True
            if _simultaneity(solution).max() > SIMULTANEITY_TOL_MW:
                raise OracleSolveError("No se logró eliminar la carga y descarga simultáneas.")
    info.update(_audit(used, solution))
    info["n_binaries_final"] = int(used.binary.sum())
    info["mip_gap"] = gap
    info["elapsed_s"] = elapsed
    return used, solution, info


# ---------------------------------------------------------------------------
# Evaluación ex-post
# ---------------------------------------------------------------------------
def _simulate_soc(
    battery: BatteryBESS, charge: np.ndarray, discharge: np.ndarray, dt_h: float, initial: float
) -> np.ndarray:
    """Integra la dinámica de ``BatteryBESS`` sin aplicar límites."""
    alpha = 1.0 - battery.self_discharge_per_h * dt_h
    flow = (
        battery.eta_charge * charge - discharge / battery.eta_discharge - battery.aux_load_mw
    ) * dt_h
    if alpha == 1.0:
        return np.asarray(initial + np.concatenate(([0.0], np.cumsum(flow))))
    soc = np.empty(flow.size + 1)
    soc[0] = initial
    for t in range(flow.size):
        soc[t + 1] = alpha * soc[t] + flow[t]
    return soc


def evaluate_dispatch(
    prices: pd.DataFrame,
    charge_mw: PowerSeries,
    discharge_mw: PowerSeries,
    battery: BatteryBESS,
    degradation: DegradationConfig,
    *,
    periodic: bool = False,
) -> DispatchEvaluation:
    """Liquida potencias dadas contra ``prices`` y evalúa su desgaste real.

    Args:
        prices: Serie canónica de 15 min o 1 h.
        charge_mw: Potencia de carga AC por paso.
        discharge_mw: Potencia de descarga AC por paso.
        battery: Batería; aporta parámetros y SoC inicial (no se modifica).
        degradation: Parámetros de fatiga y VOM.
        periodic: Cerrar los ciclos como perfil repetido.

    Raises:
        ValueError: Largos distintos o potencias negativas.
    """
    dt_h = float(freq_step(_infer_freq(prices)) / HOUR)
    charge = np.asarray(charge_mw, dtype=np.float64)
    discharge = np.asarray(discharge_mw, dtype=np.float64)
    if charge.shape != (len(prices),) or discharge.shape != (len(prices),):
        raise ValueError("Las potencias deben tener un valor por fila de prices.")
    if min(charge.min(), discharge.min()) < 0.0:
        raise ValueError("Las potencias no pueden ser negativas.")
    price = prices[CMG_COLUMN].to_numpy(dtype=np.float64)
    soc = _simulate_soc(battery, charge, discharge, dt_h, battery.soc_mwh)
    violation = max(battery.soc_min_mwh - soc.min(), soc.max() - battery.soc_max_mwh, 0.0)
    if periodic:
        soc[-1] = soc[0] if abs(soc[-1] - soc[0]) <= 1e-3 * battery.capacity_mwh else soc[-1]
    rainflow = compute_rainflow_degradation(
        np.clip(soc / battery.capacity_mwh, 0.0, 1.0), degradation, battery.capacity_mwh, periodic=periodic
    )
    gross = float(price @ (discharge - charge) * dt_h)
    vom = float(degradation.vom_usd_per_mwh * discharge.sum() * dt_h)
    return DispatchEvaluation(gross, vom, rainflow, gross - vom - rainflow.cost_usd, soc, float(violation))


def upsample_hourly_power(power_mw: PowerSeries) -> np.ndarray:
    """Mantiene constante cada potencia horaria durante sus 4 cuartos."""
    return np.repeat(np.asarray(power_mw, dtype=np.float64), 4)


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------
def _build_result(
    ctx: _Context,
    degradation: DegradationConfig,
    charge: np.ndarray,
    discharge: np.ndarray,
    cell_charge: np.ndarray,
    cell_discharge: np.ndarray,
    segments: np.ndarray,
    solve_time_s: float,
    n_binaries: int,
    mip_gap: float,
    diagnostics: Dict[str, Any],
) -> OracleResult:
    """Arma la tabla de despacho y concilia MILP con rainflow."""
    battery, dt_h = ctx.battery, ctx.dt_h
    charge, discharge = np.maximum(charge, 0.0), np.maximum(discharge, 0.0)
    soc = np.clip(battery.soc_min_mwh + segments.sum(axis=1), battery.soc_min_mwh, battery.soc_max_mwh)
    price = ctx.prices[CMG_COLUMN].to_numpy(dtype=np.float64)
    revenue = price * (discharge - charge) * dt_h
    wear = cell_charge @ ctx.costs.charge_cost + cell_discharge @ ctx.costs.discharge_cost
    dispatch = pd.DataFrame(
        {
            "timestamp_local": ctx.prices["timestamp_local"],
            CMG_COLUMN: price,
            "charge_mw": charge,
            "discharge_mw": discharge,
            "net_power_mw": discharge - charge,
            "soc_start_mwh": soc[:-1],
            "soc_end_mwh": soc[1:],
            "soc_end_frac": soc[1:] / battery.capacity_mwh,
            "gross_revenue_usd": revenue,
            "milp_degradation_usd": wear,
            "reserve_active": ctx.reserve_active,
            "is_imputed": ctx.prices["is_imputed"],
        },
        index=ctx.prices.index,
    )
    periodic = ctx.options.terminal_mode == "cyclic"
    normalized = soc / battery.capacity_mwh
    if periodic:
        normalized[-1] = normalized[0]
    rainflow = compute_rainflow_degradation(
        normalized, degradation, battery.capacity_mwh, periodic=periodic
    )
    gross, wear_total = float(revenue.sum()), float(wear.sum())
    vom = float(ctx.vom * discharge.sum() * dt_h)
    terminal = float(ctx.options.terminal_value_usd_per_mwh * segments[-1].sum())
    return OracleResult(
        dispatch=dispatch,
        segment_energy_mwh=segments,
        gross_revenue_usd=gross,
        vom_cost_usd=vom,
        milp_degradation_cost_usd=wear_total,
        rainflow_degradation_cost_usd=rainflow.cost_usd,
        net_profit_milp_usd=gross - vom - wear_total,
        net_profit_rainflow_usd=gross - vom - rainflow.cost_usd,
        terminal_value_usd=terminal,
        efc_rainflow=rainflow.equivalent_full_cycles,
        rainflow=rainflow,
        simultaneous_max_mw=float(np.minimum(charge, discharge).max()),
        solve_time_s=solve_time_s,
        n_binaries_used=n_binaries,
        mip_gap=mip_gap,
        diagnostics=diagnostics,
    )


def solve_oracle(
    prices: pd.DataFrame,
    battery: BatteryBESS,
    degradation: DegradationConfig,
    options: OracleOptions = OracleOptions(),
) -> OracleResult:
    """Despacho óptimo con previsión perfecta de toda la serie.

    Args:
        prices: Serie canónica de 15 min o 1 h (la resolución se detecta).
        battery: Aporta límites, eficiencias, pérdidas, rampa y SoC inicial; no
            se modifica. Su costo de degradación lineal no se usa.
        degradation: Costo que ve el optimizador y parámetros de rainflow.
        options: Frontera, reserva, binarias y backend.

    Raises:
        OracleInfeasibleError: Sin despacho factible.
        OracleSolveError: Sin óptimo o auditoría fallida.
    """
    ctx = _make_context(prices, battery, degradation, options)
    initial = battery.soc_mwh - battery.soc_min_mwh
    problem = _window_problem(ctx, 0, len(prices), initial, None, battery.last_net_power_mw)
    used, solution, info = _solve_audited(problem, options)
    result = _build_result(
        ctx,
        degradation,
        solution.charge,
        solution.discharge,
        solution.cell_charge,
        solution.cell_discharge,
        solution.segments,
        info.pop("elapsed_s"),
        int(used.binary.sum()),
        info.pop("mip_gap"),
        info,
    )
    model_value = result.net_profit_milp_usd + result.terminal_value_usd
    info["objective_residual_usd"] = abs(model_value + solution.objective)
    if info["objective_residual_usd"] > 1e-6 * max(1.0, abs(solution.objective)):
        raise OracleSolveError("El objetivo del solver no concilia con la liquidación del despacho.")
    return result


def solve_rolling_oracle(
    prices: pd.DataFrame,
    battery: BatteryBESS,
    degradation: DegradationConfig,
    options: OracleOptions = OracleOptions(terminal_mode="fixed"),
    *,
    step_hours: int = 24,
    horizon_hours: int = 48,
    on_window: Optional[Callable[[int, int], None]] = None,
) -> OracleResult:
    """Oráculo de horizonte móvil: previsión perfecta limitada a cada ventana.

    Cada ventana optimiza ``horizon_hours``, ejecuta ``step_hours`` y traspasa
    SoC, reparto por tramos y última potencia neta. La ventana que alcanza el
    final de la serie se ejecuta completa. Las duraciones son horas UTC reales,
    por lo que un día de 23 o 25 h no genera huecos ni traslapes.

    Args:
        prices: Serie canónica de 15 min o 1 h.
        battery: Ver ``solve_oracle``.
        degradation: Ver ``solve_oracle``.
        options: ``terminal_mode`` debe ser ``fixed`` o ``value_fn`` y aplica al
            final de cada ventana.
        step_hours: Horas ejecutadas por ventana.
        horizon_hours: Horas optimizadas por ventana.
        on_window: Aviso tras cada ventana: ``(pasos ejecutados, pasos totales)``.

    Raises:
        ValueError: ``cyclic`` o duraciones inconsistentes.
        OracleInfeasibleError: Alguna ventana es infactible.
    """
    if options.terminal_mode == "cyclic":
        raise ValueError("El modo móvil requiere terminal_mode='fixed' o 'value_fn'.")
    if not 1 <= step_hours <= horizon_hours:
        raise ValueError("Se requiere 1 <= step_hours <= horizon_hours.")
    started = time.perf_counter()
    ctx = _make_context(prices, battery, degradation, options)
    step, horizon = int(step_hours / ctx.dt_h), int(horizon_hours / ctx.dt_h)
    total = len(prices)
    segments: Optional[np.ndarray] = None
    energy = battery.soc_mwh - battery.soc_min_mwh
    net = battery.last_net_power_mw
    parts: Dict[str, List[np.ndarray]] = {k: [] for k in ("pc", "pd", "c", "d", "s")}
    windows: List[Dict[str, Any]] = []
    start = 0
    while start < total:
        stop = min(start + horizon, total)
        try:
            _, sol, info = _solve_audited(
                _window_problem(ctx, start, stop, energy, segments, net), options
            )
        except OracleInfeasibleError as exc:
            raise OracleInfeasibleError(f"Ventana que inicia en {prices.index[start]}: {exc}") from exc
        keep = stop - start if stop == total else step
        states = np.clip(sol.segments[: keep + 1], 0.0, ctx.costs.caps_mwh)
        parts["pc"].append(sol.charge[:keep])
        parts["pd"].append(sol.discharge[:keep])
        parts["c"].append(sol.cell_charge[:keep])
        parts["d"].append(sol.cell_discharge[:keep])
        parts["s"].append(states if start == 0 else states[1:])
        windows.append({"start_utc": prices.index[start].isoformat(), "kept_steps": keep, **info})
        segments, energy = states[-1], float(states[-1].sum())
        net = float(sol.discharge[keep - 1] - sol.charge[keep - 1])
        start += keep
        if on_window is not None:
            on_window(start, total)
    return _build_result(
        ctx,
        degradation,
        np.concatenate(parts["pc"]),
        np.concatenate(parts["pd"]),
        np.concatenate(parts["c"]),
        np.concatenate(parts["d"]),
        np.concatenate(parts["s"]),
        time.perf_counter() - started,
        sum(w["n_binaries_final"] for w in windows),
        max(w["mip_gap"] for w in windows),
        {
            "n_windows": len(windows),
            "step_hours": step_hours,
            "horizon_hours": horizon_hours,
            "resolved_with_all_binaries": any(w["resolved_with_all_binaries"] for w in windows),
            "polished_with_fixed_direction": any(w["polished_with_fixed_direction"] for w in windows),
            "energy_balance_residual_mwh": max(w["energy_balance_residual_mwh"] for w in windows),
            "windows": windows,
        },
    )
