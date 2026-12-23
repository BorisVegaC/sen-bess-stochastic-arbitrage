"""Benchmark del oráculo: estrategias de desgaste y prima de arbitraje sub-horario.

Uso, desde la raíz del repo::

    python scripts/run_oracle_benchmark.py --node P.MONTT_______220
        [--start 2024-07-15] [--end 2026-12-20] [--allow-clip]
        [--preset nmc_xu2018] [--replacement-cost 300000]
        [--rolling-horizon-hours 48] [--timing-days 7 30]

Lee ``data/processed/<node>_15min.parquet`` y exporta CSV y JSON a
``results/phase3/``. Son cotas con previsión perfecta, no resultados
alcanzables en operación.

* El rango pedido debe estar completo en el Parquet. ``--allow-clip`` acepta
  recortarlo; queda registrado en el JSON.
* El nombre de los archivos identifica la corrida: rango, preset, costo de
  reemplazo, horizonte y cualquier otro parámetro distinto de su defecto.
* Cada resultado se reliquida desde sus potencias antes de guardarse. Si no
  concilia no se escribe nada.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable, Dict, Final, List, NamedTuple, Optional, Sequence, Tuple

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.atomic_io import json_writer, write_files_atomically  # noqa: E402
from data.cen_loader import QUARTER, load_processed_parquet, resample_15min_to_hourly  # noqa: E402
from data.schema import TZ_LOCAL, local_day_start_utc  # noqa: E402
from optimization.degradation import (  # noqa: E402
    DEGRADATION_MODES,
    DegradationConfig,
    lfp_illustrative,
    nmc_xu2018,
)
from optimization.oracle_milp import (  # noqa: E402
    OracleOptions,
    OracleResult,
    OracleSolveError,
    evaluate_dispatch,
    solve_oracle,
    solve_rolling_oracle,
    upsample_hourly_power,
)
from physics.battery import BatteryBESS  # noqa: E402

PRESETS: Final[Dict[str, Callable[..., DegradationConfig]]] = {
    "nmc_xu2018": nmc_xu2018,
    "lfp_illustrative": lfp_illustrative,
}
HELD: Final[str] = "1h->15min"
DEFAULTS: Final[Dict[str, Any]] = {
    "rolling_step_hours": 24,
    "power_mw": 10.0,
    "capacity_mwh": 40.0,
    "segments": 16,
    "vom": 0.0,
    "backend": "highspy",
}
NAME_TAGS: Final[Dict[str, str]] = {  # parámetros que se agregan al nombre si no son el defecto
    "rolling_step_hours": "step{}h",
    "power_mw": "{}mw",
    "capacity_mwh": "{}mwh",
    "segments": "seg{}",
    "vom": "vom{}",
    "backend": "{}",
}
RECONCILIATION_ATOL_USD: Final[float] = 0.01
RECONCILIATION_RTOL: Final[float] = 1e-6
PROGRESS_EVERY_S: Final[float] = 10.0
LONG_CYCLIC_DAYS: Final[int] = 400


class CoverageError(ValueError):
    """El Parquet no contiene completo el rango pedido."""


class ReconciliationError(RuntimeError):
    """Un resultado no coincide con su propia reliquidación."""


class PriceWindow(NamedTuple):
    """Precios del rango efectivo del benchmark.

    Attributes:
        quarter: Serie de 15 min.
        hourly: Media horaria de esos mismos cuartos.
        available: Primer y último intervalo del Parquet (hora local).
        clipped: True si el rango efectivo es menor que el pedido.
    """

    quarter: pd.DataFrame
    hourly: pd.DataFrame
    available: Tuple[pd.Timestamp, pd.Timestamp]
    clipped: bool


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    """Interpreta y valida los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Benchmark del oráculo MILP (previsión perfecta).")
    parser.add_argument("--node", default="P.MONTT_______220")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "phase3")
    parser.add_argument("--start", type=dt.date.fromisoformat, help="Primer día local (inclusive).")
    parser.add_argument("--end", type=dt.date.fromisoformat, help="Último día local (inclusive).")
    parser.add_argument(
        "--allow-clip", action="store_true", help="Aceptar un Parquet que no cubre todo el rango pedido."
    )
    parser.add_argument("--preset", choices=tuple(PRESETS), default="nmc_xu2018")
    parser.add_argument("--replacement-cost", type=float, help="USD por MWh nominal; por defecto, el del preset.")
    parser.add_argument("--vom", type=float, default=DEFAULTS["vom"], help="USD/MWh AC descargado.")
    parser.add_argument("--segments", type=int, default=DEFAULTS["segments"])
    parser.add_argument("--power-mw", type=float, default=DEFAULTS["power_mw"])
    parser.add_argument("--capacity-mwh", type=float, default=DEFAULTS["capacity_mwh"])
    parser.add_argument("--backend", choices=("highspy", "pyomo"), default=DEFAULTS["backend"])
    parser.add_argument(
        "--rolling-horizon-hours", type=int, help="Usar horizonte móvil en vez de resolver todo el rango."
    )
    parser.add_argument(
        "--rolling-step-hours",
        type=int,
        help=f"Horas ejecutadas por ventana móvil (defecto {DEFAULTS['rolling_step_hours']}).",
    )
    parser.add_argument(
        "--timing-days", type=int, nargs="*", default=[], help="Comparar backends en los primeros N días."
    )
    args = parser.parse_args(argv)
    if args.start is not None and args.end is not None and args.start > args.end:
        parser.error("--start es posterior a --end.")
    if args.rolling_horizon_hours is None and args.rolling_step_hours is not None:
        parser.error("--rolling-step-hours requiere --rolling-horizon-hours.")
    if args.rolling_step_hours is None:
        args.rolling_step_hours = DEFAULTS["rolling_step_hours"]
    if args.rolling_horizon_hours is not None and not 1 <= args.rolling_step_hours <= args.rolling_horizon_hours:
        parser.error("Se requiere 1 <= --rolling-step-hours <= --rolling-horizon-hours.")
    if any(days < 1 for days in args.timing_days):
        parser.error("--timing-days debe ser >= 1.")
    return args


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def _describe(first: pd.Timestamp, last: pd.Timestamp) -> str:
    """Rango en hora local y su cantidad de días."""
    a, b = first.tz_convert(TZ_LOCAL), last.tz_convert(TZ_LOCAL)
    return f"{a:%Y-%m-%d %H:%M} a {b:%Y-%m-%d %H:%M} ({(b.date() - a.date()).days + 1} días)"


def load_prices(
    path: Path, start: Optional[dt.date], end: Optional[dt.date], allow_clip: bool = False
) -> PriceWindow:
    """Carga los días locales ``[start, end]`` a 15 min y deriva la serie horaria equivalente.

    Un extremo ``None`` equivale al del archivo.

    Raises:
        CoverageError: El rango pedido no está completo (y no se aceptó el recorte)
            o no tiene datos en común con el archivo.
        ValueError: Archivo inválido, rango demasiado corto u horas parciales en
            los extremos (que solo se descartan si se aceptó el recorte).
    """
    table = load_processed_parquet(path, expected_freq="15min")
    first = table.index[0] if start is None else local_day_start_utc(start)
    last = table.index[-1] if end is None else local_day_start_utc(end + dt.timedelta(days=1)) - QUARTER
    quarter = table.loc[first:last]
    detail = (
        f"\n  pedido:     {_describe(first, last)}\n  disponible: {_describe(table.index[0], table.index[-1])}"
        f"\n  archivo:    {path}\n"
    )
    if quarter.empty:
        raise CoverageError(f"El Parquet no tiene datos en el rango pedido.{detail}")
    if not allow_clip and (quarter.index[0] != first or quarter.index[-1] != last):
        raise CoverageError(
            f"El Parquet no cubre completo el rango pedido.{detail}"
            "Regenere el histórico con scripts/download_history.py, o use --allow-clip para aceptar el recorte."
        )
    if len(quarter) < 8:
        raise ValueError("El rango pedido no contiene datos suficientes.")
    hourly = resample_15min_to_hourly(quarter, incomplete_edges="drop" if allow_clip else "raise")
    quarter = quarter.loc[hourly.index[0] : hourly.index[-1] + 3 * QUARTER]
    clipped = bool(quarter.index[0] != first or quarter.index[-1] != last)
    local = table["timestamp_local"]
    return PriceWindow(quarter, hourly, (local.iloc[0], local.iloc[-1]), clipped)


# ---------------------------------------------------------------------------
# Nombres de archivo
# ---------------------------------------------------------------------------
def format_quantity(value: float) -> str:
    """Texto determinista para nombres de archivo: ``300000`` -> ``300k``, ``2.5`` -> ``2.5``.

    Solo los múltiplos exactos de 1000 usan ``k``; el resto conserva todos sus
    dígitos (``repr``). Dos valores distintos nunca producen el mismo texto.
    """
    number = float(value) + 0.0  # -0.0 -> 0.0
    if number >= 1000.0 and number % 1000.0 == 0.0:
        return f"{int(number) // 1000}k"
    return repr(number).removesuffix(".0")


def horizon_mode(args: argparse.Namespace) -> str:
    """``cyclic`` o ``rolling<H>h``."""
    return "cyclic" if args.rolling_horizon_hours is None else f"rolling{args.rolling_horizon_hours}h"


def output_stem(
    args: argparse.Namespace, first: pd.Timestamp, last: pd.Timestamp, config: DegradationConfig
) -> str:
    """Nombre, sin extensión, que identifica la corrida por sus parámetros."""
    parts = [
        args.node,
        f"{first:%Y%m%d}",
        f"{last:%Y%m%d}",
        config.name,
        f"rrep{format_quantity(config.replacement_cost_usd_per_mwh)}",
        horizon_mode(args),
    ]
    for name, template in NAME_TAGS.items():
        value = getattr(args, name)
        if value != DEFAULTS[name]:
            parts.append(template.format(value if isinstance(value, str) else format_quantity(value)))
    return "_".join(parts)


# ---------------------------------------------------------------------------
# Resolución
# ---------------------------------------------------------------------------
def window_progress(
    label: str, stamps: pd.Series, every_s: float = PROGRESS_EVERY_S
) -> Callable[[int, int], None]:
    """Aviso de avance del horizonte móvil: a lo más una línea cada ``every_s`` segundos."""
    started = time.perf_counter()
    last_printed = started

    def report(done: int, total: int) -> None:
        nonlocal last_printed
        now = time.perf_counter()
        if done < total and now - last_printed >= every_s:
            last_printed = now
            day = f"{stamps.iloc[done - 1]:%Y-%m-%d}"
            print(f"    {label:<6}{done / total:>5.0%}  {day}  {now - started:.0f} s", flush=True)

    return report


def solve(
    prices: pd.DataFrame, battery: BatteryBESS, config: DegradationConfig, args: argparse.Namespace, label: str
) -> OracleResult:
    """Resuelve el rango completo (frontera cíclica) o con horizonte móvil, informando el avance."""
    if args.rolling_horizon_hours is None:
        print(f"    {label:<6}resolviendo {len(prices)} intervalos en un solo problema...", flush=True)
        result = solve_oracle(prices, battery, config, OracleOptions(backend=args.backend))
    else:
        result = solve_rolling_oracle(
            prices,
            battery,
            config,
            OracleOptions(backend=args.backend, terminal_mode="fixed"),
            step_hours=args.rolling_step_hours,
            horizon_hours=args.rolling_horizon_hours,
            on_window=window_progress(label, prices["timestamp_local"]),
        )
    print(f"    {label:<6}listo en {result.solve_time_s:.1f} s", flush=True)
    return result


def result_row(strategy: str, resolution: str, result: OracleResult) -> Dict[str, Any]:
    """Métricas de un óptimo."""
    return {
        "strategy": strategy,
        "resolution": resolution,
        "gross_revenue_usd": result.gross_revenue_usd,
        "vom_cost_usd": result.vom_cost_usd,
        "milp_degradation_cost_usd": result.milp_degradation_cost_usd,
        "rainflow_degradation_cost_usd": result.rainflow_degradation_cost_usd,
        "net_profit_milp_usd": result.net_profit_milp_usd,
        "net_profit_rainflow_usd": result.net_profit_rainflow_usd,
        "efc_rainflow": result.efc_rainflow,
        "max_cycle_depth": result.rainflow.max_depth,
        "simultaneous_max_mw": result.simultaneous_max_mw,
        "n_binaries": result.n_binaries_used,
        "mip_gap": result.mip_gap,
        "solve_time_s": result.solve_time_s,
        "bound_violation_mwh": 0.0,
    }


def held_row(
    strategy: str, hourly: OracleResult, quarter: pd.DataFrame, battery: BatteryBESS, config: DegradationConfig,
    periodic: bool,
) -> Dict[str, Any]:
    """Despacho horario mantenido constante y liquidado a precios de 15 min."""
    check = evaluate_dispatch(
        quarter,
        upsample_hourly_power(hourly.dispatch["charge_mw"]),
        upsample_hourly_power(hourly.dispatch["discharge_mw"]),
        battery,
        config,
        periodic=periodic,
    )
    row = result_row(strategy, HELD, hourly)
    row.update(
        gross_revenue_usd=check.gross_revenue_usd,
        vom_cost_usd=check.vom_cost_usd,
        milp_degradation_cost_usd=float("nan"),
        rainflow_degradation_cost_usd=check.rainflow.cost_usd,
        net_profit_milp_usd=float("nan"),
        net_profit_rainflow_usd=check.net_profit_usd,
        efc_rainflow=check.rainflow.equivalent_full_cycles,
        max_cycle_depth=check.rainflow.max_depth,
        solve_time_s=0.0,
        bound_violation_mwh=check.bound_violation_mwh,
    )
    return row


# ---------------------------------------------------------------------------
# Reconciliación
# ---------------------------------------------------------------------------
def reconcile_result(
    result: OracleResult, prices: pd.DataFrame, battery: BatteryBESS, config: DegradationConfig, periodic: bool
) -> Dict[str, float]:
    """Reliquida un óptimo por una vía independiente y devuelve los residuos [USD].

    * ``accounting``: neto - (ingreso - VOM - desgaste rainflow).
    * ``gross`` y ``rainflow_wear``: contra ``evaluate_dispatch``, que parte solo
      de las potencias AC y del costo de reemplazo de ``config``.
    * ``optimizer_wear``: desgaste que vio el optimizador, contra el que resulta
      de su trayectoria por tramos con ese mismo costo de reemplazo.

    Los dos últimos fallan si ``--replacement-cost`` no llega por igual al
    optimizador y a la evaluación ex-post.
    """
    power = result.dispatch
    check = evaluate_dispatch(
        prices, power["charge_mw"], power["discharge_mw"], battery, config, periodic=periodic
    )
    costs = config.segment_costs(battery.capacity_mwh, battery.soc_max_frac - battery.soc_min_frac)
    flow = np.diff(result.segment_energy_mwh, axis=0)
    seen = float((np.maximum(flow, 0.0) @ costs.charge_cost + np.maximum(-flow, 0.0) @ costs.discharge_cost).sum())
    net = result.gross_revenue_usd - result.vom_cost_usd - result.rainflow_degradation_cost_usd
    return {
        "accounting": abs(result.net_profit_rainflow_usd - net),
        "gross": abs(result.gross_revenue_usd - check.gross_revenue_usd),
        "rainflow_wear": abs(result.rainflow_degradation_cost_usd - check.rainflow.cost_usd),
        "optimizer_wear": abs(result.milp_degradation_cost_usd - seen),
    }


def reconcile_held(held: Dict[str, Any], hourly: OracleResult) -> Dict[str, float]:
    """Residuos del despacho horario liquidado a 15 min, que debe igualar al óptimo de 1 h."""
    net = held["gross_revenue_usd"] - held["vom_cost_usd"] - held["rainflow_degradation_cost_usd"]
    return {
        "accounting": abs(held["net_profit_rainflow_usd"] - net),
        "held_vs_hourly": abs(held["net_profit_rainflow_usd"] - hourly.net_profit_rainflow_usd),
    }


def require_reconciled(label: str, residuals: Dict[str, float], gross: float, wear: float) -> None:
    """Exige que cada residuo esté dentro de tolerancia.

    Raises:
        ReconciliationError: Con el residuo, la tolerancia y la corrida afectada.
    """
    tolerance = RECONCILIATION_ATOL_USD + RECONCILIATION_RTOL * (abs(gross) + abs(wear))
    for name, residual in residuals.items():
        if not residual <= tolerance:  # también rechaza NaN
            raise ReconciliationError(
                f"{label}: no concilia '{name}': residuo de {residual:.6g} USD con tolerancia de {tolerance:.3g} USD."
            )


def run_strategy(
    window: PriceWindow, battery: BatteryBESS, config: DegradationConfig, args: argparse.Namespace
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Resuelve y concilia una estrategia; devuelve sus filas y sus mayores residuos.

    Los despachos no sobreviven a esta función: solo se conservan las métricas.
    """
    mode, periodic = config.mode, args.rolling_horizon_hours is None
    coarse = solve(window.hourly, battery, config, args, "1h")
    fine = solve(window.quarter, battery, config, args, "15min")
    held = held_row(mode, coarse, window.quarter, battery, config, periodic)
    audits = {
        f"{mode} 1h": (coarse, reconcile_result(coarse, window.hourly, battery, config, periodic)),
        f"{mode} 15min": (fine, reconcile_result(fine, window.quarter, battery, config, periodic)),
        f"{mode} {HELD}": (coarse, reconcile_held(held, coarse)),
    }
    worst: Dict[str, float] = {}
    for label, (result, residuals) in audits.items():
        require_reconciled(label, residuals, result.gross_revenue_usd, result.rainflow_degradation_cost_usd)
        for name, residual in residuals.items():
            worst[name] = max(worst.get(name, 0.0), residual)
    return [result_row(mode, "15min", fine), result_row(mode, "1h", coarse), held], worst


def premium_table(table: pd.DataFrame) -> pd.DataFrame:
    """Prima sub-horaria: óptimo de 15 min menos despacho horario realizable."""
    indexed = table.set_index(["resolution", "strategy"])
    columns = ["gross_revenue_usd", "net_profit_rainflow_usd"]
    fine, held = indexed.loc["15min", columns], indexed.loc[HELD, columns]
    out = pd.DataFrame(index=fine.index)
    for column, label in zip(columns, ("gross", "net")):
        out[f"{label}_premium_usd"] = fine[column] - held[column]
        base = held[column].where(held[column] > 1.0)  # sin base positiva, el % no significa nada
        out[f"{label}_premium_pct"] = 100.0 * out[f"{label}_premium_usd"] / base
    return out


def timing_table(
    quarter: pd.DataFrame, battery: BatteryBESS, config: DegradationConfig, days: Sequence[int]
) -> List[Dict[str, Any]]:
    """Tiempos de ambos backends en los primeros N días locales del rango (de 23, 24 o 25 h)."""
    rows: List[Dict[str, Any]] = []
    day = quarter["timestamp_local"].dt.date
    for n_days in days:
        last_day = day.iloc[0] + dt.timedelta(days=n_days - 1)
        if last_day > day.iloc[-1]:
            print(f"[AVISO] El rango no alcanza {n_days} días; se omite en la comparación de tiempos.")
            continue
        prices = quarter[day <= last_day]
        for backend in ("highspy", "pyomo"):
            result = solve_oracle(prices, battery, config, OracleOptions(backend=backend))
            rows.append(
                {
                    "days": n_days,
                    "backend": backend,
                    "time_s": result.solve_time_s,
                    "net_profit_milp_usd": result.net_profit_milp_usd,
                }
            )
            print(f"  {n_days:>4} días  {backend:<8}{result.solve_time_s:>9.1f} s", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def print_results(table: pd.DataFrame, premium: pd.DataFrame, worst: Dict[str, float]) -> None:
    """Tabla de resultados, prima sub-horaria y residuo de conciliación."""
    columns = {
        "strategy": "strategy",
        "resolution": "resolution",
        "gross_revenue_usd": "ingreso_usd",
        "vom_cost_usd": "vom_usd",
        "rainflow_degradation_cost_usd": "desgaste_usd",
        "net_profit_rainflow_usd": "neto_usd",
        "efc_rainflow": "efc",
        "max_cycle_depth": "dod_max",
        "solve_time_s": "t_s",
    }
    if not table["vom_cost_usd"].any():
        del columns["vom_cost_usd"]
    shown = table[list(columns)].rename(columns=columns)
    print("\nResultados (desgaste y neto evaluados ex-post con rainflow)")
    print(shown.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print("\nPrima sub-horaria (óptimo 15 min - despacho 1h constante a precios 15 min)")
    print(premium.to_string(float_format=lambda v: f"{v:,.2f}", na_rep="n/a"))
    print(f"\nReconciliación: neto = ingreso - VOM - desgaste; residuo máximo {max(worst.values()):.2g} USD.")


def build_report(
    args: argparse.Namespace,
    window: PriceWindow,
    battery: BatteryBESS,
    base: DegradationConfig,
    table: pd.DataFrame,
    premium: pd.DataFrame,
    worst: Dict[str, float],
    timings: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Contenido del JSON. ``actual_*`` son el inicio del primer y del último intervalo usados."""
    quarter = window.quarter
    local = quarter["timestamp_local"]
    times = table[table["resolution"] != HELD].pivot(index="strategy", columns="resolution", values="solve_time_s")
    return {
        "node": args.node,
        "actual_start": local.iloc[0].isoformat(),
        "actual_end": local.iloc[-1].isoformat(),
        "n_days": int(local.dt.date.nunique()),
        "n_intervals": len(quarter),
        "n_imputed_quarters": int(quarter["is_imputed"].sum()),
        "replacement_cost": base.replacement_cost_usd_per_mwh,
        "degradation_model": base.name,
        "horizon_mode": horizon_mode(args),
        "solver_backend": args.backend,
        "clipped": window.clipped,
        "strategy_times_s": {
            str(strategy): {**row.to_dict(), "total": float(row.sum())} for strategy, row in times.iterrows()
        },
        "reconciliation": {
            "identity": "net_profit_rainflow = gross_revenue - vom_cost - rainflow_degradation_cost",
            "tolerance": {"absolute_usd": RECONCILIATION_ATOL_USD, "relative": RECONCILIATION_RTOL},
            "max_residual_usd": worst,
        },
        "data": {
            "requested_start": None if args.start is None else args.start.isoformat(),
            "requested_end": None if args.end is None else args.end.isoformat(),
            "available_start_local": str(window.available[0]),
            "available_end_local": str(window.available[1]),
            "start_local": str(local.iloc[0]),
            "end_local": str(local.iloc[-1]),
            "n_intervals_15min": len(quarter),
            "n_imputed_15min": int(quarter["is_imputed"].sum()),
        },
        "battery": {
            "power_max_mw": battery.power_max_mw,
            "capacity_mwh": battery.capacity_mwh,
            "eta_charge": battery.eta_charge,
            "eta_discharge": battery.eta_discharge,
            "soc_min_frac": battery.soc_min_frac,
            "soc_max_frac": battery.soc_max_frac,
            "initial_soc_mwh": battery.soc_mwh,
        },
        "degradation": {k: v for k, v in asdict(base).items() if k != "mode"},
        "horizon": describe_horizon(args),
        "backend": args.backend,
        "versions": {name: version(name) for name in ("pyomo", "highspy", "scipy", "pandas")},
        "results": json.loads(table.to_json(orient="records")),
        "sub_hourly_premium": json.loads(premium.reset_index().to_json(orient="records")),
        "backend_timings": timings,
    }


def save_outputs(folder: Path, stem: str, table: pd.DataFrame, report: Dict[str, Any]) -> Tuple[Path, Path]:
    """Guarda CSV y JSON de forma atómica; devuelve sus rutas.

    Si la versión anterior no se puede reemplazar (en Windows, por estar abierta
    en otro programa) la corrida no se pierde: se guarda con la hora en el nombre.
    """

    def write(name: str) -> Tuple[Path, Path]:
        csv_path, json_path = folder / f"{name}.csv", folder / f"{name}.json"
        write_files_atomically(
            {csv_path: lambda path: table.to_csv(path, index=False), json_path: json_writer(report)}
        )
        return csv_path, json_path

    try:
        return write(stem)
    except PermissionError as exc:
        alternative = f"{stem}_{dt.datetime.now():%Y%m%dT%H%M%S}"
        print(f"[AVISO] No se pudo reemplazar {stem} ({exc}); se guarda como {alternative}.")
        return write(alternative)


def describe_horizon(args: argparse.Namespace) -> str:
    """Horizonte en palabras."""
    if args.rolling_horizon_hours is None:
        return "completo cíclico"
    return f"móvil {args.rolling_step_hours}/{args.rolling_horizon_hours} h"


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ejecuta el benchmark; 0 si terminó, 1 si falló una resolución o no concilia, 2 por datos."""
    args = parse_args(argv)
    path = args.data_dir / f"{args.node}_15min.parquet"
    try:
        window = load_prices(path, args.start, args.end, args.allow_clip)
        battery = BatteryBESS(power_max_mw=args.power_mw, capacity_mwh=args.capacity_mwh)
        overrides: Dict[str, Any] = {"n_segments": args.segments, "vom_usd_per_mwh": args.vom}
        if args.replacement_cost is not None:
            overrides["replacement_cost_usd_per_mwh"] = args.replacement_cost
        base = PRESETS[args.preset](**overrides)
    except FileNotFoundError:
        print(f"[ERROR] No existe {path}. Ejecute antes scripts/download_history.py.")
        return 2
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 2

    quarter = window.quarter
    first, last = quarter["timestamp_local"].iloc[0], quarter["timestamp_local"].iloc[-1]
    n_days = int(quarter["timestamp_local"].dt.date.nunique())
    print(
        f"Nodo {args.node} | {first} a {last} | {n_days} días, {len(quarter)} intervalos | "
        f"horizonte {describe_horizon(args)}"
    )
    if window.clipped:
        print(
            f"[AVISO] RANGO RECORTADO por --allow-clip: se pidió {args.start or 'el inicio'} a "
            f"{args.end or 'el final'}; los resultados solo representan los {n_days} días indicados arriba."
        )
    print(
        f"Batería {args.power_mw:g} MW / {args.capacity_mwh:g} MWh | degradación {base.name} con reemplazo a "
        f"{base.replacement_cost_usd_per_mwh:,.10g} USD/MWh: {base.source}"
    )
    if base.is_illustrative:
        print("[AVISO] Parámetros de degradación ILUSTRATIVOS: no usar para decisiones de inversión.")
    if args.rolling_horizon_hours is None and n_days > LONG_CYCLIC_DAYS:
        print(
            f"[AVISO] {n_days} días en un solo problema pueden exigir varios GB de memoria y decenas de "
            "minutos por estrategia; considere --rolling-horizon-hours 48."
        )
    print(f"Cuartos imputados en el rango: {int(quarter['is_imputed'].sum())}\n")

    rows: List[Dict[str, Any]] = []
    worst: Dict[str, float] = {}
    timings: List[Dict[str, Any]] = []
    try:
        for number, mode in enumerate(DEGRADATION_MODES, start=1):
            print(f"  [{number}/{len(DEGRADATION_MODES)}] {mode}", flush=True)
            new_rows, residuals = run_strategy(window, battery, base.with_mode(mode), args)
            rows += new_rows
            worst = {name: max(worst.get(name, 0.0), value) for name, value in residuals.items()}
        if args.timing_days:
            print("\nTiempos por backend (xu_kirschen_pwl, 15 min):")
            timings = timing_table(quarter, battery, base.with_mode("xu_kirschen_pwl"), args.timing_days)
    except (OracleSolveError, ReconciliationError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    table = pd.DataFrame(rows)
    premium = premium_table(table)
    print_results(table, premium, worst)
    report = build_report(args, window, battery, base, table, premium, worst, timings)
    csv_path, json_path = save_outputs(args.output, output_stem(args, first, last, base), table, report)
    print(f"\nArchivos:\n  {csv_path}\n  {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
