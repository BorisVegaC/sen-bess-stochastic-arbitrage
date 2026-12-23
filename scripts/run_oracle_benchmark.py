"""Benchmark del oráculo: estrategias de desgaste y prima de arbitraje sub-horario.

Uso, desde la raíz del repo::

    python scripts/run_oracle_benchmark.py --node P.MONTT_______220
        [--start 2026-04-01] [--end 2026-04-30] [--preset nmc_xu2018]
        [--rolling-horizon-hours 48] [--timing-days 7 30]

Lee ``data/processed/<node>_15min.parquet`` y exporta CSV y JSON a
``results/phase3/``. Son cotas con previsión perfecta, no resultados
alcanzables en operación.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable, Dict, Final, List, Optional, Sequence, Tuple

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from data.cen_loader import load_processed_parquet, resample_15min_to_hourly  # noqa: E402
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


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    """Interpreta los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Benchmark del oráculo MILP (previsión perfecta).")
    parser.add_argument("--node", default="P.MONTT_______220")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "phase3")
    parser.add_argument("--start", type=dt.date.fromisoformat, help="Primer día local (inclusive).")
    parser.add_argument("--end", type=dt.date.fromisoformat, help="Último día local (inclusive).")
    parser.add_argument("--preset", choices=tuple(PRESETS), default="nmc_xu2018")
    parser.add_argument("--replacement-cost", type=float, help="USD por MWh nominal; por defecto, el del preset.")
    parser.add_argument("--vom", type=float, default=0.0, help="USD/MWh AC descargado.")
    parser.add_argument("--segments", type=int, default=16)
    parser.add_argument("--power-mw", type=float, default=10.0)
    parser.add_argument("--capacity-mwh", type=float, default=40.0)
    parser.add_argument("--backend", choices=("highspy", "pyomo"), default="highspy")
    parser.add_argument(
        "--rolling-horizon-hours", type=int, help="Usar horizonte móvil en vez de resolver todo el rango."
    )
    parser.add_argument("--rolling-step-hours", type=int, default=24)
    parser.add_argument(
        "--timing-days", type=int, nargs="*", default=[], help="Comparar backends en los primeros N días."
    )
    return parser.parse_args(argv)


def load_prices(path: Path, start: Optional[dt.date], end: Optional[dt.date]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Carga 15 min, recorta por fecha local y deriva la serie horaria equivalente."""
    quarter = load_processed_parquet(path, expected_freq="15min")
    day = quarter["timestamp_local"].dt.date
    keep = pd.Series(True, index=quarter.index)
    if start is not None:
        keep &= day >= start
    if end is not None:
        keep &= day <= end
    quarter = quarter[keep]
    if len(quarter) < 8:
        raise ValueError("El rango pedido no contiene datos suficientes.")
    hourly = resample_15min_to_hourly(quarter, incomplete_edges="drop")
    first, last = hourly.index[0], hourly.index[-1] + pd.Timedelta(minutes=45)
    return quarter.loc[first:last], hourly


def solve(
    prices: pd.DataFrame, battery: BatteryBESS, config: DegradationConfig, args: argparse.Namespace
) -> OracleResult:
    """Resuelve el rango completo (frontera cíclica) o con horizonte móvil."""
    if args.rolling_horizon_hours is None:
        return solve_oracle(prices, battery, config, OracleOptions(backend=args.backend))
    return solve_rolling_oracle(
        prices,
        battery,
        config,
        OracleOptions(backend=args.backend, terminal_mode="fixed"),
        step_hours=args.rolling_step_hours,
        horizon_hours=args.rolling_horizon_hours,
    )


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
    """Tiempos de ambos backends en los primeros N días del rango."""
    rows: List[Dict[str, Any]] = []
    for n_days in days:
        prices = quarter.iloc[: 96 * n_days]
        if len(prices) < 96 * n_days:
            print(f"[AVISO] El rango no alcanza {n_days} días; se omite en la comparación de tiempos.")
            continue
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ejecuta el benchmark; 0 si terminó, 1 si falló una resolución, 2 por datos."""
    args = parse_args(argv)
    path = args.data_dir / f"{args.node}_15min.parquet"
    try:
        quarter, hourly = load_prices(path, args.start, args.end)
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

    first, last = quarter["timestamp_local"].iloc[0], quarter["timestamp_local"].iloc[-1]
    method = "completo cíclico" if args.rolling_horizon_hours is None else (
        f"móvil {args.rolling_step_hours}/{args.rolling_horizon_hours} h"
    )
    print(f"Nodo {args.node} | {first} a {last} | {len(quarter)} intervalos | horizonte {method}")
    print(f"Batería {args.power_mw:g} MW / {args.capacity_mwh:g} MWh | degradación {base.name}: {base.source}")
    if base.is_illustrative:
        print("[AVISO] Parámetros de degradación ILUSTRATIVOS: no usar para decisiones de inversión.")
    print(f"Cuartos imputados en el rango: {int(quarter['is_imputed'].sum())}\n")

    rows: List[Dict[str, Any]] = []
    try:
        for mode in DEGRADATION_MODES:
            config = base.with_mode(mode)
            coarse = solve(hourly, battery, config, args)
            fine = solve(quarter, battery, config, args)
            rows.append(result_row(mode, "15min", fine))
            rows.append(result_row(mode, "1h", coarse))
            rows.append(
                held_row(mode, coarse, quarter, battery, config, periodic=args.rolling_horizon_hours is None)
            )
            print(f"  {mode}: 15min {fine.solve_time_s:.1f} s, 1h {coarse.solve_time_s:.1f} s", flush=True)
        timings: List[Dict[str, Any]] = []
        if args.timing_days:
            print("\nTiempos por backend (xu_kirschen_pwl, 15 min):")
            timings = timing_table(quarter, battery, base.with_mode("xu_kirschen_pwl"), args.timing_days)
    except OracleSolveError as exc:
        print(f"[ERROR] {exc}")
        return 1

    table = pd.DataFrame(rows)
    premium = premium_table(table)
    shown = table[
        [
            "strategy",
            "resolution",
            "gross_revenue_usd",
            "rainflow_degradation_cost_usd",
            "net_profit_rainflow_usd",
            "efc_rainflow",
            "max_cycle_depth",
            "solve_time_s",
        ]
    ].rename(
        columns={
            "gross_revenue_usd": "ingreso_usd",
            "rainflow_degradation_cost_usd": "desgaste_usd",
            "net_profit_rainflow_usd": "neto_usd",
            "efc_rainflow": "efc",
            "max_cycle_depth": "dod_max",
            "solve_time_s": "t_s",
        }
    )
    print("\nResultados (desgaste y neto evaluados ex-post con rainflow)")
    print(shown.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print("\nPrima sub-horaria (óptimo 15 min - despacho 1h constante a precios 15 min)")
    print(premium.to_string(float_format=lambda v: f"{v:,.2f}", na_rep="n/a"))

    args.output.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.rolling_horizon_hours is None else f"_rolling{args.rolling_horizon_hours}h"
    stem = f"{args.node}_{first:%Y%m%d}_{last:%Y%m%d}_{base.name}{suffix}"
    csv_path, json_path = args.output / f"{stem}.csv", args.output / f"{stem}.json"
    table.to_csv(csv_path, index=False)
    report = {
        "node": args.node,
        "data": {
            "start_local": str(first),
            "end_local": str(last),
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
        "horizon": method,
        "backend": args.backend,
        "versions": {name: version(name) for name in ("pyomo", "highspy", "scipy", "pandas")},
        "results": json.loads(table.to_json(orient="records")),
        "sub_hourly_premium": json.loads(premium.reset_index().to_json(orient="records")),
        "backend_timings": timings,
    }
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nArchivos:\n  {csv_path}\n  {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
