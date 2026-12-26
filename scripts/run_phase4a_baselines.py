"""Baselines causales walk-forward y su techo con previsión perfecta (Fase 4A).

Uso, desde la raíz del repo::

    python scripts/run_phase4a_baselines.py [--nodes BARRA ...] [--rreps 100000 300000]
        [--start-eval 2024-08-12] [--end-eval 2026-12-20] [--info-lag-hours 0]
        [--models MODELO ...] [--resolutions 15min 1h] [--quantiles 0.25 0.75]
        [--jobs 8] [--resume] [--output-dir results/phase4a]

Lee ``data/processed/<barra>_15min.parquet`` (la serie de 1 h se deriva de esos
mismos cuartos, como en la Fase 3) y guarda cada corrida apenas termina. Los
nombres incluyen barra, rango, ``R_rep``, desfase, resolución y modelo.

* ``--info-lag-hours``: horas entre la operación y la publicación del precio. Con
  0 se supone conocido apenas termina cada intervalo, lo que es optimista para
  el CMg real; 24 mide esa sensibilidad.
* ``--resume``: omite las corridas ya guardadas con los mismos parámetros y
  precios. Sin esta opción se recalculan y reemplazan.
* La captura se mide contra ``oracle_48h_oos`` con igual barra, rango, ``R_rep``,
  desfase y resolución; si no está en disco queda vacía.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, Final, Iterator, List, NamedTuple, Optional, Sequence, Tuple

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
for _folder in (ROOT / "src", ROOT / "scripts"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import pandas as pd  # noqa: E402

from backtest.baseline_runs import (  # noqa: E402
    BASELINES,
    ORACLE,
    RESOLUTIONS,
    RunSpec,
    dispatch_baseline,
    price_fingerprint,
)
from backtest.policies import DEFAULT_QUANTILES, check_quantiles  # noqa: E402
from backtest.run_store import compare_runs, is_complete, run_and_save  # noqa: E402
from backtest.walk_forward import ONE_DAY, evaluation_slice  # noqa: E402
from run_oracle_benchmark import format_quantity, load_prices  # noqa: E402

DEFAULT_NODES: Final[Sequence[str]] = ("P.MONTT_______220", "CRUCERO_______220")
MAX_JOBS: Final[int] = 61  # límite de ProcessPoolExecutor en Windows
SECTIONS: Final[Dict[str, str]] = {
    "techo": "TECHO EX-POST (ve el futuro; no es una estrategia)",
    "day_ahead": "DAY-AHEAD CAUSAL",
    "real_time": "TIEMPO REAL REACTIVO (decide cada intervalo; no comparable con day-ahead)",
}
SHOWN: Final[Dict[str, Tuple[str, Callable[[float], str]]]] = {
    "ingreso_usd": ("ingreso_usd", "{:,.0f}".format),
    "desgaste_usd": ("desgaste_usd", "{:,.0f}".format),
    "neto_usd": ("neto_usd", "{:,.0f}".format),
    "neto_usd_mw_yr": ("neto_usd_mw_año", "{:,.0f}".format),
    "capture_rate_net": ("captura_neta", "{:.1%}".format),
    "efc": ("efc", "{:,.1f}".format),
    "pct_days_negative_net": ("días_neg_%", "{:.1f}".format),
    "subhourly_premium_usd": ("prima_15min_usd", "{:,.0f}".format),
    "wape": ("wape", "{:.1%}".format),
}


class Market(NamedTuple):
    """Precios de una barra, desde el inicio del Parquet hasta ``--end-eval``."""

    quarter: pd.DataFrame
    hourly: pd.DataFrame
    sha256: str


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    """Interpreta y valida los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Baselines causales walk-forward (Fase 4A).")
    parser.add_argument("--nodes", nargs="+", default=list(DEFAULT_NODES))
    parser.add_argument("--rreps", nargs="+", type=float, default=[100_000.0, 300_000.0], help="USD por MWh nominal.")
    parser.add_argument("--start-eval", type=dt.date.fromisoformat, default=dt.date(2024, 8, 12))
    parser.add_argument("--end-eval", type=dt.date.fromisoformat, default=dt.date(2026, 12, 20), help="Inclusive.")
    parser.add_argument("--info-lag-hours", type=int, default=0, help="Desfase de publicación (defecto %(default)s).")
    parser.add_argument("--models", nargs="+", choices=tuple(BASELINES), default=list(BASELINES), metavar="MODELO",
                        help=f"Opciones: {', '.join(BASELINES)}.")
    parser.add_argument("--resolutions", nargs="+", choices=tuple(RESOLUTIONS), default=list(RESOLUTIONS))
    parser.add_argument("--quantiles", nargs=2, type=float, default=DEFAULT_QUANTILES, metavar=("BAJO", "ALTO"))
    parser.add_argument("--jobs", type=int, default=1, help="Procesos en paralelo (defecto %(default)s).")
    parser.add_argument("--resume", action="store_true", help="Omitir las corridas ya completas.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "phase4a")
    args = parser.parse_args(argv)
    if args.start_eval > args.end_eval:
        parser.error("--start-eval es posterior a --end-eval.")
    if args.info_lag_hours < 0:
        parser.error("--info-lag-hours debe ser >= 0.")
    if not 1 <= args.jobs <= MAX_JOBS:
        parser.error(f"--jobs debe estar entre 1 y {MAX_JOBS}.")
    if not all(math.isfinite(rrep) and rrep > 0.0 for rrep in args.rreps):
        parser.error("--rreps deben ser finitos y > 0.")
    try:
        args.quantiles = check_quantiles(tuple(args.quantiles))
    except ValueError as exc:
        parser.error(f"--quantiles: {exc}")
    for name in ("nodes", "rreps", "models", "resolutions"):  # dos procesos nunca escriben la misma corrida
        setattr(args, name, list(dict.fromkeys(getattr(args, name))))
    return args


# ---------------------------------------------------------------------------
# Preparación
# ---------------------------------------------------------------------------
def load_market(path: Path, start_eval: dt.date, end_eval: dt.date) -> Market:
    """Carga una barra y verifica que cubra el rango de evaluación.

    Raises:
        ValueError: El Parquet es inválido o no cubre el rango.
    """
    window = load_prices(path, None, end_eval)
    evaluation_slice(window.quarter, start_eval, end_eval)
    return Market(window.quarter, window.hourly, price_fingerprint(window.quarter))


def plan_tasks(args: argparse.Namespace, markets: Dict[str, Market]) -> List[RunSpec]:
    """Una tarea por barra, ``R_rep``, modelo y resolución de decisión."""
    return [
        RunSpec(
            node, args.start_eval, args.end_eval, rrep, args.info_lag_hours, model, freq, market.sha256, args.quantiles
        )
        for node, market in markets.items()
        for rrep in args.rreps
        for freq in args.resolutions
        for model in args.models
    ]


def check_history(tasks: Sequence[RunSpec], markets: Dict[str, Market]) -> None:
    """Ejecuta los dos primeros días de cada modelo a 1 h, para detectar falta de historia antes de empezar.

    Raises:
        ValueError: Con la barra, el modelo y los días que faltan.
    """
    for spec in {(task.node, task.model): task for task in tasks}.values():
        trial = replace(spec, freq="1h", end_eval=min(spec.start_eval + ONE_DAY, spec.end_eval))
        try:
            dispatch_baseline(trial, markets[spec.node].hourly)
        except ValueError as exc:
            raise ValueError(f"{spec.node}, {spec.model}: {exc}") from exc


def group_stem(spec: RunSpec) -> str:
    """Parte del nombre común a las corridas que se comparan entre sí."""
    return "_".join(
        [
            spec.node,
            f"{spec.start_eval:%Y%m%d}",
            f"{spec.end_eval:%Y%m%d}",
            spec.degradation().name,
            f"rrep{format_quantity(spec.replacement_cost_usd_per_mwh)}",
            f"lag{spec.info_lag_hours}h",
        ]
    )


def run_stems(spec: RunSpec) -> Dict[str, str]:
    """Resolución de liquidación -> nombre base de su corrida."""
    return {
        resolution: f"{group_stem(spec)}_{resolution.replace('->', '-to-')}_{spec.label}"
        for resolution in RESOLUTIONS[spec.freq]
    }


# ---------------------------------------------------------------------------
# Ejecución
# ---------------------------------------------------------------------------
def execute(
    tasks: Sequence[RunSpec], markets: Dict[str, Market], folder: Path, jobs: int
) -> Iterator[Tuple[RunSpec, Optional[Dict[str, Any]], Optional[Exception]]]:
    """Entrega cada tarea al terminar, con su informe o su error. Una falla no detiene a las demás."""
    arguments = {
        spec: (spec, markets[spec.node].quarter, markets[spec.node].hourly, folder, run_stems(spec)) for spec in tasks
    }
    if min(jobs, len(tasks)) <= 1:
        for spec in tasks:
            try:
                yield spec, run_and_save(*arguments[spec]), None
            except Exception as exc:  # se informa al usuario y sigue la próxima
                yield spec, None, exc
        return
    # Con la acción por defecto, Ctrl+C termina a los procesos hijos de inmediato; ningún archivo queda a medias.
    with ProcessPoolExecutor(
        min(jobs, len(tasks)), initializer=signal.signal, initargs=(signal.SIGINT, signal.SIG_DFL)
    ) as pool:
        futures = {pool.submit(run_and_save, *arguments[spec]): spec for spec in tasks}
        try:
            for future in as_completed(futures):
                error = future.exception()
                if error is not None and not isinstance(error, Exception):
                    raise error
                yield futures[future], None if error else future.result(), error
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def run_all(tasks: Sequence[RunSpec], markets: Dict[str, Market], folder: Path, jobs: int) -> int:
    """Ejecuta las tareas informando el avance; devuelve cuántas fallaron."""
    failures, started = 0, time.perf_counter()
    for done, (spec, report, error) in enumerate(execute(tasks, markets, folder, jobs), start=1):
        name = (
            f"[{done:>3}/{len(tasks)}] {spec.node} rrep{format_quantity(spec.replacement_cost_usd_per_mwh)} "
            f"{spec.freq:<5} {spec.label}"
        )
        if report is None:
            failures += 1
            print(f"  {name}\n[ERROR] {type(error).__name__}: {error}", flush=True)
        else:
            print(
                f"  {name:<72} neto {report['summary']['neto_usd']:>13,.0f} USD  {report['elapsed_s']:>5.0f} s  "
                f"(total {(time.perf_counter() - started) / 60:.1f} min)",
                flush=True,
            )
    return failures


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def print_comparison(rows: Sequence[Dict[str, Any]]) -> None:
    """Una tabla por sección: techo, day-ahead y tiempo real nunca se mezclan."""
    for track, title in SECTIONS.items():
        section = [row for row in rows if row["track"] == track]
        if section:
            table = {"modelo": [row["model"] for row in section], "resolución": [row["resolution"] for row in section]}
            for column, (heading, fmt) in SHOWN.items():
                table[heading] = ["-" if row[column] is None else fmt(row[column]) for row in section]
            body = pd.DataFrame(table).to_string(index=False)
            print(f"\n  {title}\n" + "\n".join(f"  {line}" for line in body.splitlines()))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ejecuta la matriz; 0 si terminó, 1 si falló o se interrumpió alguna corrida, 2 por datos."""
    args = parse_args(argv)
    try:
        markets = {
            node: load_market(args.data_dir / f"{node}_15min.parquet", args.start_eval, args.end_eval)
            for node in args.nodes
        }
        tasks = plan_tasks(args, markets)
        check_history(tasks, markets)
    except FileNotFoundError as exc:
        print(f"[ERROR] No existe {exc.filename}. Ejecute antes scripts/download_history.py.")
        return 2
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 2

    pending = [
        spec
        for spec in tasks
        if not (
            args.resume
            and all(
                is_complete(args.output_dir, stem, spec.identity(resolution))
                for resolution, stem in run_stems(spec).items()
            )
        )
    ]
    pending.sort(key=lambda spec: spec.freq != "15min")  # las largas primero: reparte mejor entre procesos
    print(
        f"Evaluación {args.start_eval} a {args.end_eval} ({(args.end_eval - args.start_eval).days + 1} días) | "
        f"desfase de publicación {args.info_lag_hours} h | {len(tasks)} tareas, {len(tasks) - len(pending)} ya "
        f"completas | {min(args.jobs, max(len(pending), 1))} proceso(s)",
        flush=True,
    )
    try:
        failures = run_all(pending, markets, args.output_dir, args.jobs)
    except KeyboardInterrupt:
        print("\n[AVISO] Interrumpido. Lo terminado quedó guardado; repita el comando con --resume para continuar.")
        return 1

    for spec in {group_stem(task): task for task in tasks}.values():
        rows = compare_runs(args.output_dir, group_stem(spec), spec.shared_identity())
        print(
            f"\n{spec.node} | R_rep {spec.replacement_cost_usd_per_mwh:,.10g} USD/MWh | "
            f"desfase {spec.info_lag_hours} h"
        )
        print_comparison(rows)
        if rows and not any(row["model"] == ORACLE for row in rows):
            print(f"[AVISO] Sin {ORACLE} con estos parámetros en disco: captura y arrepentimiento quedan vacíos.")
    print(f"\nArchivos en {args.output_dir}")
    if failures:
        print(f"[ERROR] Fallaron {failures} de {len(pending)} tareas; repita con --resume para reintentar solo esas.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
