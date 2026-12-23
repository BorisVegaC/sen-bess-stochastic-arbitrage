"""Descarga resumible del CMg real de 15 min, o ensamblaje sin red, a Parquet validados.

Uso, desde la raíz del repo::

    python scripts/download_history.py [--nodes BARRA ...] [--start 2024-07-15]
        [--end 2026-12-20] [--chunk-days 7] [--dst-missing-policy ffill]
        [--max-gap-hours 1.5] [--offline]

Los huecos fuera de DST de hasta 1.5 h (6 cuartos) se imputan con ffill y
quedan marcados; uno mayor, o uno al inicio del rango, aborta la barra
(``--max-gap-hours``).

Cada bloque queda en ``data/raw/api_cache/<barra>/<inicio>_<fin>.json``; si la
ejecución se interrumpe, repetir el mismo comando continúa donde quedó. Con
``--offline`` se usan solo esos bloques, tal como están (preliminares e
incompletos incluidos): no se crea el cliente HTTP ni se requiere llave, y si
falta alguno no se escribe nada.

Los dos Parquet y ``<barra>_audit.json`` se reemplazan juntos y de forma
atómica, solo si el resultado cuadra con el calendario. La auditoría de una
corrida fallida queda aparte, en ``<barra>_audit_failed.json``.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import logging
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Final, List, Optional, Sequence

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.api_cache import ChunkProblem, OfflineCacheError, plan_chunks, read_cached_range  # noqa: E402
from data.atomic_io import json_writer, write_files_atomically  # noqa: E402
from data.cen_api import CenApiClient, CenApiError, ChunkInfo, Record  # noqa: E402
from data.cen_loader import (  # noqa: E402
    QUARTER,
    DataGapError,
    api_records_to_canonical_df,
    audit_dst_rows,
    parquet_writer,
    resample_15min_to_hourly,
)
from data.diagnostics import (  # noqa: E402
    compute_market_diagnostics,
    format_diagnostics_report,
    format_resolution_comparison,
    fx_implicit_quality,
)
from data.schema import CMG_COLUMN, HOUR, TZ_LOCAL, local_day_start_utc  # noqa: E402

CACHE_DIR: Final[Path] = ROOT / "data" / "raw" / "api_cache"
PROCESSED_DIR: Final[Path] = ROOT / "data" / "processed"
DEFAULT_MAX_GAP_HOURS: Final[float] = 1.5  # 6 cuartos: máximo verificado en el histórico
DEFAULT_NODES: Final[Sequence[str]] = ("P.MONTT_______220", "CRUCERO_______220")

OnChunk = Callable[[ChunkInfo], None]
FetchNode = Callable[[str, OnChunk], List[Record]]


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    """Interpreta y valida los argumentos."""
    parser = argparse.ArgumentParser(description="Histórico de CMg real (15 min y 1 h) desde la API v4.")
    parser.add_argument("--nodes", nargs="+", default=list(DEFAULT_NODES), help="Valores exactos de barra_transf.")
    parser.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2024, 7, 15))
    parser.add_argument("--end", type=dt.date.fromisoformat, default=dt.date(2026, 12, 20))
    parser.add_argument("--chunk-days", type=int, default=7)
    parser.add_argument("--dst-missing-policy", choices=("ffill", "raise"), default="ffill")
    parser.add_argument(
        "--max-gap-hours",
        type=float,
        default=DEFAULT_MAX_GAP_HOURS,
        help="Máximo hueco fuera de DST imputable con ffill [h] (defecto %(default)s); 0 = ninguno.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Ensamblar solo desde la caché: sin red ni llave; aborta si falta algún bloque.",
    )
    parser.add_argument(
        "--only-definitive", action="store_true", help="No completar con PRELIMINAR los días sin DEFINITIVO."
    )
    parser.add_argument(
        "--refresh-preliminary", action="store_true", help="Volver a pedir los bloques con datos preliminares."
    )
    parser.add_argument("--timeout", type=float, default=90.0, help="Timeout por solicitud [s].")
    args = parser.parse_args(argv)
    if args.start > args.end:
        parser.error("--start es posterior a --end.")
    if args.chunk_days < 1:
        parser.error("--chunk-days debe ser >= 1.")
    if not (math.isfinite(args.max_gap_hours) and args.max_gap_hours >= 0.0):
        parser.error("--max-gap-hours debe ser finito y >= 0.")
    if not args.timeout > 0.0:
        parser.error("--timeout debe ser > 0.")
    if args.offline and (args.only_definitive or args.refresh_preliminary):
        parser.error(
            "--offline usa la caché tal como está; no admite --only-definitive ni --refresh-preliminary."
        )
    return args


# ---------------------------------------------------------------------------
# Informes
# ---------------------------------------------------------------------------
def print_chunk(info: ChunkInfo) -> None:
    """Informa el avance de un bloque."""
    origin = "caché" if info.from_cache else "API"
    sources = ", ".join(f"{kind} {count}" for kind, count in info.sources.items()) or "sin datos"
    print(f"  [{info.number:>3}/{info.total}] {info.start} a {info.end}  {origin:<5}  {sources}", flush=True)
    if info.incomplete_days:
        print(f"            días incompletos: {', '.join(info.incomplete_days)}", flush=True)


def print_dst_audit(records: Sequence[Record], df: Optional[pd.DataFrame] = None) -> None:
    """Filas crudas de la API en días de cambio de hora y, si hay ``df``, el resultado."""
    rows = audit_dst_rows(records)
    print("\nAUDITORÍA DST (filas de 15 min por día de cambio de hora)")
    if not rows:
        print("  No hay cambios de hora en el rango.")
        return
    header = f"  {'fecha':<12}{'transición':<18}{'esperadas':>10}{'API':>6}{'dif.':>6}{'hra=0':>7}{'hra=23':>8}{'fantasma_desc.':>16}"
    print(header + ("" if df is None else f"{'final':>7}{'imput.':>8}"))
    local_dates = None if df is None else df["timestamp_local"].dt.strftime("%Y-%m-%d")
    for row in rows:
        line = (
            f"  {row['date']:<12}{row['transition']:<18}{row['expected_rows']:>10}{row['api_rows']:>6}"
            f"{row['difference']:>+6}{row['rows_hra_0']:>7}{row['rows_hra_23']:>8}"
            f"{row['phantom_rows_dropped']:>16}"
        )
        if df is not None and local_dates is not None:
            day = df[local_dates == row["date"]]
            line += f"{len(day):>7}{int(day['is_imputed'].sum()):>8}"
        print(line)


def print_coverage(df: pd.DataFrame, audit: Dict[str, Any]) -> None:
    """Informa la cobertura, la procedencia y todo lo descartado, supuesto o imputado."""
    print(f"\nCobertura local: {df['timestamp_local'].iloc[0]} a {df['timestamp_local'].iloc[-1]}")
    print(f"Procedencia: {audit['versions']}")
    print(
        f"Cuartos imputados: {audit['n_imputed_intervals']} | filas fantasma descartadas: "
        f"{audit['n_phantom_dropped']} | duplicados idénticos descartados: "
        f"{audit['n_exact_duplicates_dropped']} | registros con CMg nulo: {audit['n_null_cmg']}"
    )
    for info in audit["dst_repeated_hour"]:
        if info["resolution"] != "both_passes":
            print(
                f"[AVISO] {info['date']}: la API trae una sola pasada de la hora repetida; se supone que "
                "es la primera y la segunda queda imputada."
            )
        elif info["passes_identical"]:
            print(f"[AVISO] {info['date']}: ambas pasadas son idénticas; podría ser un duplicado de la API.")
    for gap in audit["gaps"]:
        print(f"[AVISO] Hueco imputado fuera de DST: {gap['start']} a {gap['end']} UTC ({gap['n_hours']:g} h).")


def print_reconciliation(node: str, summary: Dict[str, Any]) -> None:
    """Resumen de reconciliación de una barra."""
    by_day = summary["imputed_outside_dst_by_day"]
    outside = sum(by_day.values())
    detail = ", ".join(f"{day}: {count}" for day, count in list(by_day.items())[:10])
    if len(by_day) > 10:
        detail += f" y {len(by_day) - 10} días más"
    fx_jumps = summary["fx_jumps_count"]
    rows = (
        ("start", summary["start"]),
        ("end", summary["end"]),
        ("total_days", summary["total_days"]),
        ("chunks", f"{summary['n_chunks']} (desde caché: {summary['n_chunks_from_cache']})"),
        (
            "n_intervals_15min",
            f"{summary['n_intervals_15min']} de {summary['expected_intervals_15min']} esperados en UTC",
        ),
        (
            "n_intervals_1h",
            f"{summary['n_intervals_1h']} de {summary['expected_intervals_1h']} esperados en UTC",
        ),
        ("dst_ghosts_dropped", summary["dst_ghosts_dropped"]),
        (
            "imputed_quarters",
            f"{summary['imputed_quarters']} (hora repetida: {summary['imputed_quarters'] - outside}, "
            f"otros: {outside}{' -> ' + detail if detail else ''})",
        ),
        ("preliminar_chunks_used", summary["preliminar_chunks_used"]),
        ("fx_jumps_count", "no calculable (sin CLP)" if fx_jumps is None else fx_jumps),
    )
    print(f"\nRECONCILIACIÓN {node}")
    for label, value in rows:
        print(f"  {label:<24}{value}")


def print_cache_problems(problems: Dict[str, Sequence[ChunkProblem]], n_required: int) -> None:
    """Lista exactamente qué bloques faltan o no sirven, por barra."""
    n_problems = sum(len(found) for found in problems.values())
    print(f"[ERROR] --offline: {n_problems} de {n_required} bloques necesarios no están disponibles:")
    for node, found in problems.items():
        print(f"  {node}")
        for problem in found:
            print(f"    [{problem.number:>3}/{problem.total}] {problem.path.name}: {problem.reason}")
    print(
        f"Carpeta: {CACHE_DIR.relative_to(ROOT)}. No se escribió nada.\n"
        "Los nombres dependen de --start, --end y --chunk-days, que deben ser los de la descarga. "
        "Para obtener los faltantes, repita el comando sin --offline."
    )


# ---------------------------------------------------------------------------
# Reconciliación
# ---------------------------------------------------------------------------
def reconcile(
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    audit: Dict[str, Any],
    chunks: Sequence[ChunkInfo],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Contrasta el ensamblaje con el calendario local y con los registros de la API.

    La unicidad, el orden y la continuidad del índice UTC ya los validó el
    esquema canónico; aquí se recalcula por otra vía lo que ese esquema no ve.

    Raises:
        ValueError: Si sobra o falta algún intervalo, si algún registro no queda
            contabilizado o si una hora no es la media de sus 4 cuartos.
    """
    span = local_day_start_utc(args.end + dt.timedelta(days=1)) - local_day_start_utc(args.start)
    expected_15m, expected_1h = int(span / QUARTER), int(span / HOUR)
    imputed = df_15m["is_imputed"]
    discarded = audit["n_phantom_dropped"] + audit["n_exact_duplicates_dropped"] + audit["n_null_cmg"]
    by_hour = df_15m.groupby(pd.DatetimeIndex(df_15m.index).floor("h"))
    means = by_hour[CMG_COLUMN].mean()
    same_hours = means.index.equals(df_1h.index)
    checks = {
        "cuartos frente al calendario": len(df_15m) == expected_15m,
        "horas frente al calendario": len(df_1h) == expected_1h and same_hours,
        "registros de la API contabilizados": int((~imputed).sum()) + discarded == audit["n_records"],
        "media de los 4 cuartos": same_hours
        and np.allclose(means.to_numpy(), df_1h[CMG_COLUMN].to_numpy(), rtol=1e-12, atol=1e-9),
        "imputación horaria": same_hours
        and np.array_equal(by_hour["is_imputed"].any().to_numpy(), df_1h["is_imputed"].to_numpy()),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"El ensamblaje no cuadra: {', '.join(failed)}.")

    outside_dst = df_15m.loc[imputed & ~df_15m["is_dst_repeated_hour"], "timestamp_local"]
    by_day = outside_dst.dt.strftime("%Y-%m-%d").value_counts().sort_index()
    fx = audit["fx_implicit"]
    return {
        "start": args.start.isoformat(),
        "end": args.end.isoformat(),
        "total_days": (args.end - args.start).days + 1,
        "n_chunks": len(chunks),
        "n_chunks_from_cache": sum(1 for chunk in chunks if chunk.from_cache),
        "n_intervals_15min": len(df_15m),
        "expected_intervals_15min": expected_15m,
        "n_intervals_1h": len(df_1h),
        "expected_intervals_1h": expected_1h,
        "dst_ghosts_dropped": audit["n_phantom_dropped"],
        "imputed_quarters": int(imputed.sum()),
        "imputed_outside_dst_by_day": {str(day): int(count) for day, count in by_day.items()},
        "preliminar_chunks_used": sum(1 for chunk in chunks if chunk.sources.get("PRELIMINAR")),
        "fx_jumps_count": len(fx["jumps"]) if fx is not None and fx["n_days"] else None,
    }


# ---------------------------------------------------------------------------
# Proceso
# ---------------------------------------------------------------------------
def process_node(fetch: FetchNode, node: str, args: argparse.Namespace) -> bool:
    """Obtiene, convierte, reconcilia y guarda una barra; devuelve si tuvo éxito."""
    print(f"\n{'#' * 72}\n# {node}\n{'#' * 72}", flush=True)
    chunks: List[ChunkInfo] = []

    def on_chunk(info: ChunkInfo) -> None:
        chunks.append(info)
        if not args.offline or info.incomplete_days or info.sources.get("PRELIMINAR"):
            print_chunk(info)

    try:
        records = fetch(node, on_chunk)
    except CenApiError as exc:
        print(
            f"[ERROR] {exc}\nLos bloques anteriores quedaron en caché; repita el comando para continuar, "
            "o agregue --offline si ya están todos."
        )
        return False
    except OfflineCacheError as exc:
        print(f"[ERROR] {exc}")
        return False
    n_cached = sum(1 for chunk in chunks if chunk.from_cache)
    print(f"Bloques: {len(chunks)} (caché {n_cached}, API {len(chunks) - n_cached}) | registros: {len(records)}")
    if not records:
        print("[ERROR] La API no entregó datos: revise el nombre exacto de la barra y las fechas.")
        return False

    failed_audit = PROCESSED_DIR / f"{node}_audit_failed.json"
    try:
        df_15m, audit = api_records_to_canonical_df(
            records,
            node,
            dst_missing_policy=args.dst_missing_policy,
            max_gap_impute_hours=args.max_gap_hours,
            expected_start=args.start,
            expected_end=args.end,
        )
        df_1h = resample_15min_to_hourly(df_15m)
        audit["fx_implicit"] = fx_implicit_quality(df_15m)
        audit["reconciliation"] = reconcile(df_15m, df_1h, audit, chunks, args)
    except ValueError as exc:
        print_dst_audit(records)
        print(f"\n[ERROR] {exc}\nNo se escribió ningún Parquet; los anteriores, si existen, siguen intactos.")
        if isinstance(exc, DataGapError):
            write_files_atomically({failed_audit: json_writer(exc.audit)})
            print(f"Auditoría de esta corrida: {failed_audit.relative_to(ROOT)}.")
        return False

    outputs = {
        PROCESSED_DIR / f"{node}_15min.parquet": parquet_writer(df_15m, "15min"),
        PROCESSED_DIR / f"{node}_1h.parquet": parquet_writer(df_1h, "1h"),
        PROCESSED_DIR / f"{node}_audit.json": json_writer(audit),
    }
    try:
        write_files_atomically(outputs)
    except OSError as exc:
        print(
            f"[ERROR] No se pudo escribir ({type(exc).__name__}: {exc}). Los archivos anteriores siguen "
            "intactos; cierre los programas que los tengan abiertos y repita."
        )
        return False
    with contextlib.suppress(OSError):  # ya no describe el estado actual
        failed_audit.unlink()

    print_dst_audit(records, df_15m)
    print_coverage(df_15m, audit)
    stats_15m = compute_market_diagnostics(df_15m, expected_freq="15min")
    stats_1h = compute_market_diagnostics(df_1h)
    print("\n" + format_diagnostics_report(stats_15m))
    print("\n" + format_diagnostics_report(stats_1h))
    print("\n" + format_resolution_comparison(stats_15m, stats_1h))
    print_reconciliation(node, audit["reconciliation"])
    print("\nArchivos:")
    for path in outputs:
        print(f"  {path.relative_to(ROOT)}")
    return True


def cache_is_complete(nodes: Sequence[str], args: argparse.Namespace) -> bool:
    """Revisa la caché de **todas** las barras antes de escribir nada."""
    problems: Dict[str, Sequence[ChunkProblem]] = {}
    n_required = len(nodes) * len(plan_chunks(args.start, args.end, args.chunk_days))
    for node in nodes:
        try:
            read_cached_range(node, args.start, args.end, args.chunk_days, CACHE_DIR)
        except OfflineCacheError as exc:
            problems[node] = exc.problems
    if problems:
        print_cache_problems(problems, n_required)
        return False
    print(f"Caché verificada: {n_required} de {n_required} bloques disponibles.")
    return True


def make_fetcher(args: argparse.Namespace) -> FetchNode:
    """Origen de los registros: la caché con ``--offline``; si no, el cliente HTTP.

    Raises:
        CenApiError: Modo en línea sin llave disponible.
    """
    if args.offline:
        return lambda node, on_chunk: read_cached_range(
            node, args.start, args.end, args.chunk_days, CACHE_DIR, on_chunk
        )
    client = CenApiClient(timeout_s=args.timeout)
    return lambda node, on_chunk: client.fetch_cmg_real_range_chunked(
        args.start,
        args.end,
        node,
        chunk_days=args.chunk_days,
        fallback_preliminar=not args.only_definitive,
        cache_dir=CACHE_DIR,
        refresh_preliminary=args.refresh_preliminary,
        on_chunk=on_chunk,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Procesa todas las barras; 0 si todas terminaron, 1 si algo faltó o falló, 2 sin llave."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    nodes = list(dict.fromkeys(args.nodes))
    n_chunks = len(plan_chunks(args.start, args.end, args.chunk_days))
    print(
        f"Rango: {args.start} a {args.end} ({TZ_LOCAL}), {n_chunks} bloques de {args.chunk_days} días por barra"
        + (" | modo offline: solo caché, sin red." if args.offline else ".")
    )
    if args.offline and not cache_is_complete(nodes, args):
        return 1
    try:
        fetch = make_fetcher(args)
    except CenApiError as exc:
        print(f"[ERROR] {exc}")
        return 2
    results = {node: process_node(fetch, node, args) for node in nodes}
    print("\nRESUMEN")
    for node, ok in results.items():
        print(f"  {node}: {'OK' if ok else 'FALLÓ'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
