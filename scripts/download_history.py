"""Descarga resumible del CMg real de 15 min y generación de Parquet validados.

Uso, desde la raíz del repo::

    python scripts/download_history.py [--nodes BARRA ...] [--start 2024-07-15]
        [--end 2026-12-20] [--chunk-days 7] [--dst-missing-policy ffill]

Los huecos fuera de DST de hasta 1.5 h (6 cuartos) se imputan con ffill y
quedan marcados; uno mayor aborta la barra (``--max-gap-hours``).

Cada bloque queda en ``data/raw/api_cache/<barra>/<inicio>_<fin>.json``; si la
ejecución se interrumpe, repetir el mismo comando continúa donde quedó.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Final, List, Optional, Sequence

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from data.cen_api import CenApiClient, CenApiError, ChunkInfo, Record  # noqa: E402
from data.cen_loader import (  # noqa: E402
    DataGapError,
    api_records_to_canonical_df,
    audit_dst_rows,
    resample_15min_to_hourly,
    save_processed_parquet,
)
from data.diagnostics import (  # noqa: E402
    compute_market_diagnostics,
    format_diagnostics_report,
    format_resolution_comparison,
    fx_implicit_quality,
)
from data.schema import TZ_LOCAL  # noqa: E402

CACHE_DIR: Final[Path] = ROOT / "data" / "raw" / "api_cache"
PROCESSED_DIR: Final[Path] = ROOT / "data" / "processed"
DEFAULT_MAX_GAP_HOURS: Final[float] = 1.5  # 6 cuartos: máximo verificado en el histórico
DEFAULT_NODES: Final[Sequence[str]] = ("P.MONTT_______220", "CRUCERO_______220")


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
    if not args.max_gap_hours >= 0.0:
        parser.error("--max-gap-hours debe ser >= 0.")
    if not args.timeout > 0.0:
        parser.error("--timeout debe ser > 0.")
    return args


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


def print_coverage(df: pd.DataFrame, audit: Dict[str, Any], start: dt.date, end: dt.date) -> None:
    """Contrasta la cobertura real con la solicitada e informa la procedencia."""
    first, last = df["timestamp_local"].iloc[0], df["timestamp_local"].iloc[-1]
    print(f"\nCobertura local: {first} a {last}")
    if first.date() > start or last.date() < end or (last.hour, last.minute) != (23, 45):
        print(f"[AVISO] No cubre todo lo solicitado ({start} a {end}); la API no entregó el resto.")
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


def process_node(client: CenApiClient, node: str, args: argparse.Namespace) -> bool:
    """Descarga, convierte, valida y guarda una barra; devuelve si tuvo éxito."""
    print(f"\n{'#' * 72}\n# {node}\n{'#' * 72}", flush=True)
    kinds: Counter[str] = Counter()

    def on_chunk(info: ChunkInfo) -> None:
        kinds["caché" if info.from_cache else "API"] += 1
        print_chunk(info)

    try:
        records = client.fetch_cmg_real_range_chunked(
            args.start,
            args.end,
            node,
            chunk_days=args.chunk_days,
            fallback_preliminar=not args.only_definitive,
            cache_dir=CACHE_DIR,
            refresh_preliminary=args.refresh_preliminary,
            on_chunk=on_chunk,
        )
    except CenApiError as exc:
        print(f"[ERROR] {exc}\nLos bloques anteriores quedaron en caché; repita el comando para continuar.")
        return False
    print(f"Bloques: {dict(kinds)} | registros: {len(records)}")
    if not records:
        print("[ERROR] La API no entregó datos: revise el nombre exacto de la barra y las fechas.")
        return False

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    stem = PROCESSED_DIR / node
    audit_path = stem.with_name(f"{node}_audit.json")
    try:
        df_15m, audit = api_records_to_canonical_df(
            records,
            node,
            dst_missing_policy=args.dst_missing_policy,
            max_gap_impute_hours=args.max_gap_hours,
        )
    except ValueError as exc:
        print_dst_audit(records)
        print(f"\n[ERROR] {exc}")
        if isinstance(exc, DataGapError):
            audit_path.write_text(json.dumps(exc.audit, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Auditoría completa: {audit_path.relative_to(ROOT)}. No se generaron Parquet nuevos.")
        return False

    df_1h = resample_15min_to_hourly(df_15m, incomplete_edges="drop")
    dropped = len(df_15m) - 4 * len(df_1h)
    paths: List[Path] = [
        save_processed_parquet(df_15m, stem.with_name(f"{node}_15min.parquet"), expected_freq="15min"),
        save_processed_parquet(df_1h, stem.with_name(f"{node}_1h.parquet")),
        audit_path,
    ]
    audit["fx_implicit"] = fx_implicit_quality(df_15m)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print_dst_audit(records, df_15m)
    print_coverage(df_15m, audit, args.start, args.end)
    if dropped:
        print(f"[AVISO] {dropped} cuartos de horas parciales en los bordes no entran en la serie horaria.")
    stats_15m = compute_market_diagnostics(df_15m, expected_freq="15min")
    stats_1h = compute_market_diagnostics(df_1h)
    print("\n" + format_diagnostics_report(stats_15m))
    print("\n" + format_diagnostics_report(stats_1h))
    print("\n" + format_resolution_comparison(stats_15m, stats_1h))
    print("\nArchivos:")
    for path in paths:
        print(f"  {path.relative_to(ROOT)}")
    return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Procesa todas las barras; 0 si todas terminaron, 1 si alguna falló, 2 sin llave."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    try:
        client = CenApiClient(timeout_s=args.timeout)
    except CenApiError as exc:
        print(f"[ERROR] {exc}")
        return 2
    print(f"Rango: {args.start} a {args.end} ({TZ_LOCAL}), bloques de {args.chunk_days} días.")
    results = {node: process_node(client, node, args) for node in dict.fromkeys(args.nodes)}
    print("\nRESUMEN")
    for node, ok in results.items():
        print(f"  {node}: {'OK' if ok else 'FALLÓ'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
