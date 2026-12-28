"""Persistencia de corridas y métricas que comparan unas con otras.

Una corrida son cuatro archivos con el mismo nombre base, escritos juntos y de
forma atómica:

* ``<base>.json``: parámetros (``identity``), métricas, conciliación y versiones.
* ``<base>.csv``: las mismas métricas en una fila.
* ``<base>_daily.parquet``: serie por día local.
* ``<base>_dispatch.parquet``: precio, pronóstico, despacho, SoC y P&L por intervalo.

La captura, el arrepentimiento y la prima sub-horaria dependen de otras
corridas, así que ``compare_runs`` los completa al final con todo lo que haya en
disco, de esta ejecución o de una anterior. Solo combina corridas con los mismos
precios, rango, batería, degradación y desfase.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Final, List, Mapping, NamedTuple, Optional, Tuple

import pandas as pd

from backtest.baseline_runs import (
    BASELINES,
    HELD,
    NOT_REPORTED,
    ORACLE,
    RESOLUTIONS,
    RunSpec,
    SettledRun,
    run_baseline,
)
from backtest.metrics import against_oracle, subhourly_premium
from data.atomic_io import json_writer, write_files_atomically
from forecasting.interface import PriceForecaster

TRACKS: Final[Tuple[str, ...]] = tuple(dict.fromkeys(BASELINES.values()))
_RESOLUTION_ORDER: Final[List[str]] = [name for names in RESOLUTIONS.values() for name in names]


class RunFiles(NamedTuple):
    """Rutas de una corrida."""

    json: Path
    csv: Path
    daily: Path
    dispatch: Path


def run_files(folder: Path, stem: str) -> RunFiles:
    """Rutas de la corrida de nombre base ``stem``."""
    return RunFiles(
        *(folder / f"{stem}{suffix}" for suffix in (".json", ".csv", "_daily.parquet", "_dispatch.parquet"))
    )


def summary_row(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Identificación y métricas de una corrida en una sola fila."""
    identity = report["identity"]
    return {
        "node": identity["node"],
        "start_eval": identity["start_eval"],
        "end_eval": identity["end_eval"],
        "replacement_cost_usd_per_mwh": identity["degradation"]["replacement_cost_usd_per_mwh"],
        "info_lag_hours": identity["info_lag_hours"],
        "track": report["track"],
        "model": report["label"],
        "resolution": identity["resolution"],
        **report["summary"],
    }


def _save_report(files: RunFiles, report: Mapping[str, Any], others: Mapping[Path, Any]) -> None:
    """Escribe el JSON al final: si está, los demás archivos de la corrida también."""
    row = pd.DataFrame([summary_row(report)])
    write_files_atomically(
        {**others, files.csv: lambda path: row.to_csv(path, index=False), files.json: json_writer(report)}
    )


def save_run(folder: Path, stem: str, run: SettledRun) -> None:
    """Guarda los cuatro archivos de una corrida: todos o ninguno."""
    files = run_files(folder, stem)
    _save_report(
        files,
        run.report,
        {
            files.daily: lambda path: run.daily.to_parquet(path, compression="zstd", index=False),
            files.dispatch: lambda path: run.ledger.to_parquet(path, compression="zstd"),
        },
    )


def run_and_save(
    spec: RunSpec,
    quarter: pd.DataFrame,
    hourly: pd.DataFrame,
    folder: Path,
    stems: Mapping[str, str],
    forecaster: Optional[PriceForecaster] = None,
) -> Dict[str, Any]:
    """Ejecuta una tarea y guarda sus corridas apenas termina (apta para un proceso hijo).

    Args:
        spec, quarter, hourly, forecaster: Ver ``run_baseline``.
        folder: Carpeta de resultados.
        stems: Resolución de liquidación -> nombre base.

    Returns:
        El informe de la corrida a la resolución de decisión.
    """
    runs = run_baseline(spec, quarter, hourly, forecaster)
    for resolution, run in runs.items():
        save_run(folder, stems[resolution], run)
    return runs[spec.freq].report


def load_report(path: Path) -> Optional[Dict[str, Any]]:
    """Informe de una corrida, o ``None`` si el archivo no existe o no es uno."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return report if isinstance(report, dict) and "identity" in report else None


def _matches(identity: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    """True si ``identity`` contiene ``expected``, comparados como quedan en JSON."""
    plain: Dict[str, Any] = json.loads(json.dumps(expected))
    return all(name in identity and identity[name] == value for name, value in plain.items())


def is_complete(folder: Path, stem: str, identity: Mapping[str, Any]) -> bool:
    """True si están los cuatro archivos y se generaron con exactamente esos parámetros y precios."""
    files = run_files(folder, stem)
    report = load_report(files.json)
    return report is not None and all(path.is_file() for path in files) and _matches(report["identity"], identity)


def compare_runs(folder: Path, group: str, shared_identity: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Completa las métricas relativas de un grupo de corridas y guarda la tabla comparativa.

    Args:
        folder: Carpeta de resultados.
        group: Prefijo común de los nombres base (barra, rango, ``R_rep`` y desfase).
        shared_identity: ``RunSpec.shared_identity`` del grupo; se ignoran las
            corridas hechas con otros precios o parámetros.

    Returns:
        Filas ordenadas por sección, modelo y resolución. También quedan en
        ``<group>_comparacion.csv`` y, separadas por sección, en ``.json``.
    """
    runs: Dict[Tuple[str, str], Tuple[RunFiles, Dict[str, Any]]] = {}
    for path in sorted(folder.glob("*.json")):
        report = load_report(path) if path.name.startswith(f"{group}_") else None
        if report is not None and _matches(report["identity"], shared_identity):
            runs[report["label"], report["identity"]["resolution"]] = (run_files(folder, path.stem), report)

    for (label, resolution), (files, report) in runs.items():
        summary = {**report["summary"], **NOT_REPORTED.get(report["identity"]["model"], {})}
        if (ORACLE, resolution) in runs:
            summary.update(against_oracle(summary, runs[ORACLE, resolution][1]["summary"]))
        if resolution == "15min" and (label, HELD) in runs:
            summary.update(subhourly_premium(summary, runs[label, HELD][1]["summary"]))
        if summary != report["summary"]:
            report["summary"] = summary
            _save_report(files, report, {})

    catalogue = list(BASELINES)
    ordered = sorted(
        (report for _, report in runs.values()),
        key=lambda report: (
            TRACKS.index(report["track"]),
            catalogue.index(report["identity"]["model"]),
            report["label"],
            _RESOLUTION_ORDER.index(report["identity"]["resolution"]),
        ),
    )
    rows = [summary_row(report) for report in ordered]
    if rows:
        sections = {track: [row for row in rows if row["track"] == track] for track in TRACKS}
        write_files_atomically(
            {
                folder / f"{group}_comparacion.csv": lambda path: pd.DataFrame(rows).to_csv(path, index=False),
                folder / f"{group}_comparacion.json": json_writer(sections),
            }
        )
    return rows
