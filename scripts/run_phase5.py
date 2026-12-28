"""Evaluación financiera de un BESS de 10 MW / 40 MWh en el SEN (Fase 5).

Uso, desde la raíz del repo::

    python scripts/run_phase5.py [--stages evaluacion figuras portada] [--config configs/phase5_finance.yaml]
        [--phase4a-dir results/phase4a] [--phase4b1-dir results/phase4b1] [--phase4b3-dir results/phase4b3]
        [--output-dir results/phase5] [--docs-dir docs/figures]

No resuelve ningún MILP: parte de los despachos ya guardados y de los supuestos editables. Etapas, en orden:

* ``evaluacion``: tablas de VPN, TIR, viabilidad, telemetría, tornado, Monte Carlo y liquidez, y ``resumen.json`` con lo
  observado separado de lo supuesto.
* ``figuras``: gráficos de la fase, desde esas tablas.
* ``portada``: las cinco figuras del README, reducidas, en ``docs/figures``.
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any, Dict, Final, List, Optional, Sequence, Tuple

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
for _folder in (ROOT / "src", ROOT / "scripts"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import pandas as pd  # noqa: E402

import analyze_phase5 as report  # noqa: E402
from data.atomic_io import json_writer  # noqa: E402
from finance.assumptions import AssumptionError, load_study  # noqa: E402
from physics.battery import BatteryBESS  # noqa: E402
from run_phase4b1 import digest, save_tables  # noqa: E402

STAGES: Final[Tuple[str, ...]] = ("evaluacion", "figuras", "portada")
CONTROL: Final[str] = "control_congelado.json"


class StageError(RuntimeError):
    """Falta el resultado de una etapa anterior."""


def plain(content: Any) -> Any:
    """El YAML con sus fechas como texto y sus claves como cadenas, para guardarlo en JSON."""
    if isinstance(content, dict):
        return {str(key): plain(value) for key, value in content.items()}
    if isinstance(content, list):
        return [plain(value) for value in content]
    return content.isoformat() if hasattr(content, "isoformat") else content


def stage_evaluation(args: argparse.Namespace) -> None:
    """Calcula y guarda todas las tablas."""
    battery = BatteryBESS()
    study = load_study(args.config, battery)
    frozen = args.phase4b3_dir / CONTROL
    if not frozen.is_file():
        raise StageError(f"No existe {frozen}: ejecute antes scripts/run_phase4b3.py.")
    controller = str(json.loads(frozen.read_text(encoding="utf-8"))["controlador"])
    folders = {"4a": args.phase4a_dir, "4b1": args.phase4b1_dir / "despachos", "4b3": args.phase4b3_dir / "despachos"}
    evaluation = report.build_evaluation(study, battery, folders, controller)
    tables = report.report_tables(evaluation)
    assumptions = plain(study.raw)
    summary = {
        "observado": report.observed_inputs(evaluation),
        "supuestos": assumptions, "supuestos_sha256": digest(assumptions),
        "pago_regulado_usd_kw_mes": {node: evaluation.paid(node) for node in report.NODES},
        "tablas": {name: json.loads(table.to_json(orient="records", double_precision=10))
                   for name, table in tables.items() if name != "f13_supuestos"},
        "versiones": {package: version(package) for package in ("numpy", "pandas", "pyyaml", "scipy")},
    }
    save_tables(tables, args.output_dir, {args.output_dir / "resumen.json": json_writer(summary)})
    report.print_report(tables, evaluation)
    print(f"\n  {len(tables)} tablas en {args.output_dir}", flush=True)


def saved_tables(folder: Path) -> Dict[str, pd.DataFrame]:
    """Tablas de ``evaluacion``.

    Raises:
        StageError: No existen.
    """
    paths = sorted(folder.glob("f*.csv"))
    if not paths:
        raise StageError(f"No hay tablas en {folder}: ejecute antes la etapa 'evaluacion'.")
    return {path.stem: pd.read_csv(path) for path in paths}


def stage_figures(args: argparse.Namespace) -> None:
    """Dibuja las figuras de la fase."""
    import phase5_figures as figures

    drawn = figures.draw(figures.FIGURES, saved_tables(args.output_dir), args.output_dir)
    print(f"  {len(drawn)} figuras en {args.output_dir}", flush=True)


def stage_cover(args: argparse.Namespace) -> None:
    """Copia reducida de las figuras del README."""
    import phase5_figures as figures

    for path, size in figures.export_cover(args.phase4b3_dir / "informe", args.output_dir, args.docs_dir).items():
        print(f"  {path.name:<34}{size / 1024:6.0f} kB", flush=True)


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    """Interpreta los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Evaluación financiera de un BESS en el SEN (Fase 5).")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES), metavar="ETAPA",
                        help=f"Opciones: {', '.join(STAGES)}.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "phase5_finance.yaml")
    for phase in ("4a", "4b1", "4b3"):
        parser.add_argument(f"--phase{phase}-dir", type=Path, default=ROOT / "results" / f"phase{phase}")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "phase5")
    parser.add_argument("--docs-dir", type=Path, default=ROOT / "docs" / "figures")
    args = parser.parse_args(argv)
    args.stages = [stage for stage in STAGES if stage in args.stages]
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    """0 si todo se calculó; 2 si faltan datos o los supuestos no son válidos."""
    args = parse_args(argv)
    run = {"evaluacion": stage_evaluation, "figuras": stage_figures, "portada": stage_cover}
    try:
        for stage in args.stages:
            run[stage](args)
    except (StageError, AssumptionError, report.EvaluationError) as exc:
        print(f"[ERROR] {exc}", flush=True)
        return 2
    return 0


__all__: List[str] = ["main", "parse_args"]

if __name__ == "__main__":
    raise SystemExit(main())
