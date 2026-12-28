"""Pronóstico day-ahead con LEAR y LightGBM, y su valor en el despacho (Fase 4B.1).

Uso, desde la raíz del repo::

    python scripts/run_phase4b1.py [--stages regimen seleccion pronosticos despacho informe] [--jobs 8] [--resume]
        [--benchmark-dir results/phase4a] [--output-dir results/phase4b1]

Etapas, en orden; cada una lee lo que dejaron las anteriores:

* ``regimen``: caracteriza el precio por trimestre. No entrena nada.
* ``seleccion``: elige hiperparámetros con validación walk-forward y los congela en
  ``configuraciones_congeladas.json``. Los precios se cortan en el 2025-07-14 al leer el archivo: ningún paso de
  esta etapa recibe el holdout.
* ``pronosticos``: pronostica con esas configuraciones. Guarda el holdout (517 días) y, aparte, la serie rolling
  desde el 2025-01-15 con los residuos que usará la Fase 4B.2.
* ``despacho``: MILP y liquidación en el holdout. Los baselines se leen de la Fase 4A, no se recalculan.
* ``informe``: tablas, tests y figuras.

``--resume`` omite lo ya guardado con los mismos precios, configuraciones y pronósticos.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from importlib.metadata import version
from itertools import product
from pathlib import Path
from types import TracebackType
from typing import Any, Callable, Dict, Final, List, NamedTuple, Optional, Sequence, Tuple, Type

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
for _folder in (ROOT / "src", ROOT / "scripts"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_phase4a_diagnostics import NODES, Sampler, load_runs  # noqa: E402
from backtest.diagnostics import Span  # noqa: E402
from backtest.forecast_store import (  # noqa: E402
    FORECAST,
    ForecastRunSpec,
    StoredForecaster,
    chunks,
    cut_decisions,
    decision_table,
    forecast_days,
    forecast_fingerprint,
    with_cross_node,
    with_residuals,
)
from backtest.metrics import HOURS_PER_YEAR, daily_rank_correlation, forecast_errors  # noqa: E402
from backtest.model_selection import (  # noqa: E402
    FINAL_RECALIBRATION_DAYS,
    GRIDS,
    HAC_LAGS,
    HOLDOUT,
    REJECTION_LEVEL,
    SELECTION_RREP,
    VALIDATION,
    choose,
    daily_net,
    fit_groups,
    not_worse_than_best,
)
from backtest.run_store import is_complete, run_and_save  # noqa: E402
from data.atomic_io import json_writer, write_files_atomically  # noqa: E402
from data.schema import Freq  # noqa: E402
from forecasting.learned import ModelConfig, config_from_dict, config_to_dict  # noqa: E402
from physics.battery import BatteryBESS  # noqa: E402
from run_phase4a_baselines import MAX_JOBS, Market, load_market, run_stems  # noqa: E402

STAGES: Final[Tuple[str, ...]] = ("regimen", "seleccion", "pronosticos", "despacho", "informe")
FORECAST_VERSION: Final[int] = 1  # subir si un cambio de código altera algún pronóstico
LAGS: Final[Tuple[int, ...]] = (0, 24)
RREPS: Final[Tuple[float, ...]] = (100_000.0, 300_000.0)
LEAR, LGBM, ENSEMBLE = "lear", "lgbm", "ensemble"
CROSS: Final[str] = "_cruzado"
BLOCK, REPLICAS, SEED = 14.0, 5000, 20240812  # los del diagnóstico 4A.5
FROZEN: Final[str] = "configuraciones_congeladas.json"


class Cell(NamedTuple):
    """Barra y desfase de publicación: cada celda elige sus propias configuraciones."""

    node: str
    lag: int

    @property
    def label(self) -> str:
        return f"{self.node.split('_')[0]}, {self.lag} h"

    @property
    def stem(self) -> str:
        return f"{self.node}_lag{self.lag}h"


class StageError(RuntimeError):
    """Falta el resultado de una etapa anterior."""


# ---------------------------------------------------------------------------
# Procesos
# ---------------------------------------------------------------------------
class Workers:
    """Ejecuta funciones en procesos hijos, o en este mismo si ``jobs`` es 1. Devuelve los resultados en orden."""

    def __init__(self, jobs: int) -> None:
        # Con la acción por defecto, Ctrl+C termina a los procesos hijos de inmediato; ningún archivo queda a medias
        self._pool = ProcessPoolExecutor(jobs, initializer=signal.signal, initargs=(signal.SIGINT, signal.SIG_DFL)) \
            if jobs > 1 else None

    def __enter__(self) -> "Workers":
        return self

    def __exit__(
        self, kind: Optional[Type[BaseException]], error: Optional[BaseException], trace: Optional[TracebackType]
    ) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=error is None, cancel_futures=True)

    def run(
        self,
        function: Callable[..., Any],
        tasks: Sequence[Tuple[Any, ...]],
        done: Callable[[int, Any], None] = lambda number, result: None,
    ) -> List[Any]:
        """Aplica ``function`` a cada tarea; llama a ``done`` apenas termina cada una."""
        results: Dict[int, Any] = {}
        if self._pool is None:
            for number, task in enumerate(tasks):
                results[number] = function(*task)
                done(number, results[number])
        else:
            futures = {self._pool.submit(function, *task): number for number, task in enumerate(tasks)}
            for future in as_completed(futures):
                results[futures[future]] = future.result()
                done(futures[future], results[futures[future]])
        return [results[number] for number in range(len(tasks))]


def digest(payload: Any) -> str:
    """SHA-256 de un objeto serializable, independiente del orden de sus claves."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def saved(path: Path, identity: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Contenido de un JSON si se generó con esa misma identidad."""
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    same = isinstance(content, dict) and content.get("identity") == json.loads(json.dumps(identity))
    return content if same else None


# ---------------------------------------------------------------------------
# Datos y pronósticos
# ---------------------------------------------------------------------------
def load_markets(args: argparse.Namespace, end: dt.date) -> Dict[str, Market]:
    """Precios de ambas barras desde el inicio del archivo, cortados en ``end`` al leerlo."""
    return {node: load_market(args.data_dir / f"{node}_15min.parquet", VALIDATION[0], end) for node in NODES}


def model_input(markets: Dict[str, Market], node: str, freq: Freq) -> pd.DataFrame:
    """Precio de ``node`` y de la otra barra, a la resolución pedida."""
    other = next(name for name in markets if name != node)
    own, cross = (market.hourly if freq == "1h" else market.quarter for market in (markets[node], markets[other]))
    return with_cross_node(own, cross)


def forecast_all(
    prices: pd.DataFrame, configs: Sequence[ModelConfig], lag: int, span: Span, workers: Workers
) -> np.ndarray:
    """Pronósticos de cada configuración en ``span``, ``(filas de decision_table, configuraciones)``."""
    groups, parts = fit_groups(configs), chunks(*span)
    tasks = [(prices, [configs[number] for number in group], lag, part, span[1]) for group in groups for part in parts]
    results = iter(workers.run(forecast_days, tasks))
    blocks = {number: column for group in groups
              for number, column in zip(group, np.vstack([next(results) for _ in parts]).T)}
    return np.column_stack([blocks[number] for number in range(len(configs))])


# ---------------------------------------------------------------------------
# Selección
# ---------------------------------------------------------------------------
class Validation(NamedTuple):
    """Desempeño de varios pronósticos en ``VALIDATION``.

    Attributes:
        rows: Métricas de cada uno.
        skill: Spearman diario, ``(días, pronósticos)``.
        net: Neto diario [USD], ``(días, pronósticos)``.
    """

    rows: List[Dict[str, Any]]
    skill: np.ndarray
    net: np.ndarray


def validate(
    cell: Cell, prices: pd.DataFrame, market: Market, forecasts: np.ndarray, workers: Workers
) -> Validation:
    """Mide orden, error y neto de cada columna de ``forecasts``."""
    table = with_residuals(decision_table(prices, *VALIDATION), forecasts[:, 0], prices)
    executed = (table["horizon_day"] == 0).to_numpy()
    actual, day = table["actual_usd_mwh"].to_numpy()[executed], table["decision_date"].to_numpy()[executed]
    skill = np.column_stack([daily_rank_correlation(actual, column, day) for column in forecasts[executed].T])
    passes = not_worse_than_best(skill)
    spec = ForecastRunSpec(cell.node, *VALIDATION, SELECTION_RREP, cell.lag, "validacion", "1h", market.sha256)
    stored = [StoredForecaster(spec.model, table.assign(**{FORECAST: column})) for column in forecasts.T]
    net = np.column_stack(workers.run(daily_net, [(spec, market.hourly, each) for each in stored]))
    scale = HOURS_PER_YEAR / BatteryBESS().power_max_mw / executed.sum()
    rows = [
        {**forecast_errors(actual, forecasts[executed, number]), "spearman": float(np.nanmean(skill[:, number])),
         "pasa_filtro": bool(passes[number]), "neto_usd_mw_yr": float(net[:, number].sum() * scale)}
        for number in range(forecasts.shape[1])
    ]
    return Validation(rows, skill, net)


def daily_frame(result: Validation) -> pd.DataFrame:
    """Spearman y neto diarios de cada configuración, en formato largo."""
    n_days, n_configs = result.skill.shape
    return pd.DataFrame({
        "date": np.tile(pd.date_range(*VALIDATION), n_configs),
        "configuracion": np.repeat(np.arange(n_configs), n_days),
        "spearman": result.skill.T.ravel(),
        "neto_usd": result.net.T.ravel(),
    })


def select_configuration(
    cell: Cell, family: str, markets: Dict[str, Market], workers: Workers, args: argparse.Namespace
) -> ModelConfig:
    """Recorre la grilla de una familia en una celda, guarda el detalle y devuelve la configuración elegida."""
    grid, market, started = GRIDS[family], markets[cell.node], time.perf_counter()
    identity = {
        "forecast_version": FORECAST_VERSION, "node": cell.node, "lag": cell.lag, "data_sha256": market.sha256,
        "validation": [day.isoformat() for day in VALIDATION], "rrep": SELECTION_RREP, "hac": HAC_LAGS,
        "level": REJECTION_LEVEL, "grid": [config_to_dict(config) for config in grid],
    }
    path = args.output_dir / "seleccion" / f"{cell.stem}_{family}.json"
    content = saved(path, identity) if args.resume else None
    if content is None:
        prices = model_input(markets, cell.node, "1h")
        forecasts = forecast_all(prices, grid, cell.lag, VALIDATION, workers)
        result = validate(cell, prices, market, forecasts, workers)
        content = {"identity": identity, "elegida": choose(result.skill, result.net), "resultados": result.rows}
        daily = daily_frame(result)
        write_files_atomically({
            path.with_name(f"{cell.stem}_{family}_diario.parquet"): lambda file: daily.to_parquet(file, index=False),
            path: json_writer(content),
        })
    rows, winner = content["resultados"], content["elegida"]
    print(f"  {cell.label:<14}{family:<5}{sum(row['pasa_filtro'] for row in rows):>3} de {len(grid)} pasan el filtro; "
          f"elegida n.º {winner}: Spearman {rows[winner]['spearman']:.3f}, neto "
          f"{rows[winner]['neto_usd_mw_yr'] / 1e3:.1f} mil USD/MW-año  ({time.perf_counter() - started:.0f} s)",
          flush=True)
    return grid[winner]


def mean_over_cells(skills: Sequence[np.ndarray]) -> np.ndarray:
    """Media entre celdas del Spearman diario; NaN solo si ninguna celda tuvo un orden que acertar ese día."""
    stacked = np.stack(skills)
    count = np.isfinite(stacked).sum(axis=0)
    return np.where(count > 0, np.nansum(stacked, axis=0) / np.maximum(count, 1), np.nan)


def compare_final(
    cell: Cell, winners: Dict[str, ModelConfig], final: Dict[str, ModelConfig], markets: Dict[str, Market],
    workers: Workers,
) -> Tuple[List[Dict[str, Any]], Validation]:
    """Recalibración de la grilla contra la definitiva, y el ensemble de las definitivas."""
    prices, columns, rows = model_input(markets, cell.node, "1h"), [], []
    for family in winners:
        for config in (winners[family], final[family]):
            started = time.perf_counter()
            columns.append(forecast_all(prices, [config], cell.lag, VALIDATION, workers)[:, 0])
            rows.append({"node": cell.node, "lag": cell.lag, "modelo": family,
                         "recalibracion_dias": config.recalibration_days, "segundos": time.perf_counter() - started})
    columns.append(np.mean(columns[1::2], axis=0))
    rows.append({"node": cell.node, "lag": cell.lag, "modelo": ENSEMBLE, "recalibracion_dias": None, "segundos": None})
    result = validate(cell, prices, markets[cell.node], np.column_stack(columns), workers)
    return [{**row, **metrics} for row, metrics in zip(rows, result.rows)], result


def stage_selection(args: argparse.Namespace, workers: Workers) -> None:
    """Elige y congela las configuraciones con precios hasta ``VALIDATION[1]``."""
    markets, cells = load_markets(args, VALIDATION[1]), [Cell(node, lag) for node, lag in product(NODES, LAGS)]
    identity = {
        "forecast_version": FORECAST_VERSION, "data_sha256": {node: market.sha256 for node, market in markets.items()},
        "validation": [day.isoformat() for day in VALIDATION], "recalibration": FINAL_RECALIBRATION_DAYS,
        "grids_sha256": digest({family: [config_to_dict(each) for each in grid] for family, grid in GRIDS.items()}),
    }
    if args.resume and saved(args.output_dir / FROZEN, identity):
        print(f"Selección: ya estaba congelada en {args.output_dir / FROZEN}", flush=True)
        return
    print(f"Selección: decisiones de {VALIDATION[0]} a {VALIDATION[1]}, sin ningún precio posterior", flush=True)
    rows, skills, nets, final = [], [], [], {}
    for cell in cells:
        winners = {family: select_configuration(cell, family, markets, workers, args) for family in GRIDS}
        final[cell] = {family: replace(config, recalibration_days=FINAL_RECALIBRATION_DAYS[family])
                       for family, config in winners.items()}
        compared, result = compare_final(cell, winners, final[cell], markets, workers)
        definitive = [number for number, row in enumerate(compared) if number % 2 == 1 or row["modelo"] == ENSEMBLE]
        rows += compared
        skills.append(result.skill[:, definitive])
        nets.append(result.net[:, definitive])
    best = (*GRIDS, ENSEMBLE)[choose(mean_over_cells(skills), np.sum(nets, axis=0))]
    table = pd.DataFrame(rows)
    frozen = {
        "identity": identity,
        "protocolo": {
            "datos_hasta": VALIDATION[1].isoformat(), "validacion": [day.isoformat() for day in VALIDATION],
            "holdout": [day.isoformat() for day in HOLDOUT],
            "regla": "mayor neto de validación entre las que no ordenan el día significativamente peor que la mejor",
            "rezagos_hac": HAC_LAGS, "nivel_filtro": REJECTION_LEVEL, "rrep_usd_mwh": SELECTION_RREP,
            "tamano_grilla": {family: len(grid) for family, grid in GRIDS.items()},
        },
        "configuraciones": [
            {"node": cell.node, "lag": cell.lag,
             **{family: config_to_dict(config) for family, config in chosen.items()}}
            for cell, chosen in final.items()
        ],
        "modelo_puntual": best,
        "versiones": {name: version(name) for name in ("lightgbm", "numpy", "scikit-learn")},
    }
    write_files_atomically({
        args.output_dir / "seleccion" / "recalibracion_y_ensemble.csv": lambda path: table.to_csv(path, index=False),
        args.output_dir / FROZEN: json_writer(frozen),
    })
    print(f"  modelo puntual elegido: {best}. Configuraciones congeladas en {args.output_dir / FROZEN}", flush=True)


class Frozen(NamedTuple):
    """Lo que dejó la selección.

    Attributes:
        configs: Celda -> familia -> configuración.
        best: Modelo puntual elegido.
        sha256: Huella del archivo, que queda en cada resultado posterior.
    """

    configs: Dict[Cell, Dict[str, ModelConfig]]
    best: str
    sha256: str

    @property
    def components(self) -> Tuple[str, ...]:
        """Familias que forman el modelo elegido."""
        return tuple(GRIDS) if self.best == ENSEMBLE else (self.best,)


def load_frozen(args: argparse.Namespace) -> Frozen:
    """Lee las configuraciones congeladas.

    Raises:
        StageError: No existen.
    """
    path = args.output_dir / FROZEN
    if not path.is_file():
        raise StageError(f"No existe {path}: ejecute antes la etapa 'seleccion'.")
    content = json.loads(path.read_text(encoding="utf-8"))
    configs = {Cell(row["node"], row["lag"]): {family: config_from_dict(row[family]) for family in GRIDS}
               for row in content["configuraciones"]}
    return Frozen(configs, content["modelo_puntual"], digest(content))


# ---------------------------------------------------------------------------
# Pronósticos
# ---------------------------------------------------------------------------
class Job(NamedTuple):
    """Un pronóstico por guardar.

    Attributes:
        cell: Barra y desfase.
        model: Nombre en los resultados.
        freq: Resolución.
        spans: Rangos que se guardan; el primero contiene a los demás.
        config: Configuración que se ajusta, o ``None`` si es un promedio.
        parts: Modelos guardados que promedia con igual peso.
    """

    cell: Cell
    model: str
    freq: Freq
    spans: Tuple[Span, ...]
    config: Optional[ModelConfig]
    parts: Tuple[str, ...] = ()


def forecast_jobs(frozen: Frozen) -> List[Job]:
    """Modelos base en toda la serie rolling; ablaciones del elegido solo en el holdout."""
    jobs: List[Job] = []
    rolling: Tuple[Span, ...] = ((VALIDATION[0], HOLDOUT[1]), HOLDOUT)
    for cell, chosen in frozen.configs.items():
        jobs += [Job(cell, family, "1h", rolling, config) for family, config in chosen.items()]
        jobs.append(Job(cell, ENSEMBLE, "1h", rolling, None, tuple(chosen)))
        ablations: List[Tuple[Freq, str, Dict[str, ModelConfig]]] = [
            ("1h", CROSS, {family: replace(chosen[family], cross_node=True) for family in frozen.components})
        ]
        if cell.lag == 0:
            ablations.append(("15min", "", {family: chosen[family] for family in frozen.components}))
        for freq, suffix, configs in ablations:
            jobs += [Job(cell, family + suffix, freq, (HOLDOUT,), config) for family, config in configs.items()]
            if frozen.best == ENSEMBLE:
                parts = tuple(family + suffix for family in configs)
                jobs.append(Job(cell, ENSEMBLE + suffix, freq, (HOLDOUT,), None, parts))
    return jobs


def forecast_path(folder: Path, cell: Cell, model: str, freq: Freq, span: Span) -> Path:
    first, last = (f"{day:%Y%m%d}" for day in span)
    return folder / "pronosticos" / f"{cell.stem}_{freq}_{model}_{first}_{last}.parquet"


def stage_forecasts(args: argparse.Namespace, workers: Workers) -> None:
    """Pronostica con las configuraciones congeladas y guarda pronóstico, realizado y residuo."""
    frozen, markets = load_frozen(args), load_markets(args, HOLDOUT[1])
    print(f"Pronósticos: {HOLDOUT[0]} a {HOLDOUT[1]}, y rolling desde {VALIDATION[0]}", flush=True)
    for job in forecast_jobs(frozen):
        started, node, span = time.perf_counter(), job.cell.node, job.spans[0]
        paths = [forecast_path(args.output_dir, job.cell, job.model, job.freq, each) for each in job.spans]
        sources = [forecast_path(args.output_dir, job.cell, part, job.freq, span) for part in job.parts]
        identity = {
            "forecast_version": FORECAST_VERSION, "node": node, "lag": job.cell.lag, "freq": job.freq,
            "model": job.model, "span": [day.isoformat() for day in span],
            "config": job.config and config_to_dict(job.config),
            "parts": {part: json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["forecast_sha256"]
                      for part, path in zip(job.parts, sources)},
            "data_sha256": {name: market.sha256 for name, market in markets.items()}, "frozen_sha256": frozen.sha256,
        }
        if args.resume and all(saved(path.with_suffix(".json"), identity) and path.is_file() for path in paths):
            continue
        prices = model_input(markets, node, job.freq)
        if job.config is not None:
            forecast = forecast_all(prices, [job.config], job.cell.lag, span, workers)[:, 0]
        else:
            forecast = np.mean([pd.read_parquet(path, columns=[FORECAST])[FORECAST] for path in sources], axis=0)
        table = with_residuals(decision_table(prices, *span), forecast, prices)
        for path, each in zip(paths, job.spans):
            save_forecast(path, cut_decisions(table, *each), identity)
        print(f"  {job.cell.label:<14}{job.freq:<6}{job.model:<18}{time.perf_counter() - started:5.0f} s", flush=True)


def save_forecast(path: Path, table: pd.DataFrame, identity: Dict[str, Any]) -> None:
    """Tabla y JSON, juntos y de forma atómica."""
    content = {"identity": identity, "forecast_sha256": forecast_fingerprint(table), "n_rows": len(table),
               "versions": {name: version(name) for name in ("lightgbm", "numpy", "scikit-learn")}}
    write_files_atomically({
        path: lambda target: table.to_parquet(target, compression="zstd", index=False),
        path.with_suffix(".json"): json_writer(content),
    })


# ---------------------------------------------------------------------------
# Despacho
# ---------------------------------------------------------------------------
def dispatch_specs(
    frozen: Frozen, markets: Dict[str, Market], folder: Path
) -> List[Tuple[ForecastRunSpec, pd.DataFrame]]:
    """Corridas del holdout con su pronóstico.

    A 1 h: LEAR, LightGBM, el ensemble y el elegido con precio cruzado. A 15 min: el elegido, sin desfase y con 100k.

    Raises:
        StageError: Falta un pronóstico.
    """
    wanted, out = {LEAR, LGBM, ENSEMBLE, frozen.best + CROSS}, []
    for job in forecast_jobs(frozen):
        if job.model not in (wanted if job.freq == "1h" else {frozen.best}):
            continue  # un componente del ensemble de una ablación: solo se guarda su pronóstico
        path = forecast_path(folder, job.cell, job.model, job.freq, HOLDOUT)
        if not path.is_file():
            raise StageError(f"No existe {path}: ejecute antes la etapa 'pronosticos'.")
        table = pd.read_parquet(path)
        for rrep in RREPS if job.freq == "1h" else RREPS[:1]:
            spec = ForecastRunSpec(job.cell.node, *HOLDOUT, rrep, job.cell.lag, job.model, job.freq,
                                   markets[job.cell.node].sha256, forecast_sha256=forecast_fingerprint(table))
            out.append((spec, table))
    return out


def stage_dispatch(args: argparse.Namespace, workers: Workers) -> None:
    """Optimiza y liquida cada modelo nuevo; los despachos quedan en el mismo formato que la Fase 4A."""
    frozen, markets, folder = load_frozen(args), load_markets(args, HOLDOUT[1]), args.output_dir / "despachos"
    specs = dispatch_specs(frozen, markets, args.output_dir)
    pending = [(spec, table) for spec, table in specs if not (args.resume and all(
        is_complete(folder, stem, spec.identity(resolution)) for resolution, stem in run_stems(spec).items()))]
    pending.sort(key=lambda item: item[0].freq != "15min")  # las largas primero: reparte mejor entre procesos
    print(f"Despacho: {len(specs)} tareas, {len(specs) - len(pending)} ya completas", flush=True)
    started = time.perf_counter()

    def report(number: int, result: Dict[str, Any]) -> None:
        spec = pending[number][0]
        print(f"  {Cell(spec.node, spec.info_lag_hours).label:<14}{spec.replacement_cost_usd_per_mwh / 1e3:>4.0f}k "
              f"{spec.freq:<6}{spec.model:<18} neto {result['summary']['neto_usd_mw_yr'] / 1e3:6.1f} mil USD/MW-año  "
              f"({time.perf_counter() - started:.0f} s)", flush=True)

    workers.run(run_and_save, [
        (spec, markets[spec.node].quarter, markets[spec.node].hourly, folder, run_stems(spec),
         StoredForecaster(spec.model, table)) for spec, table in pending
    ], report)


# ---------------------------------------------------------------------------
# Régimen e informe
# ---------------------------------------------------------------------------
def save_tables(tables: Dict[str, pd.DataFrame], folder: Path, extra: Dict[Path, Any]) -> None:
    """Un CSV por tabla, más los archivos de ``extra``; todos o ninguno."""
    def writer(table: pd.DataFrame) -> Callable[[Path], object]:
        return lambda path: table.to_csv(path, index=False, float_format="%.10g")

    write_files_atomically({**{folder / f"{name}.csv": writer(table) for name, table in tables.items()}, **extra})


def draw_or_warn(kind: str, tables: Dict[str, pd.DataFrame], folder: Path) -> None:
    """Dibuja las figuras; sin matplotlib avisa y sigue, porque las tablas ya están guardadas."""
    try:
        import phase4b1_figures as figures
    except ImportError as exc:
        print(f"[AVISO] Sin figuras: {exc}. Requieren matplotlib.")
        return
    drawn = figures.draw(figures.REGIME_FIGURES if kind == "regimen" else figures.REPORT_FIGURES, tables, folder)
    print(f"  {len(tables)} tablas y {len(drawn)} figuras en {folder}", flush=True)


def stage_regime(args: argparse.Namespace, workers: Workers) -> None:
    """Caracteriza el precio por trimestre y compara 2025 con 2026."""
    from analyze_phase4b1_regime import DATA_START, print_regime, regime_tables

    runs, saved_market = load_runs(args.benchmark_dir)
    markets = {node: load_market(args.data_dir / f"{node}_15min.parquet", DATA_START, HOLDOUT[1]).quarter
               for node in NODES}
    tables = regime_tables(markets, runs, saved_market, Sampler(BLOCK, REPLICAS, SEED))
    folder = args.output_dir / "regimen"
    save_tables(tables, folder, {})
    print_regime(tables)
    draw_or_warn("regimen", tables, folder)


def stage_report(args: argparse.Namespace, workers: Workers) -> None:
    """Tablas, tests y figuras del holdout contra los baselines de la Fase 4A."""
    import analyze_phase4b1 as report

    frozen, markets = load_frozen(args), load_markets(args, HOLDOUT[1])
    runs = [(spec, run_stems(spec)) for spec, _ in dispatch_specs(frozen, markets, args.output_dir)]
    results = report.load_results(args.benchmark_dir, args.output_dir / "despachos", runs, frozen.best)
    content = json.loads((args.output_dir / FROZEN).read_text(encoding="utf-8"))
    comparison = pd.read_csv(args.output_dir / "seleccion" / "recalibracion_y_ensemble.csv")
    selection = report.selection_tables(args.output_dir / "seleccion")
    tables, folder = report.report_tables(results, Sampler(BLOCK, REPLICAS, SEED)), args.output_dir / "informe"
    summary = {
        "parametros": {"bootstrap": "estacionario (Politis y Romano, 1994)", "bloque_medio_dias": BLOCK,
                       "replicas": REPLICAS, "semilla": SEED, "holdout": [day.isoformat() for day in HOLDOUT],
                       "configuraciones_sha256": frozen.sha256},
        "configuraciones": content["configuraciones"], "modelo_puntual": frozen.best,
        "tablas": {name: report.summary_records(table) for name, table in tables.items() if name.startswith("t")},
    }
    save_tables({**selection, **tables}, folder, {folder / "resumen.json": json_writer(summary)})
    report.print_selection(selection, content, comparison)
    report.print_report(tables, frozen.best)
    draw_or_warn("informe", tables, folder)


# ---------------------------------------------------------------------------
# Programa
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    """Interpreta y valida los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="LEAR y LightGBM day-ahead (Fase 4B.1).")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES), metavar="ETAPA",
                        help=f"Opciones: {', '.join(STAGES)}.")
    parser.add_argument("--jobs", type=int, default=8, help="Procesos en paralelo (defecto %(default)s).")
    parser.add_argument("--resume", action="store_true", help="Omitir lo ya guardado con los mismos parámetros.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--benchmark-dir", type=Path, default=ROOT / "results" / "phase4a")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "phase4b1")
    args = parser.parse_args(argv)
    if not 1 <= args.jobs <= MAX_JOBS:
        parser.error(f"--jobs debe estar entre 1 y {MAX_JOBS}.")
    args.stages = [stage for stage in STAGES if stage in args.stages]
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ejecuta las etapas pedidas; 0 si terminaron, 1 si se interrumpió, 2 por datos o etapas faltantes."""
    args = parse_args(argv)
    run: Dict[str, Callable[[argparse.Namespace, Workers], None]] = {
        "regimen": stage_regime, "seleccion": stage_selection, "pronosticos": stage_forecasts,
        "despacho": stage_dispatch, "informe": stage_report,
    }
    try:
        with Workers(args.jobs) as workers:
            for stage in args.stages:
                run[stage](args, workers)
    except KeyboardInterrupt:
        print("\n[AVISO] Interrumpido. Lo terminado quedó guardado; repita el comando con --resume para continuar.")
        return 1
    except FileNotFoundError as exc:
        print(f"[ERROR] No existe {exc.filename}.")
        return 2
    except (StageError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
