"""Escenarios probabilísticos y despacho estocástico con CVaR (Fase 4B.2).

Uso, desde la raíz del repo::

    python scripts/run_phase4b2.py [--stages seleccion escenarios despacho ablacion informe] [--jobs 8] [--resume]
        [--phase4a-dir results/phase4a] [--phase4b1-dir results/phase4b1] [--output-dir results/phase4b2]

Parte de los pronósticos y despachos ya guardados de las fases 4A y 4B.1, que no se recalculan. Etapas, en orden:

* ``seleccion``: elige generador, parámetros y peso del riesgo con precios cortados en el 2025-07-14, y los congela en
  ``escenarios_congelados.json``.
* ``escenarios``: cuantiles rolling y escenarios del holdout con lo congelado.
* ``despacho``: barrido del peso del riesgo en el holdout, más la sensibilidad al nivel del CVaR y al generador.
* ``ablacion``: despacho determinístico con los diferenciales escalados, con un desgaste rebajado que solo ve el
  optimizador, o con el nivel o la forma de los escenarios por separado. Es un diagnóstico: no elige nada.
* ``informe``: tablas, tests y figuras.

``--resume`` omite lo ya guardado con los mismos precios, pronósticos y parámetros.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from dataclasses import asdict, replace
from importlib.metadata import version
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, Final, List, NamedTuple, Optional, Sequence, Tuple

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
for _folder in (ROOT / "src", ROOT / "scripts"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_phase4a_diagnostics import NODES, Sampler  # noqa: E402
from analyze_phase4b1 import LEAR, LGBM, summary_records  # noqa: E402
from backtest.baseline_runs import RunSpec  # noqa: E402
from backtest.diagnostics import Span  # noqa: E402
from backtest.forecast_store import (  # noqa: E402
    FORECAST,
    ForecastRunSpec,
    chunks,
    cut_decisions,
    decision_table,
    executed_rows,
    forecast_fingerprint,
)
from backtest.metrics import HOURS_PER_YEAR  # noqa: E402
from backtest.model_selection import HOLDOUT, SELECTION_RREP, VALIDATION, daily_net  # noqa: E402
from backtest.probabilistic import crps  # noqa: E402
from backtest.risk import tail_mean  # noqa: E402
from backtest.run_store import is_complete, run_and_save, run_files  # noqa: E402
from backtest.scenario_diagnostics import (  # noqa: E402
    ablation_run,
    hourly_position,
    reference_position,
    scaled_spread,
    stability,
    with_level,
)
from backtest.scenario_selection import (  # noqa: E402
    EVALUATION,
    GENERATORS,
    QUANTILE_GRID,
    RISK_WEIGHTS,
    STRATA,
    TAIL,
    knee,
    simplest_not_worse,
)
from backtest.scenario_store import (  # noqa: E402
    QUANTILE_COLUMNS,
    ScenarioBook,
    ScenarioRunSpec,
    StoredScenarios,
    issued_from_table,
    mean_table,
    paths_from_table,
    paths_to_table,
    quantile_days,
    scenario_days,
    scenario_fingerprint,
)
from data.atomic_io import json_writer, write_files_atomically  # noqa: E402
from forecasting.features import daily_prices  # noqa: E402
from forecasting.scenarios import ScenarioConfig  # noqa: E402
from physics.battery import BatteryBESS  # noqa: E402
from run_phase4a_baselines import MAX_JOBS, Market, load_market, run_stems  # noqa: E402
from run_phase4b1 import (  # noqa: E402
    BLOCK,
    ENSEMBLE,
    LAGS,
    REPLICAS,
    RREPS,
    SEED,
    Cell,
    StageError,
    Workers,
    digest,
    save_tables,
    saved,
)
from run_phase4b1 import dispatch_specs as point_specs  # noqa: E402
from run_phase4b1 import load_frozen as load_point_models  # noqa: E402

STAGES: Final[Tuple[str, ...]] = ("seleccion", "escenarios", "despacho", "ablacion", "informe")
SCENARIO_VERSION: Final[int] = 1  # subir si un cambio de código altera algún escenario
FROZEN: Final[str] = "escenarios_congelados.json"
SENSITIVITY_LEVEL: Final[float] = 0.95
STABILITY_SIZES: Final[Tuple[int, ...]] = (25, 50, 100, 200)
SPREAD_FACTORS: Final[Tuple[float, ...]] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
SEEN_RREPS: Final[Tuple[float, ...]] = (75_000.0, 50_000.0, 25_000.0)
KEYS: Final[Tuple[str, ...]] = ("decision_date", "timestamp_utc", "timestamp_local", "horizon_day")


def run_name(weight: float, level: float = 0.90, generator: str = "") -> str:
    """Nombre de una corrida: ``estoc_0.2``, ``estoc_0.2_a95`` o ``estoc_0.2_resid_boot``."""
    return f"estoc_{weight:.1f}" + ("" if level == 0.90 else f"_a{100 * level:.0f}") + (generator and f"_{generator}")


# ---------------------------------------------------------------------------
# Entradas
# ---------------------------------------------------------------------------
def load_markets(args: argparse.Namespace, end: dt.date) -> Dict[str, Market]:
    """Precios de ambas barras desde el inicio del archivo, cortados en ``end`` al leerlo."""
    return {node: load_market(args.data_dir / f"{node}_15min.parquet", VALIDATION[0], end) for node in NODES}


def point_forecasts(args: argparse.Namespace, cell: Cell, last: dt.date) -> pd.DataFrame:
    """Pronósticos rolling del ensemble de la Fase 4B.1 hasta ``last``, sin el precio realizado que traen al lado.

    Raises:
        StageError: No existen.
    """
    first, end = (f"{day:%Y%m%d}" for day in (VALIDATION[0], HOLDOUT[1]))
    path = args.phase4b1_dir / "pronosticos" / f"{cell.stem}_1h_{ENSEMBLE}_{first}_{end}.parquet"
    if not path.is_file():
        raise StageError(f"No existe {path}: ejecute antes scripts/run_phase4b1.py.")
    return cut_decisions(pd.read_parquet(path)[[*KEYS, FORECAST]], VALIDATION[0], last)


def quantile_table(
    prices: pd.DataFrame, leaves: int, cell: Cell, last: dt.date, workers: Workers
) -> pd.DataFrame:
    """Cuantiles rolling desde el primer pronóstico guardado hasta ``last``, en paralelo por tramos de 28 días."""
    tasks = [(prices, leaves, cell.lag, span) for span in chunks(VALIDATION[0], last)]
    values = np.vstack(workers.run(quantile_days, tasks))
    keys = executed_rows(decision_table(prices, VALIDATION[0], last)).reset_index(drop=True)
    return pd.concat([keys, pd.DataFrame(values, columns=list(QUANTILE_COLUMNS))], axis=1)


def realized_hours(market: Market, span: Span) -> np.ndarray:
    """Precio realizado por hora local de cada día de ``span``, ``(días, 24)``; NaN en la hora que no existe."""
    table = daily_prices(market.hourly, span[1])
    return np.asarray(table.observed[table.position(span[0]) : table.position(span[1]) + 1])


# ---------------------------------------------------------------------------
# Selección
# ---------------------------------------------------------------------------
class Chosen(NamedTuple):
    """Lo elegido en una celda.

    Attributes:
        stratum: Estrato de ``resid_boot``.
        leaves: Hojas de los modelos cuantílicos.
        conformal: Configuración de ``lgbm_q_schaake``.
        risk_weight: Codo de la frontera de validación.
    """

    stratum: str
    leaves: int
    conformal: ScenarioConfig
    risk_weight: float = 0.0

    def config(self, generator: str) -> ScenarioConfig:
        """Parámetros elegidos, con el generador indicado."""
        return replace(self.conformal, generator=generator, stratum=self.stratum)  # type: ignore[arg-type]


def point_hours(point: pd.DataFrame, span: Span) -> np.ndarray:
    """Pronóstico puntual del día que se ejecuta, por hora local, ``(días, 24)``."""
    issued = issued_from_table(point, 0, [FORECAST])
    return np.asarray(issued.values[issued.row(span[0]) : issued.row(span[1]) + 1])


def daily_crps(book: ScenarioBook, actual: np.ndarray) -> np.ndarray:
    """CRPS horario medio de cada día."""
    return np.asarray(np.nanmean(crps(book.paths, actual), axis=1))


def choose_components(
    cell: Cell, market: Market, point: pd.DataFrame, workers: Workers
) -> Tuple[Chosen, Dict[int, pd.DataFrame], List[Dict[str, Any]]]:
    """Elige estrato y parámetros cuantílicos de una celda; devuelve también los cuantiles y los puntajes."""
    actual, rows = realized_hours(market, EVALUATION), []
    tables = {leaves: quantile_table(market.hourly, leaves, cell, VALIDATION[1], workers)
              for leaves in dict.fromkeys(leaves for leaves, _ in QUANTILE_GRID)}
    residual = [ScenarioConfig("resid_boot", stratum) for stratum in STRATA]
    tasks = [(market.hourly, point, None, cell.lag, EVALUATION, residual)]
    tasks += [(market.hourly, point, tables[leaves], cell.lag, EVALUATION, [config])
              for leaves, config in QUANTILE_GRID]
    books = [book for result in workers.run(scenario_days, tasks) for book in result]
    scores = np.column_stack([daily_crps(book, actual) for book in books])
    first, second = (simplest_not_worse(part) for part in (scores[:, : len(STRATA)], scores[:, len(STRATA) :]))
    labels = [*(("resid_boot", {"estrato": stratum}) for stratum in STRATA),
              *(("lgbm_q_schaake", {"hojas": leaves, "dias_conformal": config.conformal_days or "todos",
                                    "horas_por_bloque": config.block_hours}) for leaves, config in QUANTILE_GRID)]
    winners = {first, len(STRATA) + second}
    for number, (generator, parameters) in enumerate(labels):
        rows.append({"node": cell.node, "lag": cell.lag, "generador": generator, **parameters,
                     "crps": scores[:, number].mean(), "elegido": number in winners})
    leaves, config = QUANTILE_GRID[second]
    return Chosen(STRATA[first], leaves, config), tables, rows


def validation_frontier(
    cell: Cell, market: Market, means: pd.DataFrame, book: ScenarioBook, workers: Workers
) -> pd.DataFrame:
    """Neto y CVaR realizados en la validación para cada peso del riesgo."""
    base = {"forecast_sha256": forecast_fingerprint(means), "scenario_sha256": scenario_fingerprint(book)}
    tasks = [(ScenarioRunSpec(cell.node, *EVALUATION, SELECTION_RREP, cell.lag, run_name(weight), "1h", market.sha256,
                              risk_weight=weight, risk_level=1.0 - TAIL, **base),
              market.hourly, StoredScenarios(run_name(weight), means, book.first_day, book.paths))
             for weight in RISK_WEIGHTS]
    nets = workers.run(daily_net, tasks)
    hours, power = float(executed_rows(means).shape[0]), BatteryBESS().power_max_mw
    one = np.ones((1, len(book.paths)))
    return pd.DataFrame([{
        "node": cell.node, "lag": cell.lag, "lambda": weight,
        "neto_usd_mw_yr": net.sum() / power * HOURS_PER_YEAR / hours,
        "cvar90_usd_mw_dia": float(tail_mean(net, TAIL, one)[0]) / power,
        "dias_negativos_pct": 100.0 * float((net < -1e-6).mean()),
    } for weight, net in zip(RISK_WEIGHTS, nets)])


def stage_selection(args: argparse.Namespace, workers: Workers) -> None:
    """Elige y congela generador, parámetros y peso del riesgo con precios hasta ``VALIDATION[1]``."""
    markets, cells = load_markets(args, VALIDATION[1]), [Cell(node, lag) for node, lag in product(NODES, LAGS)]
    points = {cell: point_forecasts(args, cell, VALIDATION[1]) for cell in cells}
    identity = {
        "scenario_version": SCENARIO_VERSION, "evaluation": [day.isoformat() for day in EVALUATION],
        "data_sha256": {node: market.sha256 for node, market in markets.items()},
        "forecast_sha256": {cell.stem: forecast_fingerprint(table) for cell, table in points.items()},
        "grid_sha256": digest([list(STRATA), [[leaves, asdict(config)] for leaves, config in QUANTILE_GRID]]),
        "risk_weights": list(RISK_WEIGHTS), "tail": TAIL,
    }
    if args.resume and saved(args.output_dir / FROZEN, identity):
        print(f"Selección: ya estaba congelada en {args.output_dir / FROZEN}", flush=True)
        return
    print(f"Selección: escenarios de {EVALUATION[0]} a {EVALUATION[1]}, sin ningún precio posterior", flush=True)
    chosen, quantiles, books, candidates, relative = {}, {}, {}, [], []
    for cell in cells:
        started, market = time.perf_counter(), markets[cell.node]
        chosen[cell], tables, rows = choose_components(cell, market, points[cell], workers)
        candidates += rows
        quantiles[cell] = tables[chosen[cell].leaves]
        configs = [chosen[cell].config(generator) for generator in GENERATORS]
        books[cell] = scenario_days(market.hourly, points[cell], quantiles[cell], cell.lag, EVALUATION, configs)
        actual = realized_hours(market, EVALUATION)
        error = float(np.nanmean(np.abs(point_hours(points[cell], EVALUATION) - actual)))
        scores = np.column_stack([daily_crps(book, actual) for book in books[cell]])
        relative.append(scores / error)
        own = chosen[cell]
        print(f"  {cell.label:<14}estrato {own.stratum}; {own.leaves} hojas, conformal con "
              f"{own.conformal.conformal_days or 'todos los'} días en bloques de {own.conformal.block_hours} h | CRPS "
              + ", ".join(f"{name} {value:.2f}" for name, value in zip(GENERATORS, scores.mean(axis=0)))
              + f" (MAE del ensemble {error:.2f})  ({time.perf_counter() - started:.0f} s)", flush=True)
    winner = simplest_not_worse(np.mean(relative, axis=0))
    print(f"  generador elegido: {GENERATORS[winner]}", flush=True)

    frontier = []
    for cell in cells:
        book = books[cell][winner]
        means = mean_table(markets[cell.node].hourly, book)
        table = validation_frontier(cell, markets[cell.node], means, book, workers)
        weight = RISK_WEIGHTS[knee(table["neto_usd_mw_yr"].to_numpy(), table["cvar90_usd_mw_dia"].to_numpy())]
        chosen[cell] = chosen[cell]._replace(risk_weight=weight)
        frontier.append(table.assign(elegido=table["lambda"] == weight))
        print(f"  {cell.label:<14}lambda de referencia {weight}", flush=True)
    positions = dict(zip(cells, workers.run(reference_position, [
        (points[cell], markets[cell.node].hourly, markets[cell.node].sha256, *cell, EVALUATION) for cell in cells])))
    steady = [row for result in workers.run(stability, [
        (markets[cell.node].hourly, points[cell], quantiles[cell], *cell, EVALUATION,
         [chosen[cell].config(generator) for generator in GENERATORS], positions[cell], STABILITY_SIZES, TAIL)
        for cell in cells]) for row in result]

    frozen = {
        "identity": identity,
        "protocolo": {
            "datos_hasta": VALIDATION[1].isoformat(), "evaluacion": [day.isoformat() for day in EVALUATION],
            "holdout": [day.isoformat() for day in HOLDOUT],
            "regla_generador": "la opción más simple cuyo CRPS no es significativamente peor que el de la mejor",
            "regla_riesgo": "codo de la frontera neto - CVaR de validación, con R_rep de 100k",
            "nivel_cvar": 1.0 - TAIL, "precios_negativos_en_los_datos": 0,
        },
        "generador": GENERATORS[winner],
        "celdas": [{"node": cell.node, "lag": cell.lag, "estrato": own.stratum, "hojas": own.leaves,
                    "conformal": asdict(own.conformal), "lambda_referencia": own.risk_weight}
                   for cell, own in chosen.items()],
        "versiones": {name: version(name) for name in ("highspy", "lightgbm", "numpy", "scipy")},
    }
    tables = {"crps_candidatos": pd.DataFrame(candidates), "frontera_validacion": pd.concat(frontier),
              "estabilidad_escenarios": pd.DataFrame(steady)}
    write_files_atomically({
        **{args.output_dir / "seleccion" / f"{name}.csv": (lambda path, table=table: table.to_csv(path, index=False))
           for name, table in tables.items()},
        args.output_dir / FROZEN: json_writer(frozen),
    })
    print(f"  congelado en {args.output_dir / FROZEN}", flush=True)


class Frozen(NamedTuple):
    """Lo que dejó la selección.

    Attributes:
        generator: Generador elegido.
        cells: Celda -> parámetros.
        sha256: Huella del archivo.
    """

    generator: str
    cells: Dict[Cell, Chosen]
    sha256: str


def load_frozen(args: argparse.Namespace) -> Frozen:
    """Lee lo congelado.

    Raises:
        StageError: No existe.
    """
    path = args.output_dir / FROZEN
    if not path.is_file():
        raise StageError(f"No existe {path}: ejecute antes la etapa 'seleccion'.")
    content = json.loads(path.read_text(encoding="utf-8"))
    cells = {Cell(row["node"], row["lag"]): Chosen(row["estrato"], row["hojas"], ScenarioConfig(**row["conformal"]),
                                                   row["lambda_referencia"]) for row in content["celdas"]}
    return Frozen(content["generador"], cells, digest(content))


# ---------------------------------------------------------------------------
# Escenarios
# ---------------------------------------------------------------------------
COVERED: Final[Span] = (EVALUATION[0], HOLDOUT[1])  # validación y holdout, para puntuar ambos con lo mismo


def scenario_path(folder: Path, cell: Cell, generator: str) -> Path:
    return folder / "escenarios" / f"{cell.stem}_{generator}.parquet"


def stage_scenarios(args: argparse.Namespace, workers: Workers) -> None:
    """Cuantiles rolling y escenarios de los tres generadores con los parámetros congelados."""
    frozen, markets = load_frozen(args), load_markets(args, HOLDOUT[1])
    print(f"Escenarios: decisiones de {COVERED[0]} a {COVERED[1]}", flush=True)
    for cell, chosen in frozen.cells.items():
        started, market = time.perf_counter(), markets[cell.node]
        point = point_forecasts(args, cell, HOLDOUT[1])
        identity = {"scenario_version": SCENARIO_VERSION, "node": cell.node, "lag": cell.lag,
                    "span": [day.isoformat() for day in COVERED], "data_sha256": market.sha256,
                    "forecast_sha256": forecast_fingerprint(point), "frozen_sha256": frozen.sha256}
        paths = [scenario_path(args.output_dir, cell, generator) for generator in GENERATORS]
        if args.resume and all(saved(path.with_suffix(".json"), identity) and path.is_file() for path in paths):
            continue
        quantiles = quantile_table(market.hourly, chosen.leaves, cell, HOLDOUT[1], workers)
        configs = [chosen.config(generator) for generator in GENERATORS]
        parts = workers.run(scenario_days, [
            (market.hourly, point, quantiles, cell.lag, span, configs) for span in chunks(*COVERED)])
        writers: Dict[Path, Callable[[Path], object]] = {
            args.output_dir / "cuantiles" / f"{cell.stem}_{chosen.leaves}hojas.parquet":
                lambda path, table=quantiles: table.to_parquet(path, compression="zstd", index=False)}  # type: ignore
        for number, path in enumerate(paths):
            book = ScenarioBook(COVERED[0], *(np.concatenate([getattr(part[number], name) for part in parts])
                                              for name in ("paths", "next_mean")))
            table, means = paths_to_table(book), mean_table(market.hourly, book)
            content = {"identity": identity, "config": asdict(configs[number]), "leaves": chosen.leaves,
                       "scenario_sha256": scenario_fingerprint(book), "forecast_sha256": forecast_fingerprint(means)}
            writers[path] = lambda target, table=table: table.to_parquet(target, compression="zstd", index=False)
            writers[path.with_name(f"{path.stem}_media.parquet")] = (
                lambda target, table=means: table.to_parquet(target, compression="zstd", index=False))
            writers[path.with_suffix(".json")] = json_writer(content)
        write_files_atomically(writers)
        print(f"  {cell.label:<14}{len(GENERATORS)} generadores  ({time.perf_counter() - started:.0f} s)", flush=True)


def load_scenarios(
    args: argparse.Namespace, cell: Cell, generator: str, span: Span
) -> Tuple[pd.DataFrame, ScenarioBook]:
    """Media y escenarios guardados de una celda, recortados a ``span``.

    Raises:
        StageError: No existen.
    """
    path = scenario_path(args.output_dir, cell, generator)
    if not path.is_file():
        raise StageError(f"No existe {path}: ejecute antes la etapa 'escenarios'.")
    first, paths = paths_from_table(pd.read_parquet(path))
    begin, end = ((day - first).days for day in span)
    means = cut_decisions(pd.read_parquet(path.with_name(f"{path.stem}_media.parquet")), *span)
    return means, ScenarioBook(span[0], paths[begin : end + 1], np.empty((end + 1 - begin, 0)))


# ---------------------------------------------------------------------------
# Despacho
# ---------------------------------------------------------------------------
def dispatch_cases(cell: Cell, frozen: Frozen) -> List[Tuple[float, float, float, str]]:
    """``R_rep``, peso, nivel del CVaR y generador de cada corrida de una celda.

    La matriz principal, la sensibilidad al 95 % con 100k y, solo en P.MONTT, la de los generadores no elegidos.
    """
    cases = [(rrep, weight, 1.0 - TAIL, frozen.generator) for rrep, weight in product(RREPS, RISK_WEIGHTS)]
    cases += [(RREPS[0], weight, SENSITIVITY_LEVEL, frozen.generator) for weight in RISK_WEIGHTS if weight > 0.0]
    if cell.node == NODES[0]:
        weights = dict.fromkeys((0.0, frozen.cells[cell].risk_weight))
        cases += [(RREPS[0], weight, 1.0 - TAIL, generator) for generator in GENERATORS if generator != frozen.generator
                  for weight in weights]
    return cases


def dispatch_specs(
    args: argparse.Namespace, frozen: Frozen, markets: Dict[str, Market]
) -> List[Tuple[ScenarioRunSpec, StoredScenarios]]:
    """Todas las corridas del holdout, con sus escenarios."""
    out, loaded = [], {}
    for cell in frozen.cells:
        for rrep, weight, level, generator in dispatch_cases(cell, frozen):
            if (cell, generator) not in loaded:
                means, book = load_scenarios(args, cell, generator, HOLDOUT)
                loaded[cell, generator] = (means, book, forecast_fingerprint(means), scenario_fingerprint(book))
            means, book, mean_sha256, scenario_sha256 = loaded[cell, generator]
            name = run_name(weight, level, "" if generator == frozen.generator else generator)
            out.append((ScenarioRunSpec(
                cell.node, *HOLDOUT, rrep, cell.lag, name, "1h", markets[cell.node].sha256, forecast_sha256=mean_sha256,
                risk_weight=weight, risk_level=level, scenario_sha256=scenario_sha256,
            ), StoredScenarios(name, means, book.first_day, book.paths)))
    return out


def stage_dispatch(args: argparse.Namespace, workers: Workers) -> None:
    """Optimiza y liquida cada caso; los despachos quedan en el mismo formato que las fases anteriores."""
    frozen, markets, folder = load_frozen(args), load_markets(args, HOLDOUT[1]), args.output_dir / "despachos"
    specs = dispatch_specs(args, frozen, markets)
    pending = [(spec, source) for spec, source in specs if not (args.resume and all(
        is_complete(folder, stem, spec.identity(resolution)) for resolution, stem in run_stems(spec).items()))]
    print(f"Despacho: {len(specs)} tareas, {len(specs) - len(pending)} ya completas", flush=True)
    started = time.perf_counter()

    def report(number: int, result: Dict[str, Any]) -> None:
        spec = pending[number][0]
        print(f"  {Cell(spec.node, spec.info_lag_hours).label:<14}{spec.replacement_cost_usd_per_mwh / 1e3:>4.0f}k "
              f"{spec.model:<26} neto {result['summary']['neto_usd_mw_yr'] / 1e3:6.1f} mil USD/MW-año  "
              f"({time.perf_counter() - started:.0f} s)", flush=True)

    workers.run(run_and_save, [
        (spec, markets[spec.node].quarter, markets[spec.node].hourly, folder, run_stems(spec), source)
        for spec, source in pending
    ], report)


# ---------------------------------------------------------------------------
# Ablación
# ---------------------------------------------------------------------------
def stage_ablation(args: argparse.Namespace, workers: Workers) -> None:
    """Determinístico del ensemble en P.MONTT con el pronóstico o el desgaste deformados.

    Además de escalar, reemplaza por separado el nivel diario y la forma horaria del ensemble por los de la media de
    los escenarios: juntos equivalen a pasar de uno a otra, que es lo que mide ``VSS_mean``.
    """
    frozen, markets = load_frozen(args), load_markets(args, HOLDOUT[1])
    cells = [Cell(NODES[0], lag) for lag in LAGS]
    points = {cell: cut_decisions(point_forecasts(args, cell, HOLDOUT[1]), *HOLDOUT) for cell in cells}
    means = {cell: load_scenarios(args, cell, frozen.generator, HOLDOUT)[0] for cell in cells}
    identity = {"scenario_version": SCENARIO_VERSION, "span": [day.isoformat() for day in HOLDOUT],
                "spread_factors": list(SPREAD_FACTORS), "seen_rreps": list(SEEN_RREPS), "rrep": RREPS[0],
                "data_sha256": markets[NODES[0]].sha256,
                "forecast_sha256": {cell.stem: forecast_fingerprint(table) for cell, table in points.items()},
                "scenario_mean_sha256": {cell.stem: forecast_fingerprint(table) for cell, table in means.items()}}
    path = args.output_dir / "ablacion" / "ablacion_diaria.parquet"
    if args.resume and saved(path.with_suffix(".json"), identity) and path.is_file():
        print("Ablación: ya estaba", flush=True)
        return
    started, cases, tasks = time.perf_counter(), [], []
    for cell in cells:
        market = markets[cell.node]
        spec = ForecastRunSpec(cell.node, *HOLDOUT, RREPS[0], cell.lag, ENSEMBLE, "1h", market.sha256)
        point, mean = points[cell], means[cell]
        variants = [("diferencial", factor, scaled_spread(point, factor), RREPS[0]) for factor in SPREAD_FACTORS]
        variants += [("desgaste", rrep, point, rrep) for rrep in SEEN_RREPS]
        variants += [("solo nivel", 1.0, with_level(point, mean), RREPS[0]),
                     ("solo forma", 1.0, with_level(mean, point), RREPS[0])]
        for kind, value, table, seen in variants:
            cases.append({"node": cell.node, "lag": cell.lag, "ablacion": kind, "valor": value})
            tasks.append((spec, market.hourly, table, seen))
    results = workers.run(ablation_run, tasks)
    daily = pd.concat([result.assign(**case) for case, result in zip(cases, results)], ignore_index=True)
    write_files_atomically({path: lambda target: daily.to_parquet(target, compression="zstd", index=False),
                            path.with_suffix(".json"): json_writer({"identity": identity})})
    print(f"Ablación: {len(cases)} corridas  ({time.perf_counter() - started:.0f} s)", flush=True)


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def inherited_runs(args: argparse.Namespace, markets: Dict[str, Market]) -> List[Tuple[RunSpec, Dict[str, str]]]:
    """Corridas a 1 h de la Fase 4B.1 que sirven de referencia, con sus nombres base."""
    previous = argparse.Namespace(output_dir=args.phase4b1_dir)
    specs = point_specs(load_point_models(previous), markets, args.phase4b1_dir)
    return [(spec, run_stems(spec)) for spec, _ in specs if spec.freq == "1h" and spec.model in (LEAR, LGBM, ENSEMBLE)]


def scored_forecasts(
    args: argparse.Namespace, frozen: Frozen, markets: Dict[str, Market], paths: Dict[Any, Path], workers: Workers
) -> Dict[Tuple[str, int, str], Any]:
    """Escenarios, precio, pronóstico puntual y plan del ensemble de cada celda, en la validación y en el holdout.

    El plan del holdout se lee del despacho guardado en la Fase 4B.1; el de la validación se recalcula.
    """
    import analyze_phase4b2 as report

    cells, points = list(frozen.cells), {cell: point_forecasts(args, cell, HOLDOUT[1]) for cell in frozen.cells}
    positions = {("validación", cell): position for cell, position in zip(cells, workers.run(reference_position, [
        (points[cell], markets[cell.node].hourly, markets[cell.node].sha256, *cell, EVALUATION) for cell in cells]))}
    for cell in cells:
        path = paths[cell.node, RREPS[0], cell.lag, "1h", ENSEMBLE]
        ledger = pd.read_parquet(run_files(path.parent, path.stem).dispatch)
        positions["holdout", cell] = hourly_position(ledger, HOLDOUT[0], (HOLDOUT[1] - HOLDOUT[0]).days + 1)
    return {(cell.node, cell.lag, sample): report.Forecasts(
        {generator: load_scenarios(args, cell, generator, span)[1].paths for generator in GENERATORS},
        realized_hours(markets[cell.node], span), point_hours(points[cell], span), positions[sample, cell],
    ) for cell in cells for sample, span in report.SAMPLES.items()}


def stage_report(args: argparse.Namespace, workers: Workers) -> None:
    """Tablas, tests y figuras contra las fases 4A y 4B.1."""
    import analyze_phase4b2 as report

    frozen, markets = load_frozen(args), load_markets(args, HOLDOUT[1])
    own = [(spec, run_stems(spec)) for spec, _ in dispatch_specs(args, frozen, markets)]
    paths = report.saved_runs(args.phase4a_dir, args.phase4b1_dir / "despachos", args.output_dir / "despachos",
                              inherited_runs(args, markets), own)
    ablation = args.output_dir / "ablacion" / "ablacion_diaria.parquet"
    if not ablation.is_file():
        raise StageError(f"No existe {ablation}: ejecute antes la etapa 'ablacion'.")
    chosen = {(cell.node, cell.lag): own_cell.risk_weight for cell, own_cell in frozen.cells.items()}
    economics = report.load_economics(paths, chosen, frozen.generator, pd.read_parquet(ablation))
    forecasts = scored_forecasts(args, frozen, markets, paths, workers)
    folder = args.output_dir / "informe"
    tables = report.report_tables(forecasts, economics, Sampler(BLOCK, REPLICAS, SEED))
    summary = {
        "parametros": {"bootstrap": "estacionario (Politis y Romano, 1994)", "bloque_medio_dias": BLOCK,
                       "replicas": REPLICAS, "semilla": SEED, "holdout": [day.isoformat() for day in HOLDOUT],
                       "escenarios_sha256": frozen.sha256},
        "congelado": json.loads((args.output_dir / FROZEN).read_text(encoding="utf-8")),
        "tablas": {name: summary_records(table) for name, table in tables.items()
                   if name not in ("p2_cobertura_por_hora", "p4_pit")},
    }
    save_tables(tables, folder, {folder / "resumen.json": json_writer(summary)})
    report.print_calibration(tables)
    report.print_risk(tables, chosen)
    report.print_comparisons(tables, chosen)
    try:
        import phase4b2_figures as figures
    except ImportError as exc:
        print(f"[AVISO] Sin figuras: {exc}. Requieren matplotlib.")
        return
    drawn = figures.draw(figures.figures(frozen.generator, chosen, RREPS), tables, folder)
    print(f"\n  {len(tables)} tablas y {len(drawn)} figuras en {folder}", flush=True)


# ---------------------------------------------------------------------------
# Programa
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    """Interpreta y valida los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Escenarios y despacho estocástico con CVaR (Fase 4B.2).")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES), metavar="ETAPA",
                        help=f"Opciones: {', '.join(STAGES)}.")
    parser.add_argument("--jobs", type=int, default=8, help="Procesos en paralelo (defecto %(default)s).")
    parser.add_argument("--resume", action="store_true", help="Omitir lo ya guardado con los mismos parámetros.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--phase4a-dir", type=Path, default=ROOT / "results" / "phase4a")
    parser.add_argument("--phase4b1-dir", type=Path, default=ROOT / "results" / "phase4b1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "phase4b2")
    args = parser.parse_args(argv)
    if not 1 <= args.jobs <= MAX_JOBS:
        parser.error(f"--jobs debe estar entre 1 y {MAX_JOBS}.")
    args.stages = [stage for stage in STAGES if stage in args.stages]
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ejecuta las etapas pedidas; 0 si terminaron, 1 si se interrumpió, 2 por datos o etapas faltantes."""
    args = parse_args(argv)
    run: Dict[str, Callable[[argparse.Namespace, Workers], None]] = {
        "seleccion": stage_selection, "escenarios": stage_scenarios, "despacho": stage_dispatch,
        "ablacion": stage_ablation, "informe": stage_report,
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
