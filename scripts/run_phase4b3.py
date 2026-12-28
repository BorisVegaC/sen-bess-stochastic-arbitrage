"""Control intradiario a 15 min y valor de la latencia (Fase 4B.3).

Uso, desde la raíz del repo::

    python scripts/run_phase4b3.py [--stages seleccion nowcast despacho piloto informe] [--jobs 8] [--resume]
        [--phase4a-dir results/phase4a] [--phase4b1-dir results/phase4b1] [--phase4b2-dir results/phase4b2]
        [--output-dir results/phase4b3]

Parte de los pronósticos day-ahead y las corridas ya guardadas, que no se recalculan. Etapas, en orden:

* ``seleccion``: calibra y elige con precios cortados en el 2025-07-14, y congela en ``control_congelado.json``.
* ``nowcast``: correcciones intradiarias de cada barra y desfase con lo congelado, causales cuarto a cuarto.
* ``despacho``: control reactivo y MPC en los 517 días, para cada desfase de publicación.
* ``piloto``: MPC con escenarios centrados y aversión al riesgo, sin desfase.
* ``informe``: tablas, tests y figuras.

``--resume`` omite lo ya guardado con los mismos precios, pronósticos y parámetros.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from dataclasses import asdict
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
from analyze_phase4b1 import summary_records  # noqa: E402
from backtest.baseline_runs import dispatch_baseline  # noqa: E402
from backtest.forecast_store import FORECAST, cut_decisions, forecast_fingerprint  # noqa: E402
from backtest.intraday_runs import NEAR_HOURS, REACTIVE_WEAR, IntradayRunSpec  # noqa: E402
from backtest.intraday_selection import (  # noqa: E402
    CONTROLLERS,
    DECAYS,
    DONORS,
    EVALUATION,
    LAGS,
    LINEAR,
    N_SCENARIOS,
    NOWCASTS,
    RISK_WEIGHTS,
    most_profitable,
    plan_income_scores,
)
from backtest.metrics import HOURS_PER_YEAR, daily_table  # noqa: E402
from backtest.model_selection import HOLDOUT, SELECTION_RREP, VALIDATION  # noqa: E402
from backtest.run_store import is_complete, run_and_save  # noqa: E402
from backtest.settlement import settle  # noqa: E402
from backtest.walk_forward import evaluation_slice  # noqa: E402
from data.atomic_io import json_writer, write_files_atomically  # noqa: E402
from data.schema import CMG_COLUMN  # noqa: E402
from forecasting.intraday import (  # noqa: E402
    HORIZONS,
    DayAheadBase,
    DecayModel,
    IntradayForecaster,
    day_ahead_base,
    fit_decay,
    intraday_fingerprint,
    observe,
    realized,
)
from forecasting.intraday_scenarios import ScenarioNowcaster  # noqa: E402
from forecasting.nowcast import NowcastConfig, nowcast_block, refit_schedule  # noqa: E402
from physics.battery import BatteryBESS  # noqa: E402
from run_phase4a_baselines import MAX_JOBS, Market, load_market, run_stems  # noqa: E402
from run_phase4b1 import (  # noqa: E402
    BLOCK,
    ENSEMBLE,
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

STAGES: Final[Tuple[str, ...]] = ("seleccion", "nowcast", "despacho", "piloto", "informe")
NOWCAST_VERSION: Final[int] = 1  # subir si un cambio de código altera alguna corrección
FROZEN: Final[str] = "control_congelado.json"
CONTROL_LAGS: Final[Tuple[int, ...]] = (0, 24)  # desfases del controlador que no resultó elegido
HOURLY: Final[str] = "_1h"  # el mismo controlador decidiendo cada hora
PILOT: Final[str] = "mpc_resid_boot"
KEYS: Final[Tuple[str, ...]] = ("decision_date", "timestamp_utc", "timestamp_local", "horizon_day")
HORIZON_COLUMNS: Final[List[str]] = [f"k{horizon:03d}" for horizon in HORIZONS]


# ---------------------------------------------------------------------------
# Entradas
# ---------------------------------------------------------------------------
class CellData(NamedTuple):
    """Datos de una barra y un desfase.

    Attributes:
        base: Day-ahead vigente en cada cuarto de hora.
        prices: Precio realizado sobre la misma grilla.
        sha256: Huella de los pronósticos day-ahead.
    """

    base: DayAheadBase
    prices: np.ndarray
    sha256: str

    def day(self, date: dt.date) -> int:
        """Número de un día en la grilla."""
        return (date - VALIDATION[0]).days

    def known(self, date: dt.date) -> int:
        """Primera posición que aún no se publica al comenzar ``date``."""
        return int(self.base.starts[self.day(date)]) - self.base.lag_quarters


def load_markets(args: argparse.Namespace, end: dt.date) -> Dict[str, Market]:
    """Precios de ambas barras desde el inicio del archivo, cortados en ``end`` al leerlo."""
    return {node: load_market(args.data_dir / f"{node}_15min.parquet", VALIDATION[0], end) for node in NODES}


def load_cells(args: argparse.Namespace, markets: Dict[str, Market], last: dt.date) -> Dict[Cell, CellData]:
    """Pronósticos rolling del ensemble de la Fase 4B.1 hasta ``last``, sin el precio realizado que traen al lado.

    Raises:
        StageError: No existen.
    """
    first, end = (f"{day:%Y%m%d}" for day in (VALIDATION[0], HOLDOUT[1]))
    out = {}
    for node in NODES:
        tables = {}
        for lag in (0, 24):
            path = args.phase4b1_dir / "pronosticos" / f"{Cell(node, lag).stem}_1h_{ENSEMBLE}_{first}_{end}.parquet"
            if not path.is_file():
                raise StageError(f"No existe {path}: ejecute antes scripts/run_phase4b1.py.")
            tables[lag] = cut_decisions(pd.read_parquet(path)[[*KEYS, FORECAST]], VALIDATION[0], last)
        sha256 = digest([forecast_fingerprint(tables[lag]) for lag in (0, 24)])
        for lag in LAGS:
            base = day_ahead_base(tables, lag, FORECAST)
            out[Cell(node, lag)] = CellData(base, realized(markets[node].quarter[CMG_COLUMN], base), sha256)
    return out


# ---------------------------------------------------------------------------
# Correcciones
# ---------------------------------------------------------------------------
def boosted_corrections(
    data: CellData, decay: DecayModel, config: NowcastConfig, first: dt.date, last: dt.date, workers: Workers
) -> np.ndarray:
    """Correcciones de LightGBM desde ``first``, recalibradas según ``config``; cero antes."""
    start, end = data.day(first), data.day(last)
    blocks = refit_schedule(start, end, start, config.recalibration_days)
    parts = workers.run(nowcast_block, [
        (data.base, data.prices, decay, config, refit, days) for refit, days in blocks.items()])
    out = np.zeros((data.prices.size, len(HORIZONS)))
    out[data.base.starts[start] : data.base.starts[end + 1]] = np.vstack(parts)
    return out


def validation_run(
    spec: IntradayRunSpec, prices: pd.DataFrame, forecaster: IntradayForecaster
) -> Tuple[np.ndarray, pd.Series]:
    """Neto diario y SoC al comenzar cada cuarto, sin guardar la corrida (apta para un proceso hijo)."""
    battery = BatteryBESS()
    dispatch = dispatch_baseline(spec, prices, forecaster)
    ledger = settle(evaluation_slice(prices, spec.start_eval, spec.end_eval), dispatch, battery, spec.degradation())
    return daily_table(ledger.ledger, battery)["pnl_daily_net_usd"].to_numpy(), dispatch["soc_start_mwh"]


def spec_for(cell: Cell, span: Tuple[dt.date, dt.date], rrep: float, model: str, market: Market, sha256: str = "",
             **options: Any) -> IntradayRunSpec:
    """Corrida intradiaria de una celda."""
    return IntradayRunSpec(cell.node, *span, rrep, cell.lag, model, "15min", market.sha256, forecast_sha256=sha256,
                           **options)


# ---------------------------------------------------------------------------
# Selección
# ---------------------------------------------------------------------------
def annual(net: np.ndarray, data: CellData) -> float:
    """USD por día -> USD/MW-año en los días de evaluación."""
    hours = (data.base.starts[-1] - data.base.starts[data.day(EVALUATION[0])]) / 4.0
    return float(net.sum()) / BatteryBESS().power_max_mw * HOURS_PER_YEAR / float(hours)


def stage_selection(args: argparse.Namespace, workers: Workers) -> None:
    """Elige y congela decaimiento, nowcast, controlador y donantes con precios hasta ``VALIDATION[1]``."""
    markets = load_markets(args, VALIDATION[1])
    cells = load_cells(args, markets, VALIDATION[1])
    identity = {
        "nowcast_version": NOWCAST_VERSION, "evaluation": [day.isoformat() for day in EVALUATION],
        "data_sha256": {node: market.sha256 for node, market in markets.items()},
        "forecast_sha256": {cell.stem: data.sha256 for cell, data in cells.items()},
        "candidates": digest([list(DECAYS), [asdict(config) for config in NOWCASTS], list(DONORS), N_SCENARIOS]),
        "near_hours": NEAR_HOURS, "rrep": SELECTION_RREP,
    }
    if args.resume and saved(args.output_dir / FROZEN, identity):
        print(f"Selección: ya estaba congelada en {args.output_dir / FROZEN}", flush=True)
        return
    started = time.perf_counter()
    print(f"Selección: MPC de {EVALUATION[0]} a {EVALUATION[1]}, sin ningún precio posterior", flush=True)
    rows: List[Dict[str, Any]] = []
    nets: Dict[Tuple[Cell, str], np.ndarray] = {}
    states: Dict[Tuple[Cell, str], pd.Series] = {}

    def evaluate(candidates: Dict[Tuple[Cell, str], np.ndarray]) -> None:
        """Corre el MPC con cada corrección y anota su neto."""
        tasks = [(spec_for(cell, EVALUATION, SELECTION_RREP, name, markets[cell.node]), markets[cell.node].quarter,
                  IntradayForecaster(name, cells[cell].base, corrections))
                 for (cell, name), corrections in candidates.items()]
        for (cell, name), (net, soc) in zip(candidates, workers.run(validation_run, tasks)):
            nets[cell, name], states[cell, name] = net, soc
            rows.append({"node": cell.node, "lag": cell.lag, "candidato": name,
                         "neto_usd_mw_yr": annual(net, cells[cell])})

    def choose(names: Sequence[str], over: Sequence[Cell], what: str) -> int:
        """Posición de la opción elegida sumando el neto diario de esas celdas."""
        daily = np.column_stack([sum(nets[cell, name] for cell in over) for name in names])
        chosen = most_profitable(daily)
        print(f"  {what}: {names[chosen]}  (neto medio, mil USD/MW-año: " + ", ".join(
            f"{name} {np.mean([annual(nets[cell, name], cells[cell]) for cell in over]) / 1e3:.2f}" for name in names)
            + f"; {time.perf_counter() - started:.0f} s)", flush=True)
        return chosen

    decays = {(cell, kind): fit_decay(kind, data.base, data.prices, data.known(EVALUATION[0]))
              for cell, data in cells.items() for kind in DECAYS}
    evaluate({(cell, kind): model.corrections(observe(cells[cell].base, cells[cell].prices))
              for (cell, kind), model in decays.items()})
    kind = DECAYS[choose(DECAYS, list(cells), "decaimiento")]

    def boosted(cell: Cell, config: NowcastConfig) -> np.ndarray:
        return boosted_corrections(cells[cell], decays[cell, kind], config, *EVALUATION, workers)

    current = [cell for cell in cells if cell.lag == 0]
    names = [f"lgbm_{config.longest}q_{config.recalibration_days}d" for config in NOWCASTS]
    evaluate({(cell, name): boosted(cell, config) for cell in current for name, config in zip(names, NOWCASTS)})
    position = choose(names, current, "LightGBM")
    config, name = NOWCASTS[position], names[position]
    evaluate({(cell, name): boosted(cell, config) for cell in cells if cell.lag != 0})
    winner = CONTROLLERS[choose([kind, name], list(cells), "controlador")]

    donors = choose_donors_rule(cells, markets, states, decays, kind if winner == LINEAR else name, winner,
                                None if winner == LINEAR else {cell: boosted(cell, config) for cell in current},
                                workers)
    final = {cell: fit_decay(kind, data.base, data.prices, data.prices.size - data.base.lag_quarters)
             for cell, data in cells.items()}
    frozen = {
        "identity": identity,
        "protocolo": {
            "datos_hasta": VALIDATION[1].isoformat(), "evaluacion": [day.isoformat() for day in EVALUATION],
            "holdout": [day.isoformat() for day in HOLDOUT], "rrep_usd_mwh": SELECTION_RREP,
            "regla": "la opción más simple cuyo neto no es significativamente menor que el de la mejor",
        },
        "decaimiento": kind, "lightgbm": asdict(config), "controlador": winner, "horas_a_15min": NEAR_HOURS,
        "piloto": {"donantes": donors[0], "escenarios": N_SCENARIOS, "pesos": list(RISK_WEIGHTS)},
        "celdas": [{"node": cell.node, "lag": cell.lag, "pesos_nivel_y_pico": model.weights.tolist(),
                    "phi_por_cuarto": None if np.isnan(model.phi) else model.phi} for cell, model in final.items()],
        "versiones": {package: version(package) for package in ("highspy", "lightgbm", "numpy", "scipy")},
    }
    tables = {"neto_candidatos": pd.DataFrame(rows), "donantes": donors[1]}
    write_files_atomically({
        **{args.output_dir / "seleccion" / f"{label}.csv": (lambda path, table=table: table.to_csv(path, index=False))
           for label, table in tables.items()},
        args.output_dir / FROZEN: json_writer(frozen),
    })
    print(f"  congelado en {args.output_dir / FROZEN}  ({time.perf_counter() - started:.0f} s)", flush=True)


def choose_donors_rule(
    cells: Dict[Cell, CellData],
    markets: Dict[str, Market],
    states: Dict[Tuple[Cell, str], pd.Series],
    decays: Dict[Tuple[Cell, Any], DecayModel],
    name: str,
    winner: str,
    boosted: Optional[Dict[Cell, np.ndarray]],
    workers: Workers,
) -> Tuple[str, pd.DataFrame]:
    """Regla de donantes del piloto, por el ingreso que prevén los escenarios para el plan determinístico."""
    current = [cell for cell in cells if cell.lag == 0]
    first = EVALUATION[0] if boosted is None else EVALUATION[0] + (N_SCENARIOS + 1) * dt.timedelta(days=1)
    tasks = []
    for cell, rule in product(current, DONORS):
        data = cells[cell]
        corrections = (decays[cell, name].corrections(observe(data.base, data.prices)) if boosted is None
                       else boosted[cell])
        source = ScenarioNowcaster(name, data.base, corrections, data.prices, rule, N_SCENARIOS,
                                   0 if boosted is None else data.day(EVALUATION[0]))
        degradation = spec_for(cell, EVALUATION, SELECTION_RREP, name, markets[cell.node]).degradation()
        tasks.append((source, data.base, data.prices, states[cell, name], degradation, NEAR_HOURS,
                      (first, EVALUATION[1])))
    scores = workers.run(plan_income_scores, tasks)
    table = pd.DataFrame([{"node": cell.node, "donantes": rule, "crps_ingreso_usd_mw": score.mean()}
                          for (cell, rule), score in zip(product(current, DONORS), scores)])
    daily = np.column_stack([sum(score for (_, own), score in zip(product(current, DONORS), scores) if own == rule)
                             for rule in DONORS])
    chosen = DONORS[most_profitable(-daily)]
    print(f"  donantes del piloto ({winner}): {chosen}  (CRPS del ingreso: " + ", ".join(
        f"{rule} {value / len(current):.2f}" for rule, value in zip(DONORS, daily.mean(axis=0))) + ")", flush=True)
    return chosen, table


class Frozen(NamedTuple):
    """Lo que dejó la selección.

    Attributes:
        decays: Celda -> corrección lineal.
        config: Parámetros de LightGBM.
        winner: Controlador elegido.
        donors: Regla de donantes del piloto.
        sha256: Huella del archivo.
    """

    decays: Dict[Cell, DecayModel]
    config: NowcastConfig
    winner: str
    donors: str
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
    decays = {Cell(row["node"], row["lag"]): DecayModel(
        content["decaimiento"], np.array(row["pesos_nivel_y_pico"]),
        float("nan") if row["phi_por_cuarto"] is None else row["phi_por_cuarto"]) for row in content["celdas"]}
    return Frozen(decays, NowcastConfig(**content["lightgbm"]), content["controlador"], content["piloto"]["donantes"],
                  digest(content))


# ---------------------------------------------------------------------------
# Nowcast
# ---------------------------------------------------------------------------
def nowcast_jobs(frozen: Frozen) -> List[Tuple[Cell, str]]:
    """Celdas y modelos: el controlador elegido en todos los desfases, el otro solo en los extremos."""
    return [(cell, model) for model in CONTROLLERS for cell in frozen.decays
            if model == frozen.winner or cell.lag in CONTROL_LAGS]


def nowcast_path(folder: Path, cell: Cell, model: str) -> Path:
    return folder / "nowcast" / f"{cell.stem}_{model}.parquet"


def stage_nowcast(args: argparse.Namespace, workers: Workers) -> None:
    """Correcciones desde ``EVALUATION[0]`` hasta el fin del holdout, con los parámetros congelados."""
    frozen, markets = load_frozen(args), load_markets(args, HOLDOUT[1])
    cells = load_cells(args, markets, HOLDOUT[1])
    print(f"Nowcast: decisiones de {EVALUATION[0]} a {HOLDOUT[1]}", flush=True)
    for cell, model in nowcast_jobs(frozen):
        started, data, path = time.perf_counter(), cells[cell], nowcast_path(args.output_dir, cell, model)
        identity = {"nowcast_version": NOWCAST_VERSION, "node": cell.node, "lag": cell.lag, "model": model,
                    "data_sha256": markets[cell.node].sha256, "forecast_sha256": data.sha256,
                    "frozen_sha256": frozen.sha256}
        if args.resume and saved(path.with_suffix(".json"), identity) and path.is_file():
            continue
        if model == LINEAR:
            corrections = frozen.decays[cell].corrections(observe(data.base, data.prices))
        else:
            corrections = boosted_corrections(data, frozen.decays[cell], frozen.config, EVALUATION[0], HOLDOUT[1],
                                              workers)
        first = data.base.starts[data.day(EVALUATION[0])]
        table = pd.concat([pd.DataFrame({"timestamp_utc": data.base.index[first:]}),
                           pd.DataFrame(corrections[first:], columns=HORIZON_COLUMNS)], axis=1)
        write_files_atomically({
            path: lambda target, table=table: table.to_parquet(target, compression="zstd", index=False),
            path.with_suffix(".json"): json_writer({"identity": identity}),
        })
        print(f"  {cell.label:<14}{model:<14}({time.perf_counter() - started:.0f} s)", flush=True)


def load_corrections(args: argparse.Namespace, cell: Cell, model: str, data: CellData) -> np.ndarray:
    """Correcciones guardadas, sobre toda la grilla; cero antes de ``EVALUATION[0]``.

    Raises:
        StageError: No existen.
    """
    path = nowcast_path(args.output_dir, cell, model)
    if not path.is_file():
        raise StageError(f"No existe {path}: ejecute antes la etapa 'nowcast'.")
    table = pd.read_parquet(path)
    first = data.base.starts[data.day(EVALUATION[0])]
    saved_at, wanted = (pd.DatetimeIndex(stamps).as_unit("ns").asi8  # Parquet puede cambiar la unidad de tiempo
                        for stamps in (table["timestamp_utc"], data.base.index[first:]))
    if not np.array_equal(saved_at, wanted):
        raise StageError(f"{path.name} no cubre las mismas decisiones: ejecute de nuevo la etapa 'nowcast'.")
    return np.vstack([np.zeros((first, len(HORIZONS))), table[HORIZON_COLUMNS].to_numpy()])


# ---------------------------------------------------------------------------
# Despacho
# ---------------------------------------------------------------------------
Task = Tuple[IntradayRunSpec, Optional[IntradayForecaster]]


def dispatch_tasks(args: argparse.Namespace, frozen: Frozen, markets: Dict[str, Market],
                   cells: Dict[Cell, CellData]) -> List[Task]:
    """Corridas del holdout: MPC, su versión horaria sin desfase, y reactivo consciente del desgaste."""
    out: List[Task] = []
    for cell, model in nowcast_jobs(frozen):
        data, market = cells[cell], markets[cell.node]
        source = IntradayForecaster(model, data.base, load_corrections(args, cell, model, data))
        sha256 = intraday_fingerprint(data.base, load_corrections(args, cell, model, data))
        for rrep in RREPS:
            out.append((spec_for(cell, HOLDOUT, rrep, model, market, sha256), source))
            if model == frozen.winner and cell.lag == 0:
                out.append((spec_for(cell, HOLDOUT, rrep, model + HOURLY, market, sha256, near_hours=0), source))
    out += [(spec_for(cell, HOLDOUT, rrep, REACTIVE_WEAR, markets[cell.node]), None)
            for cell, rrep in product(cells, RREPS)]
    return out


def pilot_tasks(args: argparse.Namespace, frozen: Frozen, markets: Dict[str, Market],
                cells: Dict[Cell, CellData]) -> List[Task]:
    """Corridas del piloto estocástico, sin desfase."""
    out: List[Task] = []
    for cell, data in cells.items():
        if cell.lag == 0:
            corrections = load_corrections(args, cell, frozen.winner, data)
            source = ScenarioNowcaster(PILOT, data.base, corrections, data.prices, frozen.donors,  # type: ignore
                                       N_SCENARIOS, data.day(EVALUATION[0]))
            sha256 = digest([intraday_fingerprint(data.base, corrections), frozen.donors, N_SCENARIOS])
            out += [(spec_for(cell, HOLDOUT, rrep, f"{PILOT}_{weight:.1f}", markets[cell.node], sha256,
                              risk_weight=weight, n_scenarios=N_SCENARIOS), source)
                    for rrep, weight in product(RREPS, RISK_WEIGHTS)]
    return out


def run_tasks(args: argparse.Namespace, workers: Workers, title: str, build: Callable[..., List[Task]]) -> None:
    """Optimiza y liquida cada corrida pendiente; quedan en el mismo formato que las fases anteriores."""
    frozen, markets = load_frozen(args), load_markets(args, HOLDOUT[1])
    folder = args.output_dir / "despachos"
    tasks = build(args, frozen, markets, load_cells(args, markets, HOLDOUT[1]))
    pending = [task for task in tasks if not (args.resume and all(
        is_complete(folder, stem, task[0].identity(resolution)) for resolution, stem in run_stems(task[0]).items()))]
    pending.sort(key=lambda task: task[1] is None)  # las largas primero, para no terminar esperando una sola
    print(f"{title}: {len(tasks)} corridas, {len(tasks) - len(pending)} ya completas", flush=True)
    started = time.perf_counter()

    def report(number: int, result: Dict[str, Any]) -> None:
        spec = pending[number][0]
        print(f"  {Cell(spec.node, spec.info_lag_hours).label:<14}{spec.replacement_cost_usd_per_mwh / 1e3:>4.0f}k "
              f"{spec.model:<20} neto {result['summary']['neto_usd_mw_yr'] / 1e3:6.1f} mil USD/MW-año  "
              f"({time.perf_counter() - started:.0f} s)", flush=True)

    workers.run(run_and_save, [
        (spec, markets[spec.node].quarter, markets[spec.node].hourly, folder, run_stems(spec), source)
        for spec, source in pending
    ], report)


def stage_dispatch(args: argparse.Namespace, workers: Workers) -> None:
    """Control reactivo y MPC en el holdout."""
    run_tasks(args, workers, "Despacho", dispatch_tasks)


def stage_pilot(args: argparse.Namespace, workers: Workers) -> None:
    """MPC con escenarios centrados y aversión al riesgo."""
    run_tasks(args, workers, "Piloto estocástico", pilot_tasks)


def stochastic_runs(
    args: argparse.Namespace, markets: Dict[str, Market]
) -> Tuple[List[Tuple[Any, Dict[str, str]]], Dict[Tuple[str, int, str], str]]:
    """Despachos de la Fase 4B.2 que sirven de referencia: neutral y con la aversión elegida en cada celda."""
    import analyze_phase4b3 as report
    import run_phase4b2 as stochastic

    previous = argparse.Namespace(**{**vars(args), "output_dir": args.phase4b2_dir})
    frozen = stochastic.load_frozen(previous)
    names = {}
    for cell, chosen in frozen.cells.items():
        names[cell.node, cell.lag, stochastic.run_name(0.0)] = report.NEUTRAL
        if chosen.risk_weight > 0.0:
            names[cell.node, cell.lag, stochastic.run_name(chosen.risk_weight)] = report.AVERSE
    runs = [(spec, run_stems(spec)) for spec, _ in stochastic.dispatch_specs(previous, frozen, markets)
            if (spec.node, spec.info_lag_hours, spec.model) in names]
    return runs, names


def stage_report(args: argparse.Namespace, workers: Workers) -> None:
    """Tablas, tests y figuras contra las fases anteriores."""
    import analyze_phase4b3 as report
    from run_phase4b2 import inherited_runs

    frozen, markets = load_frozen(args), load_markets(args, HOLDOUT[1])
    cells = load_cells(args, markets, HOLDOUT[1])
    own = [(spec, run_stems(spec)) for build in (dispatch_tasks, pilot_tasks)
           for spec, _ in build(args, frozen, markets, cells)]
    averse, names = stochastic_runs(args, markets)
    paths = report.saved_runs(
        args.phase4a_dir, args.phase4b1_dir / "despachos", args.phase4b2_dir / "despachos",
        args.output_dir / "despachos", inherited_runs(args, markets), averse, names, own)
    nowcasts = {(cell.node, cell.lag): report.NowcastCell(data.base, data.prices, {
        model: load_corrections(args, cell, model, data) for each, model in nowcast_jobs(frozen) if each == cell})
        for cell, data in cells.items()}
    study, folder = report.load_study(paths, frozen.winner), args.output_dir / "informe"
    tables = report.report_tables(study, nowcasts, Sampler(BLOCK, REPLICAS, SEED))
    summary = {
        "parametros": {"bootstrap": "estacionario (Politis y Romano, 1994)", "bloque_medio_dias": BLOCK,
                       "replicas": REPLICAS, "semilla": SEED, "holdout": [day.isoformat() for day in HOLDOUT],
                       "control_sha256": frozen.sha256},
        "congelado": json.loads((args.output_dir / FROZEN).read_text(encoding="utf-8")),
        "tablas": {name: summary_records(table) for name, table in tables.items()},
    }
    save_tables(tables, folder, {folder / "resumen.json": json_writer(summary)})
    report.print_report(tables, frozen.winner)
    try:
        import phase4b3_figures as figures
    except ImportError as exc:
        print(f"[AVISO] Sin figuras: {exc}. Requieren matplotlib.")
        return
    drawn = figures.draw(figures.figures(frozen.winner, RREPS), tables, folder)
    print(f"\n  {len(tables)} tablas y {len(drawn)} figuras en {folder}", flush=True)


# ---------------------------------------------------------------------------
# Programa
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    """Interpreta y valida los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Control intradiario a 15 min y valor de la latencia (Fase 4B.3).")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES), metavar="ETAPA",
                        help=f"Opciones: {', '.join(STAGES)}.")
    parser.add_argument("--jobs", type=int, default=8, help="Procesos en paralelo (defecto %(default)s).")
    parser.add_argument("--resume", action="store_true", help="Omitir lo ya guardado con los mismos parámetros.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    for phase in ("4a", "4b1", "4b2"):
        parser.add_argument(f"--phase{phase}-dir", type=Path, default=ROOT / "results" / f"phase{phase}")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "phase4b3")
    args = parser.parse_args(argv)
    if not 1 <= args.jobs <= MAX_JOBS:
        parser.error(f"--jobs debe estar entre 1 y {MAX_JOBS}.")
    args.stages = [stage for stage in STAGES if stage in args.stages]
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ejecuta las etapas pedidas; 0 si terminaron, 1 si se interrumpió, 2 por datos o etapas faltantes."""
    args = parse_args(argv)
    run: Dict[str, Callable[[argparse.Namespace, Workers], None]] = {
        "seleccion": stage_selection, "nowcast": stage_nowcast, "despacho": stage_dispatch, "piloto": stage_pilot,
        "informe": stage_report,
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
