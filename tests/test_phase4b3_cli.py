"""Pruebas de ``scripts/run_phase4b3.py`` de punta a punta: selección, nowcast, despacho, piloto e informe.

Usa dos barras inventadas, ventanas de pocos días, dos desfases y un desgaste de 4 tramos; el resto es el código real,
incluidas las corridas de las fases 4A, 4B.1 y 4B.2 de las que parte.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, NamedTuple

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("lightgbm")

import analyze_phase4b1 as point_report
import analyze_phase4b2 as stochastic_report
import analyze_phase4b3 as report
import run_phase4a_baselines as baselines
import run_phase4b1 as point_cli
import run_phase4b2 as stochastic_cli
import run_phase4b3 as cli
from backtest import intraday_selection, scenario_selection
from backtest.baseline_runs import ORACLE, REACTIVE, RunSpec
from backtest.diagnostics import WINDOWS
from backtest.inference import mean_test
from data.cen_loader import save_processed_parquet
from data.schema import CMG_COLUMN, local_day_start_utc
from forecasting import boosting, intraday, lear, scenarios
from forecasting.learned import BoostingConfig, LearConfig
from forecasting.nowcast import NowcastConfig
from forecasting.scenarios import ScenarioConfig
from tests.test_forecasting import ONE_DAY, day, local_market
from tests.test_phase4b1_cli import coarse
from tests.test_phase4b2_cli import altered_copy

NODES = cli.NODES
VALID, EVAL, HOLD = ((day(first), day(last)) for first, last in (
    ("2025-06-02", "2025-06-09"), ("2025-06-08", "2025-06-09"), ("2025-06-10", "2025-06-12")))
SAVED = (day("2025-06-09"), day("2025-06-13"))  # rango de la Fase 4A: contiene al holdout
CONFIGS = (NowcastConfig(16, 7, 28), NowcastConfig(16, 7, 1))
SCENARIOS = ScenarioConfig("lgbm_q_schaake", conformal_days=None, block_hours=24, size=20)


class Project(NamedTuple):
    """Proyecto sintético ya ejecutado."""

    folder: Path
    run: Callable[..., int]

    @property
    def output(self) -> Path:
        return self.folder / "out"

    def frozen(self, output: str = "out") -> Dict[str, Any]:
        return dict(json.loads((self.folder / output / cli.FROZEN).read_text(encoding="utf-8")))


def patch_everything(patch: pytest.MonkeyPatch) -> None:
    """Ventanas cortas y modelos livianos en todos los módulos de la cadena."""
    values = {"VALIDATION": VALID, "HOLDOUT": HOLD, "RREPS": (100_000.0,), "EVALUATION": EVAL, "REPLICAS": 100}
    for module in (point_cli, point_report, stochastic_cli, stochastic_report, cli, report):
        for name, value in values.items():
            if hasattr(module, name):
                patch.setattr(module, name, value)
    patch.setattr(point_cli, "LAGS", (0, 24))
    patch.setattr(stochastic_cli, "LAGS", (0,))
    patch.setattr(stochastic_cli, "COVERED", (EVAL[0], HOLD[1]))
    patch.setattr(stochastic_cli, "RISK_WEIGHTS", (0.0, 0.2))
    patch.setattr(stochastic_cli, "GENERATORS", ("lgbm_q_schaake",))
    for module in (cli, report, intraday_selection):
        patch.setattr(module, "LAGS", (0, 1))
    patch.setattr(cli, "CONTROL_LAGS", (0,))
    patch.setattr(cli, "DECAYS", ("geometrico", "nivel_y_pico"))
    patch.setattr(cli, "NOWCASTS", CONFIGS)
    patch.setattr(cli, "N_SCENARIOS", 2)  # solo hay dos días con correcciones antes del holdout
    patch.setattr(cli, "RISK_WEIGHTS", (0.3,))
    patch.setattr(cli, "DONORS", ("recientes", "nivel"))
    patch.setattr(report, "OLD_LAGS", (0,))
    patch.setattr(report, "MIN_ENERGY_MWH", 0.0)
    patch.setattr(stochastic_report, "HAC", 1)
    patch.setattr(scenario_selection, "HAC_LAGS", 0)
    patch.setattr(scenarios, "MIN_HISTORY_DAYS", 3)
    patch.setattr(scenarios, "MIN_DONORS", 2)
    patch.setattr(boosting, "TREES", 5)
    patch.setattr(lear, "PENALTY_GRID", np.array([0.6, 0.2]))
    patch.setitem(WINDOWS, "861d", SAVED)
    patch.setattr(RunSpec, "degradation", coarse)


def previous_phases(folder: Path) -> None:
    """Corridas de las fases 4A, 4B.1 y 4B.2 con sus propios comandos y configuraciones escritas a mano."""
    common = ["--start-eval", str(SAVED[0]), "--end-eval", str(SAVED[1]), "--rreps", "100000",
              "--data-dir", str(folder), "--output-dir", str(folder / "4a")]
    assert baselines.main([*common, "--resolutions", "15min", "--models", ORACLE, "sma_7d", REACTIVE]) == 0
    assert baselines.main([*common, "--resolutions", "1h", "--models", ORACLE]) == 0
    configs = {"lear": LearConfig("asinh+duan", None, "bic", False), "lgbm": BoostingConfig("crudo", None, "l2", 7)}
    (folder / "4b1").mkdir()
    (folder / "4b1" / point_cli.FROZEN).write_text(json.dumps({"modelo_puntual": "ensemble", "configuraciones": [
        {"node": node, "lag": lag, **{name: point_cli.config_to_dict(config) for name, config in configs.items()}}
        for node in NODES for lag in (0, 24)]}), encoding="utf-8")
    assert point_cli.main(["--jobs", "1", "--data-dir", str(folder), "--benchmark-dir", str(folder / "4a"),
                           "--output-dir", str(folder / "4b1"), "--stages", "pronosticos", "despacho"]) == 0
    (folder / "4b2").mkdir()
    (folder / "4b2" / stochastic_cli.FROZEN).write_text(json.dumps({"generador": "lgbm_q_schaake", "celdas": [
        {"node": node, "lag": 0, "estrato": "ninguno", "hojas": 7, "conformal": vars(SCENARIOS),
         "lambda_referencia": 0.2} for node in NODES]}), encoding="utf-8")
    assert stochastic_cli.main(["--jobs", "1", "--data-dir", str(folder), "--phase4a-dir", str(folder / "4a"),
                                "--phase4b1-dir", str(folder / "4b1"), "--output-dir", str(folder / "4b2"),
                                "--stages", "escenarios", "despacho"]) == 0


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Project]:
    folder = tmp_path_factory.mktemp("fase4b3")
    for node, seed in zip(NODES, (1, 2)):
        prices = local_market(day("2025-04-06"), SAVED[1], seed=seed, floor=0.0).assign(node=node)
        save_processed_parquet(prices, folder / f"{node}_15min.parquet", "15min")
    with pytest.MonkeyPatch.context() as patch:
        patch_everything(patch)
        previous_phases(folder)

        def run(*extra: str, output: str = "out") -> int:
            return int(cli.main(["--jobs", "1", "--data-dir", str(folder), "--phase4a-dir", str(folder / "4a"),
                                 "--phase4b1-dir", str(folder / "4b1"), "--phase4b2-dir", str(folder / "4b2"),
                                 "--output-dir", str(folder / output), *extra]))

        assert run("--stages", "seleccion", "nowcast", "despacho", "piloto") == 0
        yield Project(folder, run)


# ---------------------------------------------------------------------------
# Selección y nowcast
# ---------------------------------------------------------------------------
def test_selection_freezes_what_its_tables_say(project: Project) -> None:
    frozen = project.frozen()
    assert frozen["protocolo"]["datos_hasta"] == "2025-06-09" and frozen["controlador"] in cli.CONTROLLERS
    assert [(cell["node"], cell["lag"]) for cell in frozen["celdas"]] == [(n, lag) for n in NODES for lag in (0, 1)]
    nets = pd.read_csv(project.output / "seleccion" / "neto_candidatos.csv")
    names = ["geometrico", "nivel_y_pico", "lgbm_16q_28d", "lgbm_16q_1d"]
    boosted = f"lgbm_16q_{frozen['lightgbm']['recalibration_days']}d"
    assert set(nets["candidato"]) == set(names)
    counts = nets.groupby("candidato").size()
    assert counts["geometrico"] == counts["nivel_y_pico"] == counts[boosted] == 4 and counts.sum() == 14
    for cell in frozen["celdas"]:
        assert np.shape(cell["pesos_nivel_y_pico"]) == (len(intraday.HORIZONS), 2)
        assert (cell["phi_por_cuarto"] is not None) == (frozen["decaimiento"] == "geometrico")
    donors = pd.read_csv(project.output / "seleccion" / "donantes.csv")
    assert frozen["piloto"]["donantes"] in set(donors["donantes"]) and (donors["crps_ingreso_usd_mw"] >= 0.0).all()


def test_the_holdout_never_reaches_the_selection(project: Project) -> None:
    """Con precios, pronósticos y realizados del holdout alterados, el archivo congelado es idéntico byte a byte."""
    inputs = altered_copy(project, "alterado", HOLD[0])  # type: ignore[arg-type]
    assert project.run("--stages", "seleccion", *inputs, output="otra") == 0
    a, b = ((project.folder / name / cli.FROZEN).read_bytes() for name in ("out", "otra"))
    assert a == b


def test_future_prices_never_reach_the_nowcast(project: Project) -> None:
    """Alterar todo desde un cuarto de hora no cambia ninguna corrección emitida hasta ese cuarto más el desfase."""
    folder = project.folder / "futuro"
    folder.mkdir()
    since = local_day_start_utc(HOLD[0] + ONE_DAY) + pd.Timedelta(hours=9, minutes=15)
    for node in NODES:
        prices = pd.read_parquet(project.folder / f"{node}_15min.parquet")
        changed = prices[CMG_COLUMN].where(prices.index < since, 777.0 - prices[CMG_COLUMN])
        save_processed_parquet(prices.assign(**{CMG_COLUMN: changed}), folder / f"{node}_15min.parquet", "15min")
    (project.folder / "causal").mkdir()
    shutil.copy(project.output / cli.FROZEN, project.folder / "causal")
    assert project.run("--stages", "nowcast", "--data-dir", str(folder), output="causal") == 0
    winner = project.frozen()["controlador"]
    for node in NODES:
        for lag, model in ((0, "mpc_ar_da"), (0, "mpc_lgbm_now"), (1, winner)):
            a, b = (pd.read_parquet(cli.nowcast_path(project.folder / name, cli.Cell(node, lag), model))
                    .set_index("timestamp_utc") for name in ("out", "causal"))
            known = a.index <= since + pd.Timedelta(hours=lag)
            assert np.array_equal(a[known], b[known]) and not np.array_equal(a[~known], b[~known])


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def saved_daily(project: Project, node: str, lag: int, model: str) -> pd.DataFrame:
    """Serie diaria guardada de un modelo del informe."""
    folder, span, resolution, name = project.output / "despachos", HOLD, "15min", model
    if model in ("sma_7d", REACTIVE, "techo_15min", "techo_1h"):
        folder, span = project.folder / "4a", SAVED
        name = ORACLE if model.startswith("techo") else model
        resolution = "1h-to-15min" if model == "techo_1h" else "15min"
    elif model in ("lear", "lgbm", "ensemble"):
        folder, resolution = project.folder / "4b1" / "despachos", "1h-to-15min"
    elif model.startswith("estoc"):
        folder, resolution = project.folder / "4b2" / "despachos", "1h-to-15min"
        name = {"estoc_neutral": "estoc_0.0", "estoc_cvar": "estoc_0.2"}[model]
    first, last = (f"{date:%Y%m%d}" for date in span)
    stem = f"{node}_{first}_{last}_nmc_xu2018_rrep100k_lag{lag}h_{resolution}_{name}_daily.parquet"
    return pd.read_parquet(folder / stem).set_index("date").loc[f"{HOLD[0]}":f"{HOLD[1]}"]


def test_report_matches_the_saved_runs(project: Project, monkeypatch: pytest.MonkeyPatch,
                                       capsys: pytest.CaptureFixture) -> None:
    figures = pytest.importorskip("phase4a_figures", reason="matplotlib es opcional")
    monkeypatch.setitem(figures.STYLE, "savefig.dpi", 40)
    assert project.run("--stages", "informe") == 0
    printed, folder, winner = capsys.readouterr().out, project.output / "informe", project.frozen()["controlador"]
    assert "VALOR DE LA TELEMETRÍA" in printed and len(list(folder.glob("*.png"))) == 6
    tables = {path.stem: pd.read_csv(path) for path in folder.glob("*.csv")}
    economics = tables["i1_economia"]
    assert {winner, f"{winner}_1h", "mpc_resid_boot_0.3", "reactive_rrep", "estoc_cvar", "techo_15min"} <= set(
        economics["model"])

    def net(node: str, lag: int, model: str) -> np.ndarray:
        return saved_daily(project, node, lag, model)["pnl_daily_net_usd"].to_numpy() / 10.0

    for row in economics.itertuples():
        own, days = net(row.node, row.lag, row.model), saved_daily(project, row.node, row.lag, row.model)
        top = net(row.node, 0, "techo_15min")
        assert row.neto_usd_mw_yr == pytest.approx(own.mean() * 365.0, rel=1e-8, abs=1e-6)
        assert row.cvar90_usd_mw_dia == pytest.approx(own.min(), rel=1e-8, abs=1e-8)
        assert row.captura_pct == pytest.approx(100.0 * own.sum() / top.sum(), rel=1e-8, abs=1e-8)
        assert row.desgaste_usd_mw_yr == pytest.approx(days["desgaste_usd"].mean() * 36.5, rel=1e-8, abs=1e-8)
        assert row.efc_por_anio == pytest.approx(days["efc_approx"].mean() * 365.0, rel=1e-8, abs=1e-8)
    for row in tables["i2_valor_telemetria"].itertuples():
        gap = net(row.node, 0, row.model) - net(row.node, row.lag, row.model)
        assert row.dif_neto_usd_mw_yr == pytest.approx(gap.mean() * 365.0, rel=1e-8, abs=1e-6)
    for row in tables["i4_tests_pareados"].itertuples():
        if row.node == "ambas":
            a, b = (net(node, row._5, side.split()[1]) for node, side in zip(NODES, (row.A, row.B)))
        else:
            a, b = net(row.node, row._5, row.A), net(row.node, row._7, row.B)
        assert row.dif_neto_usd_mw_yr == pytest.approx((a - b).mean() * 365.0, rel=1e-8, abs=1e-6)
        test = mean_test(10.0 * (a - b), 1)
        assert test is None or row.p_hac14 == pytest.approx(test.p_value, rel=1e-6)
    assert {"contra day-ahead", "contra tiempo real", "solo respetar R_rep", "entre nowcasts", "prima sub-horaria",
            "piloto con riesgo", "P.MONTT contra CRUCERO"} == set(tables["i4_tests_pareados"]["familia"])
    for row in tables["i3_cierre_evpi"].itertuples():
        base = net(row.node, 0, "estoc_neutral")
        top = net(row.node, 0, "techo_1h" if "Fase" in row.alcance else "techo_15min")
        gain = net(row.node, row.lag, winner) - base
        assert row.cerrado_pct == pytest.approx(100.0 * gain.sum() / (top - base).sum(), rel=1e-8, abs=1e-7)
    for row in tables["i8_riesgo_retorno"].itertuples():
        ratios = []
        for node, shown in zip(NODES, (row.pmontt, row.crucero)):
            own = net(node, row.lag, row.model)
            risk = -own.min() if row.medida == "neto_por_cvar90" else own.std()
            ratios.append(own.mean() / risk if risk > 0.0 else np.copysign(np.inf, own.mean()))
            assert shown == pytest.approx(ratios[-1], rel=1e-8, nan_ok=True)
        with np.errstate(invalid="ignore"):  # infinito menos infinito
            gap = float(np.subtract(*ratios))
        assert row.pmontt_menos_crucero == pytest.approx(gap, rel=1e-7, nan_ok=True)
    errors = tables["i6_error_nowcast"]
    for node in NODES:
        path = next((project.output / "despachos").glob(f"{node}*lag0h_15min_{winner}_dispatch.parquet"))
        ledger = pd.read_parquet(path)
        mae = (ledger["forecast_usd_mwh"] - ledger[CMG_COLUMN]).abs().mean()
        row = errors[(errors["node"] == node) & (errors["lag"] == 0) & (errors["model"] == winner)
                     & (errors["cuartos"] == 1)]
        assert row["mae_usd_mwh"].iloc[0] == pytest.approx(mae, rel=1e-9)


def test_net_per_dollar_of_risk_is_infinite_without_risk() -> None:
    ratios = report.per_risk(np.array([365.0, 365.0, -730.0, -365.0]), np.array([2.0, -1.0, 4.0, 0.0]))
    assert np.array_equal(ratios, [0.5, np.inf, -0.5, -np.inf])
    assert report.per_risk(365.0, 1e-9) > 1e8 and report.per_risk(365.0, 0.0) == np.inf


def test_late_prices_are_compared_with_a_day_ahead_plan_that_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    """Con 1 h y 6 h de desfase el rival factible es el ensemble de 24 h; el de 0 h queda como referencia exigente."""
    monkeypatch.setattr(report, "LAGS", (0, 1, 6, 24))
    monkeypatch.setattr(report, "OLD_LAGS", (0, 24))
    study = report.Study({report.NET: pd.DataFrame(columns=pd.MultiIndex.from_tuples(
        [], names=["node", "rrep", "lag", "model"]))}, pd.DataFrame(), "mpc_ar_da")
    pairs = [(lag, known) for family, best, lag, rival, known in report.comparisons(study)
             if family == "contra day-ahead" and rival == "ensemble"]
    assert pairs == [(0, 0), (1, 0), (1, 24), (6, 0), (6, 24), (24, 24)]


# ---------------------------------------------------------------------------
# Reanudación
# ---------------------------------------------------------------------------
def test_resume_only_repeats_what_changed(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[str] = []
    for name in ("validation_run", "nowcast_block", "observe", "run_and_save"):
        original = getattr(cli, name)
        monkeypatch.setattr(cli, name, lambda *args, _f=original, _n=name: (calls.append(_n), _f(*args))[1])
    copied = project.folder / "copia"
    shutil.copytree(project.output, copied)
    everything = ("--resume", "--stages", "seleccion", "nowcast", "despacho", "piloto")
    assert project.run(*everything, output="copia") == 0 and calls == []

    cli.nowcast_path(copied, cli.Cell(NODES[1], 0), "mpc_ar_da").with_suffix(".json").unlink()
    assert project.run(*everything, output="copia") == 0
    assert calls == ["observe"], "la corrección repetida es idéntica: su despacho sigue vigente"

    calls.clear()
    content = project.frozen("copia")
    content["celdas"][0]["pesos_nivel_y_pico"][0][0] += 0.01
    (copied / cli.FROZEN).write_text(json.dumps(content), encoding="utf-8")
    assert project.run("--resume", "--stages", "nowcast", "despacho", output="copia") == 0
    assert "observe" in calls and "run_and_save" in calls


def test_stages_ask_for_what_they_need(project: Project, capsys: pytest.CaptureFixture) -> None:
    for stage in ("nowcast", "despacho", "piloto", "informe"):
        assert project.run("--stages", stage, output="vacia") == 2
        assert "ejecute antes la etapa 'seleccion'" in capsys.readouterr().out
    assert project.run("--stages", "seleccion", "--phase4b1-dir", str(project.folder / "nada"), output="vacia") == 2
    assert "run_phase4b1.py" in capsys.readouterr().out
    assert not (project.folder / "vacia").exists()
    with pytest.raises(SystemExit):
        cli.parse_args(["--jobs", "0"])
    assert cli.parse_args(["--stages", "informe", "seleccion"]).stages == ["seleccion", "informe"]
