"""Pruebas de ``scripts/run_phase4b1.py`` de punta a punta: selección, pronósticos, despacho, informe y ``--resume``.

Usa dos barras inventadas, ventanas de pocos días, grillas mínimas y un desgaste de 4 tramos; el resto es el código
real, incluidos los MILP. Los baselines de la Fase 4A también se generan con su propio script.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Tuple

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("lightgbm")

import analyze_phase4b1 as report
import run_phase4a_baselines as baselines
import run_phase4b1 as cli
from backtest import model_selection
from backtest.baseline_runs import HELD, ORACLE, REACTIVE, RunSpec
from backtest.diagnostics import WINDOWS
from backtest.inference import mean_test
from data.cen_loader import save_processed_parquet
from data.schema import CMG_COLUMN, local_day_start_utc
from forecasting import boosting, lear
from forecasting.learned import BoostingConfig, LearConfig
from optimization.degradation import nmc_xu2018
from tests.test_forecasting import ONE_DAY, day, local_market

NODES = cli.NODES
VALID, HOLD = (day("2025-06-02"), day("2025-06-04")), (day("2025-06-05"), day("2025-06-09"))
SAVED = (day("2025-06-04"), day("2025-06-10"))  # rango de la Fase 4A: contiene al holdout
GRIDS = {
    "lear": (LearConfig("asinh+sinh", None, "bic", False), LearConfig("asinh+duan", None, "bic", False)),
    "lgbm": (BoostingConfig("crudo", None, "huber", 7), BoostingConfig("asinh+duan", None, "l2", 7)),
}
LEARNED = ("lear", "lgbm", "ensemble")


class Project(NamedTuple):
    """Proyecto sintético ya ejecutado."""

    folder: Path
    run: Callable[..., int]

    @property
    def output(self) -> Path:
        return self.folder / "out"


def coarse(spec: RunSpec) -> Any:
    return nmc_xu2018(replacement_cost_usd_per_mwh=spec.replacement_cost_usd_per_mwh, n_segments=4)


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Project]:
    folder = tmp_path_factory.mktemp("fase4b1")
    for node, seed in zip(NODES, (1, 2)):
        prices = local_market(day("2025-04-06"), SAVED[1], seed=seed, floor=0.0).assign(node=node)
        save_processed_parquet(prices, folder / f"{node}_15min.parquet", "15min")
    with pytest.MonkeyPatch.context() as patch:
        for module in (cli, report):
            patch.setattr(module, "VALIDATION", VALID)
            patch.setattr(module, "HOLDOUT", HOLD)
            patch.setattr(module, "LAGS", (0,))
            patch.setattr(module, "RREPS", (100_000.0,))
        patch.setattr(model_selection, "HAC_LAGS", 1)
        patch.setattr(report, "HAC_LAGS", (0, 1))
        patch.setitem(WINDOWS, "861d", SAVED)
        patch.setattr(cli, "GRIDS", GRIDS)
        patch.setattr(cli, "REPLICAS", 100)
        patch.setattr(RunSpec, "degradation", coarse)
        patch.setattr(boosting, "TREES", 5)
        patch.setattr(lear, "PENALTY_GRID", np.array([0.6, 0.2]))

        def run(*extra: str, output: str = "out") -> int:
            return int(cli.main(["--jobs", "1", "--data-dir", str(folder), "--benchmark-dir", str(folder / "4a"),
                                 "--output-dir", str(folder / output), *extra]))

        common = ["--start-eval", str(SAVED[0]), "--end-eval", str(SAVED[1]), "--rreps", "100000",
                  "--data-dir", str(folder), "--output-dir", str(folder / "4a")]
        assert baselines.main([*common, "--resolutions", "1h", "--models", ORACLE, "sma_7d", "dow_4w", REACTIVE]) == 0
        assert baselines.main([*common, "--resolutions", "15min", "--models", ORACLE, "sma_7d"]) == 0
        assert run("--stages", "seleccion", "pronosticos", "despacho") == 0
        yield Project(folder, run)


def table(project: Project, node: str, model: str, freq: str = "1h", span: Tuple[Any, Any] = HOLD) -> pd.DataFrame:
    return pd.read_parquet(cli.forecast_path(project.output, cli.Cell(node, 0), model, freq, span))


def daily(folder: Path, node: str, model: str, resolution: str, span: Tuple[Any, Any]) -> pd.DataFrame:
    first, last = (f"{date:%Y%m%d}" for date in span)
    name = f"{node}_{first}_{last}_nmc_xu2018_rrep100k_lag0h_{resolution.replace('->', '-to-')}_{model}_daily.parquet"
    days = pd.read_parquet(folder / name).set_index("date")
    return days.loc[f"{HOLD[0]}":f"{HOLD[1]}"]


# ---------------------------------------------------------------------------
# Selección
# ---------------------------------------------------------------------------
def test_selection_freezes_the_rule_and_the_configurations(project: Project) -> None:
    frozen = json.loads((project.output / cli.FROZEN).read_text(encoding="utf-8"))
    assert frozen["protocolo"]["datos_hasta"] == "2025-06-04" and frozen["protocolo"]["rrep_usd_mwh"] == 100_000.0
    assert [(row["node"], row["lag"]) for row in frozen["configuraciones"]] == [(node, 0) for node in NODES]
    for row in frozen["configuraciones"]:
        assert row["lear"]["recalibration_days"] == 1 and row["lgbm"]["recalibration_days"] == 7
        for family in GRIDS:
            unit = json.loads((project.output / "seleccion" / f"{row['node']}_lag0h_{family}.json").read_text("utf-8"))
            assert len(unit["resultados"]) == 2
            passing = [n for n, result in enumerate(unit["resultados"]) if result["pasa_filtro"]]
            assert unit["elegida"] == max(passing, key=lambda n: unit["resultados"][n]["neto_usd_mw_yr"])
            chosen = cli.config_to_dict(GRIDS[family][unit["elegida"]])
            assert {**chosen, "recalibration_days": row[family]["recalibration_days"]} == row[family]
    comparison = pd.read_csv(project.output / "seleccion" / "recalibracion_y_ensemble.csv")
    assert comparison["modelo"].tolist() == ["lear", "lear", "lgbm", "lgbm", "ensemble"] * 2
    assert frozen["modelo_puntual"] in LEARNED


def test_the_holdout_never_reaches_the_selection(project: Project) -> None:
    """Con todos los precios del holdout alterados, el archivo congelado es idéntico byte a byte."""
    altered = project.folder / "alterado"
    altered.mkdir()
    for node in NODES:
        prices = pd.read_parquet(project.folder / f"{node}_15min.parquet")
        future = prices.index >= local_day_start_utc(HOLD[0])
        assert future.sum() == 96 * 6
        changed = prices.assign(**{CMG_COLUMN: prices[CMG_COLUMN].where(~future, 777.0 - prices[CMG_COLUMN])})
        save_processed_parquet(changed, altered / f"{node}_15min.parquet", "15min")
    assert project.run("--stages", "seleccion", "--data-dir", str(altered), output="otra") == 0
    a, b = ((project.folder / name / cli.FROZEN).read_bytes() for name in ("out", "otra"))
    assert a == b


# ---------------------------------------------------------------------------
# Pronósticos
# ---------------------------------------------------------------------------
def test_forecast_tables_hold_residuals_and_the_official_cut(project: Project) -> None:
    rolling = (VALID[0], HOLD[1])
    for node in NODES:
        prices = pd.read_parquet(project.folder / f"{node}_15min.parquet")[CMG_COLUMN]
        for model in LEARNED:
            whole, cut = (table(project, node, model, span=span) for span in (rolling, HOLD))
            assert whole["decision_date"].nunique() == 8 and cut["decision_date"].nunique() == 5
            inside = whole[whole["decision_date"] >= pd.Timestamp(HOLD[0])].reset_index(drop=True)
            pd.testing.assert_frame_equal(inside, cut)
            hourly = prices.groupby(prices.index.floor("h")).mean()
            assert np.allclose(cut["actual_usd_mwh"], hourly.loc[cut["timestamp_utc"]])
            assert np.allclose(cut["residual_usd_mwh"], cut["actual_usd_mwh"] - cut["forecast_usd_mwh"])
        parts = [table(project, node, model)["forecast_usd_mwh"] for model in ("lear", "lgbm")]
        assert np.allclose(table(project, node, "ensemble")["forecast_usd_mwh"], (parts[0] + parts[1]) / 2)


def test_ablations_change_only_what_they_should(project: Project) -> None:
    best = json.loads((project.output / cli.FROZEN).read_text(encoding="utf-8"))["modelo_puntual"]
    for node in NODES:
        base, crossed = (table(project, node, model)["forecast_usd_mwh"] for model in (best, f"{best}_cruzado"))
        assert len(base) == len(crossed) and np.abs(base - crossed).max() > 1e-3
        native = table(project, node, best, "15min")
        assert len(native) == 4 * len(base)
        spread = native.groupby(native["timestamp_utc"].dt.floor("h"))["forecast_usd_mwh"].std()
        assert (spread > 1e-6).mean() > 0.5, "el modelo nativo debe distinguir los cuartos de una hora"


# ---------------------------------------------------------------------------
# Despacho e informe
# ---------------------------------------------------------------------------
def test_report_matches_the_saved_runs(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    figures = pytest.importorskip("phase4b1_figures", reason="matplotlib es opcional")
    monkeypatch.setitem(figures.STYLE, "savefig.dpi", 40)
    assert project.run("--stages", "informe") == 0
    folder = project.output / "informe"
    assert {path.stem for path in folder.glob("*.png")} == {name for name, _ in figures.REPORT_FIGURES}
    economics, tests, forecasts = (pd.read_csv(folder / f"{name}.csv")
                                   for name in ("t2_economia", "t3_tests_pareados", "t1_pronostico"))
    net: Dict[Tuple[str, str, str], pd.Series] = {}
    for row in economics.itertuples():
        old = row.model in (ORACLE, "sma_7d", "dow_4w", REACTIVE)
        days = daily(*((project.folder / "4a",) if old else (project.output / "despachos",)), row.node, row.model,
                     row.resolution, SAVED if old else HOLD)
        own = net[row.node, row.model, row.resolution] = days["pnl_daily_net_usd"]
        assert len(own) == 5
        assert row.neto_usd_mw_yr == pytest.approx(own.sum() / 10.0 * 8760.0 / 120.0, rel=1e-9)
        assert row.margen_usd_mwh == pytest.approx(
            days["pnl_daily_gross_usd"].sum() / days["energy_discharged_mwh"].sum(), rel=1e-9)
        parts = (row.regret_energia_usd_mw_yr, row.regret_timing_usd_mw_yr, row.regret_desgaste_usd_mw_yr)
        assert sum(parts) == pytest.approx(row.regret_total_usd_mw_yr, rel=1e-8, abs=1e-6)
    for row in economics.itertuples():
        ceiling = net[row.node, ORACLE, row.resolution]
        assert row.captura_pct == pytest.approx(100.0 * net[row.node, row.model, row.resolution].sum() / ceiling.sum())
        assert row.regret_total_usd_mw_yr == pytest.approx(
            (ceiling - net[row.node, row.model, row.resolution]).sum() / 10.0 * 73.0, rel=1e-8, abs=1e-6)

    for row in tests[(tests["medida"] == "neto") & (tests["node"] != "ambas")].itertuples():
        if row.familia.startswith("15 min"):
            sides = [(row.A.split()[0], "15min"), (row.B.split()[0], HELD)]
        else:
            sides = [(row.A, HELD), (row.B, HELD)]
        ours, theirs = (net[(row.node, *side)] for side in sides)
        assert row.dif == pytest.approx((ours - theirs).sum() / 10.0 * 73.0, rel=1e-8, abs=1e-6)
    crossed = tests[tests["familia"] == "CRUCERO contra P.MONTT"].set_index("A")
    for model in ("sma_7d", *LEARNED):
        gap = net[NODES[1], model, HELD] - net[NODES[0], model, HELD]
        assert crossed.loc[f"CRUCERO {model}", "dif"] == pytest.approx(gap.sum() / 10.0 * 73.0, rel=1e-8)
        assert mean_test(gap.to_numpy(), 1) is not None
    for row in forecasts[forecasts["resolution"] == "1h"].itertuples():
        if row.model in LEARNED:
            executed = table(project, row.node, row.model).query("horizon_day == 0")
            assert row.mae_usd_mwh == pytest.approx(executed["residual_usd_mwh"].abs().mean(), rel=1e-9)
            total = executed["residual_usd_mwh"].abs().sum() / executed["actual_usd_mwh"].abs().sum()
            assert row.wape_pct == pytest.approx(100.0 * total, rel=1e-9)
    assert set(tests["familia"]) == {"contra sma_7d", "ensemble contra individuales", "precio cruzado",
                                     "15 min contra 1h->15min", "CRUCERO contra P.MONTT"}


def test_resume_only_repeats_what_changed(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[str] = []
    for name in ("forecast_days", "run_and_save", "daily_net"):
        original = getattr(cli, name)
        monkeypatch.setattr(cli, name, lambda *args, _f=original, _n=name: (calls.append(_n), _f(*args))[1])
    copied = project.folder / "copia"
    shutil.copytree(project.output, copied)
    everything = ("--resume", "--stages", "seleccion", "pronosticos", "despacho")
    assert project.run(*everything, output="copia") == 0 and calls == []

    path = cli.forecast_path(copied, cli.Cell(NODES[0], 0), "lear", "1h", HOLD)
    path.with_suffix(".json").unlink()  # sin su JSON un pronóstico no cuenta como guardado
    assert project.run(*everything, output="copia") == 0
    assert set(calls) == {"forecast_days"}, "el pronóstico repetido es idéntico, así que su despacho sigue vigente"

    calls.clear()
    content = json.loads((copied / cli.FROZEN).read_text(encoding="utf-8"))
    content["configuraciones"][0]["lear"]["transform"] = "crudo"
    (copied / cli.FROZEN).write_text(json.dumps(content), encoding="utf-8")
    assert project.run("--resume", "--stages", "pronosticos", "despacho", output="copia") == 0
    assert "forecast_days" in calls and "run_and_save" in calls


def test_stages_ask_for_what_they_need(project: Project, capsys: pytest.CaptureFixture) -> None:
    for stage in ("pronosticos", "despacho", "informe"):
        assert project.run("--stages", stage, output="vacia") == 2
        assert "ejecute antes la etapa 'seleccion'" in capsys.readouterr().out
    assert project.run("--stages", "seleccion", "--data-dir", str(project.folder / "nada"), output="vacia") == 2
    assert not (project.folder / "vacia").exists()
    with pytest.raises(SystemExit):
        cli.parse_args(["--jobs", "0"])
    assert cli.parse_args(["--stages", "informe", "seleccion"]).stages == ["seleccion", "informe"]
    assert (HOLD[0] - VALID[1]) == ONE_DAY
