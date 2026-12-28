"""Pruebas de ``scripts/run_phase4b2.py`` de punta a punta: selección, escenarios, despacho, ablación e informe.

Usa dos barras inventadas, ventanas de pocos días, grillas mínimas y un desgaste de 4 tramos; el resto es el código
real, incluidos los pronósticos y despachos de las fases 4A y 4B.1 de los que parte.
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

import analyze_phase4b1 as point_report
import analyze_phase4b2 as report
import run_phase4a_baselines as baselines
import run_phase4b1 as point_cli
import run_phase4b2 as cli
from backtest import scenario_diagnostics, scenario_selection
from backtest.baseline_runs import HELD, ORACLE, REACTIVE, RunSpec
from backtest.diagnostics import WINDOWS
from backtest.metrics import max_drawdown
from backtest.scenario_selection import knee
from backtest.scenario_store import paths_from_table
from data.cen_loader import save_processed_parquet
from data.schema import CMG_COLUMN, local_day_start_utc
from forecasting import boosting, lear, scenarios
from forecasting.learned import BoostingConfig, LearConfig
from forecasting.scenarios import ScenarioConfig
from tests.test_forecasting import ONE_DAY, day, local_market
from tests.test_phase4b1_cli import coarse

NODES = cli.NODES
VALID, EVAL, HOLD = ((day(first), day(last)) for first, last in (
    ("2025-06-02", "2025-06-09"), ("2025-06-07", "2025-06-09"), ("2025-06-10", "2025-06-13")))
SAVED = (day("2025-06-09"), day("2025-06-14"))  # rango de la Fase 4A: contiene al holdout
WEIGHTS = (0.0, 0.2, 1.0)
GRID = tuple((7, ScenarioConfig("lgbm_q_schaake", conformal_days=days, block_hours=24, size=20)) for days in (None, 3))
OLD = (ORACLE, "sma_7d", "dow_4w", REACTIVE)
POINT = ("lear", "lgbm", "ensemble")


class Project(NamedTuple):
    """Proyecto sintético ya ejecutado."""

    folder: Path
    run: Callable[..., int]

    @property
    def output(self) -> Path:
        return self.folder / "out"

    def frozen(self, output: str = "out") -> Dict[str, Any]:
        return dict(json.loads((self.folder / output / cli.FROZEN).read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Project]:
    folder = tmp_path_factory.mktemp("fase4b2")
    for node, seed in zip(NODES, (1, 2)):
        prices = local_market(day("2025-04-06"), SAVED[1], seed=seed, floor=0.0).assign(node=node)
        save_processed_parquet(prices, folder / f"{node}_15min.parquet", "15min")
    with pytest.MonkeyPatch.context() as patch:
        for module in (point_cli, point_report, cli, report):
            for name, value in (("VALIDATION", VALID), ("HOLDOUT", HOLD), ("LAGS", (0,)), ("RREPS", (100_000.0,)),
                                ("EVALUATION", EVAL), ("RISK_WEIGHTS", WEIGHTS), ("REPLICAS", 100)):
                if hasattr(module, name):
                    patch.setattr(module, name, value)
        patch.setattr(cli, "COVERED", (EVAL[0], HOLD[1]))
        patch.setattr(cli, "QUANTILE_GRID", GRID)
        patch.setattr(cli, "STRATA", ("ninguno", "nivel"))
        patch.setattr(cli, "STABILITY_SIZES", (10, 20))
        patch.setattr(cli, "SPREAD_FACTORS", (1.0, 2.0))
        patch.setattr(cli, "SEEN_RREPS", (50_000.0,))
        patch.setattr(report, "SAMPLES", {"validación": EVAL, "holdout": HOLD})
        patch.setattr(report, "HAC", 1)
        patch.setattr(report, "MIN_ENERGY_MWH", 0.0)
        patch.setattr(scenario_selection, "HAC_LAGS", 1)
        patch.setattr(scenario_diagnostics, "STABILITY_SEEDS", 2)
        patch.setattr(scenario_diagnostics, "STABILITY_EVERY", 1)
        patch.setattr(scenarios, "MIN_HISTORY_DAYS", 3)
        patch.setattr(scenarios, "MIN_DONORS", 2)
        patch.setitem(WINDOWS, "861d", SAVED)
        patch.setattr(RunSpec, "degradation", coarse)
        patch.setattr(boosting, "TREES", 5)
        patch.setattr(lear, "PENALTY_GRID", np.array([0.6, 0.2]))

        common = ["--start-eval", str(SAVED[0]), "--end-eval", str(SAVED[1]), "--rreps", "100000",
                  "--data-dir", str(folder), "--output-dir", str(folder / "4a")]
        assert baselines.main([*common, "--resolutions", "1h", "--models", *OLD]) == 0
        configs = {"lear": LearConfig("asinh+duan", None, "bic", False), "lgbm": BoostingConfig("crudo", None, "l2", 7)}
        (folder / "4b1").mkdir()
        (folder / "4b1" / point_cli.FROZEN).write_text(json.dumps({"modelo_puntual": "ensemble", "configuraciones": [
            {"node": node, "lag": 0, **{name: point_cli.config_to_dict(config) for name, config in configs.items()}}
            for node in NODES]}), encoding="utf-8")
        assert point_cli.main(["--jobs", "1", "--data-dir", str(folder), "--benchmark-dir", str(folder / "4a"),
                               "--output-dir", str(folder / "4b1"), "--stages", "pronosticos", "despacho"]) == 0

        def run(*extra: str, output: str = "out") -> int:
            return int(cli.main(["--jobs", "1", "--data-dir", str(folder), "--phase4a-dir", str(folder / "4a"),
                                 "--phase4b1-dir", str(folder / "4b1"), "--output-dir", str(folder / output), *extra]))

        assert run("--stages", "seleccion", "escenarios", "despacho", "ablacion") == 0
        yield Project(folder, run)


def altered_copy(project: Project, name: str, first_day: Any) -> List[str]:
    """Precios inventados desde ``first_day``, y otros pronósticos y realizados desde entonces en la Fase 4B.1."""
    folder = project.folder / name
    shutil.copytree(project.folder / "4b1", folder / "4b1")
    for node in NODES:
        prices = pd.read_parquet(project.folder / f"{node}_15min.parquet")
        future = prices.index >= local_day_start_utc(first_day)
        changed = prices.assign(**{CMG_COLUMN: prices[CMG_COLUMN].where(~future, 777.0 - prices[CMG_COLUMN])})
        save_processed_parquet(changed, folder / f"{node}_15min.parquet", "15min")
    for path in (folder / "4b1" / "pronosticos").glob("*.parquet"):
        table = pd.read_parquet(path)
        future = (table["decision_date"] > pd.Timestamp(first_day)).to_numpy()
        for column, rows in (("forecast_usd_mwh", future), ("actual_usd_mwh", np.ones(len(table), dtype=bool))):
            table[column] = np.where(rows, 500.0 - table[column], table[column])
        table.to_parquet(path, index=False)
    return ["--data-dir", str(folder), "--phase4b1-dir", str(folder / "4b1")]


def stored(project: Project, node: str, generator: str, output: str = "out") -> Tuple[Any, np.ndarray]:
    path = cli.scenario_path(project.folder / output, cli.Cell(node, 0), generator)
    return paths_from_table(pd.read_parquet(path))


# ---------------------------------------------------------------------------
# Selección
# ---------------------------------------------------------------------------
def test_selection_freezes_what_its_tables_say(project: Project) -> None:
    frozen = project.frozen()
    assert frozen["protocolo"]["datos_hasta"] == "2025-06-09" and frozen["generador"] in cli.GENERATORS
    assert [(cell["node"], cell["lag"]) for cell in frozen["celdas"]] == [(node, 0) for node in NODES]
    candidates, frontier, steady = (pd.read_csv(project.output / "seleccion" / f"{name}.csv")
                                    for name in ("crps_candidatos", "frontera_validacion", "estabilidad_escenarios"))
    for cell in frozen["celdas"]:
        own = candidates[(candidates["node"] == cell["node"]) & candidates["elegido"]].set_index("generador")
        assert own.loc["resid_boot", "estrato"] == cell["estrato"] and len(own) == 2
        assert own.loc["lgbm_q_schaake", "hojas"] == cell["hojas"]
        curve = frontier[frontier["node"] == cell["node"]]
        best = knee(curve["neto_usd_mw_yr"].to_numpy(), curve["cvar90_usd_mw_dia"].to_numpy())
        assert cell["lambda_referencia"] == WEIGHTS[best] and curve["elegido"].tolist() == [n == best for n in range(3)]
    assert set(steady["escenarios"]) == {10, 20} and np.isfinite(steady["desv_entre_semillas"]).all()


def test_the_holdout_never_reaches_the_selection(project: Project) -> None:
    """Con precios, pronósticos y realizados del holdout alterados, el archivo congelado es idéntico byte a byte."""
    inputs = altered_copy(project, "alterado", HOLD[0])
    assert project.run("--stages", "seleccion", *inputs, output="otra") == 0
    a, b = ((project.folder / name / cli.FROZEN).read_bytes() for name in ("out", "otra"))
    assert a == b


def test_future_prices_never_reach_the_scenarios(project: Project) -> None:
    """Todo el camino, incluidos los modelos cuantílicos: alterar desde ``d`` no cambia ninguna decisión hasta ``d``."""
    since = HOLD[0] + ONE_DAY
    inputs = altered_copy(project, "futuro", since)
    (project.folder / "causal").mkdir()
    shutil.copy(project.output / cli.FROZEN, project.folder / "causal")
    assert project.run("--stages", "escenarios", *inputs, output="causal") == 0
    known = (since - EVAL[0]).days + 1
    for node in NODES:
        for generator in cli.GENERATORS:
            (first, a), (other, b) = (stored(project, node, generator, output) for output in ("out", "causal"))
            assert first == other == EVAL[0] and a.shape == b.shape == (7, 20, 24)
            assert np.array_equal(a[:known], b[:known]) and not np.array_equal(a[known], b[known])


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------
def daily(project: Project, node: str, model: str) -> pd.DataFrame:
    folder, span = (project.folder / "4a", SAVED) if model in OLD else (
        project.folder / ("4b1" if model in POINT else "out") / "despachos", HOLD)
    first, last = (f"{date:%Y%m%d}" for date in span)
    name = f"{node}_{first}_{last}_nmc_xu2018_rrep100k_lag0h_{HELD.replace('->', '-to-')}_{model}_daily.parquet"
    return pd.read_parquet(folder / name).set_index("date").loc[f"{HOLD[0]}":f"{HOLD[1]}"]


def test_report_matches_the_saved_runs(project: Project, monkeypatch: pytest.MonkeyPatch,
                                       capsys: pytest.CaptureFixture) -> None:
    figures = pytest.importorskip("phase4a_figures", reason="matplotlib es opcional")
    monkeypatch.setitem(figures.STYLE, "savefig.dpi", 40)
    assert project.run("--stages", "informe") == 0
    printed, folder = capsys.readouterr().out, project.output / "informe"
    assert "VSS_mean" in printed and len(list(folder.glob("*.png"))) == 9
    economics, value, tests, scores = (pd.read_csv(folder / f"{name}.csv") for name in (
        "e1_economia", "e2_valor_y_riesgo", "e3_tests_pareados", "p1_calibracion"))
    net = {(row.node, row.model): daily(project, row.node, row.model)["pnl_daily_net_usd"].to_numpy() / 10.0
           for row in economics.itertuples()}
    for row in economics.itertuples():
        own, top = net[row.node, row.model], net[row.node, ORACLE]
        assert row.neto_usd_mw_yr == pytest.approx(own.mean() * 365.0, rel=1e-9, abs=1e-6)
        assert row.cvar90_usd_mw_dia == pytest.approx(own.min(), rel=1e-8)  # el 10 % de 4 días es menos de uno
        assert row.p5_usd_mw_dia == pytest.approx(own.min(), rel=1e-8)
        assert row.volatilidad_usd_mw_dia == pytest.approx(own.std(), rel=1e-7, abs=1e-6)
        assert row.dias_negativos_pct == pytest.approx(100.0 * (own < 0.0).mean())
        assert row.max_drawdown_usd_mw == pytest.approx(max_drawdown(own), rel=1e-8, abs=1e-8)
        assert row.captura_pct == pytest.approx(100.0 * own.sum() / top.sum(), rel=1e-9, abs=1e-9)
        energy = [daily(project, row.node, model)["energy_discharged_mwh"].sum() for model in (row.model, ORACLE)]
        assert row.energia_vs_techo_pct == pytest.approx(100.0 * energy[0] / energy[1], rel=1e-9, abs=1e-9)
    for row in pd.concat([value, tests]).itertuples():
        a, b = net[row.node, row.A], net[row.node, row.B]
        assert row.dif_neto_usd_mw_yr == pytest.approx((a - b).mean() * 365.0, rel=1e-8, abs=1e-6)
        assert row.dif_cvar90_usd_mw_dia == pytest.approx(a.min() - b.min(), rel=1e-8, abs=1e-8)
    assert set(value["medida"]) == {"VSS_mean", "VSS_cvar", "EVPI"}
    assert {"neutral al riesgo", "generador", "nivel 95 %"} <= set(tests["familia"])

    ablation, saved = pd.read_csv(folder / "e5_ablacion.csv"), pd.read_parquet(
        project.output / "ablacion" / "ablacion_diaria.parquet")
    assert ablation["ablacion"].tolist() == ["diferencial", "diferencial", "desgaste", "solo nivel", "solo forma"]
    averse = net[NODES[0], report.model_name(project.frozen()["celdas"][0]["lambda_referencia"])]
    for row in ablation.itertuples():
        same = (saved["ablacion"] == row.ablacion) & (saved["valor"] == row.valor)
        own = saved.loc[same, "pnl_daily_net_usd"].to_numpy() / 10.0
        for name, value in ((row.menos_ensemble_usd_mw_yr, (own - net[NODES[0], "ensemble"]).mean() * 365.0),
                            (row.menos_lambda_referencia_neto_usd_mw_yr, (own - averse).mean() * 365.0),
                            (row.menos_lambda_referencia_cvar90_usd_mw_dia, own.min() - averse.min())):
            assert name == pytest.approx(value, rel=1e-8, abs=1e-6)

    for row in scores[scores["muestra"] == "holdout"].itertuples():
        first, paths = stored(project, row.node, row.generador)
        paths = paths[(HOLD[0] - first).days :]
        prices = pd.read_parquet(project.folder / f"{row.node}_15min.parquet")[CMG_COLUMN]
        since, until = local_day_start_utc(HOLD[0]), local_day_start_utc(HOLD[1] + ONE_DAY)
        actual = prices[(prices.index >= since) & (prices.index < until)].to_numpy().reshape(4, 24, 4).mean(axis=2)
        gaps = np.abs(paths - actual[:, None]).mean() - np.abs(paths[:, :, None] - paths[:, None]).mean() / 2.0
        assert row.crps == pytest.approx(gaps, rel=1e-9)
        assert row.sesgo_vs_real == pytest.approx((paths.mean(axis=1) - actual).mean(), abs=1e-7)
        low, high = np.quantile(paths, [0.1, 0.9], axis=1)
        assert row.cobertura_80 == pytest.approx(100.0 * ((actual >= low) & (actual <= high)).mean())


def test_spread_slope_ignores_the_level_and_sees_the_flattening() -> None:
    """Un pronóstico con la mitad de los diferenciales tiene pendiente 2, cualquiera sea su nivel."""
    rng = np.random.default_rng(5)
    actual = 100.0 + 40.0 * np.sin(np.arange(24) / 4.0) + rng.normal(0.0, 5.0, (300, 1))
    actual = actual + rng.normal(0.0, 8.0, (300, 24))
    actual[7, 0] = np.nan  # día de 23 horas
    centre = np.nanmean(actual, axis=1, keepdims=True)
    flat = np.where(np.isfinite(actual), 30.0 + 0.5 * (actual - centre), np.nan)
    row = report._spread_row(flat, actual, np.ones((3, 300)))
    assert row["pendiente"] == pytest.approx(2.0) and row["spearman"] == pytest.approx(1.0)
    assert row["p_hac14_pendiente_1"] < 1e-6
    assert row["desviacion_real"] == pytest.approx(2.0 * row["desviacion_prevista"])
    assert row["sesgo_nivel"] == pytest.approx(30.0 - centre.mean())
    wavy = flat + np.tile([12.0, -12.0], 12)
    noisy = report._spread_row(wavy, actual, np.ones((3, 300)))
    ahead, seen = (np.nan_to_num(each - np.nanmean(each, axis=1, keepdims=True)) for each in (wavy, actual))
    assert noisy["pendiente"] == pytest.approx((ahead * seen).sum() / (ahead**2).sum())
    assert noisy["pendiente"] < 2.0 and noisy["spearman"] < 1.0


def test_risk_measures_of_a_long_series() -> None:
    usd, hours = np.random.default_rng(3).normal(200.0, 900.0, 200), np.full(200, 24.0)
    measures = {name: value for name, (value, _) in report.risk_measures(usd, hours, np.ones((3, 200))).items()}
    ordered = np.sort(usd) / 10.0
    assert measures["cvar90_usd_mw_dia"] == pytest.approx(ordered[:20].mean())
    assert measures["cvar95_usd_mw_dia"] == pytest.approx(ordered[:10].mean())
    assert measures["p5_usd_mw_dia"] == pytest.approx(ordered[9])
    assert measures["neto_usd_mw_yr"] == pytest.approx(usd.mean() / 10.0 * 365.0)
    assert measures["dias_negativos_pct"] == pytest.approx(100.0 * (usd < 0.0).mean())
    assert measures["volatilidad_usd_mw_dia"] == pytest.approx(usd.std() / 10.0)


def test_neutral_run_uses_the_mean_of_the_scenarios(project: Project) -> None:
    """Con aversión cero el pronóstico guardado es la media de los escenarios, y la ablación x1 es el ensemble."""
    generator = project.frozen()["generador"]
    for node in NODES:
        first, paths = stored(project, node, generator)
        stem = next((project.output / "despachos").glob(f"{node}*_1h_estoc_0.0_dispatch.parquet"))
        ledger = pd.read_parquet(stem, columns=["forecast_usd_mwh"])
        assert np.allclose(ledger["forecast_usd_mwh"], paths[(HOLD[0] - first).days :].mean(axis=1).ravel())
    ablation = pd.read_parquet(project.output / "ablacion" / "ablacion_diaria.parquet")
    same = ablation[(ablation["ablacion"] == "diferencial") & (ablation["valor"] == 1.0)]
    assert np.allclose(same["pnl_daily_net_usd"], daily(project, NODES[0], "ensemble")["pnl_daily_net_usd"], atol=1e-3)


# ---------------------------------------------------------------------------
# Reanudación
# ---------------------------------------------------------------------------
def test_resume_only_repeats_what_changed(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[str] = []
    for name in ("quantile_days", "scenario_days", "run_and_save", "daily_net", "ablation_run"):
        original = getattr(cli, name)
        monkeypatch.setattr(cli, name, lambda *args, _f=original, _n=name: (calls.append(_n), _f(*args))[1])
    copied = project.folder / "copia"
    shutil.copytree(project.output, copied)
    everything = ("--resume", "--stages", "seleccion", "escenarios", "despacho", "ablacion")
    assert project.run(*everything, output="copia") == 0 and calls == []

    cli.scenario_path(copied, cli.Cell(NODES[1], 0), "mezcla").with_suffix(".json").unlink()
    assert project.run(*everything, output="copia") == 0
    assert set(calls) == {"quantile_days", "scenario_days"}, "los escenarios repetidos son idénticos: su despacho vale"

    calls.clear()
    content = project.frozen("copia")
    content["celdas"][0]["conformal"]["seed"] += 1
    (copied / cli.FROZEN).write_text(json.dumps(content), encoding="utf-8")
    assert project.run("--resume", "--stages", "escenarios", "despacho", output="copia") == 0
    assert "scenario_days" in calls and "run_and_save" in calls


def test_stages_ask_for_what_they_need(project: Project, capsys: pytest.CaptureFixture) -> None:
    for stage in ("escenarios", "despacho", "informe"):
        assert project.run("--stages", stage, output="vacia") == 2
        assert "ejecute antes la etapa 'seleccion'" in capsys.readouterr().out
    assert project.run("--stages", "seleccion", "--phase4b1-dir", str(project.folder / "nada"), output="vacia") == 2
    assert "run_phase4b1.py" in capsys.readouterr().out
    assert not (project.folder / "vacia").exists()
    with pytest.raises(SystemExit):
        cli.parse_args(["--jobs", "0"])
    assert cli.parse_args(["--stages", "informe", "seleccion"]).stages == ["seleccion", "informe"]
