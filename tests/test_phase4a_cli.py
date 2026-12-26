"""Pruebas de ``scripts/run_phase4a_baselines.py``: salidas, reanudación, nombres y errores de cobertura."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, List, Tuple

import pandas as pd
import pyarrow.parquet as pq
import pytest

from backtest.settlement import settle
from data import atomic_io
from data.cen_loader import save_processed_parquet
from data.schema import CMG_COLUMN, assemble_canonical_df
from optimization.degradation import nmc_xu2018
from optimization.oracle_milp import OracleSolveError
from physics.battery import BatteryBESS
from tests.test_forecasting import day, local_market

NODE = "SINTETICO"
FIRST, START, END = "2026-08-08", "2026-09-05", "2026-09-06"  # 28 días previos; el 6-sep tiene 92 cuartos
GROUP = f"{NODE}_20260905_20260906_nmc_xu2018_rrep100k_lag0h"
SLOT_MODELS = ["persist_d1", "persist_d7", "sma_7d", "dow_4w"]
DAY_AHEAD = [*SLOT_MODELS, "rule_quantile_28d"]
MODELS = ["oracle_48h_oos", *DAY_AHEAD, "reactive_lag1"]
SUFFIXES = (".json", ".csv", "_daily.parquet", "_dispatch.parquet")
METRICS = """ingreso_usd desgaste_usd neto_usd neto_usd_mw_yr capture_rate_net capture_rate_gross regret_usd_mw_yr efc
wear_per_efc pct_days_negative_net max_drawdown_usd_gross max_drawdown_usd_net subhourly_premium_usd
subhourly_premium_pct mae rmse wape""".split()
Run = Callable[..., int]


def _load_cli() -> ModuleType:
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_phase4a_baselines.py"
    spec = importlib.util.spec_from_file_location("run_phase4a_baselines", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _arguments(folder: Path) -> List[str]:
    return ["--nodes", NODE, "--rreps", "100000", "--start-eval", START, "--end-eval", END,
            "--data-dir", str(folder), "--output-dir", str(folder / "out")]


def _save_market(folder: Path, prices: pd.DataFrame) -> None:
    save_processed_parquet(prices, folder / f"{NODE}_15min.parquet", "15min")


@pytest.fixture
def cli() -> ModuleType:
    return _load_cli()


@pytest.fixture
def run(cli: ModuleType, tmp_path: Path) -> Run:
    """CLI sobre 2 días sintéticos a 1 h; las opciones repetidas reemplazan a las de aquí."""
    _save_market(tmp_path, local_market(day(FIRST), day(END)))
    return lambda *extra: int(cli.main([*_arguments(tmp_path), "--resolutions", "1h", *extra]))


@pytest.fixture
def executed(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """Modelos ejecutados, en orden; el test la vacía entre corridas."""
    calls: List[str] = []
    original = cli.run_and_save

    def spy(spec: Any, *args: Any) -> Any:
        calls.append(spec.label)
        return original(spec, *args)

    monkeypatch.setattr(cli, "run_and_save", spy)
    return calls


def _snapshot(folder: Path) -> Dict[str, Tuple[bytes, int]]:
    """Contenido y fecha de cada archivo de corrida (la tabla comparativa se reescribe siempre)."""
    paths = [path for path in folder.iterdir() if "_comparacion" not in path.name]
    return {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths}


def _report(folder: Path, resolution: str, model: str, group: str = GROUP) -> Dict[str, Any]:
    return dict(json.loads((folder / f"{group}_{resolution}_{model}.json").read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Matriz completa
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def matrix(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Los 7 modelos a 15 min y 1 h, con un solo ``R_rep``."""
    folder = tmp_path_factory.mktemp("matriz")
    _save_market(folder, local_market(day(FIRST), day(END)))
    assert _load_cli().main(_arguments(folder)) == 0
    return folder / "out"


def test_every_run_has_its_four_files_and_all_metrics(matrix: Path) -> None:
    stems = [f"{GROUP}_{res}_{model}" for model in MODELS for res in ("15min", "1h", "1h-to-15min")]
    expected = {f"{stem}{suffix}" for stem in stems for suffix in SUFFIXES}
    expected |= {f"{GROUP}_comparacion.csv", f"{GROUP}_comparacion.json"}
    assert {path.name for path in matrix.iterdir()} == expected
    for stem in stems:
        report = json.loads((matrix / f"{stem}.json").read_text(encoding="utf-8"))
        summary = report["summary"]
        assert set(METRICS) <= set(summary)
        assert max(report["reconciliation"]["residuals_usd"].values()) < 1e-6
        assert abs(summary["ingreso_usd"] - summary["vom_usd"] - summary["desgaste_usd"] - summary["neto_usd"]) < 1e-6
        (row,) = pd.read_csv(matrix / f"{stem}.csv").to_dict("records")
        assert row["neto_usd"] == pytest.approx(summary["neto_usd"], rel=1e-14)
        assert (row["node"], row["info_lag_hours"], row["replacement_cost_usd_per_mwh"]) == (NODE, 0, 100_000.0)


def test_capture_regret_and_premium_use_the_matching_runs(matrix: Path) -> None:
    for resolution in ("15min", "1h", "1h-to-15min"):
        oracle = _report(matrix, resolution, "oracle_48h_oos")["summary"]
        assert oracle["capture_rate_net"] == oracle["capture_rate_gross"] == 1.0 and oracle["regret_usd_mw_yr"] == 0.0
        for model in MODELS[1:]:
            own = _report(matrix, resolution, model)["summary"]
            assert own["capture_rate_net"] == pytest.approx(own["neto_usd"] / oracle["neto_usd"])
            assert own["capture_rate_gross"] == pytest.approx(own["ingreso_usd"] / oracle["ingreso_usd"])
            assert own["regret_usd_mw_yr"] == pytest.approx(oracle["neto_usd_mw_yr"] - own["neto_usd_mw_yr"])
            returns_the_energy = model in SLOT_MODELS  # las reglas pueden terminar vendiendo el SoC inicial
            assert returns_the_energy == (abs(own["soc_end_mwh"] - own["soc_start_mwh"]) < 1e-6)
            assert not returns_the_energy or own["neto_usd"] < oracle["neto_usd"]
    for model in MODELS:
        fine, hourly, held = (_report(matrix, r, model)["summary"] for r in ("15min", "1h", "1h-to-15min"))
        assert fine["subhourly_premium_usd"] == pytest.approx(fine["neto_usd"] - held["neto_usd"])
        assert hourly["subhourly_premium_usd"] is None and held["subhourly_premium_usd"] is None
        assert hourly["neto_usd"] == pytest.approx(held["neto_usd"], abs=1e-6)
        assert (hourly["n_intervals"], held["n_intervals"]) == (47, 188)


def test_real_time_and_ceiling_are_reported_apart_from_day_ahead(
    matrix: Path, cli: ModuleType, capsys: pytest.CaptureFixture
) -> None:
    sections = json.loads((matrix / f"{GROUP}_comparacion.json").read_text(encoding="utf-8"))
    assert list(sections) == ["techo", "day_ahead", "real_time"]
    names = {track: list(dict.fromkeys(row["model"] for row in rows)) for track, rows in sections.items()}
    assert names == {"techo": ["oracle_48h_oos"], "day_ahead": DAY_AHEAD, "real_time": ["reactive_lag1"]}
    table = pd.read_csv(matrix / f"{GROUP}_comparacion.csv")
    assert len(table) == 21 and set(table["track"]) == set(sections)

    cli.print_comparison([row for rows in sections.values() for row in rows])
    out = capsys.readouterr().out
    marks = [out.index(text) for text in ("TECHO", "oracle_48h_oos", "DAY-AHEAD", "rule_quantile", "TIEMPO REAL")]
    assert marks == sorted(marks) and out.index("reactive_lag1") > marks[-1] and "nan" not in out.lower()


def test_the_rule_does_not_report_the_forecast_error_of_dow_4w(
    matrix: Path, cli: ModuleType, capsys: pytest.CaptureFixture
) -> None:
    errors = ["mae", "rmse", "wape"]
    for resolution in ("15min", "1h", "1h-to-15min"):
        rule, source = (_report(matrix, resolution, model)["summary"] for model in ("rule_quantile_28d", "dow_4w"))
        assert [rule[name] for name in errors] == [None] * 3 and min(source[name] for name in errors) > 0.0
    table = pd.read_csv(matrix / f"{GROUP}_comparacion.csv").set_index("model")
    missing = table[errors].isna().all(axis=1)
    assert missing["rule_quantile_28d"].all() and not missing.drop("rule_quantile_28d").any()

    rows = json.loads((matrix / f"{GROUP}_comparacion.json").read_text(encoding="utf-8"))["day_ahead"]
    cli.print_comparison([row for row in rows if row["resolution"] == "15min"])
    cells = [line.split() for line in capsys.readouterr().out.splitlines() if " 15min " in line]
    wape = {row[0]: row[-1] for row in cells}
    assert wape["rule_quantile_28d"] == "—" and wape["dow_4w"].endswith("%")


def test_stored_series_can_be_cut_and_settled_without_optimizing(matrix: Path) -> None:
    stem = matrix / f"{GROUP}_15min_dow_4w"
    ledger, daily = (pd.read_parquet(f"{stem}_{kind}.parquet") for kind in ("dispatch", "daily"))
    assert pq.ParquetFile(f"{stem}_dispatch.parquet").metadata.row_group(0).column(1).compression == "ZSTD"
    assert str(ledger.index.tz) == "UTC" and str(ledger["timestamp_local"].dt.tz) == "America/Santiago"
    assert [str(date.date()) for date in daily["date"]] == [START, END] and daily["n_intervals"].tolist() == [96, 92]
    assert {"ingreso_usd", "efc_approx", "pnl_daily_gross_usd", "pnl_daily_net_usd"} <= set(daily)

    prices = assemble_canonical_df(pd.DatetimeIndex(ledger.index), NODE, ledger[CMG_COLUMN].to_numpy())
    config = nmc_xu2018(replacement_cost_usd_per_mwh=100_000.0)
    summary = _report(matrix, "15min", "dow_4w")["summary"]
    assert settle(prices, ledger, BatteryBESS(), config).neto_usd == pytest.approx(summary["neto_usd"], abs=1e-6)
    last = ledger["timestamp_local"].dt.date == day(END)
    part = settle(prices[last], ledger[last], BatteryBESS(), config)
    assert part.ingreso_usd == pytest.approx(daily["ingreso_usd"].iloc[-1], abs=1e-6)


# ---------------------------------------------------------------------------
# Reanudación
# ---------------------------------------------------------------------------
def test_resume_only_runs_what_is_missing(run: Run, executed: List[str], tmp_path: Path) -> None:
    models = ["persist_d7", "sma_7d", "rule_quantile_28d"]
    assert run("--models", *models) == 0
    assert executed == models
    before = _snapshot(tmp_path / "out")

    executed.clear()
    assert run("--models", *models, "--resume") == 0
    assert executed == [] and _snapshot(tmp_path / "out") == before

    (tmp_path / "out" / f"{GROUP}_1h-to-15min_sma_7d_daily.parquet").unlink()
    (tmp_path / "out" / f"{GROUP}_1h_persist_d7.json").write_text('{"identity": {', encoding="utf-8")
    assert run("--models", *models, "--resume") == 0
    assert executed == ["persist_d7", "sma_7d"]
    after = _snapshot(tmp_path / "out")
    assert set(after) == set(before)
    stem = f"{GROUP}_1h_rule_quantile_28d"
    assert all(after[f"{stem}{suffix}"] == before[f"{stem}{suffix}"] for suffix in SUFFIXES)

    executed.clear()
    assert run("--models", *models) == 0  # sin --resume se recalcula todo
    assert executed == models


def test_resume_clears_the_borrowed_error_of_runs_saved_before(
    run: Run, executed: List[str], tmp_path: Path
) -> None:
    models, path = ["dow_4w", "rule_quantile_28d"], tmp_path / "out" / f"{GROUP}_1h_rule_quantile_28d.json"
    assert run("--models", *models) == 0
    clean = _snapshot(tmp_path / "out")
    report = json.loads(path.read_text(encoding="utf-8"))
    report["summary"].update(mae=1.0, rmse=1.0, wape=0.5)
    path.write_text(json.dumps(report), encoding="utf-8")
    executed.clear()
    assert run("--models", *models, "--resume") == 0
    after = _snapshot(tmp_path / "out")
    assert executed == [] and after[path.name][0] == clean[path.name][0]
    assert all(after[name] == clean[name] for name in clean if name.endswith(".parquet"))


def test_resume_does_not_reuse_runs_made_with_other_prices(run: Run, executed: List[str], tmp_path: Path) -> None:
    assert run("--models", "persist_d7") == 0
    old = _report(tmp_path / "out", "1h", "persist_d7")
    prices = local_market(day(FIRST), day(END))
    prices.iloc[-1, prices.columns.get_loc(CMG_COLUMN)] += 1.0  # p. ej. el CEN publica el definitivo
    _save_market(tmp_path, prices)
    executed.clear()
    assert run("--models", "persist_d7", "--resume") == 0
    assert executed == ["persist_d7"]
    new = _report(tmp_path / "out", "1h", "persist_d7")
    assert new["identity"]["data_sha256"] != old["identity"]["data_sha256"]


def test_capture_ignores_an_oracle_computed_with_other_prices(
    run: Run, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    assert run("--models", "oracle_48h_oos") == 0
    _save_market(tmp_path, local_market(day(FIRST), day(END), seed=99))
    capsys.readouterr()
    assert run("--models", "persist_d7") == 0
    assert "[AVISO] Sin oracle_48h_oos" in capsys.readouterr().out
    assert _report(tmp_path / "out", "1h", "persist_d7")["summary"]["capture_rate_net"] is None
    assert run("--models", "oracle_48h_oos") == 0  # el oráculo nuevo completa la corrida anterior
    assert "[AVISO]" not in capsys.readouterr().out
    assert _report(tmp_path / "out", "1h", "persist_d7")["summary"]["capture_rate_net"] is not None


# ---------------------------------------------------------------------------
# Nombres y sobrescritura
# ---------------------------------------------------------------------------
def test_runs_with_different_parameters_never_overwrite_each_other(run: Run, tmp_path: Path) -> None:
    out = tmp_path / "out"
    rule = ("--models", "rule_quantile_28d")
    assert run(*rule) == 0
    for extra in (
        ("--rreps", "300000"),
        ("--info-lag-hours", "24"),
        ("--quantiles", "0.1", "0.9"),
        ("--end-eval", START),
        ("--resolutions", "15min"),
    ):
        before = _snapshot(out)
        assert run(*rule, *extra) == 0
        after = _snapshot(out)
        assert all(after[name] == before[name] for name in before), extra  # ni contenido ni fecha
        assert len(after) > len(before), extra
    base = f"{NODE}_20260905_20260906_nmc_xu2018"
    names = {path.stem for path in out.glob("*.json")}
    assert {
        f"{base}_rrep100k_lag0h_1h_rule_quantile_28d",
        f"{base}_rrep300k_lag0h_1h_rule_quantile_28d",
        f"{base}_rrep100k_lag24h_1h_rule_quantile_28d",
        f"{base}_rrep100k_lag0h_1h_rule_quantile_28d_q0.1-0.9",
        f"{base}_rrep100k_lag0h_15min_rule_quantile_28d",
        f"{NODE}_20260905_20260905_nmc_xu2018_rrep100k_lag0h_1h_rule_quantile_28d",
    } <= names
    cheap, dear = (
        _report(out, "1h", "rule_quantile_28d", f"{base}_rrep{rrep}_lag0h")["summary"] for rrep in ("100k", "300k")
    )
    assert dear["ingreso_usd"] == cheap["ingreso_usd"]  # la regla no ve el desgaste, pero sí lo paga
    assert dear["desgaste_usd"] == pytest.approx(3.0 * cheap["desgaste_usd"]) and cheap["desgaste_usd"] > 0.0


def test_replacement_cost_reaches_the_optimizer(run: Run, tmp_path: Path) -> None:
    assert run("--models", "oracle_48h_oos", "--rreps", "100000", "300000") == 0
    cheap, dear = (
        _report(tmp_path / "out", "1h", "oracle_48h_oos", GROUP.replace("100k", rrep))["summary"]
        for rrep in ("100k", "300k")
    )
    assert dear["efc"] < cheap["efc"] and dear["ingreso_usd"] < cheap["ingreso_usd"]


# ---------------------------------------------------------------------------
# Escritura atómica y fallas
# ---------------------------------------------------------------------------
def test_a_failed_write_leaves_the_previous_run_intact(
    run: Run, executed: List[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    models = ("--models", "persist_d7", "rule_quantile_28d")
    assert run(*models) == 0
    before, listing = _snapshot(tmp_path / "out"), sorted((tmp_path / "out").iterdir())
    _save_market(tmp_path, local_market(day(FIRST), day(END), seed=99))  # la nueva versión sería distinta
    replace_file, replaced = atomic_io._replace, []

    def locked(source: Path, target: Path) -> None:
        if target.name == f"{GROUP}_1h_persist_d7.json" and source.suffix == ".tmp":
            raise PermissionError(f"{target.name} está abierto en otro programa")
        replaced.append(target.name)
        replace_file(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(atomic_io, "_replace", locked)
        assert run(*models) == 1
    assert "[ERROR] PermissionError" in capsys.readouterr().out
    others = {f"{GROUP}_1h_persist_d7{suffix}" for suffix in SUFFIXES[1:]}
    assert set(replaced[:3]) == others  # el JSON va al final: si está, la corrida está completa
    after = _snapshot(tmp_path / "out")
    assert sorted((tmp_path / "out").iterdir()) == listing, "no deben quedar temporales ni archivos a medias"
    for suffix in SUFFIXES:
        assert after[f"{GROUP}_1h_persist_d7{suffix}"][0] == before[f"{GROUP}_1h_persist_d7{suffix}"][0]
        assert after[f"{GROUP}_1h_rule_quantile_28d{suffix}"][0] != before[f"{GROUP}_1h_rule_quantile_28d{suffix}"][0]

    executed.clear()
    assert run(*models, "--resume") == 0  # la que falló quedó con precios antiguos y se repite
    assert executed == ["persist_d7"]


def test_one_failed_run_does_not_stop_the_others(
    run: Run, cli: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    original = cli.run_and_save

    def flaky(spec: Any, *args: Any) -> Any:
        if spec.model == "persist_d7":
            raise OracleSolveError("sin óptimo en la ventana 1")
        return original(spec, *args)

    with monkeypatch.context() as patch:
        patch.setattr(cli, "run_and_save", flaky)
        assert run("--models", "persist_d7", "sma_7d") == 1
    out = capsys.readouterr().out
    assert "[ERROR] OracleSolveError: sin óptimo en la ventana 1" in out and "Fallaron 1 de 2" in out
    names = {path.name for path in (tmp_path / "out").iterdir()}
    assert f"{GROUP}_1h_sma_7d.json" in names and not any("persist_d7" in name for name in names)


def test_interrupting_keeps_what_is_done(
    run: Run, cli: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    original = cli.run_and_save

    def interrupted(spec: Any, *args: Any) -> Any:
        if spec.model == "sma_7d":
            raise KeyboardInterrupt
        return original(spec, *args)

    with monkeypatch.context() as patch:
        patch.setattr(cli, "run_and_save", interrupted)
        assert run("--models", "persist_d7", "sma_7d") == 1
    assert "--resume" in capsys.readouterr().out
    assert (tmp_path / "out" / f"{GROUP}_1h_persist_d7.json").is_file()


def test_parallel_runs_match_the_sequential_ones(run: Run, tmp_path: Path) -> None:
    models = ("--models", "oracle_48h_oos", "persist_d7", "reactive_lag1")
    assert run(*models) == 0
    assert run(*models, "--jobs", "2", "--output-dir", str(tmp_path / "paralelo")) == 0
    serial, parallel = (sorted((tmp_path / name).iterdir()) for name in ("out", "paralelo"))
    assert [path.name for path in serial] == [path.name for path in parallel]
    for a, b in zip(serial, parallel):
        if a.suffix == ".parquet":
            pd.testing.assert_frame_equal(pd.read_parquet(a), pd.read_parquet(b))
        elif a.suffix == ".csv":
            assert a.read_bytes() == b.read_bytes()


# ---------------------------------------------------------------------------
# Datos insuficientes y argumentos
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model", ["dow_4w", "rule_quantile_28d", "reactive_lag1"])
def test_missing_warmup_is_an_explicit_error_before_running_anything(
    run: Run, executed: List[str], tmp_path: Path, capsys: pytest.CaptureFixture, model: str
) -> None:
    assert run("--models", "persist_d7", model, "--start-eval", "2026-09-04") == 2  # quedan 27 días previos
    out = capsys.readouterr().out
    assert f"[ERROR] {NODE}, {model}: Historia insuficiente" in out and "2026-08-07" in out
    assert executed == [] and not (tmp_path / "out").exists()
    assert run("--models", "persist_d7", "--start-eval", "2026-09-04") == 0  # a este le bastan 7


@pytest.mark.parametrize(
    "extra, message",
    [
        (("--end-eval", "2026-09-07"), "no cubre completo el rango pedido"),
        (("--start-eval", "2026-08-07"), "disponible: 2026-08-08 00:00 a 2026-09-06 23:45"),
        (("--nodes", NODE, "OTRA"), "No existe"),
    ],
)
def test_uncovered_ranges_and_missing_nodes_abort(
    run: Run, tmp_path: Path, capsys: pytest.CaptureFixture, extra: Tuple[str, ...], message: str
) -> None:
    assert run(*extra) == 2
    out = capsys.readouterr().out
    assert "[ERROR]" in out and message in out and not (tmp_path / "out").exists()


def test_defaults_are_the_canonical_matrix(cli: ModuleType) -> None:
    args = cli.parse_args([])
    assert args.nodes == ["P.MONTT_______220", "CRUCERO_______220"] and args.rreps == [100_000.0, 300_000.0]
    assert (str(args.start_eval), str(args.end_eval)) == ("2024-08-12", "2026-12-20")
    assert (args.info_lag_hours, args.jobs, args.resume) == (0, 1, False)
    assert args.models == MODELS and args.resolutions == ["15min", "1h"] and args.quantiles == (0.25, 0.75)
    assert args.output_dir == Path(cli.ROOT) / "results" / "phase4a"
    assert cli.parse_args(["--models", "sma_7d", "sma_7d", "--rreps", "1e5", "100000"]).rreps == [100_000.0]


@pytest.mark.parametrize(
    "extra",
    [
        ("--jobs", "0"),
        ("--jobs", "62"),
        ("--info-lag-hours", "-1"),
        ("--rreps", "0"),
        ("--rreps", "nan"),
        ("--quantiles", "0.8", "0.2"),
        ("--start-eval", "2026-12-21"),
        ("--models", "arima"),
        ("--resolutions", "30min"),
    ],
)
def test_invalid_arguments_are_rejected(cli: ModuleType, capsys: pytest.CaptureFixture, extra: Tuple[str, ...]) -> None:
    with pytest.raises(SystemExit) as failure:
        cli.parse_args(extra)
    assert failure.value.code == 2 and extra[0] in capsys.readouterr().err
