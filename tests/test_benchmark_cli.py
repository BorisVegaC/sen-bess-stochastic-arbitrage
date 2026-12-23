"""Pruebas de ``scripts/run_oracle_benchmark.py``: cobertura, nombres, conciliación y horizonte móvil."""

from __future__ import annotations

import datetime as dt
import importlib.util
import itertools
import json
import os
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from data import atomic_io
from data.cen_loader import save_processed_parquet
from data.schema import TZ_LOCAL, assemble_canonical_df
from optimization.degradation import nmc_xu2018
from optimization.oracle_milp import OracleOptions, solve_rolling_oracle
from physics.battery import BatteryBESS
from tests.test_oracle_milp import _solar_market

NODE = "SINTETICO"
Run = Callable[..., int]


@pytest.fixture
def benchmark() -> ModuleType:
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_oracle_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_oracle_benchmark", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run(benchmark: ModuleType, tmp_path: Path) -> Run:
    """Ejecuta el CLI sobre 6 días sintéticos completos: 2026-06-10 a 2026-06-15."""
    save_processed_parquet(_solar_market(6, "15min"), tmp_path / f"{NODE}_15min.parquet", "15min")

    def execute(*extra: str) -> int:
        common = ["--node", NODE, "--data-dir", str(tmp_path), "--output", str(tmp_path / "out"), "--segments", "4"]
        return int(benchmark.main([*common, *extra]))

    return execute


def _reports(tmp_path: Path) -> Dict[str, Dict[str, Any]]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((tmp_path / "out").glob("*.json"))}


def _only_report(tmp_path: Path) -> Dict[str, Any]:
    (report,) = _reports(tmp_path).values()
    return report


# ---------------------------------------------------------------------------
# Cobertura del rango
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "start, end",
    [
        ("2024-07-15", "2026-12-20"),  # el histórico completo sobre un piloto
        ("2026-06-09", "2026-06-15"),
        ("2026-06-10", "2026-06-16"),
        ("2025-01-01", "2025-01-31"),  # sin días en común
    ],
)
def test_uncovered_range_aborts_and_shows_both_ranges(
    run: Run, tmp_path: Path, capsys: pytest.CaptureFixture, start: str, end: str
) -> None:
    assert run("--start", start, "--end", end) == 2
    out = capsys.readouterr().out
    assert f"pedido:     {start} 00:00 a {end} 23:45" in out
    assert "disponible: 2026-06-10 00:00 a 2026-06-15 23:45 (6 días)" in out
    assert not (tmp_path / "out").exists()


def test_allow_clip_warns_and_records_the_effective_range(
    run: Run, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    assert run("--start", "2024-07-15", "--end", "2026-12-20", "--allow-clip") == 0
    assert "[AVISO] RANGO RECORTADO" in capsys.readouterr().out
    report = _only_report(tmp_path)
    assert report["clipped"] is True
    assert (report["actual_start"], report["actual_end"]) == ("2026-06-10T00:00:00-04:00", "2026-06-15T23:45:00-04:00")
    assert (report["n_days"], report["n_intervals"]) == (6, 576)
    assert (report["data"]["requested_start"], report["data"]["requested_end"]) == ("2024-07-15", "2026-12-20")


def test_allow_clip_cannot_invent_data(run: Run, tmp_path: Path) -> None:
    assert run("--start", "2025-01-01", "--end", "2025-01-31", "--allow-clip") == 2
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("extra", [[], ["--allow-clip"]])
def test_covered_range_is_not_marked_as_clipped(
    run: Run, tmp_path: Path, capsys: pytest.CaptureFixture, extra: List[str]
) -> None:
    assert run("--start", "2026-06-11", "--end", "2026-06-13", *extra) == 0
    report = _only_report(tmp_path)
    assert report["clipped"] is False and report["n_intervals"] == 288 and report["n_days"] == 3
    assert "RECORTADO" not in capsys.readouterr().out


def test_partial_first_day_or_hour_is_not_full_coverage(benchmark: ModuleType, tmp_path: Path) -> None:
    """Cubrir la fecha no basta: el archivo parte a las 03:15 del día pedido."""
    path = save_processed_parquet(_solar_market(2, "15min").iloc[13:], tmp_path / "x.parquet", "15min")
    day = dt.date(2026, 6, 10)
    with pytest.raises(benchmark.CoverageError, match="2026-06-10 03:15"):
        benchmark.load_prices(path, day, dt.date(2026, 6, 11))
    with pytest.raises(ValueError, match="parciales"):  # sin rango pedido tampoco se descarta en silencio
        benchmark.load_prices(path, None, None)
    window = benchmark.load_prices(path, day, dt.date(2026, 6, 11), allow_clip=True)
    assert window.clipped and window.quarter["timestamp_local"].iloc[0].strftime("%H:%M") == "04:00"
    assert len(window.quarter) == 4 * len(window.hourly)


# ---------------------------------------------------------------------------
# Nombres de archivo
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "value, text",
    [
        (300_000, "300k"),
        (100_000.0, "100k"),
        (1_250_000, "1250k"),
        (125_500, "125500"),
        (99_999.5, "99999.5"),
        (999, "999"),
        (0, "0"),
        (-0.0, "0"),
        (2.5, "2.5"),
    ],
)
def test_format_quantity(benchmark: ModuleType, value: float, text: str) -> None:
    assert benchmark.format_quantity(value) == text


def test_format_quantity_never_maps_two_values_to_the_same_text(benchmark: ModuleType) -> None:
    rng = np.random.default_rng(0)
    values = {0.0, 1.0, 300.0, 300_000.0, np.nextafter(300_000.0, 0), np.nextafter(300_000.0, 1e9), 3e5 + 0.1, 3e8, 1e22}
    values |= {float(v) for v in rng.integers(0, 10**7, 3000)} | {float(v) for v in rng.uniform(0, 1e6, 3000)}
    assert len({benchmark.format_quantity(v) for v in values}) == len(values)


def test_sensitivity_runs_never_overwrite_each_other(run: Run, tmp_path: Path) -> None:
    variants = list(itertools.product(("300000", "100000"), ([], ["--rolling-horizon-hours", "48"])))
    for cost, horizon in variants:
        assert run("--start", "2026-06-11", "--end", "2026-06-13", "--replacement-cost", cost, *horizon) == 0
    prefix = f"{NODE}_20260611_20260613_nmc_xu2018"
    assert set(_reports(tmp_path)) == {
        f"{prefix}_{cost}_{mode}_seg4" for cost in ("rrep300k", "rrep100k") for mode in ("cyclic", "rolling48h")
    }
    assert len(list((tmp_path / "out").glob("*.csv"))) == len(variants)
    for stem, report in _reports(tmp_path).items():
        assert report["replacement_cost"] == (300_000.0 if "rrep300k" in stem else 100_000.0)
        assert report["horizon_mode"] in stem


def test_locked_previous_file_does_not_lose_the_run(
    run: Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Caso típico en Windows: el CSV de la corrida anterior sigue abierto en Excel."""
    assert run() == 0
    (locked,) = (tmp_path / "out").glob("*.csv")
    before, real_replace = locked.read_bytes(), os.replace

    def replace_unless_locked(source: Any, target: Any) -> None:
        if Path(target) == locked:
            raise PermissionError(13, "archivo en uso")
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", replace_unless_locked)
    monkeypatch.setattr(atomic_io.time, "sleep", lambda _: None)
    assert run("--vom", "0") == 0
    assert "se guarda como" in capsys.readouterr().out
    assert locked.read_bytes() == before
    assert len(_reports(tmp_path)) == 2 and len(list((tmp_path / "out").iterdir())) == 4


def test_name_only_grows_with_non_default_parameters(benchmark: ModuleType) -> None:
    stamps = pd.Timestamp("2024-07-15", tz=TZ_LOCAL), pd.Timestamp("2026-12-20 23:45", tz=TZ_LOCAL)

    def stem(*argv: str) -> str:
        args = benchmark.parse_args(["--node", "P.MONTT_______220", *argv])
        return str(benchmark.output_stem(args, *stamps, nmc_xu2018()))

    base = "P.MONTT_______220_20240715_20261220_nmc_xu2018_rrep300k"
    assert stem() == f"{base}_cyclic"
    assert stem("--rolling-horizon-hours", "48", "--rolling-step-hours", "24") == f"{base}_rolling48h"
    options = [
        ("--rolling-horizon-hours", "48", "--rolling-step-hours", "12"),
        ("--power-mw", "20"),
        ("--capacity-mwh", "20"),
        ("--segments", "20"),
        ("--vom", "20"),
        ("--backend", "pyomo"),
    ]
    assert len({stem(*option) for option in options} | {stem()}) == len(options) + 1


@pytest.mark.parametrize(
    "argv",
    [
        ["--start", "2026-06-12", "--end", "2026-06-11"],
        ["--rolling-step-hours", "12"],
        ["--rolling-horizon-hours", "24", "--rolling-step-hours", "48"],
        ["--timing-days", "0"],
    ],
)
def test_inconsistent_arguments_are_rejected(benchmark: ModuleType, argv: List[str]) -> None:
    with pytest.raises(SystemExit) as info:
        benchmark.parse_args(argv)
    assert info.value.code == 2


@pytest.mark.parametrize("cost", ["-1", "nan", "inf"])
def test_invalid_replacement_cost_is_reported(run: Run, capsys: pytest.CaptureFixture, cost: str) -> None:
    assert run(f"--replacement-cost={cost}") == 2
    assert "replacement_cost_usd_per_mwh" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Reconciliación y costo de reemplazo
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("horizon", [[], ["--rolling-horizon-hours", "48"]])
def test_report_metadata_and_accounting_identity(run: Run, tmp_path: Path, horizon: List[str]) -> None:
    assert run("--vom", "2.5", *horizon) == 0
    report = _only_report(tmp_path)
    assert {
        "actual_start", "actual_end", "n_days", "n_intervals", "n_imputed_quarters", "replacement_cost",
        "degradation_model", "horizon_mode", "solver_backend", "clipped", "strategy_times_s",
    } <= set(report)
    assert (report["degradation_model"], report["solver_backend"]) == ("nmc_xu2018", "highspy")
    assert len(report["results"]) == 9
    for row in report["results"]:
        net = row["gross_revenue_usd"] - row["vom_cost_usd"] - row["rainflow_degradation_cost_usd"]
        assert row["net_profit_rainflow_usd"] == pytest.approx(net, abs=1e-6)
    assert any(row["vom_cost_usd"] > 1.0 for row in report["results"])
    assert max(report["reconciliation"]["max_residual_usd"].values()) < 1e-3
    for strategy, times in report["strategy_times_s"].items():
        solved = {r["resolution"]: r["solve_time_s"] for r in report["results"] if r["strategy"] == strategy}
        assert times["total"] == pytest.approx(solved["15min"] + solved["1h"]) and times["total"] > 0.0


def test_replacement_cost_reaches_optimizer_and_rainflow(run: Run, tmp_path: Path) -> None:
    for cost in ("300000", "100000"):
        assert run("--replacement-cost", cost) == 0
    cheap, expensive = (
        {(r["strategy"], r["resolution"]): r for r in report["results"]} for report in _reports(tmp_path).values()
    )
    for resolution in ("15min", "1h", "1h->15min"):
        # Sin desgaste en el objetivo, el despacho no cambia y rainflow escala exactamente 3 a 1.
        a, b = expensive[("none", resolution)], cheap[("none", resolution)]
        assert a["gross_revenue_usd"] == pytest.approx(b["gross_revenue_usd"])
        assert a["rainflow_degradation_cost_usd"] == pytest.approx(3.0 * b["rainflow_degradation_cost_usd"])
        # Con desgaste en el objetivo, un reemplazo más barato hace ciclar más.
        a, b = expensive[("xu_kirschen_pwl", resolution)], cheap[("xu_kirschen_pwl", resolution)]
        assert b["efc_rainflow"] > 1.5 * a["efc_rainflow"]


@pytest.mark.parametrize("target", ["evaluate_dispatch", "solve_oracle"])
def test_inconsistent_replacement_cost_aborts_without_writing(
    benchmark: ModuleType,
    run: Run,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    target: str,
) -> None:
    """Si uno de los dos lados usara otro costo de reemplazo, la corrida no se guarda."""
    real = getattr(benchmark, target)

    def with_other_cost(*args: Any, **kwargs: Any) -> Any:
        changed = [
            replace(arg, replacement_cost_usd_per_mwh=100_000.0) if hasattr(arg, "stress_a") else arg for arg in args
        ]
        return real(*changed, **kwargs)

    monkeypatch.setattr(benchmark, target, with_other_cost)
    assert run("--replacement-cost", "300000") == 1
    assert "no concilia" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------
# Horizonte móvil, cambios de hora y avance
# ---------------------------------------------------------------------------
def _market_from(day: str, days: int) -> pd.DataFrame:
    """Días locales completos desde ``day``, con su largo real (92, 96 o 100 cuartos)."""
    first, last = (
        pd.Timestamp(day).tz_localize(TZ_LOCAL, nonexistent="shift_forward") + pd.DateOffset(days=d) for d in (0, days)
    )
    index = pd.date_range(first.tz_convert("UTC"), last.tz_convert("UTC"), freq="15min", inclusive="left")
    hour = np.asarray(index.tz_convert(TZ_LOCAL).hour)
    price = np.where((hour >= 11) & (hour < 16), 0.0, 60.0) + 60.0 * np.exp(-(((hour - 20.0) / 2.0) ** 2))
    return assemble_canonical_df(index, NODE, price + np.arange(len(index)) % 7, "R", False)


@pytest.mark.parametrize(
    "day, days, n_quarters",
    [
        ("2024-09-06", 5, 5 * 96 - 4),
        ("2025-04-03", 5, 5 * 96 + 4),
        ("2026-04-04", 3, 3 * 96 + 4),
        ("2026-09-06", 3, 3 * 96 - 4),
    ],
)
def test_rolling_benchmark_handles_23_and_25_hour_days(
    run: Run, tmp_path: Path, day: str, days: int, n_quarters: int
) -> None:
    save_processed_parquet(_market_from(day, days), tmp_path / f"{NODE}_15min.parquet", "15min")
    end = (pd.Timestamp(day) + pd.Timedelta(days=days - 1)).date().isoformat()
    assert run("--start", day, "--end", end, "--rolling-horizon-hours", "48") == 0
    report = _only_report(tmp_path)
    assert (report["n_intervals"], report["n_days"], report["clipped"]) == (n_quarters, days, False)
    held = {r["strategy"]: r for r in report["results"] if r["resolution"] == "1h->15min"}
    hourly = {r["strategy"]: r for r in report["results"] if r["resolution"] == "1h"}
    for strategy, row in held.items():
        assert row["net_profit_rainflow_usd"] == pytest.approx(hourly[strategy]["net_profit_rainflow_usd"])


def test_rolling_windows_cover_every_step_and_report_progress() -> None:
    prices = _market_from("2025-04-02", 7)
    seen: List[Tuple[int, int]] = []
    result = solve_rolling_oracle(
        prices, BatteryBESS(), nmc_xu2018(n_segments=4), OracleOptions("fixed", backend="highspy"),
        on_window=lambda done, total: seen.append((done, total)),
    )
    kept = [window["kept_steps"] for window in result.diagnostics["windows"]]
    assert sum(kept) == len(prices) == len(result.dispatch) == 7 * 96 + 4
    assert seen == [(int(done), len(prices)) for done in np.cumsum(kept)]


def test_progress_is_throttled(benchmark: ModuleType, capsys: pytest.CaptureFixture) -> None:
    stamps = _market_from("2026-06-10", 4)["timestamp_local"]
    report = benchmark.window_progress("15min", stamps, every_s=0.0)
    for done in (96, 192, 288, 384):
        report(done, 384)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and "25%" in lines[0] and "2026-06-10" in lines[0] and "75%" in lines[2]
    silent = benchmark.window_progress("15min", stamps, every_s=3600.0)
    silent(96, 384)
    assert capsys.readouterr().out == ""


def test_timing_table_cuts_by_local_days(
    benchmark: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    sizes: List[int] = []
    real = benchmark.solve_oracle

    def spy(prices: pd.DataFrame, *args: Any, **kwargs: Any) -> Any:
        sizes.append(len(prices))
        return real(prices, *args, **kwargs)

    monkeypatch.setattr(benchmark, "solve_oracle", spy)
    prices = _market_from("2026-04-04", 2)  # 25 h y 24 h
    rows = benchmark.timing_table(prices, BatteryBESS(), nmc_xu2018(n_segments=2), [1, 2, 3])
    assert sizes == [100, 100, 196, 196] and [row["days"] for row in rows] == [1, 1, 2, 2]
    assert "no alcanza 3 días" in capsys.readouterr().out
