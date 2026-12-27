"""Pruebas del diagnóstico 4A.5: bootstrap, HAC, ventanas, descomposiciones y el script completo."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from backtest.baseline_runs import BASELINES, RunSpec
from backtest.diagnostics import WINDOWS, calendar_periods, cut_days, split_regret, top_days, top_sum
from backtest.inference import (
    correlation,
    correlation_moments,
    estimate,
    holm,
    mean_test,
    newey_west_variance,
    percentile_interval,
    ratio,
    stationary_bootstrap,
)
from backtest.run_store import run_files
from data.schema import CMG_COLUMN

SEED = (7, 1)


def dependent_series(n: int, phi: float = 0.6) -> np.ndarray:
    """AR(1) de media 0,3."""
    noise = np.random.default_rng(5).normal(size=n)
    for step in range(1, n):
        noise[step] += phi * noise[step - 1]
    return noise + 0.3


# ---------------------------------------------------------------------------
# Bootstrap estacionario
# ---------------------------------------------------------------------------
def test_bootstrap_variance_is_the_theoretical_one_of_the_stationary_scheme() -> None:
    """Politis y Romano (1994), lema 1: depende del largo medio de bloque y de que el tramo sea circular."""
    x, block = dependent_series(120), 14.0
    n, centred = x.size, x - x.mean()
    circular = np.array([centred @ np.roll(centred, -k) / n for k in range(n)])
    k = np.arange(1, n)
    weights = (1 - k / n) * (1 - 1 / block) ** k + (k / n) * (1 - 1 / block) ** (n - k)
    expected = (circular[0] + (weights * circular[1:]).sum()) / n
    means = stationary_bootstrap([n], block, 40_000, SEED) @ x / n
    assert means.mean() == pytest.approx(x.mean(), abs=0.01)
    assert means.var() == pytest.approx(expected, rel=0.03)
    assert expected > 2.5 * x.var() / n  # sin bloques el intervalo sería demasiado angosto


def test_bootstrap_is_reproducible_and_never_mixes_segments() -> None:
    counts = stationary_bootstrap([50, 30, 1], 14.0, 200, SEED)
    np.testing.assert_array_equal(counts, stationary_bootstrap([50, 30, 1], 14.0, 200, SEED))
    assert not np.array_equal(counts, stationary_bootstrap([50, 30, 1], 14.0, 200, (7, 2)))
    for part, length in ((counts[:, :50], 50), (counts[:, 50:80], 30), (counts[:, 80:], 1)):
        assert (part.sum(axis=1) == length).all()
    with pytest.raises(ValueError, match="tramos"):
        stationary_bootstrap([50, 0], 14.0, 200, SEED)


def test_differences_are_paired_by_day() -> None:
    x = dependent_series(200)
    counts = stationary_bootstrap([200], 14.0, 500, SEED)
    hours = np.full(200, 24.0)
    both = estimate(counts, np.stack([np.column_stack([x, x + 1.0]), np.column_stack([hours, hours])], axis=-1), ratio)
    np.testing.assert_allclose(both.value, [x.mean() / 24.0, (x.mean() + 1.0) / 24.0], rtol=1e-12)
    np.testing.assert_allclose(both.high - both.low, (both.high - both.low)[0], rtol=1e-9)
    gap = estimate(counts, np.column_stack([np.ones(200), hours]), ratio)
    assert (gap.low, gap.high) == pytest.approx((1.0 / 24.0, 1.0 / 24.0), rel=1e-12)


def test_percentile_interval_level() -> None:
    np.testing.assert_allclose(percentile_interval(np.arange(1001.0)), [25.0, 975.0])


# ---------------------------------------------------------------------------
# HAC
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lags", [0, 1, 7, 14])
def test_newey_west_is_the_bartlett_quadratic_form(lags: int) -> None:
    x = dependent_series(150)
    centred, position = x - x.mean(), np.arange(150)
    kernel = np.clip(1.0 - np.abs(position[:, None] - position) / (lags + 1.0), 0.0, None)
    assert newey_west_variance(x, lags) == pytest.approx(centred @ kernel @ centred / 150, rel=1e-12)


def test_mean_test_matches_student_without_lags_and_is_stricter_under_persistence() -> None:
    x = dependent_series(300)
    plain, robust = mean_test(x, 0), mean_test(x, 14)
    reference = stats.ttest_1samp(x, 0.0)
    assert plain is not None and robust is not None
    assert (plain.t_stat, plain.p_value) == pytest.approx((reference.statistic, reference.pvalue), rel=1e-10)
    assert robust.mean == plain.mean and robust.std_error > 1.4 * plain.std_error and robust.p_value > plain.p_value


def test_mean_test_is_undefined_for_identical_strategies() -> None:
    assert mean_test(np.zeros(100), 7) is None
    with pytest.raises(ValueError, match="rezagos"):
        newey_west_variance(np.arange(5.0), 5)


def test_holm_adjustment() -> None:
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(holm([0.5, 0.9]), [1.0, 1.0])


# ---------------------------------------------------------------------------
# Correlación por sumas diarias
# ---------------------------------------------------------------------------
def test_correlation_from_daily_sums_equals_the_direct_one_in_sample_and_in_each_replica() -> None:
    rng = np.random.default_rng(3)
    x = 500.0 + rng.normal(size=400)
    y = 0.5 * x + rng.normal(size=400)
    y[::37] = np.nan
    day = np.repeat(np.arange(100), 4)
    moments = correlation_moments(x, y, day, 100)
    assert float(correlation(moments.sum(axis=0))) == pytest.approx(pd.Series(x).corr(pd.Series(y)), rel=1e-10)
    counts = stationary_bootstrap([100], 5.0, 3, SEED)
    for replica, weights in zip(correlation(counts @ moments), counts):
        rows = np.repeat(np.arange(400), weights.astype(int)[day])
        assert replica == pytest.approx(pd.Series(x[rows]).corr(pd.Series(y[rows])), rel=1e-9)


def test_correlation_with_a_constant_day_is_undefined_not_noise() -> None:
    """Un día de precio constante tiene todos sus rangos empatados: no hay orden que acertar.

    El día de 100 cuartos corre la media global, así que el día plano no queda en cero sino en una constante.
    """
    normal, long = np.arange(1.0, 97.0), np.arange(1.0, 101.0)
    ranks, expected = np.concatenate([normal, np.full(96, 48.5), long]), np.concatenate([normal, normal, long[::-1]])
    by_day = correlation(correlation_moments(ranks, expected, np.repeat([0, 1, 2], [96, 96, 100]), 3))
    np.testing.assert_allclose(by_day, [1.0, np.nan, -1.0], rtol=1e-12)


# ---------------------------------------------------------------------------
# Ventanas y calendario
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name, first, last", [
    ("861d", "2024-08-12", "2026-12-20"), ("854d", "2024-08-12", "2026-12-13"),
    ("524d", "2025-07-15", "2026-12-20"), ("517d", "2025-07-15", "2026-12-13"),
])
def test_windows_have_the_days_in_their_name(name: str, first: str, last: str) -> None:
    table = pd.DataFrame({"usd": 1.0}, index=pd.date_range("2024-08-12", "2026-12-20"))
    cut = cut_days(table, *WINDOWS[name])
    assert (len(cut), str(cut.index[0].date()), str(cut.index[-1].date())) == (int(name[:-1]), first, last)


def test_cut_days_rejects_missing_repeated_or_unsorted_days() -> None:
    days = pd.date_range("2026-03-01", "2026-03-10")
    table, first, last = pd.DataFrame({"usd": range(10)}, index=days), dt.date(2026, 3, 2), dt.date(2026, 3, 5)
    assert cut_days(table, first, last)["usd"].tolist() == [1, 2, 3, 4]
    order = [0, 1, 3, 2, 4, 5, 6, 7, 8, 9]
    broken = (table.drop(days[3]), pd.concat([table, table.iloc[[3]]]).sort_index(), table.iloc[order])
    for bad in broken:
        with pytest.raises(ValueError, match="exactamente un registro por día"):
            cut_days(bad, first, last)
    for span in ((last, first), (first, dt.date(2026, 3, 11))):
        with pytest.raises(ValueError, match="exactamente un registro por día"):
            cut_days(table, *span)


def test_calendar_periods_partition_the_window() -> None:
    first, last = WINDOWS["854d"]
    periods = calendar_periods(first, last)
    for kind, count in (("año", 3), ("trimestre", 10), ("estación", 4)):
        chosen = [period for period in periods if period.kind == kind]
        days = [day for period in chosen for span in period.spans for day in pd.date_range(*span)]
        assert len(chosen) == count and sorted(days) == list(pd.date_range(first, last))
    spring = next(period for period in periods if period.name == "Q4 primavera")
    assert spring.spans == [(dt.date(2024, 10, 1), dt.date(2024, 12, 31)),
                            (dt.date(2025, 10, 1), dt.date(2025, 12, 31)), (dt.date(2026, 10, 1), last)]


# ---------------------------------------------------------------------------
# Regret y colas
# ---------------------------------------------------------------------------
def test_regret_parts_add_up_and_isolate_each_cause() -> None:
    rng = np.random.default_rng(2)
    sums = rng.uniform(10.0, 100.0, (20, 6))
    gross_top, _, wear_top, gross, _, wear = sums.T
    np.testing.assert_allclose(sum(split_regret(sums)), (gross_top - wear_top) - (gross - wear), rtol=1e-10)
    same_margin = split_regret(np.array([100.0, 2.0, 7.0, 50.0, 1.0, 7.0]))  # la mitad de energía, igual margen
    same_energy = split_regret(np.array([100.0, 2.0, 7.0, 60.0, 2.0, 9.0]))  # igual energía, peor margen
    assert tuple(map(float, same_margin)) == (50.0, 0.0, 0.0) and tuple(map(float, same_energy)) == (0.0, 40.0, 2.0)


def test_top_days_and_their_sum() -> None:
    assert [top_days(n, 0.05) for n in (854, 860, 861, 10)] == [43, 43, 44, 1]
    values = np.random.default_rng(4).normal(size=60)
    counts = np.vstack([np.ones(60), stationary_bootstrap([60], 5.0, 20, SEED)])
    result = top_sum(values, [3, 6], counts)
    for replica, weights in zip(result, counts):
        sample = np.sort(np.repeat(values, weights.astype(int)))[::-1]
        np.testing.assert_allclose(replica, [sample[:3].sum(), sample[:6].sum()], rtol=1e-12)


# ---------------------------------------------------------------------------
# Script completo sobre corridas sintéticas (no optimiza nada)
# ---------------------------------------------------------------------------
SPANS = {"861d": (dt.date(2026, 3, 10), dt.date(2026, 5, 8)), "854d": (dt.date(2026, 3, 10), dt.date(2026, 5, 1)),
         "524d": (dt.date(2026, 4, 1), dt.date(2026, 5, 8)), "517d": (dt.date(2026, 4, 1), dt.date(2026, 5, 1))}
RREP = 100_000.0
Tables = Dict[Tuple[str, float, int, str, str], pd.DataFrame]


@pytest.fixture(scope="module")
def script() -> ModuleType:
    """El script, con un solo ``R_rep`` y una media móvil que quepa en las ventanas cortas."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "analyze_phase4a_diagnostics.py"
    spec = importlib.util.spec_from_file_location("analyze_phase4a_diagnostics", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    setattr(module, "RREPS", (RREP,))
    setattr(module, "TRAILING_DAYS", 10)
    return module


@pytest.fixture(scope="module")
def saved(script: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> Tuple[Path, Tables]:
    """84 corridas de 60 días (el 4 de abril tiene 25 h) con P&L inventado, cada una con sus cuatro archivos."""
    folder, (first, last) = tmp_path_factory.mktemp("corridas"), SPANS["861d"]
    days, rng = pd.date_range(first, last), np.random.default_rng(9)
    stamps = pd.date_range(f"{first}", f"{last} 23:45", freq="15min", tz="America/Santiago")
    hour, tables = stamps.hour + stamps.minute / 60.0, {}
    quarters = pd.Series(1, index=stamps.tz_localize(None).normalize()).groupby(level=0).sum().to_numpy()
    for shift, node in enumerate(script.NODES):
        price = 60.0 + 40.0 * np.cos((hour - 20.0 - 3 * shift) / 3.8) + rng.normal(0.0, 25.0, len(stamps))
        ledger = pd.DataFrame(
            {"timestamp_local": stamps, CMG_COLUMN: np.maximum(price, 0.0),
             "forecast_usd_mwh": price + rng.normal(0.0, 20.0, len(stamps))}, index=stamps.tz_convert("UTC"))
        ledger.to_parquet(folder / "despacho")
        dispatch = (folder / "despacho").read_bytes()
        for lag, resolution, model in product((0, 24), ("15min", "1h", "1h->15min"), BASELINES):
            gross, wear = rng.normal(900.0, 300.0, len(days)), rng.uniform(100.0, 300.0, len(days))
            daily = pd.DataFrame({
                "date": days, "n_intervals": quarters // (4 if resolution == "1h" else 1), "desgaste_usd": wear,
                "pnl_daily_gross_usd": gross, "pnl_daily_net_usd": gross - wear, "efc_approx": 0.8,
                "energy_discharged_mwh": rng.uniform(20.0, 40.0, len(days)), "soc_start_mwh": 20.0, "soc_end_mwh": 20.0,
            })
            freq = "15min" if resolution == "15min" else "1h"
            identity = RunSpec(node, first, last, RREP, lag, model, freq, f"sha-{node}").identity(resolution)
            report = {"label": model, "track": BASELINES[model], "identity": identity,
                      "summary": {"neto_usd": float((gross - wear).sum())}}
            files = run_files(folder, f"{node}_{lag}_{resolution.replace('->', '-to-')}_{model}")
            files.json.write_text(json.dumps(report), encoding="utf-8")
            files.csv.write_text("", encoding="utf-8")
            daily.to_parquet(files.daily, index=False)
            files.dispatch.write_bytes(dispatch)
            tables[node, RREP, lag, resolution, model] = daily.set_index("date")
    return folder, tables


@pytest.fixture
def run(
    script: ModuleType, saved: Tuple[Path, Tables], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[str], int]:
    """Corre el script sobre ``saved`` con ventanas cortas y pocas réplicas."""
    for name, span in SPANS.items():
        monkeypatch.setitem(WINDOWS, name, span)
    options = ["--input-dir", str(saved[0]), "--replicas", "100"]
    return lambda output: int(script.main([*options, "--output-dir", str(tmp_path / output)]))


def test_script_is_reproducible_and_matches_the_saved_series(
    run: Callable[[str], int], saved: Tuple[Path, Tables], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    figures = pytest.importorskip("phase4a_figures", reason="matplotlib es opcional")
    monkeypatch.setitem(figures.STYLE, "savefig.dpi", 60)
    assert run("a") == 0
    monkeypatch.setattr(figures, "draw_figures", lambda *args: [])  # salen de las tablas: basta dibujarlas una vez
    assert run("b") == 0
    a, b = ({path.name: path.read_bytes() for path in (tmp_path / name).iterdir()} for name in "ab")
    drawings = {name: content for name, content in a.items() if name.endswith(".png")}
    assert set(drawings) == {f"{name}.png" for name, _ in figures.FIGURES}
    assert all(content.startswith(b"\x89PNG") for content in drawings.values())
    assert b == {name: content for name, content in a.items() if name not in drawings}

    def net(window: str, node: str, lag: int, resolution: str, model: str) -> pd.Series:
        first, last = SPANS[window]
        return saved[1][node, RREP, lag, resolution, model]["pnl_daily_net_usd"].loc[f"{first}":f"{last}"]

    def rate(usd: pd.Series) -> float:
        hours = 24.0 * len(usd) + (pd.Timestamp("2026-04-04") in usd.index)
        return float(usd.sum() / 10.0 * 8760.0 / hours)

    tables = {name: pd.read_csv(tmp_path / "a" / f"{name}.csv")
              for name in ("a1_ventanas", "b1_prima_subhoraria", "b2_tests_pareados", "c3_regret")}
    assert len(tables["a1_ventanas"]) == 4 * 84 and json.loads(a["resumen.json"])["corridas"]["n"] == 84
    for row in tables["a1_ventanas"].itertuples():
        own = net(row.ventana, row.node, row.lag, row.resolution, row.model)
        assert row.n_dias == len(own) and row.neto_usd == pytest.approx(own.sum(), rel=1e-9)
        assert row.neto_usd_mw_yr == pytest.approx(rate(own), rel=1e-9)
        assert row.neto_usd_mw_yr_lo95 < row.neto_usd_mw_yr < row.neto_usd_mw_yr_hi95
    for row in tables["b1_prima_subhoraria"].itertuples():
        fine, held = (net(row.ventana, row.node, row.lag, label, row.model) for label in ("15min", "1h->15min"))
        assert row.prima_15min_usd == pytest.approx((fine - held).sum(), rel=1e-9)
        assert row.prima_15min_pct == pytest.approx(100.0 * (fine.sum() / held.sum() - 1.0), rel=1e-9)
    for row in tables["b2_tests_pareados"].query("familia == 'day-ahead'").itertuples():
        ours, rival = (net(row.ventana, row.node, row.lag, row.resolution, model) for model in ("sma_7d", row.B))
        assert row.dif_usd_mw_yr == pytest.approx(rate(ours - rival), rel=1e-9)
        assert max(row.p_hac14, 0.0) <= row.p_holm <= 1.0
    for row in tables["c3_regret"].itertuples():
        top, own = (net("854d", row.node, row.lag, "15min", model) for model in ("oracle_48h_oos", "sma_7d"))
        parts = (row.volumen_usd_mw_yr, row.margen_usd_mw_yr, row.desgaste_usd_mw_yr)
        assert (row.regret_usd_mw_yr, sum(parts)) == pytest.approx((rate(top - own),) * 2, rel=1e-8)


def test_script_refuses_incomplete_or_mixed_runs(
    script: ModuleType, run: Callable[[str], int], saved: Tuple[Path, Tables], tmp_path: Path,
    capsys: pytest.CaptureFixture
) -> None:
    files = run_files(saved[0], f"{script.CRUCERO}_24_15min_dow_4w")
    original, daily = files.json.read_text(encoding="utf-8"), files.daily.read_bytes()
    report = json.loads(original)

    def refuses(message: str) -> None:
        assert run("out") == 2 and message in capsys.readouterr().out and not (tmp_path / "out").exists()

    try:
        files.json.write_text(json.dumps({**report, "summary": {"neto_usd": 0.0}}), encoding="utf-8")
        refuses("su suma difiere en")
        mixed = {**report, "identity": {**report["identity"], "data_sha256": "otros precios"}}
        files.json.write_text(json.dumps(mixed), encoding="utf-8")
        refuses("otros precios, rango o parámetros")
        files.json.write_text(original, encoding="utf-8")
        pd.read_parquet(files.daily).drop(index=5).to_parquet(files.daily, index=False)
        refuses("exactamente un registro por día")
        files.json.unlink()
        refuses("Faltan 1 de 84 corridas")
    finally:
        files.json.write_text(original, encoding="utf-8")
        files.daily.write_bytes(daily)
