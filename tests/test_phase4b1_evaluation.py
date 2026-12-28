"""Pruebas del almacén de pronósticos, la alineación ``1h->15min``, la regla de selección y el régimen."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest
from scipy import stats

pytest.importorskip("sklearn")
pytest.importorskip("lightgbm")

import analyze_phase4a_diagnostics as phase4a
import analyze_phase4b1_regime as regime_report
from backtest.baseline_runs import HELD, ORACLE, RunSpec, run_baseline
from backtest.forecast_store import (
    ACTUAL,
    FORECAST,
    RESIDUAL,
    ForecastRunSpec,
    StoredForecaster,
    chunks,
    cut_decisions,
    decision_table,
    executed_rows,
    forecast_days,
    forecast_fingerprint,
    with_cross_node,
    with_residuals,
)
from backtest.metrics import daily_rank_correlation
from backtest.model_selection import (
    BOOSTING_GRID,
    HOLDOUT,
    LEAR_GRID,
    VALIDATION,
    choose,
    fit_groups,
    not_worse_than_best,
)
from backtest.walk_forward import decision_windows, visible_history
from data.schema import CMG_COLUMN, local_day_start_utc
from forecasting.baselines import SLOT_FORECASTERS
from forecasting.interface import ForecastError, checked_predict
from forecasting.learned import LearConfig
from tests.test_forecasting import DST_DAYS, ONE_DAY, day, local_market

RREP = 100_000.0


def stored_sma(prices: pd.DataFrame, first: dt.date, last: dt.date, lag: int = 0) -> pd.DataFrame:
    """``sma_7d`` calculado aparte y guardado como si fuera un modelo nuevo."""
    windows = decision_windows(prices, first, last, "day")
    values = [checked_predict(SLOT_FORECASTERS["sma_7d"], window.decision_ts, window.target,
                              visible_history(prices, window.decision_ts, lag)) for window in windows]
    return with_residuals(decision_table(prices, first, last), np.concatenate(values), prices)


# ---------------------------------------------------------------------------
# Almacén
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("target", ["2025-09-07", "2026-04-04"])
def test_decision_table_covers_both_days_of_each_decision(target: str) -> None:
    first, last = day(target, -1), day(target, 1)
    prices = local_market(first - 9 * ONE_DAY, last, "1h")
    table = stored_sma(prices, first, last)
    hours = DST_DAYS[target] // 4
    assert table.groupby("decision_date").size().tolist() == [24 + hours, hours + 24, 24]  # al último le falta d+1
    executed = executed_rows(table)
    assert executed["timestamp_utc"].is_unique and len(executed) == 48 + hours
    local_day = table["timestamp_local"].dt.tz_localize(None).dt.normalize()
    ahead = (local_day - table["decision_date"]).dt.days
    assert np.array_equal(ahead, table["horizon_day"])
    assert np.array_equal(table[ACTUAL], prices[CMG_COLUMN].loc[table["timestamp_utc"]])
    assert np.allclose(table[RESIDUAL], table[ACTUAL] - table[FORECAST], atol=1e-12)


def test_cut_decisions_never_crosses_the_last_day() -> None:
    first, last = day("2025-06-10"), day("2025-06-14")
    prices = local_market(first - 9 * ONE_DAY, last, "1h")
    table = stored_sma(prices, first, last)
    cut = cut_decisions(table, first + ONE_DAY, last - ONE_DAY)
    pd.testing.assert_frame_equal(cut, stored_sma(prices, first + ONE_DAY, last - ONE_DAY))
    with pytest.raises(ValueError, match="Faltan decisiones"):
        cut_decisions(table, first - ONE_DAY, last)
    assert forecast_fingerprint(cut) != forecast_fingerprint(table)
    altered = cut.assign(**{FORECAST: cut[FORECAST].where(cut.index != 5, 1.0)})
    assert forecast_fingerprint(cut) != forecast_fingerprint(altered)


def test_stored_forecasts_are_matched_by_decision_and_instant() -> None:
    first, last = day("2025-06-10"), day("2025-06-12")
    prices = local_market(first - 9 * ONE_DAY, last, "1h")
    table = stored_sma(prices, first, last)
    by_decision = [table[table["decision_date"] == date] for date in table["decision_date"].unique()]
    shuffled = pd.concat(by_decision[::-1])
    model = StoredForecaster("m", shuffled)
    for window in decision_windows(prices, first, last, "day"):
        expected = table[table["decision_date"] == pd.Timestamp(window.day)][FORECAST].to_numpy()
        assert np.array_equal(model.predict(window.decision_ts, window.target, prices), expected)
        assert np.array_equal(model.predict(window.decision_ts, window.target[:7], prices), expected[:7])
        late = window.target + pd.Timedelta(days=2)
        with pytest.raises(ForecastError, match="no hay un pronóstico guardado"):
            model.predict(window.decision_ts, late, prices)
    with pytest.raises(ForecastError):
        model.predict(local_day_start_utc(first - ONE_DAY), prices.index[:24], prices)


def test_chunks_cover_the_range_once_and_give_the_same_forecast() -> None:
    parts = chunks(day("2025-01-15"), day("2026-12-13"))
    days = [first + offset * ONE_DAY for first, last in parts for offset in range((last - first).days + 1)]
    assert days == [day("2025-01-15", offset) for offset in range(698)]
    assert all(first.weekday() == 0 for first, _ in parts[1:])
    assert chunks(day("2025-06-10"), day("2025-06-10")) == [(day("2025-06-10"),) * 2]

    first, last = day("2025-06-12"), day("2025-06-18")
    own, other = (local_market(day("2025-04-28"), last, "1h", seed=seed) for seed in (1, 2))
    prices, config = with_cross_node(own, other), [LearConfig("asinh+sinh", 30, "bic", False, 7)]
    config.append(replace(config[0], transform="asinh+duan"))
    whole = forecast_days(prices, config, 24, (first, last), last)
    spans = ((first, day("2025-06-15")), (day("2025-06-16"), last))
    pieces = [forecast_days(prices, config, 24, span, last) for span in spans]
    assert np.array_equal(whole, np.vstack(pieces)) and whole.shape == (len(decision_table(prices, first, last)), 2)
    with pytest.raises(ValueError, match="mismos instantes"):
        with_cross_node(own, other.iloc[1:])


# ---------------------------------------------------------------------------
# Motor y alineación 1h->15min
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("target, lag", [("2025-09-07", 0), ("2026-04-04", 24)])
def test_hourly_dispatch_is_aligned_with_its_quarters(target: str, lag: int) -> None:
    """Días de 23 y 25 horas: cada cuarto hereda pronóstico y potencia de **su** hora, y el neto no cambia."""
    first, last = day(target, -1), day(target)
    quarter = local_market(first - 9 * ONE_DAY, last)
    hourly = quarter.iloc[::4].assign(**{CMG_COLUMN: quarter[CMG_COLUMN].to_numpy().reshape(-1, 4).mean(axis=1)})
    table = stored_sma(hourly, first, last, lag)
    spec = ForecastRunSpec("SINTETICO", first, last, RREP, lag, "ensemble", "1h", "sha",
                           forecast_sha256=forecast_fingerprint(table))
    runs = run_baseline(spec, quarter, hourly, StoredForecaster("ensemble", table))
    by_hour, held = runs["1h"].ledger, runs[HELD].ledger
    assert len(by_hour) == 24 + DST_DAYS[target] // 4 and len(held) == 4 * len(by_hour)
    source = by_hour.loc[held.index.floor("h")]
    for name in ("forecast_usd_mwh", "charge_mw", "discharge_mw"):
        assert np.allclose(held[name].to_numpy(), source[name].to_numpy(), atol=1e-9), name
    assert np.array_equal(held.index.floor("h").unique(), by_hour.index)
    executed = executed_rows(table).set_index("timestamp_utc")[FORECAST]
    assert np.array_equal(by_hour["forecast_usd_mwh"].to_numpy(), executed.to_numpy())
    assert np.array_equal(held[CMG_COLUMN], quarter[CMG_COLUMN].loc[held.index])
    assert held[["charge_mw", "discharge_mw"]].to_numpy().any()
    nets = [runs[name].report["summary"]["neto_usd"] for name in ("1h", HELD)]
    assert nets[0] == pytest.approx(nets[1], abs=1e-6)

    same = run_baseline(replace(spec, model="sma_7d"), quarter, hourly)  # el modelo del catálogo, sin tabla
    pd.testing.assert_frame_equal(same["1h"].ledger, by_hour)
    assert runs["1h"].report["track"] == "day_ahead"
    assert spec.identity("1h") == {**RunSpec.identity(spec, "1h"), "forecast_sha256": spec.forecast_sha256}


# ---------------------------------------------------------------------------
# Orden intradiario y selección
# ---------------------------------------------------------------------------
def test_daily_rank_correlation_matches_scipy() -> None:
    rng, sizes = np.random.default_rng(6), [23, 24, 25, 24, 24]
    number = np.repeat(np.arange(5), sizes)
    actual = np.maximum(rng.normal(20.0, 40.0, number.size), 0.0)  # con empates en cero
    forecast = np.maximum(actual + rng.normal(0.0, 30.0, number.size), 0.0)
    actual[number == 3], forecast[number == 4] = 0.0, 12.0
    result = daily_rank_correlation(actual, forecast, pd.Timestamp("2025-04-04") + pd.to_timedelta(number, "D"))
    expected = [stats.spearmanr(actual[number == each], forecast[number == each]).statistic for each in range(3)]
    assert np.allclose(result[:3], expected)
    assert np.isnan(result[3]), "con precio constante no hay orden que acertar"
    assert result[4] == 0.0, "un pronóstico plano no ordena nada"


def test_the_filter_rejects_a_worse_order_and_the_net_decides() -> None:
    rng = np.random.default_rng(8)
    base, noise = rng.normal(0.4, 0.2, 180), rng.normal(0.0, 0.05, 180)
    skill = np.column_stack([base, *(base - gap + noise - noise.mean() for gap in (0.10, 0.001))])
    skill[7] = np.nan
    assert not_worse_than_best(skill).tolist() == [True, False, True]
    net = np.tile([100.0, 900.0, 200.0], (180, 1))
    assert choose(skill, net) == 2  # el 1 gana más, pero ordena peor; el 0 ordena mejor, pero gana menos que el 2
    assert choose(skill[:, [0, 0]], net[:, [0, 0]]) == 0


def test_grids_contain_every_comparison_and_share_fits() -> None:
    assert VALIDATION[1] + ONE_DAY == HOLDOUT[0] == dt.date(2025, 7, 15) and HOLDOUT[1] == dt.date(2026, 12, 13)
    assert (HOLDOUT[1] - HOLDOUT[0]).days + 1 == 517
    assert {config.transform for config in LEAR_GRID} == {"crudo", "asinh+sinh", "asinh+duan"}
    assert {config.window_days for config in LEAR_GRID} == {84, 182, None}
    assert {(config.loss, config.transform) for config in BOOSTING_GRID} == {
        ("l2", "crudo"), ("huber", "crudo"), ("l2", "asinh+sinh"), ("l2", "asinh+duan")}
    for grid in (LEAR_GRID, BOOSTING_GRID):
        assert len(set(grid)) == len(grid) and not any(config.cross_node for config in grid)
        groups = fit_groups(grid)
        assert sorted(number for group in groups for number in group) == list(range(len(grid)))
        for group in groups:
            assert len({replace(grid[number], transform="crudo") for number in group}) == 1
            assert len(group) == (1 if grid[group[0]].transform == "crudo" else 2)


# ---------------------------------------------------------------------------
# Régimen de precios
# ---------------------------------------------------------------------------
def test_regime_tables_match_a_direct_calculation() -> None:
    """Dos barras inventadas: el precio de la segunda mitad de 2026 se duplica en una y no cambia en la otra."""
    last = day("2026-12-13")
    markets = {node: local_market(regime_report.DATA_START, last, seed=seed, floor=0.0)
               for node, seed in zip(phase4a.NODES, (3, 4))}
    south = markets[phase4a.PMONTT]
    late = south.index >= local_day_start_utc(day("2026-07-01"))
    south = south.assign(**{CMG_COLUMN: south[CMG_COLUMN].where(~late, 2.0 * south[CMG_COLUMN])})
    markets[phase4a.PMONTT] = south
    settled = pd.date_range("2024-08-12", "2026-12-20")
    net = {(node, RREP, 0, HELD, ORACLE): pd.Series(float(level), index=settled)
           for node, level in zip(phase4a.NODES, (500, 300))}
    runs = phase4a.Runs({phase4a.NET: pd.DataFrame(net)}, pd.DataFrame({"n_intervals": 24.0}, index=settled), {})
    inside = south.index >= local_day_start_utc(day("2024-08-12"))
    price = pd.DataFrame({node: market[CMG_COLUMN][inside] for node, market in markets.items()})
    local = markets[phase4a.CRUCERO]["timestamp_local"][inside].dt
    saved = phase4a.Market(price, {0: price + 5.0}, pd.DatetimeIndex(local.tz_localize(None).dt.normalize()),
                           local.hour.to_numpy())
    tables = regime_report.regime_tables(markets, runs, saved, phase4a.Sampler(14.0, 200, 1))

    quarters = tables["regimen_trimestral"].set_index(["node", "trimestre"])
    assert len(quarters) == 20 and quarters["n_dias"].groupby(level=1).first().to_dict()["2026Q4"] == 74
    chosen = south["timestamp_local"].dt.tz_localize(None).dt.to_period("Q") == "2026Q3"
    sample, row = south[CMG_COLUMN][chosen], quarters.loc[(phase4a.PMONTT, "2026Q3")]
    by_day = sample.groupby(south["timestamp_local"][chosen].dt.date)
    assert row["spread_p90_p10_usd_mwh"] == pytest.approx((by_day.quantile(0.9) - by_day.quantile(0.1)).mean())
    assert row["p95_usd_mwh"] == pytest.approx(np.quantile(sample, 0.95))
    assert row["p95_usd_mwh_lo95"] - 0.5 <= row["p95_usd_mwh"] <= row["p95_usd_mwh_hi95"] + 0.5
    assert row["cero_pct"] == pytest.approx(100.0 * (sample == 0.0).mean())
    assert row["sobre_100_pct"] == pytest.approx(100.0 * (sample > 100.0).mean())
    within = sample.groupby(sample.index.floor("h")).std(ddof=0)
    assert row["std_intrahora_usd_mwh"] == pytest.approx(within.mean(), rel=1e-3)
    assert quarters["spearman_sma_7d"].to_numpy() == pytest.approx(1.0)  # correr el nivel no altera el orden
    assert row["techo_usd_mw_yr"] == pytest.approx(500.0 / 10.0 * 365.0)

    years = tables["regimen_interanual"].set_index(["tramo", "node", "medida"])
    change: Dict[str, List[float]] = {}
    for node in phase4a.NODES:
        row = years.loc[("desde el 1 de julio", node, "media_usd_mwh")]
        change[node] = [row["cambio_lo95"], row["cambio"], row["cambio_hi95"]]
        assert row["cambio"] == pytest.approx(row["2026"] - row["2025"])
    assert change[phase4a.PMONTT][0] > 50.0  # duplicar un precio de ~70 se detecta
    assert change[phase4a.CRUCERO][0] < 0.0 < change[phase4a.CRUCERO][2]
    profile = tables["regimen_perfil_horario"]
    assert len(profile) == 2 * 2 * 2 * 24 and profile["cmg_usd_mwh"].notna().all()
