"""Pruebas de los generadores de escenarios: fuga de información, cuantiles, conformal, Schaake, puntajes y reglas."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import Any, Iterator, Tuple

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("lightgbm")

from threadpoolctl import threadpool_limits

from backtest.baseline_runs import RunSpec
from backtest.diagnostics import top_sum
from backtest.forecast_store import FORECAST, decision_table
from backtest.probabilistic import central_interval, covered, crps, pinball, randomized_pit, sample_quantiles
from backtest.risk import lower_quantile, tail_mean, volatility
from backtest.scenario_diagnostics import ablation_run, hourly_position, position_revenue, scaled_spread, with_level
from backtest.scenario_selection import QUANTILE_GRID, knee, simplest_not_worse
from backtest.scenario_store import (
    QUANTILE_COLUMNS,
    StoredScenarios,
    issued_from_table,
    mean_table,
    paths_from_table,
    paths_to_table,
    quantile_days,
    scenario_days,
    scenario_fingerprint,
)
from backtest.walk_forward import decision_windows, visible_history
from data.schema import CMG_COLUMN, local_day_start_utc
from forecasting import boosting, scenarios
from forecasting.features import daily_prices, publication_gap
from forecasting.interface import InsufficientHistoryError
from forecasting.quantiles import LEVELS, QuantileForecaster, rearranged
from forecasting.scenarios import (
    Issued,
    ScenarioConfig,
    calibrated_quantiles,
    equiprobable_values,
    outcomes,
    residual_scenarios,
    schaake_shuffle,
    similar_days,
)
from optimization.degradation import nmc_xu2018
from tests.test_forecasting import DST_DAYS, ONE_DAY, day, local_market

SIZE = 24
CONFIGS = {
    "resid_boot": ScenarioConfig("resid_boot", size=SIZE),
    "estratificado": ScenarioConfig("resid_boot", "volatilidad", size=SIZE),
    "lgbm_q_schaake": ScenarioConfig("lgbm_q_schaake", size=SIZE),
    "mezcla": ScenarioConfig("mezcla", "nivel", conformal_days=30, size=SIZE),
}
DECISIONS = ["2025-06-11", "2025-09-07", "2025-09-08", "2026-04-04", "2026-04-05"]


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(boosting, "TREES", 5)
    monkeypatch.setattr(scenarios, "MIN_HISTORY_DAYS", 25)
    monkeypatch.setattr(scenarios, "MIN_DONORS", 5)
    with threadpool_limits(1):
        yield


def world(decision: dt.date, history: int = 60, issued: int = 40) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Precios hasta ``d+1``, y pronósticos puntuales y cuantílicos inventados de las decisiones previas y de ``d``.

    Las tablas traen además el precio realizado, como las de la Fase 4B.1, para probar que nadie lo mira.
    """
    prices = local_market(decision - history * ONE_DAY, decision + ONE_DAY, "1h", floor=0.0)
    table = decision_table(prices, decision - issued * ONE_DAY, decision + ONE_DAY)
    table = table[table["decision_date"] <= pd.Timestamp(decision)].reset_index(drop=True)
    actual = prices[CMG_COLUMN].loc[table["timestamp_utc"]].to_numpy()
    rng = np.random.default_rng(4)
    guess = np.maximum(0.8 * actual + 10.0 + rng.normal(0.0, 12.0, len(table)), 0.0)
    point = table.assign(**{FORECAST: guess, "actual_usd_mwh": actual})
    today = point[point["horizon_day"] == 0].reset_index(drop=True)
    spread = 25.0 * np.array([-1.6, -1.2, -0.8, -0.5, 0.0, 0.5, 0.8, 1.2, 1.6])
    levels = np.maximum(today[FORECAST].to_numpy()[:, None] + spread, 0.0)
    return prices, point, pd.concat([today, pd.DataFrame(levels, columns=list(QUANTILE_COLUMNS))], axis=1)


def altered(frame: pd.DataFrame, rows: np.ndarray, columns: Any) -> pd.DataFrame:
    return frame.assign(**{name: np.where(rows, 900.0 - 0.7 * frame[name], frame[name]) for name in columns})


def build(name: str, data: Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], decision: dt.date, lag: int) -> Any:
    prices, point, quantiles = data
    return scenario_days(prices, point, quantiles, lag, (decision, decision), [CONFIGS[name]])[0]


# ---------------------------------------------------------------------------
# Fuga de información
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lag", [0, 24])
@pytest.mark.parametrize("name", CONFIGS)
@pytest.mark.parametrize("target", DECISIONS)
def test_unusable_prices_never_change_the_scenarios(target: str, name: str, lag: int) -> None:
    """Corromper ``d`` (y ``d-1`` con 24 h), y todo realizado de las tablas, los deja idénticos bit a bit."""
    decision = day(target)
    prices, point, quantiles = world(decision)
    hidden = min(local_day_start_utc(decision - (publication_gap(lag) - 1) * ONE_DAY),
                 local_day_start_utc(decision) - pd.Timedelta(hours=lag))
    shocked = (altered(prices, prices.index >= hidden, [CMG_COLUMN]),
               *(altered(table, np.ones(len(table), dtype=bool), ["actual_usd_mwh"]) for table in (point, quantiles)))
    a, b = (build(name, data, decision, lag) for data in ((prices, point, quantiles), shocked))
    for name_ in ("paths", "next_mean"):
        assert np.array_equal(getattr(a, name_), getattr(b, name_), equal_nan=True)
    assert scenario_fingerprint(a) == scenario_fingerprint(b)


@pytest.mark.parametrize("lag", [0, 24])
@pytest.mark.parametrize("name", CONFIGS)
def test_the_last_usable_day_does_change_the_scenarios(name: str, lag: int) -> None:
    """Con estratos se altera la última semana: un solo día puede no parecerse a hoy y no donar."""
    decision = day("2025-06-11")
    prices, point, quantiles = world(decision)
    last = decision - publication_gap(lag) * ONE_DAY
    since = last - (6 if name == "estratificado" else 0) * ONE_DAY
    inside = (prices.index >= local_day_start_utc(since)) & (prices.index < local_day_start_utc(last + ONE_DAY))
    a, b = (build(name, (series, point, quantiles), decision, lag)
            for series in (prices, altered(prices, inside, [CMG_COLUMN])))
    assert np.abs(a.paths - b.paths).max() > 0.1
    if lag == 0:
        assert np.abs(a.next_mean - b.next_mean).max() > 0.01  # el error de d+1 emitido en d-2 ya se conoce


@pytest.mark.parametrize("lag", [0, 24])
@pytest.mark.parametrize("target", ["2025-06-11", "2025-09-08", "2026-04-05"])
def test_quantile_models_are_causal(target: str, lag: int) -> None:
    decision = day(target)
    prices = local_market(decision - 60 * ONE_DAY, decision + ONE_DAY, "1h", floor=0.0)
    hidden = min(local_day_start_utc(decision - (publication_gap(lag) - 1) * ONE_DAY),
                 local_day_start_utc(decision) - pd.Timedelta(hours=lag))
    last = decision - publication_gap(lag) * ONE_DAY
    a, b, c = (quantile_days(series, 7, lag, (decision, decision)) for series in (
        prices, altered(prices, prices.index >= hidden, [CMG_COLUMN]),
        altered(prices, (prices.index >= local_day_start_utc(last)) & (prices.index < hidden), [CMG_COLUMN])))
    assert np.array_equal(a, b)
    assert np.abs(a - c).max() > 0.1
    assert a.shape == (24 + (DST_DAYS.get(target, 96) - 96) // 4, len(LEVELS))


def test_each_day_is_independent_of_the_walk() -> None:
    """Los escenarios de un día son los mismos solos que dentro de un tramo, así se pueden generar en paralelo."""
    decision = day("2025-06-11")
    prices, point, quantiles = world(decision, issued=45)
    configs = list(CONFIGS.values())
    span = (decision - 4 * ONE_DAY, decision)
    walked = scenario_days(prices, point, quantiles, 24, span, configs)
    alone = scenario_days(prices, point, quantiles, 24, (decision, decision), configs)
    for a, b in zip(walked, alone):
        assert np.array_equal(a.paths[-1], b.paths[0]) and np.array_equal(a.next_mean[-1], b.next_mean[0])
    assert not np.array_equal(walked[0].paths[0], walked[0].paths[1])


# ---------------------------------------------------------------------------
# Errores empíricos
# ---------------------------------------------------------------------------
def _issued(prices: pd.DataFrame, first: dt.date, last: dt.date, horizon: int = 0) -> Issued:
    rows = (last - first).days + 1
    return Issued(first, horizon, np.random.default_rng(2).uniform(40.0, 90.0, (rows, 24)))


@pytest.mark.parametrize("lag, horizon, last_donor", [(0, 0, 1), (0, 1, 2), (24, 0, 2), (24, 1, 3)])
def test_only_known_errors_can_be_donated(lag: int, horizon: int, last_donor: int) -> None:
    """El error de ``d+1`` tarda un día más en conocerse que el de ``d``."""
    decision, first = day("2025-06-20"), day("2025-05-01")
    prices = local_market(first - 5 * ONE_DAY, decision + ONE_DAY, "1h")
    issued = _issued(prices, first, decision, horizon)
    seen = visible_history(prices, local_day_start_utc(decision), lag)
    rows, actual = outcomes(issued, daily_prices(seen, decision - publication_gap(lag) * ONE_DAY))
    assert issued.day(rows[-1]) == decision - last_donor * ONE_DAY and rows[0] == 0
    target = issued.day(rows[-1]) + horizon * ONE_DAY
    local = prices["timestamp_local"]
    assert np.array_equal(actual[-1], prices[CMG_COLUMN][local.dt.date == target])


def test_incomplete_days_do_not_donate() -> None:
    first, changed = day("2025-08-20"), day("2025-09-07")
    prices = local_market(first - 3 * ONE_DAY, changed + 6 * ONE_DAY, "1h")
    issued = _issued(prices, first, changed + 5 * ONE_DAY)
    known = daily_prices(visible_history(prices, local_day_start_utc(changed + 5 * ONE_DAY), 0), changed + 4 * ONE_DAY)
    rows, _ = outcomes(issued, known)
    assert issued.row(changed) not in rows and rows.size == (changed - first).days + 4


def test_residual_paths_are_whole_past_errors() -> None:
    """Con tantos escenarios como donantes, cada trayectoria es el pronóstico de hoy más los 24 errores de un día."""
    decision, first = day("2025-06-20"), day("2025-05-01")
    prices = local_market(first - 3 * ONE_DAY, decision, "1h", floor=1.0)
    issued = _issued(prices, first, decision)
    known = daily_prices(visible_history(prices, local_day_start_utc(decision), 0), decision - ONE_DAY)
    rows, actual = outcomes(issued, known)
    errors, today = actual - issued.values[rows], np.full(24, 500.0)  # lejos de cero: nada se trunca
    config = ScenarioConfig("resid_boot")
    paths = residual_scenarios(issued, known, today, decision, config, rows.size)
    order = np.lexsort(paths.T)
    assert np.allclose(paths[order], (today + errors)[np.lexsort((today + errors).T)])
    fewer = residual_scenarios(issued, known, today, decision, config, 15)
    assert np.allclose(fewer.mean(axis=0), 500.0 + errors.mean(axis=0))  # elegir 15 días no mueve la esperanza
    whole_days = [first_donor for first_donor in range(rows.size) if all(  # salvo un corrimiento común por hora
        np.isclose(errors - errors[first_donor], path - fewer[0]).all(axis=1).any() for path in fewer)]
    assert len(whole_days) == 1 and np.unique(fewer.round(6), axis=0).shape[0] == 15
    low = residual_scenarios(issued, known, np.zeros(24), decision, config, 40)
    assert low.min() == 0.0
    repeated = residual_scenarios(issued, known, today, decision, config, 2 * rows.size)
    assert np.unique(repeated.round(6), axis=0, return_counts=True)[1].tolist() == [2] * rows.size
    same, tomorrow = (residual_scenarios(issued, known, today, when, config, 15)
                      for when in (decision, decision + ONE_DAY))
    assert np.array_equal(same, fewer)
    assert not np.allclose(np.sort(tomorrow, axis=0), np.sort(fewer, axis=0))  # cada fecha sortea sus propios donantes
    with pytest.raises(InsufficientHistoryError, match="con error conocido"):
        residual_scenarios(_issued(prices, decision - 10 * ONE_DAY, decision), known, today, decision, config, 10)


def test_strata_pick_similar_days() -> None:
    first = day("2025-06-02")
    level = np.repeat([20.0, 60.0, 100.0], 10)[:, None] + np.zeros((30, 24))
    ramp = np.linspace(-1.0, 1.0, 24)
    issued, rows = Issued(first, 0, level), np.arange(30)
    assert similar_days(issued, rows, np.full(24, 95.0), first, "nivel").nonzero()[0].tolist() == list(range(20, 30))
    assert similar_days(issued, rows, np.full(24, 10.0), first, "nivel").nonzero()[0].tolist() == list(range(10))
    wide = Issued(first, 0, 60.0 + np.repeat([1.0, 10.0, 30.0], 10)[:, None] * ramp)
    volatile = similar_days(wide, rows, 60.0 + 40.0 * ramp, first, "volatilidad")
    assert volatile.nonzero()[0].tolist() == list(range(20, 30))
    weekend = similar_days(issued, rows, level[0], day("2025-07-05"), "tipo_dia")
    free = (day("2025-06-20"), day("2025-06-29"))  # feriados
    expected = [n for n in rows if issued.day(n).weekday() >= 5 or issued.day(n) in free]
    assert weekend.nonzero()[0].tolist() == expected
    assert similar_days(issued, rows, level[0], first, "ninguno").all()
    assert similar_days(issued, rows[:12], level[0], day("2025-07-05"), "tipo_dia").all()  # muy pocos: usa todos


# ---------------------------------------------------------------------------
# Cuantiles, conformal y Schaake
# ---------------------------------------------------------------------------
def test_quantiles_never_cross() -> None:
    crossed = np.random.default_rng(3).normal(50.0, 30.0, (500, 9))
    fixed = rearranged(crossed)
    assert (np.diff(crossed, axis=1) < 0).any() and (np.diff(fixed, axis=1) >= 0).all()
    actual = np.random.default_rng(4).normal(50.0, 30.0, 500)
    before, after = (pinball(values[None], actual[None], LEVELS).mean() for values in (crossed, fixed))
    assert after < before  # ordenar no empeora la pérdida

    decision = day("2025-06-11")
    prices = local_market(decision - 60 * ONE_DAY, decision, "1h", floor=0.0)
    model = QuantileForecaster(15, 0)
    window = next(iter(decision_windows(prices, decision, decision, "day")))
    out = model.predict(window.decision_ts, window.target, visible_history(prices, window.decision_ts, 0))
    assert (np.diff(out, axis=1) >= 0.0).all() and out.min() >= 0.0
    assert (out[:, -1] - out[:, 0]).min() > 5.0  # cada modelo ajusta su propio nivel, no todos la mediana


def _calibration(bias: float, days: int = 400) -> Tuple[Issued, Any, np.ndarray, np.ndarray]:
    """Precios normales con cuantiles pronosticados demasiado angostos y corridos ``bias``."""
    from scipy.stats import norm

    rng, first = np.random.default_rng(6), day("2024-08-01")
    level = 200.0 + 30.0 * np.sin(np.arange(24) / 24 * 2 * np.pi)
    prices = level + rng.normal(0.0, 20.0, (days, 24))
    quantiles = level[:, None] + bias + 8.0 * norm.ppf(LEVELS)
    issued = Issued(first, 0, np.broadcast_to(quantiles, (days + 1, 24, 9)))
    known = scenarios.DailyPrices(first, prices, prices)
    return issued, known, quantiles, level[:, None] + 20.0 * norm.ppf(LEVELS)


@pytest.mark.parametrize("bias", [0.0, 15.0, -15.0])
def test_conformal_correction_restores_coverage(bias: float) -> None:
    issued, known, today, truth = _calibration(bias)
    config = ScenarioConfig("lgbm_q_schaake", block_hours=24)
    fixed, excess = calibrated_quantiles(issued, known, today, config)
    assert np.abs(today - truth).max() > 15.0 and np.abs(fixed - truth).max() < 2.0
    below = (known.observed[:, :, None] <= issued.values[:400] + (fixed - today)).mean(axis=(0, 1))
    assert np.allclose(below, LEVELS, atol=1e-3)  # exacto en la muestra de calibración
    assert (np.diff(fixed, axis=1) >= 0.0).all()
    assert excess == pytest.approx(np.full(24, 20.0 * 0.4197), rel=0.1)  # E[z - q | z > q] de una normal al 95 %

    raw, _ = calibrated_quantiles(issued, known, today, replace(config, conformal_days=0))
    assert np.array_equal(raw, today)
    recent = calibrated_quantiles(issued, known, today, replace(config, conformal_days=30))[0]
    shocked = known.observed.copy()
    shocked[:370] += 500.0  # fuera de los últimos 30 días
    again = calibrated_quantiles(issued, scenarios.DailyPrices(known.first_day, shocked, shocked), today,
                                 replace(config, conformal_days=30))[0]
    assert np.array_equal(recent, again)


def test_conformal_blocks_are_corrected_separately() -> None:
    issued, known, today, _ = _calibration(0.0)
    prices = known.observed.copy()
    prices[:, 12:] += 100.0
    shifted = scenarios.DailyPrices(known.first_day, prices, prices)
    by_block = calibrated_quantiles(issued, shifted, today, ScenarioConfig("lgbm_q_schaake", block_hours=6))[0] - today
    assert np.abs(by_block[:12, 4]).max() < 3.0 and np.abs(by_block[12:, 4] - 100.0).max() < 3.0


def test_equiprobable_values_reproduce_quantiles_and_tail() -> None:
    quantiles = np.vstack([np.linspace(20.0, 180.0, 9), np.zeros(9)])
    excess = np.array([40.0, 0.0])
    values = equiprobable_values(quantiles, excess, 10_000)
    assert (np.diff(values, axis=0) >= 0.0).all() and values.min() == 0.0
    assert np.allclose(np.quantile(values[:, 0], LEVELS), quantiles[0], atol=0.2)
    assert values[values[:, 0] > 180.0, 0].mean() == pytest.approx(180.0 + 40.0, rel=0.01)
    assert not values[:, 1].any()
    assert equiprobable_values(quantiles, excess, 100)[0, 0] == pytest.approx(2.0)  # 20 - 20 * (0,05 - 0,005) / 0,05


def test_schaake_keeps_marginals_and_copies_ranks() -> None:
    rng = np.random.default_rng(1)
    template = rng.normal(size=(60, 1)) + 0.3 * rng.normal(size=(60, 24))
    values = np.sort(rng.exponential(50.0, (60, 24)), axis=0)
    out = schaake_shuffle(values, template, np.random.default_rng(2))
    assert np.array_equal(np.sort(out, axis=0), values)
    assert np.array_equal(out.argsort(axis=0), template.argsort(axis=0))
    unshuffled = values[rng.permuted(np.tile(np.arange(60), (24, 1)), axis=1).T, np.arange(24)]
    assert np.corrcoef(out[:, 3], out[:, 15])[0, 1] > 0.7 > abs(np.corrcoef(unshuffled[:, 3], unshuffled[:, 15])[0, 1])
    tied = np.where(np.arange(60)[:, None] < 40, 0.0, template)  # 40 días en cero: el azar decide, igual en cada hora
    a, b = (schaake_shuffle(values, tied, np.random.default_rng(seed)) for seed in (2, 3))
    assert not np.array_equal(a, b) and np.array_equal(np.sort(a, axis=0), values)


# ---------------------------------------------------------------------------
# Almacén
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("target", ["2025-06-11", "2025-09-07", "2026-04-04"])
def test_stored_scenarios_follow_the_local_clock(target: str) -> None:
    decision = day(target)
    prices, point, quantiles = world(decision, issued=42)
    span = (decision - ONE_DAY, decision)
    book = scenario_days(prices, point, quantiles, 0, span, [CONFIGS["mezcla"]])[0]
    first, paths = paths_from_table(paths_to_table(book))
    assert first == span[0] and np.array_equal(paths, book.paths, equal_nan=True)
    means = mean_table(prices, book)
    source = StoredScenarios("m", means, first, paths)
    for window in decision_windows(prices, *span, "day"):
        executed = window.target[: window.n_execute]
        drawn = source.scenarios(window.day, executed)
        assert drawn.shape == (SIZE, window.n_execute) and np.isfinite(drawn).all()
        mean = source.predict(window.decision_ts, window.target, prices)
        assert np.allclose(mean[: window.n_execute], drawn.mean(axis=0), atol=1e-9) and np.isfinite(mean).all()
        hours = executed.tz_convert("America/Santiago").hour
        row = (window.day - first).days
        assert np.array_equal(drawn, paths[row][:, hours])


def test_the_fingerprint_sees_every_path() -> None:
    """Dos libros con la misma media y la misma dispersión por hora, pero otras trayectorias, no son el mismo."""
    decision = day("2025-06-11")
    book = scenario_days(*world(decision), 0, (decision, decision), [CONFIGS["mezcla"]])[0]
    shuffled = book.paths.copy()
    shuffled[:, :, 12:] = shuffled[:, ::-1, 12:]
    assert np.allclose(shuffled.mean(axis=1), book.paths.mean(axis=1))
    prints = {scenario_fingerprint(each) for each in (
        book, book._replace(paths=shuffled), book._replace(next_mean=book.next_mean + 1e-9),
        book._replace(first_day=decision + ONE_DAY))}
    assert len(prints) == 4 and scenario_fingerprint(book._replace(paths=book.paths.copy())) in prints


def test_issued_tables_keep_the_first_pass_of_the_repeated_hour() -> None:
    decision = day("2026-04-04")
    _, point, _ = world(decision)
    issued = issued_from_table(point, 0, [FORECAST])
    rows = point[(point["decision_date"] == pd.Timestamp(decision)) & (point["horizon_day"] == 0)]
    assert len(rows) == 25 and np.array_equal(issued.values[-1], rows[FORECAST].to_numpy()[:24])
    spring = issued_from_table(world(day("2025-09-07"))[1], 0, [FORECAST]).values[-1]
    assert np.isnan(spring[0]) and np.isfinite(spring[1:]).all()


# ---------------------------------------------------------------------------
# Puntajes, riesgo y reglas
# ---------------------------------------------------------------------------
def test_crps_and_pinball_match_their_definitions() -> None:
    rng = np.random.default_rng(7)
    samples, actual = rng.gamma(2.0, 30.0, (3, 15, 24)), rng.gamma(2.0, 30.0, (3, 24))
    samples[1, :, 5], actual[1, 5] = np.nan, np.nan
    score = crps(samples, actual)
    x, y = samples[2, :, 7], actual[2, 7]
    assert score[2, 7] == pytest.approx(np.abs(x - y).mean() - np.abs(x[:, None] - x).mean() / 2.0)
    assert np.isnan(score[1, 5]) and np.isfinite(np.delete(score[1], 5)).all()
    assert np.allclose(crps(samples[:, :1], actual), np.abs(samples[:, 0] - actual), equal_nan=True)
    quantiles = sample_quantiles(samples[[0]], [0.1, 0.9])
    loss = pinball(quantiles, actual[[0]], [0.1, 0.9])[0, 3]
    for number, level in enumerate((0.1, 0.9)):
        gap = actual[0, 3] - quantiles[0, 3, number]
        assert loss[number] == pytest.approx(level * gap if gap > 0 else (level - 1.0) * gap)


def test_calibrated_samples_look_calibrated() -> None:
    rng = np.random.default_rng(9)
    level = rng.normal(20.0, 40.0, (400, 1, 24))
    samples = np.maximum(level + rng.normal(0.0, 30.0, (400, 100, 24)), 0.0)  # con muchos ceros exactos
    actual = np.maximum(level[:, 0] + rng.normal(0.0, 30.0, (400, 24)), 0.0)
    pit = randomized_pit(samples, actual, 1)
    assert np.allclose(np.histogram(pit, 10, (0.0, 1.0))[0] / pit.size, 0.1, atol=0.012)
    assert covered(samples, actual, 0.8).mean() >= 0.8  # los ceros solo pueden subirla
    low, high = central_interval(samples, 0.8)
    assert (low <= high).all()
    centre = samples.mean(axis=1, keepdims=True)
    narrow = randomized_pit(centre + 0.3 * (samples - centre), actual, 1)
    assert np.histogram(narrow, 10, (0.0, 1.0))[0][[0, -1]].sum() / pit.size > 0.35  # muy angostos: forma de U


def test_realized_risk_measures() -> None:
    values, ones = np.random.default_rng(2).normal(5.0, 30.0, 517), np.ones((1, 517))
    ordered = np.sort(values)
    assert tail_mean(values, 0.10, ones)[0] == pytest.approx((ordered[:51].sum() + 0.7 * ordered[51]) / 51.7)
    assert tail_mean(values, 1.0, ones)[0] == pytest.approx(values.mean())
    assert lower_quantile(values, 0.05, ones)[0] == np.quantile(values, 0.05, method="inverted_cdf")
    assert volatility(values, ones)[0] == pytest.approx(values.std())
    counts = np.random.default_rng(3).multinomial(517, np.full(517, 1 / 517), 6).astype(float)
    for replica, weights in enumerate(counts):
        drawn = np.sort(np.repeat(values, weights.astype(int)))
        assert tail_mean(values, 0.10, counts)[replica] == pytest.approx((drawn[:51].sum() + 0.7 * drawn[51]) / 51.7)
        assert lower_quantile(values, 0.05, counts)[replica] == np.quantile(drawn, 0.05, method="inverted_cdf")
        assert volatility(values, counts)[replica] == pytest.approx(drawn.std())
    assert -top_sum(-values, [10], ones)[0, 0] == pytest.approx(ordered[:10].sum())
    with pytest.raises(ValueError, match="mismo número de días"):
        tail_mean(values, 0.1, np.vstack([ones, 2 * ones]))


def test_complexity_has_to_prove_itself() -> None:
    rng = np.random.default_rng(5)
    base, noise = rng.normal(30.0, 5.0, 121), rng.normal(0.0, 1.0, 121)
    noise -= noise.mean()
    assert simplest_not_worse(np.column_stack([base, base - 0.02 + noise])) == 0  # mejora dentro del ruido
    assert simplest_not_worse(np.column_stack([base, base - 1.5 + noise])) == 1
    assert simplest_not_worse(np.column_stack([base + 2.0, base + 0.01 + noise, base])) == 1  # la simple entre buenas
    assert simplest_not_worse(np.column_stack([base, base])) == 0
    leaves = [leaf for leaf, _ in QUANTILE_GRID]
    assert leaves == sorted(leaves) and all(config.conformal_days != 0 for _, config in QUANTILE_GRID)


def test_knee_of_the_frontier() -> None:
    assert knee(np.array([20.0, 19.0, 10.0, 0.0]), np.array([-150.0, -60.0, -20.0, 0.0])) == 1
    assert knee(np.array([20.0, 10.0, 0.0]), np.array([-100.0, -50.0, 0.0])) == 0  # todo sobre la recta: sin codo
    assert knee(np.array([20.0, 8.0, 0.0]), np.array([-100.0, -80.0, 0.0])) == 0  # bajo la recta
    assert knee(np.array([20.0, 21.0, 25.0]), np.array([-100.0, -50.0, 0.0])) == 0  # la aversión no cuesta nada
    scale = knee(np.array([200.0, 190.0, 100.0, 0.0]), np.array([-1.5, -0.6, -0.2, 0.0]))
    assert scale == 1, "no debe depender de las unidades"


# ---------------------------------------------------------------------------
# Posición y ablaciones
# ---------------------------------------------------------------------------
def test_position_revenue_equals_the_settled_income() -> None:
    first = day("2026-04-03")
    prices = local_market(first, first + 2 * ONE_DAY, "1h")
    rng = np.random.default_rng(1)
    ledger = prices.assign(charge_mw=rng.uniform(0, 10, len(prices)), discharge_mw=rng.uniform(0, 10, len(prices)))
    repeated = prices["is_dst_repeated_hour"].to_numpy()
    ledger.loc[repeated, CMG_COLUMN] = ledger[CMG_COLUMN].to_numpy()[np.flatnonzero(repeated) - 1]  # mismo precio
    position = hourly_position(ledger, first, 3)
    hours = daily_prices(ledger, first + 2 * ONE_DAY).observed
    income = (ledger[CMG_COLUMN] * (ledger["discharge_mw"] - ledger["charge_mw"]) / 10.0).groupby(
        ledger["timestamp_local"].dt.date).sum()
    assert np.allclose(position_revenue(hours, position), income)
    many = np.stack([hours, 2.0 * hours], axis=1)
    assert np.allclose(position_revenue(many, position), np.column_stack([income, 2.0 * income]))


def test_scaled_spread_keeps_the_daily_mean() -> None:
    _, point, _ = world(day("2025-06-11"))
    point = point.assign(**{FORECAST: point[FORECAST] + 200.0})
    wide = scaled_spread(point, 1.5)
    local = point["timestamp_local"].dt.date
    keys = [point["decision_date"], local]
    assert np.allclose(wide.groupby(keys)[FORECAST].mean(), point.groupby(keys)[FORECAST].mean())
    assert np.allclose(wide.groupby(keys)[FORECAST].std(), 1.5 * point.groupby(keys)[FORECAST].std())
    assert np.allclose(scaled_spread(point, 1.0)[FORECAST], point[FORECAST])
    assert scaled_spread(point, 20.0)[FORECAST].min() == 0.0


def test_level_and_shape_can_be_swapped() -> None:
    """Forma de uno y nivel del otro: cambia la media de cada día o las desviaciones, nunca ambas."""
    _, point, _ = world(day("2025-09-08"))
    shape = point.assign(**{FORECAST: point[FORECAST] + 300.0})
    level = point.assign(**{FORECAST: 500.0 - 0.5 * point[FORECAST].to_numpy()[::-1]})
    mixed = with_level(shape, level)
    keys = [point["decision_date"], point["timestamp_local"].dt.date]
    means = [table.groupby(keys)[FORECAST].transform("mean") for table in (shape, level, mixed)]
    assert np.allclose(means[2], means[1]) and np.abs(means[1] - means[0]).max() > 10.0
    assert np.allclose(mixed[FORECAST] - means[2], shape[FORECAST] - means[0])
    assert np.allclose(with_level(shape, shape)[FORECAST], shape[FORECAST])
    assert with_level(shape, level.assign(**{FORECAST: 0.0}))[FORECAST].min() == 0.0
    with pytest.raises(ValueError, match="mismos intervalos"):
        with_level(shape, level.iloc[1:])


def test_ablation_settles_the_true_wear(monkeypatch: pytest.MonkeyPatch) -> None:
    """Creer que el reemplazo cuesta la mitad cambia el despacho, pero el desgaste se cobra al costo verdadero."""
    monkeypatch.setattr(RunSpec, "degradation", lambda spec: nmc_xu2018(
        replacement_cost_usd_per_mwh=spec.replacement_cost_usd_per_mwh, n_segments=4))
    decision = day("2025-06-11")
    prices, point, _ = world(decision)
    first = decision - 2 * ONE_DAY
    table = point[point["decision_date"] >= pd.Timestamp(first)].reset_index(drop=True)
    spec = RunSpec("NODO", first, decision, 200_000.0, 0, "x", "1h", "0" * 64)
    honest, deceived = (ablation_run(spec, prices, table, seen) for seen in (200_000.0, 100_000.0))
    cheap = ablation_run(replace(spec, replacement_cost_usd_per_mwh=100_000.0), prices, table, 100_000.0)
    assert deceived["energy_discharged_mwh"].sum() > honest["energy_discharged_mwh"].sum() > 0.0
    assert np.allclose(deceived["energy_discharged_mwh"], cheap["energy_discharged_mwh"])  # mismo despacho
    assert np.allclose(deceived["desgaste_usd"], 2.0 * cheap["desgaste_usd"])
