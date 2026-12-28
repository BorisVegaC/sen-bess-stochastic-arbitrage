"""Pruebas de los pronosticadores de la Fase 4B.1: fuga de información, variables, ``asinh``, Duan y Lasso."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import Any, Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("lightgbm")

from sklearn.linear_model import Lasso
from threadpoolctl import threadpool_limits

from backtest.walk_forward import visible_history
from data.schema import CMG_COLUMN, local_day_start_utc
from forecasting import boosting, lear, learned
from forecasting.features import (
    CROSS_COLUMN,
    daily_prices,
    history_needed,
    lag_days,
    linear_features,
    publication_gap,
    summary_days,
    tree_features,
)
from forecasting.holidays_cl import COVERAGE, HOLIDAYS, is_non_working
from forecasting.interface import InsufficientHistoryError, checked_predict
from forecasting.lear import PENALTY_GRID, choose_penalties, fit_lear
from forecasting.learned import (
    BoostingConfig,
    LearConfig,
    LearnedForecaster,
    ModelConfig,
    config_from_dict,
    config_to_dict,
    refit_day,
)
from forecasting.transforms import PriceTransform, robust_scale
from tests.test_forecasting import DST_DAYS, ONE_DAY, day, horizon, local_market, wall_clock

DAILY_LEAR = LearConfig("asinh+duan", 40, "bic", True, 1)
CONFIGS: Dict[str, ModelConfig] = {
    "lear": DAILY_LEAR,
    "lear crudo": LearConfig("crudo", None, "cv", False, 7),
    "lear cruzado": replace(DAILY_LEAR, cross_node=True),
    "lgbm": BoostingConfig("asinh+duan", 40, "l2", 7, 7),
    "lgbm huber cruzado": BoostingConfig("crudo", None, "huber", 7, 14, cross_node=True),
}
AFTER_SPRING, AFTER_AUTUMN = "2025-09-08", "2026-04-05"  # con 24 h, quedan visibles d-2 sin las 23:00 y una hora de d-1
DECISIONS = ["2025-06-11", AFTER_SPRING, AFTER_AUTUMN]


@pytest.fixture(autouse=True)
def _light_models(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Mismos modelos con menos árboles y penalizaciones: aquí importa de dónde salen los datos, no el ajuste."""
    monkeypatch.setattr(boosting, "TREES", 8)
    monkeypatch.setattr(lear, "PENALTY_GRID", np.array([0.8, 0.4, 0.2]))
    with threadpool_limits(1):
        yield


def market(decision: dt.date, freq: str = "1h", days: int = 56) -> pd.DataFrame:
    """Precios de la barra y de la otra desde ``days`` días antes hasta ``d+1``."""
    first = max(decision - days * ONE_DAY, COVERAGE[0])
    own, other = (local_market(first, decision + ONE_DAY, freq, seed=seed, floor=0.0) for seed in (7, 8))
    return own.assign(**{CROSS_COLUMN: other[CMG_COLUMN]})


def corrupted(prices: pd.DataFrame, since: pd.Timestamp, until: pd.Timestamp | None = None) -> pd.DataFrame:
    """Ambas barras alteradas en ``[since, until)``."""
    inside = (prices.index >= since) & (prices.index < (until or prices.index[-1] + ONE_DAY))
    return prices.assign(**{name: prices[name].where(~inside, 900.0 - 0.7 * prices[name])
                            for name in (CMG_COLUMN, CROSS_COLUMN)})


def forecast(
    config: ModelConfig, prices: pd.DataFrame, decision: dt.date, lag: int, truncate: bool = True
) -> np.ndarray:
    instant = local_day_start_utc(decision)
    seen = visible_history(prices, instant, lag) if truncate else prices
    return checked_predict(LearnedForecaster(config, lag), instant, horizon(prices, decision), seen)


# ---------------------------------------------------------------------------
# Fuga de información
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lag", [0, 24])
@pytest.mark.parametrize("name", CONFIGS)
@pytest.mark.parametrize("target", DECISIONS)
def test_unusable_days_never_change_the_forecast(target: str, name: str, lag: int) -> None:
    """Corromper ``d`` (y ``d-1`` con 24 h) deja el pronóstico idéntico bit a bit."""
    decision = day(target)
    prices = market(decision)
    first_hidden = local_day_start_utc(decision - (publication_gap(lag) - 1) * ONE_DAY)
    shocked = corrupted(prices, min(first_hidden, local_day_start_utc(decision) - pd.Timedelta(hours=lag)))
    a, b = (forecast(CONFIGS[name], series, decision, lag) for series in (prices, shocked))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("lag", [0, 24])
@pytest.mark.parametrize("name", CONFIGS)
def test_the_model_ignores_the_future_even_if_it_receives_it(name: str, lag: int) -> None:
    """Sin el corte del motor: la historia llega completa, con ``d`` y ``d-1`` incluidos."""
    decision = day("2025-06-11")
    prices = market(decision)
    shocked = corrupted(prices, local_day_start_utc(decision - (publication_gap(lag) - 1) * ONE_DAY))
    expected = forecast(CONFIGS[name], prices, decision, lag)
    for series in (prices, shocked):
        assert np.array_equal(forecast(CONFIGS[name], series, decision, lag, truncate=False), expected)


@pytest.mark.parametrize("lag", [0, 24])
@pytest.mark.parametrize("name", CONFIGS)
def test_the_last_usable_day_does_change_the_forecast(name: str, lag: int) -> None:
    """Sin esto, un modelo que no mira nada pasaría las pruebas anteriores."""
    decision = day("2025-06-11")
    prices, last = market(decision), decision - publication_gap(lag) * ONE_DAY
    shocked = corrupted(prices, local_day_start_utc(last), local_day_start_utc(last + ONE_DAY))
    a, b = (forecast(CONFIGS[name], series, decision, lag) for series in (prices, shocked))
    assert np.abs(a[:24] - b[:24]).max() > 0.1 and np.abs(a[24:] - b[24:]).max() > 0.1


@pytest.mark.parametrize("name", ["lear", "lgbm"])
def test_native_quarters_are_causal_too(name: str) -> None:
    decision = day(AFTER_SPRING)
    prices = market(decision, "15min", days=48)
    shocked = corrupted(prices, local_day_start_utc(decision) - pd.Timedelta(hours=24))
    a, b = (forecast(CONFIGS[name], series, decision, 24) for series in (prices, shocked))
    assert np.array_equal(a, b)
    assert np.unique(a[:96].round(6)).size > 48, "cada cuarto debe tener su propio pronóstico"


def test_only_the_other_node_enters_through_its_own_column() -> None:
    decision = day("2025-06-11")
    prices, yesterday = market(decision), local_day_start_utc(decision - ONE_DAY)
    altered = prices.assign(**{CROSS_COLUMN: corrupted(prices, yesterday)[CROSS_COLUMN]})
    for name, uses_it in (("lear", False), ("lear cruzado", True), ("lgbm", False), ("lgbm huber cruzado", True)):
        a, b = (forecast(CONFIGS[name], series, decision, 0) for series in (prices, altered))
        assert np.array_equal(a, b) != uses_it, name


@pytest.mark.parametrize("name", ["lear", "lgbm"])
@pytest.mark.parametrize("target", ["2025-09-07", "2026-04-04"])
def test_forecasts_follow_the_local_clock_on_dst_days(target: str, name: str) -> None:
    """Con un precio que solo depende de la hora local, el pronóstico debe repetirlo en días de 23 y 25 horas."""
    changed = day(target)
    for decision in (changed, changed - ONE_DAY):  # el cambio de hora como d y como d+1
        prices = market(decision, days=60)
        clock = 20.0 + 5.0 * prices["timestamp_local"].dt.hour
        prices = prices.assign(**{CMG_COLUMN: clock})
        expected = clock.loc[horizon(prices, decision)].to_numpy()
        assert expected.size == 24 + DST_DAYS[target] // 4
        out = forecast(CONFIGS[name], prices, decision, 0)
        if name == "lear":
            assert np.allclose(out, expected, atol=0.01)
        else:  # pocos árboles: no llega al valor, pero no puede desordenar las horas
            assert np.corrcoef(out, expected)[0, 1] > 0.95


# ---------------------------------------------------------------------------
# Calendario de ajustes
# ---------------------------------------------------------------------------
def test_refits_fall_on_mondays() -> None:
    days = [day("2025-06-01", offset) for offset in range(60)]
    assert all(refit_day(date, 1) == date for date in days)
    assert all(refit_day(date, 7) == date - date.weekday() * ONE_DAY for date in days)
    monthly = {refit_day(date, 28) for date in days}
    assert len(monthly) == 3 and all(date.weekday() == 0 for date in monthly)


@pytest.mark.parametrize("name", ["lear", "lear crudo", "lgbm"])
def test_a_forecast_does_not_depend_on_where_the_walk_started(name: str) -> None:
    """Se puede calcular por tramos y en paralelo: el jueves da lo mismo solo que después de nueve días."""
    config, last = CONFIGS[name], day("2025-06-12")
    prices, walker = market(last, days=70), LearnedForecaster(CONFIGS[name], 24)
    for offset in range(-9, 1):
        decision = last + offset * ONE_DAY
        instant = local_day_start_utc(decision)
        walked = walker.predict(instant, horizon(prices, decision), visible_history(prices, instant, 24))
    assert np.array_equal(walked, forecast(config, prices, last, 24))


def test_weekly_models_are_reused_and_penalties_are_weekly(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[Tuple[str, int]] = []
    for name in ("fit_lear", "choose_penalties"):
        original = getattr(learned, name)

        def spy(*args: Any, _original: Any = original, _name: str = name) -> Any:
            calls.append((_name, len(args[2])))  # args[2] es el objetivo, una fila por día de ajuste
            return _original(*args)

        monkeypatch.setattr(learned, name, spy)
    prices = market(day("2025-06-16"), days=70)
    for every in (7, 1):
        calls.clear()
        model = LearnedForecaster(replace(DAILY_LEAR, window_days=None, recalibration_days=every), 0)
        for offset in range(8):  # lunes a lunes
            decision = day("2025-06-09", offset)
            instant = local_day_start_utc(decision)
            model.predict(instant, horizon(prices, decision), visible_history(prices, instant, 0))
        fits = [rows for name, rows in calls if name == "fit_lear"]
        assert len(fits) == 2 * (2 if every == 7 else 8)  # d y d+1 tienen modelos distintos
        assert sum(name == "choose_penalties" for name, _ in calls) == 2 * 2
        assert fits[-1] - fits[1] == 7  # el último ajuste ve exactamente los 7 días que se publicaron entremedio


# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------
def test_lags_match_the_information_rule() -> None:
    assert [publication_gap(lag) for lag in (0, 1, 24, 25, 48)] == [1, 2, 2, 3, 3]
    assert lag_days(1) == (1, 2, 3, 7)  # sin desfase, para d
    assert lag_days(2) == (2, 3, 4, 7, 8)  # con 24 h, para d
    assert lag_days(3) == (3, 4, 5, 7, 8)
    for gap in range(1, 11):
        assert min(lag_days(gap)) == min(summary_days(gap)) == gap
        assert history_needed(gap) >= max(*lag_days(gap), *summary_days(gap), gap + 6)


@pytest.mark.parametrize("target", DST_DAYS)
def test_daily_prices_follow_the_wall_clock(target: str) -> None:
    changed = day(target)
    prices = local_market(changed - 3 * ONE_DAY, changed + 2 * ONE_DAY, floor=0.0)
    table, clock = daily_prices(prices, changed + ONE_DAY), wall_clock(prices)
    assert table.observed.shape == (5, 96) and table.first_day == changed - 3 * ONE_DAY
    for (date, hour, minute, fold), value in clock.items():
        if fold == 0 and date <= changed + ONE_DAY:
            assert table.observed[table.position(date), 4 * hour + minute // 15] == value
    gone = np.isnan(table.observed)
    assert gone.sum() == (4 if DST_DAYS[target] == 92 else 0)
    if gone.any():
        assert gone[3, :4].all()
        assert np.array_equal(table.filled[3, :4], table.observed[2, :4])  # las 00:00-00:45 del día previo
    assert np.array_equal(table.filled[~gone], table.observed[~gone])


def test_an_hour_not_yet_published_is_taken_from_the_previous_day() -> None:
    """Con 24 h, al decidir el 8-sep de 2025 solo se conoce hasta las 22:59 del 6."""
    decision = day(AFTER_SPRING)
    prices = local_market(decision - 9 * ONE_DAY, decision, "1h", floor=0.0)
    seen = visible_history(prices, local_day_start_utc(decision), 24)
    table = daily_prices(seen, decision - 2 * ONE_DAY)
    assert np.isnan(table.observed[-1]).nonzero()[0].tolist() == [23]
    assert table.filled[-1, 23] == table.observed[-2, 23]


def test_incomplete_history_is_rejected() -> None:
    first = day("2025-06-01")
    prices = local_market(first, first + 9 * ONE_DAY, "1h")
    with pytest.raises(InsufficientHistoryError, match="faltan 2 horas"):
        daily_prices(prices.iloc[:-2], first + 9 * ONE_DAY)
    with pytest.raises(InsufficientHistoryError, match="no llega hasta"):
        daily_prices(prices, first - ONE_DAY)
    with pytest.raises(InsufficientHistoryError, match="al menos 28"):
        forecast(DAILY_LEAR, local_market(first, day("2025-07-06"), "1h"), day("2025-07-05"), 0)
    assert daily_prices(prices.iloc[5:], first + 9 * ONE_DAY).first_day == first + ONE_DAY  # descarta el día parcial
    table = daily_prices(prices, first + 9 * ONE_DAY)
    with pytest.raises(InsufficientHistoryError, match="los utilizables van de"):
        table.past(np.array([10]), 0)
    with pytest.raises(InsufficientHistoryError):
        table.past(np.array([3]), 4)


def _coded_market(freq: str, first: dt.date, days: int) -> pd.DataFrame:
    """Precio = 1000 x número de día + minuto del día: cada valor delata de dónde salió."""
    prices = local_market(first, first + (days - 1) * ONE_DAY, freq)
    local = prices["timestamp_local"]
    number = (local.dt.tz_localize(None).dt.normalize() - pd.Timestamp(first)).dt.days
    return prices.assign(**{CMG_COLUMN: 1000.0 * number + 60.0 * local.dt.hour + local.dt.minute})


@pytest.mark.parametrize("freq", ["1h", "15min"])
@pytest.mark.parametrize("gap", [1, 2, 3])
def test_every_feature_comes_from_the_day_it_says(gap: int, freq: str) -> None:
    first, targets = day("2025-06-02"), np.array([12, 14])
    table = daily_prices(_coded_market(freq, first, 20), first + 19 * ONE_DAY)
    slots = table.filled.shape[1]
    minute = np.arange(slots) * (1440 // slots)
    common, own = linear_features(table, table, targets, gap, True, PriceTransform(1.0, asinh=False))
    hourly = 60.0 * np.arange(24) + (22.5 if slots == 96 else 0.0)
    for row, target in enumerate(targets):
        expected = [1000.0 * (target - lag) + hourly for lag in lag_days(gap)]
        expected += [1000.0 * (target - gap - 3) + hourly, 1000.0 * (target - gap) + hourly]  # media semanal y cruzado
        assert np.allclose(common[row, : 24 * len(expected)], np.concatenate(expected))
        summaries = common[row, 24 * len(expected):][:7 * 4].reshape(4, 7)
        assert np.allclose(summaries[:, 2], [1000.0 * (target - lag) for lag in (*summary_days(gap), gap)])  # mínimo
        assert np.allclose(summaries[:, 6], summaries[:, 5] - summaries[:, 4])  # P90 - P10
        weekday = common[row, -10:-3]
        assert weekday.argmax() == (first + int(target) * ONE_DAY).weekday() and weekday.sum() == 1.0
        if slots == 96:
            days_back = [*lag_days(gap), gap + 3]
            assert np.allclose(own[:, row], np.stack([1000.0 * (target - lag) + minute for lag in days_back], axis=1))
    assert own.shape == ((96, 2, len(lag_days(gap)) + 1) if slots == 96 else (24, 2, 0))

    trees = tree_features(table, None, targets, gap).reshape(2, slots, -1)
    assert np.array_equal(trees[0, :, 0], np.arange(slots) // (slots // 24))
    for row, target in enumerate(targets):
        for column, lag in enumerate([*lag_days(gap), gap + 3], start=1):
            assert np.allclose(trees[row, :, column], 1000.0 * (target - lag) + minute)


def test_summary_counts_zero_prices() -> None:
    first = day("2025-06-02")
    prices = local_market(first, first + 9 * ONE_DAY, "1h")
    at_noon = prices["timestamp_local"].dt.hour.isin(range(10, 16))
    table = daily_prices(prices.assign(**{CMG_COLUMN: prices[CMG_COLUMN].where(~at_noon, 0.0)}), first + 9 * ONE_DAY)
    common, _ = linear_features(table, None, np.array([10]), 1, False, PriceTransform(1.0))
    assert np.allclose(common[0, 24 * 4 + 7 * 3:][:3], 6 / 24)


def test_holidays_are_the_legal_ones() -> None:
    by_year = {year: sorted(date for date in HOLIDAYS if date.year == year) for year in (2024, 2025, 2026)}
    assert {year: len(dates) for year, dates in by_year.items()} == {2024: 12, 2025: 18, 2026: 16}
    for month, number in ((7, 16), (8, 15), (9, 18), (9, 19), (10, 31), (11, 1), (12, 8), (12, 25)):
        assert all(dt.date(year, month, number) in HOLIDAYS for year in by_year)
    for good_friday in (day("2025-04-18"), day("2026-04-03")):
        assert good_friday.weekday() == 4 and {good_friday, good_friday + ONE_DAY} <= HOLIDAYS
    assert day("2024-09-20") in HOLIDAYS  # ley 20.983: 18 y 19 en miércoles y jueves
    assert dt.date(2026, 10, 12).weekday() == 0
    elections = [day(text) for text in ("2024-10-27", "2024-11-24", "2025-06-29", "2025-11-16", "2025-12-14")]
    assert all(date.weekday() == 6 and date in HOLIDAYS for date in elections)
    assert is_non_working([day("2025-09-17"), day("2025-09-18"), day("2025-09-20")]).tolist() == [False, True, True]
    with pytest.raises(ValueError, match="solo están verificados"):
        is_non_working([COVERAGE[1] + ONE_DAY])


# ---------------------------------------------------------------------------
# asinh y Duan
# ---------------------------------------------------------------------------
def test_asinh_round_trip_and_robust_scale() -> None:
    prices = np.array([0.0, 0.4, 35.0, 120.0, 576.8])
    transform = PriceTransform(robust_scale(prices))
    assert transform.scale == pytest.approx(1.4826 * 35.0)
    assert transform.forward(np.zeros(1))[0] == 0.0
    for both_ways in (transform, PriceTransform(20.0, asinh=False)):
        assert np.allclose(both_ways.inverse(both_ways.forward(prices)), prices, rtol=1e-13)
    normal = np.random.default_rng(1).normal(80.0, 30.0, 200_000)
    assert robust_scale(normal) == pytest.approx(30.0, rel=0.01)
    mostly_zero = np.array([0.0] * 6 + [10.0, 20.0, 30.0, 40.0, np.nan])
    assert robust_scale(mostly_zero) == pytest.approx(17.5 / 1.349)  # su MAD es cero
    assert robust_scale(np.array([0.0] * 9 + [10.0])) == pytest.approx(3.0)  # también el rango intercuartil
    assert robust_scale(np.zeros(5)) == 1.0


def test_duan_smearing_recovers_the_conditional_mean() -> None:
    """Con ``z ~ N(m, s)``, ``E[sinh(z)] = sinh(m) exp(s² / 2)``; la inversa ingenua entrega ``sinh(m)``."""
    rng, transform = np.random.default_rng(3), PriceTransform(40.0)
    centre, spread = np.array([0.5, 1.5, 2.5]), np.array([0.2, 0.5, 0.8])
    residuals = rng.normal(0.0, spread, (400_000, 3))
    expected = 40.0 * np.sinh(centre) * np.exp(spread**2 / 2)
    assert np.allclose(transform.smearing(centre, residuals), expected, rtol=0.01)
    assert (transform.inverse(centre) < 0.99 * expected).all()
    prices = transform.inverse(centre + residuals)  # la misma muestra: su media es la que estima Duan
    assert np.allclose(transform.smearing(centre, residuals), prices.mean(axis=0))
    assert np.allclose(transform.inverse(centre), np.median(prices, axis=0), rtol=0.01)


def test_smearing_edge_cases() -> None:
    transform, centre = PriceTransform(40.0), np.array([0.5, 1.5])
    assert np.allclose(transform.smearing(centre, np.zeros((7, 2))), transform.inverse(centre))
    holes = np.array([[0.3, np.nan], [-0.1, 0.2], [np.nan, -0.4]])
    by_hand = [np.mean(40.0 * np.sinh(middle + np.array(errors)))
               for middle, errors in ((0.5, [0.3, -0.1]), (1.5, [0.2, -0.4]))]
    assert np.allclose(transform.smearing(centre, holes), by_hand)
    centred = np.random.default_rng(2).normal(size=(50, 2))
    centred -= centred.mean(axis=0)
    raw = PriceTransform(40.0, asinh=False)
    assert np.allclose(raw.smearing(centre, centred), raw.inverse(centre))  # sin transformación no hay sesgo


@pytest.mark.parametrize("family", ["lear", "lgbm"])
def test_both_inverses_share_the_fit(family: str) -> None:
    decision, naive = day("2025-06-11"), replace(CONFIGS[family], transform="asinh+sinh")
    prices, instant = market(decision), local_day_start_utc(decision)
    seen, target = visible_history(prices, instant, 0), horizon(prices, decision)
    model = LearnedForecaster(naive, 0)
    median = model.predict(instant, target, seen)
    mean = model.with_inverse("asinh+duan").predict(instant, target, seen)
    assert np.array_equal(mean, forecast(CONFIGS[family], prices, decision, 0))
    assert mean.mean() > median.mean()  # la cola derecha queda sobre la mediana
    with pytest.raises(ValueError, match="comparten ajuste"):
        model.with_inverse("crudo")


@pytest.mark.parametrize("name", CONFIGS)
def test_forecasts_stay_within_the_prices_seen(name: str) -> None:
    decision = day("2025-06-11")
    prices = market(decision)
    out = forecast(CONFIGS[name], prices, decision, 0)
    assert out.min() >= 0.0 and out.max() <= visible_history(prices, local_day_start_utc(decision), 0)[CMG_COLUMN].max()


# ---------------------------------------------------------------------------
# Lasso y configuración
# ---------------------------------------------------------------------------
def _regression(n: int = 90) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    common, own = rng.normal(3.0, 2.0, (n, 12)), rng.normal(size=(2, n, 3))
    common[:, 5] = 4.0  # una columna constante no debe romper nada
    target = np.column_stack([common[:, 0] - 0.5 * common[:, 1] + own[0, :, 2], 0.3 * common[:, 7]])
    target += rng.normal(0.0, 0.5, target.shape)
    target[4, 1] = np.nan
    return common, own, target


def _design(
    common: np.ndarray, own: np.ndarray, target: np.ndarray, slot: int
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Regresión de un slot armada aparte: regresores, objetivo centrado y penalización que anula todo."""
    raw = np.hstack([common, own[slot]])
    spread = np.where(raw.std(axis=0) > 1e-9, raw.std(axis=0), np.inf)
    valid = np.isfinite(target[:, slot])
    design, values = ((raw - raw.mean(axis=0)) / spread)[valid], target[valid, slot]
    return design, values - values.mean(), np.abs(design.T @ (values - values.mean())).max() / valid.sum()


def test_lear_matches_scikit_learn_slot_by_slot() -> None:
    common, own, target = _regression()
    penalties = np.array([0.1, 0.3])
    fit = fit_lear(common, own, target, penalties)
    for slot in range(2):
        design, values, full = _design(common, own, target, slot)
        exact = Lasso(penalties[slot] * full, fit_intercept=False, tol=1e-12, max_iter=100_000).fit(design, values)
        assert np.allclose(fit.coefficients[slot], exact.coef_, atol=1e-4)
        assert 0 < (exact.coef_ != 0).sum() < 15
    assert np.isnan(fit.residuals[4, 1]) and np.isnan(fit.residuals).sum() == 1
    rows = [fit.predict(common[row], own[:, row]) for row in range(len(common))]
    assert np.allclose(np.where(np.isnan(target), np.nan, target - np.array(rows)), fit.residuals, equal_nan=True)


@pytest.mark.parametrize("criterion", ["bic", "cv"])
def test_penalty_criteria_match_a_direct_calculation(criterion: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lear, "PENALTY_GRID", PENALTY_GRID)
    common, own, target = _regression()
    chosen = choose_penalties(common, own, target, criterion)
    for slot in range(2):
        design, values, full = _design(common, own, target, slot)
        n, scores = len(values), []
        folds = np.split(np.arange(n), np.linspace(0, n, 6).astype(int)[1:-1])
        for fraction in PENALTY_GRID:
            model = Lasso(fraction * full, fit_intercept=False, tol=1e-9, max_iter=100_000)
            if criterion == "bic":
                coefficients = model.fit(design, values).coef_
                error = ((values - design @ coefficients) ** 2).mean()
                scores.append(n * np.log(error) + np.log(n) * (coefficients != 0).sum())
            else:
                total = 0.0
                for fold in folds:
                    rest = np.setdiff1d(np.arange(n), fold)
                    coefficients = model.fit(design[rest], values[rest]).coef_
                    total += ((values[fold] - design[fold] @ coefficients) ** 2).sum()
                scores.append(total)
        assert abs(int(np.argmin(scores)) - int(np.argmin(np.abs(PENALTY_GRID - chosen[slot])))) <= 1
    assert (chosen < 0.5).all()


def test_flat_targets_give_a_flat_forecast() -> None:
    common, own, _ = _regression()
    flat = np.full((90, 2), 1.5)
    penalties = choose_penalties(common, own, flat, "cv")
    fit = fit_lear(common, own, flat, penalties)
    assert not fit.coefficients.any() and np.allclose(fit.predict(common[0], own[:, 0]), 1.5)


def test_configurations_survive_json() -> None:
    for config in CONFIGS.values():
        assert config_from_dict(config_to_dict(config)) == config
