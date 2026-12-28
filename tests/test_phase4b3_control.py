"""Pruebas del control intradiario: fuga de información, convergencia al plan day-ahead, planificador y escenarios.

Las tablas day-ahead son inventadas pero tienen el formato de la Fase 4B.1, con sus dos versiones por día.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("lightgbm")

from threadpoolctl import threadpool_limits

from backtest.baseline_runs import REACTIVE, RunSpec, dispatch_baseline, run_baseline
from backtest.forecast_store import FORECAST, StoredForecaster, decision_table
from backtest.intraday_runs import REACTIVE_WEAR, IntradayRunSpec
from backtest.intraday_selection import most_profitable, plan_income_scores
from backtest.probabilistic import crps
from backtest.walk_forward import decision_windows
from data.schema import CMG_COLUMN, assemble_canonical_df, local_day_start_utc
from forecasting import boosting
from forecasting.interface import ForecastError, InsufficientHistoryError
from forecasting.intraday import (
    HORIZONS,
    DayAheadBase,
    DecayModel,
    IntradayForecaster,
    Observed,
    day_ahead_base,
    fit_decay,
    intraday_fingerprint,
    observe,
    realized,
)
from forecasting.intraday_scenarios import DONORS, ScenarioNowcaster, centred, choose_donors
from forecasting.nowcast import FEATURES, NowcastConfig, NowcastData, nowcast_block, refit_schedule
from optimization.backends import SOLVERS
from optimization.day_ahead import ROLLING_OPTIONS, DayAheadPlan, DayAheadPlanner, RiskAversion
from optimization.degradation import nmc_xu2018
from optimization.oracle_milp import _make_context, _window_problem
from optimization.receding import TIE_BREAK, RecedingPlanner, cheapest_first
from physics.battery import BatteryBESS
from tests.test_forecasting import ONE_DAY, day, local_market

LAGS = (0, 1, 6, 24)
FIRST, LAST = day("2025-08-20"), day("2025-09-10")  # contiene el día de 23 horas (2025-09-07)
AUTUMN = (day("2026-03-20"), day("2026-04-08"))  # contiene el de 25 horas (2026-04-04)
COARSE = nmc_xu2018(replacement_cost_usd_per_mwh=100_000.0, n_segments=4)


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(boosting, "TREES", 5)
    monkeypatch.setattr(RunSpec, "degradation", lambda spec: nmc_xu2018(
        replacement_cost_usd_per_mwh=spec.replacement_cost_usd_per_mwh, n_segments=4))
    with threadpool_limits(1):
        yield


def world(span: Tuple[dt.date, dt.date] = (FIRST, LAST), seed: int = 0) -> Tuple[pd.DataFrame, Dict[int, pd.DataFrame]]:
    """Precios de 15 min desde un mes antes, y las dos versiones del day-ahead para cada decisión."""
    quarter = local_market(span[0] - 32 * ONE_DAY, span[1], seed=seed, floor=0.0)
    hourly = to_hourly(quarter)
    table = decision_table(hourly, *span)
    actual = hourly[CMG_COLUMN].loc[table["timestamp_utc"]].to_numpy()
    rng = np.random.default_rng(seed + 7)
    guess = {lag: np.maximum(weight * actual + 12.0 + rng.normal(0.0, noise, len(table)), 0.0)
             for lag, weight, noise in ((0, 0.8, 10.0), (24, 0.6, 18.0))}
    return quarter, {lag: table.assign(**{FORECAST: values}) for lag, values in guess.items()}


def to_hourly(quarter: pd.DataFrame) -> pd.DataFrame:
    return quarter.iloc[::4].assign(**{CMG_COLUMN: quarter[CMG_COLUMN].to_numpy().reshape(-1, 4).mean(axis=1)})


def altered(quarter: pd.DataFrame, since: pd.Timestamp) -> pd.DataFrame:
    changed = np.where(quarter.index >= since, 900.0 - 0.7 * quarter[CMG_COLUMN], quarter[CMG_COLUMN])
    return quarter.assign(**{CMG_COLUMN: changed})


def corrections_of(kind: str, base: DayAheadBase, prices: np.ndarray, fit_days: int = 8) -> np.ndarray:
    """Correcciones de una familia, con lo ajustado en los primeros ``fit_days`` días."""
    known = int(base.starts[fit_days]) - base.lag_quarters
    decay = fit_decay("nivel_y_pico" if kind == "lgbm" else kind, base, prices, known)  # type: ignore[arg-type]
    if kind != "lgbm":
        return decay.corrections(observe(base, prices))
    out, last = np.zeros((prices.size, len(HORIZONS))), base.starts.size - 2
    for refit, days in refit_schedule(fit_days, last, fit_days, 5).items():
        block = nowcast_block(base, prices, decay, NowcastConfig(16, 7, 5), refit, days)
        out[base.starts[days[0]] : base.starts[days[1] + 1]] = block
    return out


# ---------------------------------------------------------------------------
# Day-ahead vigente
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("span", [(FIRST, LAST), AUTUMN])
@pytest.mark.parametrize("lag", LAGS)
def test_the_version_in_force_is_the_one_already_published(lag: int, span: Tuple[dt.date, dt.date]) -> None:
    """Con 1 h y 6 h de desfase el day-ahead que usa ``d-1`` completo recién existe a esa hora de ``d``."""
    quarter, tables = world(span)
    base = day_ahead_base(tables, lag, FORECAST)
    positions = np.arange(len(base.index))
    for position in np.random.default_rng(lag).choice(positions, 60, replace=False):
        stamp = base.index[position]
        local = stamp.tz_convert("America/Santiago").date()
        whole_yesterday = stamp >= local_day_start_utc(local) + pd.Timedelta(hours=lag) and lag < 24
        table = tables[0 if whole_yesterday else 24]
        own = table[table["decision_date"] == pd.Timestamp(local)].set_index("timestamp_utc")[FORECAST]
        for horizon in (1, 5, 60, 97):
            target = (stamp + (horizon - 1) * pd.Timedelta(minutes=15)).floor("h")
            value = base.ahead(np.array([position]), horizon)[0]
            assert value == own[target] if target in own.index else np.isnan(value)
    assert (base.version == (0 if lag == 0 else 1))[: 4 * max(lag, 1)].all()
    assert set(base.version) == ({0} if lag == 0 else {1} if lag == 24 else {0, 1})


def test_the_base_rejects_what_it_cannot_represent() -> None:
    _, tables = world((FIRST, FIRST + 3 * ONE_DAY))
    with pytest.raises(ValueError, match="entre 0 y 24"):
        day_ahead_base(tables, 25, FORECAST)
    with pytest.raises(ValueError, match="mismas decisiones"):
        day_ahead_base({0: tables[0], 24: tables[24][tables[24]["decision_date"] > pd.Timestamp(FIRST)]}, 0, FORECAST)
    base = day_ahead_base(tables, 0, FORECAST)
    source = IntradayForecaster("x", base, np.zeros((len(base.index), len(HORIZONS))))
    outside = pd.date_range(base.index[-1] + pd.Timedelta(minutes=15), periods=4, freq="15min")
    with pytest.raises(ForecastError, match="no hay pronóstico"):
        source.predict(outside[0], outside, pd.DataFrame())
    with pytest.raises(ValueError, match="una corrección por decisión"):
        IntradayForecaster("x", base, np.zeros((3, len(HORIZONS))))


# ---------------------------------------------------------------------------
# Fuga de información
# ---------------------------------------------------------------------------
MOMENTS = [("2025-08-31", 37), ("2025-09-07", 0), ("2025-09-07", 50), ("2025-09-08", 3)]


@pytest.mark.parametrize("lag", LAGS)
@pytest.mark.parametrize("kind", ["geometrico", "por_horizonte", "nivel_y_pico", "lgbm"])
def test_unpublished_prices_never_change_a_nowcast(kind: str, lag: int) -> None:
    """Corromper ``t`` y todo lo no publicado deja idénticas bit a bit todas las correcciones hasta ``t``."""
    quarter, tables = world()
    base = day_ahead_base(tables, lag, FORECAST)
    whole = corrections_of(kind, base, realized(quarter[CMG_COLUMN], base))
    for date, offset in MOMENTS:
        position = int(base.starts[(day(date) - FIRST).days]) + offset
        since = base.index[position] - pd.Timedelta(hours=lag)
        shocked = corrections_of(kind, base, realized(altered(quarter, since)[CMG_COLUMN], base))
        assert np.array_equal(whole[: position + 1], shocked[: position + 1])
        assert not np.array_equal(whole[position + 1 : position + 9], shocked[position + 1 : position + 9])


@pytest.mark.parametrize("lag", LAGS)
def test_no_nowcast_feature_sees_an_unpublished_price(lag: int) -> None:
    """Compara la tabla de variables, no el pronóstico: una fuga en una variable que el árbol no use también es fuga."""
    quarter, tables = world()
    base = day_ahead_base(tables, lag, FORECAST)
    prices = realized(quarter[CMG_COLUMN], base)
    decay = fit_decay("geometrico", base, prices, 900)
    whole = NowcastData(base, prices, decay)
    for position in (1100, 1400, 1740):  # el último, en el día de 23 horas
        hidden = np.arange(prices.size) >= position - 4 * lag
        blind = NowcastData(base, np.where(hidden, 900.0 - 0.7 * prices, prices), decay)
        for horizon in (1, 4, 16, 96):
            a, b = (data.table(np.array([position]), horizon) for data in (whole, blind))
            assert np.isfinite(a).all() and np.array_equal(a, b)


@pytest.mark.parametrize("lag", LAGS)
def test_a_day_ahead_not_yet_issued_never_changes_a_nowcast(lag: int) -> None:
    """El pronóstico que usa ``d-1`` completo no influye en ninguna decisión anterior a su publicación."""
    quarter, tables = world()
    date = day("2025-09-08")
    late = tables[0]["decision_date"] >= pd.Timestamp(date)
    shocked = {0: tables[0].assign(**{FORECAST: np.where(late, 555.0, tables[0][FORECAST])}), 24: tables[24]}
    bases = [day_ahead_base(each, lag, FORECAST) for each in (tables, shocked)]
    prices = realized(quarter[CMG_COLUMN], bases[0])
    issue = int(bases[0].starts[(date - FIRST).days]) + 4 * lag if lag < 24 else len(bases[0].index)
    a, b = (IntradayForecaster("x", base, corrections_of("nivel_y_pico", base, prices)) for base in bases)
    for position in (issue - 1, issue - 30):
        target = bases[0].index[position : position + 40]
        assert np.array_equal(a.predict(target[0], target, quarter), b.predict(target[0], target, quarter))
    if lag < 24:
        target = bases[0].index[issue : issue + 40]
        assert not np.array_equal(a.predict(target[0], target, quarter), b.predict(target[0], target, quarter))


@pytest.mark.parametrize("lag", LAGS)
@pytest.mark.parametrize("model", ["mpc_ar_da", "mpc_lgbm_now", REACTIVE_WEAR, "piloto"])
def test_the_whole_dispatch_is_causal(model: str, lag: int) -> None:
    """De punta a punta en el día de 23 horas: ningún despacho hasta ``t`` cambia al alterar lo no publicado."""
    if model == "piloto" and lag:
        pytest.skip("el piloto solo corre sin desfase")
    quarter, tables = world()
    first, last = day("2025-09-06"), day("2025-09-08")
    base = day_ahead_base(tables, lag, FORECAST)
    position = int(base.starts[(day("2025-09-07") - FIRST).days]) + 42
    moment = base.index[position]
    spec = IntradayRunSpec("X", first, last, 100_000.0, lag, model, "15min", "sha", near_hours=2,
                           risk_weight=0.3 if model == "piloto" else 0.0, n_scenarios=6 if model == "piloto" else 0)
    ledgers = []
    for prices in (quarter, altered(quarter, moment - pd.Timedelta(hours=lag))):
        known = realized(prices[CMG_COLUMN], base)
        source: Optional[IntradayForecaster] = None
        if model != REACTIVE_WEAR:
            corrections = corrections_of("lgbm" if model == "mpc_lgbm_now" else "por_horizonte", base, known)
            source = IntradayForecaster(model, base, corrections)
            if model == "piloto":
                source = ScenarioNowcaster(model, base, corrections, known, "forma", 6)
        ledgers.append(dispatch_baseline(spec, prices, source))
    names = ["forecast_usd_mwh", "charge_mw", "discharge_mw", "soc_end_mwh"]
    a, b = (ledger.loc[:moment, names].to_numpy() for ledger in ledgers)
    assert len(a) == 96 + 43 and np.array_equal(a, b)
    after = [ledger.loc[moment + pd.Timedelta(minutes=15) :, "forecast_usd_mwh"].to_numpy() for ledger in ledgers]
    assert not np.array_equal(*after)


def test_the_newest_published_quarter_does_matter() -> None:
    quarter, tables = world()
    for lag in LAGS:
        base = day_ahead_base(tables, lag, FORECAST)
        prices = realized(quarter[CMG_COLUMN], base)
        position = 1500
        bumped = prices.copy()
        bumped[position - 1 - 4 * lag] += 80.0
        model = fit_decay("geometrico", base, prices, 900)
        a, b = (model.corrections(observe(base, each))[position] for each in (prices, bumped))
        age = np.array(HORIZONS) + 4 * lag
        assert np.allclose(b - a, 80.0 * model.phi**age)


# ---------------------------------------------------------------------------
# Decaimiento y nowcast
# ---------------------------------------------------------------------------
def persistent_world(phi: float, spike: float) -> Tuple[DayAheadBase, np.ndarray]:
    """Residuos con un nivel AR(1) más un pico que se apaga aparte, sobre un day-ahead constante."""
    _, tables = world((FIRST, FIRST + 119 * ONE_DAY))
    flat = {lag: table.assign(**{FORECAST: 100.0}) for lag, table in tables.items()}
    base, rng = day_ahead_base(flat, 0, FORECAST), np.random.default_rng(1)
    level, fast = np.zeros(len(base.index)), np.zeros(len(base.index))
    for step in range(1, level.size):
        level[step] = phi * level[step - 1] + rng.normal(0.0, 6.0)
        fast[step] = spike * fast[step - 1] + rng.normal(0.0, 6.0)
    return base, 100.0 + level + (fast if spike else 0.0)


def test_decay_families_recover_what_generated_the_data() -> None:
    base, prices = persistent_world(0.95, 0.0)
    known = prices.size
    geometric, free = (fit_decay(kind, base, prices, known) for kind in ("geometrico", "por_horizonte"))
    assert geometric.phi == pytest.approx(0.95, abs=0.01)
    assert np.allclose(free.weights[:8, 0], 0.95 ** np.array(HORIZONS[:8]), atol=0.05)
    assert np.allclose(geometric.weights[:, 0], geometric.phi ** np.array(HORIZONS))
    mixed_base, mixed = persistent_world(0.97, 0.3)
    both = fit_decay("nivel_y_pico", mixed_base, mixed, known).weights
    assert both[1, 0] > both[1, 1] + 0.2  # a 30 min el pico ya se apagó y el nivel no


def test_each_weight_multiplies_what_it_names() -> None:
    """El primer peso va con el nivel de la última hora; el segundo, con lo que el último cuarto se aparta de él."""
    weights = np.zeros((len(HORIZONS), 2))
    weights[2] = (0.9, 0.5)
    observed = Observed(last=np.array([30.0, 30.0]), level=np.array([10.0, np.nan]))
    correction = DecayModel("nivel_y_pico", weights).corrections(observed)
    assert correction[0, 2] == pytest.approx(0.9 * 10.0 + 0.5 * (30.0 - 10.0))
    assert np.count_nonzero(correction) == 1, "sin una hora de historia no hay corrección"


def test_fits_never_look_past_what_was_known() -> None:
    quarter, tables = world()
    base = day_ahead_base(tables, 6, FORECAST)
    prices, known = realized(quarter[CMG_COLUMN], base), 1000
    shocked = np.where(np.arange(prices.size) >= known, 5000.0, prices)
    for kind in ("geometrico", "por_horizonte", "nivel_y_pico"):
        a, b = (fit_decay(kind, base, each, known) for each in (prices, shocked))  # type: ignore[arg-type]
        assert np.array_equal(a.weights, b.weights)
    with pytest.raises(ValueError, match="historia suficiente"):
        fit_decay("geometrico", base, prices, 150)


def test_nowcast_features_are_what_they_say() -> None:
    quarter, tables = world()
    for lag in (0, 6):
        base = day_ahead_base(tables, lag, FORECAST)
        prices = realized(quarter[CMG_COLUMN], base)
        data = NowcastData(base, prices, fit_decay("geometrico", base, prices, 900))
        position, horizon = 1400, 8
        seen, target = position - 1 - 4 * lag, position + horizon - 1
        own, last = base.own(int(base.version[position])), prices[seen]
        table = dict(zip(FEATURES, data.table(np.array([position]), horizon)[0]))
        local = base.index[target].tz_convert("America/Santiago")
        assert (table["hora"], table["cuarto"], table["horizonte"]) == (local.hour, local.minute // 15, horizon)
        assert table["residuo"] == pytest.approx(last - own[seen])
        assert table["residuo_4h"] == pytest.approx((prices - own)[seen - 15 : seen + 1].mean())
        assert table["rampa_1h"] == pytest.approx(last - prices[seen - 4])
        assert table["desv_2h"] == pytest.approx(prices[seen - 7 : seen + 1].std(), abs=1e-5)
        assert table["da_cambio"] == pytest.approx(base.ahead(np.array([position]), horizon)[0] - own[seen])
        assert target - 96 <= seen and table["residuo_dia_previo"] == pytest.approx((prices - own)[target - 96])
        assert data.error(np.array([position]), horizon)[0] == pytest.approx(
            prices[target] - base.ahead(np.array([position]), horizon)[0] - data.linear[position, 5])


def test_refits_cover_every_day_once() -> None:
    blocks = refit_schedule(10, 40, 10, 7)
    assert blocks == {10: (10, 16), 17: (17, 23), 24: (24, 30), 31: (31, 37), 38: (38, 40)}
    assert refit_schedule(12, 20, 10, 7) == {10: (12, 16), 17: (17, 20)}


def test_the_forecast_is_day_ahead_plus_correction_never_negative() -> None:
    quarter, tables = world()
    base = day_ahead_base(tables, 0, FORECAST)
    corrections = np.zeros((len(base.index), len(HORIZONS)))
    corrections[700] = np.where(np.array(HORIZONS) <= 4, -1000.0, 16.0)
    source = IntradayForecaster("x", base, corrections)
    target = base.index[700:820]
    out = source.predict(target[0], target, quarter)
    path = np.array([base.ahead(np.array([700]), k)[0] for k in range(1, 121)])
    assert not out[:4].any() and np.allclose(out[5:], path[5:] + 16.0)
    assert out[4] == max(path[4] + (-1000.0 + 16.0) / 2.0, 0.0)  # entre horizontes ajustados interpola
    other = corrections.copy()
    other[5, 3] = 1e-9
    assert intraday_fingerprint(base, corrections) != intraday_fingerprint(base, other)


# ---------------------------------------------------------------------------
# Planificador
# ---------------------------------------------------------------------------
def horizon_prices(hours: int, seed: int, flat_hours: bool) -> Tuple[pd.DatetimeIndex, np.ndarray]:
    index = pd.date_range("2025-06-10 04:00", periods=4 * hours, freq="15min", tz="UTC")
    rng = np.random.default_rng(seed)
    hourly = 70.0 + 45.0 * np.sin(np.arange(hours) / 24 * 2 * np.pi) + rng.normal(0.0, 25.0, hours)
    noise = 0.0 if flat_hours else rng.normal(0.0, 12.0, 4 * hours)
    return index, np.maximum(np.repeat(hourly, 4) + noise, 0.0)


def exact(index: pd.DatetimeIndex, prices: np.ndarray, soc: float = 20.0, **risk: Any) -> Tuple[float, np.ndarray]:
    """Valor óptimo y energía neta por cuarto según el modelo de las fases anteriores."""
    battery = BatteryBESS()
    context = _make_context(assemble_canonical_df(index, "X", prices), battery, COARSE, ROLLING_OPTIONS)
    segments = cheapest_first(COARSE.segment_costs(40.0, 0.85).caps_mwh, soc - 4.0)
    problem = replace(_window_problem(context, 0, len(index), soc - 4.0, segments, 0.0), **risk)
    solution = SOLVERS["highspy"](problem, 1e-9, None)
    return -solution.objective, (solution.discharge - solution.charge) / 4.0


def value_of(sold: np.ndarray, prices: np.ndarray, soc: float = 20.0) -> float:
    """Ingreso menos desgaste por tramos de una trayectoria, repartida desde el tramo más barato."""
    costs = COARSE.segment_costs(40.0, 0.85)
    segments, total = cheapest_first(costs.caps_mwh, soc - 4.0), float(prices @ sold)
    for energy in sold:
        up = cheapest_first(costs.caps_mwh - segments, max(-energy, 0.0) * 0.95)
        down = cheapest_first(segments, max(energy, 0.0) / 0.95)
        total -= float(up @ costs.charge_cost + down @ costs.discharge_cost)
        segments = segments + up - down
    return total


@pytest.mark.parametrize("soc", [4.0, 20.0, 33.0])
@pytest.mark.parametrize("near, flat", [(30, False), (2, True), (0, True)])
def test_the_plan_is_the_optimum_of_the_original_model(near: int, flat: bool, soc: float) -> None:
    """A 15 min coincide siempre; con bloques horarios, cuando el precio es constante dentro de cada hora."""
    index, prices = horizon_prices(30, 3, flat)
    planner = RecedingPlanner(BatteryBESS(), COARSE, near)
    best, _ = exact(index, prices, soc)
    sold = planner.sales(index, prices, soc)
    assert value_of(sold, prices, soc) == pytest.approx(best, abs=40.0 * 30.0 * TIE_BREAK)
    assert np.abs(sold).sum() > 10.0


def test_starting_mid_hour_skips_the_quarters_already_gone() -> None:
    index, prices = horizon_prices(26, 5, False)
    planner = RecedingPlanner(BatteryBESS(), COARSE, 26)
    for start in (1, 2, 3):
        best, _ = exact(index[start:], prices[start:])
        sold = planner.sales(index[start:], prices[start:], 20.0)
        assert value_of(sold, prices[start:]) == pytest.approx(best, abs=0.5)
    with pytest.raises(ValueError, match="hora exacta"):
        planner.sales(index[:-1], prices[:-1], 20.0)
    with pytest.raises(ValueError, match="15 min"):
        planner.sales(index[::4], prices[::4], 20.0)
    with pytest.raises(ValueError, match="No se pueden ejecutar 4"):
        planner.plan(index, prices, 4, 20.0, 0.0, None)


def test_the_plan_does_not_depend_on_where_the_solver_comes_from() -> None:
    """Con largas mesetas en precio cero la solución sigue siendo una sola: actuar antes entre opciones iguales."""
    index, prices = horizon_prices(48, 9, True)
    prices = np.where(prices < 70.0, 0.0, prices)
    warm = RecedingPlanner(BatteryBESS(), COARSE, 2)
    soc, segments = 20.0, None
    for step in range(60):
        cold = RecedingPlanner(BatteryBESS(), COARSE, 2)
        a, b = (each.plan(index[step:], prices[step:], 1, soc, 0.0, segments) for each in (warm, cold))
        assert abs(a.charge_mw[0] - b.charge_mw[0]) < 1e-6 and abs(a.discharge_mw[0] - b.discharge_mw[0]) < 1e-6
        soc += 0.25 * (0.95 * a.charge_mw[0] - a.discharge_mw[0] / 0.95)
        segments = a.segments_mwh
        assert segments.sum() == pytest.approx(soc - 4.0, abs=1e-9)
    step = np.r_[np.zeros(4), np.full(4, 90.0)]
    first = RecedingPlanner(BatteryBESS(), COARSE, 2).plan(index[:8], step, 1, 20.0, 0.0, None)
    assert first.charge_mw[0] == pytest.approx(10.0)  # toda la hora vale cero: carga desde el primer cuarto


def test_planner_guards() -> None:
    index, prices = horizon_prices(24, 1, True)
    planner = RecedingPlanner(BatteryBESS(), COARSE, 2)
    with pytest.raises(ValueError, match="difiere en"):
        planner.plan(index, prices, 1, 20.0, 0.0, np.array([8.5, 8.5, 0.0, 0.0]))
    for battery in (BatteryBESS(aux_load_mw=0.1), BatteryBESS(ramp_rate_mw_per_h=5.0)):
        with pytest.raises(ValueError, match="no admite"):
            RecedingPlanner(battery, COARSE, 2)
    with pytest.raises(ValueError, match="no es único"):
        RecedingPlanner(BatteryBESS(), COARSE.with_mode("none"), 2)
    averse = RecedingPlanner(BatteryBESS(), COARSE, 2, RiskAversion(0.5), 5)
    with pytest.raises(ValueError, match="requieren escenarios"):
        averse.plan(index, prices, 1, 20.0, 0.0, None)
    paths = np.tile(prices[:40], (5, 1))
    with pytest.raises(ValueError, match="Se esperaban 5"):
        averse.plan(index, prices, 1, 20.0, 0.0, None, paths[:4])
    with pytest.raises(ValueError, match="no coincide con el precio"):
        averse.plan(index, prices, 1, 20.0, 0.0, None, paths + 0.1)


# ---------------------------------------------------------------------------
# Convergencia al plan day-ahead
# ---------------------------------------------------------------------------
@pytest.fixture
def cheapest_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hace que el plan day-ahead herede la energía desde el tramo más barato, como el horizonte móvil.

    El de las fases anteriores hereda el reparto que entregue el solver, uno entre varios de igual costo. Con ese mismo
    estado de partida, ambos planes deben ser idénticos.
    """
    original, caps = DayAheadPlanner.plan, COARSE.segment_costs(40.0, 0.85).caps_mwh

    def plan(self: DayAheadPlanner, target: Any, price: Any, n: int, soc: float, net: float, segments: Any) -> Any:
        state = cheapest_first(caps, soc - 4.0) if segments is None else segments
        out = original(self, target, price, n, soc, net, state)
        for charge, discharge in zip(out.charge_mw, out.discharge_mw):
            state = state + cheapest_first(caps - state, 0.95 * charge) - cheapest_first(state, discharge / 0.95)
        return DayAheadPlan(out.charge_mw, out.discharge_mw, state)

    monkeypatch.setattr(DayAheadPlanner, "plan", plan)


@pytest.mark.usefixtures("cheapest_state")
@pytest.mark.parametrize("span, lag", [((FIRST, LAST), 0), ((FIRST, LAST), 24), (AUTUMN, 0)])
def test_without_correction_the_controller_repeats_the_day_ahead_plan(span: Tuple[dt.date, dt.date], lag: int) -> None:
    """Con ``phi = 0`` cada hora mueve la misma energía que el plan de la Fase 4B.1, también al cambiar la hora."""
    quarter, tables = world(span)
    base = day_ahead_base(tables, lag, FORECAST)
    first, last = span[1] - 6 * ONE_DAY, span[1]
    source = IntradayForecaster("da", base, np.zeros((len(base.index), len(HORIZONS))))
    control = IntradayRunSpec("X", first, last, 100_000.0, lag, "da", "15min", "sha", near_hours=2)
    plan = RunSpec("X", first, last, 100_000.0, lag, "da", "1h", "sha")
    fine = dispatch_baseline(control, quarter, source)
    coarse = dispatch_baseline(plan, to_hourly(quarter), StoredForecaster("da", tables[lag]))
    net = (fine["discharge_mw"] - fine["charge_mw"]).to_numpy().reshape(-1, 4).mean(axis=1)
    assert np.allclose(net, coarse["discharge_mw"] - coarse["charge_mw"], atol=1e-4)
    assert coarse["discharge_mw"].sum() > 30.0
    hourly = dispatch_baseline(replace(control, near_hours=0), quarter, source)
    held = (hourly["discharge_mw"] - hourly["charge_mw"]).to_numpy().reshape(-1, 4)
    assert np.ptp(held, axis=1).max() < 1e-9 and np.allclose(held[:, 0], net, atol=1e-4)


def test_settlement_is_one_rainflow_over_a_continuous_path() -> None:
    quarter, tables = world()
    base = day_ahead_base(tables, 0, FORECAST)
    prices = realized(quarter[CMG_COLUMN], base)
    source = IntradayForecaster("ar", base, corrections_of("por_horizonte", base, prices))
    spec = IntradayRunSpec("X", day("2025-09-05"), LAST, 100_000.0, 0, "ar", "15min", "sha")
    run = run_baseline(spec, quarter, to_hourly(quarter), source)["15min"]
    ledger, summary = run.ledger, run.report["summary"]
    assert run.report["track"] == "real_time"
    assert set(run.report["identity"]) >= {"near_hours", "tie_break", "risk_weight"}
    assert np.array_equal(ledger["soc_start_mwh"].to_numpy()[1:], ledger["soc_end_mwh"].to_numpy()[:-1])
    assert summary["soc_start_mwh"] == 20.0 and summary["soc_end_mwh"] == pytest.approx(20.0, abs=1e-6)
    assert summary["neto_usd"] == pytest.approx(run.daily["pnl_daily_net_usd"].sum(), abs=1e-6)
    assert np.allclose(ledger["forecast_usd_mwh"].iloc[0], source.predict(ledger.index[0], ledger.index[:1], quarter))


def test_windows_reach_the_end_of_the_next_day() -> None:
    quarter, _ = world(AUTUMN)
    windows = list(decision_windows(quarter, day("2026-04-03"), day("2026-04-05"), "receding"))
    assert len(windows) == 96 + 100 + 96 and all(window.n_execute == 1 for window in windows)
    assert [len(windows[place].target) for place in (0, 95, 96, 195, 196, 291)] == [196, 101, 196, 97, 96, 1]
    hourly = list(decision_windows(quarter, day("2026-04-03"), day("2026-04-05"), "receding_hour"))
    assert len(hourly) == 73 and all(w.n_execute == 4 and w.decision_ts.minute == 0 for w in hourly)


# ---------------------------------------------------------------------------
# Reactivo consciente del desgaste
# ---------------------------------------------------------------------------
def test_reactive_without_wear_is_the_original_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """Con desgaste nulo y un diferencial que paga las pérdidas, ``reactive_rrep`` es ``reactive_lag1``."""
    quarter = local_market(FIRST - 32 * ONE_DAY, LAST, floor=0.0)
    span = (day("2025-09-05"), LAST)
    old = RunSpec("X", *span, 100_000.0, 0, REACTIVE, "15min", "sha")
    new = IntradayRunSpec("X", *span, 1e-6, 0, REACTIVE_WEAR, "15min", "sha")
    a, b = dispatch_baseline(old, quarter), dispatch_baseline(new, quarter)
    assert np.allclose(a[["charge_mw", "discharge_mw"]], b[["charge_mw", "discharge_mw"]], atol=1e-6)
    assert a["discharge_mw"].sum() > 100.0
    depths = []
    for rrep in (100_000.0, 300_000.0, 3_000_000.0):
        ledger = dispatch_baseline(replace(new, replacement_cost_usd_per_mwh=rrep), quarter)
        depths.append(ledger["discharge_mw"].sum())
    assert b["discharge_mw"].sum() > depths[0] > depths[1] > depths[2] == 0.0
    assert new.uses_quantiles and new.identity("15min")["quantiles"] == [0.25, 0.75]
    with pytest.raises(ValueError, match="requiere un pronóstico"):
        replace(new, model="mpc_ar_da").own_policy(BatteryBESS(), None)


def test_reactive_only_trades_the_depth_that_pays() -> None:
    """Un tramo se usa si vender a Q75 lo comprado ahora (o reponer a Q25 lo vendido) paga pérdidas y desgaste."""
    from backtest.policies import ReactiveWearPolicy
    from backtest.walk_forward import DecisionWindow, SystemState

    costs = COARSE.segment_costs(40.0, 0.85)
    index = pd.date_range("2025-06-10 04:00", periods=1, freq="15min", tz="UTC")
    window = DecisionWindow(day("2025-06-10"), index[0], index, 1)
    policy = ReactiveWearPolicy(BatteryBESS(), COARSE)
    low, high = 20.0, 70.0
    worth = 0.95 * high - 10.0 / 0.95 > costs.c_cell_usd_per_mwh
    assert worth.any() and not worth.all()
    memory: Any = (window.day, (low, high), np.zeros(4))
    history = pd.DataFrame({CMG_COLUMN: [10.0]})
    bought: List[float] = []
    soc = 4.0
    for _ in range(40):
        decision = policy.decide(window, history, SystemState(soc, 0.0, memory))
        bought.append(decision.charge_mw[0])
        soc, memory = soc + 0.25 * 0.95 * decision.charge_mw[0], decision.memory
    assert sum(bought) * 0.25 * 0.95 == pytest.approx(costs.caps_mwh[worth].sum()) and bought[-1] == 0.0
    idle = policy.decide(window, pd.DataFrame({CMG_COLUMN: [50.0]}), SystemState(soc, 0.0, memory))
    assert idle.charge_mw[0] == idle.discharge_mw[0] == 0.0
    sold = policy.decide(window, pd.DataFrame({CMG_COLUMN: [500.0]}), SystemState(soc, 0.0, memory))
    assert sold.discharge_mw[0] == 10.0 and sold.memory[2].sum() < memory[2].sum()


# ---------------------------------------------------------------------------
# Escenarios centrados
# ---------------------------------------------------------------------------
def test_scenarios_average_exactly_the_nowcast() -> None:
    rng = np.random.default_rng(2)
    nowcast = np.r_[np.zeros(5), rng.uniform(0.0, 80.0, 40)]
    paths = centred(nowcast, rng.normal(4.0, 50.0, (30, 45)))
    assert np.allclose(paths.mean(axis=0), nowcast, atol=1e-10)
    spread = paths - paths.min(axis=0)
    assert (spread == 0.0).sum(axis=0).max() > 3, "los precios truncados en cero siguen juntos tras centrar"


def test_donors_are_days_already_closed() -> None:
    quarter, tables = world()
    base = day_ahead_base(tables, 0, FORECAST)
    prices = realized(quarter[CMG_COLUMN], base)
    source = ScenarioNowcaster("x", base, corrections_of("por_horizonte", base, prices), prices, "recientes", 5, 2)
    short = (day("2025-09-07") - FIRST).days
    for number in (12, short + 2):
        for offset in (0, 60):
            donors = source.donors(int(base.starts[number]) + offset)
            assert donors.tolist() == [each for each in range(2, number) if each != short]
    target = base.index[base.starts[6] + 90 : base.starts[7]]
    with pytest.raises(InsufficientHistoryError, match="se piden 5"):
        source.scenarios(day("2025-08-26"), target)


def test_scenarios_are_past_errors_at_the_same_clock_time() -> None:
    """Sin truncar, el desvío de cada escenario es el error que cometió el nowcast emitido a esa hora otro día."""
    quarter, tables = world()
    tables = {lag: table.assign(**{FORECAST: table[FORECAST] + 400.0}) for lag, table in tables.items()}
    quarter = quarter.assign(**{CMG_COLUMN: quarter[CMG_COLUMN] + 400.0})
    base = day_ahead_base(tables, 0, FORECAST)
    prices = realized(quarter[CMG_COLUMN], base)
    corrections = corrections_of("por_horizonte", base, prices)
    source = ScenarioNowcaster("x", base, corrections, prices, "recientes", 4)
    number, offset = 12, 50
    target = base.index[base.starts[number] + offset : base.starts[number + 1]]
    paths = source.scenarios(FIRST + number * ONE_DAY, target)
    nowcast = source.predict(target[0], target, quarter)
    errors = []
    for donor in (11, 10, 9, 8):
        then = base.index[base.starts[donor] + offset : base.starts[donor + 1]]
        errors.append(quarter[CMG_COLUMN].loc[then].to_numpy() - source.predict(then[0], then, quarter))
    assert np.allclose(paths - nowcast, np.array(errors) - np.mean(errors, axis=0), atol=1e-3)


def test_donor_rules() -> None:
    ramp = np.linspace(-1.0, 1.0, 8)
    candidates = np.array([50.0 + 10.0 * ramp, 90.0 + 10.0 * ramp, 52.0 - 10.0 * ramp, 10.0 + 9.0 * ramp])
    today = 51.0 + 10.0 * ramp
    assert choose_donors("recientes", candidates, today, 2).tolist() == [3, 2]
    assert sorted(choose_donors("nivel", candidates, today, 2)) == [0, 2]
    assert choose_donors("forma", candidates, today, 3).tolist() == [1, 0, 3]
    assert DONORS == ("recientes", "nivel", "forma")


def test_averse_plan_matches_the_original_model_and_vanishes_with_the_weight() -> None:
    """El mismo CVaR que la Fase 4B.2, con riesgo solo en las primeras horas del horizonte."""
    index, prices = horizon_prices(28, 4, False)
    rng = np.random.default_rng(8)
    steps = 64
    paths = centred(prices[:steps], rng.exponential(60.0, (20, steps)) * (np.arange(steps) > 30))
    deviation = np.zeros((20, prices.size))
    deviation[:, :steps] = paths - prices[:steps]
    plain = RecedingPlanner(BatteryBESS(), COARSE, 28).plan(index, prices, 1, 20.0, 0.0, None)
    for weight in (0.4, 1.0):
        planner = RecedingPlanner(BatteryBESS(), COARSE, 28, RiskAversion(weight), 20)
        for _ in range(2):  # la segunda parte de la base de la primera
            planner.plan(index, prices, 1, 20.0, 0.0, None, paths)
        sold = planner.sales(index, prices, 20.0)
        best, _ = exact(index, prices, price_deviation=deviation, risk_weight=weight, tail=0.1)
        income = np.sort(deviation @ sold)
        assert value_of(sold, prices) + weight * income[:2].mean() == pytest.approx(best, abs=1.0)
    faint = RecedingPlanner(BatteryBESS(), COARSE, 28, RiskAversion(1e-9), 20)
    faint = faint.plan(index, prices, 1, 20.0, 0.0, None, paths)
    assert np.allclose(faint.charge_mw - faint.discharge_mw, plain.charge_mw - plain.discharge_mw, atol=1e-5)


# ---------------------------------------------------------------------------
# Selección
# ---------------------------------------------------------------------------
def test_the_simplest_not_worse_option_wins() -> None:
    rng = np.random.default_rng(4)
    base, noise = rng.normal(200.0, 80.0, 121), rng.normal(0.0, 10.0, 121)
    noise -= noise.mean()
    assert most_profitable(np.column_stack([base, base + 0.3 + noise])) == 0
    assert most_profitable(np.column_stack([base, base + 15.0 + noise])) == 1
    assert most_profitable(np.column_stack([base - 30.0, base + noise, base + 0.2])) == 1


def test_scenarios_are_scored_on_the_income_of_a_plan() -> None:
    quarter, tables = world()
    base = day_ahead_base(tables, 0, FORECAST)
    prices = realized(quarter[CMG_COLUMN], base)
    source = ScenarioNowcaster("x", base, corrections_of("por_horizonte", base, prices), prices, "recientes", 5)
    span = (day("2025-09-05"), day("2025-09-06"))
    soc = pd.Series(20.0, index=base.index)
    scores = plan_income_scores(source, base, prices, soc, COARSE, 2, span)
    assert scores.shape == (2,) and (scores > 0.0).all()
    start = local_day_start_utc(span[0])
    planner, values = RecedingPlanner(BatteryBESS(), COARSE, 2), []
    for stamp in pd.date_range(start, periods=8, freq="3h"):
        target = pd.date_range(stamp, local_day_start_utc(span[0] + 2 * ONE_DAY), freq="15min", inclusive="left")
        left = target < local_day_start_utc(span[0] + ONE_DAY)
        sold = planner.sales(target, source.predict(stamp, target, quarter), 20.0)[left]
        actual = quarter[CMG_COLUMN].loc[target[left]].to_numpy() @ sold / 10.0
        predicted = source.scenarios(span[0], target[left]) @ sold / 10.0
        values.append(crps(predicted[None, :, None], np.array([[actual]]))[0, 0])
    assert scores[0] == pytest.approx(np.mean(values), rel=1e-6)
