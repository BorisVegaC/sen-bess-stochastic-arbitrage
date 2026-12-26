"""Pruebas del motor walk-forward: causalidad, identidad con la Fase 3 y traspaso de estado entre días."""

from __future__ import annotations

import datetime as dt
from itertools import pairwise
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from backtest.policies import (
    ForecastMilpPolicy,
    QuantileRulePolicy,
    ReactiveLagPolicy,
    check_quantiles,
    trailing_quantiles,
)
from backtest.settlement import settle
from backtest.walk_forward import (
    Decision,
    DecisionWindow,
    DispatchPolicy,
    PlanExecutionError,
    SystemState,
    decision_windows,
    evaluation_slice,
    run_walk_forward,
    visible_history,
)
from data.schema import CMG_COLUMN, local_day_start_utc
from forecasting.baselines import SLOT_FORECASTERS, PerfectForesight
from forecasting.interface import InsufficientHistoryError, PriceForecaster
from optimization.day_ahead import DayAheadPlanner
from optimization.degradation import nmc_xu2018
from optimization.oracle_milp import OracleOptions, solve_rolling_oracle
from physics.battery import BatteryBESS
from tests.test_forecasting import DST_DAYS, MODELS, ONE_DAY, day, horizon, local_market, predict

COARSE = nmc_xu2018(replacement_cost_usd_per_mwh=100_000.0, n_segments=4)  # 4 tramos: mismo modelo, más rápido
RULE = "rule_quantile_28d"
DAYS = [*DST_DAYS, "2025-01-15", "2026-06-10"]  # los 5 cambios de hora y dos días normales
STEP = {"15min": pd.Timedelta(minutes=15), "1h": pd.Timedelta(hours=1)}
PLANNED = ["forecast_usd_mwh", "charge_mw", "discharge_mw", "soc_end_mwh"]


def milp(forecaster: PriceForecaster) -> ForecastMilpPolicy:
    return ForecastMilpPolicy(forecaster, DayAheadPlanner(BatteryBESS(), COARSE))


def policy_for(model: str) -> DispatchPolicy:
    if model == RULE:
        return QuantileRulePolicy(SLOT_FORECASTERS["dow_4w"], BatteryBESS())
    return milp(SLOT_FORECASTERS[model])


def perturbed(prices: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """La misma historia, con todos los precios desde ``cutoff`` multiplicados por 100 más 500."""
    price = prices[CMG_COLUMN]
    return prices.assign(**{CMG_COLUMN: price.where(prices.index < cutoff, price * 100.0 + 500.0)})


def on_day(run: pd.DataFrame, date: dt.date) -> pd.DataFrame:
    return run[run["timestamp_local"].dt.date == date]


def assert_same_plan(a: pd.DataFrame, b: pd.DataFrame) -> None:
    assert len(a) == len(b) > 0
    assert np.abs(a[PLANNED].to_numpy() - b[PLANNED].to_numpy()).max() < 1e-12


# ---------------------------------------------------------------------------
# Perturbación del futuro
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("freq", ["15min", "1h"])
@pytest.mark.parametrize("lag", [0, 24])
@pytest.mark.parametrize("target", DAYS)
def test_unpublished_prices_never_change_the_48h_forecast(target: str, lag: int, freq: str) -> None:
    decision = day(target)
    prices = local_market(decision - 28 * ONE_DAY, decision + ONE_DAY, freq)
    shocked = perturbed(prices, local_day_start_utc(decision) - pd.Timedelta(hours=lag))  # con 24 h cae también d-1
    for model in MODELS:
        a, b = (predict(series, decision, model, lag) for series in (prices, shocked))
        assert np.abs(a - b).max() < 1e-12, model


@pytest.mark.parametrize(
    "freq, models", [("1h", (*MODELS, RULE)), ("15min", ("dow_4w", RULE))], ids=["1h", "15min"]
)
@pytest.mark.parametrize("lag", [0, 24])
@pytest.mark.parametrize("target", DAYS)
def test_unpublished_prices_never_change_the_dispatch(
    target: str, lag: int, freq: str, models: Tuple[str, ...]
) -> None:
    decision = day(target)
    prices = local_market(decision - 28 * ONE_DAY, decision + ONE_DAY, freq)
    shocked = perturbed(prices, local_day_start_utc(decision) - pd.Timedelta(hours=lag))
    for model in models:
        a, b = (
            run_walk_forward(
                series, policy_for(model), BatteryBESS(), decision, decision + ONE_DAY, info_lag_hours=lag
            )
            for series in (prices, shocked)
        )
        assert_same_plan(on_day(a, decision), on_day(b, decision))
        assert on_day(a, decision)[["charge_mw", "discharge_mw"]].to_numpy().any(), "el plan no debe ser trivial"


def test_the_perturbation_test_detects_a_leak() -> None:
    """Control positivo: el oráculo sí cambia, y al día siguiente la perturbación ya es visible."""
    decision = day("2026-06-10")
    prices = local_market(decision - ONE_DAY, decision + ONE_DAY, "1h")
    shocked = perturbed(prices, local_day_start_utc(decision))
    a, b = (
        run_walk_forward(series, milp(PerfectForesight(series)), BatteryBESS(), decision, decision + ONE_DAY)
        for series in (prices, shocked)
    )
    with pytest.raises(AssertionError):
        assert_same_plan(on_day(a, decision), on_day(b, decision))
    a, b = (
        run_walk_forward(series, policy_for("persist_d1"), BatteryBESS(), decision, decision + ONE_DAY)
        for series in (prices, shocked)
    )
    with pytest.raises(AssertionError):
        assert_same_plan(on_day(a, decision + ONE_DAY), on_day(b, decision + ONE_DAY))


@pytest.mark.parametrize("lag", [0, 24])
@pytest.mark.parametrize("target", DAYS)
def test_reactive_decision_at_t_only_uses_earlier_prices(target: str, lag: int) -> None:
    decision = day(target)
    prices = local_market(decision - 28 * ONE_DAY, decision, "15min")
    rows = horizon(prices, decision, days=1)
    delay = pd.Timedelta(hours=lag)
    for t in (rows[0], rows[len(rows) // 2 + 3], rows[-1]):
        a, b = (
            run_walk_forward(
                series, ReactiveLagPolicy(BatteryBESS()), BatteryBESS(), decision, decision, info_lag_hours=lag
            )
            for series in (prices, perturbed(prices, t - delay))
        )
        assert_same_plan(a[a.index <= t], b[b.index <= t])
        assert t == rows[-1] or a["forecast_usd_mwh"][t + STEP["15min"]] != b["forecast_usd_mwh"][t + STEP["15min"]]
        lagged = prices[CMG_COLUMN].loc[a.index - STEP["15min"] - delay]  # pi_{t-1}, en tiempo absoluto
        np.testing.assert_array_equal(a["forecast_usd_mwh"], lagged)


# ---------------------------------------------------------------------------
# Qué entrega el motor en cada decisión
# ---------------------------------------------------------------------------
class _Spy:
    """Registra cada llamada y pide una carga constante."""

    def __init__(self, cadence: str, charge_mw: float = 1.0) -> None:
        self.cadence: Any = cadence
        self.charge_mw = charge_mw
        self.calls: List[Tuple[DecisionWindow, pd.DatetimeIndex, SystemState]] = []

    def decide(self, window: DecisionWindow, history_df: pd.DataFrame, state: SystemState) -> Decision:
        self.calls.append((window, pd.DatetimeIndex(history_df.index), state))
        n = window.n_execute
        return Decision(np.full(n, self.charge_mw), np.zeros(n), np.zeros(n), exact=False, memory=len(self.calls))


@pytest.mark.parametrize("freq", ["15min", "1h"])
@pytest.mark.parametrize("lag", [0, 24])
@pytest.mark.parametrize("cadence", ["day", "interval"])
@pytest.mark.parametrize("target", DST_DAYS)
def test_history_ends_strictly_before_the_publication_cutoff(target: str, cadence: str, lag: int, freq: str) -> None:
    prices = local_market(day(target, -4), day(target, 1), freq)
    spy = _Spy(cadence, charge_mw=0.05)
    run = run_walk_forward(prices, spy, BatteryBESS(), day(target, -1), day(target, 1), info_lag_hours=lag)
    assert len(spy.calls) == (3 if cadence == "day" else len(run))
    for number, (window, seen, state) in enumerate(spy.calls):
        cutoff = window.decision_ts - pd.Timedelta(hours=lag)
        assert seen[-1] < cutoff and seen[-1] == cutoff - STEP[freq]  # todo lo publicado y nada más
        assert seen[0] == prices.index[0]
        assert state.memory == (number or None)
        assert state.soc_mwh == run["soc_start_mwh"][window.decision_ts]


@pytest.mark.parametrize("target, quarters", DST_DAYS.items())
def test_windows_follow_the_local_calendar(target: str, quarters: int) -> None:
    prices = local_market(day(target, -1), day(target, 1))
    windows = list(decision_windows(prices, day(target, -1), day(target, 1), "day"))
    assert [w.n_execute for w in windows] == [96, quarters, 96]
    assert [len(w.target) for w in windows] == [96 + quarters, quarters + 96, 96]  # el último no pasa del final
    for window in windows:
        assert window.decision_ts == window.target[0] == local_day_start_utc(window.day)
    steps = list(decision_windows(prices, day(target, -1), day(target, 1), "interval"))
    assert [w.decision_ts for w in steps] == list(prices.index)
    assert all(w.n_execute == len(w.target) == 1 for w in steps)


# ---------------------------------------------------------------------------
# Identidad con el oráculo de la Fase 3
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("freq", ["15min", "1h"])
@pytest.mark.parametrize(
    "first, last, horizon_hours",
    [
        ("2024-09-05", "2024-09-08", 48),  # con ventanas de 24/48 h, la Fase 3 coincide con el calendario local
        ("2025-09-03", "2025-09-07", 48),  # mientras no haya pasado un cambio de hora
        ("2026-09-03", "2026-09-06", 48),
        ("2025-04-05", "2025-04-06", 49),  # día de 25 h: las dos ventanas ven hasta el mismo final
        ("2026-04-03", "2026-04-04", 49),
    ],
)
def test_perfect_forecast_reproduces_the_phase3_rolling_oracle(
    first: str, last: str, horizon_hours: int, freq: str
) -> None:
    prices = local_market(day(first, -2), day(last, 2), freq)
    realized = evaluation_slice(prices, day(first), day(last))
    run = run_walk_forward(prices, milp(PerfectForesight(prices)), BatteryBESS(), day(first), day(last))
    phase3 = solve_rolling_oracle(
        realized,
        BatteryBESS(),
        COARSE,
        OracleOptions(terminal_mode="fixed", backend="highspy"),
        horizon_hours=horizon_hours,
    )
    ours = settle(realized, run, BatteryBESS(), COARSE)
    assert abs(ours.neto_usd - phase3.net_profit_rainflow_usd) < 1e-6
    assert abs(ours.desgaste_usd - phase3.rainflow_degradation_cost_usd) < 1e-6
    np.testing.assert_allclose(run["soc_end_mwh"], phase3.dispatch["soc_end_mwh"], rtol=0, atol=1e-6)


# ---------------------------------------------------------------------------
# Estado entre días
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model", ["sma_7d", RULE])
@pytest.mark.parametrize("target, quarters", [*DST_DAYS.items(), ("2026-06-10", 96)])
def test_soc_is_inherited_from_the_previous_day(target: str, quarters: int, model: str) -> None:
    first, last = day(target, -1), day(target, 1)
    prices = local_market(first - 28 * ONE_DAY, last)
    run = run_walk_forward(prices, policy_for(model), BatteryBESS(), first, last)
    days = [on_day(run, first + k * ONE_DAY) for k in range(3)]
    assert [len(rows) for rows in days] == [96, quarters, 96]
    boundaries = [(a["soc_end_mwh"].iloc[-1], b["soc_start_mwh"].iloc[0]) for a, b in pairwise(days)]
    assert all(end == start for end, start in boundaries)
    assert any(abs(end - 20.0) > 1.0 for end, _ in boundaries), "ningún día debe partir del SoC inicial por defecto"
    assert run["soc_start_mwh"].iloc[0] == 20.0
    flow = 0.25 * (0.95 * run["charge_mw"] - run["discharge_mw"] / 0.95)
    np.testing.assert_allclose(run["soc_end_mwh"], 20.0 + flow.cumsum(), rtol=0, atol=1e-6)  # sin deriva ni reinicio


def test_milp_runs_end_at_the_initial_soc() -> None:
    prices = local_market(day("2026-08-28"), day("2026-09-08"), "1h")
    for policy in (policy_for("persist_d7"), milp(PerfectForesight(prices))):
        run = run_walk_forward(prices, policy, BatteryBESS(), day("2026-09-04"), day("2026-09-08"))
        assert run["soc_end_mwh"].iloc[-1] == pytest.approx(20.0, abs=1e-6)


def test_runs_do_not_share_state() -> None:
    """Ni la batería ni la estrategia cambian: repetir la corrida da exactamente lo mismo."""
    prices, battery = local_market(day("2026-05-13"), day("2026-06-12"), "1h"), BatteryBESS()
    for policy in (policy_for("dow_4w"), policy_for(RULE), ReactiveLagPolicy(battery)):
        first, second = (
            run_walk_forward(prices, policy, battery, day("2026-06-10"), day("2026-06-12")) for _ in range(2)
        )
        pd.testing.assert_frame_equal(first, second)
        assert battery.soc_mwh == 20.0


# ---------------------------------------------------------------------------
# Estrategias por cuantiles
# ---------------------------------------------------------------------------
def _reference_rule(signal: np.ndarray, low: np.ndarray, high: np.ndarray, dt_h: float) -> np.ndarray:
    """Potencia neta de la regla con los límites reales del repo: 10 MW, 4-38 MWh, eficiencia 0.95."""
    soc, net = 20.0, []
    for value, cheap, dear in zip(signal, low, high):
        if value <= cheap:
            power = -min(10.0, (38.0 - soc) / (0.95 * dt_h))
            soc -= 0.95 * power * dt_h
        elif value >= dear:
            power = min(10.0, (soc - 4.0) * 0.95 / dt_h)
            soc -= power * dt_h / 0.95
        else:
            power = 0.0
        net.append(power)
    return np.array(net)


@pytest.mark.parametrize("quantiles", [(0.25, 0.75), (0.1, 0.6)])
@pytest.mark.parametrize("lag", [0, 24])
@pytest.mark.parametrize("model", [RULE, "reactive_lag1"])
@pytest.mark.parametrize("target", ["2026-04-04", "2026-09-06"])
def test_quantile_strategies_match_an_independent_simulation(
    target: str, model: str, lag: int, quantiles: Tuple[float, float]
) -> None:
    first, last = day(target, -1), day(target, 1)
    prices = local_market(first - 28 * ONE_DAY, last)
    price, dates = prices[CMG_COLUMN], prices["timestamp_local"].dt.date
    if model == RULE:
        policy: DispatchPolicy = QuantileRulePolicy(SLOT_FORECASTERS["dow_4w"], BatteryBESS(), quantiles)
        signal = np.concatenate([predict(prices, first + k * ONE_DAY, "dow_4w", lag, days=1) for k in range(3)])
    else:
        policy = ReactiveLagPolicy(BatteryBESS(), quantiles)
        signal = price.shift(1 + 4 * lag)[dates >= first].to_numpy()
    run = run_walk_forward(prices, policy, BatteryBESS(), first, last, info_lag_hours=lag)

    published = 1 if lag == 0 else 2
    thresholds: Dict[dt.date, np.ndarray] = {
        d: np.quantile(price[(dates >= d - 28 * ONE_DAY) & (dates <= d - published * ONE_DAY)], quantiles)
        for d in (first, day(target), last)
    }
    low, high = np.array([thresholds[d] for d in run["timestamp_local"].dt.date]).T
    np.testing.assert_array_equal(run["forecast_usd_mwh"], signal)
    expected = _reference_rule(signal, low, high, 0.25)
    np.testing.assert_allclose(run["discharge_mw"] - run["charge_mw"], expected, rtol=0, atol=1e-9)
    assert (expected < 0).any() and (expected > 0).any()


def test_indistinct_thresholds_keep_the_battery_idle() -> None:
    prices = local_market(day("2026-05-13"), day("2026-06-10"), "1h").assign(**{CMG_COLUMN: 0.0})
    for policy in (policy_for(RULE), ReactiveLagPolicy(BatteryBESS())):
        run = run_walk_forward(prices, policy, BatteryBESS(), day("2026-06-10"), day("2026-06-10"))
        assert not run[["charge_mw", "discharge_mw"]].to_numpy().any()


def test_quantile_window_requires_28_days() -> None:
    d = day("2026-06-10")
    prices = local_market(d - 28 * ONE_DAY, d)
    history = visible_history(prices, local_day_start_utc(d), 0)
    low, high = trailing_quantiles(history, d, (0.25, 0.75))
    assert (low, high) == tuple(np.quantile(history[CMG_COLUMN], (0.25, 0.75)))
    with pytest.raises(InsufficientHistoryError, match="2026-05-13"):
        trailing_quantiles(history.iloc[1:], d, (0.25, 0.75))
    with pytest.raises(InsufficientHistoryError, match="Ningún día"):
        trailing_quantiles(history, d + 40 * ONE_DAY, (0.25, 0.75))


@pytest.mark.parametrize("quantiles", [(0.75, 0.25), (0.5, 0.5), (-0.1, 0.5), (0.5, 1.1), (float("nan"), 0.5)])
def test_invalid_quantiles_are_rejected(quantiles: Tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="cuantil"):
        check_quantiles(quantiles)


# ---------------------------------------------------------------------------
# Errores del motor y del planificador
# ---------------------------------------------------------------------------
class _FixedPlan:
    """Pide siempre las mismas potencias."""

    cadence: Any = "day"

    def __init__(self, steps: int, exact: bool) -> None:
        self._decision = Decision(np.full(steps, 10.0), np.zeros(steps), np.zeros(steps), exact)

    def decide(self, window: DecisionWindow, history_df: pd.DataFrame, state: SystemState) -> Decision:
        return self._decision


def test_a_plan_beyond_the_physical_limits_is_not_silently_clipped() -> None:
    prices, d = local_market(day("2026-06-09"), day("2026-06-10")), day("2026-06-10")
    with pytest.raises(PlanExecutionError, match="10 MW"):
        run_walk_forward(prices, _FixedPlan(96, exact=True), BatteryBESS(), d, d)
    run = run_walk_forward(prices, _FixedPlan(96, exact=False), BatteryBESS(), d, d)
    assert run["soc_end_mwh"].max() == 38.0 and run["charge_mw"].iloc[-1] == 0.0


def test_engine_rejects_invalid_requests() -> None:
    prices, d = local_market(day("2026-06-09"), day("2026-06-10")), day("2026-06-10")
    policy = _FixedPlan(96, exact=False)
    with pytest.raises(ValueError, match="96 intervalos"):
        run_walk_forward(prices, _FixedPlan(95, exact=False), BatteryBESS(), d, d)
    with pytest.raises(ValueError, match="info_lag_hours"):
        run_walk_forward(prices, policy, BatteryBESS(), d, d, info_lag_hours=-1)
    for first, last in ((d, d + ONE_DAY), (d - 2 * ONE_DAY, d), (d, d - ONE_DAY)):
        with pytest.raises(ValueError, match="no cubre completos"):
            run_walk_forward(prices, policy, BatteryBESS(), first, last)


def test_planner_validates_its_state() -> None:
    target = horizon(local_market(day("2026-06-10"), day("2026-06-10"), "1h"), day("2026-06-10"), days=1)
    planner, price = DayAheadPlanner(BatteryBESS(), COARSE), np.arange(24.0)
    with pytest.raises(ValueError, match="no corresponde al SoC real"):
        planner.plan(target, price, 24, 20.0, 0.0, np.array([8.5, 8.5, 0.0, 0.0]))
    with pytest.raises(ValueError, match="cyclic|terminal_mode"):
        DayAheadPlanner(BatteryBESS(), COARSE, OracleOptions(terminal_mode="cyclic"))
