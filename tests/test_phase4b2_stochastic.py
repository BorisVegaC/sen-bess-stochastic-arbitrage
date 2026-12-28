"""Pruebas del despacho estocástico: equivalencia con el determinístico, CVaR exacto, monotonía y motor.

El árbitro es ``textbook``: el mismo problema armado aparte, ecuación por ecuación, con un ingreso y un desgaste por
escenario como en la formulación original. El modelo del repo saca el desgaste del CVaR; aquí se prueba que da igual.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, List, Tuple

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

from backtest.baseline_runs import dispatch_baseline, run_baseline
from backtest.risk import tail_mean
from backtest.scenario_store import ScenarioBook, ScenarioRunSpec, StoredScenarios, mean_table
from data.schema import CMG_COLUMN, assemble_canonical_df
from optimization.backends import SOLVERS
from optimization.day_ahead import ROLLING_OPTIONS, DayAheadPlanner, RiskAversion
from optimization.degradation import nmc_xu2018
from optimization.dispatch_problem import DispatchProblem, DispatchSolution
from optimization.oracle_milp import _make_context, _window_problem
from physics.battery import BatteryBESS
from tests.test_forecasting import ONE_DAY, day, local_market

COARSE = nmc_xu2018(replacement_cost_usd_per_mwh=100_000.0, n_segments=4)
STEPS, SIZE = 10, 40


def scenarios(seed: int = 3, size: int = SIZE, steps: int = STEPS) -> np.ndarray:
    """Trayectorias con forma diaria, un nivel común por escenario y ruido por hora."""
    rng = np.random.default_rng(seed)
    shape = 70.0 + 55.0 * np.sin(np.arange(steps) / steps * 2 * np.pi + 0.7)
    return np.maximum(shape + rng.normal(0.0, 18.0, (size, 1)) + rng.normal(0.0, 28.0, (size, steps)), 0.0)


def problem(prices: np.ndarray, weight: float, level: float = 0.90) -> DispatchProblem:
    """El problema que arma el planificador para un horizonte que se ejecuta completo."""
    index = pd.date_range("2025-06-10 04:00", periods=prices.shape[1], freq="1h", tz="UTC")
    battery = BatteryBESS()
    context = _make_context(assemble_canonical_df(index, "X", prices.mean(axis=0)), battery, COARSE, ROLLING_OPTIONS)
    base = _window_problem(context, 0, len(index), battery.soc_mwh - battery.soc_min_mwh, None, 0.0)
    return replace(base, price_deviation=prices - prices.mean(axis=0), risk_weight=weight, tail=1.0 - level)


def solve(p: DispatchProblem, backend: str = "highspy") -> DispatchSolution:
    return SOLVERS[backend](p, 1e-9, None)


def outcome(p: DispatchProblem, solution: DispatchSolution, prices: np.ndarray) -> np.ndarray:
    """Utilidad neta de cada escenario: ingreso menos el desgaste del plan."""
    wear = (solution.cell_charge @ p.charge_cost + solution.cell_discharge @ p.discharge_cost).sum()
    return prices @ (solution.discharge - solution.charge) * p.dt_h - wear


def textbook(p: DispatchProblem, prices: np.ndarray, weight: float, level: float) -> Tuple[float, np.ndarray]:
    """Resuelve ``max (1-L) E[u_s] + L (v - sum z_s / ((1-a) S))`` con ``u_s`` y su desgaste en cada escenario.

    Returns:
        Valor objetivo y potencia neta por paso.
    """
    size, steps, segments = len(prices), p.n_steps, p.n_segments
    names: List[Any] = [("pc", t) for t in range(steps)] + [("pd", t) for t in range(steps)]
    names += [(kind, t, j) for kind in ("c", "d") for t in range(steps) for j in range(segments)]
    names += [("s", t, j) for t in range(steps + 1) for j in range(segments)]
    names += [("u", k) for k in range(size)] + [("z", k) for k in range(size)] + [("v",)]
    column = {name: number for number, name in enumerate(names)}
    bounds: List[Tuple[Any, Any]] = [(0.0, None)] * len(names)
    for t in range(steps):
        bounds[column["pc", t]], bounds[column["pd", t]] = (0.0, p.charge_ub[t]), (0.0, p.discharge_ub[t])
    for t in range(steps + 1):
        for j in range(segments):
            bounds[column["s", t, j]] = (0.0, p.segment_caps[j])
    for k in range(size):
        bounds[column["u", k]] = (None, None)
    bounds[column[("v",)]] = (None, None)
    equal: List[Tuple[dict, float]] = []
    for t in range(steps):
        equal.append(({("pc", t): -p.eta_charge * p.dt_h, **{("c", t, j): 1.0 for j in range(segments)}}, 0.0))
        equal.append(({("pd", t): -p.dt_h / p.eta_discharge, **{("d", t, j): 1.0 for j in range(segments)}}, 0.0))
        for j in range(segments):
            equal.append(({("s", t + 1, j): 1.0, ("s", t, j): -1.0, ("c", t, j): -1.0, ("d", t, j): 1.0}, 0.0))
    equal.append(({("s", 0, j): 1.0 for j in range(segments)}, p.initial_energy))
    equal.append(({("s", steps, j): 1.0 for j in range(segments)}, p.terminal_energy))
    wear = {**{("c", t, j): p.charge_cost[j] for t in range(steps) for j in range(segments)},
            **{("d", t, j): p.discharge_cost[j] for t in range(steps) for j in range(segments)}}
    for k in range(size):  # u_k = ingreso con los precios de k menos C(u)
        row = {("u", k): 1.0, **wear}
        for t in range(steps):
            row["pc", t], row["pd", t] = prices[k, t] * p.dt_h, -prices[k, t] * p.dt_h
        equal.append((row, 0.0))
    below = [({("v",): 1.0, ("u", k): -1.0, ("z", k): -1.0}, 0.0) for k in range(size)]

    def matrix(rows: List[Tuple[dict, float]]) -> Tuple[np.ndarray, np.ndarray]:
        out = np.zeros((len(rows), len(names)))
        for number, (row, _) in enumerate(rows):
            for name, value in row.items():
                out[number, column[name]] += value
        return out, np.array([bound for _, bound in rows])

    cost = np.zeros(len(names))
    for k in range(size):
        cost[column["u", k]] = -(1.0 - weight) / size
        cost[column["z", k]] = weight / ((1.0 - level) * size)
    cost[column[("v",)]] = -weight
    (a_ub, b_ub), (a_eq, b_eq) = matrix(below), matrix(equal)
    result = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    assert result.success, result.message
    return -result.fun, result.x[steps : 2 * steps] - result.x[:steps]


# ---------------------------------------------------------------------------
# Equivalencia
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [3, 4, 5])
def test_risk_neutral_equals_the_deterministic_with_the_mean_price(seed: int) -> None:
    """Mismo valor y misma trayectoria por tres vías: libro de texto con S escenarios, repo y determinístico."""
    prices = scenarios(seed)
    deterministic = solve(replace(problem(prices, 0.0), price_deviation=None))
    neutral = solve(problem(prices, 0.0))
    value, net = textbook(problem(prices, 0.0), prices, 0.0, 0.90)
    assert neutral.objective == deterministic.objective
    assert np.array_equal(neutral.discharge - neutral.charge, deterministic.discharge - deterministic.charge)
    assert -deterministic.objective == pytest.approx(value, abs=1e-6)
    assert np.allclose(deterministic.discharge - deterministic.charge, net, atol=1e-6)
    assert np.abs(net).sum() > 10.0, "el plan no debe ser trivial"


@pytest.mark.parametrize("level", [0.90, 0.95, 0.80])
@pytest.mark.parametrize("weight", [0.2, 0.6, 1.0])
def test_cvar_model_matches_the_textbook_and_the_direct_calculation(weight: float, level: float) -> None:
    prices = scenarios()
    p = problem(prices, weight, level)
    solution = solve(p)
    value, net = textbook(p, prices, weight, level)
    assert -solution.objective == pytest.approx(value, abs=1e-6)
    utility = outcome(p, solution, prices)
    worst = np.sort(utility)[: round((1.0 - level) * SIZE)].mean()  # 4, 2 y 8 escenarios enteros
    assert (1.0 - weight) * utility.mean() + weight * worst == pytest.approx(value, abs=1e-6)
    assert tail_mean(utility, 1.0 - level, np.ones((1, SIZE)))[0] == pytest.approx(worst, rel=1e-12)
    assert np.allclose(solution.discharge - solution.charge, net, atol=1e-5)


def test_fractional_tails_use_part_of_a_scenario() -> None:
    """Con S = 25 y 10 % la cola son dos escenarios y medio, en el optimizador y en la métrica."""
    prices = scenarios(size=25)
    p = problem(prices, 0.5)
    utility = np.sort(outcome(p, solve(p), prices))
    tail = (utility[0] + utility[1] + 0.5 * utility[2]) / 2.5
    assert -solve(p).objective == pytest.approx(0.5 * utility.mean() + 0.5 * tail, abs=1e-6)
    assert tail_mean(utility, 0.1, np.ones((1, 25)))[0] == pytest.approx(tail, rel=1e-12)


def test_the_sign_convention_is_utility_not_loss() -> None:
    """El CVaR de la utilidad es menos el CVaR de la pérdida ``L = -(ingreso - desgaste)`` en la cola superior."""
    utility = np.random.default_rng(5).normal(10.0, 40.0, 200)
    loss = -utility
    upper_tail = np.sort(loss)[-20:].mean()
    assert tail_mean(utility, 0.10, np.ones((1, 200)))[0] == pytest.approx(-upper_tail, rel=1e-12)
    assert tail_mean(utility, 0.10, np.ones((1, 200)))[0] < np.quantile(utility, 0.10) < utility.mean()


def test_more_aversion_never_raises_the_mean_nor_lowers_the_cvar() -> None:
    prices = scenarios(seed=8, size=100)
    means, tails, traded = [], [], []
    for weight in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        p = problem(prices, weight)
        solution = solve(p)
        utility = outcome(p, solution, prices)
        means.append(utility.mean())
        tails.append(np.sort(utility)[:10].mean())
        traded.append(solution.discharge.sum())
    assert (np.diff(means) <= 1e-6).all() and (np.diff(tails) >= -1e-6).all()
    assert means[0] - means[-1] > 1.0 and tails[-1] - tails[0] > 1.0 and traded[-1] < traded[0]


def test_both_backends_solve_the_same_risk_problem() -> None:
    prices = scenarios(size=20)
    a, b = (solve(problem(prices, 0.4), backend) for backend in ("highspy", "pyomo"))
    assert a.objective == pytest.approx(b.objective, abs=1e-6)
    assert np.allclose(a.discharge - a.charge, b.discharge - b.charge, atol=1e-5)


# ---------------------------------------------------------------------------
# Planificador y motor
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("weight, level", [(0.3, 0.90), (1.0, 0.90), (0.5, 0.80)])
def test_planner_protects_the_left_tail_of_skewed_scenarios(weight: float, level: float) -> None:
    """El plan es el del libro de texto en 48 h, con alzas de precio asimétricas en el día que se ejecuta.

    Con precios casi simétricos, proteger la cola equivocada daría un plan parecido y no se notaría.
    """
    rng, hours = np.random.default_rng(7), np.arange(24)
    base = 60.0 - 35.0 * np.exp(-((hours - 13.0) / 4.0) ** 2) + 25.0 * np.exp(-((hours - 21.0) / 2.0) ** 2)
    today = base + rng.exponential(45.0, (SIZE, 24)) * ((hours >= 18) | (hours <= 3)) + rng.normal(0.0, 6.0, (SIZE, 24))
    whole = np.hstack([today, np.tile(base, (SIZE, 1))])  # el día siguiente entra con su precio medio
    index = pd.date_range("2025-06-10 04:00", periods=48, freq="1h", tz="UTC")
    planner = DayAheadPlanner(BatteryBESS(), COARSE, risk=RiskAversion(weight, level))
    plan = planner.plan(index, whole.mean(axis=0), 24, BatteryBESS().soc_mwh, 0.0, None, today)
    right, mirrored = (textbook(problem(prices, 0.0), prices, weight, level)[1][:24]
                       for prices in (whole, 2.0 * whole.mean(axis=0) - whole))
    assert np.allclose(plan.discharge_mw - plan.charge_mw, right, atol=1e-4)
    assert np.abs(right - mirrored).max() > 1.0, "la prueba no distinguiría la cola equivocada"


def test_planner_rejects_scenarios_that_do_not_average_the_price() -> None:
    prices, index = scenarios(steps=24), pd.date_range("2025-06-10 04:00", periods=48, freq="1h", tz="UTC")
    planner = DayAheadPlanner(BatteryBESS(), COARSE, risk=RiskAversion(0.5))
    mean = np.tile(prices.mean(axis=0), 2)
    planner.plan(index, mean, 24, 20.0, 0.0, None, prices)
    with pytest.raises(ValueError, match="no coincide con el precio"):
        planner.plan(index, mean + 0.01, 24, 20.0, 0.0, None, prices)
    with pytest.raises(ValueError, match="deben tener 24 pasos"):
        planner.plan(index, mean, 24, 20.0, 0.0, None, prices[:, :23])
    for bad in ((-0.1, 0.9), (1.1, 0.9), (0.5, 1.0), (0.5, 0.0)):
        with pytest.raises(ValueError, match="0 <= weight <= 1"):
            RiskAversion(*bad)


def _book(first: Any, n_days: int, spread: float) -> ScenarioBook:
    shape = 70.0 + 50.0 * np.cos((np.arange(24) - 20.0) / 24 * 2 * np.pi)
    rng = np.random.default_rng(1)
    paths = np.maximum(shape + rng.normal(0.0, spread, (n_days, 30, 1)) * np.sin(np.arange(24)) +
                       rng.normal(0.0, spread, (n_days, 30, 24)), 0.0)
    return ScenarioBook(first, paths, np.tile(shape, (n_days, 1)))


@pytest.mark.parametrize("target", ["2025-06-11", "2025-09-07", "2026-04-04"])
def test_engine_runs_scenarios_through_the_same_settlement(target: str) -> None:
    """En días de 23, 24 y 25 horas; sin aversión el despacho es idéntico al del pronóstico medio."""
    first, last = day(target, -1), day(target, 1)
    quarter = local_market(first - 3 * ONE_DAY, last)
    hourly = quarter.iloc[::4].assign(**{CMG_COLUMN: quarter[CMG_COLUMN].to_numpy().reshape(-1, 4).mean(axis=1)})
    book = _book(first, 3, 45.0)
    means = mean_table(hourly, book)
    source = StoredScenarios("m", means, book.first_day, book.paths)
    spec = ScenarioRunSpec("SINTETICO", first, last, 100_000.0, 0, "m", "1h", "sha", scenario_sha256="x")
    runs = {weight: run_baseline(replace(spec, risk_weight=weight), quarter, hourly, source)
            for weight in (0.0, 0.3, 1.0)}
    plain = dispatch_baseline(replace(spec, risk_weight=0.0), hourly, source)
    neutral = runs[0.0]["1h"].ledger
    pd.testing.assert_frame_equal(neutral[plain.columns], plain)
    energy = [runs[weight]["1h"].ledger["discharge_mw"].sum() for weight in (0.0, 0.3, 1.0)]
    assert energy[0] > energy[1] > energy[2]
    expected = means[means["horizon_day"] == 0]["forecast_usd_mwh"].to_numpy()
    assert np.array_equal(runs[0.3]["1h"].ledger["forecast_usd_mwh"], expected)
    for run in runs.values():
        nets = [run[name].report["summary"]["neto_usd"] for name in ("1h", "1h->15min")]
        assert nets[0] == pytest.approx(nets[1], abs=1e-6)


def test_certain_scenarios_reproduce_the_deterministic_day_after_day() -> None:
    """Con todos los escenarios iguales el riesgo no pesa: cada día hereda el mismo SoC, rampa y reparto por tramos."""
    first, last = day("2025-06-10"), day("2025-06-15")
    quarter = local_market(first - 3 * ONE_DAY, last)
    hourly = quarter.iloc[::4].assign(**{CMG_COLUMN: quarter[CMG_COLUMN].to_numpy().reshape(-1, 4).mean(axis=1)})
    shape = 80.0 + 60.0 * np.cos((np.arange(24) - 21.0) / 24 * 2 * np.pi)
    expected = np.maximum(shape + np.random.default_rng(3).normal(0.0, 35.0, (6, 24)), 0.0)
    book = ScenarioBook(first, np.repeat(expected[:, None], 10, axis=1), np.roll(expected, -1, axis=0))
    source = StoredScenarios("m", mean_table(hourly, book), first, book.paths)
    spec = ScenarioRunSpec("SINTETICO", first, last, 100_000.0, 0, "m", "1h", "sha")
    averse, plain = (dispatch_baseline(replace(spec, risk_weight=weight), hourly, source) for weight in (0.7, 0.0))
    for name in ("charge_mw", "discharge_mw", "soc_end_mwh"):
        assert np.allclose(averse[name], plain[name], atol=1e-5)
    assert plain["discharge_mw"].sum() > 100.0


def test_identity_separates_every_risk_setting() -> None:
    spec = ScenarioRunSpec("X", day("2025-06-10"), day("2025-06-11"), 1e5, 0, "m", "1h", "sha", risk_weight=0.2)
    others = [replace(spec, risk_weight=0.3), replace(spec, risk_level=0.95), replace(spec, scenario_sha256="otro"),
              replace(spec, forecast_sha256="otro")]
    identities = [str(each.identity("1h")) for each in (spec, *others)]
    assert len(set(identities)) == 5
    assert spec.risk() == RiskAversion(0.2, 0.90)
