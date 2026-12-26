"""Pruebas de liquidación y métricas: rainflow continuo, factibilidad por paso, contabilidad y casos con ceros."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
import pytest

from backtest.metrics import (
    against_oracle,
    daily_table,
    forecast_errors,
    max_drawdown,
    subhourly_premium,
    summarize,
)
from backtest.policies import QuantileRulePolicy
from backtest.settlement import (
    FeasibilityError,
    ReconciliationError,
    check_feasibility,
    hold_hourly_dispatch,
    settle,
    soc_path,
    wear_by_step,
)
from backtest.walk_forward import evaluation_slice, run_walk_forward
from battery.rainflow import compute_rainflow_degradation
from data.cen_loader import resample_15min_to_hourly
from data.schema import CMG_COLUMN
from forecasting.baselines import SLOT_FORECASTERS
from optimization.degradation import nmc_xu2018
from optimization.oracle_milp import evaluate_dispatch
from physics.battery import BatteryBESS
from tests.test_forecasting import DST_DAYS, ONE_DAY, day, local_market

CONFIG = nmc_xu2018(replacement_cost_usd_per_mwh=100_000.0)


def phi(depth: float) -> float:
    return float(CONFIG.stress(np.array([depth]))[0])


def dispatch_from_soc(prices: pd.DataFrame, soc: np.ndarray, forecast: float = 50.0) -> pd.DataFrame:
    """Despacho que recorre exactamente ``soc`` [MWh] con eficiencia 0.95."""
    flow = np.diff(soc) / ((prices.index[1] - prices.index[0]) / pd.Timedelta(hours=1))
    return pd.DataFrame(
        {
            "timestamp_local": prices["timestamp_local"],
            "forecast_usd_mwh": forecast,
            "charge_mw": np.maximum(flow, 0.0) / 0.95,
            "discharge_mw": np.maximum(-flow, 0.0) * 0.95,
            "soc_start_mwh": soc[:-1],
            "soc_end_mwh": soc[1:],
        },
        index=prices.index,
    )


def rule_run(first: dt.date, last: dt.date, freq: str = "15min") -> Dict[str, pd.DataFrame]:
    """Mercado y despacho de la regla por cuantiles en ``[first, last]``."""
    prices = local_market(first - 28 * ONE_DAY, last, freq)
    policy = QuantileRulePolicy(SLOT_FORECASTERS["dow_4w"], BatteryBESS())
    return {
        "prices": evaluation_slice(prices, first, last),
        "dispatch": run_walk_forward(prices, policy, BatteryBESS(), first, last),
    }


# ---------------------------------------------------------------------------
# Continuidad de rainflow entre días
# ---------------------------------------------------------------------------
def test_rainflow_counts_cycles_that_cross_midnight() -> None:
    """Un ciclo de 0.8 repartido en 4 días (4 -> 20 -> 36 -> 20 -> 4 MWh): por día parecería costar la mitad."""
    prices = local_market(day("2026-06-10"), day("2026-06-13"), "1h")
    soc = np.concatenate((np.linspace(4.0, 36.0, 49), np.linspace(36.0, 4.0, 49)[1:]))
    result = settle(prices, dispatch_from_soc(prices, soc), BatteryBESS(), CONFIG)
    replacement = 100_000.0 * 40.0
    assert result.desgaste_usd == pytest.approx(replacement * phi(0.8), abs=1e-6)

    by_day = [
        compute_rainflow_degradation(soc[24 * k : 24 * k + 25] / 40.0, CONFIG, 40.0).cost_usd for k in range(4)
    ]
    assert by_day == pytest.approx([replacement * phi(0.4) / 2.0] * 4, abs=1e-6)
    assert result.desgaste_usd == pytest.approx(2.0 ** (CONFIG.stress_b - 1.0) * sum(by_day), abs=1e-6)
    assert result.desgaste_usd > 2.0 * sum(by_day)
    assert result.rainflow.max_depth == pytest.approx(0.8)
    assert result.rainflow.equivalent_full_cycles == pytest.approx(0.8)


def test_daily_wear_adds_up_to_the_single_count_and_follows_the_depth() -> None:
    """Medio ciclo de 0.8 en dos días iguales: el segundo carga más, porque Phi es convexa."""
    prices = local_market(day("2026-06-10"), day("2026-06-11"), "1h")
    result = settle(prices, dispatch_from_soc(prices, np.linspace(4.0, 36.0, 49)), BatteryBESS(), CONFIG)
    daily = daily_table(result.ledger, BatteryBESS())["desgaste_usd"].to_numpy()
    half = 100_000.0 * 40.0 / 2.0
    np.testing.assert_allclose(daily, [half * phi(0.4), half * (phi(0.8) - phi(0.4))], rtol=1e-12)
    assert daily.sum() == pytest.approx(result.desgaste_usd, abs=1e-6)


def test_wear_by_step_on_a_nested_cycle() -> None:
    """0.1 -> 0.9 -> 0.5 -> 0.7 -> 0.1: un ciclo completo de 0.2 dentro de dos medios de 0.8."""
    soc = np.array([0.1, 0.9, 0.5, 0.7, 0.1])
    count = compute_rainflow_degradation(soc, CONFIG, 40.0)
    assert sorted((round(c.depth, 12), c.count) for c in count.cycles) == [(0.2, 1.0), (0.8, 0.5), (0.8, 0.5)]
    unit = 100_000.0 * 40.0 / 2.0
    expected = [phi(0.8), phi(0.4), phi(0.2), phi(0.2) + phi(0.8) - phi(0.4)]
    np.testing.assert_allclose(wear_by_step(soc, count, CONFIG), unit * np.array(expected), rtol=1e-9)


@pytest.mark.parametrize("seed", range(20))
def test_wear_by_step_is_a_partition_of_the_rainflow_cost(seed: int) -> None:
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.normal(0, 0.12, 400) * (rng.random(400) < 0.7))  # con tramos en reposo
    soc = 0.1 + 0.85 * np.abs((walk + 1.0) % 2.0 - 1.0)
    if seed % 2:
        soc = np.round(soc, 1)  # niveles repetidos: empates exactos entre extremos
    count = compute_rainflow_degradation(soc, CONFIG, 40.0)
    wear = wear_by_step(soc, count, CONFIG)
    assert wear.shape == (399,) and wear.min() >= -1e-9
    assert wear.sum() == pytest.approx(count.cost_usd, rel=1e-12)
    assert not wear[np.diff(soc) == 0.0].any()  # en reposo no hay desgaste


# ---------------------------------------------------------------------------
# Contabilidad
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("freq, dt_h", [("15min", 0.25), ("1h", 1.0)])
def test_net_is_revenue_minus_vom_minus_wear_at_realized_prices(freq: str, dt_h: float) -> None:
    market = rule_run(day("2026-09-05"), day("2026-09-08"), freq)
    prices, dispatch = market["prices"], market["dispatch"]
    config = replace(CONFIG, vom_usd_per_mwh=3.0)
    result = settle(prices, dispatch, BatteryBESS(), config)
    price, charge, discharge = (
        s.to_numpy() for s in (prices[CMG_COLUMN], dispatch["charge_mw"], dispatch["discharge_mw"])
    )
    assert discharge.sum() * dt_h > 30.0
    assert result.ingreso_usd == pytest.approx((price * (discharge - charge)).sum() * dt_h, abs=1e-6)
    assert result.vom_usd == pytest.approx(3.0 * discharge.sum() * dt_h, abs=1e-6)
    soc = np.append(20.0, dispatch["soc_end_mwh"]) / 40.0
    assert result.desgaste_usd == pytest.approx(compute_rainflow_degradation(soc, CONFIG, 40.0).cost_usd, abs=1e-6)
    assert result.neto_usd == pytest.approx(result.ingreso_usd - result.vom_usd - result.desgaste_usd, abs=1e-6)
    assert max(result.residuals_usd.values()) < 1e-6
    free = settle(prices, dispatch, BatteryBESS(), CONFIG)
    assert free.vom_usd == 0.0 and free.neto_usd - result.neto_usd == pytest.approx(result.vom_usd, abs=1e-6)

    ledger = result.ledger
    np.testing.assert_array_equal(ledger[CMG_COLUMN], price)
    np.testing.assert_allclose(ledger["ingreso_usd"], price * (discharge - charge) * dt_h, atol=1e-9)
    assert not np.array_equal(ledger["forecast_usd_mwh"], price)  # se liquida al precio real, no al pronosticado


def test_a_settlement_that_does_not_reconcile_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    market = rule_run(day("2026-06-10"), day("2026-06-10"))

    def biased(*args: Any, **kwargs: Any) -> Any:
        audit = evaluate_dispatch(*args, **kwargs)
        return replace(audit, net_profit_usd=audit.net_profit_usd + 2e-6)

    monkeypatch.setattr("backtest.settlement.evaluate_dispatch", biased)
    with pytest.raises(ReconciliationError, match="'neto'"):
        settle(market["prices"], market["dispatch"], BatteryBESS(), CONFIG)


def test_prices_and_dispatch_must_share_the_index() -> None:
    market = rule_run(day("2026-06-10"), day("2026-06-11"))
    with pytest.raises(ValueError, match="mismo índice"):
        settle(market["prices"].iloc[:-1], market["dispatch"], BatteryBESS(), CONFIG)
    with pytest.raises(ValueError, match="mismo índice"):
        settle(market["prices"].iloc[:-1], market["dispatch"].iloc[1:], BatteryBESS(), CONFIG)


def test_a_subrange_can_be_settled_again_without_optimizing() -> None:
    market = rule_run(day("2026-09-03"), day("2026-09-08"))
    whole = settle(market["prices"], market["dispatch"], BatteryBESS(), CONFIG)
    dates = whole.ledger["timestamp_local"].dt.date
    keep = (dates >= day("2026-09-05")) & (dates <= day("2026-09-07"))
    part = settle(market["prices"][keep], market["dispatch"][keep], BatteryBESS(), CONFIG)
    assert part.ledger["soc_start_mwh"].iloc[0] != 20.0  # parte del SoC que traía la corrida
    pd.testing.assert_series_equal(part.ledger["ingreso_usd"], whole.ledger["ingreso_usd"][keep])
    assert part.ingreso_usd == pytest.approx(whole.ledger["ingreso_usd"][keep].sum(), abs=1e-6)
    assert max(part.residuals_usd.values()) < 1e-6


@pytest.mark.parametrize("target", ["2026-04-04", "2026-09-06"])
def test_hourly_dispatch_held_at_15min_matches_phase3(target: str) -> None:
    first, last = day(target, -1), day(target, 1)
    quarter = local_market(first - 28 * ONE_DAY, last)
    hourly = resample_15min_to_hourly(quarter)
    policy = QuantileRulePolicy(SLOT_FORECASTERS["dow_4w"], BatteryBESS())
    dispatch = run_walk_forward(hourly, policy, BatteryBESS(), first, last)
    realized = evaluation_slice(quarter, first, last)
    held = hold_hourly_dispatch(dispatch, realized, BatteryBESS())
    settled = settle(realized, held, BatteryBESS(), CONFIG)
    phase3 = evaluate_dispatch(
        realized, np.repeat(dispatch["charge_mw"], 4), np.repeat(dispatch["discharge_mw"], 4), BatteryBESS(), CONFIG
    )
    at_1h = settle(evaluation_slice(hourly, first, last), dispatch, BatteryBESS(), CONFIG)
    assert settled.neto_usd == pytest.approx(phase3.net_profit_usd, abs=1e-6)
    assert settled.neto_usd == pytest.approx(at_1h.neto_usd, abs=1e-6)  # el precio horario es la media de sus cuartos
    np.testing.assert_allclose(held["soc_end_mwh"].to_numpy()[3::4], dispatch["soc_end_mwh"], atol=1e-9)
    np.testing.assert_array_equal(held["forecast_usd_mwh"], np.repeat(dispatch["forecast_usd_mwh"], 4))


# ---------------------------------------------------------------------------
# Factibilidad por paso
# ---------------------------------------------------------------------------
def _shift_soc(table: pd.DataFrame, target_mwh: float) -> None:
    """Traslada toda la trayectoria: la continuidad y el balance se mantienen."""
    offset = target_mwh - table["soc_end_mwh"].iloc[7]
    table[["soc_start_mwh", "soc_end_mwh"]] += offset


def _set(column: str, value: float) -> Callable[[pd.DataFrame], None]:
    def corrupt(table: pd.DataFrame) -> None:
        table.iloc[7, table.columns.get_loc(column)] = value

    return corrupt


def _simultaneous(table: pd.DataFrame) -> None:
    """2 MW a la carga y lo equivalente a la descarga: el SoC no cambia."""
    table.iloc[7, table.columns.get_loc("charge_mw")] += 2.0
    table.iloc[7, table.columns.get_loc("discharge_mw")] += 2.0 * 0.95**2


def _jump(table: pd.DataFrame) -> None:
    """El SoC salta 1 MWh entre dos pasos, como si se reiniciara."""
    table.iloc[8:, table.columns.get_indexer(["soc_start_mwh", "soc_end_mwh"])] += 1.0


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (_set("charge_mw", -1.0), "potencia negativa"),
        (_set("charge_mw", 10.1), "carga sobre la potencia máxima"),
        (_set("discharge_mw", 10.1), "descarga sobre la potencia máxima"),
        (_set("charge_mw", np.nan), "potencia"),
        (_simultaneous, "carga y descarga simultáneas"),
        (lambda table: _shift_soc(table, 3.9), "SoC bajo el mínimo"),
        (lambda table: _shift_soc(table, 38.1), "SoC sobre el máximo"),
        (_jump, "SoC discontinuo"),
        (_set("charge_mw", 0.5), "balance de energía"),
        (_set("soc_end_mwh", np.nan), "SoC"),
    ],
    ids=["negativa", "carga", "descarga", "nan", "simultánea", "soc_min", "soc_max", "salto", "balance", "soc_nan"],
)
def test_every_physical_violation_is_reported_with_its_interval(
    corrupt: Callable[[pd.DataFrame], None], message: str
) -> None:
    prices = local_market(day("2026-06-10"), day("2026-06-10"), "1h")
    table = dispatch_from_soc(prices, np.linspace(20.0, 21.2, 25))
    check_feasibility(table, BatteryBESS(), 1.0)
    corrupt(table)
    with pytest.raises(FeasibilityError, match=f"{message}.* en 2026-06-10"):
        check_feasibility(table, BatteryBESS(), 1.0)
    with pytest.raises(FeasibilityError):
        settle(prices, table, BatteryBESS(), CONFIG)


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def test_wape_with_zero_prices_is_finite_or_undefined_but_never_nan() -> None:
    errors = forecast_errors(np.array([0.0, 0.0, 100.0, 50.0]), np.array([10.0, 0.0, 80.0, 60.0]))
    assert errors == {"mae": 10.0, "rmse": pytest.approx(150.0**0.5), "wape": pytest.approx(40.0 / 150.0)}
    assert forecast_errors(np.zeros(4), np.array([10.0, 0.0, 0.0, 2.0])) == {
        "mae": 3.0,
        "rmse": pytest.approx(26.0**0.5),
        "wape": None,
    }
    assert forecast_errors(np.array([-10.0, 10.0]), np.zeros(2))["wape"] == 1.0  # base en valor absoluto


@pytest.mark.parametrize(
    "pnl, expected",
    [([5.0, -3.0, -4.0, 10.0, -1.0], 7.0), ([-2.0, -3.0, 1.0], 5.0), ([1.0, 2.0], 0.0), ([3.0, -1.0, 2.0, -5.0], 5.0)],
)
def test_max_drawdown(pnl: List[float], expected: float) -> None:
    assert max_drawdown(np.array(pnl)) == expected


@pytest.mark.parametrize("target, quarters", DST_DAYS.items())
def test_daily_table_adds_up_to_the_run(target: str, quarters: int) -> None:
    first, last = day(target, -2), day(target, 2)
    market = rule_run(first, last)
    result = settle(market["prices"], market["dispatch"], BatteryBESS(), replace(CONFIG, vom_usd_per_mwh=3.0))
    daily = daily_table(result.ledger, BatteryBESS())
    assert daily["n_intervals"].tolist() == [96, 96, quarters, 96, 96]
    assert [stamp.date() for stamp in daily["date"]] == [first + k * ONE_DAY for k in range(5)]
    for column in ("ingreso_usd", "vom_usd", "desgaste_usd"):
        assert daily[column].sum() == pytest.approx(getattr(result, column), abs=1e-6)
    np.testing.assert_allclose(daily["pnl_daily_gross_usd"], daily["ingreso_usd"] - daily["vom_usd"], atol=1e-9)
    np.testing.assert_allclose(
        daily["pnl_daily_net_usd"], daily["pnl_daily_gross_usd"] - daily["desgaste_usd"], atol=1e-9
    )
    assert daily["pnl_daily_net_usd"].sum() == pytest.approx(result.neto_usd, abs=1e-6)
    assert daily["efc_approx"].sum() == pytest.approx(result.rainflow.equivalent_full_cycles, abs=1e-9)
    assert (daily["soc_start_mwh"].iloc[1:].to_numpy() == daily["soc_end_mwh"].iloc[:-1].to_numpy()).all()

    summary = summarize(result, daily, BatteryBESS())
    error = np.abs(result.ledger["forecast_usd_mwh"] - result.ledger[CMG_COLUMN])
    assert daily["abs_error_sum"].sum() / daily["n_intervals"].sum() == pytest.approx(summary["mae"], rel=1e-12)
    assert daily["abs_error_sum"].sum() / daily["abs_price_sum"].sum() == pytest.approx(summary["wape"], rel=1e-12)
    assert (daily["sq_error_sum"].sum() / len(error)) ** 0.5 == pytest.approx(summary["rmse"], rel=1e-12)


def test_summary_of_a_hand_made_run() -> None:
    """2 días a precio 100: el primero carga 7.6 MWh netos y el segundo los devuelve."""
    prices = local_market(day("2026-06-10"), day("2026-06-11"), "1h").assign(**{CMG_COLUMN: 100.0})
    soc = np.concatenate((np.linspace(20.0, 27.6, 25), np.linspace(27.6, 20.0, 25)[1:]))
    result = settle(prices, dispatch_from_soc(prices, soc), BatteryBESS(), CONFIG)
    summary = summarize(result, daily_table(result.ledger, BatteryBESS()), BatteryBESS())
    wear = 100_000.0 * 40.0 * phi(0.19)
    gross = 100.0 * (7.6 * 0.95 - 8.0)
    assert summary["ingreso_usd"] == pytest.approx(gross)
    assert summary["desgaste_usd"] == pytest.approx(wear)
    assert summary["neto_usd"] == pytest.approx(gross - wear)
    assert summary["neto_usd_mw_yr"] == pytest.approx((gross - wear) / 10.0 * 8760.0 / 48.0)
    assert summary["efc"] == pytest.approx(0.19)
    assert summary["wear_per_efc"] == pytest.approx(wear / 0.19)
    assert summary["max_drawdown_usd_gross"] == pytest.approx(800.0)
    assert summary["max_drawdown_usd_net"] == pytest.approx(800.0 + wear / 2.0)
    assert summary["pct_days_negative_net"] == 50.0
    assert (summary["mae"], summary["rmse"], summary["wape"]) == (50.0, 50.0, 0.5)
    assert (summary["n_days"], summary["n_intervals"]) == (2, 48)
    assert soc_path(result.ledger).size == 49


def test_an_idle_run_has_no_undefined_ratios() -> None:
    prices = local_market(day("2026-06-10"), day("2026-06-10"), "1h").assign(**{CMG_COLUMN: 0.0})
    result = settle(prices, dispatch_from_soc(prices, np.full(25, 20.0), 0.0), BatteryBESS(), CONFIG)
    summary = summarize(result, daily_table(result.ledger, BatteryBESS()), BatteryBESS())
    assert summary["wear_per_efc"] is None and summary["wape"] is None
    assert summary["pct_days_negative_net"] == 0.0 and summary["neto_usd"] == 0.0


def test_comparison_against_the_oracle_and_the_hourly_dispatch() -> None:
    row = {"neto_usd": 30.0, "ingreso_usd": 60.0, "neto_usd_mw_yr": 300.0}
    oracle = {"neto_usd": 120.0, "ingreso_usd": 150.0, "neto_usd_mw_yr": 1200.0}
    assert against_oracle(row, oracle) == {
        "capture_rate_net": 0.25,
        "capture_rate_gross": 0.4,
        "regret_usd_mw_yr": 900.0,
    }
    broke = {"neto_usd": -1.0, "ingreso_usd": 0.0, "neto_usd_mw_yr": -10.0}
    assert against_oracle(row, broke) == {
        "capture_rate_net": None,
        "capture_rate_gross": None,
        "regret_usd_mw_yr": -310.0,
    }
    assert subhourly_premium(row, {"neto_usd": 24.0}) == {
        "subhourly_premium_usd": 6.0,
        "subhourly_premium_pct": 25.0,
    }
    assert subhourly_premium(row, {"neto_usd": -5.0}) == {
        "subhourly_premium_usd": 35.0,
        "subhourly_premium_pct": None,
    }
