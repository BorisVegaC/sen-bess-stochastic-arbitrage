"""Pruebas de la evaluación financiera: unidades, supuestos, doble conteo, impuestos, TIR, anualización y riesgo."""

from __future__ import annotations

import copy
import datetime as dt
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
import pytest
import yaml

from backtest.model_selection import HOLDOUT
from data.schema import local_day_start_utc
from finance import battery_plan, cashflow, profiles, risk
from finance.assumptions import (
    AssumptionError,
    Assumptions,
    Capex,
    CapacityRule,
    Study,
    assumption_rows,
    duration_h,
    injectable_hours,
    load_study,
)
from finance.cashflow import Project, cash_flows, npv, value
from finance.profiles import REGIMES, Operation, Profile, annualize, steady, with_haircut
from physics.battery import BatteryBESS

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "phase5_finance.yaml"
BATTERY = BatteryBESS()
ONE_DAY = dt.timedelta(days=1)


@pytest.fixture(scope="module")
def study() -> Study:
    return load_study(CONFIG, BATTERY)


def operation(gross: Any = 80_000.0, life: Any = 0.05, charged: Any = 900.0) -> Operation:
    return Operation(*(np.atleast_1d(np.asarray(item, dtype=float)) for item in (gross, life, charged)))


def project(study: Study, paid: float = 4.0, plan: Assumptions | None = None, **fields: Any) -> Project:
    return Project(operation(**fields), paid, plan or study.base, study.capacity, BATTERY)


def daily_table(span: tuple, per_hour: float = 1.0, **columns: float) -> pd.DataFrame:
    """Serie diaria con un ingreso constante por hora; respeta los días de 23 y 25 horas."""
    dates = pd.date_range(*span, freq="D")
    starts = pd.DatetimeIndex([local_day_start_utc(day.date()) for day in (*dates, dates[-1] + ONE_DAY)])
    hours = np.asarray(np.diff(starts) / np.timedelta64(1, "h"))
    table = pd.DataFrame({"n_intervals": (4 * hours).astype(int), "pnl_daily_gross_usd": per_hour * hours,
                          "desgaste_usd": 0.25 * per_hour * hours, "energy_charged_mwh": 0.5 * hours,
                          "energy_discharged_mwh": 0.4 * hours, "efc_approx": 0.01 * hours}, index=dates)
    table["pnl_daily_net_usd"] = table["pnl_daily_gross_usd"] - table["desgaste_usd"]
    return table.assign(**columns)


# ---------------------------------------------------------------------------
# Unidades y supuestos
# ---------------------------------------------------------------------------
def test_every_conversion_uses_the_simulated_duration(study: Study) -> None:
    assert duration_h(BATTERY) == BATTERY.capacity_mwh / BATTERY.power_max_mw == 4.0
    for capex in study.capex.values():
        assert capex.usd_per_kw(BATTERY) == pytest.approx(capex.power_usd_kw + 4.0 * capex.energy_usd_kwh)
        assert capex.usd_per_kwh(BATTERY) * 4.0 == pytest.approx(capex.usd_per_kw(BATTERY))
    big = project(study)._replace(power_mw=50.0)
    assert big.energy_kwh == 200_000.0 and big.investment_usd == pytest.approx(722.0 * 50_000.0)
    scaled = study.base.capex.scaled_to(100.0, BATTERY)
    assert scaled.usd_per_kwh(BATTERY) == pytest.approx(100.0)
    assert scaled.power_usd_kw / scaled.energy_usd_kwh == pytest.approx(296.0 / 106.5)


def test_an_investment_for_another_duration_is_rejected() -> None:
    """Un CAPEX de 4 h con una batería de 2 h no debe dar un resultado, sino un error."""
    with pytest.raises(AssumptionError, match="mezclar duraciones"):
        load_study(CONFIG, BatteryBESS(capacity_mwh=20.0))


def test_recognised_hours_are_those_that_reach_the_grid(study: Study) -> None:
    """El DS 70 cuenta lo que se puede inyectar: 34 MWh útiles por 0,95 son 3,23 h, no las 4 h nominales."""
    assert injectable_hours(BATTERY) == pytest.approx(34.0 * 0.95 / 10.0)
    rule = study.capacity
    assert rule.recognition([0.99, 1.0, 2.5, 4.0, 9.0]).tolist() == pytest.approx([0.0, 0.36, 0.75, 0.98, 1.0])
    assert float(rule.recognition(3.23)) == pytest.approx(0.85 + 0.23 * 0.13)
    expected = 8410.23 / 1000.0 * (0.85 + 0.23 * 0.13) * 0.95 * 0.5487
    assert rule.payment("P.MONTT", BATTERY) == pytest.approx(expected)


def test_the_transitional_regime_ends_in_mid_2034(study: Study) -> None:
    rule = replace(study.capacity, later_factor=0.5)
    share = dt.date(2034, 6, 30).timetuple().tm_yday / 365
    assert rule.in_force(np.array([2033, 2034, 2035])).tolist() == pytest.approx([1.0, share + (1 - share) * 0.5, 0.5])


def edited(tmp_path: Path, change: Callable[[Dict[str, Any]], object]) -> Path:
    content = copy.deepcopy(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
    change(content)
    path = tmp_path / "supuestos.yaml"
    path.write_text(yaml.safe_dump(content, allow_unicode=True), encoding="utf-8")  # reordena las claves
    return path


@pytest.mark.parametrize("change, message", [
    (lambda c: c["proyecto"]["wacc_real"].pop("fuente"), "faltan"),
    (lambda c: c["proyecto"]["wacc_real"].update(estado="seguro"), "estado"),
    (lambda c: c["proyecto"]["wacc_real"].update(valor=0.3), "fuera de su rango"),
    (lambda c: c["proyecto"]["wacc_real"].update(nota="x"), "desconocidos"),
    (lambda c: c["proyecto"].pop("vida_anios"), "Falta proyecto.vida_anios"),
    (lambda c: c.pop("impuestos"), "Falta la sección"),
    (lambda c: c["capex"]["casos"]["bajo"].update(energia_usd_kwh=500.0), "más barato"),
    (lambda c: c["caso_central"].update(regimen="2026S2"), "extrapolaría"),
    (lambda c: c["caso_central"].update(capex="otro"), "caso_central.capex"),
    (lambda c: c["potencia"]["reconocimiento"].update(valor={1: 0.5, 2: 0.4}), "crecer"),
    (lambda c: c["impuestos"]["primera_categoria"].update(valor={2030: 0.2}), "tax_rates"),
    (lambda c: c["bateria"]["esquema"].update(valor="otro"), "scheme"),
    (lambda c: c["bateria"]["soh_min"].update(valor=1.0, rango=[1.0, 0.7]), "soh_min"),
])
def test_incomplete_or_contradictory_assumptions_are_rejected(
    tmp_path: Path, change: Callable[[Dict[str, Any]], object], message: str
) -> None:
    with pytest.raises(AssumptionError, match=message):
        load_study(edited(tmp_path, change), BATTERY)


def test_every_range_reaches_the_tornado_and_every_figure_has_a_source(study: Study) -> None:
    assert set(study.ranges) == set(risk.FACTORS) | {"telemetria.haircut"}
    rows = {row["parametro"]: row for row in assumption_rows(study)}
    assert all(row["estado"] and row["fuente"] for row in rows.values())
    for name in ("potencia.precio_nudo_clp_kw_mes", "potencia.reconocimiento", "impuestos.primera_categoria",
                 "red.cargo_retiro_usd_mwh", "potencia.ajuste_demanda"):
        assert rows[name]["estado"] == "verificado" and "http" in rows[name]["fuente"]


def test_tax_rate_follows_the_calendar(study: Study) -> None:
    plan = replace(study.base, first_year=2027, years=4)
    assert plan.tax_rate().tolist() == [0.255, 0.24, 0.23, 0.23]
    assert plan.with_flat_tax(0.2).tax_rate().tolist() == [0.2] * 4


# ---------------------------------------------------------------------------
# Batería
# ---------------------------------------------------------------------------
def test_full_replacement_happens_when_the_battery_crosses_the_limit(study: Study) -> None:
    """8 % anual con límite en 80 %: cruza a los 2,5 y a los 5 años; la nueva se gasta lo que resta de cada año."""
    plan = replace(study.base, years=6, scheme="bullet", soh_min=0.8, soh_loss_per_life=0.2, calendar_loss=0.0,
                   final_years_without_replacement=0)
    state = battery_plan.plan_battery(np.full(6, 0.4), plan)
    assert state.bought.tolist() == [0, 0, 1, 0, 1, 0] and state.remaining == pytest.approx(0.6)
    # año 3: medio año de 0,84 a 0,80 y medio año de 1,00 a 0,96
    assert state.usable.tolist() == pytest.approx([0.96, 0.88, 0.90, 0.92, 0.84, 0.96])
    late = battery_plan.plan_battery(np.full(6, 0.4), replace(plan, final_years_without_replacement=2))
    assert late.bought.tolist() == [0, 0, 1, 0, 0, 0] and late.remaining == 0.0
    assert late.usable[-1] == pytest.approx(0.76), "sin reemplazo al final, sigue perdiendo capacidad"


def test_modular_additions_restore_the_capacity_and_age_on_their_own(study: Study) -> None:
    plan = replace(study.base, years=5, scheme="modular", soh_loss_per_life=1.0, calendar_loss=0.0,
                   augmentation_years=2, module_end_soh=0.6, final_years_without_replacement=1)
    state = battery_plan.plan_battery(np.full(5, 0.1), plan)
    # al año 2 faltan 0,2; al año 4 la primera camada llega a 0,6 y se retira, y la segunda vale 0,2 x 0,8
    assert state.bought.tolist() == pytest.approx([0, 0.2, 0, 1.0 - 0.16, 0])
    assert state.usable.tolist() == pytest.approx([0.95, 0.85, 0.94, 0.82, 0.948])
    left = 0.84 * (0.9 - 0.6) / 0.4 + 0.2 * (0.7 - 0.6) / 0.4
    assert float(state.remaining) == pytest.approx(left)
    with pytest.raises(ValueError, match="cada uno de los 5 años"):
        battery_plan.plan_battery(np.full(3, 0.1), plan)


def test_replacement_price_declines_every_year(study: Study) -> None:
    prices = battery_plan.replacement_costs(replace(study.base, replacement_usd_kwh=100.0, replacement_decline=0.1))
    assert prices[:3].tolist() == pytest.approx([90.0, 81.0, 72.9])


# ---------------------------------------------------------------------------
# Doble conteo
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rrep", [100_000.0, 300_000.0])
@pytest.mark.parametrize("seed", range(4))
def test_cash_flow_equals_accrued_net_when_there_is_nothing_else(study: Study, rrep: float, seed: int) -> None:
    """Tasa cero, sin impuestos ni calendario: bruto menos baterías compradas = años x (bruto - desgaste).

    Con vida consumida distinta cada año y hasta varias reposiciones.
    """
    rng = np.random.default_rng(seed)
    plan = cashflow.accounting_case(study.base, rrep)
    gross, life = rng.uniform(1e4, 1e5, plan.years), rng.uniform(0.02, 0.45, plan.years)
    flows = cash_flows(project(study, 0.0, plan, gross=gross, life=life))
    wear = life * rrep * BATTERY.capacity_mwh / BATTERY.power_max_mw  # USD/MW-año, como en las fases anteriores
    assert npv(flows.free, 0.0) == pytest.approx(((gross - wear) * BATTERY.power_max_mw).sum(), rel=1e-12)
    assert flows.bought.sum() >= 1.0 and flows.tax.sum() == 0.0


def test_accrued_wear_never_enters_the_cash_flow(study: Study) -> None:
    """Cambiar cuánto vale el desgaste, sin cambiar la vida que consume, no mueve ningún flujo."""
    cheap = Profile(90_000.0, 10_000.0, 0.05, 200.0, 900.0, 800.0, 517, 12407.0)
    dear = cheap._replace(wear_usd_mw_yr=99_000.0)
    a, b = (cash_flows(Project(steady(each), 3.0, study.base, study.capacity, BATTERY)) for each in (cheap, dear))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not any("wear" in name or "desgaste" in name for name in (*Operation._fields, *a._fields))


# ---------------------------------------------------------------------------
# Flujos e impuestos
# ---------------------------------------------------------------------------
def test_depreciation_starts_the_year_after_and_closes_the_book() -> None:
    outlays = np.array([100.0, 0.0, 40.0, 0.0, 0.0, 0.0])
    assert cashflow.depreciate(outlays, 4).tolist() == pytest.approx([25.0, 25.0, 35.0, 35.0, 20.0])
    assert cashflow.depreciate(outlays, 2).tolist() == pytest.approx([50.0, 50.0, 20.0, 20.0, 0.0])
    assert cashflow.depreciate(outlays, 10).sum() == pytest.approx(140.0), "todo se rebaja, aunque la vida sea mayor"


def test_losses_are_carried_forward_without_limit() -> None:
    result, rate = np.array([-50.0, 30.0, 40.0, -10.0, 25.0]), np.full(5, 0.2)
    assert cashflow.tax_paid(result, rate, True).tolist() == pytest.approx([0.0, 0.0, 4.0, 0.0, 3.0])
    assert cashflow.tax_paid(result, rate, False).tolist() == pytest.approx([0.0, 6.0, 8.0, 0.0, 5.0])


def test_the_depreciation_shield_is_worth_its_present_value(study: Study) -> None:
    """Con utilidades de sobra, depreciar vale exactamente la tasa por el valor presente de la depreciación."""
    plan = replace(study.base, residual_realization=0.0).with_flat_tax(0.25)
    rich = project(study, 30.0, plan)
    flows = cash_flows(rich)
    assert (flows.ebitda > flows.depreciation).all()
    shield = 0.25 * npv(np.r_[0.0, flows.depreciation], plan.wacc)
    without = np.r_[-rich.investment_usd, flows.ebitda * 0.75 - flows.replacement]
    assert value(rich) == pytest.approx(float(npv(without, plan.wacc) + shield), rel=1e-12)
    faster = float(value(rich._replace(assumptions=replace(plan, depreciation_years=3))))
    assert faster > float(value(rich))


def test_cash_flows_by_hand(study: Study) -> None:
    """Dos años, sin degradación: cada renglón se puede sumar a mano."""
    plan = replace(
        study.base, years=2, wacc=0.1, availability=0.9, capex=Capex(100.0, 50.0), opex_usd_kw_yr=5.0,
        calendar_loss=0.0, soh_loss_per_life=0.0, residual_realization=0.5, power_life_years=4.0,
        withdrawal_charge_usd_mwh=2.0,
        extra_losses=0.1, revenue_erosion=0.2, replacement_usd_kwh=50.0, replacement_decline=0.0, depreciation_years=2,
    ).with_flat_tax(0.25)
    flows = cash_flows(project(study, 3.0, plan, gross=200_000.0, charged=1000.0))
    assert flows.arbitrage.tolist() == pytest.approx([1_620_000.0, 1_296_000.0])
    assert flows.charges.tolist() == pytest.approx([18_000.0] * 2) and flows.opex.tolist() == [50_000.0] * 2
    assert flows.capacity.tolist() == pytest.approx([360_000.0] * 2)
    assert flows.residual.tolist() == pytest.approx([0.0, 0.5 * (2_000_000.0 + 0.5 * 1_000_000.0)])
    taxable = [1_912_000.0 - 1_500_000.0, 1_588_000.0 + 1_250_000.0 - 1_500_000.0]
    assert flows.tax.tolist() == pytest.approx([0.25 * item for item in taxable])
    assert flows.free.tolist() == pytest.approx([
        -3_000_000.0, 1_912_000.0 - 0.25 * taxable[0], 1_588_000.0 + 1_250_000.0 - 0.25 * taxable[1]])


def test_lost_capacity_reduces_both_incomes(study: Study) -> None:
    """La capacidad perdida baja el arbitraje en proporción y las horas que se declaran para la potencia."""
    plan = replace(study.base, years=1, calendar_loss=0.2, soh_loss_per_life=0.0, availability=1.0, soh_min=0.5)
    flows, rule = cash_flows(project(study, 4.0, plan)), study.capacity
    assert flows.usable.tolist() == pytest.approx([0.9]) and flows.arbitrage[0] == pytest.approx(0.9 * 800_000.0)
    ratio = float(rule.recognition(3.23 * 0.9) / rule.recognition(3.23))
    assert flows.capacity[0] == pytest.approx(4.0 * 12 * 10_000.0 * ratio) and ratio < 1.0
    half = cash_flows(project(study, 4.0, replace(plan, revenue_soh_elasticity=0.5)))
    assert half.arbitrage[0] == pytest.approx(0.95 * 800_000.0)


def test_many_paths_at_once_match_one_by_one(study: Study) -> None:
    rng = np.random.default_rng(5)
    gross, life = rng.uniform(2e4, 2e5, (6, 15)), rng.uniform(0.02, 0.3, (6, 15))
    charged = np.full((6, 15), 900.0)
    for scheme in ("bullet", "modular"):
        plan = replace(study.base, scheme=scheme)  # type: ignore[arg-type]
        together = value(project(study, 4.0, plan, gross=gross, life=life, charged=charged))
        apart = [float(value(project(study, 4.0, plan, gross=gross[n], life=life[n], charged=charged[n])))
                 for n in range(6)]
        assert together.tolist() == pytest.approx(apart, rel=1e-12)


# ---------------------------------------------------------------------------
# Métricas y equilibrio
# ---------------------------------------------------------------------------
def test_npv_by_hand_leaves_year_zero_undiscounted() -> None:
    assert float(npv(np.array([-50.0, 110.0, 121.0]), 0.1)) == pytest.approx(-50.0 + 100.0 + 100.0)
    assert npv(np.array([[-50.0, 110.0], [7.0, 0.0]]), 0.1).tolist() == pytest.approx([50.0, 7.0])


def test_irr_is_the_rate_that_cancels_the_npv(study: Study) -> None:
    assert cashflow.irr(np.array([-100.0, 110.0])) == pytest.approx(0.10, abs=1e-10)
    free = cash_flows(project(study, 6.0)).free
    rate = cashflow.irr(free)
    assert 0.0 < rate < 1.0 and abs(float(npv(free, rate))) < 1e-3
    assert np.isnan(cashflow.irr(np.array([-100.0, -5.0]))), "nunca se recupera"
    assert np.isnan(cashflow.irr(np.array([-100.0, 230.0, -132.0]))), "10 % y 20 %: dos tasas, ninguna sirve"


def test_payback_waits_for_the_last_negative_balance() -> None:
    assert cashflow.discounted_payback(np.array([-100.0, 50.0, 100.0]), 0.0) == pytest.approx(1.5)
    assert cashflow.discounted_payback(np.array([-100.0, 150.0, -80.0, 60.0]), 0.0) == pytest.approx(2.5)
    assert cashflow.discounted_payback(np.array([-100.0, 121.0]), 0.1) == pytest.approx(100 / 110)
    assert np.isnan(cashflow.discounted_payback(np.array([-100.0, 99.0]), 0.0))


@pytest.mark.parametrize("scheme", ["bullet", "modular"])
def test_breakevens_cancel_the_npv(study: Study, scheme: str) -> None:
    case = project(study, 4.0, replace(study.base, scheme=scheme))  # type: ignore[arg-type]
    capex = cashflow.breakeven_capex(case)
    changed = replace(case.assumptions, capex=case.assumptions.capex.scaled_to(capex, BATTERY))
    assert abs(float(value(case._replace(assumptions=changed)))) < 1.0
    paid = cashflow.breakeven_capacity(case)
    assert abs(float(value(case._replace(capacity_usd_kw_month=paid)))) < 1.0
    better = case._replace(operation=operation(gross=120_000.0))
    cost = cashflow.affordable_cost(better, value(case))
    assert cost > 0.0
    assert float(value(better._replace(extra_cost_usd_yr=cost))) == pytest.approx(float(value(case)), abs=1.0)
    assert cashflow.affordable_cost(case, value(better)) == 0.0
    assert cashflow.breakeven_capacity(case._replace(operation=operation(gross=1e6))) == 0.0
    assert np.isnan(cashflow.breakeven_capex(case._replace(operation=operation(gross=0.0), capacity_usd_kw_month=0.0)))


@pytest.mark.parametrize("scheme", ["bullet", "modular"])
def test_value_moves_the_right_way(study: Study, scheme: str) -> None:
    plan = replace(study.base, scheme=scheme)  # type: ignore[arg-type]
    base = project(study, 4.0, plan)

    def values(cases: Any) -> np.ndarray:
        return np.array([float(value(case)) for case in cases])

    by_capex = values(base._replace(assumptions=replace(plan, capex=study.capex[name])) for name in study.capex)
    by_payment = values(base._replace(capacity_usd_kw_month=paid) for paid in (0.0, 4.0, 8.0, 16.0))
    by_rate = values(base._replace(assumptions=replace(plan, wacc=rate)) for rate in (0.02, 0.06, 0.08, 0.10))
    by_wear = values(base._replace(assumptions=replace(plan, calendar_loss=loss)) for loss in (0.0, 0.01, 0.02))
    assert (np.diff(by_capex) < 0).all() and (np.diff(by_payment) > 0).all()
    assert (np.diff(by_rate) < 0).all() and (np.diff(by_wear) < 0).all()


# ---------------------------------------------------------------------------
# Anualización
# ---------------------------------------------------------------------------
def test_each_span_is_annualised_with_its_own_hours() -> None:
    """Un ingreso constante por hora debe dar lo mismo en cualquier tramo, con sus días de 23 y 25 horas."""
    daily = daily_table(HOLDOUT, per_hour=20.0)
    for name, span in REGIMES.items():
        own = annualize(daily, span, BATTERY, 100_000.0)
        assert own.gross_usd_mw_yr == pytest.approx(20.0 * 8760.0 / 10.0, rel=1e-12), name
        assert own.net_usd_mw_yr == pytest.approx(0.75 * own.gross_usd_mw_yr)
        assert own.life_per_year == pytest.approx(5.0 * 8760.0 / (100_000.0 * 40.0))
        assert (own.efc_per_year, own.charged_mwh_mw_yr) == pytest.approx((87.6, 438.0))
    spans = {name: annualize(daily, span, BATTERY, 1e5) for name, span in REGIMES.items()}
    assert {name: (own.days, own.hours) for name, own in spans.items()} == {
        "517d": (517, 12407.0), "2025S2+2026S1": (351, 8424.0), "2026S2": (166, 3983.0)}
    assert sum(own.hours for own in profiles.quarterly(daily, HOLDOUT, BATTERY, 1e5).values()) == 12407.0


def test_missing_days_are_never_filled_in() -> None:
    daily = daily_table(HOLDOUT)
    with pytest.raises(ValueError, match="exactamente un registro por día"):
        annualize(daily.drop(daily.index[100]), HOLDOUT, BATTERY, 1e5)
    with pytest.raises(ValueError, match="no las cubre todas"):
        annualize(daily.assign(n_intervals=daily["n_intervals"].where(daily.index != daily.index[7], 95)), HOLDOUT,
                  BATTERY, 1e5)
    with pytest.raises(ValueError, match="exactamente un registro por día"):
        annualize(daily, (HOLDOUT[0], HOLDOUT[1] + ONE_DAY), BATTERY, 1e5)


def test_haircut_goes_from_the_backtest_to_the_day_ahead() -> None:
    base = Profile(40.0, 10.0, 0.04, 190.0, 800.0, 700.0, 517, 12407.0)
    better = Profile(100.0, 22.0, 0.06, 220.0, 900.0, 820.0, 517, 12407.0)
    assert with_haircut(base, better, 0.0) == better and with_haircut(base, better, 1.0) == base
    half = with_haircut(base, better, 0.5)
    assert (half.gross_usd_mw_yr, half.life_per_year, half.efc_per_year) == pytest.approx((70.0, 0.05, 205.0))
    with pytest.raises(ValueError, match="haircut"):
        with_haircut(base, better, 1.2)
    with pytest.raises(ValueError, match="mismo tramo"):
        with_haircut(base, better._replace(days=351), 0.5)


# ---------------------------------------------------------------------------
# Riesgo
# ---------------------------------------------------------------------------
def test_simulated_years_only_contain_observed_quarters() -> None:
    simple, double = (risk.draw_quarters(7, 4000, 15, 6, name) for name in risk.SAMPLINGS)
    assert simple.shape == double.shape == (4000, 15, 4)
    assert set(np.unique(simple)) == set(np.unique(double)) == set(range(6))
    assert np.array_equal(simple, risk.draw_quarters(7, 4000, 15, 6, "simple"))
    level = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 12.0])
    means = [level[picks].mean(axis=(1, 2)) for picks in (simple, double)]
    assert means[0].mean() == pytest.approx(4.5, abs=0.05) and means[1].mean() == pytest.approx(4.5, abs=0.1)
    # desviación teórica: s / raíz(60) y s x raíz(1/60 + 1/6 x 59/60)
    spread = level.std()
    assert means[0].std() == pytest.approx(spread / 60**0.5, rel=0.05)
    assert means[1].std() == pytest.approx(spread * (1 / 60 + 59 / 360) ** 0.5, rel=0.05)
    with pytest.raises(ValueError, match="sampling"):
        risk.draw_quarters(7, 10, 15, 6, "otro")


def test_a_simulated_year_averages_its_four_quarters() -> None:
    quarters = {name: Profile(100.0 * n, 1.0, 0.01 * n, 1.0, 10.0 * n, 1.0, 90, 2160.0)
                for n, name in enumerate(("a", "b", "c"), 1)}
    own = profiles.sampled(quarters, np.array([[[0, 0, 1, 2], [2, 2, 2, 2]]]))
    assert own.gross_usd_mw_yr.tolist() == [[175.0, 300.0]]
    assert own.life_per_year[0].tolist() == pytest.approx([0.0175, 0.03])


def test_distribution_summary() -> None:
    summary = risk.distribution(np.arange(-20.0, 81.0))
    assert (summary["p10"], summary["p50"], summary["p90"]) == (-10.0, 30.0, 70.0)
    assert summary["prob_vpn_positivo"] == pytest.approx(80 / 101)


def test_tornado_factors_change_only_what_they_name(study: Study) -> None:
    case = project(study, 4.0)
    for name, factor in risk.FACTORS.items():
        low, high = study.ranges[name]
        changed = [factor.change(case, end) for end in (low, high)]
        assert float(value(changed[0])) != float(value(changed[1])), name
        assert all(each.operation is case.operation for each in changed) and factor.label(case, low)
    halved = risk.FACTORS["potencia.ajuste_demanda"].change(case, study.capacity.demand_adjustment / 2)
    assert halved.capacity_usd_kw_month == pytest.approx(2.0)
    later = risk.FACTORS["potencia.factor_despues_del_regimen"].change(case, 0.5)
    assert later.capacity_usd_kw_month == 4.0 and cash_flows(later).capacity[-1] < cash_flows(case).capacity[-1]
    assert risk.FACTORS["proyecto.wacc_real"].label(case, 0.06) == "6 %"
    assert risk.FACTORS["potencia.ajuste_demanda"].label(case, study.capacity.demand_adjustment) == "4,0 USD/kW-mes"


def test_swings_are_ranked_by_their_effect(study: Study) -> None:
    case = project(study, 4.0)
    small, large = (risk.swing(str(step), {
        "a": case._replace(capacity_usd_kw_month=4.0 - step), "b": case._replace(capacity_usd_kw_month=4.0 + step),
    }) for step in (0.5, 2.0))
    assert small.low < small.high and [item.factor for item in risk.ranked([small, large])] == ["2.0", "0.5"]


def test_liquidity_looks_at_cash_in_order() -> None:
    dates = pd.date_range("2026-03-25", periods=10, freq="D")  # 7 días del primer trimestre y 3 del segundo
    gross = np.array([50.0, 0.0, 0.0, 0.0, 90.0, 0.0, 10.0, 0.0, 40.0, 0.0])
    daily = pd.DataFrame({"pnl_daily_gross_usd": gross, "pnl_daily_net_usd": gross - 30.0}, index=dates)
    out = risk.liquidity(daily, fixed_usd_day=20.0, power_mw=10.0)
    assert out["racha_negativa_dias"] == 3 and out["capital_de_trabajo_usd"] == pytest.approx(60.0)
    assert out["dias_caja_negativa_pct"] == 70.0 and out["cvar90_neto_usd_mw_dia"] == pytest.approx(-3.0)
    assert out["peor_trimestre"] == "2026Q2" and out["peor_trimestre_usd_anual"] == pytest.approx(-20.0 / 3 * 365)
    assert risk.longest_run(np.array([], dtype=bool)) == 0


def test_a_battery_too_short_for_the_rule_is_never_paid(study: Study) -> None:
    tiny = BatteryBESS(capacity_mwh=10.0)
    rule: CapacityRule = study.capacity
    assert rule.payment("CRUCERO", tiny) == 0.0
    flows = cash_flows(Project(operation(), 4.0, study.base, rule, tiny))
    assert (flows.capacity == 0.0).all()
