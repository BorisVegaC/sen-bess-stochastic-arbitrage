"""Pruebas unitarias del modelo físico ``BatteryBESS``."""

from __future__ import annotations

import math
import random

import pytest

from physics.battery import BatteryBESS, BatteryConstraintError

# Valores por defecto: 10 MW, 40 MWh, eta 0.95/0.95, SoC en [4, 38] MWh.


@pytest.fixture
def bess() -> BatteryBESS:
    """BESS por defecto con SoC inicial de 20 MWh (50%) y 4 USD/MWh."""
    return BatteryBESS(degradation_cost_usd_per_mwh=4.0)


# ---------------------------------------------------------------------------
# Parámetros por defecto y validación del constructor
# ---------------------------------------------------------------------------
def test_default_parameters(bess: BatteryBESS) -> None:
    assert bess.power_max_mw == 10.0
    assert bess.capacity_mwh == 40.0
    assert bess.eta_charge == 0.95
    assert bess.eta_discharge == 0.95
    assert bess.soc_min_mwh == pytest.approx(4.0)
    assert bess.soc_max_mwh == pytest.approx(38.0)
    assert bess.usable_capacity_mwh == pytest.approx(34.0)
    assert bess.soc_mwh == pytest.approx(20.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"power_max_mw": 0.0},
        {"capacity_mwh": -1.0},
        {"eta_charge": 0.0},
        {"eta_discharge": 1.2},
        {"soc_min_frac": 0.95, "soc_max_frac": 0.10},
        {"soc_max_frac": 1.1},
        {"degradation_cost_usd_per_mwh": -1.0},
        {"initial_soc_frac": 0.99},
    ],
)
def test_constructor_rejects_invalid_parameters(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        BatteryBESS(**kwargs)


# ---------------------------------------------------------------------------
# Conservación de energía y SoC exacto
# ---------------------------------------------------------------------------
def test_charge_exact_next_soc(bess: BatteryBESS) -> None:
    res = bess.step(charge_mw=10.0, dt_h=1.0)
    assert res.soc_prev_mwh == pytest.approx(20.0)
    assert res.soc_next_mwh == pytest.approx(20.0 + 0.95 * 10.0)  # 29.5
    assert bess.soc_mwh == pytest.approx(29.5)
    assert not res.clipped


def test_discharge_exact_next_soc(bess: BatteryBESS) -> None:
    res = bess.step(discharge_mw=9.5, dt_h=1.0)
    assert res.soc_next_mwh == pytest.approx(20.0 - 9.5 / 0.95)  # 10.0
    assert res.energy_discharged_dc_mwh == pytest.approx(10.0)
    assert res.energy_discharged_ac_mwh == pytest.approx(9.5)


def test_idle_keeps_soc(bess: BatteryBESS) -> None:
    res = bess.step(dt_h=1.0)
    assert res.soc_next_mwh == pytest.approx(20.0)
    assert res.degradation_cost_usd == 0.0


def test_subhourly_step(bess: BatteryBESS) -> None:
    res = bess.step(charge_mw=8.0, dt_h=0.25)
    assert res.soc_next_mwh == pytest.approx(20.0 + 0.95 * 8.0 * 0.25)


def test_energy_balance_with_losses(bess: BatteryBESS) -> None:
    """Energía AC in - AC out = ΔSoC + pérdidas de conversión."""
    bess.step(charge_mw=10.0, dt_h=1.0)
    bess.step(discharge_mw=6.0, dt_h=1.0)
    bess.step(charge_mw=4.0, dt_h=0.5)
    bess.step(discharge_mw=3.0, dt_h=2.0)

    delta_soc = bess.soc_mwh - 20.0
    ac_in, ac_out = bess.energy_charged_ac_mwh, bess.energy_discharged_ac_mwh
    loss_charge = (1.0 - bess.eta_charge) * ac_in
    loss_discharge = (1.0 / bess.eta_discharge - 1.0) * ac_out
    assert delta_soc == pytest.approx(ac_in - ac_out - loss_charge - loss_discharge)
    assert delta_soc == pytest.approx(
        bess.eta_charge * ac_in - bess.energy_discharged_dc_mwh
    )


def test_round_trip_efficiency(bess: BatteryBESS) -> None:
    """Cargar 1 MWh AC y descargar todo lo almacenado devuelve eta_c*eta_d."""
    bess.reset(soc_mwh=10.0)
    bess.step(charge_mw=1.0, dt_h=1.0)
    stored = bess.soc_mwh - 10.0
    assert stored == pytest.approx(0.95)
    bess.step(discharge_mw=stored * bess.eta_discharge, dt_h=1.0)
    assert bess.soc_mwh == pytest.approx(10.0)
    assert bess.energy_discharged_ac_mwh == pytest.approx(bess.round_trip_efficiency)


# ---------------------------------------------------------------------------
# Rechazo estricto de violaciones (el estado no debe cambiar)
# ---------------------------------------------------------------------------
def _assert_state_untouched(b: BatteryBESS, soc: float) -> None:
    assert b.soc_mwh == pytest.approx(soc)
    assert b.cumulative_degradation_cost_usd == 0.0
    assert b.energy_charged_ac_mwh == 0.0
    assert b.energy_discharged_ac_mwh == 0.0


def test_strict_rejects_charge_above_power_max(bess: BatteryBESS) -> None:
    with pytest.raises(BatteryConstraintError, match="potencia máxima"):
        bess.step(charge_mw=10.5)
    _assert_state_untouched(bess, 20.0)


def test_strict_rejects_discharge_above_power_max(bess: BatteryBESS) -> None:
    with pytest.raises(BatteryConstraintError, match="potencia máxima"):
        bess.step(discharge_mw=10.5)
    _assert_state_untouched(bess, 20.0)


def test_strict_rejects_exceeding_soc_max() -> None:
    b = BatteryBESS(initial_soc_frac=35.0 / 40.0)  # 35 MWh, holgura 3 MWh
    with pytest.raises(BatteryConstraintError, match="excede el máximo"):
        b.step(charge_mw=5.0)  # +4.75 MWh -> 39.75 > 38
    _assert_state_untouched(b, 35.0)


def test_strict_rejects_discharging_below_soc_min() -> None:
    b = BatteryBESS(initial_soc_frac=6.0 / 40.0)  # 6 MWh, disponible 2 MWh
    with pytest.raises(BatteryConstraintError, match="bajo el mínimo"):
        b.step(discharge_mw=5.0)  # -5.263 MWh -> 0.74 < 4
    _assert_state_untouched(b, 6.0)


def test_strict_accepts_exact_soc_boundaries() -> None:
    b = BatteryBESS(initial_soc_frac=35.0 / 40.0)
    b.step(charge_mw=3.0 / 0.95)  # llega exactamente a 38 MWh
    assert b.soc_mwh == pytest.approx(b.soc_max_mwh)
    b.reset(soc_mwh=6.0)
    b.step(discharge_mw=1.9)  # llega exactamente a 4 MWh
    assert b.soc_mwh == pytest.approx(b.soc_min_mwh)


def test_rejects_simultaneous_charge_and_discharge(bess: BatteryBESS) -> None:
    for mode in ("strict", "clip"):
        with pytest.raises(BatteryConstraintError, match="simultáneas"):
            bess.step(charge_mw=1.0, discharge_mw=1.0, mode=mode)  # type: ignore[arg-type]
    _assert_state_untouched(bess, 20.0)


def test_rejects_negative_power_and_bad_dt(bess: BatteryBESS) -> None:
    with pytest.raises(BatteryConstraintError):
        bess.step(charge_mw=-1.0)
    with pytest.raises(BatteryConstraintError):
        bess.step(discharge_mw=-1.0, mode="clip")
    with pytest.raises(BatteryConstraintError):
        bess.step(charge_mw=1.0, dt_h=0.0)
    _assert_state_untouched(bess, 20.0)


def test_invalid_mode_raises(bess: BatteryBESS) -> None:
    with pytest.raises(ValueError):
        bess.step(charge_mw=1.0, mode="loose")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Acotamiento (modo clip)
# ---------------------------------------------------------------------------
def test_clip_power_to_max(bess: BatteryBESS) -> None:
    res = bess.step(charge_mw=25.0, mode="clip")
    assert res.clipped
    assert res.charge_mw == pytest.approx(10.0)
    assert res.requested_charge_mw == 25.0
    assert res.soc_next_mwh == pytest.approx(29.5)


def test_clip_charge_to_soc_max() -> None:
    b = BatteryBESS(initial_soc_frac=35.0 / 40.0)
    res = b.step(charge_mw=10.0, mode="clip")
    assert res.clipped
    assert res.charge_mw == pytest.approx(3.0 / 0.95)
    assert res.soc_next_mwh == pytest.approx(b.soc_max_mwh)
    assert b.soc_mwh <= b.soc_max_mwh


def test_clip_discharge_to_soc_min() -> None:
    b = BatteryBESS(initial_soc_frac=6.0 / 40.0, degradation_cost_usd_per_mwh=4.0)
    res = b.step(discharge_mw=10.0, mode="clip")
    assert res.clipped
    assert res.discharge_mw == pytest.approx(1.9)
    assert res.soc_next_mwh == pytest.approx(b.soc_min_mwh)
    assert res.degradation_cost_usd == pytest.approx(1.9 * 4.0)


def test_clip_discharge_at_soc_min_is_zero() -> None:
    b = BatteryBESS(initial_soc_frac=0.10)
    res = b.step(discharge_mw=5.0, mode="clip")
    assert res.discharge_mw == 0.0
    assert res.degradation_cost_usd == 0.0
    assert b.soc_mwh == pytest.approx(b.soc_min_mwh)


def test_max_power_helpers(bess: BatteryBESS) -> None:
    assert bess.max_charge_power() == pytest.approx(10.0)
    assert bess.max_discharge_power() == pytest.approx(10.0)
    b = BatteryBESS(initial_soc_frac=35.0 / 40.0)
    assert b.max_charge_power() == pytest.approx(3.0 / 0.95)


def test_soc_never_leaves_bounds_under_random_clipped_actions() -> None:
    rng = random.Random(7)
    b = BatteryBESS()
    for _ in range(2000):
        if rng.random() < 0.5:
            b.step(charge_mw=rng.uniform(0, 15), dt_h=rng.choice([0.25, 0.5, 1.0]), mode="clip")
        else:
            b.step(discharge_mw=rng.uniform(0, 15), dt_h=rng.choice([0.25, 0.5, 1.0]), mode="clip")
        assert b.soc_min_mwh - 1e-9 <= b.soc_mwh <= b.soc_max_mwh + 1e-9


# ---------------------------------------------------------------------------
# check_constraints / is_feasible
# ---------------------------------------------------------------------------
def test_check_constraints_reports_without_mutating(bess: BatteryBESS) -> None:
    assert bess.check_constraints(5.0, 0.0) == []
    assert bess.is_feasible(0.0, 5.0)
    assert not bess.is_feasible(11.0, 0.0)
    assert not bess.is_feasible(1.0, 1.0)
    assert not bess.is_feasible(0.0, 10.0, soc_mwh=5.0)
    assert bess.soc_mwh == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# Degradación y ciclos equivalentes
# ---------------------------------------------------------------------------
def test_cumulative_degradation_cost(bess: BatteryBESS) -> None:
    r1 = bess.step(discharge_mw=5.0, dt_h=1.0)  # 5 MWh AC
    bess.step(charge_mw=10.0, dt_h=1.0)  # carga: sin costo
    r3 = bess.step(discharge_mw=3.0, dt_h=0.5)  # 1.5 MWh AC
    assert r1.degradation_cost_usd == pytest.approx(5.0 * 4.0)
    assert r3.degradation_cost_usd == pytest.approx(1.5 * 4.0)
    assert bess.energy_discharged_ac_mwh == pytest.approx(6.5)
    assert bess.cumulative_degradation_cost_usd == pytest.approx(6.5 * 4.0)  # 26.0


def test_charging_has_no_degradation_cost(bess: BatteryBESS) -> None:
    bess.step(charge_mw=10.0)
    assert bess.cumulative_degradation_cost_usd == 0.0


def test_zero_degradation_rate() -> None:
    b = BatteryBESS(degradation_cost_usd_per_mwh=0.0)
    b.step(discharge_mw=5.0)
    assert b.cumulative_degradation_cost_usd == 0.0


def test_rejected_step_does_not_accrue_cost(bess: BatteryBESS) -> None:
    with pytest.raises(BatteryConstraintError):
        bess.step(discharge_mw=10.5)
    assert bess.cumulative_degradation_cost_usd == 0.0


def test_equivalent_cycles(bess: BatteryBESS) -> None:
    bess.step(discharge_mw=5.0, dt_h=1.0)
    bess.step(charge_mw=10.0, dt_h=1.0)
    bess.step(discharge_mw=3.0, dt_h=0.5)
    dc_total = 6.5 / 0.95
    assert bess.energy_discharged_dc_mwh == pytest.approx(dc_total)
    assert bess.equivalent_cycles == pytest.approx(dc_total / 34.0)
    assert bess.equivalent_cycles_for(34.0) == pytest.approx(1.0)


def test_reset_clears_accumulators(bess: BatteryBESS) -> None:
    bess.step(discharge_mw=5.0)
    bess.reset()
    assert bess.soc_mwh == pytest.approx(20.0)
    assert bess.cumulative_degradation_cost_usd == 0.0
    assert bess.equivalent_cycles == 0.0
    with pytest.raises(BatteryConstraintError):
        bess.reset(soc_mwh=39.0)


# ---------------------------------------------------------------------------
# Fase 2.5: tolerancias y guardas numéricas
# ---------------------------------------------------------------------------
NON_FINITE = [math.nan, math.inf, -math.inf]


@pytest.mark.parametrize("mode", ["strict", "clip"])
def test_solver_residuals_are_sanitized_to_zero(bess: BatteryBESS, mode: str) -> None:
    res = bess.step(charge_mw=5.0, discharge_mw=-1e-12, mode=mode)  # type: ignore[arg-type]
    assert res.discharge_mw == 0.0
    assert res.energy_discharged_ac_mwh == 0.0
    assert not res.clipped
    res = bess.step(charge_mw=-1e-9, discharge_mw=5.0, mode=mode)  # type: ignore[arg-type]
    assert res.charge_mw == 0.0
    assert res.energy_charged_ac_mwh == 0.0


def test_negative_power_beyond_tolerance_is_rejected(bess: BatteryBESS) -> None:
    with pytest.raises(BatteryConstraintError, match="negativas"):
        bess.step(charge_mw=-1e-8)
    assert not bess.is_feasible(-1e-8, 0.0)
    assert bess.is_feasible(-1e-12, 0.0)


@pytest.mark.parametrize("bad", NON_FINITE)
@pytest.mark.parametrize(
    "name",
    [
        "power_max_mw",
        "capacity_mwh",
        "eta_charge",
        "eta_discharge",
        "soc_min_frac",
        "soc_max_frac",
        "degradation_cost_usd_per_mwh",
        "initial_soc_frac",
        "discharge_power_max_mw",
        "self_discharge_per_h",
        "aux_load_mw",
        "ramp_rate_mw_per_h",
    ],
)
def test_constructor_rejects_non_finite(name: str, bad: float) -> None:
    with pytest.raises(ValueError, match=f"{name} debe ser finito"):
        BatteryBESS(**{name: bad})


@pytest.mark.parametrize("bad", NON_FINITE)
@pytest.mark.parametrize("mode", ["strict", "clip"])
@pytest.mark.parametrize("name", ["charge_mw", "discharge_mw", "dt_h", "soc_floor_mwh"])
def test_step_rejects_non_finite(bess: BatteryBESS, name: str, mode: str, bad: float) -> None:
    with pytest.raises(BatteryConstraintError, match="finito"):
        bess.step(**{name: bad, "mode": mode})  # type: ignore[arg-type]
    _assert_state_untouched(bess, 20.0)


@pytest.mark.parametrize("bad", NON_FINITE)
def test_reset_and_check_constraints_reject_non_finite(bess: BatteryBESS, bad: float) -> None:
    with pytest.raises(BatteryConstraintError, match="finito"):
        bess.reset(soc_mwh=bad)
    assert bess.soc_mwh == 20.0
    assert not bess.is_feasible(bad, 0.0)
    assert not bess.is_feasible(0.0, 0.0, soc_mwh=bad)


def test_reset_clamps_float_drift_at_bounds(bess: BatteryBESS) -> None:
    bess.reset(soc_mwh=bess.soc_max_mwh + 5e-10)
    assert bess.soc_mwh == bess.soc_max_mwh
    bess.reset(soc_mwh=bess.soc_min_mwh - 5e-10)
    assert bess.soc_mwh == bess.soc_min_mwh
    with pytest.raises(BatteryConstraintError):
        bess.reset(soc_mwh=bess.soc_max_mwh + 1e-6)


# ---------------------------------------------------------------------------
# Contabilidad DC, pérdidas y ciclos nominales
# ---------------------------------------------------------------------------
def test_dc_accounting_and_conversion_losses(bess: BatteryBESS) -> None:
    r1 = bess.step(charge_mw=10.0)
    r2 = bess.step(discharge_mw=9.5)
    assert r1.energy_charged_dc_mwh == pytest.approx(9.5)
    assert r1.conversion_losses_mwh == pytest.approx(0.5)
    assert r2.conversion_losses_mwh == pytest.approx(0.5)
    assert bess.energy_charged_dc_mwh == pytest.approx(9.5)
    assert bess.conversion_losses_mwh == pytest.approx(1.0)


def test_nominal_vs_usable_cycles(bess: BatteryBESS) -> None:
    bess.step(discharge_mw=9.5)  # 10 MWh DC
    assert bess.equivalent_cycles_nominal == pytest.approx(10.0 / 40.0)
    assert bess.equivalent_cycles == pytest.approx(10.0 / 34.0)
    bess.reset()
    assert bess.equivalent_cycles_nominal == 0.0
    assert bess.conversion_losses_mwh == 0.0
    assert bess.energy_charged_dc_mwh == 0.0


# ---------------------------------------------------------------------------
# Hooks VPP: potencia asimétrica, autodescarga y auxiliares
# ---------------------------------------------------------------------------
def test_hooks_default_to_previous_behaviour(bess: BatteryBESS) -> None:
    assert bess.discharge_power_max_mw == bess.power_max_mw
    assert bess.self_discharge_per_h == 0.0
    assert bess.aux_load_mw == 0.0
    assert bess.ramp_rate_mw_per_h is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"discharge_power_max_mw": 0.0},
        {"self_discharge_per_h": -0.01},
        {"self_discharge_per_h": 1.0},
        {"aux_load_mw": -0.1},
        {"ramp_rate_mw_per_h": 0.0},
    ],
)
def test_hooks_reject_invalid_values(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        BatteryBESS(**kwargs)


def test_asymmetric_discharge_power() -> None:
    b = BatteryBESS(power_max_mw=10.0, discharge_power_max_mw=6.0)
    b.step(charge_mw=10.0)
    with pytest.raises(BatteryConstraintError, match="potencia máxima 6"):
        b.step(discharge_mw=7.0)
    assert b.max_discharge_power() == pytest.approx(6.0)
    assert b.step(discharge_mw=9.0, mode="clip").discharge_mw == pytest.approx(6.0)


def test_self_discharge_and_aux_exact_dynamics() -> None:
    b = BatteryBESS(self_discharge_per_h=0.01, aux_load_mw=0.2)
    res = b.step(charge_mw=4.0, dt_h=0.5)
    expected = 20.0 * (1 - 0.01 * 0.5) + 0.95 * 4.0 * 0.5 - 0.2 * 0.5
    assert res.soc_next_mwh == pytest.approx(expected, abs=1e-12)
    res = b.step(discharge_mw=3.0, dt_h=1.0)
    expected = expected * 0.99 - (3.0 / 0.95 + 0.2)
    assert res.soc_next_mwh == pytest.approx(expected, abs=1e-12)


def test_idle_at_soc_min_with_aux_load() -> None:
    """El límite duro no se viola ni se crea energía: strict rechaza, clip carga lo justo."""
    b = BatteryBESS(initial_soc_frac=0.10, aux_load_mw=0.19)
    with pytest.raises(BatteryConstraintError, match="bajo el mínimo"):
        b.step()
    res = b.step(discharge_mw=5.0, mode="clip")
    assert res.clipped
    assert res.discharge_mw == 0.0
    assert res.charge_mw == pytest.approx(0.19 / 0.95)
    assert b.soc_mwh == pytest.approx(b.soc_min_mwh)


def test_max_charge_covers_parasitic_losses_at_soc_max() -> None:
    b = BatteryBESS(initial_soc_frac=0.95, aux_load_mw=0.19)
    assert b.max_charge_power() == pytest.approx(0.2)
    b.step(charge_mw=0.2)
    assert b.soc_mwh == pytest.approx(b.soc_max_mwh)


def test_dt_incompatible_with_self_discharge() -> None:
    b = BatteryBESS(self_discharge_per_h=0.5)
    with pytest.raises(BatteryConstraintError, match="self_discharge_per_h"):
        b.step(dt_h=3.0, mode="clip")


# ---------------------------------------------------------------------------
# Rampa
# ---------------------------------------------------------------------------
def test_ramp_strict_uses_last_net_power_and_resets() -> None:
    b = BatteryBESS(ramp_rate_mw_per_h=4.0)
    with pytest.raises(BatteryConstraintError, match="Rampa"):
        b.step(discharge_mw=5.0)
    b.step(discharge_mw=4.0)
    assert b.last_net_power_mw == 4.0
    with pytest.raises(BatteryConstraintError, match="Rampa"):
        b.step(charge_mw=1.0)  # de +4 a -1: delta 5
    b.step()
    b.step(charge_mw=4.0)
    assert b.last_net_power_mw == -4.0
    b.reset()
    assert b.last_net_power_mw == 0.0


def test_ramp_scales_with_dt_and_clips() -> None:
    b = BatteryBESS(ramp_rate_mw_per_h=8.0)
    res = b.step(discharge_mw=10.0, dt_h=0.25, mode="clip")
    assert res.discharge_mw == pytest.approx(2.0)
    assert res.clipped
    res = b.step(charge_mw=10.0, dt_h=0.5, mode="clip")  # 2 -> -2
    assert res.charge_mw == pytest.approx(2.0)
    assert res.net_power_mw == pytest.approx(-2.0)


def test_ramp_incompatible_with_soc_raises_and_keeps_state() -> None:
    b = BatteryBESS(initial_soc_frac=16.0 / 40.0, ramp_rate_mw_per_h=5.0)
    b.step(discharge_mw=5.0)
    b.step(discharge_mw=5.5)
    soc, cost = b.soc_mwh, b.cumulative_degradation_cost_usd
    b_low = b.max_discharge_power()
    assert b_low < 5.5  # queda poca energía, pero la rampa aún permite frenar
    b.ramp_rate_mw_per_h = 1.0
    with pytest.raises(BatteryConstraintError, match="Sin potencia factible"):
        b.step(mode="clip")
    assert b.soc_mwh == soc
    assert b.cumulative_degradation_cost_usd == cost
    assert b.last_net_power_mw == 5.5


# ---------------------------------------------------------------------------
# Reserva dinámica (soc_floor_mwh)
# ---------------------------------------------------------------------------
def test_soc_floor_limits_discharge(bess: BatteryBESS) -> None:
    assert bess.max_discharge_power(soc_floor_mwh=15.0) == pytest.approx(5.0 * 0.95)
    with pytest.raises(BatteryConstraintError, match="reserva"):
        bess.step(discharge_mw=6.0, soc_floor_mwh=15.0)
    assert not bess.is_feasible(0.0, 6.0, soc_floor_mwh=15.0)
    res = bess.step(discharge_mw=6.0, soc_floor_mwh=15.0, mode="clip")
    assert res.clipped
    assert res.soc_next_mwh == pytest.approx(15.0)


def test_soc_floor_above_current_soc_allows_idle_and_charge(bess: BatteryBESS) -> None:
    assert bess.max_discharge_power(soc_floor_mwh=30.0) == 0.0
    bess.step(soc_floor_mwh=30.0)
    bess.step(charge_mw=2.0, soc_floor_mwh=30.0)
    with pytest.raises(BatteryConstraintError, match="reserva"):
        bess.step(discharge_mw=0.5, soc_floor_mwh=30.0)
    res = bess.step(discharge_mw=5.0, soc_floor_mwh=30.0, mode="clip")
    assert res.net_power_mw == 0.0  # no fuerza carga para recuperar la reserva


def test_soc_floor_never_relaxes_soc_min_and_rejects_above_max(bess: BatteryBESS) -> None:
    assert bess.max_discharge_power(soc_mwh=5.0, soc_floor_mwh=0.0) == pytest.approx(0.95)
    with pytest.raises(BatteryConstraintError, match="soc_floor_mwh"):
        bess.step(soc_floor_mwh=39.0)
    assert bess.check_constraints(0.0, 0.0, soc_floor_mwh=39.0)


# ---------------------------------------------------------------------------
# Propiedad global: límites y balance con todos los hooks activos
# ---------------------------------------------------------------------------
def test_invariants_with_all_hooks_random_walk() -> None:
    rng = random.Random(11)
    b = BatteryBESS(
        discharge_power_max_mw=7.0,
        self_discharge_per_h=0.002,
        aux_load_mw=0.05,
        ramp_rate_mw_per_h=60.0,
    )
    for _ in range(3000):
        dt = rng.choice([0.25, 0.5, 1.0])
        power = rng.uniform(0.0, 15.0)
        floor = rng.choice([None, 10.0, 25.0])
        prev_net = b.last_net_power_mw
        if rng.random() < 0.5:
            res = b.step(charge_mw=power, dt_h=dt, mode="clip", soc_floor_mwh=floor)
        else:
            res = b.step(discharge_mw=power, dt_h=dt, mode="clip", soc_floor_mwh=floor)
        assert b.soc_min_mwh <= b.soc_mwh <= b.soc_max_mwh
        assert res.charge_mw <= 10.0 and res.discharge_mw <= 7.0
        assert abs(res.net_power_mw - prev_net) <= 60.0 * dt + 1e-9
        if floor is not None and res.discharge_mw > 1e-9:
            assert res.soc_next_mwh >= floor - 1e-9
    assert b.energy_charged_ac_mwh - b.energy_discharged_ac_mwh == pytest.approx(
        (b.soc_mwh - 20.0) + b.conversion_losses_mwh
    )
