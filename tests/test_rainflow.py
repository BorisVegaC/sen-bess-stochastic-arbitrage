"""Pruebas de rainflow ASTM E1049-85 y de la discretización de degradación."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from battery.rainflow import Cycle, compute_rainflow_degradation, count_cycles, reversal_indices
from optimization.degradation import DegradationConfig, lfp_illustrative, nmc_xu2018

QUADRATIC = DegradationConfig("xu_kirschen_pwl", 100.0, 1e-2, 2.0)


def _summary(cycles: List[Cycle]) -> List[Tuple[float, float]]:
    return sorted((round(c.depth, 9), c.count) for c in cycles)


# ---------------------------------------------------------------------------
# Conteo
# ---------------------------------------------------------------------------
def test_simple_cycle() -> None:
    cycles = count_cycles([0.0, 1.0, 0.0])
    assert cycles == [Cycle(1.0, 0.5, 0, 1, "charge"), Cycle(1.0, 0.5, 1, 2, "discharge")]


def test_nested_cycle() -> None:
    cycles = count_cycles([0.0, 1.0, 0.4, 0.6, 0.0])
    assert _summary(cycles) == [(0.2, 1.0), (1.0, 0.5), (1.0, 0.5)]
    inner = next(c for c in cycles if c.count == 1.0)
    assert (inner.start, inner.end, inner.direction) == (2, 3, "charge")


def test_astm_e1049_reference_example() -> None:
    """Ejemplo de la norma (fig. 6): -2, 1, -3, 5, -1, 3, -4, 4, -2."""
    totals: Dict[float, float] = defaultdict(float)
    for cycle in count_cycles([-2, 1, -3, 5, -1, 3, -4, 4, -2]):
        totals[cycle.depth] += cycle.count
    assert dict(totals) == {3.0: 0.5, 4.0: 1.5, 6.0: 0.5, 8.0: 1.0, 9.0: 0.5}


def test_expanding_and_contracting_sequences_give_only_half_cycles() -> None:
    expanding = count_cycles([0.5, 0.6, 0.4, 0.8, 0.1])
    assert _summary(expanding) == [(0.1, 0.5), (0.2, 0.5), (0.4, 0.5), (0.7, 0.5)]
    contracting = count_cycles([0.1, 0.8, 0.4, 0.6, 0.5])
    assert _summary(contracting) == [(0.1, 0.5), (0.2, 0.5), (0.4, 0.5), (0.7, 0.5)]


@pytest.mark.parametrize("series", [[0.3], [0.3, 0.3, 0.3]])
def test_constant_series_has_no_cycles(series: List[float]) -> None:
    assert count_cycles(series) == []


def test_monotonic_series_is_one_half_cycle() -> None:
    assert count_cycles([0.1, 0.2, 0.5, 0.9]) == [Cycle(0.8, 0.5, 0, 3, "charge")]


def test_plateaus_and_reversal_indices() -> None:
    values = np.array([0.0, 0.5, 1.0, 1.0, 1.0, 0.4, 0.4, 0.6, 0.0, 0.0])
    assert reversal_indices(values).tolist() == [0, 2, 5, 7, 8]


@pytest.mark.parametrize("factor", [2, 4, 15])
def test_invariance_to_time_scaling(factor: int) -> None:
    rng = np.random.default_rng(1)
    base = rng.uniform(0.1, 0.95, 200)
    held = np.repeat(base, factor)
    grid = np.linspace(0, 199, 199 * factor + 1)
    interpolated = np.interp(grid, np.arange(200), base)
    reference = compute_rainflow_degradation(base, QUADRATIC, 40.0)
    for stretched in (held, interpolated):
        result = compute_rainflow_degradation(stretched, QUADRATIC, 40.0)
        assert _summary(list(result.cycles)) == _summary(list(reference.cycles))
        assert result.cost_usd == pytest.approx(reference.cost_usd, rel=1e-12)


def test_efc_equals_half_of_total_path_length() -> None:
    values = np.random.default_rng(2).uniform(0, 1, 500)
    result = compute_rainflow_degradation(values, QUADRATIC, 40.0)
    assert result.equivalent_full_cycles == pytest.approx(np.abs(np.diff(values)).sum() / 2)


def test_periodic_mode_closes_all_cycles_and_ignores_phase() -> None:
    closed = np.array([0.5, 1.0, 0.0, 0.3, 0.2, 0.5])
    open_cost = compute_rainflow_degradation(closed, QUADRATIC, 1.0).cost_usd
    periodic = compute_rainflow_degradation(closed, QUADRATIC, 1.0, periodic=True)
    assert periodic.life_loss_fraction == pytest.approx(1e-2 * (1.0**2 + 0.1**2))
    assert open_cost < periodic.cost_usd  # los residuales subestiman un perfil repetido
    for shift in range(5):
        body = np.roll(closed[:-1], shift)
        rolled = compute_rainflow_degradation(np.append(body, body[0]), QUADRATIC, 1.0, periodic=True)
        assert rolled.cost_usd == pytest.approx(periodic.cost_usd)
    with pytest.raises(ValueError, match="periodic"):
        count_cycles([0.0, 1.0, 0.5], periodic=True)


# ---------------------------------------------------------------------------
# Costo
# ---------------------------------------------------------------------------
def test_closed_form_costs() -> None:
    config = nmc_xu2018()
    full = compute_rainflow_degradation([0.0, 1.0, 0.0], config, 40.0)
    assert full.replacement_cost_usd == 12e6
    assert full.life_loss_fraction == pytest.approx(5.24e-4)
    assert full.cost_usd == pytest.approx(12e6 * 5.24e-4)
    assert full.equivalent_full_cycles == 1.0
    assert (full.n_full_cycles, full.n_half_cycles, full.max_depth) == (0, 2, 1.0)
    half = compute_rainflow_degradation([0.0, 1.0], config, 40.0)
    assert half.cost_usd == pytest.approx(full.cost_usd / 2)
    nested = compute_rainflow_degradation([0.0, 1.0, 0.4, 0.6, 0.0], config, 40.0)
    assert nested.life_loss_fraction == pytest.approx(5.24e-4 * (1 + 0.2**2.03))


def test_accepts_pandas_and_rejects_invalid_input() -> None:
    series = pd.Series([0.1, 0.9, 0.1])
    assert compute_rainflow_degradation(series, QUADRATIC, 1.0).equivalent_full_cycles == pytest.approx(0.8)
    for bad in ([], [0.1, np.nan], [[0.1, 0.2]], [0.0, 4.0]):
        with pytest.raises(ValueError):
            compute_rainflow_degradation(bad, QUADRATIC, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="e_nom"):
        compute_rainflow_degradation([0.1, 0.2], QUADRATIC, 0.0)


# ---------------------------------------------------------------------------
# DegradationConfig
# ---------------------------------------------------------------------------
def test_nmc_preset_matches_published_cycle_life() -> None:
    config = nmc_xu2018()
    assert 1.0 / float(config.stress(np.array([0.8]))[0]) == pytest.approx(3000, rel=0.01)
    assert not config.is_illustrative and "10.1109" in config.source


def test_lfp_preset_is_labelled_and_does_not_reuse_nmc() -> None:
    lfp, nmc = lfp_illustrative(), nmc_xu2018()
    assert lfp.is_illustrative and "ILUSTRATIVO" in lfp.source
    assert (lfp.stress_a, lfp.stress_b) != (nmc.stress_a, nmc.stress_b)


@pytest.mark.parametrize("n_segments", [1, 4, 16, 64])
def test_segment_costs_are_increasing_and_exact_at_breakpoints(n_segments: int) -> None:
    config = nmc_xu2018(n_segments=n_segments)
    costs = config.segment_costs(40.0, max_depth=0.85)
    assert costs.caps_mwh.sum() == pytest.approx(0.85 * 40.0)
    assert (np.diff(costs.c_cell_usd_per_mwh) > 0).all()
    np.testing.assert_allclose(costs.charge_cost + costs.discharge_cost, costs.c_cell_usd_per_mwh)
    np.testing.assert_allclose(
        np.cumsum(costs.c_cell_usd_per_mwh * costs.caps_mwh),
        300_000.0 * 40.0 * config.stress(costs.bounds[1:]),
    )


def test_linear_and_wear_blind_costs() -> None:
    linear = nmc_xu2018("linear_throughput")
    costs = linear.segment_costs(40.0, 0.85)
    assert costs.c_cell_usd_per_mwh.shape == (1,)
    # Un ciclo de profundidad linear_ref_dod cuesta lo mismo que en rainflow.
    assert costs.c_cell_usd_per_mwh[0] * 0.8 * 40.0 == pytest.approx(
        compute_rainflow_degradation([0.0, 0.8, 0.0], linear, 40.0).cost_usd
    )
    assert nmc_xu2018("none").segment_costs(40.0).c_cell_usd_per_mwh.tolist() == [0.0]
    only = nmc_xu2018(cost_split="discharge_only").segment_costs(40.0)
    assert (only.charge_cost == 0).all() and (only.discharge_cost == only.c_cell_usd_per_mwh).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stress_b": 1.0},
        {"stress_a": -1.0},
        {"replacement_cost_usd_per_mwh": float("nan")},
        {"n_segments": 0},
        {"linear_ref_dod": 0.0},
        {"mode": "otro"},
        {"cost_split": "otro"},
        {"vom_usd_per_mwh": -1.0},
    ],
)
def test_config_rejects_invalid_values(kwargs: dict) -> None:
    base = dict(mode="none", replacement_cost_usd_per_mwh=1.0, stress_a=1.0, stress_b=2.0)
    with pytest.raises(ValueError):
        DegradationConfig(**{**base, **kwargs})  # type: ignore[arg-type]
