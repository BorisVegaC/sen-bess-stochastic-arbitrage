"""Pruebas del oráculo MILP: exactitud, binarias, conciliación, reserva y horizonte móvil."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, List

import numpy as np
import pandas as pd
import pytest

from battery.rainflow import count_cycles
from data.schema import HOUR, TZ_LOCAL, assemble_canonical_df, freq_step
from optimization.degradation import DegradationConfig, lfp_illustrative, nmc_xu2018
from optimization.oracle_milp import (
    OracleInfeasibleError,
    OracleOptions,
    OracleResult,
    ReserveWindowConfig,
    evaluate_dispatch,
    solve_oracle,
    solve_rolling_oracle,
    upsample_hourly_power,
)
from physics.battery import BatteryBESS

FAST = OracleOptions(backend="highspy")
FAST_FIXED = OracleOptions(backend="highspy", terminal_mode="fixed")


# ---------------------------------------------------------------------------
# Datos sintéticos
# ---------------------------------------------------------------------------
def _frame(prices: Any, start: str = "2026-06-10 04:00", freq: str = "1h") -> pd.DataFrame:
    values = np.asarray(prices, dtype=float)
    index = pd.date_range(start, periods=values.size, freq=freq, tz="UTC")
    return assemble_canonical_df(index, "SINTETICO", values, "R", False)


def _solar_market(days: int, freq: str = "1h", start: str = "2026-06-10 04:00", seed: int = 3) -> pd.DataFrame:
    """Valle solar cerca de cero, punta vespertina y ruido autocorrelado (sintético)."""
    per_hour = 4 if freq == "15min" else 1
    n = 24 * per_hour * days
    index = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    local = index.tz_convert(TZ_LOCAL)
    hour = np.asarray(local.hour + local.minute / 60)
    rng = np.random.default_rng(seed)
    noise = np.convolve(rng.normal(0, 8, n + 5), np.ones(6) / 2.4, mode="valid")
    level = np.repeat(rng.normal(60, 12, days), 24 * per_hour)
    price = level + 50 * np.exp(-(((hour - 20.5) / 2) ** 2)) - 75 * np.exp(-(((hour - 13.5) / 3) ** 2)) + noise
    return assemble_canonical_df(index, "SINTETICO", np.maximum(price, 0.0), "R", False)


def _assert_physical(result: OracleResult, battery: BatteryBESS, prices: pd.DataFrame) -> None:
    """Conservación, cotas y no simultaneidad recalculadas desde la tabla."""
    d = result.dispatch
    dt_h = float((d.index[1] - d.index[0]) / HOUR)
    alpha = 1 - battery.self_discharge_per_h * dt_h
    expected = (
        alpha * d["soc_start_mwh"]
        + battery.eta_charge * d["charge_mw"] * dt_h
        - (d["discharge_mw"] / battery.eta_discharge + battery.aux_load_mw) * dt_h
    )
    np.testing.assert_allclose(d["soc_end_mwh"], expected, atol=1e-6)
    np.testing.assert_allclose(d["soc_start_mwh"].iloc[1:], d["soc_end_mwh"].iloc[:-1], atol=1e-9)
    np.testing.assert_allclose(
        battery.soc_min_mwh + result.segment_energy_mwh.sum(axis=1)[1:], d["soc_end_mwh"], atol=1e-6
    )
    assert d["soc_end_mwh"].min() >= battery.soc_min_mwh - 1e-9
    assert d["soc_end_mwh"].max() <= battery.soc_max_mwh + 1e-9
    assert d["charge_mw"].max() <= battery.power_max_mw + 1e-6
    assert d["discharge_mw"].max() <= battery.discharge_power_max_mw + 1e-6
    assert result.simultaneous_max_mw <= 1e-7
    assert d.index.equals(prices.index)


# ---------------------------------------------------------------------------
# Exactitud
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("backend", ["pyomo", "highspy"])
def test_closed_form_optimum(backend: Any) -> None:
    """Compra 2 h a 0 y vende todo lo almacenado: 2*10*0.95 MWh en celdas."""
    battery = BatteryBESS(initial_soc_frac=0.10)
    prices = _frame([0.0, 0.0, 100.0, 90.0])
    result = solve_oracle(prices, battery, nmc_xu2018("none"), OracleOptions(backend=backend))
    delivered = 2 * 10 * 0.95 * 0.95
    assert result.gross_revenue_usd == pytest.approx(10 * 100 + (delivered - 10) * 90)
    assert result.net_profit_milp_usd == pytest.approx(result.gross_revenue_usd)
    _assert_physical(result, battery, prices)


def test_closed_form_pwl_marginal_decision() -> None:
    """Con un solo ciclo, la profundidad óptima es donde el costo marginal iguala al margen."""
    battery = BatteryBESS(
        power_max_mw=100.0, eta_charge=1.0, eta_discharge=1.0, initial_soc_frac=0.10
    )
    config = nmc_xu2018(n_segments=85)  # tramos de 0.01
    margin = 50.0
    result = solve_oracle(_frame([10.0, 10.0 + margin]), battery, config, FAST)
    marginal = config.segment_costs(40.0, 0.85).c_cell_usd_per_mwh
    assert result.rainflow.max_depth == pytest.approx(0.01 * int((marginal < margin).sum()))


@pytest.mark.parametrize(
    "options",
    [
        OracleOptions(),
        OracleOptions(terminal_mode="fixed", terminal_soc=0.3),
        OracleOptions(terminal_mode="value_fn", terminal_value_usd_per_mwh=45.0),
        OracleOptions(reserve=ReserveWindowConfig(energy_mwh=12.0, available_discharge_mw=3.0)),
    ],
)
def test_backends_agree(options: OracleOptions) -> None:
    prices = _solar_market(3)
    prices.iloc[30:33, prices.columns.get_loc("cmg_usd_mwh")] = -20.0
    battery = BatteryBESS(self_discharge_per_h=0.001, aux_load_mw=0.05, ramp_rate_mw_per_h=15.0)
    config = nmc_xu2018(replacement_cost_usd_per_mwh=60_000.0, n_segments=6, vom_usd_per_mwh=1.0)
    slow = solve_oracle(prices, battery, config, options)
    fast = solve_oracle(prices, battery, config, replace(options, backend="highspy"))
    total = slow.net_profit_milp_usd + slow.terminal_value_usd
    assert fast.net_profit_milp_usd + fast.terminal_value_usd == pytest.approx(total, rel=1e-5)
    for result in (slow, fast):
        _assert_physical(result, battery, prices)


def test_dispatch_replays_on_battery_simulator() -> None:
    """El despacho del oráculo es ejecutable en ``BatteryBESS``, con la misma trayectoria."""
    prices = _solar_market(5, "15min")
    battery = BatteryBESS(
        discharge_power_max_mw=8.0, self_discharge_per_h=0.002, aux_load_mw=0.05, ramp_rate_mw_per_h=40.0
    )
    result = solve_oracle(prices, battery, lfp_illustrative(n_segments=6), FAST)
    assert battery.energy_charged_ac_mwh == 0.0  # el oráculo no modifica la batería
    assert result.dispatch["discharge_mw"].max() > 1.0
    for row in result.dispatch.itertuples():
        step = battery.step(row.charge_mw, row.discharge_mw, dt_h=0.25, mode="clip")
        assert step.soc_next_mwh == pytest.approx(row.soc_end_mwh, abs=1e-5)
        assert step.net_power_mw == pytest.approx(row.net_power_mw, abs=1e-5)


# ---------------------------------------------------------------------------
# Precios negativos y binarias selectivas
# ---------------------------------------------------------------------------
def _negative_market() -> pd.DataFrame:
    prices = np.tile([40.0] * 8 + [-50.0] * 8 + [120.0] * 8, 2)
    return _frame(prices)


@pytest.mark.parametrize("mode", ["none", "xu_kirschen_pwl"])
def test_negative_prices_selective_binaries(mode: Any) -> None:
    prices, battery = _negative_market(), BatteryBESS()
    config = nmc_xu2018(mode, replacement_cost_usd_per_mwh=30_000.0)
    relaxed = solve_oracle(prices, battery, config, replace(FAST, lp_relaxation=True))
    assert relaxed.simultaneous_max_mw > 1.0  # sin binarias, el LP quema energía
    selective = solve_oracle(prices, battery, config, FAST)
    assert selective.simultaneous_max_mw <= 1e-7
    assert selective.n_binaries_used == 16
    assert not selective.diagnostics["resolved_with_all_binaries"]
    assert selective.net_profit_milp_usd < relaxed.net_profit_milp_usd - 1.0
    full = solve_oracle(prices, battery, config, replace(FAST, force_all_binaries=True))
    assert full.n_binaries_used == 48
    assert full.net_profit_milp_usd == pytest.approx(selective.net_profit_milp_usd, rel=1e-5)
    _assert_physical(selective, battery, prices)


def test_binaries_at_zero_price_only_when_nothing_breaks_the_tie() -> None:
    prices, battery = _frame([0.0, 0.0, 50.0, 80.0]), BatteryBESS()
    assert solve_oracle(prices, battery, nmc_xu2018("none"), FAST).n_binaries_used == 2
    assert solve_oracle(prices, battery, nmc_xu2018(), FAST).n_binaries_used == 0
    with_vom = nmc_xu2018("none", vom_usd_per_mwh=1.0)
    assert solve_oracle(prices, battery, with_vom, FAST).n_binaries_used == 0


def test_audit_resolves_again_when_a_priori_argument_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si faltan binarias necesarias, la auditoría lo detecta y corrige."""
    from optimization import oracle_milp

    monkeypatch.setattr(oracle_milp, "_binary_steps", lambda _, price: np.zeros(price.size, dtype=bool))
    result = solve_oracle(_negative_market(), BatteryBESS(), nmc_xu2018("none"), FAST)
    assert result.diagnostics["resolved_with_all_binaries"]
    assert result.diagnostics["simultaneous_max_initial_mw"] > 1.0
    assert result.simultaneous_max_mw <= 1e-7 and result.n_binaries_used == 48


# ---------------------------------------------------------------------------
# PWL vs rainflow
# ---------------------------------------------------------------------------
def _piecewise_rainflow_cost(result: OracleResult, config: DegradationConfig, battery: BatteryBESS) -> float:
    """Rainflow evaluado con la función lineal por tramos que vio el MILP."""
    costs = config.segment_costs(battery.capacity_mwh, battery.soc_max_frac - battery.soc_min_frac)
    cumulative = np.concatenate(([0.0], np.cumsum(costs.c_cell_usd_per_mwh * costs.caps_mwh)))
    soc = np.append(result.dispatch["soc_start_mwh"], result.dispatch["soc_end_mwh"].iloc[-1])
    soc[-1] = soc[0]
    return float(
        sum(
            c.count * np.interp(c.depth, costs.bounds, cumulative)
            for c in count_cycles(soc / battery.capacity_mwh, periodic=True)
        )
    )


@pytest.mark.parametrize("cost_split", ["symmetric_half_cycle", "discharge_only"])
def test_pwl_cost_equals_rainflow_up_to_discretization(cost_split: Any) -> None:
    prices, battery = _solar_market(14), BatteryBESS()
    errors = []
    for n_segments in (4, 16, 32):
        config = nmc_xu2018(
            replacement_cost_usd_per_mwh=60_000.0, n_segments=n_segments, cost_split=cost_split
        )
        result = solve_oracle(prices, battery, config, FAST)
        assert result.efc_rainflow > 5.0
        milp, rainflow = result.milp_degradation_cost_usd, result.rainflow_degradation_cost_usd
        # Con la misma función por tramos la igualdad es exacta: no hay error de conteo.
        assert milp == pytest.approx(_piecewise_rainflow_cost(result, config, battery), rel=1e-6)
        assert milp >= rainflow * (1 - 1e-9)  # la cuerda acota por arriba a Phi convexa
        np.testing.assert_allclose(
            result.segment_energy_mwh[0], result.segment_energy_mwh[-1], atol=1e-6
        )
        errors.append(milp / rainflow - 1.0)
    assert errors[0] > errors[1] > errors[2]
    assert errors[1] < 0.02 and errors[2] < 0.005


# ---------------------------------------------------------------------------
# Hallazgo de Xu et al. (2018)
# ---------------------------------------------------------------------------
def test_ignoring_wear_earns_more_revenue_but_less_profit() -> None:
    prices, battery = _solar_market(30), BatteryBESS()
    blind = solve_oracle(prices, battery, nmc_xu2018("none"), FAST)
    aware = solve_oracle(prices, battery, nmc_xu2018(), FAST)
    assert blind.gross_revenue_usd > aware.gross_revenue_usd
    assert blind.net_profit_rainflow_usd < 0.0 < aware.net_profit_rainflow_usd
    assert aware.efc_rainflow < 0.5 * blind.efc_rainflow
    assert blind.milp_degradation_cost_usd == 0.0


# ---------------------------------------------------------------------------
# Conservación, cotas y DST
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("freq", ["15min", "1h"])
@pytest.mark.parametrize("start", ["2026-04-03 03:00", "2026-09-05 04:00"])
def test_conservation_across_dst(freq: str, start: str) -> None:
    prices = _solar_market(4, freq, start)
    offsets = {ts.utcoffset() for ts in prices["timestamp_local"]}
    assert len(offsets) == 2  # el rango cruza el cambio de hora
    battery = BatteryBESS(self_discharge_per_h=0.001, aux_load_mw=0.02)
    result = solve_oracle(prices, battery, nmc_xu2018(replacement_cost_usd_per_mwh=60_000.0), FAST)
    assert result.efc_rainflow > 0.5
    _assert_physical(result, battery, prices)
    assert result.dispatch["soc_end_mwh"].iloc[-1] == pytest.approx(battery.soc_mwh, abs=1e-6)


def test_terminal_modes() -> None:
    prices, battery = _solar_market(2), BatteryBESS()
    fixed = solve_oracle(prices, battery, nmc_xu2018("none"), replace(FAST_FIXED, terminal_soc=0.8))
    assert fixed.dispatch["soc_end_mwh"].iloc[-1] == pytest.approx(32.0, abs=1e-6)
    for value, expected in ((0.0, battery.soc_min_mwh), (1e4, battery.soc_max_mwh)):
        options = OracleOptions("value_fn", terminal_value_usd_per_mwh=value, backend="highspy")
        result = solve_oracle(prices, battery, nmc_xu2018("none"), options)
        assert result.dispatch["soc_end_mwh"].iloc[-1] == pytest.approx(expected, abs=1e-6)
        assert result.terminal_value_usd == pytest.approx(value * (expected - battery.soc_min_mwh))


def test_infeasible_and_invalid_inputs() -> None:
    prices, battery = _solar_market(1), BatteryBESS()
    small = BatteryBESS(power_max_mw=5.0)  # en 2 h carga 9.5 MWh; llegar a 38 exige 18
    for options in (FAST_FIXED, OracleOptions(terminal_mode="fixed")):
        with pytest.raises(OracleInfeasibleError):
            solve_oracle(prices.iloc[:2], small, nmc_xu2018(), replace(options, terminal_soc=0.95))
    with pytest.raises(ValueError, match="terminal_soc"):
        solve_oracle(prices, battery, nmc_xu2018(), replace(FAST_FIXED, terminal_soc=0.99))
    with pytest.raises(ValueError):
        solve_oracle(prices.drop(prices.index[3]), battery, nmc_xu2018(), FAST)
    for kwargs in (
        {"terminal_mode": "otro"},
        {"backend": "otro"},
        {"terminal_soc": 0.5},
        {"terminal_value_usd_per_mwh": 1.0},
        {"force_all_binaries": True, "lp_relaxation": True},
    ):
        with pytest.raises(ValueError):
            OracleOptions(**kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Reserva
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("freq", ["15min", "1h"])
def test_reserve_window_is_respected_and_never_improves(freq: str) -> None:
    prices, battery = _solar_market(7, freq), BatteryBESS()
    config = nmc_xu2018("none")
    free = solve_oracle(prices, battery, config, FAST)
    previous = free.net_profit_milp_usd
    for energy in (10.0, 20.0, 30.0):
        reserve = ReserveWindowConfig(energy_mwh=energy, available_discharge_mw=2.0)
        result = solve_oracle(prices, battery, config, replace(FAST, reserve=reserve))
        assert result.net_profit_milp_usd <= previous + 1e-6 * abs(previous)
        previous = result.net_profit_milp_usd
        d = result.dispatch
        inside = d["timestamp_local"].dt.hour.isin(range(18, 22))
        assert (d["reserve_active"] == inside).all() and inside.sum() == 28 * (4 if freq == "15min" else 1)
        assert d.loc[inside, ["soc_start_mwh", "soc_end_mwh"]].min().min() >= energy - 1e-6
        assert d.loc[inside, "discharge_mw"].max() <= 8.0 + 1e-6
        _assert_physical(result, battery, prices)
    assert previous < free.net_profit_milp_usd - 100.0  # la restricción sí muerde


def test_reserve_window_uses_local_time_across_dst_and_midnight() -> None:
    prices = _solar_market(4, "1h", "2026-04-03 03:00")
    reserve = ReserveWindowConfig(energy_mwh=12.0, start_local=dt.time(22), end_local=dt.time(1))
    active = reserve.active_steps(prices["timestamp_local"])
    hours = prices["timestamp_local"].dt.hour
    assert set(hours[active]) == {22, 23, 0}
    assert (active & (hours == 23).to_numpy()).sum() == 4  # 3 días más la hora repetida


def test_reserve_validation() -> None:
    prices = _solar_market(1, start="2026-06-10 23:00")  # 19:00 local: dentro de la ventana
    with pytest.raises(OracleInfeasibleError, match="comienza dentro"):
        options = replace(FAST, reserve=ReserveWindowConfig(energy_mwh=30.0))
        solve_oracle(prices, BatteryBESS(), nmc_xu2018(), options)
    with pytest.raises(ValueError, match="excede"):
        solve_oracle(
            prices, BatteryBESS(), nmc_xu2018(), replace(FAST, reserve=ReserveWindowConfig(energy_mwh=39.0))
        )
    with pytest.raises(ValueError):
        ReserveWindowConfig(energy_mwh=-1.0)
    with pytest.raises(ValueError):
        ReserveWindowConfig(start_local=dt.time(18), end_local=dt.time(18))


# ---------------------------------------------------------------------------
# Horizonte móvil
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("freq", ["15min", "1h"])
@pytest.mark.parametrize("backend", ["highspy", "pyomo"])
def test_rolling_oracle_is_continuous_and_bounded(freq: str, backend: Any) -> None:
    prices = _solar_market(6, freq, "2026-04-02 03:00").iloc[:-3]  # cruza DST; último día parcial
    battery = BatteryBESS()
    config = nmc_xu2018(replacement_cost_usd_per_mwh=60_000.0, n_segments=6)
    options = replace(FAST_FIXED, backend=backend)
    result = solve_rolling_oracle(prices, battery, config, options, step_hours=24, horizon_hours=48)
    d = result.dispatch
    assert d.index.is_unique and d.index.equals(prices.index)
    assert (d.index[1:] - d.index[:-1] == freq_step(freq)).all()

    windows = result.diagnostics["windows"]
    assert sum(w["kept_steps"] for w in windows) == len(prices) and len(windows) >= 4
    for window in windows[1:]:
        position = d.index.get_loc(pd.Timestamp(window["start_utc"]))
        assert d["soc_start_mwh"].iloc[position] == d["soc_end_mwh"].iloc[position - 1]
    _assert_physical(result, battery, prices)
    assert d["soc_end_mwh"].iloc[-1] == pytest.approx(battery.soc_mwh, abs=1e-6)

    full = solve_oracle(prices, battery, config, FAST_FIXED)
    assert result.net_profit_milp_usd <= full.net_profit_milp_usd + 1e-3
    assert result.net_profit_milp_usd > 0.9 * full.net_profit_milp_usd


def test_rolling_horizon_covering_everything_equals_full_solve() -> None:
    prices, battery = _solar_market(3), BatteryBESS()
    full = solve_oracle(prices, battery, nmc_xu2018(), FAST_FIXED)
    rolled = solve_rolling_oracle(prices, battery, nmc_xu2018(), FAST_FIXED, horizon_hours=72)
    assert rolled.net_profit_milp_usd == pytest.approx(full.net_profit_milp_usd)


def test_rolling_decisions_ignore_prices_beyond_horizon() -> None:
    """Alterar precios posteriores al horizonte no cambia lo ya ejecutado."""
    prices, battery = _solar_market(6), BatteryBESS()
    tampered = prices.copy()
    tampered.iloc[72:, tampered.columns.get_loc("cmg_usd_mwh")] += 500.0
    runs = [
        solve_rolling_oracle(p, battery, nmc_xu2018(), FAST_FIXED, step_hours=24, horizon_hours=48)
        for p in (prices, tampered)
    ]
    first, second = (r.dispatch["net_power_mw"].iloc[:48].to_numpy() for r in runs)
    np.testing.assert_allclose(first, second, atol=1e-9)


def test_rolling_rejects_invalid_configuration() -> None:
    prices = _solar_market(2)
    with pytest.raises(ValueError, match="fixed"):
        solve_rolling_oracle(prices, BatteryBESS(), nmc_xu2018(), FAST)
    with pytest.raises(ValueError, match="step_hours"):
        solve_rolling_oracle(
            prices, BatteryBESS(), nmc_xu2018(), FAST_FIXED, step_hours=48, horizon_hours=24
        )


# ---------------------------------------------------------------------------
# Evaluación ex-post y resolución
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["none", "xu_kirschen_pwl"])
def test_evaluate_dispatch_reproduces_oracle_settlement(mode: Any) -> None:
    prices, battery = _solar_market(5), BatteryBESS()
    config = nmc_xu2018(mode, vom_usd_per_mwh=2.0)
    result = solve_oracle(prices, battery, config, FAST)
    d = result.dispatch
    check = evaluate_dispatch(prices, d["charge_mw"], d["discharge_mw"], battery, config, periodic=True)
    assert check.gross_revenue_usd == pytest.approx(result.gross_revenue_usd)
    assert check.vom_cost_usd == pytest.approx(result.vom_cost_usd)
    assert check.net_profit_usd == pytest.approx(result.net_profit_rainflow_usd)
    assert check.bound_violation_mwh < 1e-6


def test_hourly_dispatch_is_realizable_at_15min_and_finer_optimum_is_no_worse() -> None:
    from data.cen_loader import resample_15min_to_hourly

    quarter, battery, config = _solar_market(7, "15min"), BatteryBESS(), nmc_xu2018()
    hourly = resample_15min_to_hourly(quarter)
    coarse = solve_oracle(hourly, battery, config, FAST)
    fine = solve_oracle(quarter, battery, config, FAST)
    held = evaluate_dispatch(
        quarter,
        upsample_hourly_power(coarse.dispatch["charge_mw"]),
        upsample_hourly_power(coarse.dispatch["discharge_mw"]),
        battery,
        config,
        periodic=True,
    )
    # Potencia constante contra el promedio horario: la liquidación es idéntica.
    assert held.net_profit_usd == pytest.approx(coarse.net_profit_rainflow_usd)
    assert held.bound_violation_mwh < 1e-6
    assert fine.net_profit_milp_usd >= coarse.net_profit_milp_usd - 1e-6


@pytest.mark.parametrize("bad", [[1.0], [-1.0] * 24])
def test_evaluate_dispatch_validates_power(bad: List[float]) -> None:
    with pytest.raises(ValueError):
        evaluate_dispatch(_solar_market(1), bad, np.zeros(24), BatteryBESS(), nmc_xu2018())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_benchmark_script_exports_consistent_metrics(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from data.cen_loader import save_processed_parquet

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_oracle_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_oracle_benchmark", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    node = "SINTETICO"
    save_processed_parquet(_solar_market(6, "15min"), tmp_path / f"{node}_15min.parquet", "15min")
    common = ["--node", node, "--data-dir", str(tmp_path), "--output", str(tmp_path / "out")]
    assert module.main([*common, "--start", "2026-06-11", "--end", "2026-06-14", "--segments", "6"]) == 0
    (json_path,) = (tmp_path / "out").glob("*.json")
    (csv_path,) = (tmp_path / "out").glob("*.csv")
    table = pd.read_csv(csv_path)
    assert len(table) == 9 and table["bound_violation_mwh"].max() < 1e-6
    held = table[table["resolution"] == "1h->15min"].set_index("strategy")
    hourly = table[table["resolution"] == "1h"].set_index("strategy")
    np.testing.assert_allclose(held["net_profit_rainflow_usd"], hourly["net_profit_rainflow_usd"])
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["data"]["n_intervals_15min"] == 4 * 96
    assert report["degradation"]["name"] == "nmc_xu2018"
    assert "Prima sub-horaria" in capsys.readouterr().out
    assert module.main(["--node", "NO_EXISTE", "--data-dir", str(tmp_path)]) == 2
