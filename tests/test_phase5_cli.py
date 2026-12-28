"""Pruebas de ``scripts/run_phase5.py`` de punta a punta, con corridas inventadas en el formato de las guardadas."""

from __future__ import annotations

import datetime as dt
import io
import json
import shutil
from contextlib import redirect_stdout
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, NamedTuple

import numpy as np
import pandas as pd
import pytest
import yaml

import analyze_phase5 as report
import run_phase5 as cli
from backtest.metrics import HOURS_PER_YEAR
from data.schema import local_day_start_utc
from finance.assumptions import load_study
from finance.cashflow import Project, value
from finance.profiles import REGIMES, steady
from physics.battery import BatteryBESS

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "phase5_finance.yaml"
BATTERY = BatteryBESS()
ONE_DAY = dt.timedelta(days=1)
LEVEL = {"sma_7d": 900.0, "ensemble": 1000.0, "mpc_1h": 1700.0, "mpc_15min": 2300.0, "techo_15min": 3600.0}
FOLDERS = {"4a": "4a", "4b1": "4b1/despachos", "4b3": "4b3/despachos"}


class Workspace(NamedTuple):
    """Carpeta con todas las corridas que pide la fase."""

    folder: Path
    console: str = ""

    def run(self, *extra: str, output: str = "out") -> int:
        folders = [item for phase in ("4a", "4b1", "4b3") for item in (f"--phase{phase}-dir", str(self.folder / phase))]
        return cli.main(["--config", str(self.folder / "supuestos.yaml"), *folders, "--output-dir",
                         str(self.folder / output), "--docs-dir", str(self.folder / "docs"), *extra])

    def table(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.folder / "out" / f"{name}.csv")


def write_run(folder: Path, node: str, rrep: float, source: report.Source, level: float, seed: int) -> None:
    """Una corrida con ingreso y desgaste al azar, cuyos totales coinciden con su informe."""
    rng, dates = np.random.default_rng(seed), pd.date_range(*source.span, freq="D")
    starts = pd.DatetimeIndex([local_day_start_utc(day.date()) for day in (*dates, dates[-1] + ONE_DAY)])
    hours = np.asarray(np.diff(starts) / np.timedelta64(1, "h"))
    gross = level * (1e5 / rrep) ** 0.4 * rng.gamma(2.0, 0.5, len(dates)) - 60.0
    wear = rng.uniform(0.3, 1.0, len(dates)) * 0.0002 * rrep * 40.0 * (1e5 / rrep)
    daily = pd.DataFrame({
        "date": dates, "n_intervals": (4 * hours).astype(int), "ingreso_usd": gross, "desgaste_usd": wear,
        "pnl_daily_gross_usd": gross, "pnl_daily_net_usd": gross - wear, "energy_charged_mwh": 22.0,
        "energy_discharged_mwh": 20.0, "efc_approx": 0.5})
    first, last = (f"{day:%Y%m%d}" for day in source.span)
    stem = (f"{node}_{first}_{last}_nmc_xu2018_rrep{rrep / 1e3:.0f}k_lag{source.lag}h_"
            f"{source.resolution.replace('->', '-to-')}_{source.model}")
    battery = {name: getattr(BATTERY, name) for name in (
        "power_max_mw", "discharge_power_max_mw", "capacity_mwh", "eta_charge", "eta_discharge", "soc_min_frac",
        "soc_max_frac")}
    summary = {"ingreso_usd": float(gross.sum()), "desgaste_usd": float(wear.sum()),
               "neto_usd": float((gross - wear).sum()),
               "neto_usd_mw_yr": float((gross - wear).sum()) / 10.0 * HOURS_PER_YEAR / hours.sum()}
    identity = {"node": node, "info_lag_hours": source.lag, "model": source.model, "battery": battery,
                "degradation": {"replacement_cost_usd_per_mwh": rrep}}
    folder.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(folder / f"{stem}_daily.parquet", index=False)
    (folder / f"{stem}.json").write_text(json.dumps({"identity": identity, "summary": summary}), encoding="utf-8")


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Workspace]:
    folder = tmp_path_factory.mktemp("fase5")
    cases = product(report.sources("mpc_ar_da").items(), report.NODES, report.RREPS)
    for seed, ((strategy, source), node, rrep) in enumerate(cases):
        write_run(folder / FOLDERS[source.phase], node, rrep, source, LEVEL[strategy], seed)
    (folder / "4b3" / cli.CONTROL).write_text(json.dumps({"controlador": "mpc_ar_da"}), encoding="utf-8")
    content = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    content["montecarlo"]["trayectorias"] = 400
    (folder / "supuestos.yaml").write_text(yaml.safe_dump(content, allow_unicode=True), encoding="utf-8")
    own = Workspace(folder)
    with redirect_stdout(io.StringIO()) as console:
        assert own.run("--stages", "evaluacion") == 0
    yield own._replace(console=console.getvalue())


def test_the_report_can_be_redirected_on_windows(workspace: Workspace) -> None:
    """Al redirigir la salida, Python en Windows escribe en cp1252: un carácter fuera de él corta la corrida."""
    assert "VALOR DE LA TELEMETRÍA" in workspace.console and "14 tablas" in workspace.console
    assert workspace.console.encode("cp1252", "ignore").decode("cp1252") == workspace.console


def test_observed_data_and_assumptions_are_saved_apart(workspace: Workspace) -> None:
    summary = json.loads((workspace.folder / "out" / "resumen.json").read_text(encoding="utf-8"))
    assert summary["observado"]["bateria"]["duracion_nominal_h"] == 4.0
    assert summary["observado"]["bateria"]["horas_inyectables"] == pytest.approx(3.23)
    assert len(summary["observado"]["corridas"]) == 20 and set(summary["observado"]["regimenes"]) == set(REGIMES)
    assert summary["supuestos"]["proyecto"]["wacc_real"]["valor"] == 0.08 and len(summary["supuestos_sha256"]) == 64
    names = {path.stem for path in (workspace.folder / "out").glob("f*.csv")}
    assert len(names) == 14 and set(summary["tablas"]) == names - {"f13_supuestos"}
    assert workspace.table("f13_supuestos")["fuente"].notna().all()


def test_the_cash_flow_reconciles_with_the_saved_net(workspace: Workspace) -> None:
    table = workspace.table("f01_conciliacion")
    assert len(table) == 12 and (table["dias"] == 517).all() and (table["horas"] == 12407).all()
    assert (table["bruto_usd"] - table["desgaste_usd"] - table["neto_usd"]).abs().max() < 1e-3
    assert np.allclose(table["neto_usd_mw_yr"], table["neto_guardado_usd_mw_yr"], rtol=1e-8)
    assert table["residuo_usd"].abs().max() < 1e-3 * table["anios_por_neto_usd"].abs().max() / 1e6


def test_one_case_recomputed_from_the_saved_days(workspace: Workspace) -> None:
    """Rehace un VPN con pago regulado partiendo del archivo diario, sin pasar por las tablas."""
    node, study = report.NODES[1], load_study(workspace.folder / "supuestos.yaml", BATTERY)
    daily = pd.read_parquet(next((workspace.folder / "4b3/despachos").glob(
        f"{node}*rrep100k_lag1h*_daily.parquet"))).set_index("date").loc["2025-07-15":"2026-06-30"]
    hours = daily["n_intervals"].sum() / 4
    scale = 8760.0 / hours / 10.0
    own = Project(steady(report.Profile(
        daily["pnl_daily_gross_usd"].sum() * scale, 0.0, daily["desgaste_usd"].sum() / 4e6 * 8760.0 / hours, 0.0,
        daily["energy_charged_mwh"].sum() * scale, 0.0, 0, 0.0)), study.capacity.payment("CRUCERO", BATTERY),
        replace(study.base, capex=study.capex["alto"]), study.capacity, BATTERY)
    table = workspace.table("f04_arbitraje_y_potencia")
    row = table[(table["node"] == node) & (table["regimen"] == "2025S2+2026S1") & (table["estrategia"] == "mpc_1h")
                & (table["pago"] == "regulado") & (table["capex"] == "alto")]
    assert len(row) == 1 and row["vpn_usd"].iloc[0] == pytest.approx(float(value(own)), rel=1e-8)
    assert (table["viable"] == (table["vpn_usd"] >= 0.0)).all()


def test_stress_and_references_are_never_investment_cases(workspace: Workspace) -> None:
    table = workspace.table("f03_solo_arbitraje")
    assert set(table["estrategia"]) == set(report.STRATEGIES)
    assert (table["solo_sensibilidad"] == (table["regimen"] == "2026S2")).all()
    comparison = workspace.table("f11_comparacion")
    assert set(comparison.loc[~comparison["es_caso_de_inversion"], "estrategia"]) == set(report.REFERENCES)
    for name in ("f04_arbitraje_y_potencia", "f07_montecarlo", "f09_vida_y_esquema"):
        assert not set(workspace.table(name)["estrategia"]) & set(report.REFERENCES), name


def test_telemetry_value_vanishes_with_the_full_haircut(workspace: Workspace) -> None:
    table = workspace.table("f05_valor_telemetria")
    assert (table.loc[table["haircut"] == 1.0, ["delta_vpn_usd", "costo_anual_maximo_usd"]].abs() < 1e-3).all().all()
    wide = table.pivot_table(index=["node", "regimen", "estrategia", "haircut"], columns="potencia_mw",
                             values="delta_vpn_usd")
    assert np.allclose(wide[50], 5.0 * wide[10], rtol=1e-9, atol=1e-3), "escala lineal: no supone efecto en el precio"
    full = table[table["haircut"] == 0.0].set_index(["node", "regimen", "estrategia", "potencia_mw"])["delta_vpn_usd"]
    assert (full.xs("mpc_15min", level="estrategia") > full.xs("mpc_1h", level="estrategia")).all()


def test_tornado_and_simulation_agree_with_the_central_case(workspace: Workspace) -> None:
    tornado, flows = workspace.table("f06_tornado"), workspace.table("f12_flujo_caso_central")
    for node in report.NODES:
        own = tornado[tornado["node"] == node]
        free = flows.loc[flows["node"] == node, "flujo_libre_usd"].to_numpy()
        assert own["vpn_central_usd"].iloc[0] == pytest.approx((free * 1.08 ** -np.arange(16.0)).sum(), rel=1e-8)
        assert own["amplitud_usd"].is_monotonic_decreasing
        assert np.allclose(own["amplitud_usd"], (own["vpn_a_usd"] - own["vpn_b_usd"]).abs())
    assert {"Régimen de precios", "Inversión inicial", "Pago por potencia", "Tasa de descuento real",
            "Ventaja del MPC que se pierde", "Impuesto de primera categoría"} <= set(tornado["factor"])
    drawn = workspace.table("f07_montecarlo")
    width = drawn.assign(ancho=drawn["p90"] - drawn["p10"]).pivot_table(
        index=["node", "estrategia", "haircut", "pago"], columns="muestreo", values="ancho")
    assert (width["doble"] > width["simple"]).all() and (drawn["trayectorias"] == 400).all()


def test_figures_and_cover(workspace: Workspace) -> None:
    pytest.importorskip("matplotlib")
    from PIL import Image

    import phase5_figures as figures

    folder = workspace.folder / "4b3" / "informe"
    folder.mkdir(exist_ok=True)
    noise = np.random.default_rng(0).integers(0, 255, (60, 90, 3), dtype=np.uint8)
    for phase, name in figures.COVER.values():
        if phase == "4b3":
            Image.fromarray(noise).save(folder / name)
    assert workspace.run("--stages", "figuras", "portada") == 0
    assert len(list((workspace.folder / "out").glob("*.png"))) == len(figures.FIGURES)
    exported = {path.name: path for path in (workspace.folder / "docs").glob("*.png")}
    assert set(exported) == set(figures.COVER)
    for name, (phase, original) in figures.COVER.items():
        source = (folder if phase == "4b3" else workspace.folder / "out") / original
        with Image.open(source) as before, Image.open(exported[name]) as after:
            assert before.size == after.size and after.mode == "P"
        assert exported[name].stat().st_size < 400 * 1024


def broken(workspace: Workspace, name: str, change: Callable[[Dict[str, Any]], object]) -> Workspace:
    """Copia de las corridas con el informe de una de ellas alterado."""
    folder = workspace.folder.parent / name
    shutil.copytree(workspace.folder, folder, ignore=shutil.ignore_patterns("out", "docs"))
    path = next((folder / "4b3/despachos").glob("*rrep100k_lag0h*.json"))
    content = json.loads(path.read_text(encoding="utf-8"))
    change(content)
    path.write_text(json.dumps(content), encoding="utf-8")
    return Workspace(folder)


@pytest.mark.parametrize("name, change, message", [
    ("otra_bateria", lambda c: c["identity"]["battery"].update(capacity_mwh=20.0), "otra batería"),
    ("otro_desfase", lambda c: c["identity"].update(info_lag_hours=6), "no corresponde"),
    ("no_suma", lambda c: c["summary"].update(ingreso_usd=1.0), "no suma"),
])
def test_runs_that_do_not_match_are_rejected(
    workspace: Workspace, capsys: pytest.CaptureFixture, name: str, change: Callable[[Dict[str, Any]], object],
    message: str,
) -> None:
    assert broken(workspace, name, change).run("--stages", "evaluacion") == 2
    assert message in capsys.readouterr().out


def test_missing_inputs_are_explained(workspace: Workspace, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    empty = Workspace(tmp_path)
    shutil.copy(workspace.folder / "supuestos.yaml", tmp_path)
    assert empty.run("--stages", "evaluacion") == 2 and "run_phase4b3.py" in capsys.readouterr().out
    (tmp_path / "4b3").mkdir()
    shutil.copy(workspace.folder / "4b3" / cli.CONTROL, tmp_path / "4b3")
    assert empty.run("--stages", "evaluacion") == 2 and "ejecute antes la fase" in capsys.readouterr().out
    assert empty.run("--stages", "figuras") == 2 and "ejecute antes la etapa 'evaluacion'" in capsys.readouterr().out
    assert cli.parse_args(["--stages", "portada", "evaluacion"]).stages == ["evaluacion", "portada"]
