"""Tablas de la Fase 5: ¿se paga una batería de 10 MW / 40 MWh en el SEN, y con qué ingresos?

Parte de las corridas ya guardadas de las fases 4A, 4B.1 y 4B.3, sin resolver ningún MILP, y de los supuestos de
``configs/phase5_finance.yaml``.

Convenciones
------------
* Todo en USD reales de un proyecto de 10 MW, salvo que la columna diga otra cosa.
* ``haircut`` es la fracción de la ventaja del MPC sobre el day-ahead que **no** se materializa: con 0 se cree todo el
  backtest y con 1 se vuelve al ``ensemble``. El MPC, también con 1 h de desfase, vio el CMg definitivo.
* ``pago`` es por kW-mes **instalado**, ya con todos los descuentos. ``regulado`` es el que resulta hoy de la normativa.
* ``sma_7d`` y ``techo_15min`` son referencias: aparecen solo en la tabla comparativa.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any, Dict, Final, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analyze_phase4a_diagnostics import NODES, short, show
from backtest.baseline_runs import HELD, ORACLE
from backtest.diagnostics import WINDOWS, Span
from backtest.model_selection import HOLDOUT
from backtest.run_store import load_report, run_files
from finance.assumptions import CAPEX_CASES, SCHEMES, Assumptions, Study, assumption_rows, duration_h, injectable_hours
from finance.cashflow import (
    Project,
    accounting_case,
    affordable_cost,
    breakeven_capacity,
    breakeven_capex,
    cash_flows,
    discounted_payback,
    irr,
    npv,
    value,
)
from finance.profiles import REGIMES, STRESS, Profile, annualize, quarterly, sampled, steady, with_haircut
from finance.risk import FACTORS, SAMPLINGS, Swing, distribution, draw_quarters, liquidity, ranked, swing
from physics.battery import BatteryBESS

DAY_AHEAD, HOURLY_DELAY, REAL_TIME = "ensemble", "mpc_1h", "mpc_15min"
STRATEGIES: Final[Tuple[str, ...]] = (DAY_AHEAD, HOURLY_DELAY, REAL_TIME)
REFERENCES: Final[Tuple[str, ...]] = ("sma_7d", "techo_15min")  # nunca un caso de inversión
RREPS: Final[Tuple[float, ...]] = (100_000.0, 300_000.0)
YEAR_DAYS: Final[float] = 365.0
MUSD: Final[float] = 1e-6

Row = Dict[str, Any]
Tables = Dict[str, pd.DataFrame]
Key = Tuple[str, float, str]


class EvaluationError(RuntimeError):
    """Falta una corrida o no corresponde a la batería y los parámetros que se evalúan."""


class Source(NamedTuple):
    """Dónde está guardada la operación de una estrategia."""

    phase: str
    lag: int
    resolution: str
    model: str
    span: Span


class Run(NamedTuple):
    """Una corrida guardada."""

    daily: pd.DataFrame
    summary: Dict[str, Any]
    stem: str


def sources(controller: str) -> Dict[str, Source]:
    """Estrategia -> corrida. ``controller`` es el MPC elegido antes del holdout en la Fase 4B.3."""
    long = WINDOWS["861d"]
    return {
        DAY_AHEAD: Source("4b1", 0, HELD, "ensemble", HOLDOUT),
        HOURLY_DELAY: Source("4b3", 1, "15min", controller, HOLDOUT),
        REAL_TIME: Source("4b3", 0, "15min", controller, HOLDOUT),
        "sma_7d": Source("4a", 0, "15min", "sma_7d", long),
        "techo_15min": Source("4a", 0, "15min", ORACLE, long),
    }


def load_run(folder: Path, node: str, rrep: float, source: Source, battery: BatteryBESS) -> Run:
    """Lee una corrida y comprueba que sea la pedida, con la misma batería y sumas conciliadas.

    Raises:
        EvaluationError: No existe, es de otra batería o desgaste, o su serie diaria no suma lo que dice su informe.
    """
    first, last = (f"{day:%Y%m%d}" for day in source.span)
    stem = (f"{node}_{first}_{last}_nmc_xu2018_rrep{rrep / 1e3:.0f}k_lag{source.lag}h_"
            f"{source.resolution.replace('->', '-to-')}_{source.model}")
    files = run_files(folder, stem)
    report = load_report(files.json)
    if report is None or not files.daily.is_file():
        raise EvaluationError(f"No existe {files.json}: ejecute antes la fase {source.phase}.")
    identity = report["identity"]
    physical = ("power_max_mw", "discharge_power_max_mw", "capacity_mwh", "eta_charge", "eta_discharge", "soc_min_frac",
                "soc_max_frac")
    if any(identity["battery"][name] != getattr(battery, name) for name in physical):
        raise EvaluationError(f"{stem} se simuló con otra batería.")
    if (identity["degradation"]["replacement_cost_usd_per_mwh"], identity["info_lag_hours"], identity["model"]) != (
            rrep, source.lag, source.model):
        raise EvaluationError(f"{stem} no corresponde a los parámetros de su nombre.")
    daily, summary = pd.read_parquet(files.daily).set_index("date"), report["summary"]
    for column, total in (("ingreso_usd", summary["ingreso_usd"]), ("desgaste_usd", summary["desgaste_usd"])):
        if abs(float(daily[column].sum()) - total) > 1e-4:
            raise EvaluationError(f"{stem}: la serie diaria de {column} no suma lo que dice su informe.")
    return Run(daily, summary, stem)


@dataclass(frozen=True)
class Evaluation:
    """Todo lo necesario para evaluar cualquier caso.

    Attributes:
        study: Supuestos.
        battery: Batería simulada.
        runs: ``(barra, R_rep, estrategia)`` -> corrida.
        profiles: ``(barra, R_rep, estrategia, régimen)`` -> operación anualizada.
    """

    study: Study
    battery: BatteryBESS
    runs: Dict[Key, Run]
    profiles: Dict[Tuple[str, float, str, str], Profile]

    @property
    def rrep(self) -> float:
        """Desgaste que vio el despacho en el caso central."""
        return float(self.study.central["r_rep_usd_mwh"])

    @property
    def regime(self) -> str:
        """Régimen de precios del caso central."""
        return str(self.study.central["regimen"])

    def paid(self, node: str) -> float:
        """Pago por potencia que resulta de la normativa, por kW-mes instalado."""
        return self.study.capacity.payment(short(node), self.battery)

    def profile(self, node: str, strategy: str, regime: Optional[str] = None, haircut: float = 0.0,
                rrep: Optional[float] = None) -> Profile:
        """Operación de una estrategia, con la ventaja sobre el day-ahead recortada."""
        cost, span = rrep or self.rrep, regime or self.regime
        own = self.profiles[node, cost, strategy, span]
        return with_haircut(self.profiles[node, cost, DAY_AHEAD, span], own, haircut) if haircut else own

    def project(self, node: str, strategy: str, regime: Optional[str] = None, haircut: float = 0.0,
                paid: Optional[float] = None, plan: Optional[Assumptions] = None,
                rrep: Optional[float] = None) -> Project:
        """Proyecto que repite el perfil observado todos los años; sin ``paid`` cobra el pago regulado."""
        return Project(steady(self.profile(node, strategy, regime, haircut, rrep)),
                       self.paid(node) if paid is None else paid, plan or self.study.base, self.study.capacity,
                       self.battery)

    def central(self, node: str) -> Project:
        """Caso central del tornado."""
        return self.project(node, str(self.study.central["estrategia"]), haircut=self.study.haircut)


def build_evaluation(study: Study, battery: BatteryBESS, folders: Dict[str, Path], controller: str) -> Evaluation:
    """Lee las corridas y anualiza cada régimen."""
    runs: Dict[Key, Run] = {}
    for (strategy, source), node, rrep in product(sources(controller).items(), NODES, RREPS):
        runs[node, rrep, strategy] = load_run(folders[source.phase], node, rrep, source, battery)
    profiles = {(*key, name): annualize(run.daily, span, battery, key[1])
                for key, run in runs.items() for name, span in REGIMES.items()}
    return Evaluation(study, battery, runs, profiles)


def investment_cases(evaluation: Evaluation) -> List[Tuple[str, float]]:
    """Estrategias que se evalúan como inversión, con el recorte de la ventaja del MPC."""
    return [(DAY_AHEAD, 0.0), (HOURLY_DELAY, 0.0), (REAL_TIME, evaluation.study.haircut), (REAL_TIME, 0.0)]


def label_of(strategy: str, haircut: float) -> str:
    """``mpc_15min -50%`` si se recorta la ventaja."""
    return strategy + (f" -{100.0 * haircut:.0f}%" if haircut else "")


# ---------------------------------------------------------------------------
# Tablas
# ---------------------------------------------------------------------------
def table_reconciliation(evaluation: Evaluation) -> pd.DataFrame:
    """Del ingreso bruto al neto con desgaste, y prueba de que el flujo de caja no lo cuenta dos veces."""
    battery, rows = evaluation.battery, []
    for node, rrep, strategy in product(NODES, RREPS, STRATEGIES):
        run, own = evaluation.runs[node, rrep, strategy], evaluation.profile(node, strategy, "517d", rrep=rrep)
        plan = accounting_case(evaluation.study.base, rrep)
        cash = float(value(evaluation.project(node, strategy, "517d", paid=0.0, plan=plan, rrep=rrep)))
        accrued = plan.years * own.net_usd_mw_yr * battery.power_max_mw
        rows.append({
            "node": node, "rrep": rrep, "estrategia": strategy, "dias": own.days, "horas": own.hours,
            "bruto_usd": run.summary["ingreso_usd"], "desgaste_usd": run.summary["desgaste_usd"],
            "neto_usd": run.summary["neto_usd"], "bruto_usd_mw_yr": own.gross_usd_mw_yr,
            "desgaste_usd_mw_yr": own.wear_usd_mw_yr, "neto_usd_mw_yr": own.net_usd_mw_yr,
            "neto_guardado_usd_mw_yr": run.summary["neto_usd_mw_yr"],
            "vpn_contable_usd": cash, "anios_por_neto_usd": accrued, "residuo_usd": cash - accrued,
        })
    return pd.DataFrame(rows)


def table_profiles(evaluation: Evaluation) -> pd.DataFrame:
    """Operación anualizada de cada caso y régimen, cada uno con sus propias horas."""
    rows = []
    for node, rrep, regime in product(NODES, RREPS, REGIMES):
        cases = [(name, 0.0) for name in (*REFERENCES[:1], *STRATEGIES, *REFERENCES[1:])]
        cases += [(REAL_TIME, cut) for cut in evaluation.study.grids["telemetria.haircut"] if 0.0 < cut < 1.0]
        for strategy, haircut in cases:
            own = evaluation.profile(node, strategy, regime, haircut, rrep)
            rows.append({"node": node, "rrep": rrep, "regimen": regime, "estrategia": strategy, "haircut": haircut,
                         **own._asdict(), "neto_usd_mw_yr": own.net_usd_mw_yr,
                         "margen_usd_mwh": own.gross_usd_mw_yr / own.discharged_mwh_mw_yr})
    return pd.DataFrame(rows)


def metrics(project: Project) -> Row:
    """VPN, TIR y payback de un proyecto."""
    free = cash_flows(project).free
    return {"vpn_usd": float(npv(free, project.assumptions.wacc)), "tir": irr(free),
            "payback_anios": discounted_payback(free, project.assumptions.wacc)}


def table_energy_only(evaluation: Evaluation) -> pd.DataFrame:
    """¿Se paga solo con arbitraje? Incluye qué inversión o qué pago por potencia lo haría viable."""
    rows, rates = [], evaluation.study.grids["proyecto.wacc_real"]
    for node, regime, (strategy, haircut), scheme in product(
            NODES, REGIMES, investment_cases(evaluation), SCHEMES):
        plan = replace(evaluation.study.base, scheme=scheme)
        project = evaluation.project(node, strategy, regime, haircut, 0.0, plan)
        row: Row = {"node": node, "regimen": regime, "estrategia": strategy, "haircut": haircut, "esquema": scheme,
                    "solo_sensibilidad": regime == STRESS, **metrics(project)}
        for rate in rates:
            at_rate = project._replace(assumptions=replace(plan, wacc=rate))
            row[f"capex_max_usd_kwh_{100 * rate:.0f}pct"] = breakeven_capex(at_rate)
            row[f"potencia_min_usd_kw_mes_{100 * rate:.0f}pct"] = breakeven_capacity(at_rate)
        rows.append({**row, "pago_regulado_usd_kw_mes": evaluation.paid(node),
                     "capex_base_usd_kwh": plan.capex.usd_per_kwh(evaluation.battery)})
    return pd.DataFrame(rows)


def table_stacking(evaluation: Evaluation) -> pd.DataFrame:
    """VPN con arbitraje más potencia, para cada pago, inversión, estrategia y régimen."""
    rows = []
    for node, regime, (strategy, haircut) in product(NODES, REGIMES, investment_cases(evaluation)):
        payments = [("regulado", evaluation.paid(node))]
        payments += [(f"{paid:g}", float(paid)) for paid in evaluation.study.grids["potencia.pago_efectivo_usd_kw_mes"]]
        for (name, paid), case in product(payments, CAPEX_CASES):
            plan = replace(evaluation.study.base, capex=evaluation.study.capex[case])
            result = metrics(evaluation.project(node, strategy, regime, haircut, paid, plan))
            rows.append({"node": node, "regimen": regime, "estrategia": strategy, "haircut": haircut, "pago": name,
                         "pago_usd_kw_mes": paid, "capex": case,
                         "capex_usd_kwh": plan.capex.usd_per_kwh(evaluation.battery), **result,
                         "viable": result["vpn_usd"] >= 0.0})
    return pd.DataFrame(rows)


def table_frontier(evaluation: Evaluation) -> pd.DataFrame:
    """Inversión máxima que se paga con cada pago por potencia; vacía si no alcanza ni con inversión cero."""
    top = max(evaluation.study.grids["potencia.pago_efectivo_usd_kw_mes"])
    return pd.DataFrame([
        {"node": node, "estrategia": strategy, "haircut": haircut, "pago_usd_kw_mes": paid,
         "capex_max_usd_kwh": breakeven_capex(evaluation.project(node, strategy, haircut=haircut, paid=float(paid)))}
        for node, (strategy, haircut), paid in product(NODES, investment_cases(evaluation), range(int(top) + 1))])


def table_telemetry(evaluation: Evaluation) -> pd.DataFrame:
    """Cuánto vale, en VPN, ver el precio a tiempo: lo máximo que se puede gastar en telemetría y nowcast."""
    rows, grids = [], evaluation.study.grids
    for node, regime, strategy, haircut, size in product(
            NODES, REGIMES, (HOURLY_DELAY, REAL_TIME), grids["telemetria.haircut"], grids["telemetria.tamanos_mw"]):
        plain = float(value(evaluation.project(node, DAY_AHEAD, regime)._replace(power_mw=float(size))))
        project = evaluation.project(node, strategy, regime, haircut)._replace(power_mw=float(size))
        rows.append({"node": node, "regimen": regime, "estrategia": strategy, "haircut": haircut, "potencia_mw": size,
                     "delta_vpn_usd": float(value(project)) - plain,
                     "costo_anual_maximo_usd": affordable_cost(project, plain)})
    return pd.DataFrame(rows)


def swings(evaluation: Evaluation, node: str) -> List[Swing]:
    """Efecto de cada factor sobre el VPN del caso central de una barra."""
    study, central = evaluation.study, evaluation.central(node)
    strategy = str(study.central["estrategia"])
    out = [swing("Inversión inicial", {
        f"{capex.usd_per_kwh(evaluation.battery):.0f} USD/kWh": central._replace(
            assumptions=replace(central.assumptions, capex=capex))
        for capex in (study.capex["alto"], study.capex["bajo"])})]
    out.append(swing("Régimen de precios", {
        regime: evaluation.project(node, strategy, regime, study.haircut) for regime in ("2025S2+2026S1", STRESS)}))
    out.append(swing("Ventaja del MPC que se pierde", {
        f"{100 * cut:.0f} %": evaluation.project(node, strategy, haircut=cut)
        for cut in reversed(study.ranges["telemetria.haircut"])}))
    out.append(swing("Reposición de la batería", {
        scheme: central._replace(assumptions=replace(central.assumptions, scheme=scheme)) for scheme in SCHEMES}))
    years = study.grids["proyecto.vida_anios"]
    out.append(swing("Vida del proyecto", {
        f"{year} años": central._replace(assumptions=replace(central.assumptions, years=int(year)))
        for year in (years[0], years[-1])}))
    out += [swing(factor.name, {factor.label(central, end): factor.change(central, end) for end in study.ranges[name]})
            for name, factor in FACTORS.items()]
    return ranked(out)


def table_tornado(evaluation: Evaluation) -> pd.DataFrame:
    """Sensibilidad de a un factor."""
    rows = []
    for node in NODES:
        middle = float(value(evaluation.central(node)))
        rows += [{"node": node, "orden": place, "factor": item.factor, "extremo_a": item.low_label,
                  "extremo_b": item.high_label, "vpn_central_usd": middle, "vpn_a_usd": item.low,
                  "vpn_b_usd": item.high, "amplitud_usd": item.width,
                  "cambia_de_signo": min(item.low, item.high) < 0.0 < max(item.low, item.high)}
                 for place, item in enumerate(swings(evaluation, node))]
    return pd.DataFrame(rows)


def table_simulation(evaluation: Evaluation) -> pd.DataFrame:
    """Distribución del VPN armando los años futuros con los seis trimestres observados."""
    study, rows = evaluation.study, []
    seed, paths = study.simulation["semilla"], study.simulation["trayectorias"]
    for sampling in SAMPLINGS:
        picks: Optional[np.ndarray] = None
        for node, (strategy, haircut) in product(NODES, investment_cases(evaluation)):
            own, plain = (quarterly(evaluation.runs[node, evaluation.rrep, name].daily, HOLDOUT, evaluation.battery,
                                    evaluation.rrep) for name in (strategy, DAY_AHEAD))
            blocks = {name: with_haircut(plain[name], own[name], haircut) for name in own}
            if picks is None:
                picks = draw_quarters(seed, paths, study.base.years, len(blocks), sampling)
            for name, paid in (("sin potencia", 0.0), ("regulado", evaluation.paid(node))):
                project = Project(sampled(blocks, picks), paid, study.base, study.capacity, evaluation.battery)
                rows.append({"muestreo": sampling, "node": node, "estrategia": strategy, "haircut": haircut,
                             "pago": name, "trayectorias": paths, **distribution(value(project))})
    return pd.DataFrame(rows)


def table_wear_price(evaluation: Evaluation) -> pd.DataFrame:
    """¿El desgaste que ve el despacho es coherente con lo que cuesta reponer la batería?"""
    rows = []
    for node, (strategy, haircut), scheme, unit, rrep in product(
            NODES, investment_cases(evaluation), SCHEMES, (100.0, 300.0), RREPS):
        plan = replace(evaluation.study.base, scheme=scheme, replacement_usd_kwh=unit)
        project = evaluation.project(node, strategy, haircut=haircut, plan=plan, rrep=rrep)
        flows, own = cash_flows(project), evaluation.profile(node, strategy, haircut=haircut, rrep=rrep)
        years = np.flatnonzero(flows.bought) + 1
        rows.append({"node": node, "estrategia": strategy, "haircut": haircut, "esquema": scheme,
                     "costo_reposicion_usd_kwh": unit, "rrep_despacho": rrep, "vpn_usd": float(value(project)),
                     "efc_por_anio": own.efc_per_year, "vida_por_ciclos_pct_anual": 100.0 * own.life_per_year,
                     "primera_compra_anio": int(years[0]) if years.size else None,
                     "capacidad_comprada": float(flows.bought.sum()), "capacidad_media": float(flows.usable.mean())})
    return pd.DataFrame(rows)


def table_lifetimes(evaluation: Evaluation) -> pd.DataFrame:
    """VPN con 10, 15 y 20 años y ambos esquemas de reposición, con el pago por potencia regulado."""
    rows = []
    for node, (strategy, haircut), years, scheme in product(
            NODES, investment_cases(evaluation), evaluation.study.grids["proyecto.vida_anios"], SCHEMES):
        plan = replace(evaluation.study.base, years=int(years), scheme=scheme)
        project = evaluation.project(node, strategy, haircut=haircut, plan=plan)
        flows = cash_flows(project)
        rows.append({"node": node, "estrategia": strategy, "haircut": haircut, "anios": years, "esquema": scheme,
                     **metrics(project), "reposicion_usd": float(flows.replacement.sum()),
                     "valor_residual_usd": float(flows.residual.sum())})
    return pd.DataFrame(rows)


def table_liquidity(evaluation: Evaluation) -> pd.DataFrame:
    """Riesgo de cola y capital de trabajo, con los 517 días en el orden en que ocurrieron."""
    base, power, rows = evaluation.study.base, evaluation.battery.power_max_mw, []
    fixed = base.opex_usd_kw_yr * 1000.0 * power / YEAR_DAYS
    for node, strategy in product(NODES, STRATEGIES):
        daily = evaluation.runs[node, evaluation.rrep, strategy].daily
        for name, paid in (("sin potencia", 0.0), ("regulado", evaluation.paid(node))):
            income = paid * 12.0 * 1000.0 * power / YEAR_DAYS
            rows.append({"node": node, "estrategia": strategy, "pago": name,
                         **liquidity(daily, fixed - income, power)})
    return pd.DataFrame(rows)


def table_comparison(evaluation: Evaluation) -> pd.DataFrame:
    """Todas las estrategias en el mismo plano; las referencias no son casos de inversión."""
    rows = []
    for node, regime, strategy in product(NODES, REGIMES, (REFERENCES[0], *STRATEGIES, REFERENCES[1])):
        own = evaluation.profile(node, strategy, regime)
        rows.append({"node": node, "regimen": regime, "estrategia": strategy,
                     "es_caso_de_inversion": strategy in STRATEGIES, "bruto_usd_mw_yr": own.gross_usd_mw_yr,
                     "neto_usd_mw_yr": own.net_usd_mw_yr,
                     "vpn_sin_potencia_usd": float(value(evaluation.project(node, strategy, regime, paid=0.0))),
                     "vpn_regulado_usd": float(value(evaluation.project(node, strategy, regime)))})
    return pd.DataFrame(rows)


def table_cash_flows(evaluation: Evaluation) -> pd.DataFrame:
    """Flujo de caja año a año del caso central, para auditarlo."""
    rows = []
    for node in NODES:
        project = evaluation.central(node)
        flows, plan = cash_flows(project), project.assumptions
        rows.append({"node": node, "anio": 0, "flujo_libre_usd": float(flows.free[0])})
        for year in range(plan.years):
            rows.append({
                "node": node, "anio": year + 1, "anio_calendario": plan.first_year + year,
                "arbitraje_usd": flows.arbitrage[year], "potencia_usd": flows.capacity[year],
                "cargos_usd": -flows.charges[year], "opex_usd": -flows.opex[year], "ebitda_usd": flows.ebitda[year],
                "depreciacion_usd": -flows.depreciation[year], "impuesto_usd": -flows.tax[year],
                "reposicion_usd": -flows.replacement[year], "valor_residual_usd": flows.residual[year],
                "flujo_libre_usd": float(flows.free[year + 1]), "capacidad_media": flows.usable[year],
            })
    return pd.DataFrame(rows)


def report_tables(evaluation: Evaluation) -> Tables:
    """Nombre de archivo -> tabla."""
    return {
        "f01_conciliacion": table_reconciliation(evaluation),
        "f02_operacion_por_regimen": table_profiles(evaluation),
        "f03_solo_arbitraje": table_energy_only(evaluation),
        "f04_arbitraje_y_potencia": table_stacking(evaluation),
        "f05_valor_telemetria": table_telemetry(evaluation),
        "f06_tornado": table_tornado(evaluation),
        "f07_montecarlo": table_simulation(evaluation),
        "f08_desgaste_y_reposicion": table_wear_price(evaluation),
        "f09_vida_y_esquema": table_lifetimes(evaluation),
        "f10_liquidez": table_liquidity(evaluation),
        "f11_comparacion": table_comparison(evaluation),
        "f12_flujo_caso_central": table_cash_flows(evaluation),
        "f13_supuestos": pd.DataFrame(assumption_rows(evaluation.study)),
        "f14_frontera_de_viabilidad": table_frontier(evaluation),
    }


def observed_inputs(evaluation: Evaluation) -> Row:
    """Datos observados que usa la fase, aparte de los supuestos."""
    battery = evaluation.battery
    return {
        "bateria": {"potencia_mw": battery.power_max_mw, "energia_nominal_mwh": battery.capacity_mwh,
                    "duracion_nominal_h": duration_h(battery), "horas_inyectables": injectable_hours(battery),
                    "eficiencia_ida_y_vuelta": battery.eta_charge * battery.eta_discharge,
                    "soc_min_frac": battery.soc_min_frac, "soc_max_frac": battery.soc_max_frac},
        "corridas": sorted(run.stem for run in evaluation.runs.values()),
        "regimenes": {name: [day.isoformat() for day in span] for name, span in REGIMES.items()},
    }


# ---------------------------------------------------------------------------
# Consola
# ---------------------------------------------------------------------------
def _millions(values: Sequence[float]) -> List[str]:
    return [f"{number * MUSD:+.2f}" for number in values]


def _or_dash(values: Sequence[float], form: str = "{:.1f}", scale: float = 1.0) -> List[str]:
    return ["—" if pd.isna(number) else form.format(number * scale) for number in values]


def _case(table: pd.DataFrame) -> Row:
    return {"barra": table["node"].map(short),
            "estrategia": [label_of(*pair) for pair in zip(table["estrategia"], table["haircut"])]}


def print_report(tables: Tables, evaluation: Evaluation) -> None:
    """Tablas principales. VPN en millones de USD para 10 MW; tasa real de los supuestos."""
    base, battery = evaluation.study.base, evaluation.battery
    print(f"\nBatería de {battery.power_max_mw:g} MW y {battery.capacity_mwh:g} MWh nominales, "
          f"{duration_h(battery):g} h; inyecta {injectable_hours(battery):.2f} h.\n"
          f"Inversión base: {base.capex.usd_per_kw(battery):.0f} USD/kW, "
          f"{base.capex.usd_per_kwh(battery):.1f} USD/kWh. Tasa real {100 * base.wacc:.0f} %, {base.years} años, "
          f"reposición '{base.scheme}'.")
    print("Pago por potencia que resulta de la normativa [USD/kW-mes instalado]: "
          + ", ".join(f"{short(node)} {evaluation.paid(node):.2f}" for node in NODES))
    table = tables["f01_conciliacion"]
    show("CONCILIACIÓN, 517 días: bruto - desgaste = neto de 4B.3 [miles USD/MW-año], y flujo contable", pd.DataFrame({
        "barra": table["node"].map(short), "R_rep": (table["rrep"] / 1e3).map("{:.0f}k".format),
        "estrategia": table["estrategia"], "bruto": (table["bruto_usd_mw_yr"] / 1e3).map("{:.1f}".format),
        "desgaste": (table["desgaste_usd_mw_yr"] / 1e3).map("{:.1f}".format),
        "neto": (table["neto_usd_mw_yr"] / 1e3).map("{:.1f}".format),
        "dif. con 4B": (table["neto_usd_mw_yr"] - table["neto_guardado_usd_mw_yr"]).map("{:.0e}".format),
        "VPN contable - N x neto, USD": table["residuo_usd"].map("{:.0e}".format)}))
    table = tables["f03_solo_arbitraje"]
    table = table[(table["esquema"] == base.scheme)]
    show("SOLO ARBITRAJE: sin pago por potencia", pd.DataFrame({
        **_case(table), "régimen": table["regimen"], "VPN, MUSD": _millions(table["vpn_usd"]),
        "TIR, %": _or_dash(table["tir"], scale=100.0),
        **{f"CAPEX máx. al {rate} %": _or_dash(table[f"capex_max_usd_kwh_{rate}pct"], "{:.0f}") for rate in (6, 8, 10)},
        "potencia mín. al 8 %": _or_dash(table["potencia_min_usd_kw_mes_8pct"])}))
    table = tables["f04_arbitraje_y_potencia"]
    table = table[(table["regimen"] == evaluation.regime) & (table["capex"] != "")]
    wide = table.assign(texto=_millions(table["vpn_usd"]), caso=[label_of(*pair) for pair in zip(
        table["estrategia"], table["haircut"])]).pivot_table(
        index=["node", "caso", "capex"], columns="pago", values="texto", aggfunc="first", sort=False).reset_index()
    show("ARBITRAJE + POTENCIA: VPN en MUSD según pago [USD/kW-mes instalado] e inversión", wide.assign(
        node=wide["node"].map(short)).rename_axis(columns=None))
    table = tables["f05_valor_telemetria"]
    table = table[table["regimen"] == evaluation.regime]
    show("VALOR DE LA TELEMETRÍA EN VPN, frente al day-ahead", pd.DataFrame({
        "barra": table["node"].map(short), "estrategia": table["estrategia"],
        "haircut": (100 * table["haircut"]).map("{:.0f} %".format), "MW": table["potencia_mw"],
        "VPN adicional, MUSD": _millions(table["delta_vpn_usd"]),
        "costo anual máximo, miles USD": (table["costo_anual_maximo_usd"] / 1e3).map("{:.0f}".format)}))
    table = tables["f06_tornado"]
    show("TORNADO del caso central (los 12 factores mayores)", pd.DataFrame({
        "barra": table["node"].map(short), "factor": table["factor"],
        "extremos": table["extremo_a"] + " / " + table["extremo_b"],
        "VPN central": _millions(table["vpn_central_usd"]), "VPN a": _millions(table["vpn_a_usd"]),
        "VPN b": _millions(table["vpn_b_usd"]),
        "cambia de signo": table["cambia_de_signo"].map({True: "sí", False: ""})})[table["orden"] < 12])
    table = tables["f07_montecarlo"]
    show("MONTE CARLO: VPN en MUSD con los seis trimestres observados", pd.DataFrame({
        "muestreo": table["muestreo"], **_case(table), "pago": table["pago"], "P10": _millions(table["p10"]),
        "P50": _millions(table["p50"]), "P90": _millions(table["p90"]),
        "P(VPN>0), %": (100 * table["prob_vpn_positivo"]).map("{:.0f}".format)}))
    table = tables["f08_desgaste_y_reposicion"]
    wide = table.assign(texto=_millions(table["vpn_usd"]), caso=[label_of(*pair) for pair in zip(
        table["estrategia"], table["haircut"])], despacho=(table["rrep_despacho"] / 1e3).map("R_rep {:.0f}k".format))
    wide = wide.pivot_table(index=["node", "caso", "esquema", "costo_reposicion_usd_kwh"], columns="despacho",
                            values="texto", aggfunc="first", sort=False).reset_index()
    show("COHERENCIA R_rep - REPOSICIÓN: VPN en MUSD según el desgaste que vio el despacho", wide.assign(
        node=wide["node"].map(short)).rename_axis(columns=None))
    table = tables["f09_vida_y_esquema"]
    wide = table.assign(texto=_millions(table["vpn_usd"]), caso=[label_of(*pair) for pair in zip(
        table["estrategia"], table["haircut"])], plan=table["anios"].astype(str) + " años " + table["esquema"])
    wide = wide.pivot_table(index=["node", "caso"], columns="plan", values="texto", aggfunc="first",
                            sort=False).reset_index()
    show("VIDA DEL PROYECTO Y ESQUEMA DE REPOSICIÓN: VPN en MUSD con el pago regulado", wide.assign(
        node=wide["node"].map(short)).rename_axis(columns=None))
    table = tables["f10_liquidez"]
    show("LIQUIDEZ con los 517 días observados, 10 MW", pd.DataFrame({
        "barra": table["node"].map(short), "estrategia": table["estrategia"], "pago": table["pago"],
        "CVaR90 neto": table["cvar90_neto_usd_mw_dia"].map("{:.0f}".format),
        "CVaR90 caja": table["cvar90_caja_usd_mw_dia"].map("{:.0f}".format),
        "días < 0, %": table["dias_caja_negativa_pct"].map("{:.0f}".format),
        "racha, días": table["racha_negativa_dias"], "peor trimestre": table["peor_trimestre"],
        "caja de ese trimestre, miles USD/año": (table["peor_trimestre_usd_anual"] / 1e3).map("{:.0f}".format),
        "capital de trabajo, miles USD": (table["capital_de_trabajo_usd"] / 1e3).map("{:.1f}".format)}))
    table = tables["f11_comparacion"]
    table = table[table["regimen"] == evaluation.regime]
    show("COMPARACIÓN (sma_7d y techo son referencias, no casos de inversión)", pd.DataFrame({
        "barra": table["node"].map(short), "estrategia": table["estrategia"],
        "bruto, miles USD/MW-año": (table["bruto_usd_mw_yr"] / 1e3).map("{:.1f}".format),
        "VPN sin potencia": _millions(table["vpn_sin_potencia_usd"]),
        "VPN con pago regulado": _millions(table["vpn_regulado_usd"])}))
