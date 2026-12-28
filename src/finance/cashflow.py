"""Flujo de caja libre real de un proyecto BESS y sus métricas: VPN, TIR, payback y puntos de equilibrio.

Sin doble conteo
----------------
Al flujo entra el ingreso **bruto** de arbitraje y salen las compras de baterías **en el año en que ocurren**. El
desgaste en USD (``R_rep * Phi``) no aparece en ninguna fórmula: es el costo de oportunidad con que decide el despacho,
no una salida de caja. Con tasa cero y sin impuestos, degradación por calendario ni otros costos, las dos contabilidades
son la misma: el VPN del flujo iguala a los años por el neto con desgaste.

Convenciones
------------
* Año 0: toda la inversión. Años 1 a N: flujos al cierre de cada año. Todo en USD reales.
* La capacidad perdida reduce el ingreso y también las horas que se declaran para la potencia de suficiencia.
* Impuesto de primera categoría sobre EBITDA menos depreciación lineal; las pérdidas pasan a los años siguientes. En
  Chile los activos y las pérdidas tributarias se reajustan por inflación, por eso se tratan en términos reales.
* Al final se vende la vida que queda de la batería y de los demás equipos, y se rebaja lo que falte por depreciar.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Final, NamedTuple, Optional

import numpy as np
from scipy.optimize import brentq

from finance.assumptions import KWH_PER_MWH, Assumptions, CapacityRule, duration_h, injectable_hours
from finance.battery_plan import plan_battery, replacement_costs
from finance.profiles import Operation
from physics.battery import BatteryBESS

KW_PER_MW: Final[float] = 1000.0
MONTHS: Final[int] = 12


class Project(NamedTuple):
    """Un proyecto listo para evaluar.

    Attributes:
        operation: Operación observada de cada año, por MW.
        capacity_usd_kw_month: Pago por potencia con la batería nueva, por kW **instalado** y con todos sus descuentos.
        assumptions: Supuestos financieros.
        rule: Reglas del pago por potencia.
        battery: Batería simulada; fija la duración.
        power_mw: Tamaño; ``None`` es el de ``battery``. La energía conserva la duración.
        extra_cost_usd_yr: Otro costo fijo anual, por ejemplo la telemetría.
    """

    operation: Operation
    capacity_usd_kw_month: float
    assumptions: Assumptions
    rule: CapacityRule
    battery: BatteryBESS
    power_mw: Optional[float] = None
    extra_cost_usd_yr: float = 0.0

    @property
    def size_mw(self) -> float:
        """Potencia instalada [MW]."""
        return self.battery.power_max_mw if self.power_mw is None else self.power_mw

    @property
    def energy_kwh(self) -> float:
        """Energía nominal [kWh], con la duración de la batería simulada."""
        return self.size_mw * duration_h(self.battery) * KWH_PER_MWH

    @property
    def investment_usd(self) -> float:
        """Inversión inicial."""
        return self.assumptions.capex.usd_per_kw(self.battery) * self.size_mw * KW_PER_MW


class CashFlows(NamedTuple):
    """Flujos anuales [USD]. ``free`` va del año 0 al N; el resto, del 1 al N.

    Attributes:
        free: Flujo de caja libre después de impuestos.
        arbitrage: Ingreso bruto de arbitraje, ya sin lo perdido por indisponibilidad y capacidad.
        capacity: Ingreso por potencia de suficiencia.
        charges: Cargos por retiros.
        opex: Costos fijos.
        depreciation: Gasto tributario, no es caja.
        tax: Impuesto pagado.
        replacement: Compras de baterías.
        residual: Venta de la vida remanente, solo en el último año.
        usable: Capacidad media disponible, relativa a la nominal.
        bought: Capacidad comprada, relativa a la nominal.
    """

    free: np.ndarray
    arbitrage: np.ndarray
    capacity: np.ndarray
    charges: np.ndarray
    opex: np.ndarray
    depreciation: np.ndarray
    tax: np.ndarray
    replacement: np.ndarray
    residual: np.ndarray
    usable: np.ndarray
    bought: np.ndarray

    @property
    def ebitda(self) -> np.ndarray:
        """Ingresos menos costos de operación."""
        return np.asarray(self.arbitrage + self.capacity - self.charges - self.opex)


# ---------------------------------------------------------------------------
# Flujos
# ---------------------------------------------------------------------------
def tax_paid(result: np.ndarray, rate: np.ndarray, carryforward: bool) -> np.ndarray:
    """Impuesto de cada año sobre el resultado tributario; las pérdidas se imputan hacia adelante o se pierden."""
    tax, loss = np.empty_like(result), np.zeros(result.shape[:-1])
    for year in range(result.shape[-1]):
        base = result[..., year] - loss
        tax[..., year] = rate[year] * np.maximum(base, 0.0)
        if carryforward:
            loss = np.maximum(-base, 0.0)
    return tax


def depreciate(outlays: np.ndarray, life: int) -> np.ndarray:
    """Depreciación lineal de cada compra desde el año siguiente, ``(..., 0..N)`` -> ``(..., 1..N)``.

    El último año incluye lo que falte por depreciar, porque ahí se vende o se da de baja todo.
    """
    years = outlays.shape[-1] - 1
    total = np.cumsum(outlays, axis=-1)
    before = np.concatenate([np.zeros((*outlays.shape[:-1], life)), total], axis=-1)[..., : years + 1]
    expense = (total - before)[..., :-1] / life
    expense[..., -1] += total[..., -1] - expense.sum(axis=-1)
    return np.asarray(expense)


def cash_flows(project: Project) -> CashFlows:
    """Flujos de cada año; admite muchas trayectorias a la vez en los primeros ejes de ``project.operation``."""
    plan, battery, rule = project.assumptions, project.battery, project.rule
    age = np.arange(plan.years)
    life, gross, charged = (np.broadcast_to(values, (*np.shape(values)[:-1], plan.years)) for values in (
        project.operation.life_per_year, project.operation.gross_usd_mw_yr, project.operation.charged_mwh_mw_yr))
    state = plan_battery(life * plan.availability, plan)
    volume = plan.availability * (1.0 - plan.revenue_soh_elasticity * (1.0 - state.usable)) * project.size_mw
    arbitrage = gross * volume * (1.0 - plan.extra_losses) * (1.0 - plan.revenue_erosion) ** age
    charges = plan.withdrawal_charge_usd_mwh * charged * volume

    hours = injectable_hours(battery)
    new = float(rule.recognition(hours))
    recognized = rule.recognition(hours * state.usable) / new if new > 0.0 else np.zeros_like(state.usable)
    capacity = (project.capacity_usd_kw_month * MONTHS * KW_PER_MW * project.size_mw * recognized
                * rule.in_force(plan.calendar_years()))
    opex = np.full_like(arbitrage, plan.opex_usd_kw_yr * KW_PER_MW * project.size_mw + project.extra_cost_usd_yr)

    price = replacement_costs(plan) * project.energy_kwh
    replacement = state.bought * price
    others = plan.capex.power_usd_kw * KW_PER_MW * project.size_mw * max(1.0 - plan.years / plan.power_life_years, 0.0)
    residual = np.zeros_like(arbitrage)
    residual[..., -1] = plan.residual_realization * (state.remaining * price[-1] + others)

    first = np.full((*arbitrage.shape[:-1], 1), project.investment_usd)
    depreciation = depreciate(np.concatenate([first, replacement], axis=-1), plan.depreciation_years)
    operating = arbitrage + capacity - charges - opex
    tax = tax_paid(operating + residual - depreciation, plan.tax_rate(), plan.loss_carryforward)
    free = np.concatenate([-first, operating - tax - replacement + residual], axis=-1)
    return CashFlows(free, arbitrage, capacity, charges, opex, depreciation, tax, replacement, residual, state.usable,
                     state.bought)


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def npv(free: np.ndarray, rate: float) -> np.ndarray:
    """Valor presente neto de flujos del año 0 al N."""
    return np.asarray(np.asarray(free) @ (1.0 + rate) ** -np.arange(np.shape(free)[-1], dtype=np.float64))


def value(project: Project) -> np.ndarray:
    """VPN con la tasa de los supuestos."""
    return npv(cash_flows(project).free, project.assumptions.wacc)


def irr(free: np.ndarray) -> float:
    """TIR: la tasa que anula el VPN, entre -95 % y 100 %.

    Returns:
        ``nan`` si no existe en ese rango o si hay más de una: con reposiciones el flujo cambia de signo varias veces.
    """
    rates = np.linspace(-0.95, 1.0, 1951)
    pays = (1.0 + rates[:, None]) ** -np.arange(len(free), dtype=np.float64) @ np.asarray(free) >= 0.0
    crossings = np.flatnonzero(pays[:-1] != pays[1:])
    if crossings.size != 1:
        return float("nan")
    return float(brentq(lambda rate: float(npv(free, rate)), *rates[[crossings[0], crossings[0] + 1]], xtol=1e-12))


def discounted_payback(free: np.ndarray, rate: float) -> float:
    """Años hasta que el acumulado descontado deja de ser negativo **para siempre**; ``nan`` si no se recupera."""
    present = np.asarray(free) * (1.0 + rate) ** -np.arange(len(free), dtype=np.float64)
    total = np.cumsum(present)
    if total[-1] < 0.0:
        return float("nan")
    negative = np.flatnonzero(total < 0.0)
    last = int(negative[-1]) if negative.size else -1
    return 0.0 if last < 0 else last - float(total[last]) / float(present[last + 1])


def accounting_case(plan: Assumptions, replacement_usd_mwh: float) -> Assumptions:
    """El caso en que el flujo de caja y el neto con desgaste deben dar exactamente lo mismo.

    Tasa cero, sin impuestos, costos fijos, degradación por calendario ni pérdida de ingreso; la batería cuesta
    ``R_rep``, se repone justo al consumir su vida por ciclos y la que sobra se vende a su valor.
    """
    unit = replacement_usd_mwh / KWH_PER_MWH
    return replace(
        plan, wacc=0.0, availability=1.0, capex=plan.capex._replace(power_usd_kw=0.0, energy_usd_kwh=unit),
        opex_usd_kw_yr=0.0, scheme="bullet", soh_min=1.0 - plan.soh_loss_per_life, calendar_loss=0.0,
        final_years_without_replacement=0, replacement_usd_kwh=unit, replacement_decline=0.0,
        revenue_soh_elasticity=0.0, residual_realization=1.0, withdrawal_charge_usd_mwh=0.0, extra_losses=0.0,
        revenue_erosion=0.0, tax_rates=((plan.first_year, 0.0),))


# ---------------------------------------------------------------------------
# Puntos de equilibrio
# ---------------------------------------------------------------------------
def _root(gap: Callable[[float], float], start: float) -> float:
    """Raíz de una función decreciente y positiva en 0."""
    top = start
    while gap(top) > 0.0:
        top *= 2.0
        if top > 1e12:
            raise ValueError("No hay punto de equilibrio.")
    return float(brentq(gap, 0.0, top, xtol=1e-9, rtol=1e-12))


def breakeven_capex(project: Project) -> float:
    """Inversión total por kWh nominal que anula el VPN; las reposiciones futuras conservan su costo.

    Returns:
        ``nan`` si el proyecto no se paga ni con inversión inicial cero.
    """
    plan = project.assumptions

    def gap(usd_per_kwh: float) -> float:
        capex = plan.capex.scaled_to(usd_per_kwh, project.battery)
        return float(value(project._replace(assumptions=replace(plan, capex=capex))))

    return float("nan") if gap(0.0) < 0.0 else _root(gap, 100.0)


def breakeven_capacity(project: Project) -> float:
    """Pago por potencia que anula el VPN [USD por kW-mes instalado]; 0 si no hace falta."""
    def gap(usd_kw_month: float) -> float:
        return -float(value(project._replace(capacity_usd_kw_month=usd_kw_month)))

    return 0.0 if gap(0.0) <= 0.0 else _root(gap, 10.0)


def affordable_cost(project: Project, reference: Any) -> float:
    """Costo fijo anual adicional que deja el VPN igual a ``reference`` [USD/año]; 0 si ya es menor."""
    def gap(usd_yr: float) -> float:
        return float(value(project._replace(extra_cost_usd_yr=project.extra_cost_usd_yr + usd_yr))) - float(reference)

    return 0.0 if gap(0.0) <= 0.0 else _root(gap, 1e4)
