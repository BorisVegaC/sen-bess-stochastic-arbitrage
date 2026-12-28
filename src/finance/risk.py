"""Riesgo del proyecto: sensibilidad de a un factor, simulación con los trimestres observados y liquidez.

Qué mide la simulación
----------------------
Solo hay seis trimestres observados, así que ninguna simulación con ellos conoce la cola de 15 años. Se informan dos
muestreos y la diferencia entre ambos es el mensaje:

* ``simple``: cada trimestre futuro es uno de los seis, al azar. En una vida de 15 años hay 60 sorteos, buenos y malos
  se compensan y el rango queda angosto. Mide la variación entre años, no la duda sobre el régimen.
* ``doble``: antes de eso, cada trayectoria sortea con reposición **qué** seis trimestres son los suyos. Agrega la
  incertidumbre de haber visto solo seis. Es el rango que corresponde citar.

En ambos los trimestres son intercambiables: no se imponen estaciones, porque de cada una hay a lo más dos casos.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Dict, Final, List, Mapping, NamedTuple, Tuple

import numpy as np
import pandas as pd

from backtest.metrics import max_drawdown
from backtest.risk import tail_mean
from finance.assumptions import Assumptions, CapacityRule
from finance.cashflow import Project, value

QUARTERS_PER_YEAR: Final[int] = 4
SAMPLINGS: Final[Tuple[str, ...]] = ("simple", "doble")
DAYS_PER_YEAR: Final[float] = 365.0


# ---------------------------------------------------------------------------
# Simulación
# ---------------------------------------------------------------------------
def draw_quarters(seed: int, paths: int, years: int, observed: int, sampling: str) -> np.ndarray:
    """Trimestre observado que toca en cada trimestre simulado, ``(trayectorias, años, 4)``.

    Los sorteos no dependen de la barra ni de la estrategia: toda comparación entre ellas queda pareada.

    Raises:
        ValueError: ``sampling`` desconocido.
    """
    if sampling not in SAMPLINGS:
        raise ValueError(f"sampling debe ser uno de {SAMPLINGS}.")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, observed, (paths, years, QUARTERS_PER_YEAR))
    if sampling == "simple":
        return np.asarray(picks)
    own = rng.integers(0, observed, (paths, observed))
    return np.asarray(np.take_along_axis(np.broadcast_to(own[:, None, :], (paths, years, observed)), picks, axis=2))


def distribution(values: np.ndarray) -> Dict[str, float]:
    """Resumen de los VPN simulados."""
    low, middle, high = np.percentile(values, (10, 50, 90))
    return {"p10": float(low), "p50": float(middle), "p90": float(high), "media": float(np.mean(values)),
            "prob_vpn_positivo": float(np.mean(np.asarray(values) > 0.0))}


# ---------------------------------------------------------------------------
# Tornado
# ---------------------------------------------------------------------------
Change = Callable[[Project, float], Project]


def _plan(field: str, whole: bool = False) -> Change:
    """Cambia un supuesto financiero."""
    def change(project: Project, new: float) -> Project:
        changed = {field: int(new) if whole else new}
        plan: Assumptions = replace(project.assumptions, **changed)  # type: ignore[arg-type]
        return project._replace(assumptions=plan)
    return change


def _rule(field: str) -> Change:
    """Cambia una regla del pago por potencia, y con ella el pago si es un factor de él."""
    def change(project: Project, new: float) -> Project:
        old: CapacityRule = project.rule
        paid = project.capacity_usd_kw_month
        if field != "later_factor":
            paid *= new / float(getattr(old, field))
        rule: CapacityRule = replace(old, **{field: new})  # type: ignore[arg-type]
        return project._replace(rule=rule, capacity_usd_kw_month=paid)
    return change


class Factor(NamedTuple):
    """Un parámetro del tornado.

    Attributes:
        name: Rótulo.
        change: Cómo se aplica un valor nuevo.
        form: Formato del valor, o ``pago`` para mostrar el pago por potencia que resulta.
    """

    name: str
    change: Change
    form: str = "{:.0%}"

    def label(self, project: Project, new: float) -> str:
        """El extremo como se lee en la tabla y la figura."""
        if self.form == "pago":
            text = f"{self.change(project, new).capacity_usd_kw_month:.1f} USD/kW-mes"
        else:
            text = self.form.format(new).replace("%", " %")
        return text.replace(".", ",")


# Parámetro con rango en el YAML -> factor del tornado. El haircut no está: se aplica al perfil de operación.
FACTORS: Final[Mapping[str, Factor]] = {
    "proyecto.wacc_real": Factor("Tasa de descuento real", _plan("wacc")),
    "proyecto.disponibilidad": Factor("Disponibilidad", _plan("availability")),
    "opex.fijo_usd_kw_anio": Factor("Costo fijo", _plan("opex_usd_kw_yr"), "{:.1f} USD/kW-año"),
    "bateria.degradacion_calendario": Factor("Degradación por calendario", _plan("calendar_loss"), "{:.1%} anual"),
    "bateria.soh_min": Factor("Capacidad a la que se reemplaza", _plan("soh_min")),
    "bateria.costo_reposicion_usd_kwh": Factor("Costo de reponer batería", _plan("replacement_usd_kwh"),
                                              "{:.0f} USD/kWh"),
    "bateria.baja_anual_costo_reposicion": Factor("Baja del costo de batería", _plan("replacement_decline"),
                                                 "{:.0%} anual"),
    "bateria.elasticidad_ingreso_soh": Factor("Ingreso perdido por capacidad", _plan("revenue_soh_elasticity"),
                                             "{:.1f} a 1"),
    "bateria.realizacion_valor_residual": Factor("Valor residual recuperado", _plan("residual_realization")),
    "potencia.ajuste_demanda": Factor("Pago por potencia", _rule("demand_adjustment"), "pago"),
    "potencia.factor_disponibilidad": Factor("Disponibilidad para potencia", _rule("availability")),
    "potencia.factor_despues_del_regimen": Factor("Potencia reconocida tras 2034", _rule("later_factor")),
    "red.cargo_retiro_usd_mwh": Factor("Cargo por energía retirada", _plan("withdrawal_charge_usd_mwh"),
                                       "{:.0f} USD/MWh"),
    "red.perdidas_adicionales": Factor("Pérdidas adicionales", _plan("extra_losses")),
    "impuestos.primera_categoria": Factor("Impuesto de primera categoría", lambda project, rate: project._replace(
        assumptions=project.assumptions.with_flat_tax(rate))),
    "impuestos.vida_util_tributaria": Factor("Depreciación", _plan("depreciation_years", whole=True), "{:.0f} años"),
    "mercado.erosion_anual_arbitraje": Factor("Erosión del arbitraje", _plan("revenue_erosion"), "{:.0%} anual"),
}


class Swing(NamedTuple):
    """Efecto de un factor sobre el VPN, con todo lo demás en el caso central."""

    factor: str
    low_label: str
    high_label: str
    low: float
    high: float

    @property
    def width(self) -> float:
        """Diferencia entre ambos extremos."""
        return abs(self.high - self.low)


def swing(factor: str, ends: Mapping[str, Project]) -> Swing:
    """Evalúa los dos extremos de un factor, en el orden dado."""
    (low_label, low), (high_label, high) = ends.items()
    return Swing(factor, low_label, high_label, float(value(low)), float(value(high)))


def ranked(swings: List[Swing]) -> List[Swing]:
    """Del factor que más mueve el VPN al que menos."""
    return sorted(swings, key=lambda item: -item.width)


# ---------------------------------------------------------------------------
# Liquidez
# ---------------------------------------------------------------------------
def longest_run(flags: np.ndarray) -> int:
    """Mayor número de valores verdaderos seguidos."""
    longest = current = 0
    for flag in np.asarray(flags, dtype=bool):
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest


def liquidity(daily: pd.DataFrame, fixed_usd_day: float, power_mw: float) -> Dict[str, object]:
    """Cuánta caja podría faltar entre un cobro y otro, con los días tal como ocurrieron.

    Args:
        daily: Serie diaria con ingreso bruto y neto [USD], índice de fechas.
        fixed_usd_day: Costos fijos menos ingresos fijos (potencia) de cada día [USD].
        power_mw: Potencia instalada.

    Returns:
        ``cvar90_neto`` es el de las fases anteriores: utilidad diaria con desgaste. Lo demás es caja, sin desgaste.
    """
    gross, net = (daily[name].to_numpy(dtype=np.float64) for name in ("pnl_daily_gross_usd", "pnl_daily_net_usd"))
    cash = gross - fixed_usd_day
    one = np.ones((1, len(daily)))
    quarters = pd.Series(cash, index=daily.index).groupby(daily.index.to_period("Q")).agg(["mean", "size"])
    worst = quarters["mean"].idxmin()
    return {
        "cvar90_neto_usd_mw_dia": float(tail_mean(net / power_mw, 0.10, one)[0]),
        "cvar90_caja_usd_mw_dia": float(tail_mean(cash / power_mw, 0.10, one)[0]),
        "dias_caja_negativa_pct": 100.0 * float(np.mean(cash < 0.0)),
        "racha_negativa_dias": longest_run(cash < 0.0),
        "peor_trimestre": str(worst),
        "peor_trimestre_usd_anual": float(quarters["mean"][worst]) * DAYS_PER_YEAR,
        "capital_de_trabajo_usd": max_drawdown(cash),
    }
