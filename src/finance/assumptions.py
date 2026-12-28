"""Supuestos financieros y regulatorios, leídos de un YAML y separados de lo que se observa en el repo.

Unidades
--------
* Todo en USD reales. La inversión tiene una parte por potencia [USD/kW] y otra por energía **nominal** [USD/kWh].
* ``total_usd_kw = potencia + energia * E_nom / P_max``: la única conversión entre USD/kWh y USD/kW usa la duración de
  ``BatteryBESS``, y la carga falla si el YAML supone otra (``capex.duracion_h``).

Cada parámetro declara ``valor`` (o ``grilla``), ``unidad``, ``estado`` y ``fuente``. ``estado`` distingue lo verificado
en una fuente oficial, lo derivado de ella y lo que es solo un escenario. Todo ``rango`` entra al tornado.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Final, List, Literal, Mapping, NamedTuple, Tuple, cast

import numpy as np
import yaml

from physics.battery import BatteryBESS

Scheme = Literal["bullet", "modular"]
SCHEMES: Final[Tuple[Scheme, ...]] = ("bullet", "modular")
STATUSES: Final[Tuple[str, ...]] = ("verificado", "derivado", "escenario")
CAPEX_CASES: Final[Tuple[str, ...]] = ("bajo", "base", "alto")
_FIELDS: Final[Tuple[str, ...]] = ("valor", "rango", "grilla", "unidad", "estado", "fuente")
KWH_PER_MWH: Final[float] = 1000.0


class AssumptionError(ValueError):
    """El archivo de supuestos es incompleto, contradictorio o no corresponde a la batería del repo."""


class Capex(NamedTuple):
    """Inversión inicial unitaria.

    Attributes:
        power_usd_kw: Lo que no depende de las horas de almacenamiento.
        energy_usd_kwh: Costo de cada kWh nominal.
    """

    power_usd_kw: float
    energy_usd_kwh: float

    def usd_per_kw(self, battery: BatteryBESS) -> float:
        """Inversión total por kW, con la duración de ``battery``."""
        return self.power_usd_kw + self.energy_usd_kwh * duration_h(battery)

    def usd_per_kwh(self, battery: BatteryBESS) -> float:
        """Inversión total por kWh nominal, con la duración de ``battery``."""
        return self.usd_per_kw(battery) / duration_h(battery)

    def scaled_to(self, usd_per_kwh: float, battery: BatteryBESS) -> "Capex":
        """La misma proporción entre potencia y energía, con otro total por kWh nominal."""
        factor = usd_per_kwh / self.usd_per_kwh(battery)
        return Capex(self.power_usd_kw * factor, self.energy_usd_kwh * factor)


@dataclass(frozen=True)
class Assumptions:
    """Lo que determina los flujos de un proyecto, además de su operación observada.

    Attributes:
        years: Años de operación.
        first_year: Año calendario del primero; fija la tasa de impuesto y el régimen de potencia.
        wacc: Tasa de descuento real, después de impuestos.
        availability: Fracción del año en que la planta opera; el backtest supone 1.
        capex: Inversión inicial, toda en el año 0.
        opex_usd_kw_yr: Costo fijo anual.
        scheme: ``bullet`` reemplaza la batería al cruzar ``soh_min``; ``modular`` la amplía periódicamente.
        soh_loss_per_life: Capacidad perdida cuando el daño rainflow acumulado llega a 1.
        calendar_loss: Capacidad perdida por año, opere o no.
        soh_min: Capacidad relativa a la que se reemplaza (``bullet``).
        final_years_without_replacement: Al final de la vida no se compra una batería para usarla menos que esto.
        augmentation_years: Años entre ampliaciones (``modular``).
        module_end_soh: Capacidad relativa a la que un módulo se retira (``modular``).
        replacement_usd_kwh: Costo actual de reponer un kWh nominal.
        replacement_decline: Baja anual de ese costo.
        revenue_soh_elasticity: Ingreso perdido, en porcentaje, por cada punto porcentual de capacidad perdida.
        residual_realization: Fracción del valor de la vida remanente que se recupera al final.
        power_life_years: Vida de los equipos que no son batería.
        withdrawal_charge_usd_mwh: Cargo por la energía retirada para cargar.
        extra_losses: Pérdidas no incluidas en la eficiencia simulada, como fracción del ingreso.
        revenue_erosion: Caída anual del ingreso por arbitraje.
        tax_rates: ``(desde qué año, tasa)``, en orden.
        depreciation_years: Vida útil tributaria, lineal.
        loss_carryforward: Si las pérdidas tributarias se imputan a los años siguientes; si no, se pierden.
    """

    years: int
    first_year: int
    wacc: float
    availability: float
    capex: Capex
    opex_usd_kw_yr: float
    scheme: Scheme
    soh_loss_per_life: float
    calendar_loss: float
    soh_min: float
    final_years_without_replacement: int
    augmentation_years: int
    module_end_soh: float
    replacement_usd_kwh: float
    replacement_decline: float
    revenue_soh_elasticity: float
    residual_realization: float
    power_life_years: float
    withdrawal_charge_usd_mwh: float
    extra_losses: float
    revenue_erosion: float
    tax_rates: Tuple[Tuple[int, float], ...]
    depreciation_years: int
    loss_carryforward: bool

    def __post_init__(self) -> None:
        checks = {
            "years y depreciation_years deben ser >= 1": self.years >= 1 and self.depreciation_years >= 1,
            "augmentation_years debe ser >= 1": self.augmentation_years >= 1,
            "wacc debe ser > -1": self.wacc > -1.0,
            "scheme desconocido": self.scheme in SCHEMES,
            "soh_min y module_end_soh deben estar en [0, 1)": all(
                0.0 <= value < 1.0 for value in (self.soh_min, self.module_end_soh)),
            "hay costos o pérdidas negativos": min(
                *self.capex, self.opex_usd_kw_yr, self.soh_loss_per_life, self.calendar_loss, self.replacement_usd_kwh,
                self.withdrawal_charge_usd_mwh, self.final_years_without_replacement) >= 0.0,
            "hay fracciones fuera de [0, 1]": all(0.0 <= value <= 1.0 for value in (
                self.availability, self.replacement_decline, self.revenue_soh_elasticity, self.residual_realization,
                self.extra_losses, self.revenue_erosion, *(rate for _, rate in self.tax_rates))),
            "power_life_years debe ser > 0": self.power_life_years > 0.0,
            "tax_rates debe partir a más tardar el primer año, en orden": bool(self.tax_rates) and (
                self.tax_rates[0][0] <= self.first_year
                and [year for year, _ in self.tax_rates] == sorted({year for year, _ in self.tax_rates})),
        }
        broken = [message for message, passes in checks.items() if not passes]
        if broken:
            raise AssumptionError("; ".join(broken) + ".")

    def calendar_years(self) -> np.ndarray:
        """Año calendario de cada año de operación."""
        return self.first_year + np.arange(self.years)

    def tax_rate(self) -> np.ndarray:
        """Tasa de impuesto de cada año de operación."""
        since, rates = (np.array(values) for values in zip(*self.tax_rates))
        return np.asarray(rates[np.searchsorted(since, self.calendar_years(), side="right") - 1], dtype=np.float64)

    def with_flat_tax(self, rate: float) -> "Assumptions":
        """La misma evaluación con una sola tasa."""
        return replace(self, tax_rates=((self.first_year, rate),))


@dataclass(frozen=True)
class CapacityRule:
    """Reglas con que el sistema paga la potencia de suficiencia (DS 62 de 2006, modificado por el DS 70 de 2023).

    Attributes:
        price_usd_kw_month: Barra -> precio de nudo de la potencia, por kW de suficiencia definitiva.
        hours: Horas de almacenamiento de la tabla de reconocimiento, crecientes; bajo la primera se reconoce 0.
        recognized: Fracción de la potencia máxima reconocida con cada duración.
        availability: Descuento por mantenimiento, consumos propios e indisponibilidad forzada.
        demand_adjustment: Demanda de punta sobre la suma de potencias preliminares.
        transitional_end: Último día en que rige la tabla.
        later_factor: Fracción del reconocimiento que se conserva después.
    """

    price_usd_kw_month: Mapping[str, float]
    hours: Tuple[float, ...]
    recognized: Tuple[float, ...]
    availability: float
    demand_adjustment: float
    transitional_end: dt.date
    later_factor: float

    def recognition(self, hours: Any) -> np.ndarray:
        """Fracción reconocida; interpola entre horas, como ordena el DS 70, y es 0 bajo la primera."""
        value = np.asarray(hours, dtype=np.float64)
        return np.where(value < self.hours[0], 0.0, np.interp(value, self.hours, self.recognized))

    def in_force(self, years: np.ndarray) -> np.ndarray:
        """Factor de cada año calendario por el fin del régimen transitorio, según sus días dentro de él."""
        end = self.transitional_end
        whole = dt.date(end.year, 12, 31).timetuple().tm_yday
        share = np.where(years < end.year, 1.0, np.where(years > end.year, 0.0, end.timetuple().tm_yday / whole))
        return np.asarray(share + (1.0 - share) * self.later_factor)

    def payment(self, node: str, battery: BatteryBESS) -> float:
        """Pago efectivo con la batería nueva [USD por kW-mes **instalado**]."""
        return float(self.price_usd_kw_month[node] * self.recognition(injectable_hours(battery)) * self.availability
                     * self.demand_adjustment)


class Study(NamedTuple):
    """Todo el archivo de supuestos.

    Attributes:
        base: Caso base; la inversión es la del ``caso_central``.
        capacity: Reglas del pago por potencia.
        capex: Caso -> inversión inicial.
        ranges: Parámetro (``sección.nombre``) -> extremos del tornado.
        grids: Parámetro -> valores que se comparan.
        haircut: Fracción de la ventaja del MPC que no se materializa en el caso central.
        central: ``regimen``, ``r_rep_usd_mwh``, ``capex`` y ``estrategia`` del caso central.
        simulation: ``trayectorias`` y ``semilla``.
        raw: El YAML tal como se leyó, para dejarlo en los resultados.
    """

    base: Assumptions
    capacity: CapacityRule
    capex: Dict[str, Capex]
    ranges: Dict[str, Tuple[float, float]]
    grids: Dict[str, Tuple[float, ...]]
    haircut: float
    central: Dict[str, Any]
    simulation: Dict[str, int]
    raw: Dict[str, Any]


# ---------------------------------------------------------------------------
# Física
# ---------------------------------------------------------------------------
def duration_h(battery: BatteryBESS) -> float:
    """Horas nominales: ``E_nom / P_max``. Es la única razón entre USD/kWh y USD/kW en todo el módulo."""
    return battery.capacity_mwh / battery.power_max_mw


def injectable_hours(battery: BatteryBESS) -> float:
    """Horas que puede inyectar a la red a potencia máxima, de lleno a vacío.

    Es la "Cantidad de Horas de Almacenamiento" del DS 70: descuenta la banda de SoC y la eficiencia de descarga, así
    que es menor que la duración nominal.
    """
    usable = battery.soc_max_mwh - battery.soc_min_mwh
    return usable * battery.eta_discharge / battery.discharge_power_max_mw


# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------
def _checked(name: str, entry: Any) -> Dict[str, Any]:
    """Un parámetro con todos sus campos y un valor dentro de su rango."""
    if not isinstance(entry, dict) or not ("valor" in entry or "grilla" in entry):
        raise AssumptionError(f"{name}: falta 'valor' o 'grilla'.")
    unknown = sorted(set(entry) - set(_FIELDS))
    missing = [field for field in ("unidad", "estado", "fuente") if not str(entry.get(field, "")).strip()]
    if unknown or missing:
        raise AssumptionError(f"{name}: campos desconocidos {unknown}, faltan {missing}.")
    if entry["estado"] not in STATUSES:
        raise AssumptionError(f"{name}: 'estado' debe ser uno de {STATUSES}.")
    if "rango" in entry:
        ends = entry["rango"]
        value = entry.get("valor")
        if not isinstance(ends, list) or len(ends) != 2:
            raise AssumptionError(f"{name}: 'rango' debe tener dos extremos.")
        if isinstance(value, (int, float)) and not min(ends) <= value <= max(ends):
            raise AssumptionError(f"{name}: el valor {value} está fuera de su rango {ends}.")
    if "grilla" in entry and (not isinstance(entry["grilla"], list) or not entry["grilla"]):
        raise AssumptionError(f"{name}: 'grilla' debe ser una lista.")
    return entry


def _section(content: Mapping[str, Any], name: str) -> Dict[str, Any]:
    section = content.get(name)
    if not isinstance(section, dict):
        raise AssumptionError(f"Falta la sección '{name}'.")
    return section


def _capex(section: Mapping[str, Any], battery: BatteryBESS) -> Dict[str, Capex]:
    """Casos de inversión, solo si suponen la duración de la batería simulada."""
    declared, modelled = section.get("duracion_h"), duration_h(battery)
    if declared != modelled:
        raise AssumptionError(f"El CAPEX es para {declared} h y la batería simulada tiene {modelled:g} h nominales: "
                              "mezclar duraciones invalida toda conversión entre USD/kWh y USD/kW.")
    cases = section.get("casos", {})
    if set(cases) != set(CAPEX_CASES):
        raise AssumptionError(f"capex.casos debe tener {CAPEX_CASES}.")
    out = {name: Capex(float(cases[name]["potencia_usd_kw"]), float(cases[name]["energia_usd_kwh"]))
           for name in CAPEX_CASES}
    totals = [case.usd_per_kw(battery) for case in out.values()]
    if totals != sorted(totals):
        raise AssumptionError(f"capex.casos: {CAPEX_CASES} debe ir del más barato al más caro.")
    return out


def load_study(path: Path, battery: BatteryBESS) -> Study:
    """Lee y valida el archivo de supuestos para ``battery``.

    Raises:
        AssumptionError: Falta un parámetro o su fuente, un valor está fuera de rango, el CAPEX supone otra duración, o
            el caso central usa ``2026S2``, que solo sirve como sensibilidad.
    """
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise AssumptionError(f"{path} no contiene supuestos.")
    sections = ("proyecto", "opex", "bateria", "potencia", "red", "impuestos", "mercado", "telemetria")
    entries = {f"{section}.{name}": _checked(f"{section}.{name}", entry)
               for section in sections for name, entry in _section(content, section).items()}

    def value(name: str) -> Any:
        if "valor" not in entries.get(name, {}):
            raise AssumptionError(f"Falta {name}.")
        return entries[name]["valor"]

    capex, central = _capex(_section(content, "capex"), battery), dict(_section(content, "caso_central"))
    if central.get("regimen") == "2026S2":
        raise AssumptionError("2026S2 no puede ser el régimen central: extrapolaría un semestre como permanente.")
    if central.get("capex") not in capex:
        raise AssumptionError(f"caso_central.capex debe ser uno de {CAPEX_CASES}.")
    recognition = {float(hours): float(share) for hours, share in value("potencia.reconocimiento").items()}
    if list(recognition) != sorted(recognition) or list(recognition.values()) != sorted(recognition.values()):
        raise AssumptionError("potencia.reconocimiento debe crecer con las horas.")
    rate = float(value("potencia.tipo_cambio_clp_usd"))
    base = Assumptions(
        years=int(value("proyecto.vida_anios")),
        first_year=int(value("proyecto.primer_anio_operacion")),
        wacc=float(value("proyecto.wacc_real")),
        availability=float(value("proyecto.disponibilidad")),
        capex=capex[central["capex"]],
        opex_usd_kw_yr=float(value("opex.fijo_usd_kw_anio")),
        scheme=cast(Scheme, value("bateria.esquema")),
        soh_loss_per_life=float(value("bateria.perdida_soh_por_vida")),
        calendar_loss=float(value("bateria.degradacion_calendario")),
        soh_min=float(value("bateria.soh_min")),
        final_years_without_replacement=int(value("bateria.anios_finales_sin_reemplazo")),
        augmentation_years=int(value("bateria.ampliacion_cada_anios")),
        module_end_soh=float(value("bateria.soh_retiro_modulo")),
        replacement_usd_kwh=float(value("bateria.costo_reposicion_usd_kwh")),
        replacement_decline=float(value("bateria.baja_anual_costo_reposicion")),
        revenue_soh_elasticity=float(value("bateria.elasticidad_ingreso_soh")),
        residual_realization=float(value("bateria.realizacion_valor_residual")),
        power_life_years=float(value("bateria.vida_equipos_potencia")),
        withdrawal_charge_usd_mwh=float(value("red.cargo_retiro_usd_mwh")),
        extra_losses=float(value("red.perdidas_adicionales")),
        revenue_erosion=float(value("mercado.erosion_anual_arbitraje")),
        tax_rates=tuple((int(year), float(share)) for year, share in value("impuestos.primera_categoria").items()),
        depreciation_years=int(value("impuestos.vida_util_tributaria")),
        loss_carryforward=bool(value("impuestos.arrastre_de_perdidas")),
    )
    capacity = CapacityRule(
        price_usd_kw_month={node: float(price) / rate
                            for node, price in value("potencia.precio_nudo_clp_kw_mes").items()},
        hours=tuple(recognition),
        recognized=tuple(recognition.values()),
        availability=float(value("potencia.factor_disponibilidad")),
        demand_adjustment=float(value("potencia.ajuste_demanda")),
        transitional_end=value("potencia.fin_regimen_transitorio"),
        later_factor=float(value("potencia.factor_despues_del_regimen")),
    )
    ranges: Dict[str, Tuple[float, float]] = {
        name: (float(entry["rango"][0]), float(entry["rango"][1]))
        for name, entry in entries.items() if "rango" in entry}
    grids = {name: tuple(entry["grilla"]) for name, entry in entries.items() if "grilla" in entry}
    simulation = {name: int(number) for name, number in _section(content, "montecarlo").items()}
    haircut = float(value("telemetria.haircut"))
    return Study(base, capacity, capex, ranges, grids, haircut, central, simulation, content)


def assumption_rows(study: Study) -> List[Dict[str, Any]]:
    """Una fila por parámetro, con su estado y su fuente, para publicarlos junto a los resultados."""
    rows = []
    for section, entries in study.raw.items():
        if isinstance(entries, dict):
            rows += [{"parametro": f"{section}.{name}", **{field: entry.get(field) for field in _FIELDS}}
                     for name, entry in entries.items() if isinstance(entry, dict) and "estado" in entry]
    rows += [{"parametro": f"capex.{name}", "valor": f"{case.power_usd_kw:g} USD/kW + {case.energy_usd_kwh:g} USD/kWh",
              "rango": None, "grilla": None, "unidad": "potencia y energía nominal",
              "estado": study.raw["capex"]["estado"], "fuente": "CNE, ICTGA 2026, tabla 10 (p. 30)"}
             for name, case in study.capex.items()]
    return rows
