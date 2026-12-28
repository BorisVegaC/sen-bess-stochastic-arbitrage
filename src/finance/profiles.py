"""Operación observada en el backtest, anualizada por tramo de días. No se extrapola: cada tramo usa sus propias horas.

De la corrida guardada salen dos cosas distintas que no se deben sumar dos veces:

* ``gross_usd_mw_yr``: ingreso bruto de arbitraje, que es **caja** y entra al flujo del proyecto;
* ``life_per_year``: la vida que consumen los ciclos según rainflow, que define **cuándo** hay que reponer la batería.

``wear_usd_mw_yr`` es ese mismo consumo valorizado a ``R_rep``. Sirve para conciliar con el neto de las fases anteriores
(``neto = bruto - desgaste``), pero nunca se resta del flujo de caja: la reposición ya se paga cuando ocurre.
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, Final, NamedTuple, Tuple

import numpy as np
import pandas as pd

from backtest.diagnostics import Span, calendar_periods, cut_days
from backtest.metrics import HOURS_PER_YEAR
from backtest.model_selection import HOLDOUT
from data.schema import HOUR, local_day_start_utc
from physics.battery import BatteryBESS

ONE_DAY: Final[dt.timedelta] = dt.timedelta(days=1)
STRESS: Final[str] = "2026S2"  # un semestre atípico: solo sensibilidad
REGIMES: Final[Dict[str, Span]] = {
    "517d": HOLDOUT,
    "2025S2+2026S1": (HOLDOUT[0], dt.date(2026, 6, 30)),
    STRESS: (dt.date(2026, 7, 1), HOLDOUT[1]),
}


class Profile(NamedTuple):
    """Operación anualizada por MW instalado.

    Attributes:
        gross_usd_mw_yr: Ingreso bruto de arbitraje.
        wear_usd_mw_yr: Desgaste a ``R_rep``; solo para conciliar.
        life_per_year: Fracción de la vida por ciclos que se consume en un año.
        efc_per_year: Ciclos equivalentes completos.
        charged_mwh_mw_yr: Energía retirada de la red.
        discharged_mwh_mw_yr: Energía inyectada.
        days: Días observados.
        hours: Horas observadas, con sus días de 23 y 25 horas.
    """

    gross_usd_mw_yr: float
    wear_usd_mw_yr: float
    life_per_year: float
    efc_per_year: float
    charged_mwh_mw_yr: float
    discharged_mwh_mw_yr: float
    days: int
    hours: float

    @property
    def net_usd_mw_yr(self) -> float:
        """Neto con desgaste, la medida de las fases 4A a 4B.3."""
        return self.gross_usd_mw_yr - self.wear_usd_mw_yr


def annualize(daily: pd.DataFrame, span: Span, battery: BatteryBESS, replacement_usd_mwh: float) -> Profile:
    """Perfil de los días ``span`` de una corrida.

    Args:
        daily: Serie diaria guardada, con índice de fechas.
        span: Primer y último día, incluidos.
        battery: Batería simulada.
        replacement_usd_mwh: ``R_rep`` con que se valorizó el desgaste [USD por MWh nominal].

    Raises:
        ValueError: Falta algún día o algún intervalo del tramo: no se completa con otros.
    """
    days = cut_days(daily, *span)
    hours = float((local_day_start_utc(span[1] + ONE_DAY) - local_day_start_utc(span[0])) / HOUR)
    if int(days["n_intervals"].sum()) not in (round(hours), round(4 * hours)):
        raise ValueError(f"Entre {span[0]} y {span[1]} hay {hours:g} h y la corrida no las cubre todas.")
    per_mw = HOURS_PER_YEAR / hours / battery.power_max_mw
    total = days.sum()
    life = float(total["desgaste_usd"]) / (replacement_usd_mwh * battery.capacity_mwh)
    return Profile(
        gross_usd_mw_yr=float(total["pnl_daily_gross_usd"]) * per_mw,
        wear_usd_mw_yr=float(total["desgaste_usd"]) * per_mw,
        life_per_year=life * HOURS_PER_YEAR / hours,
        efc_per_year=float(total["efc_approx"]) * HOURS_PER_YEAR / hours,
        charged_mwh_mw_yr=float(total["energy_charged_mwh"]) * per_mw,
        discharged_mwh_mw_yr=float(total["energy_discharged_mwh"]) * per_mw,
        days=len(days),
        hours=hours,
    )


def with_haircut(base: Profile, better: Profile, haircut: float) -> Profile:
    """``base`` más la fracción ``1 - haircut`` de la ventaja de ``better``, también en ciclos y energía.

    Con 0 es ``better`` y con 1 es exactamente ``base``.

    Raises:
        ValueError: El recorte no está en ``[0, 1]`` o los perfiles son de tramos distintos.
    """
    if not 0.0 <= haircut <= 1.0:
        raise ValueError("haircut debe estar en [0, 1].")
    if (base.days, base.hours) != (better.days, better.hours):
        raise ValueError("Los dos perfiles deben ser del mismo tramo.")
    mixed = (haircut * one + (1.0 - haircut) * other for one, other in zip(base[:6], better[:6]))
    return Profile(*mixed, base.days, base.hours)


def quarterly(daily: pd.DataFrame, span: Span, battery: BatteryBESS, replacement_usd_mwh: float) -> Dict[str, Profile]:
    """Perfil de cada trimestre calendario de ``span``; los de los extremos, con los días que tengan."""
    return {name: annualize(daily, spans[0], battery, replacement_usd_mwh)
            for kind, name, spans in calendar_periods(*span) if kind == "trimestre"}


class Operation(NamedTuple):
    """Lo que el flujo de caja necesita de la operación; cada campo se difunde a ``(..., años)``.

    No incluye el desgaste en USD a propósito: así no hay forma de restarlo del flujo.
    """

    gross_usd_mw_yr: np.ndarray
    life_per_year: np.ndarray
    charged_mwh_mw_yr: np.ndarray


def steady(profile: Profile) -> Operation:
    """El mismo perfil todos los años."""
    return Operation(*(np.array([value]) for value in (
        profile.gross_usd_mw_yr, profile.life_per_year, profile.charged_mwh_mw_yr)))


def sampled(quarters: Dict[str, Profile], picks: np.ndarray) -> Operation:
    """Años armados con cuatro trimestres observados cada uno.

    Args:
        quarters: Perfil de cada trimestre.
        picks: Trimestre sorteado, ``(trayectorias, años, 4)``, como posición en ``quarters``.
    """
    fields: Tuple[str, ...] = Operation._fields
    return Operation(*(np.array([getattr(quarter, name) for quarter in quarters.values()])[picks].mean(axis=-1)
                       for name in fields))
