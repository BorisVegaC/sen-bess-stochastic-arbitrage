"""Escenarios intradiarios centrados: el nowcast más errores que cometió a la misma hora en días previos.

Cada escenario es la trayectoria completa de errores desde la hora de decisión hasta el fin del día, tal como ocurrió en
un día pasado, así que conserva cuánto duran los picos y cómo se mueven juntas las horas.

**Centrado.** Se trunca en cero, porque el precio nunca es negativo, y después cada intervalo se desplaza hasta que la
media de los escenarios es exactamente el nowcast. Sin aversión al riesgo el despacho es, por construcción, el
determinístico: los escenarios solo describen el riesgo (lección de la Fase 4B.2).

**Qué días donan.** Un error se conoce cuando se publica el último cuarto de su día. Los días de 23 o 25 horas no donan.
"""

from __future__ import annotations

import datetime as dt
from typing import Final, Literal, Tuple

import numpy as np
import pandas as pd

from data.schema import HOUR, TZ_LOCAL
from forecasting.interface import InsufficientHistoryError
from forecasting.intraday import DAY_QUARTERS, HORIZONS, QUARTERS, DayAheadBase, IntradayForecaster

Donors = Literal["recientes", "nivel", "forma"]
DONORS: Final[Tuple[Donors, ...]] = ("recientes", "nivel", "forma")  # de la regla más simple a la más compleja


def error_paths(base: DayAheadBase, prices: np.ndarray, corrections: np.ndarray) -> np.ndarray:
    """Error de cada nowcast hasta el fin de su día, ``(días, cuarto de decisión, cuarto objetivo)`` [USD/MWh].

    NaN antes de la decisión, y completo en los días que no tienen 96 cuartos.
    """
    ahead = np.arange(1.0, DAY_QUARTERS + 1.0)
    days = base.starts.size - 1
    out = np.full((days, DAY_QUARTERS, DAY_QUARTERS), np.nan, dtype=np.float32)
    version = base.version
    for day in np.flatnonzero(np.diff(base.starts) == DAY_QUARTERS):
        start = base.starts[day]
        actual = prices[start : start + DAY_QUARTERS]
        for quarter in range(DAY_QUARTERS):
            left = DAY_QUARTERS - quarter
            correction = np.interp(ahead[:left], HORIZONS, corrections[start + quarter])
            path = base.paths[version[start + quarter]][day, quarter:DAY_QUARTERS]
            out[day, quarter, quarter:] = actual[quarter:] - np.maximum(path + correction, 0.0)
    return out


def centred(nowcast: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """Escenarios ``(S, intervalos)`` sin negativos antes de centrar, cuya media es exactamente ``nowcast``."""
    paths = np.maximum(nowcast + errors - errors.mean(axis=0), 0.0)
    return np.asarray(paths + (nowcast - paths.mean(axis=0)))


def choose_donors(rule: Donors, candidates: np.ndarray, today: np.ndarray, size: int) -> np.ndarray:
    """Filas de ``candidates`` que donan, de la más parecida (o reciente) a la menos.

    Args:
        rule: ``recientes``: los últimos días. ``nivel``: los de nowcast medio más cercano al de hoy. ``forma``: los de
            menor distancia cuadrática entre los diferenciales pronosticados.
        candidates: Nowcast emitido a la misma hora en cada día candidato, ``(días, intervalos)``, en orden de fecha.
        today: Nowcast de hoy.
        size: Cuántos eligen.
    """
    recent = np.arange(len(candidates))[::-1]
    if rule == "recientes":
        return recent[:size]
    if rule == "nivel":
        distance = np.abs(candidates.mean(axis=1) - today.mean())
    else:
        spread = candidates - candidates.mean(axis=1, keepdims=True) - (today - today.mean())
        distance = (spread**2).mean(axis=1)
    order = np.argsort(np.round(distance[recent], 9), kind="stable")  # los empates favorecen al más reciente
    return np.asarray(recent[order[:size]])


class ScenarioNowcaster(IntradayForecaster):
    """``IntradayForecaster`` que además entrega escenarios centrados hasta el fin del día en curso.

    Args:
        name: Nombre del pronóstico.
        base: Day-ahead vigente.
        corrections: ``(posiciones, horizontes)`` [USD/MWh].
        prices: Precio realizado sobre ``base.index``. Un error solo se usa cuando su día ya está publicado completo.
        rule: Cómo se eligen los días donantes.
        size: Número de escenarios.
        first_day: Número del primer día con correcciones; los anteriores no donan.
    """

    def __init__(
        self,
        name: str,
        base: DayAheadBase,
        corrections: np.ndarray,
        prices: np.ndarray,
        rule: Donors,
        size: int,
        first_day: int = 0,
    ) -> None:
        super().__init__(name, base, corrections)
        local = base.index.tz_convert(TZ_LOCAL)
        self._slots = local.hour.to_numpy() * QUARTERS + local.minute.to_numpy() // 15
        self._errors = error_paths(base, prices, corrections)
        self._actual = np.full((base.starts.size - 1, DAY_QUARTERS), np.nan)
        self._actual[base.day, self._slots] = prices  # en el día de 25 horas queda la segunda pasada; ese día no dona
        self._whole = np.isfinite(self._errors[:, 0]).all(axis=1) & (np.arange(base.starts.size - 1) >= first_day)
        self._rule, self._size, self._lag = rule, size, base.lag_quarters

    def donors(self, position: int) -> np.ndarray:
        """Días anteriores de 96 cuartos cuyo último precio ya está publicado al decidir en ``position``."""
        today = int(self._day[position])
        published = self._starts[1 : today + 1] <= position - self._lag
        return np.flatnonzero(self._whole[:today] & published)

    def scenarios(self, day: dt.date, executed: pd.DatetimeIndex) -> np.ndarray:
        """Ver ``ScenarioForecaster.scenarios``. ``executed`` va desde la decisión hasta el fin del día.

        Raises:
            InsufficientHistoryError: Hay menos días con error conocido que escenarios.
        """
        position = int((executed[0] - self._first) / (HOUR / QUARTERS))
        known, slots = self.donors(position), self._slots[position : position + len(executed)]
        if known.size < self._size:
            raise InsufficientHistoryError(f"El {day} hay {known.size} días donantes y se piden {self._size}.")
        nowcast = self.predict(executed[0], executed, pd.DataFrame())
        # NaN solo si la hora repetida vuelve a un cuarto anterior al de la decisión: ahí no se agrega error
        errors = np.nan_to_num(self._errors[known, slots[0]][:, slots].astype(np.float64))
        chosen = choose_donors(self._rule, self._actual[known][:, slots] - errors, nowcast, self._size)
        return centred(nowcast, errors[chosen])
