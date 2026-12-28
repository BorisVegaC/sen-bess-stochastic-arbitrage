"""Escenarios causales del precio de un día: trayectorias horarias completas, no horas sueltas.

Dos generadores, y su mezcla:

* ``resid_boot``: el pronóstico puntual más el vector de 24 errores que ese mismo modelo cometió en un día pasado.
  Conserva la correlación entre horas y los picos tal como ocurrieron. Los días donantes pueden restringirse a
  los de pronóstico parecido (``stratum``), porque el error crece con el nivel y la dispersión del precio.
* ``lgbm_q_schaake``: cuantiles de LightGBM por hora, corregidos con los errores de cobertura pasados (conformal) y
  completados en las colas. Cada hora entrega ``S`` valores equiprobables, que el *Schaake shuffle* (Clark et al.,
  2004) reparte entre trayectorias con el orden de rangos de los últimos ``S`` días observados.

Qué se puede usar
-----------------
Todo lo observado entra por ``DailyPrices``, que ya viene cortada en el último día utilizable, y de lo pronosticado
solo se miran decisiones anteriores. Un día al que le falta alguna hora (parte el horario de verano, o aún no se
publica completo) no dona. Los precios no pueden ser negativos: en toda la historia el mínimo es 0 y ocurre en más
de una cuarta parte de las horas, así que cada trayectoria se trunca en cero.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Final, Literal, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

from forecasting.features import HOURS, DailyPrices
from forecasting.holidays_cl import is_non_working
from forecasting.interface import InsufficientHistoryError
from forecasting.local_slots import ONE_DAY
from forecasting.quantiles import LEVELS, rearranged

Generator = Literal["resid_boot", "lgbm_q_schaake", "mezcla"]
Stratum = Literal["ninguno", "nivel", "volatilidad", "tipo_dia"]
MIN_DONORS: Final[int] = 20
MIN_HISTORY_DAYS: Final[int] = 45


@dataclass(frozen=True)
class ScenarioConfig:
    """Generador y sus parámetros.

    Attributes:
        generator: ``resid_boot``, ``lgbm_q_schaake`` o ``mezcla`` (mitad de cada uno).
        stratum: De qué días pueden venir los errores en ``resid_boot``.
        conformal_days: Días con que se corrige la cobertura; ``None`` = todos los disponibles, 0 = sin corregir.
        block_hours: Horas consecutivas que comparten corrección.
        size: Número de escenarios.
        seed: Semilla; junto con la fecha determina cada sorteo.
    """

    generator: Generator
    stratum: Stratum = "ninguno"
    conformal_days: Optional[int] = None
    block_hours: int = 6
    size: int = 100
    seed: int = 20240812


class Issued(NamedTuple):
    """Lo pronosticado en decisiones consecutivas, por hora local.

    Attributes:
        first_day: Día de la primera decisión.
        horizon: 0 si el objetivo es el día de decisión, 1 si es el siguiente.
        values: ``(decisiones, 24)``, o ``(decisiones, 24, niveles)`` si son cuantiles; NaN en la hora que no existe.
    """

    first_day: dt.date
    horizon: int
    values: np.ndarray

    def row(self, day: dt.date) -> int:
        return (day - self.first_day).days

    def day(self, row: int) -> dt.date:
        return self.first_day + int(row) * ONE_DAY


# ---------------------------------------------------------------------------
# Lo ya observado
# ---------------------------------------------------------------------------
def outcomes(issued: Issued, prices: DailyPrices) -> Tuple[np.ndarray, np.ndarray]:
    """Decisiones cuyo día objetivo ya es utilizable y completo, y su precio realizado.

    Returns:
        Filas de ``issued`` y precios ``(decisiones, 24)``.
    """
    last = prices.day(len(prices.observed) - 1)
    rows = np.arange(min(issued.row(last) - issued.horizon + 1, len(issued.values)))
    actual = prices.observed[prices.position(issued.first_day) + issued.horizon + rows]
    known = np.isfinite(actual).all(axis=1) & np.isfinite(issued.values[rows]).reshape(rows.size, -1).all(axis=1)
    return rows[known], actual[known]


def _generator(config: ScenarioConfig, day: dt.date, stream: int) -> np.random.Generator:
    """Sorteo propio de cada fecha: el escenario de un día no depende de cuáles se generaron antes."""
    return np.random.default_rng([config.seed, day.toordinal(), stream])


# ---------------------------------------------------------------------------
# Errores empíricos por día completo
# ---------------------------------------------------------------------------
def similar_days(issued: Issued, rows: np.ndarray, today: np.ndarray, day: dt.date, stratum: Stratum) -> np.ndarray:
    """Máscara de los donantes del mismo estrato que ``day``; todos si el estrato tiene menos de ``MIN_DONORS``.

    ``nivel`` y ``volatilidad`` son los terciles de la media y de la desviación del pronóstico entre los donantes.
    """
    if stratum == "tipo_dia":
        days = [issued.day(row) + issued.horizon * ONE_DAY for row in rows]
        same = is_non_working(days) == is_non_working([day])[0]
    elif stratum in ("nivel", "volatilidad"):
        measure = np.nanmean if stratum == "nivel" else np.nanstd
        donors = measure(issued.values[rows], axis=1)
        cuts = np.quantile(donors, [1 / 3, 2 / 3])
        same = np.searchsorted(cuts, donors) == np.searchsorted(cuts, measure(today))
    else:
        same = np.ones(rows.size, dtype=bool)
    return same if same.sum() >= MIN_DONORS else np.ones(rows.size, dtype=bool)


def residual_scenarios(
    issued: Issued, prices: DailyPrices, today: np.ndarray, day: dt.date, config: ScenarioConfig, size: int
) -> np.ndarray:
    """Pronóstico de ``day`` más los errores de ``size`` días pasados, ``(size, 24)``.

    Ningún donante se repite antes de agotarlos todos. Con más donantes que escenarios, la muestra se desplaza hora a
    hora hasta igualar el error medio de todos ellos: elegir cien días no debe mover la esperanza.

    Raises:
        InsufficientHistoryError: Hay menos de ``MIN_HISTORY_DAYS`` donantes.
    """
    rows, actual = outcomes(issued, prices)
    if rows.size < MIN_HISTORY_DAYS:
        raise InsufficientHistoryError(f"Al {day} hay {rows.size} días con error conocido; mínimo {MIN_HISTORY_DAYS}.")
    errors = (actual - issued.values[rows])[similar_days(issued, rows, today, day, config.stratum)]
    order = _generator(config, day, issued.horizon).permutation(len(errors))
    chosen = errors[np.resize(order, size)]
    return np.asarray(np.maximum(today + chosen + (errors.mean(axis=0) - chosen.mean(axis=0)), 0.0))


# ---------------------------------------------------------------------------
# Cuantiles, corrección conformal y Schaake
# ---------------------------------------------------------------------------
def _blocks(hours: int) -> np.ndarray:
    """Grupo de cada hora del día."""
    return np.arange(HOURS) // hours


def calibrated_quantiles(
    issued: Issued, prices: DailyPrices, today: np.ndarray, config: ScenarioConfig, levels: Sequence[float] = LEVELS
) -> Tuple[np.ndarray, np.ndarray]:
    """Cuantiles de hoy corregidos con la cobertura que tuvieron los anteriores, y exceso medio sobre el más alto.

    Para el nivel ``t`` el puntaje de una hora pasada es ``precio - cuantil``. Sumar al cuantil de hoy el cuantil
    ``t`` de esos puntajes deja, en la muestra de calibración, exactamente la fracción ``t`` de los precios por debajo
    (regresión cuantílica conformal, Romano, Patterson y Candès, 2019, aplicada a cada nivel por separado).

    Returns:
        ``(24, niveles)`` sin cruces ni negativos, y el exceso medio [USD/MWh] de cada hora.

    Raises:
        InsufficientHistoryError: Hay menos de ``MIN_HISTORY_DAYS`` días para calibrar.
    """
    rows, actual = outcomes(issued, prices)
    if rows.size < MIN_HISTORY_DAYS:
        raise InsufficientHistoryError(f"Hay {rows.size} días para calibrar y se piden {MIN_HISTORY_DAYS}.")
    if config.conformal_days:
        rows, actual = rows[-config.conformal_days :], actual[-config.conformal_days :]
    past, blocks = issued.values[rows], _blocks(config.block_hours)
    out, excess = today.copy(), np.empty(HOURS)
    for block in np.unique(blocks):
        hours = blocks == block
        scores = actual[:, hours, None] - past[:, hours]
        if config.conformal_days != 0:
            shift = [np.quantile(scores[..., number], level) for number, level in enumerate(levels)]
            out[hours] += shift
            scores = scores - shift
        above = scores[..., -1][scores[..., -1] > 0.0]
        excess[hours] = above.mean() if above.size else 0.0
    return np.maximum(rearranged(out), 0.0), excess


def equiprobable_values(
    quantiles: np.ndarray, excess: np.ndarray, size: int, levels: Sequence[float] = LEVELS
) -> np.ndarray:
    """``size`` valores equiprobables por hora, de menor a mayor, ``(size, 24)``.

    Entre cuantiles interpola linealmente. Bajo el primero sigue la recta de los dos primeros hasta cero. Sobre el
    último usa una cola exponencial cuya media es el exceso observado: recortar ahí perdería los picos.
    """
    probability = (np.arange(size) + 0.5) / size
    first, second, last = levels[0], levels[1], levels[-1]
    floor = np.maximum(quantiles[:, 0] - (quantiles[:, 1] - quantiles[:, 0]) * first / (second - first), 0.0)
    out = np.column_stack([
        np.interp(probability, [0.0, *levels], np.append(low, own)) for low, own in zip(floor, quantiles)
    ])
    tail = probability > last
    out[tail] = quantiles[:, -1] + excess * np.log((1.0 - last) / (1.0 - probability[tail]))[:, None]
    return out


def schaake_shuffle(values: np.ndarray, template: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Reparte los valores de cada hora entre trayectorias con el orden de rangos de los días plantilla.

    Args:
        values: Valores ordenados por hora, ``(S, 24)``.
        template: ``S`` días observados, ``(S, 24)``. Los empates (precio cero) se ordenan al azar.
        rng: Sorteo de los empates.
    """
    shuffled = rng.permutation(len(template))
    ranks = rankdata(template[shuffled], method="ordinal", axis=0).astype(np.int64) - 1
    out = np.empty_like(values)
    out[shuffled] = np.take_along_axis(values, ranks, axis=0)
    return out


def quantile_scenarios(
    issued: Issued, prices: DailyPrices, today: np.ndarray, day: dt.date, config: ScenarioConfig, size: int
) -> np.ndarray:
    """Trayectorias de ``lgbm_q_schaake``, ``(size, 24)``.

    Raises:
        InsufficientHistoryError: Faltan días para calibrar o para la plantilla.
    """
    complete = prices.observed[np.isfinite(prices.observed).all(axis=1)]
    if len(complete) < size:
        raise InsufficientHistoryError(f"Al {day} hay {len(complete)} días plantilla y se piden {size}.")
    quantiles, excess = calibrated_quantiles(issued, prices, today, config)
    values = equiprobable_values(quantiles, excess, size)
    return schaake_shuffle(values, complete[-size:], _generator(config, day, 2))


# ---------------------------------------------------------------------------
# Un día
# ---------------------------------------------------------------------------
def day_scenarios(
    day: dt.date, prices: DailyPrices, point: Issued, quantiles: Optional[Issued], config: ScenarioConfig
) -> np.ndarray:
    """Escenarios de ``day`` por hora local, ``(size, 24)``; NaN en la hora que ese día no tiene.

    Args:
        day: Día de decisión, que es el que se ejecuta.
        prices: Precios hasta el último día utilizable en esa decisión.
        point: Pronóstico puntual de cada decisión, incluida la de ``day``.
        quantiles: Cuantiles de cada decisión; solo los necesita ``lgbm_q_schaake``.
        config: Generador y parámetros.
    """
    parts = []
    from_errors = {"resid_boot": config.size, "lgbm_q_schaake": 0, "mezcla": config.size // 2}[config.generator]
    if from_errors:
        parts.append(residual_scenarios(point, prices, point.values[point.row(day)], day, config, from_errors))
    if from_errors < config.size:
        if quantiles is None:
            raise ValueError(f"{config.generator} requiere cuantiles.")
        today = quantiles.values[quantiles.row(day)]
        parts.append(quantile_scenarios(quantiles, prices, today, day, config, config.size - from_errors))
    return np.vstack(parts)


def next_day_mean(day: dt.date, prices: DailyPrices, point: Issued, config: ScenarioConfig) -> np.ndarray:
    """Precio esperado de ``day + 1`` por hora: solo fija cuánto vale terminar ``day`` con energía.

    Es la media de sumar al pronóstico todos los errores conocidos con ese horizonte, truncando en cero. Es la misma
    para todos los generadores, así la comparación entre ellos depende solo del día que se ejecuta.
    """
    rows, _ = outcomes(point, prices)
    whole, today = ScenarioConfig("resid_boot", seed=config.seed), point.values[point.row(day)]
    return np.asarray(residual_scenarios(point, prices, today, day, whole, max(rows.size, 1)).mean(axis=0))
