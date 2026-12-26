"""Pruebas de ``forecasting``: donantes por slot local, días de 92, 96 y 100 cuartos, y verificación de la salida.

Los pronósticos se contrastan con una referencia escrita aparte, que busca cada
precio por su reloj de pared ``(fecha, hora, minuto, fold)`` en vez de operar con
posiciones o códigos.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

from backtest.walk_forward import visible_history
from data.schema import CMG_COLUMN, TZ_LOCAL, assemble_canonical_df, local_day_start_utc
from forecasting.baselines import SLOT_FORECASTERS, SlotMeanForecaster
from forecasting.interface import ForecastError, InsufficientHistoryError, checked_predict
from forecasting.local_slots import last_complete_day, slot_codes

ONE_DAY = dt.timedelta(days=1)
DST_DAYS = {"2024-09-08": 92, "2025-04-05": 100, "2025-09-07": 92, "2026-04-04": 100, "2026-09-06": 92}
MODELS = tuple(SLOT_FORECASTERS)


def day(text: str, offset: int = 0) -> dt.date:
    return dt.date.fromisoformat(text) + dt.timedelta(days=offset)


def local_market(first: dt.date, last: dt.date, freq: str = "15min", seed: int = 7, floor: float = 1.0) -> pd.DataFrame:
    """Días locales completos ``[first, last]``: valle solar, punta vespertina y ruido (sin precios repetidos)."""
    index = pd.date_range(local_day_start_utc(first), local_day_start_utc(last + ONE_DAY), freq=freq, inclusive="left")
    local = index.tz_convert(TZ_LOCAL)
    hour = np.asarray(local.hour + local.minute / 60)
    rng = np.random.default_rng(seed)
    day_number = np.unique(local.date, return_inverse=True)[1]
    level = rng.normal(70, 10, day_number.max() + 1)[day_number]
    price = level + 60 * np.exp(-(((hour - 20.5) / 2) ** 2)) - 60 * np.exp(-(((hour - 13) / 3) ** 2))
    price = price + rng.normal(0, 6, len(index))
    return assemble_canonical_df(index, "SINTETICO", np.where(price < floor, floor * rng.random(len(index)), price))


def horizon(prices: pd.DataFrame, decision: dt.date, days: int = 2) -> pd.DatetimeIndex:
    """Intervalos de ``[decision, decision + days)``."""
    begin, stop = local_day_start_utc(decision), local_day_start_utc(decision + days * ONE_DAY)
    return pd.DatetimeIndex(prices.index[(prices.index >= begin) & (prices.index < stop)])


def predict(prices: pd.DataFrame, decision: dt.date, model: str, lag: int = 0, days: int = 2) -> np.ndarray:
    """Pronóstico de un modelo con la historia que el motor le mostraría."""
    decision_ts = local_day_start_utc(decision)
    history = visible_history(prices, decision_ts, lag)
    return checked_predict(SLOT_FORECASTERS[model], decision_ts, horizon(prices, decision, days), history)


# ---------------------------------------------------------------------------
# Referencia por reloj de pared
# ---------------------------------------------------------------------------
REFERENCE_DONORS: Dict[str, Callable[[dt.date, dt.date], List[dt.date]]] = {
    "persist_d1": lambda target, decision: [decision - ONE_DAY],
    "persist_d7": lambda target, decision: [target - 7 * ONE_DAY],
    "sma_7d": lambda target, decision: [decision - k * ONE_DAY for k in (1, 2, 3, 4, 5, 6, 7)],
    "dow_4w": lambda target, decision: [target - k * ONE_DAY for k in (7, 14, 21, 28)],
}
Clock = Dict[Tuple[dt.date, int, int, int], float]


def wall_clock(prices: pd.DataFrame) -> Clock:
    stamps = [stamp.to_pydatetime() for stamp in prices["timestamp_local"]]
    return {(s.date(), s.hour, s.minute, s.fold): value for s, value in zip(stamps, prices[CMG_COLUMN])}


def _from_donor(clock: Clock, donor: dt.date, stamp: dt.datetime) -> Optional[float]:
    slot = (stamp.hour, stamp.minute)
    if stamp.fold and (donor, *slot, 1) in clock:
        return clock[(donor, *slot, 1)]
    return clock.get((donor, *slot, 0))


def reference(clock: Clock, target: pd.DatetimeIndex, decision: dt.date, model: str) -> np.ndarray:
    out = []
    for stamp in target.tz_convert(TZ_LOCAL).to_pydatetime():
        donors = REFERENCE_DONORS[model](stamp.date(), decision)
        values = [v for v in (_from_donor(clock, donor, stamp) for donor in donors) if v is not None]
        earlier = max(donors)
        while not values:  # el único donante es un día de 92 cuartos y no tiene 00:00-00:45
            earlier -= ONE_DAY
            values = [v for v in [_from_donor(clock, earlier, stamp)] if v is not None]
        out.append(sum(values) / len(values))
    return np.array(out)


@pytest.mark.parametrize("freq", ["15min", "1h"])
@pytest.mark.parametrize("dst", DST_DAYS)
def test_forecasts_match_the_wall_clock_reference_around_every_dst_change(dst: str, freq: str) -> None:
    prices = local_market(day(dst, -38), day(dst, 30), freq)
    clock = wall_clock(prices)
    for offset in (-10, -1, 0, 1, 5, 6, 7, 8, 14, 27, 28):  # el cambio de hora como objetivo y como donante
        decision = day(dst, offset)
        for model in MODELS:
            np.testing.assert_allclose(
                predict(prices, decision, model),
                reference(clock, horizon(prices, decision), decision, model),
                rtol=0,
                atol=1e-9,
                err_msg=f"{model}, decisión del {decision}",
            )


# ---------------------------------------------------------------------------
# Días de 92, 96 y 100 cuartos
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("target, quarters", [*DST_DAYS.items(), ("2026-06-10", 96)])
def test_slot_codes_are_unique_within_a_local_day(target: str, quarters: int) -> None:
    prices = local_market(day(target, -1), day(target, 1))
    codes = slot_codes(horizon(prices, day(target), days=1))
    assert codes.size == np.unique(codes).size == quarters
    assert codes[0] == (60 if quarters == 92 else 0)
    assert (codes >= 1440).sum() == max(quarters - 96, 0)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("target, quarters", [*DST_DAYS.items(), ("2026-06-10", 96)])
def test_forecast_has_one_finite_value_per_interval(target: str, quarters: int, model: str) -> None:
    prices = local_market(day(target, -29), day(target, 1))
    values = predict(prices, day(target), model)
    assert values.shape == (quarters + 96,) and np.isfinite(values).all()
    assert predict(prices, day(target), model, days=1).shape == (quarters,)


@pytest.mark.parametrize("target", [name for name, quarters in DST_DAYS.items() if quarters == 92])
def test_spring_day_skips_the_missing_hour_of_the_donor(target: str) -> None:
    prices = local_market(day(target, -8), day(target, 1))
    price = prices[CMG_COLUMN]
    donor = price.loc[horizon(prices, day(target, -1), days=1)].to_numpy()
    assert donor.size == 96
    np.testing.assert_array_equal(predict(prices, day(target), "persist_d1", days=1), donor[4:])  # 01:00 -> 01:00


@pytest.mark.parametrize("target", [name for name, quarters in DST_DAYS.items() if quarters == 100])
def test_autumn_day_repeats_the_donor_block_in_both_passes(target: str) -> None:
    prices = local_market(day(target, -8), day(target, 1))
    donor = prices[CMG_COLUMN].loc[horizon(prices, day(target, -1), days=1)].to_numpy()
    values = predict(prices, day(target), "persist_d1", days=1)
    np.testing.assert_array_equal(values[:96], donor)
    np.testing.assert_array_equal(values[96:], donor[92:])  # fold=1 copia 23:00-23:45


def test_autumn_day_uses_the_second_pass_of_a_donor_that_has_it() -> None:
    prices = local_market(day("2025-04-05"), day("2026-04-05"), "1h")
    year_ago = SlotMeanForecaster("prueba", lambda target, decision, published: [day("2025-04-05")])
    decision_ts, target = local_day_start_utc(day("2026-04-04")), horizon(prices, day("2026-04-04"), days=1)
    donor = prices[CMG_COLUMN].loc[horizon(prices, day("2025-04-05"), days=1)].to_numpy()
    assert donor.size == len(target) == 25 and donor[23] != donor[24]
    values = checked_predict(year_ago, decision_ts, target, visible_history(prices, decision_ts, 0))
    np.testing.assert_array_equal(values, donor)


@pytest.mark.parametrize("target", [name for name, quarters in DST_DAYS.items() if quarters == 100])
def test_normal_day_ignores_the_second_pass_of_the_donor(target: str) -> None:
    prices = local_market(day(target, -8), day(target, 2))
    donor = prices[CMG_COLUMN].loc[horizon(prices, day(target), days=1)].to_numpy()
    values = predict(prices, day(target, 1), "persist_d1", days=1)
    np.testing.assert_array_equal(values, donor[:96])


@pytest.mark.parametrize("target", [name for name, quarters in DST_DAYS.items() if quarters == 92])
def test_missing_hour_of_a_spring_donor_comes_from_other_days(target: str) -> None:
    """Objetivo de 96 cuartos y donante de 92: nunca se rellena con otra hora ni queda NaN."""
    prices = local_market(day(target, -30), day(target, 8))
    price = prices[CMG_COLUMN]
    before = price.loc[horizon(prices, day(target, -1), days=1)].to_numpy()
    spring = price.loc[horizon(prices, day(target), days=1)].to_numpy()
    np.testing.assert_array_equal(
        predict(prices, day(target, 1), "persist_d1", days=1), np.concatenate((before[:4], spring))
    )
    others = [price.loc[horizon(prices, day(target, -k), days=1)].to_numpy()[:4] for k in (7, 14, 21)]
    np.testing.assert_allclose(predict(prices, day(target, 7), "dow_4w")[:4], np.mean(others, axis=0), rtol=1e-14)


# ---------------------------------------------------------------------------
# Desfase de publicación e historia mínima
# ---------------------------------------------------------------------------
def _profile_mean(prices: pd.DataFrame, donors: List[dt.date]) -> np.ndarray:
    return np.mean([prices[CMG_COLUMN].loc[horizon(prices, d, days=1)].to_numpy() for d in donors], axis=0)


def test_publication_lag_drops_unpublished_days_instead_of_older_ones() -> None:
    prices, d = local_market(day("2026-05-01"), day("2026-06-11")), day("2026-06-10")
    expected = {
        "persist_d1": [d - 2 * ONE_DAY],
        "persist_d7": [d - 7 * ONE_DAY],
        "sma_7d": [d - k * ONE_DAY for k in range(2, 8)],
        "dow_4w": [d - k * ONE_DAY for k in (7, 14, 21, 28)],
    }
    for model, donors in expected.items():
        np.testing.assert_allclose(
            predict(prices, d, model, lag=24, days=1), _profile_mean(prices, donors), rtol=1e-13, err_msg=model
        )


def test_a_partially_published_day_is_never_a_donor() -> None:
    prices, d = local_market(day("2026-05-01"), day("2026-06-11")), day("2026-06-10")
    for lag, last in ((0, 1), (1, 2), (24, 2), (25, 3)):
        history = visible_history(prices, local_day_start_utc(d), lag)
        assert last_complete_day(history) == d - last * ONE_DAY
        np.testing.assert_array_equal(
            predict(prices, d, "persist_d1", lag=lag, days=1), _profile_mean(prices, [d - last * ONE_DAY])
        )


@pytest.mark.parametrize("model, needed", [("persist_d1", 1), ("persist_d7", 7), ("sma_7d", 7), ("dow_4w", 28)])
def test_each_model_requires_exactly_its_history(model: str, needed: int) -> None:
    decision = day("2026-06-10")
    enough = local_market(decision - needed * ONE_DAY, decision + ONE_DAY)
    assert np.isfinite(predict(enough, decision, model)).all()
    with pytest.raises(InsufficientHistoryError, match="[Hh]istoria"):
        predict(enough.iloc[1:], decision, model)  # al primer día le falta 00:00


def test_a_lag_longer_than_the_donor_distance_is_an_explicit_error() -> None:
    prices, d = local_market(day("2026-05-01"), day("2026-06-11")), day("2026-06-10")
    assert np.isfinite(predict(prices, d, "persist_d7", lag=6 * 24, days=1)).all()
    with pytest.raises(InsufficientHistoryError, match="2026-06-03 a 2026-06-03"):
        predict(prices, d, "persist_d7", lag=7 * 24, days=1)
    with pytest.raises(InsufficientHistoryError, match="Ningún día donante"):
        predict(prices, d, "sma_7d", lag=7 * 24, days=1)


# ---------------------------------------------------------------------------
# Verificación en tiempo de ejecución
# ---------------------------------------------------------------------------
class _Fixed:
    """Modelo que devuelve lo que se le indique."""

    name = "prueba"

    def __init__(self, values: Any) -> None:
        self._values = values

    def predict(self, decision_ts: pd.Timestamp, target_timestamps: pd.DatetimeIndex, history_df: pd.DataFrame) -> Any:
        return self._values


def _with(value: float, position: int = 5) -> np.ndarray:
    values = np.arange(96.0)
    values[position] = value
    return values


@pytest.mark.parametrize(
    "values, message",
    [
        (_with(np.nan), "1 valores no finitos.*05:15"),
        (_with(np.inf), "no finitos"),
        (np.arange(95.0), r"forma \(95,\) para 96"),
        (np.arange(100.0), r"forma \(100,\) para 96"),
        (np.arange(96.0).reshape(-1, 1), "forma"),
    ],
)
def test_invalid_forecasts_never_reach_a_strategy(values: np.ndarray, message: str) -> None:
    prices = local_market(day("2026-06-09"), day("2026-06-10"))
    target = horizon(prices, day("2026-06-10"), days=1)
    with pytest.raises(ForecastError, match=message):
        checked_predict(_Fixed(values), target[0], target, prices)


def test_malformed_horizons_are_rejected() -> None:
    target = horizon(local_market(day("2026-06-10"), day("2026-06-10")), day("2026-06-10"), days=1)
    for bad in (target[:0], target.repeat(2), target.delete(3), target[::-1]):
        with pytest.raises(ForecastError, match="horizonte"):
            checked_predict(_Fixed(np.arange(float(len(bad)))), target[0], bad, pd.DataFrame())
