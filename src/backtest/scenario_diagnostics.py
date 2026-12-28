"""Diagnósticos de la Fase 4B.2 que no eligen nada: ingreso de un plan fijo, estabilidad del CVaR y ablaciones.

El CVaR del despacho no se calcula sobre precios sino sobre el **ingreso de un plan**, que depende de cómo se mueven
juntas las horas. Por eso los escenarios se contrastan también sobre la posición del despacho determinístico: un plan
que no se eligió mirando esos escenarios.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from backtest.baseline_runs import RunSpec, dispatch_baseline
from backtest.diagnostics import Span
from backtest.forecast_store import FORECAST, StoredForecaster
from backtest.metrics import daily_table
from backtest.model_selection import SELECTION_RREP
from backtest.risk import tail_mean
from backtest.scenario_store import scenario_days
from backtest.settlement import settle
from backtest.walk_forward import evaluation_slice
from forecasting.features import HOURS, slot_positions
from forecasting.scenarios import ScenarioConfig
from physics.battery import BatteryBESS

STABILITY_SEEDS: int = 20
STABILITY_EVERY: int = 6  # un día de cada tantos: la desviación entre semillas no necesita todos


# ---------------------------------------------------------------------------
# Ingreso de un plan fijo
# ---------------------------------------------------------------------------
def hourly_position(ledger: pd.DataFrame, first_day: dt.date, n_days: int) -> np.ndarray:
    """Energía neta vendida por hora local, ``(días, 24)``, en MWh por MW instalado.

    Args:
        ledger: Despacho horario ejecutado, con ``timestamp_local``.
        first_day: Primer día de la salida.
        n_days: Número de días; los demás del despacho se ignoran.
    """
    day = (ledger["timestamp_local"].dt.tz_localize(None).dt.normalize() - pd.Timestamp(first_day)).dt.days.to_numpy()
    inside = (day >= 0) & (day < n_days)
    hour = slot_positions(pd.DatetimeIndex(ledger.index), HOURS)
    net = (ledger["discharge_mw"] - ledger["charge_mw"]).to_numpy() / BatteryBESS().power_max_mw
    out = np.zeros((n_days, HOURS))
    np.add.at(out, (day[inside], hour[inside]), net[inside])
    return out


def reference_position(
    point: pd.DataFrame, prices: pd.DataFrame, sha256: str, node: str, info_lag_hours: int, span: Span
) -> np.ndarray:
    """Posición del despacho determinístico del pronóstico puntual en ``span`` (apta para un proceso hijo)."""
    spec = RunSpec(node, *span, SELECTION_RREP, info_lag_hours, "referencia", "1h", sha256)
    ledger = dispatch_baseline(spec, prices, StoredForecaster("referencia", point))
    return hourly_position(ledger, span[0], (span[1] - span[0]).days + 1)


def position_revenue(prices: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Ingreso diario [USD/MW] de una posición: ``(días,)`` si los precios son ``(días, 24)``.

    Con escenarios ``(días, S, 24)`` entrega ``(días, S)``.
    """
    held = position if prices.ndim == 2 else position[:, None]
    return np.asarray(np.nansum(prices * held, axis=-1))


def stability(
    prices: pd.DataFrame,
    point: pd.DataFrame,
    quantiles: pd.DataFrame,
    node: str,
    info_lag_hours: int,
    span: Span,
    configs: Sequence[ScenarioConfig],
    position: np.ndarray,
    sizes: Sequence[int],
    tail: float,
) -> List[Dict[str, Any]]:
    """Cuánto cambia el CVaR previsto del mismo plan al sortear otra vez, según el número de escenarios."""
    rows, first = [], span[0].toordinal()
    trial = [replace(config, size=size, seed=config.seed + seed)
             for config in configs for size in sizes for seed in range(STABILITY_SEEDS)]
    values: Dict[ScenarioConfig, List[float]] = {config: [] for config in trial}
    for offset in range(0, len(position), STABILITY_EVERY):
        if np.abs(position[offset]).sum() > 0.0:
            day = dt.date.fromordinal(first + offset)
            books = scenario_days(prices, point, quantiles, info_lag_hours, (day, day), trial)
            for config, book in zip(trial, books):
                revenue = position_revenue(book.paths, position[[offset]])[0]
                values[config].append(float(tail_mean(revenue, tail, np.ones((1, revenue.size)))[0]))
    for config in configs:
        for size in sizes:
            drawn = np.array([values[each] for each in trial
                              if each.generator == config.generator and each.size == size])
            rows.append({"node": node, "lag": info_lag_hours, "generador": config.generator, "escenarios": size,
                         "cvar90_previsto_usd_mw_dia": drawn.mean(),
                         "desv_entre_semillas": drawn.std(axis=0).mean(),
                         "dias": drawn.shape[1], "semillas": drawn.shape[0]})
    return rows


# ---------------------------------------------------------------------------
# Ablaciones del determinístico
# ---------------------------------------------------------------------------
def _day_mean(table: pd.DataFrame) -> np.ndarray:
    """Media de cada día pronosticado, repetida en todas sus horas."""
    day = table["timestamp_local"].dt.tz_localize(None).dt.normalize()
    return np.asarray(table.groupby(["decision_date", day])[FORECAST].transform("mean"))


def scaled_spread(table: pd.DataFrame, factor: float) -> pd.DataFrame:
    """El mismo pronóstico con las desviaciones de la media de cada día multiplicadas por ``factor``, sin negativos."""
    mean = _day_mean(table)
    return table.assign(**{FORECAST: np.maximum(mean + factor * (table[FORECAST] - mean), 0.0)})


def with_level(shape: pd.DataFrame, level: pd.DataFrame) -> pd.DataFrame:
    """La forma horaria de un pronóstico con la media diaria de otro, sin negativos.

    Separa en dos lo que cambia al reemplazar un pronóstico por otro: el nivel del día y los diferenciales entre horas.

    Args:
        shape: Aporta la desviación de cada hora respecto de la media de su día.
        level: Aporta esa media; debe cubrir los mismos intervalos.

    Raises:
        ValueError: Los intervalos difieren.
    """
    if not np.array_equal(shape["timestamp_utc"], level["timestamp_utc"]):
        raise ValueError("Ambos pronósticos deben cubrir los mismos intervalos.")
    return shape.assign(**{FORECAST: np.maximum(shape[FORECAST] - _day_mean(shape) + _day_mean(level), 0.0)})


def ablation_run(spec: RunSpec, prices: pd.DataFrame, table: pd.DataFrame, seen_rrep: float) -> pd.DataFrame:
    """Serie diaria de despachar ``table`` creyendo que el reemplazo cuesta ``seen_rrep``.

    El desgaste se liquida al costo verdadero, el de ``spec`` (apta para un proceso hijo).
    """
    battery, believed = BatteryBESS(), replace(spec, replacement_cost_usd_per_mwh=seen_rrep)
    dispatch = dispatch_baseline(believed, prices, StoredForecaster(spec.model, table))
    market = evaluation_slice(prices, spec.start_eval, spec.end_eval)
    return daily_table(settle(market, dispatch, battery, spec.degradation()).ledger, battery)
