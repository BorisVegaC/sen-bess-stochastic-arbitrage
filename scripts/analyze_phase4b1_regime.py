"""Cambio de régimen del CMg por trimestre, sin entrenar ni optimizar nada (etapa ``regimen`` de la Fase 4B.1).

Responde por qué el spread de CRUCERO se comprimió en 2026 y el de P.MONTT se amplió. Usa el precio de 15 min desde
el 2024-07-15 hasta el último día definitivo y, de la Fase 4A, el pronóstico de ``sma_7d`` y el neto del techo, que
comienzan el 2024-08-12.

* ``regimen_trimestral.csv``: una fila por barra y trimestre.
* ``regimen_interanual.csv``: 2025 contra 2026 en las mismas fechas (desde el 1 de enero y desde el 1 de julio,
  hasta el 13 de diciembre), para que la estación del año no se confunda con el cambio. Los dos años se
  remuestrean por separado.
* ``regimen_perfil_horario.csv``: precio medio por hora local en esos mismos tramos.
"""

from __future__ import annotations

import datetime as dt
from itertools import product
from typing import Callable, Dict, Final, List, NamedTuple, Sequence, Tuple

import numpy as np
import pandas as pd

from analyze_phase4a_diagnostics import (
    ANNUAL,
    NET,
    NODES,
    Row,
    Runs,
    Sampler,
    annual_rate,
    columns,
    interval,
    mean_of_days,
    short,
    show,
    take,
)
from analyze_phase4a_diagnostics import Market as SavedMarket
from backtest.baseline_runs import HELD, ORACLE
from backtest.diagnostics import WINDOWS, Span, calendar_periods
from backtest.inference import Estimate, percentile_interval, ratio
from backtest.metrics import daily_rank_correlation
from data.schema import CMG_COLUMN, TZ_LOCAL

DATA_START: Final[dt.date] = dt.date(2024, 7, 15)
DEAR_USD_MWH: Final[float] = 100.0
DECOUPLED_USD_MWH: Final[float] = 50.0
NIGHT: Final[Tuple[int, ...]] = (18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6)
SOLAR: Final[Tuple[int, ...]] = tuple(range(10, 18))
SPANS: Final[Dict[str, int]] = {"desde el 1 de enero": 1, "desde el 1 de julio": 7}  # mes en que parte cada tramo
_BIN: Final[float] = 0.5  # USD/MWh: resolución del intervalo del P95


class DailyRegime(NamedTuple):
    """Sumandos diarios de una barra.

    Attributes:
        means: Cifras que se promedian entre días.
        shares: Nombre -> intervalos que cumplen una condición, por día.
        prices: Nombre -> suma de precios en un grupo de horas y cuántos intervalos tiene, por día.
        intervals: Intervalos de cada día.
        histogram: Precios por día en tramos de ``_BIN``.
        values: Precio de cada intervalo y su fecha.
    """

    means: pd.DataFrame
    shares: pd.DataFrame
    prices: Dict[str, pd.DataFrame]
    intervals: pd.DataFrame
    histogram: pd.DataFrame
    values: pd.Series


def _local(index: pd.Index) -> Tuple[pd.DatetimeIndex, np.ndarray]:
    """Fecha y hora local de cada intervalo."""
    local = pd.DatetimeIndex(index).tz_convert(TZ_LOCAL)
    return local.tz_localize(None).normalize(), local.hour.to_numpy()


def daily_regime(price: pd.Series, other: pd.Series, runs: Runs, saved: SavedMarket, node: str) -> DailyRegime:
    """Resume cada día de ``price``; ``other`` es la otra barra, en los mismos instantes."""
    day, hour = _local(price.index)
    by_day = price.groupby(day)
    within_hour = price.groupby([day, price.index.floor("h")]).std(ddof=0).groupby(level=0).mean()
    skill = pd.Series(
        daily_rank_correlation(saved.price[node].to_numpy(), saved.forecast[0][node].to_numpy(), saved.day),
        index=saved.day.unique(),
    )
    p10, p90 = by_day.quantile(0.1), by_day.quantile(0.9)
    means = pd.DataFrame({"spread_p90_p10_usd_mwh": p90 - p10, "p10_usd_mwh": p10, "p90_usd_mwh": p90,
                          "std_intrahora_usd_mwh": within_hour, "spearman_sma_7d": skill}).reindex(p10.index)
    conditions = {"cero_pct": price == 0.0, "sobre_100_pct": price > DEAR_USD_MWH,
                  "mas_cara_que_la_otra_pct": price > other + DECOUPLED_USD_MWH}
    hours = {"media_usd_mwh": range(24), "noche_usd_mwh": NIGHT, "solar_usd_mwh": SOLAR}
    groups = {}
    for name, chosen in hours.items():
        inside = np.isin(hour, list(chosen))
        part = price[inside].groupby(day[inside])
        groups[name] = pd.DataFrame({"suma": part.sum(), "n": part.count()}).reindex(p10.index)
    edges = np.arange(0.0, price.max() + 2 * _BIN, _BIN)
    number = pd.factorize(day)[0]
    histogram = np.histogram2d(number, price, bins=(np.arange(number[-1] + 2) - 0.5, edges))[0]
    return DailyRegime(
        means,
        pd.DataFrame({name: flag.groupby(day).sum() for name, flag in conditions.items()}),
        groups,
        by_day.count().to_frame("n"),
        pd.DataFrame(histogram, index=p10.index, columns=edges[1:]),
        pd.Series(price.to_numpy(), index=day),
    )


def upper_quantile(regime: DailyRegime, spans: Sequence[Span], counts: np.ndarray, level: float = 0.95) -> Estimate:
    """Cuantil de los precios de 15 min; el intervalo se lee de los histogramas diarios remuestreados."""
    inside = np.zeros(len(regime.values), dtype=bool)
    for first, last in spans:
        inside |= (regime.values.index >= pd.Timestamp(first)) & (regime.values.index <= pd.Timestamp(last))
    drawn = np.cumsum(counts @ take(regime.histogram, spans), axis=1)
    reached = (drawn >= level * drawn[:, -1:]).argmax(axis=1)
    low, high = percentile_interval(regime.histogram.columns.to_numpy(dtype=np.float64)[reached])
    return Estimate(np.quantile(regime.values[inside], level), low, high)


Measure = Callable[[Sequence[Span], np.ndarray], Tuple[float, np.ndarray]]


def _measures(regime: DailyRegime) -> Dict[str, Measure]:
    """Cada cifra como función de los tramos y las réplicas: valor en la muestra y en cada réplica."""

    def mean(name: str) -> Measure:
        def value(spans: Sequence[Span], counts: np.ndarray) -> Tuple[float, np.ndarray]:
            values = take(regime.means[[name]], spans)[:, 0]
            valid = np.isfinite(values)
            sums = np.stack([np.where(valid, values, 0.0), valid], axis=-1)
            return float(ratio(sums.sum(axis=0))), ratio(counts @ sums)
        return value

    def quotient(part: pd.DataFrame, whole: pd.DataFrame, scale: float) -> Measure:
        def value(spans: Sequence[Span], counts: np.ndarray) -> Tuple[float, np.ndarray]:
            sums = np.hstack([scale * take(part, spans), take(whole, spans)])
            return float(ratio(sums.sum(axis=0))), ratio(counts @ sums)
        return value

    return {
        **{name: mean(name) for name in regime.means},
        **{name: quotient(regime.shares[[name]], regime.intervals, 100.0) for name in regime.shares},
        **{name: quotient(table[["suma"]], table[["n"]], 1.0) for name, table in regime.prices.items()},
    }


def table_quarters(regimes: Dict[str, DailyRegime], runs: Runs, sampler: Sampler) -> pd.DataFrame:
    """Todas las cifras por trimestre, cada una con su intervalo."""
    rows: List[Row] = []
    for kind, name, spans in calendar_periods(DATA_START, WINDOWS["517d"][1]):
        if kind != "trimestre":
            continue
        counts = sampler(spans)
        settled = [(max(first, WINDOWS["854d"][0]), last) for first, last in spans]  # la Fase 4A parte el 12 de agosto
        ceiling_counts = sampler(settled)
        for node, regime in regimes.items():
            row: Row = {"node": node, "trimestre": name, "desde": spans[0][0], "hasta": spans[0][1],
                        "n_dias": counts.shape[1]}
            for label, measure in _measures(regime).items():
                value, replicas = measure(spans, counts)
                row.update(columns(label, Estimate(np.array(value), *percentile_interval(replicas))))
            row.update(columns("p95_usd_mwh", upper_quantile(regime, spans, counts)))
            ceiling = take(runs.daily[NET][[(node, 100_000.0, 0, HELD, ORACLE)]], settled)
            row.update(columns("techo_usd_mw_yr", annual_rate(ceiling, take(runs.hours, settled), ceiling_counts), 0))
            rows.append(row)
    return pd.DataFrame(rows)


def year_spans(first_month: int) -> Dict[int, List[Span]]:
    """Las mismas fechas de 2025 y de 2026, hasta el último día definitivo."""
    last = WINDOWS["517d"][1]
    return {year: [(dt.date(year, first_month, 1), dt.date(year, last.month, last.day))] for year in (2025, 2026)}


def table_years(regimes: Dict[str, DailyRegime], runs: Runs, sampler: Sampler) -> pd.DataFrame:
    """2025 y 2026 en las mismas fechas, y su diferencia."""
    rows: List[Row] = []
    for (title, month), node in product(SPANS.items(), regimes):
        years, net = year_spans(month), runs.daily[NET][[(node, 100_000.0, 0, HELD, ORACLE)]]

        def ceiling(spans: Sequence[Span], drawn: np.ndarray, net: pd.DataFrame = net) -> Tuple[float, np.ndarray]:
            sums = np.hstack([ANNUAL * take(net, spans), take(runs.hours, spans)])
            return float(ratio(sums.sum(axis=0))), ratio(drawn @ sums)

        for label, measure in {**_measures(regimes[node]), "techo_usd_mw_yr": ceiling}.items():
            before, after = (measure(years[year], sampler(years[year])) for year in (2025, 2026))
            row: Row = {"tramo": title, "node": node, "medida": label}
            for name, value, replicas in (("2025", *before), ("2026", *after),
                                          ("cambio", after[0] - before[0], after[1] - before[1])):
                row.update(columns(name, Estimate(np.array(value), *percentile_interval(replicas))))
            rows.append(row)
    return pd.DataFrame(rows)


def table_profile(prices: pd.DataFrame, sampler: Sampler) -> pd.DataFrame:
    """Precio medio por hora local en 2025 y 2026, en las mismas fechas."""
    day, hour = _local(prices.index)
    rows: List[Row] = []
    for title, month in SPANS.items():
        for year, spans in year_spans(month).items():
            inside = (day >= pd.Timestamp(spans[0][0])) & (day <= pd.Timestamp(spans[0][1]))
            table = prices[inside].groupby([day[inside], hour[inside]]).mean()
            for node in NODES:
                by_hour = table[node].unstack()  # las 00 h no existen el día que parte el horario de verano
                result = mean_of_days(by_hour.to_numpy(), sampler(spans))
                rows += [{"tramo": title, "node": node, "anio": year, "hora": number,
                          **columns("cmg_usd_mwh", result, number)} for number in range(24)]
    return pd.DataFrame(rows)


def regime_tables(
    markets: Dict[str, pd.DataFrame], runs: Runs, saved: SavedMarket, sampler: Sampler
) -> Dict[str, pd.DataFrame]:
    """Nombre de archivo -> tabla.

    Args:
        markets: Barra -> serie canónica de 15 min desde ``DATA_START`` hasta el último día definitivo.
        runs, saved: Salida de ``load_runs``.
        sampler: Réplicas por período.
    """
    prices = pd.DataFrame({node: markets[node][CMG_COLUMN] for node in NODES})
    regimes = {node: daily_regime(prices[node], prices[other], runs, saved, node)
               for node, other in zip(NODES, NODES[::-1])}
    return {
        "regimen_trimestral": table_quarters(regimes, runs, sampler),
        "regimen_interanual": table_years(regimes, runs, sampler),
        "regimen_perfil_horario": table_profile(prices, sampler),
    }


def print_regime(tables: Dict[str, pd.DataFrame]) -> None:
    """Resumen en consola."""
    shown = {"spread": ("spread_p90_p10_usd_mwh", 1.0, 0), "% CMg = 0": ("cero_pct", 1.0, 0),
             "% CMg > 100": ("sobre_100_pct", 1.0, 0), "P95": ("p95_usd_mwh", 1.0, 0),
             "std intra-hora": ("std_intrahora_usd_mwh", 1.0, 1), "Spearman sma_7d": ("spearman_sma_7d", 1.0, 2),
             "techo, mil": ("techo_usd_mw_yr", 1e-3, 0)}
    for node in NODES:
        data = tables["regimen_trimestral"].query("node == @node")
        show(f"RÉGIMEN DE PRECIOS, {short(node)} (USD/MWh; techo en miles de USD/MW-año; IC de 95 %)", pd.DataFrame({
            "trimestre": data["trimestre"].to_numpy(),
            **{label: [interval(row, name, scale, digits) for _, row in data.iterrows()]
               for label, (name, scale, digits) in shown.items()}}))
    names = {"spread_p90_p10_usd_mwh": "spread diario P90-P10", "p90_usd_mwh": "  P90 del día",
             "p10_usd_mwh": "  P10 del día", "noche_usd_mwh": "precio medio 18-06 h",
             "solar_usd_mwh": "precio medio 10-17 h", "cero_pct": "% CMg = 0", "sobre_100_pct": "% CMg > 100",
             "mas_cara_que_la_otra_pct": "% > otra barra + 50", "std_intrahora_usd_mwh": "std intra-hora",
             "spearman_sma_7d": "Spearman de sma_7d", "techo_usd_mw_yr": "techo, mil USD/MW-año"}
    scales = [1e-3 if name == "techo_usd_mw_yr" else 1.0 for name in names]
    digits = [2 if name == "spearman_sma_7d" else 1 for name in names]
    for title in SPANS:
        cells: Dict[str, List[str]] = {"medida": list(names.values())}
        for node in NODES:
            data = tables["regimen_interanual"].query("tramo == @title and node == @node")
            chosen = [row for _, row in data.set_index("medida").loc[list(names)].iterrows()]
            cells[f"{short(node)} 2025 -> 2026"] = [
                f"{row['2025'] * k:.{n}f} -> {row['2026'] * k:.{n}f}" for row, k, n in zip(chosen, scales, digits)]
            cells[f"{short(node)}, cambio"] = [
                interval(row, "cambio", k, n) for row, k, n in zip(chosen, scales, digits)]
        show(f"2025 CONTRA 2026, {title} hasta el 13 de diciembre", pd.DataFrame(cells))
