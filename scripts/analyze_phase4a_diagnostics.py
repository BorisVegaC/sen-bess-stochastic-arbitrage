"""Diagnóstico estadístico de las corridas de la Fase 4A (etapa 4A.5).

Uso, desde la raíz del repo::

    python scripts/analyze_phase4a_diagnostics.py [--input-dir results/phase4a]
        [--output-dir results/phase4a_diagnostics] [--block 14] [--replicas 5000] [--seed 20240812]

Lee las 168 corridas guardadas (2 barras, 2 ``R_rep``, 2 desfases, 3 resoluciones y 7 modelos),
verifica que compartan precios y parámetros, y escribe tablas CSV, ``resumen.json`` y figuras PNG. No
optimiza nada: los mismos archivos y la misma semilla dan el mismo resultado.

Convenciones
------------
* ``*_usd_mw_yr`` divide por la potencia nominal y anualiza con 8760 h; ``*_pct`` son porcentajes.
* ``*_lo95`` y ``*_hi95`` son el intervalo de 95 % del bootstrap estacionario por días. Las réplicas de un
  período son las mismas para todas las series, así que toda diferencia es pareada.
* ``t_hac*`` y ``p_hac*`` usan varianza de Newey-West con esos rezagos; ``p_holm`` ajusta ``p_hac14`` por el
  número de comparaciones de la misma familia, ventana y resolución.
* Salvo la tabla de ventanas, todo usa los 854 días con CMg definitivo.
* El techo no depende del desfase de publicación: sus comparaciones se informan solo con desfase 0.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, Final, List, NamedTuple, Optional, Sequence, Tuple

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
for _folder in (ROOT / "src", ROOT / "scripts"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.baseline_runs import BASELINES, HELD, ORACLE, REACTIVE, RunSpec  # noqa: E402
from backtest.diagnostics import (  # noqa: E402
    WINDOWS,
    Span,
    calendar_periods,
    cut_days,
    split_regret,
    top_days,
    top_sum,
)
from backtest.inference import (  # noqa: E402
    Estimate,
    correlation,
    correlation_moments,
    estimate,
    holm,
    mean_test,
    percentile_interval,
    ratio,
    stationary_bootstrap,
)
from backtest.metrics import HOURS_PER_YEAR  # noqa: E402
from backtest.run_store import RunFiles, is_complete, load_report, run_files  # noqa: E402
from data.atomic_io import json_writer, write_files_atomically  # noqa: E402
from data.schema import CMG_COLUMN  # noqa: E402
from physics.battery import BatteryBESS  # noqa: E402

PMONTT, CRUCERO = NODES = ("P.MONTT_______220", "CRUCERO_______220")
RREPS: Final[Tuple[float, ...]] = (100_000.0, 300_000.0)
LAGS: Final[Tuple[int, ...]] = (0, 24)
FINE: Final[str] = "15min"
SMA, DOW = "sma_7d", "dow_4w"
KEY_MODELS: Final[Tuple[str, ...]] = (ORACLE, SMA, DOW, REACTIVE)
FULL, BASE = "861d", "854d"
HAC_LAGS: Final[Tuple[int, int]] = (7, 14)
TAILS: Final[Tuple[float, float]] = (0.05, 0.10)
BLOCKS: Final[Dict[str, range]] = {f"{h:02d}-{h + 5:02d} h": range(h, h + 6) for h in (0, 6, 12, 18)}
PRE_HOLDOUT: Final[str] = "previo al holdout"
TRAILING_DAYS: Final[int] = 90
ANNUAL: Final[float] = HOURS_PER_YEAR / BatteryBESS().power_max_mw  # USD -> USD/MW-año, dividido por las horas

RunKey = Tuple[str, float, int, str, str]  # barra, R_rep, desfase, resolución y modelo
Row = Dict[str, Any]


def short(node: str) -> str:
    """Nombre de la barra sin relleno ni tensión."""
    return node.split("_")[0]


# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------
class Runs(NamedTuple):
    """Series diarias de todas las corridas.

    Attributes:
        daily: Columna de la tabla diaria -> matriz con una fila por día y una columna por ``RunKey``.
        hours: Horas de cada día local (23, 24 o 25).
        fingerprints: SHA-256 de los precios de cada barra.
    """

    daily: Dict[str, pd.DataFrame]
    hours: pd.DataFrame
    fingerprints: Dict[str, str]


class Market(NamedTuple):
    """Precio realizado y pronóstico de ``sma_7d`` cada 15 min; una columna por barra.

    Attributes:
        price: CMg realizado [USD/MWh].
        forecast: Desfase -> pronóstico vigente al operar.
        day: Fecha local de cada intervalo.
        hour: Hora local de cada intervalo.
    """

    price: pd.DataFrame
    forecast: Dict[int, pd.DataFrame]
    day: pd.DatetimeIndex
    hour: np.ndarray


DAILY_COLUMNS: Final[Tuple[str, ...]] = (
    "pnl_daily_net_usd", "pnl_daily_gross_usd", "desgaste_usd", "energy_discharged_mwh", "efc_approx",
    "soc_start_mwh", "soc_end_mwh",
)
NET, GROSS, WEAR, ENERGY, EFC, SOC_START, SOC_END = DAILY_COLUMNS


def _index_reports(folder: Path) -> Dict[RunKey, Tuple[RunFiles, Dict[str, Any]]]:
    """Corridas de la carpeta según sus parámetros, no según el nombre del archivo."""
    found: Dict[RunKey, Tuple[RunFiles, Dict[str, Any]]] = {}
    for path in sorted(folder.glob("*.json")):
        report = load_report(path)
        if report is not None:
            identity = report["identity"]
            rrep = float(identity["degradation"]["replacement_cost_usd_per_mwh"])
            key = (identity["node"], rrep, identity["info_lag_hours"], identity["resolution"], report["label"])
            found[key] = (run_files(folder, path.stem), report)
    return found


def load_runs(folder: Path) -> Tuple[Runs, Market]:
    """Lee la matriz completa y comprueba que sus corridas sean comparables.

    Raises:
        ValueError: Falta una corrida, o alguna usó otros precios o parámetros, o no concilia con su resumen.
    """
    found = _index_reports(folder)
    required: List[RunKey] = list(product(NODES, RREPS, LAGS, (FINE, "1h", HELD), BASELINES))
    missing = [key for key in required if key not in found]
    if missing:
        raise ValueError(f"Faltan {len(missing)} de {len(required)} corridas en {folder}; la primera es {missing[0]}.")
    fingerprints = {node: found[node, RREPS[0], LAGS[0], FINE, ORACLE][1]["identity"]["data_sha256"] for node in NODES}
    tables: Dict[RunKey, pd.DataFrame] = {}
    for key in required:
        node, rrep, lag, resolution, model = key
        files, report = found[key]
        spec = RunSpec(node, *WINDOWS[FULL], rrep, lag, model, "15min" if resolution == FINE else "1h",
                       fingerprints[node])
        if not is_complete(folder, files.json.stem, spec.identity(resolution)):
            raise ValueError(f"{files.json.name}: incompleta, o hecha con otros precios, rango o parámetros.")
        table = cut_days(pd.read_parquet(files.daily).set_index("date"), *WINDOWS[FULL])
        gap = abs(float(table[NET].sum()) - report["summary"]["neto_usd"])
        if not gap < 1e-6:
            raise ValueError(f"{files.daily.name}: su suma difiere en {gap:.3g} USD del resumen.")
        tables[key] = table
    names = ["node", "rrep", "lag", "resolution", "model"]
    daily = {
        column: pd.concat({key: table[column] for key, table in tables.items()}, axis=1, names=names)
        for column in DAILY_COLUMNS
    }
    hours = tables[required[0]][["n_intervals"]] / 4.0  # la primera corrida es a 15 min
    return Runs(daily, hours, fingerprints), _load_market(found)


def _load_market(found: Dict[RunKey, Tuple[RunFiles, Dict[str, Any]]]) -> Market:
    """Precios y pronósticos, tomados del despacho guardado a 15 min."""
    def dispatch(node: str, lag: int) -> pd.DataFrame:
        columns = ["timestamp_local", CMG_COLUMN, "forecast_usd_mwh"]
        return pd.read_parquet(found[node, RREPS[0], lag, FINE, SMA][0].dispatch, columns=columns)

    ledgers = {(node, lag): dispatch(node, lag) for node in NODES for lag in LAGS}
    local = ledgers[PMONTT, 0]["timestamp_local"].dt
    return Market(
        pd.DataFrame({node: ledgers[node, 0][CMG_COLUMN] for node in NODES}),
        {lag: pd.DataFrame({node: ledgers[node, lag]["forecast_usd_mwh"] for node in NODES}) for lag in LAGS},
        pd.DatetimeIndex(local.tz_localize(None).dt.normalize()),
        local.hour.to_numpy(),
    )


# ---------------------------------------------------------------------------
# Períodos y estimaciones
# ---------------------------------------------------------------------------
class Sampler:
    """Réplicas de cada período. Dependen solo de la semilla y de sus fechas, no del orden de cálculo."""

    def __init__(self, mean_block: float, replicas: int, seed: int) -> None:
        self._block, self._replicas, self._seed = mean_block, replicas, seed
        self._cached = lru_cache(maxsize=6)(self._draw)

    def _draw(self, spans: Tuple[Span, ...]) -> np.ndarray:
        lengths = [(last - first).days + 1 for first, last in spans]
        seed = [self._seed, *(day.toordinal() for span in spans for day in span)]
        return stationary_bootstrap(lengths, self._block, self._replicas, seed)

    def __call__(self, spans: Sequence[Span]) -> np.ndarray:
        return self._cached(tuple(spans))


def take(table: pd.DataFrame, spans: Sequence[Span]) -> np.ndarray:
    """Filas de una tabla diaria en esos tramos."""
    return np.vstack([cut_days(table, *span).to_numpy(dtype=np.float64) for span in spans])


def annual_rate(usd: np.ndarray, hours: np.ndarray, counts: np.ndarray) -> Estimate:
    """USD por día -> USD/MW-año, con su intervalo. Una columna por serie."""
    return estimate(counts, np.stack([usd * ANNUAL, np.broadcast_to(hours, usd.shape)], axis=-1), ratio)


def mean_of_days(values: np.ndarray, counts: np.ndarray) -> Estimate:
    """Media de una cifra diaria sin contar los días en que no está definida."""
    valid = np.isfinite(values)
    return estimate(counts, np.stack([np.where(valid, values, 0.0), valid.astype(np.float64)], axis=-1), ratio)


def columns(name: str, result: Estimate, position: Any = ...) -> Row:
    """``name`` con sus extremos ``_lo95`` y ``_hi95``, para la serie ``position``."""
    value, low, high = (float(part[position]) for part in result)
    return {name: value, f"{name}_lo95": low, f"{name}_hi95": high}


# ---------------------------------------------------------------------------
# A. Ventanas y calendario
# ---------------------------------------------------------------------------
def table_windows(runs: Runs, sampler: Sampler) -> pd.DataFrame:
    """Las 168 corridas en las 4 ventanas, recortadas de la misma serie diaria."""
    keys: List[RunKey] = list(runs.daily[NET].columns)
    ceiling = [keys.index((*key[:4], ORACLE)) for key in keys]
    rows = []
    for window, span in WINDOWS.items():
        counts, hours = sampler([span]), take(runs.hours, [span])
        data = {name: take(runs.daily[name], [span]) for name in DAILY_COLUMNS}
        net, top = data[NET], data[NET][:, ceiling]
        rate, regret = annual_rate(net, hours, counts), annual_rate(top - net, hours, counts)
        capture = estimate(counts, np.stack([net, top], axis=-1), ratio)
        for number, (node, rrep, lag, resolution, model) in enumerate(keys):
            rows.append({
                "ventana": window, "desde": span[0], "hasta": span[1], "n_dias": len(net), "node": node,
                "rrep": rrep, "lag": lag, "resolution": resolution, "track": BASELINES[model], "model": model,
                **columns("neto_usd_mw_yr", rate, number), **columns("capture_rate_net", capture, number),
                **columns("regret_usd_mw_yr", regret, number),
                "neto_usd": net[:, number].sum(), "ingreso_menos_vom_usd": data[GROSS][:, number].sum(),
                "desgaste_usd": data[WEAR][:, number].sum(), "efc": data[EFC][:, number].sum(),
                "dias_neto_negativo_pct": 100.0 * float((net[:, number] < -1e-6).mean()),
                "soc_start_mwh": data[SOC_START][0, number], "soc_end_mwh": data[SOC_END][-1, number],
            })
    return pd.DataFrame(rows)


def table_calendar(runs: Runs, sampler: Sampler) -> pd.DataFrame:
    """Neto de cada barra, y su diferencia, por año, trimestre y estación."""
    keys, rows = list(product(RREPS, LAGS, KEY_MODELS)), []
    net, top = (
        [runs.daily[NET][[(node, rrep, lag, FINE, label or model) for rrep, lag, model in keys]] for node in NODES]
        for label in (None, ORACLE)
    )
    for kind, name, spans in calendar_periods(*WINDOWS[BASE]):
        counts, hours = sampler(spans), take(runs.hours, spans)
        south, north = (take(table, spans) for table in net)
        ceilings = [take(table, spans).sum(axis=0) for table in top]
        rates = [annual_rate(usd, hours, counts) for usd in (south, north, north - south)]
        for number, (rrep, lag, model) in enumerate(keys):
            rows.append({
                "tipo": kind, "periodo": name, "n_dias": len(hours), "rrep": rrep, "lag": lag, "model": model,
                **{key: value for label, rate in zip(("pmontt", "crucero", "crucero_menos_pmontt"), rates)
                   for key, value in columns(f"{label}_usd_mw_yr", rate, number).items()},
                "pmontt_capture_rate_net": south[:, number].sum() / ceilings[0][number],
                "crucero_capture_rate_net": north[:, number].sum() / ceilings[1][number],
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# B. Inferencia
# ---------------------------------------------------------------------------
def table_premium(runs: Runs, sampler: Sampler) -> pd.DataFrame:
    """Prima de operar a 15 min sobre el despacho horario liquidado a 15 min."""
    keys, rows = list(product(NODES, RREPS, LAGS, BASELINES)), []
    fine, held = (
        runs.daily[NET][[(node, rrep, lag, label, model) for node, rrep, lag, model in keys]] for label in (FINE, HELD)
    )
    for window, span in WINDOWS.items():
        counts, hours, base = sampler([span]), take(runs.hours, [span]), take(held, [span])
        premium = take(fine, [span]) - base
        total = Estimate(premium.sum(axis=0), *percentile_interval(counts @ premium))
        rate = annual_rate(premium, hours, counts)
        relative = estimate(counts, np.stack([100.0 * premium, base], axis=-1), ratio)
        solid = annual_rate(base, hours, counts).low > 0.0  # sin una base positiva el porcentaje no significa nada
        for number, (node, rrep, lag, model) in enumerate(keys):
            rows.append({
                "ventana": window, "node": node, "rrep": rrep, "lag": lag, "model": model,
                **columns("prima_15min_usd", total, number), **columns("prima_15min_usd_mw_yr", rate, number),
                **(columns("prima_15min_pct", relative, number) if solid[number] else {}),
            })
    return pd.DataFrame(rows)


def _comparisons(net: pd.DataFrame) -> List[Tuple[Row, pd.Series]]:
    """Diferenciales diarios ``A - B`` que se contrastan contra cero."""
    out: List[Tuple[Row, pd.Series]] = []

    def add(family: str, node: str, rrep: float, lag: int, resolution: str, names: Tuple[str, str],
            difference: pd.Series) -> None:
        label = {"familia": family, "node": node, "rrep": rrep, "lag": lag, "resolution": resolution}
        out.append(({**label, "A": names[0], "B": names[1]}, difference))

    for node, rrep, lag, resolution in product(NODES, RREPS, LAGS, (FINE, HELD)):
        for rival in (DOW, "persist_d1", "persist_d7"):
            ours, theirs = (net[node, rrep, lag, resolution, model] for model in (SMA, rival))
            add("day-ahead", node, rrep, lag, resolution, (SMA, rival), ours - theirs)
    for node, rrep, lag, model in product(NODES, RREPS, LAGS, (ORACLE, SMA, REACTIVE)):
        if model != ORACLE or lag == 0:
            fine, held = (net[node, rrep, lag, resolution, model] for resolution in (FINE, HELD))
            add("prima 15 min", node, rrep, lag, FINE, (f"{model} {FINE}", f"{model} {HELD}"), fine - held)
    for rrep, lag in product(RREPS, LAGS):
        gap = {m: net[CRUCERO, rrep, lag, FINE, m] - net[PMONTT, rrep, lag, FINE, m] for m in (ORACLE, SMA)}
        for model in (ORACLE, SMA) if lag == 0 else (SMA,):
            names = (f"{short(CRUCERO)} {model}", f"{short(PMONTT)} {model}")
            add("entre barras", "ambas", rrep, lag, FINE, names, gap[model])
        names = (f"brecha {SMA}", f"brecha {ORACLE}")
        add("entre barras", "ambas", rrep, lag, FINE, names, gap[SMA] - gap[ORACLE])
    return out


def table_tests(runs: Runs, sampler: Sampler) -> pd.DataFrame:
    """Tests pareados por día: Diebold-Mariano con varianza HAC e intervalo bootstrap."""
    comparisons, rows = _comparisons(runs.daily[NET]), []
    differences = pd.DataFrame({number: series for number, (_, series) in enumerate(comparisons)})
    for window, span in WINDOWS.items():
        daily = take(differences, [span])
        rate = annual_rate(daily, take(runs.hours, [span]), sampler([span]))
        for number, (label, _) in enumerate(comparisons):
            row = {"ventana": window, **label, "n_dias": len(daily), "dif_usd_dia": daily[:, number].mean(),
                   **columns("dif_usd_mw_yr", rate, number)}
            for lags in HAC_LAGS:
                test = mean_test(daily[:, number], lags)
                row[f"t_hac{lags}"], row[f"p_hac{lags}"] = (test.t_stat, test.p_value) if test else (None, None)
            rows.append(row)
    table = pd.DataFrame(rows)
    family = table.groupby(["ventana", "familia", "resolution"])[f"p_hac{HAC_LAGS[-1]}"]
    return table.assign(p_holm=family.transform(lambda p: holm(p.to_numpy())))


# ---------------------------------------------------------------------------
# C1 y C2. Precios
# ---------------------------------------------------------------------------
def daily_prices(runs: Runs, market: Market) -> Dict[str, pd.DataFrame]:
    """Características diarias del precio de cada barra."""
    price, day = market.price, market.day
    threshold = np.quantile(price[market.day <= pd.Timestamp(WINDOWS[BASE][1])].to_numpy(), 0.95)
    by_day, by_hour = price.groupby(day), price.groupby([day, price.index.floor("h")])
    within_hour = by_hour.std(ddof=0)
    planned = market.forecast[0].groupby([day, price.index.floor("h")])
    real_shape, planned_shape = price - by_hour.transform("mean"), market.forecast[0] - planned.transform("mean")
    ranks, expected = by_day.rank(), market.forecast[0].groupby(day).rank()
    number = pd.factorize(day)[0]
    net = runs.daily[NET]
    premium = {node: net[node, RREPS[0], 0, FINE, ORACLE] - net[node, RREPS[0], 0, HELD, ORACLE] for node in NODES}
    n_days = number[-1] + 1
    skill = {  # NaN los días de precio constante: no hay orden que acertar
        node: correlation(correlation_moments(ranks[node].to_numpy(), expected[node].to_numpy(), number, n_days))
        for node in NODES
    }
    return {
        "intervalos": by_day.count(),
        "cero": (price == 0.0).groupby(day).sum(),
        "sobre_p95_conjunto": (price > threshold).groupby(day).sum(),
        "spread_p90_p10_usd_mwh": by_day.quantile(0.9) - by_day.quantile(0.1),
        "std_intrahora_usd_mwh": within_hour.groupby(level=0).mean(),
        "horas": within_hour.groupby(level=0).count(),
        "horas_planas": (within_hour < 1e-9).groupby(level=0).sum(),
        "corr_rangos_sma_7d": pd.DataFrame(skill, index=by_day.count().index),
        "prima_techo": pd.DataFrame(premium),
        **{f"dentro_de_la_hora_{node}": pd.DataFrame(
            correlation_moments(planned_shape[node].to_numpy(), real_shape[node].to_numpy(), number, n_days),
            index=by_day.count().index) for node in NODES},
    }


def table_prices(runs: Runs, market: Market, sampler: Sampler) -> pd.DataFrame:
    """Caracterización de ambas series, en los 854 días y por año y trimestre."""
    daily, rows = daily_prices(runs, market), []
    periods = [("ventana", BASE, [WINDOWS[BASE]]),
               *(period for period in calendar_periods(*WINDOWS[BASE]) if period.kind != "estación")]
    for kind, name, spans in periods:
        counts, data = sampler(spans), {key: take(table, spans) for key, table in daily.items()}
        inside = np.zeros(len(market.day), dtype=bool)
        for first, last in spans:
            inside |= (market.day >= pd.Timestamp(first)) & (market.day <= pd.Timestamp(last))
        price = market.price.to_numpy()[inside]

        def share(part: str, whole: str) -> Estimate:
            return estimate(counts, np.stack([100.0 * data[part], data[whole]], axis=-1), ratio)

        measures = {
            "cero_pct": share("cero", "intervalos"),
            "sobre_p95_conjunto_pct": share("sobre_p95_conjunto", "intervalos"),
            "horas_planas_pct": share("horas_planas", "horas"),
            **{key: mean_of_days(data[key], counts)
               for key in ("spread_p90_p10_usd_mwh", "std_intrahora_usd_mwh", "corr_rangos_sma_7d")},
        }
        for number, node in enumerate(NODES):
            moments = correlation_moments(data["prima_techo"][:, number], data["std_intrahora_usd_mwh"][:, number],
                                          np.arange(len(counts[0])), len(counts[0]))
            rows.append({
                "tipo": kind, "periodo": name, "node": node, "n_dias": len(counts[0]),
                "media_usd_mwh": price[:, number].mean(), "desv_est_usd_mwh": price[:, number].std(),
                "p95_usd_mwh": np.quantile(price[:, number], 0.95), "max_usd_mwh": price[:, number].max(),
                **{key: value for label, result in measures.items()
                   for key, value in columns(label, result, number).items()},
                **columns("corr_prima_techo_std_intrahora", estimate(counts, moments, correlation)),
                **columns("corr_desvio_intrahora_sma_7d",
                          estimate(counts, data[f"dentro_de_la_hora_{node}"], correlation)),
            })
    return pd.DataFrame(rows)


def table_hours(market: Market, sampler: Sampler) -> pd.DataFrame:
    """Precio por hora, bloque de 6 h y día completo: nivel, ceros, dispersión dentro de la hora y autocorrelación.

    La autocorrelación es entre días, sobre el precio medio de esas horas en cada día.
    """
    groups = {**{f"{hour:02d} h": range(hour, hour + 1) for hour in range(24)}, **BLOCKS, "día": range(24)}
    span, rows = WINDOWS[BASE], []
    counts, definitive = sampler([span]), market.day <= pd.Timestamp(span[1])
    for name, hours in groups.items():
        inside = np.isin(market.hour, list(hours)) & definitive
        price, day = market.price[inside], market.day[inside]
        spread = price.groupby(price.index.floor("h")).std(ddof=0).mean()
        level = price.groupby(day).mean().reindex(pd.date_range(*span))  # las 00 h no existen el día que parte el DST
        for node in NODES:
            series = level[node].to_numpy()
            row = {"tipo": "hora" if len(hours) == 1 else "día" if len(hours) == 24 else "bloque", "horas": name,
                   "node": node, "media_usd_mwh": price[node].mean(), "cero_pct": 100.0 * (price[node] == 0.0).mean(),
                   "std_intrahora_usd_mwh": spread[node]}
            for lag in (1, 7):
                result = lag_correlation(series, series, lag, np.arange(series.size), counts)
                row.update(columns(f"autocorr_{lag}d", result))
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# C3 y C4. Regret y concentración
# ---------------------------------------------------------------------------
def regret_rates(sums: np.ndarray) -> np.ndarray:
    """Volumen, margen, ingreso (ambos), desgaste y regret total [USD/MW-año]; la última suma son las horas."""
    volume, margin, wear = split_regret(sums[..., :-1])
    parts = np.stack([volume, margin, volume + margin, wear, volume + margin + wear], axis=-1)
    return np.asarray(parts * ANNUAL / sums[..., -1:])


def table_regret(runs: Runs, sampler: Sampler) -> pd.DataFrame:
    """Descomposición del regret de ``sma_7d`` a 15 min."""
    span, rows = WINDOWS[BASE], []
    counts, hours = sampler([span]), take(runs.hours, [span])[:, 0]
    for node, rrep, lag in product(NODES, RREPS, LAGS):
        top, own = (
            {name: take(runs.daily[name][[(node, rrep, lag, FINE, model)]], [span])[:, 0] for name in DAILY_COLUMNS}
            for model in (ORACLE, SMA)
        )
        parts = [data[name] for data in (top, own) for name in (GROSS, ENERGY, WEAR)]
        rates = estimate(counts, np.column_stack([*parts, hours]), regret_rates)
        shortfall, scale = top[GROSS] - own[GROSS], ANNUAL / hours.sum()
        worse, regret = shortfall > 1e-6, top[NET] - own[NET]
        names = ("volumen", "margen", "ingreso", "desgaste", "regret")
        rows.append({
            "node": node, "rrep": rrep, "lag": lag, "n_dias": hours.size,
            **{key: value for number, name in enumerate(names)
               for key, value in columns(f"{name}_usd_mw_yr", rates, number).items()},
            "ingreso_pct_del_regret": 100.0 * shortfall.sum() / regret.sum(),
            "desgaste_pct_del_regret": 100.0 * (own[WEAR] - top[WEAR]).sum() / regret.sum(),
            "dias_menor_ingreso_pct": 100.0 * worse.mean(),
            "dias_menor_ingreso_usd_mw_yr": shortfall[worse].sum() * scale,
            "dias_mayor_ingreso_usd_mw_yr": shortfall[~worse].sum() * scale,
            "dias_mas_desgaste_que_techo_usd_mw_yr": np.maximum(own[WEAR] - top[WEAR], 0.0).sum() * scale,
            "dias_menos_desgaste_que_techo_usd_mw_yr": np.minimum(own[WEAR] - top[WEAR], 0.0).sum() * scale,
            **{f"{label}_{what}_usd_mwh": data[name].sum() / data[ENERGY].sum()
               for label, data in (("techo", top), (SMA, own))
               for what, name in (("margen", GROSS), ("desgaste", WEAR))},
            "energia_vs_techo_pct": 100.0 * own[ENERGY].sum() / top[ENERGY].sum(),
            "dias_neto_negativo_pct": 100.0 * float((own[NET] < -1e-6).mean()),
            "dias_neto_negativo_usd_mw_yr": np.minimum(own[NET], 0.0).sum() * scale,
        })
    return pd.DataFrame(rows)


def table_tails(runs: Runs, sampler: Sampler) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Peso de los días extremos en el neto y en el regret, y cuáles son esos días."""
    span, rows, extremes = WINDOWS[BASE], [], []
    counts, hours = sampler([span]), take(runs.hours, [span])[:, 0]
    days, one, scale = pd.date_range(*span), np.ones((1, hours.size)), ANNUAL / hours.sum()
    sizes = [top_days(hours.size, fraction) for fraction in TAILS]
    for node, rrep, lag in product(NODES, RREPS, LAGS):
        top, own = take(runs.daily[NET][[(node, rrep, lag, FINE, model) for model in (ORACLE, SMA)]], [span]).T
        for name, values in ((f"neto {ORACLE}", top), (f"neto {SMA}", own), (f"regret {SMA}", top - own)):
            total, solid = values.sum(), percentile_interval(counts @ values)[0] > 0.0
            label = {"node": node, "rrep": rrep, "lag": lag, "serie": name}
            share = percentile_interval(100.0 * top_sum(values, sizes, counts) / (counts @ values)[:, None])
            for number, (fraction, size) in enumerate(zip(TAILS, sizes)):
                best, worst = (float(top_sum(sign * values, [size], one)[0, 0]) * sign for sign in (1.0, -1.0))
                low, high = share[:, number]
                rows.append({
                    **label, "cola_pct": 100.0 * fraction, "n_dias_cola": size,
                    "total_usd_mw_yr": total * scale, "mejores_usd_mw_yr": best * scale,
                    "peores_usd_mw_yr": worst * scale, "resto_usd_mw_yr": (total - best) * scale,
                    "mejores_pct_del_total": 100.0 * best / total,
                    # con un total que puede ser cero el intervalo del cociente no está acotado
                    "mejores_pct_del_total_lo95": low if solid else None,
                    "mejores_pct_del_total_hi95": high if solid else None,
                })
            order = np.argsort(-values, kind="stable")[: sizes[0]]
            extremes += [{**label, "puesto": place, "date": days[position].date(), "usd": values[position]}
                         for place, position in enumerate(order, start=1)]
    return pd.DataFrame(rows), pd.DataFrame(extremes)


# ---------------------------------------------------------------------------
# C5 y C6. Relación entre barras
# ---------------------------------------------------------------------------
class Hourly(NamedTuple):
    """Series horarias de una ventana: nivel, residuo sobre ``sma_7d`` y número de día."""

    level: pd.DataFrame
    residual: pd.DataFrame
    forecast: Dict[int, pd.DataFrame]
    day: np.ndarray
    hour: np.ndarray


def hourly_view(market: Market, span: Span) -> Hourly:
    """Media horaria de precio y pronóstico en ``span``."""
    inside = (market.day >= pd.Timestamp(span[0])) & (market.day <= pd.Timestamp(span[1]))
    stamp = market.price.index[inside].floor("h")
    level = market.price[inside].groupby(stamp).mean()
    forecast = {lag: table[inside].groupby(stamp).mean() for lag, table in market.forecast.items()}
    first = pd.Series(np.arange(stamp.size)).groupby(stamp).first().to_numpy()
    day = (market.day[inside][first] - pd.Timestamp(span[0])).days.to_numpy()
    return Hourly(level, level - forecast[0], forecast, day, market.hour[inside][first])


def lag_correlation(target: np.ndarray, source: np.ndarray, lag: int, day: np.ndarray, counts: np.ndarray) -> Estimate:
    """Correlación de ``target`` con ``source`` de ``lag`` pasos antes."""
    past = np.concatenate([np.full(lag, np.nan), source[: source.size - lag]])
    return estimate(counts, correlation_moments(target, past, day, counts.shape[1]), correlation)


def table_cross_correlation(market: Market, sampler: Sampler) -> pd.DataFrame:
    """Correlación contemporánea y rezagada entre barras; la propia de cada una sirve de referencia."""
    span, rows = WINDOWS[BASE], []
    counts, hourly = sampler([span]), hourly_view(market, span)
    grouped = market.price.groupby(market.day)
    measures: List[Tuple[str, str, pd.DataFrame, np.ndarray, Tuple[int, ...]]] = [
        ("precio horario", "h", hourly.level, hourly.day, (0, 1, 24, 48, 168)),
        ("residuo horario sobre sma_7d", "h", hourly.residual, hourly.day, (0, 1, 24, 48, 168)),
    ]
    for name, table in (("media diaria", grouped.mean()), ("spread diario P90-P10",
                                                           grouped.quantile(0.9) - grouped.quantile(0.1))):
        cut = cut_days(table, *span)
        measures.append((name, "días", cut, np.arange(len(cut)), (0, 1, 2, 7)))
    for name, unit, table, day, lags in measures:
        for lag, target, source in product(lags, NODES, NODES):
            if lag > 0 or (target, source) == NODES:
                result = lag_correlation(table[target].to_numpy(), table[source].to_numpy(), lag, day, counts)
                rows.append({"medida": name, "objetivo": target, "predictor": source, "rezago": lag, "unidad": unit,
                             **columns("correlacion", result)})
    return pd.DataFrame(rows)


def lear_scale(table: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """``asinh`` del precio centrado en la mediana y escalado por la MAD, como en los modelos LEAR."""
    centre = reference.median()
    return np.arcsinh(0.6745 * (table - centre) / (reference - centre).abs().median())


def cross_contribution(sums: np.ndarray) -> np.ndarray:
    """Correlación parcial del precio cruzado y R2 [%] sin y con él.

    ``sums`` es ``Z'Z`` aplanada, con ``Z`` = objetivo, precio cruzado y regresores propios, todos
    centrados por hora del día: el R2 es sobre lo que se aparta del perfil horario medio.
    """
    size = int(round(sums.shape[-1] ** 0.5))
    square = sums.reshape(*sums.shape[:-1], size, size)
    inverse = np.linalg.inv(square)
    partial = -inverse[..., 0, 1] / np.sqrt(inverse[..., 0, 0] * inverse[..., 1, 1])
    with_cross = 1.0 - 1.0 / (inverse[..., 0, 0] * square[..., 0, 0])
    without = 1.0 - (1.0 - with_cross) / (1.0 - partial**2)
    return np.stack([partial, 100.0 * without, 100.0 * with_cross, 100.0 * (with_cross - without)], axis=-1)


def table_cross_contribution(market: Market, sampler: Sampler) -> pd.DataFrame:
    """Lo que agrega el precio de la otra barra a una regresión lineal con la historia propia.

    Historia propia: el precio del mismo rezago, el de hace 7 días (1 día si el horizonte es 1 h) y
    ``sma_7d``. La muestra previa al holdout es la única que puede usarse para elegir variables de la Fase
    4B sin contaminar su evaluación.
    """
    first, last = WINDOWS[BASE]
    start = WINDOWS["517d"][0]
    samples = {PRE_HOLDOUT: (first, (pd.Timestamp(start) - pd.Timedelta(days=1)).date()), "holdout": (start, last),
               BASE: (first, last)}
    horizons = {"1 h": (1, 24, 0), "d-1": (24, 168, 0), "d-2": (48, 168, 24)}  # rezagos [h] y desfase de sma_7d
    labels, rows = ("correlacion_parcial", "r2_propio_pct", "r2_con_cruzado_pct", "aporte_r2_pct"), []
    for (sample, span), scale in product(samples.items(), ("nivel", "asinh")):
        view, counts = hourly_view(market, span), sampler([span])
        level, forecast = view.level, view.forecast
        if scale == "asinh":
            forecast = {lag: lear_scale(table, level) for lag, table in forecast.items()}
            level = lear_scale(level, level)
        for (target, source), (name, (near, far, lag)) in product((NODES, NODES[::-1]), horizons.items()):
            own, cross = level[target], level[source].shift(near)
            data = pd.concat([own, cross, own.shift(near), own.shift(far), forecast[lag][target]], axis=1).to_numpy()
            valid = np.isfinite(data).all(axis=1)
            data, hour, day = data[valid], view.hour[valid], view.day[valid]
            centres = np.vstack([data[hour == h].mean(axis=0) for h in range(24)])
            data = data - centres[hour]
            daily = np.column_stack([np.bincount(day, a * b, counts.shape[1]) for a, b in product(data.T, data.T)])
            result = estimate(counts, daily, cross_contribution)
            rows.append({"muestra": sample, "escala": scale, "objetivo": target, "predictor": source,
                         "horizonte": name, "n_horas": len(data),
                         **{key: value for number, label in enumerate(labels)
                            for key, value in columns(label, result, number).items()}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Series que solo usan las figuras
# ---------------------------------------------------------------------------
def series_for_figures(runs: Runs, market: Market, sampler: Sampler) -> Dict[str, pd.DataFrame]:
    """Curvas del caso base (100k, desfase 0, 15 min), también guardadas como CSV."""
    span = WINDOWS[BASE]
    case = {node: {model: (node, RREPS[0], 0, FINE, model) for model in (ORACLE, SMA)} for node in NODES}
    net = cut_days(runs.daily[NET], *span)
    hours = cut_days(runs.hours, *span)["n_intervals"]
    trailing = hours.rolling(TRAILING_DAYS).sum()
    moving = [
        pd.DataFrame({"date": net.index, "node": node, "model": model,
                      "neto_usd_mw_yr": net[key].rolling(TRAILING_DAYS).sum() * ANNUAL / trailing}).dropna()
        for node, models in case.items() for model, key in models.items()
    ]
    curves = []
    for node, models in case.items():
        own = net[models[SMA]].to_numpy()
        for name, values in ((f"neto {SMA}", own), (f"regret {SMA}", net[models[ORACLE]].to_numpy() - own)):
            total = np.cumsum(np.sort(values)[::-1])
            curves.append(pd.DataFrame({"serie": name, "node": node, "n_dias": np.arange(1, total.size + 1),
                                        "dias_pct": 100.0 * np.arange(1, total.size + 1) / total.size,
                                        "acumulado_pct": 100.0 * total / total[-1]}))
    counts, view, lags = sampler([span]), hourly_view(market, span), []
    for (target, source), lag in product(product(NODES, NODES), range(73)):
        if lag > 0 or target != source:
            result = lag_correlation(view.residual[target].to_numpy(), view.residual[source].to_numpy(), lag, view.day,
                                     counts)
            lags.append({"objetivo": target, "predictor": source, "rezago_h": lag, **columns("correlacion", result)})
    ranks = cut_days(daily_prices(runs, market)["corr_rangos_sma_7d"], *span)
    return {
        "f3_neto_movil": pd.concat(moving, ignore_index=True),
        "f6_curvas_concentracion": pd.concat(curves, ignore_index=True),
        "f7_corr_rangos_diaria": ranks.rename_axis("date").reset_index().melt("date", var_name="node",
                                                                              value_name="corr_rangos_sma_7d"),
        "f8_correlacion_por_rezago": pd.DataFrame(lags),
    }


# ---------------------------------------------------------------------------
# Resumen en consola
# ---------------------------------------------------------------------------
def interval(row: Any, name: str, scale: float = 1.0, digits: int = 1) -> str:
    """``valor [bajo; alto]``."""
    value, low, high = (row[key] * scale for key in (name, f"{name}_lo95", f"{name}_hi95"))
    if pd.isna(value):
        return "—"
    return f"{value:.{digits}f}" + ("" if pd.isna(low) else f" [{low:.{digits}f}; {high:.{digits}f}]")


def intervals(table: pd.DataFrame, name: str, scale: float = 1.0, digits: int = 1) -> List[str]:
    return [interval(row, name, scale, digits) for _, row in table.iterrows()]


def p_text(value: float) -> str:
    return "—" if pd.isna(value) else "<0.001" if value < 0.001 else f"{value:.3f}"


def show(title: str, table: pd.DataFrame) -> None:
    text = table.to_string(index=False, col_space=2)
    print(f"\n{title}\n" + "\n".join(f"  {line}" for line in text.splitlines()), flush=True)


def pick(table: pd.DataFrame, **conditions: Any) -> pd.DataFrame:
    """Filas que cumplen todas las igualdades (o pertenencias, si el valor es una tupla)."""
    keep = np.ones(len(table), dtype=bool)
    for name, value in conditions.items():
        keep &= table[name].isin(value if isinstance(value, tuple) else (value,)).to_numpy()
    return table[keep]


def print_summary(tables: Dict[str, pd.DataFrame]) -> None:
    """Tablas clave del caso base. Cada título lleva el código del CSV donde está completa."""
    print(f"\nCASO BASE: R_rep 100k, 15 min, {BASE}, desfase 0 salvo indicación. Entre corchetes, IC de 95 %.\n"
          "mil = miles de USD/MW-año")
    _print_periods(tables)
    _print_tests(tables)
    _print_economics(tables)
    _print_nodes(tables)


def _print_periods(tables: Dict[str, pd.DataFrame]) -> None:
    base = {"rrep": RREPS[0], "lag": 0}
    data = pick(tables["a1_ventanas"], **base, resolution=FINE, model=KEY_MODELS)
    cells = data.assign(texto=intervals(data, "neto_usd_mw_yr", 1e-3), barra=data["node"].map(short))
    wide = cells.pivot(index=["barra", "model"], columns="ventana", values="texto")
    order = [(short(node), model) for node in NODES for model in KEY_MODELS]
    show("A1. NETO POR VENTANA, mil", wide.loc[order, list(WINDOWS)].reset_index())

    data = pick(tables["a2_calendario"], **base, tipo="año")
    data = data.sort_values("model", key=lambda names: names.map(KEY_MODELS.index), kind="stable")
    show("A2. NETO POR AÑO, mil", pd.DataFrame({
        "modelo": data["model"], "año": data["periodo"], "días": data["n_dias"],
        **{short(node): intervals(data, f"{name}_usd_mw_yr", 1e-3)
           for node, name in zip(NODES, ("pmontt", "crucero"))},
        "CRUCERO - P.MONTT": intervals(data, "crucero_menos_pmontt_usd_mw_yr", 1e-3)}))

    data = pick(tables["a2_calendario"], **base, tipo=("trimestre", "estación"))
    parts = {name: pick(data, model=name) for name in (ORACLE, SMA)}
    show("A2. CRUCERO - P.MONTT POR TRIMESTRE Y ESTACIÓN, mil", pd.DataFrame({
        "período": parts[SMA]["periodo"].to_numpy(), "días": parts[SMA]["n_dias"].to_numpy(),
        **{name: intervals(part, "crucero_menos_pmontt_usd_mw_yr", 1e-3) for name, part in parts.items()}}))
    quarters = pick(parts[SMA], tipo="trimestre")
    wins, solid = (int((quarters[f"crucero_menos_pmontt_usd_mw_yr{end}"] > 0.0).sum()) for end in ("", "_lo95"))
    print(f"  {SMA}: CRUCERO supera a P.MONTT en {wins} de {len(quarters)} trimestres, {solid} con el IC sobre cero")


def _print_tests(tables: Dict[str, pd.DataFrame]) -> None:
    tests = pick(tables["b2_tests_pareados"], ventana=BASE, resolution=FINE, rrep=RREPS[0])
    probabilities = {**{f"p HAC {lags}": f"p_hac{lags}" for lags in HAC_LAGS}, "p Holm": "p_holm"}
    data = pick(tests, familia="prima 15 min")
    data = data.assign(ventana=BASE, model=data["A"].str.split().str[0])
    data = data.merge(tables["b1_prima_subhoraria"], on=["ventana", "node", "rrep", "lag", "model"])
    show("B1. PRIMA DE 15 MIN SOBRE 1h->15min", pd.DataFrame({
        "barra": data["node"].map(short), "desfase": data["lag"], "modelo": data["model"],
        "miles de USD": intervals(data, "prima_15min_usd", 1e-3),
        "mil": intervals(data, "prima_15min_usd_mw_yr", 1e-3, 2),
        "% del neto horario": intervals(data, "prima_15min_pct"),
        **{name: data[column].map(p_text) for name, column in probabilities.items()}}))

    data = pick(tests, familia=("day-ahead", "entre barras"))
    show("B2. TESTS PAREADOS DIARIOS, A - B en mil", pd.DataFrame({
        "barra": data["node"].map(short), "desfase": data["lag"], "A": data["A"], "B": data["B"],
        "A - B": intervals(data, "dif_usd_mw_yr", 1e-3),
        **{name: data[column].map(p_text) for name, column in probabilities.items()}}))


def _print_economics(tables: Dict[str, pd.DataFrame]) -> None:
    data = pick(tables["c1_precios"], tipo="ventana").set_index("node")
    measures = {"CMg medio, USD/MWh": ("media_usd_mwh", 1), "P95, USD/MWh": ("p95_usd_mwh", 1),
                "% de intervalos con CMg = 0": ("cero_pct", 1),
                "% de intervalos sobre el P95 de ambas": ("sobre_p95_conjunto_pct", 1),
                "spread diario P90-P10, USD/MWh": ("spread_p90_p10_usd_mwh", 1),
                "std dentro de la hora, USD/MWh": ("std_intrahora_usd_mwh", 2),
                "corr. diaria prima del techo - std": ("corr_prima_techo_std_intrahora", 2),
                "sma_7d: corr. de rangos en el día": ("corr_rangos_sma_7d", 2),
                "sma_7d: corr. dentro de la hora": ("corr_desvio_intrahora_sma_7d", 2)}
    blocks = pick(tables["c2_perfil_horario"], tipo=("bloque", "día")).set_index(["node", "horas"])
    parts_of_day = list(product((1, 7), (*BLOCKS, "día")))
    cells = {
        short(node): [
            *(interval(data.loc[node], name, 1.0, digits) if f"{name}_lo95" in data
              else f"{data.loc[node, name]:.{digits}f}" for name, digits in measures.values()),
            *(interval(blocks.loc[(node, name)], f"autocorr_{lag}d", 1.0, 2) for lag, name in parts_of_day),
        ] for node in NODES
    }
    names = [*measures, *(f"autocorr. a {lag} d, {name}" for lag, name in parts_of_day)]
    show("C1 y C2. PRECIOS", pd.DataFrame({"medida": names, **cells}))

    data = pick(tables["c3_regret"], rrep=RREPS[0])
    parts = {"regret, mil": "regret", "  menor ingreso": "ingreso", "    por volumen": "volumen",
             "    por margen (timing)": "margen", "  mayor desgaste": "desgaste"}
    other = {"% de días con menor ingreso": "dias_menor_ingreso_pct",
             "% de energía vs. techo": "energia_vs_techo_pct",
             "margen del techo, USD/MWh": "techo_margen_usd_mwh",
             "margen de sma_7d, USD/MWh": "sma_7d_margen_usd_mwh",
             "desgaste de sma_7d, USD/MWh": "sma_7d_desgaste_usd_mwh",
             "% de días con neto < 0": "dias_neto_negativo_pct"}
    show(f"C3. REGRET DE {SMA} CONTRA EL TECHO", pd.DataFrame({"componente": [*parts, *other], **{
        f"{short(row['node'])}, {row['lag']} h": [
            *(interval(row, f"{part}_usd_mw_yr", 1e-3) for part in parts.values()),
            *(f"{row[column]:.1f}" for column in other.values())] for _, row in data.iterrows()}}))

    data = pick(tables["c4_concentracion"], rrep=RREPS[0], lag=0)
    show("C4. PESO DE LOS DÍAS EXTREMOS", pd.DataFrame({
        "barra": data["node"].map(short), "serie": data["serie"], "cola": data["cola_pct"].map("{:.0f} %".format),
        "días": data["n_dias_cola"], "total, mil": (data["total_usd_mw_yr"] / 1e3).map("{:.1f}".format),
        "% del total": intervals(data, "mejores_pct_del_total", 1.0, 0),
        "total sin ellos, mil": (data["resto_usd_mw_yr"] / 1e3).map("{:.1f}".format)}))


def _print_nodes(tables: Dict[str, pd.DataFrame]) -> None:
    data = tables["c5_correlacion_barras"]
    pairs = list(zip(data["objetivo"].map(short), data["predictor"].map(short)))
    data = data.assign(texto=intervals(data, "correlacion", 1.0, 2),
                       rezago=[f"{lag} {unit}" for lag, unit in zip(data["rezago"], data["unidad"])],
                       par=[f"{own} con {other}" if own != other else f"{own}, propia" for own, other in pairs])
    wide = data.pivot(index=["medida", "rezago"], columns="par", values="texto").fillna("—")
    south, north = (short(node) for node in NODES)
    show("C5. CORRELACIÓN ENTRE BARRAS; el segundo término va rezagado", wide.loc[
        list(dict.fromkeys(zip(data["medida"], data["rezago"]))),
        [f"{south} con {north}", f"{north} con {south}", f"{south}, propia", f"{north}, propia"]].reset_index())

    data = pick(tables["c6_aporte_precio_cruzado"], muestra=(PRE_HOLDOUT, BASE), horizonte=("d-1", "d-2"))
    cells = [data.assign(texto=intervals(data, name, 1.0, 2), columna=label + ", " + data["muestra"])
             for name, label in (("correlacion_parcial", "corr. parcial"), ("aporte_r2_pct", "puntos de R2"))]
    long = pd.concat(cells).assign(objetivo=lambda t: t["objetivo"].map(short))
    wide = long.pivot(index=["objetivo", "escala", "horizonte"], columns="columna", values="texto")
    show("C6. APORTE LINEAL DEL PRECIO DE LA OTRA BARRA, dada la historia propia", wide.reset_index())


# ---------------------------------------------------------------------------
# Programa
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    """Interpreta y valida los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Diagnóstico estadístico de la Fase 4A, sin optimizar.")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "results" / "phase4a")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "phase4a_diagnostics")
    parser.add_argument("--block", type=float, default=14.0, help="Largo medio de bloque, en días.")
    parser.add_argument("--replicas", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20240812)
    args = parser.parse_args(argv)
    if args.block < 1.0 or args.replicas < 100 or args.seed < 0:
        parser.error("Se requiere --block >= 1, --replicas >= 100 y --seed >= 0.")
    return args


def build_tables(runs: Runs, market: Market, sampler: Sampler) -> Dict[str, pd.DataFrame]:
    """Nombre de archivo -> tabla."""
    tails, extremes = table_tails(runs, sampler)
    return {
        "a1_ventanas": table_windows(runs, sampler),
        "a2_calendario": table_calendar(runs, sampler),
        "b1_prima_subhoraria": table_premium(runs, sampler),
        "b2_tests_pareados": table_tests(runs, sampler),
        "c1_precios": table_prices(runs, market, sampler),
        "c2_perfil_horario": table_hours(market, sampler),
        "c3_regret": table_regret(runs, sampler),
        "c4_concentracion": tails,
        "c4_dias_extremos": extremes,
        "c5_correlacion_barras": table_cross_correlation(market, sampler),
        "c6_aporte_precio_cruzado": table_cross_contribution(market, sampler),
        **series_for_figures(runs, market, sampler),
    }


def summary_payload(args: argparse.Namespace, runs: Runs, tables: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Parámetros y tablas del caso base (100k, 15 min), para leer sin abrir los CSV."""
    base = {"rrep": RREPS[0]}
    selected = {
        "a1_ventanas": pick(tables["a1_ventanas"], **base, resolution=FINE, model=KEY_MODELS),
        "a2_calendario": pick(tables["a2_calendario"], **base),
        "b1_prima_subhoraria": pick(tables["b1_prima_subhoraria"], **base, model=(ORACLE, SMA, REACTIVE)),
        "b2_tests_pareados": pick(tables["b2_tests_pareados"], **base, resolution=FINE),
        "c1_precios": tables["c1_precios"],
        "c2_perfil_horario": pick(tables["c2_perfil_horario"], tipo=("bloque", "día")),
        "c3_regret": pick(tables["c3_regret"], **base),
        "c4_concentracion": pick(tables["c4_concentracion"], **base),
        "c5_correlacion_barras": tables["c5_correlacion_barras"],
        "c6_aporte_precio_cruzado": tables["c6_aporte_precio_cruzado"],
    }

    def records(table: pd.DataFrame) -> List[Row]:
        plain = table.map(lambda cell: float(f"{cell:.8g}") if isinstance(cell, float) else cell)
        return list(json.loads(plain.to_json(orient="records", date_format="iso", double_precision=15)))

    return {
        "parametros": {
            "bootstrap": "estacionario (Politis y Romano, 1994)", "bloque_medio_dias": args.block,
            "replicas": args.replicas, "semilla": args.seed, "rezagos_hac": list(HAC_LAGS),
            "ventanas": {name: [day.isoformat() for day in span] for name, span in WINDOWS.items()},
            "ventana_base": BASE,
        },
        "corridas": {"n": runs.daily[NET].shape[1], "precios_sha256": runs.fingerprints},
        "tablas": {name: records(table) for name, table in selected.items()},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Genera tablas, resumen y figuras; 0 si terminó, 1 si faltan las figuras, 2 por datos."""
    args, started = parse_args(argv), time.perf_counter()
    try:
        runs, market = load_runs(args.input_dir)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 2
    sampler = Sampler(args.block, args.replicas, args.seed)
    tables = build_tables(runs, market, sampler)

    def csv_writer(table: pd.DataFrame) -> Callable[[Path], object]:
        return lambda path: table.to_csv(path, index=False, float_format="%.10g")

    files = {args.output_dir / f"{name}.csv": csv_writer(table) for name, table in tables.items()}
    files[args.output_dir / "resumen.json"] = json_writer(summary_payload(args, runs, tables))
    write_files_atomically(files)
    print_summary(tables)
    print(f"\n{len(tables)} tablas CSV y resumen.json en {args.output_dir} ({time.perf_counter() - started:.0f} s)")
    try:
        from phase4a_figures import draw_figures
    except ImportError as exc:
        print(f"[ERROR] Las tablas quedaron guardadas, pero no hay figuras: {exc}. Requieren matplotlib.")
        return 1
    drawn = draw_figures(tables, args.output_dir)
    print(f"{len(drawn)} figuras PNG a 300 dpi ({time.perf_counter() - started:.0f} s en total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
