"""Informe de la Fase 4B.1: pronóstico, valor económico y tests en el holdout (etapa ``informe``).

Compara los modelos nuevos con los baselines de la Fase 4A **en los mismos 517 días**. Los baselines se leen de sus
corridas guardadas y se recortan; nada se vuelve a optimizar.

Convenciones
------------
* El despacho base es ``1h->15min``: se decide a 1 h y se liquida a precios de 15 min.
* El error y el Spearman se miden a la resolución del pronóstico, solo sobre el día que se ejecuta.
* ``*_lo95`` y ``*_hi95``: bootstrap estacionario por días, bloque medio 14, pareado entre modelos. ``p_hac*``: test de
  Diebold-Mariano sobre el diferencial diario con varianza de Newey-West. ``p_holm`` corrige el de 14 rezagos por
  las comparaciones de la misma familia, medida y ``R_rep``.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Any, Dict, Final, List, NamedTuple, Sequence, Tuple

import numpy as np
import pandas as pd

from analyze_phase4a_diagnostics import (
    ANNUAL,
    CRUCERO,
    DOW,
    EFC,
    ENERGY,
    FINE,
    GROSS,
    HAC_LAGS,
    LAGS,
    NET,
    NODES,
    PMONTT,
    RREPS,
    SMA,
    WEAR,
    Row,
    Sampler,
    annual_rate,
    columns,
    index_reports,
    intervals,
    mean_of_days,
    p_text,
    pick,
    regret_rates,
    short,
    show,
    take,
)
from backtest.baseline_runs import HELD, ORACLE, REACTIVE, RunSpec
from backtest.diagnostics import WINDOWS, calendar_periods, cut_days
from backtest.inference import Estimate, correlation, correlation_moments, estimate, holm, mean_test, ratio
from backtest.metrics import daily_rank_correlation
from backtest.model_selection import HOLDOUT, VALIDATION
from backtest.run_store import is_complete, run_files
from data.schema import CMG_COLUMN
from physics.battery import BatteryBESS

LEAR, LGBM, ENSEMBLE, CROSS = "lear", "lgbm", "ensemble", "_cruzado"
ERRORS: Final[Tuple[str, ...]] = ("abs_error_sum", "sq_error_sum", "abs_price_sum", "n_intervals")
MONEY: Final[Tuple[str, ...]] = (NET, GROSS, WEAR, ENERGY, EFC)
BASE_RREP: Final[float] = RREPS[0]
UNITS: Final[Dict[str, str]] = {"neto": "USD/MW-año", "spearman": "", "error absoluto": "USD/MWh"}
Key = Tuple[str, float, int, str, str]  # barra, R_rep, desfase, resolución y modelo


class Results(NamedTuple):
    """Todo lo que se necesita del holdout.

    Attributes:
        daily: Columna -> matriz con una fila por día y una columna por ``Key``.
        skill: Spearman diario; una columna por ``Key`` (el ``R_rep`` es siempre 100k: no cambia el pronóstico).
        shape: Sumandos diarios de la correlación entre desvíos dentro de la hora, para lo pronosticado a 15 min.
        hours: Horas de cada día.
        best: Modelo puntual elegido antes del holdout.
    """

    daily: Dict[str, pd.DataFrame]
    skill: pd.DataFrame
    shape: Dict[Key, np.ndarray]
    hours: pd.DataFrame
    best: str

    @property
    def learned(self) -> Tuple[str, ...]:
        return (LEAR, LGBM, ENSEMBLE)

    @property
    def crossed(self) -> str:
        return self.best + CROSS


# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------
def _benchmark_files(folder: Path, wanted: Sequence[Key]) -> Dict[Key, Path]:
    """Corridas de la Fase 4A, verificadas como en su diagnóstico: mismos precios, rango y parámetros.

    Raises:
        ValueError: Falta alguna o se hizo con otros parámetros.
    """
    found, out = index_reports(folder), {}
    missing = [key for key in wanted if key not in found]
    if missing:
        raise ValueError(f"Faltan {len(missing)} corridas de la Fase 4A en {folder}; la primera es {missing[0]}.")
    hashes = {key[0]: found[key][1]["identity"]["data_sha256"] for key in wanted}
    for node, rrep, lag, resolution, model in wanted:
        files = found[node, rrep, lag, resolution, model][0]
        spec = RunSpec(node, *WINDOWS["861d"], rrep, lag, model, "15min" if resolution == FINE else "1h", hashes[node])
        if not is_complete(folder, files.json.stem, spec.identity(resolution)):
            raise ValueError(f"{files.json.name}: incompleta, o hecha con otros precios, rango o parámetros.")
        out[node, rrep, lag, resolution, model] = files.json
    return out


def _new_files(folder: Path, runs: Sequence[Tuple[RunSpec, Dict[str, str]]]) -> Dict[Key, Path]:
    """Corridas de la Fase 4B.1.

    Raises:
        ValueError: Alguna falta o se hizo con otro pronóstico.
    """
    out = {}
    for spec, stems in runs:
        for resolution, stem in stems.items():
            if not is_complete(folder, stem, spec.identity(resolution)):
                raise ValueError(f"Falta la corrida {stem}: ejecute antes la etapa 'despacho'.")
            key = (spec.node, spec.replacement_cost_usd_per_mwh, spec.info_lag_hours, resolution, spec.model)
            out[key] = folder / f"{stem}.json"
    return out


def load_results(
    benchmark_dir: Path, folder: Path, runs: Sequence[Tuple[RunSpec, Dict[str, str]]], best: str
) -> Results:
    """Lee ambas fases y comprueba que se liquidaron con exactamente los mismos precios.

    Args:
        benchmark_dir: Corridas de la Fase 4A.
        folder: Corridas de la Fase 4B.1.
        runs: Corridas nuevas y sus nombres base por resolución.
        best: Modelo puntual elegido antes del holdout.

    Raises:
        ValueError: Falta una corrida o los precios difieren.
    """
    wanted: List[Key] = list(product(NODES, RREPS, LAGS, ("1h", HELD), (ORACLE, SMA, DOW, REACTIVE)))
    wanted += product(NODES, RREPS[:1], (0,), (FINE,), (ORACLE, SMA))
    paths = {**_benchmark_files(benchmark_dir, wanted), **_new_files(folder, runs)}
    tables, skill, shape, prices = {}, {}, {}, {}
    for key, path in paths.items():
        files = run_files(path.parent, path.stem)
        tables[key] = cut_days(pd.read_parquet(files.daily).set_index("date"), *HOLDOUT)
        node, rrep, _, resolution, model = key
        if rrep != BASE_RREP or model in (ORACLE, REACTIVE) or resolution == HELD:
            continue  # sin pronóstico propio, o el mismo que ya se midió
        ledger = pd.read_parquet(files.dispatch, columns=["timestamp_local", CMG_COLUMN, "forecast_usd_mwh"])
        date = ledger["timestamp_local"].dt.tz_localize(None).dt.normalize()
        inside = date.between(*(pd.Timestamp(day) for day in HOLDOUT)).to_numpy()
        ledger, day = ledger[inside], pd.DatetimeIndex(date[inside])
        actual, forecast = (ledger[name].to_numpy() for name in (CMG_COLUMN, "forecast_usd_mwh"))
        reference = prices.setdefault((node, resolution), actual)
        if not np.array_equal(reference, actual):
            raise ValueError(f"{path.name}: se liquidó con precios distintos a los de las demás corridas.")
        skill[key] = pd.Series(daily_rank_correlation(actual, forecast, day), index=day.unique())
        if resolution == FINE:
            hour, number = pd.DatetimeIndex(ledger.index).floor("h"), pd.factorize(day)[0]
            inner = [each - pd.Series(each).groupby(hour).transform("mean").to_numpy() for each in (actual, forecast)]
            shape[key] = correlation_moments(*inner, number, number[-1] + 1)
    names = ["node", "rrep", "lag", "resolution", "model"]
    daily = {name: pd.concat({key: table[name] for key, table in tables.items()}, axis=1, names=names)
             for name in (*MONEY, *ERRORS)}
    hours = tables[NODES[0], BASE_RREP, 0, FINE, SMA][["n_intervals"]] / 4.0
    return Results(daily, pd.concat(skill, axis=1, names=names), shape, hours, best)


# ---------------------------------------------------------------------------
# Tablas
# ---------------------------------------------------------------------------
def _root(sums: np.ndarray) -> np.ndarray:
    return np.sqrt(ratio(sums))


def table_forecasts(results: Results, sampler: Sampler) -> pd.DataFrame:
    """Error y orden intradiario de cada pronóstico, sobre el día que se ejecuta."""
    counts, rows = sampler([HOLDOUT]), []
    for key in results.skill.columns:
        node, _, lag, resolution, model = key
        absolute, squared, price, n = (take(results.daily[name][[key]], [HOLDOUT]) for name in ERRORS)
        skill = take(results.skill[[key]], [HOLDOUT])
        row: Row = {"node": node, "lag": lag, "resolution": resolution, "model": model, "n_dias": len(n)}
        for name, parts, statistic in (("mae_usd_mwh", (absolute, n), ratio), ("rmse_usd_mwh", (squared, n), _root),
                                       ("wape_pct", (100.0 * absolute, price), ratio)):
            row.update(columns(name, estimate(counts, np.hstack(parts), statistic)))
        row.update(columns("spearman", mean_of_days(skill, counts), 0))
        if key in results.shape:
            row.update(columns("corr_dentro_de_la_hora", estimate(counts, results.shape[key], correlation)))
        rows.append(row)
    return pd.DataFrame(rows)


def table_economics(results: Results, sampler: Sampler) -> pd.DataFrame:
    """Neto, captura, regret y margen de cada modelo."""
    counts, hours, rows = sampler([HOLDOUT]), take(results.hours, [HOLDOUT])[:, 0], []

    def quotient(numerator: np.ndarray, denominator: np.ndarray) -> Estimate:
        return estimate(counts, np.column_stack([numerator, denominator]), ratio)

    for key in results.daily[NET].columns:
        node, rrep, lag, resolution, model = key
        ceiling = (node, rrep, lag, resolution, ORACLE)
        if resolution == "1h" or ceiling not in results.daily[NET].columns:
            continue  # a 1 h el neto es el mismo que a 1h->15min
        own, top = ({name: take(results.daily[name][[each]], [HOLDOUT])[:, 0] for name in MONEY}
                    for each in (key, ceiling))
        parts = [data[name] for data in (top, own) for name in (GROSS, ENERGY, WEAR)]
        regret = estimate(counts, np.column_stack([*parts, hours]), regret_rates)
        rows.append({
            "node": node, "rrep": rrep, "lag": lag, "resolution": resolution, "model": model, "n_dias": hours.size,
            **columns("neto_usd_mw_yr", quotient(own[NET] * ANNUAL, hours)),
            **columns("captura_pct", quotient(100.0 * own[NET], top[NET])),
            **columns("dias_negativos_pct", quotient(100.0 * (own[NET] < -1e-6), np.ones(hours.size))),
            **{name: value for number, part in enumerate(("energia", "timing", "ingreso", "desgaste", "total"))
               for name, value in columns(f"regret_{part}_usd_mw_yr", regret, number).items()},
            **columns("margen_usd_mwh", quotient(own[GROSS], own[ENERGY])),
            **columns("desgaste_usd_mwh", quotient(own[WEAR], own[ENERGY])),
            "energia_vs_techo_pct": 100.0 * own[ENERGY].sum() / top[ENERGY].sum(),
            "efc": own[EFC].sum(), "neto_usd": own[NET].sum(),
        })
    return pd.DataFrame(rows)


def _pairs(results: Results) -> List[Tuple[str, str, str]]:
    """Familia y modelos ``A - B`` que se comparan dentro de una barra."""
    return [
        *(("contra sma_7d", model, SMA) for model in results.learned),
        *(("ensemble contra individuales", ENSEMBLE, model) for model in (LEAR, LGBM)),
        ("precio cruzado", results.crossed, results.best),
    ]


def table_tests(results: Results, sampler: Sampler) -> pd.DataFrame:
    """Tests pareados por día sobre neto, Spearman y error absoluto."""
    net, skill = results.daily[NET], results.skill
    absolute = results.daily["abs_error_sum"] / results.daily["n_intervals"]
    differences: List[Tuple[Row, pd.Series]] = []

    def add(family: str, measure: str, where: Tuple[str, float, int], a: str, b: str, values: pd.Series) -> None:
        label = {"familia": family, "medida": measure, "node": where[0], "rrep": where[1], "lag": where[2]}
        differences.append(({**label, "A": a, "B": b}, values))

    for node, lag, (family, a, b) in product(NODES, LAGS, _pairs(results)):
        for rrep in RREPS:
            ours, theirs = (net[node, rrep, lag, HELD, model] for model in (a, b))
            add(family, "neto", (node, rrep, lag), a, b, ours - theirs)
        for measure, table in (("spearman", skill), ("error absoluto", absolute)):
            ours, theirs = (table[node, BASE_RREP, lag, "1h", model] for model in (a, b))
            add(family, measure, (node, BASE_RREP, lag), a, b, ours - theirs)
    for node, model in product(NODES, (SMA, results.best, ORACLE)):
        fine, held = (net[node, BASE_RREP, 0, resolution, model] for resolution in (FINE, HELD))
        add("15 min contra 1h->15min", "neto", (node, BASE_RREP, 0), f"{model} {FINE}", f"{model} {HELD}", fine - held)
    for rrep, lag, model in product(RREPS, LAGS, (ORACLE, SMA, DOW, REACTIVE, *results.learned, results.crossed)):
        north, south = (net[node, rrep, lag, HELD, model] for node in (CRUCERO, PMONTT))
        names = (f"{short(node)} {model}" for node in (CRUCERO, PMONTT))
        add("CRUCERO contra P.MONTT", "neto", ("ambas", rrep, lag), *names, north - south)

    counts, hours, rows = sampler([HOLDOUT]), take(results.hours, [HOLDOUT]), []
    for label, series in differences:
        values = take(series.to_frame(), [HOLDOUT])
        if label["medida"] == "neto":
            change = columns("dif", annual_rate(values, hours, counts), 0)
        else:
            change = columns("dif", mean_of_days(values, counts), 0)
        row = {**label, "unidad": UNITS[label["medida"]], **change}
        for lags in HAC_LAGS:
            test = mean_test(values[np.isfinite(values)], lags)
            row[f"t_hac{lags}"], row[f"p_hac{lags}"] = (test.t_stat, test.p_value) if test else (None, None)
        rows.append(row)
    table = pd.DataFrame(rows)
    family = table.groupby(["familia", "medida", "rrep"])[f"p_hac{HAC_LAGS[-1]}"]
    return table.assign(p_holm=family.transform(lambda p: holm(p.to_numpy())))


def table_calendar(results: Results, sampler: Sampler) -> pd.DataFrame:
    """Neto de cada barra, ventaja sobre ``sma_7d`` y diferencia entre barras, por año y trimestre."""
    models = (ORACLE, SMA, DOW, REACTIVE, *results.learned, results.crossed)
    keys, net, rows = list(product(RREPS, LAGS, models)), results.daily[NET], []
    own = {node: net[[(node, rrep, lag, HELD, model) for rrep, lag, model in keys]] for node in NODES}
    base = {node: net[[(node, rrep, lag, HELD, SMA) for rrep, lag, _ in keys]] for node in NODES}
    skill = {node: results.skill.reindex(columns=pd.MultiIndex.from_tuples(
        [(node, BASE_RREP, lag, "1h", model) for _, lag, model in keys])) for node in NODES}
    for kind, name, spans in calendar_periods(*HOLDOUT):
        if kind == "estación":
            continue
        counts, hours = sampler(spans), take(results.hours, spans)
        usd = {node: take(own[node], spans) for node in NODES}
        series = {**{short(node): usd[node] for node in NODES},
                  **{f"{short(node)} menos sma_7d": usd[node] - take(base[node], spans) for node in NODES},
                  "CRUCERO menos P.MONTT": usd[CRUCERO] - usd[PMONTT]}
        rates = {label: annual_rate(values, hours, counts) for label, values in series.items()}
        order = {node: take(skill[node], spans) for node in NODES}
        for number, (rrep, lag, model) in enumerate(keys):
            row: Row = {"tipo": kind, "periodo": name, "n_dias": len(hours), "rrep": rrep, "lag": lag, "model": model}
            for label, rate in rates.items():
                row.update(columns(label, rate, number))
            for node in NODES:
                values = order[node][:, [number]]
                row[f"spearman {short(node)}"] = float(np.nanmean(values)) if np.isfinite(values).any() else None
            rows.append(row)
    return pd.DataFrame(rows)


def series_for_figures(results: Results) -> pd.DataFrame:
    """Ventaja acumulada sobre ``sma_7d``, en el caso base."""
    net, parts = results.daily[NET], []
    for node, lag, model in product(NODES, LAGS, results.learned):
        gain = net[node, BASE_RREP, lag, HELD, model] - net[node, BASE_RREP, lag, HELD, SMA]
        parts.append(pd.DataFrame({"date": gain.index, "node": node, "lag": lag, "model": model,
                                   "ventaja_acumulada_usd_mw": gain.cumsum().to_numpy() / BatteryBESS().power_max_mw}))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Selección
# ---------------------------------------------------------------------------
def _window(days: Any) -> str:
    return "expansiva" if days is None or pd.isna(days) else f"{days:.0f} d"


def describe(config: Dict[str, Any]) -> str:
    """Configuración en una línea."""
    if config["family"] == LEAR:
        own = [f"penalización por {config['penalty'].upper()}",
               f"{'con' if config['weekly_mean'] else 'sin'} media de 7 días"]
    else:
        own = [f"pérdida {config['loss']}", f"{config['num_leaves']} hojas"]
    return ", ".join([config["transform"], f"ventana {_window(config['window_days'])}", *own,
                      f"se recalibra cada {config['recalibration_days']} d"])


def selection_tables(folder: Path) -> Dict[str, pd.DataFrame]:
    """Grilla completa y efecto de cada decisión, en la validación previa al holdout.

    El efecto de un nivel es la media de todas las configuraciones que lo comparten, en las cuatro celdas.
    """
    rows = []
    for path in sorted(folder.glob("*.json")):
        content = json.loads(path.read_text(encoding="utf-8"))
        identity = content["identity"]
        rows += [{"node": identity["node"], "lag": identity["lag"], "n": number, **config, **metrics,
                  "elegida": number == content["elegida"]}
                 for number, (config, metrics) in enumerate(zip(identity["grid"], content["resultados"]))]
    grid = pd.DataFrame(rows).rename(columns={"family": "familia"})
    grid["ventana"] = grid.pop("window_days").map(_window)
    grid["num_leaves"] = grid["num_leaves"].map(lambda leaves: None if pd.isna(leaves) else f"{leaves:.0f}")
    effects = []
    for family, factors in ((LEAR, ("transform", "ventana", "penalty", "weekly_mean")),
                            (LGBM, ("loss y transform", "ventana", "num_leaves"))):
        part = grid[grid["familia"] == family]
        part = part.assign(**{"loss y transform": part["loss"].astype(str) + ", " + part["transform"]})
        for factor in factors:
            means = part.groupby(factor)[["mae", "rmse", "spearman", "neto_usd_mw_yr"]].mean()
            chosen = part[part["elegida"]].groupby(factor).size()
            effects.append(means.reset_index(names="nivel").assign(familia=family, factor=factor).assign(
                veces_elegida=lambda table: table["nivel"].map(chosen).fillna(0).astype(int)))
    table = pd.concat(effects, ignore_index=True)
    return {"seleccion_grilla": grid.drop(columns=["recalibration_days", "cross_node"]),
            "seleccion_efectos": table[["familia", "factor", "nivel", "mae", "rmse", "spearman", "neto_usd_mw_yr",
                                        "veces_elegida"]]}


def report_tables(results: Results, sampler: Sampler) -> Dict[str, pd.DataFrame]:
    """Nombre de archivo -> tabla."""
    return {
        "t1_pronostico": table_forecasts(results, sampler),
        "t2_economia": table_economics(results, sampler),
        "t3_tests_pareados": table_tests(results, sampler),
        "t4_calendario": table_calendar(results, sampler),
        "f_ventaja_acumulada": series_for_figures(results),
    }


# ---------------------------------------------------------------------------
# Consola
# ---------------------------------------------------------------------------
def _labels(table: pd.DataFrame) -> Dict[str, Any]:
    return {"barra": table["node"].map(short), "desfase": table["lag"], "modelo": table["model"]}


def _ordered(table: pd.DataFrame, best: str) -> pd.DataFrame:
    """Por barra, desfase y modelo, en el orden de los informes."""
    order = [ORACLE, SMA, DOW, LEAR, LGBM, ENSEMBLE, best + CROSS, REACTIVE]
    return table.sort_values(["node", "lag", "model"], kind="stable", key=lambda values: values.map(
        {name: number for number, name in enumerate(order)} if values.name == "model" else
        {node: number for number, node in enumerate(NODES)} if values.name == "node" else lambda value: value))


def print_selection(tables: Dict[str, pd.DataFrame], frozen: Dict[str, Any], comparison: pd.DataFrame) -> None:
    """Qué se eligió y por qué, con datos previos al holdout."""
    data = tables["seleccion_efectos"]
    title = f"SELECCIÓN PREVIA AL HOLDOUT ({VALIDATION[0]} a {VALIDATION[1]}): media de cada nivel en la grilla"
    show(title, pd.DataFrame({
        "familia": data["familia"], "decisión": data["factor"], "nivel": data["nivel"], "MAE": data["mae"].round(1),
        "RMSE": data["rmse"].round(1), "Spearman": data["spearman"].round(3),
        "neto, mil": (data["neto_usd_mw_yr"] / 1e3).round(1),
        "elegida en": data["veces_elegida"].map("{} de 4".format)}))
    show("CONFIGURACIONES CONGELADAS", pd.DataFrame([
        {"barra": short(row["node"]), "desfase": row["lag"], "familia": family, "configuración": describe(row[family])}
        for row in frozen["configuraciones"] for family in (LEAR, LGBM)]))

    def whole(values: pd.Series, unit: str) -> pd.Series:
        return values.map(lambda value: "—" if pd.isna(value) else f"{value:.0f}{unit}")

    show("RECALIBRACIÓN Y ENSEMBLE EN LA VALIDACIÓN", pd.DataFrame({
        "barra": comparison["node"].map(short), "desfase": comparison["lag"], "modelo": comparison["modelo"],
        "se recalibra cada": whole(comparison["recalibracion_dias"], " d"),
        "cómputo": whole(comparison["segundos"], " s"),
        "MAE": comparison["mae"].round(1), "Spearman": comparison["spearman"].round(3),
        "neto, mil": (comparison["neto_usd_mw_yr"] / 1e3).round(1)}))
    print(f"  modelo puntual elegido antes del holdout: {frozen['modelo_puntual']}")


def print_report(tables: Dict[str, pd.DataFrame], best: str) -> None:
    """Tablas del holdout. Todo va con IC de 95 % entre corchetes; mil = miles de USD/MW-año."""
    data = _ordered(pick(tables["t1_pronostico"], resolution="1h"), best)
    show(f"PRONÓSTICO A 1 H, {HOLDOUT[0]} a {HOLDOUT[1]}", pd.DataFrame({
        **_labels(data), "WAPE, %": intervals(data, "wape_pct"), "MAE": intervals(data, "mae_usd_mwh"),
        "RMSE": intervals(data, "rmse_usd_mwh"), "Spearman": intervals(data, "spearman", 1.0, 3)}))
    for rrep in RREPS:
        data = _ordered(pick(tables["t2_economia"], resolution=HELD, rrep=rrep), best)
        show(f"DESPACHO 1h->15min, R_rep {rrep / 1e3:.0f}k", pd.DataFrame({
            **_labels(data), "neto, mil": intervals(data, "neto_usd_mw_yr", 1e-3),
            "captura, %": intervals(data, "captura_pct", 1.0, 0),
            "días < 0, %": data["dias_negativos_pct"].map("{:.0f}".format),
            "regret": (data["regret_total_usd_mw_yr"] / 1e3).map("{:.1f}".format),
            "timing": intervals(data, "regret_timing_usd_mw_yr", 1e-3, 0),
            "energía": (data["regret_energia_usd_mw_yr"] / 1e3).map("{:.1f}".format),
            "desgaste": (data["regret_desgaste_usd_mw_yr"] / 1e3).map("{:.1f}".format),
            "margen, USD/MWh": intervals(data, "margen_usd_mwh", 1.0, 0)}))
    data = tables["t3_tests_pareados"]
    for measure, scale, digits in (("neto", 1e-3, 1), ("spearman", 1.0, 3)):
        part = data[(data["medida"] == measure) & (data["familia"] != "CRUCERO contra P.MONTT")]
        unit = "mil" if measure == "neto" else "Spearman diario"
        show(f"TESTS PAREADOS, A - B en {unit}", pd.DataFrame({
            "barra": part["node"].map(short), "R_rep": (part["rrep"] / 1e3).map("{:.0f}k".format),
            "desfase": part["lag"], "A": part["A"], "B": part["B"], "A - B": intervals(part, "dif", scale, digits),
            **{f"p HAC {lags}": part[f"p_hac{lags}"].map(p_text) for lags in HAC_LAGS},
            "p Holm": part["p_holm"].map(p_text)}))
    part = pick(data, familia="CRUCERO contra P.MONTT", rrep=BASE_RREP)
    show("CRUCERO - P.MONTT EN EL HOLDOUT, 100k, mil", pd.DataFrame({
        "modelo": part["A"].str.split().str[1], "desfase": part["lag"], "diferencia": intervals(part, "dif", 1e-3),
        **{f"p HAC {lags}": part[f"p_hac{lags}"].map(p_text) for lags in HAC_LAGS}}))
    _print_calendar(tables["t4_calendario"], best)
    data = pick(tables["t1_pronostico"], resolution=FINE)
    show("PRONÓSTICO NATIVO DE 15 MIN, sin desfase", pd.DataFrame({
        **_labels(data), "MAE": intervals(data, "mae_usd_mwh"), "Spearman": intervals(data, "spearman", 1.0, 3),
        "corr. dentro de la hora": intervals(data, "corr_dentro_de_la_hora", 1.0, 2)}))


def _print_calendar(table: pd.DataFrame, best: str) -> None:
    data = pick(table, rrep=BASE_RREP, lag=0)
    parts = {name: pick(data, model=name) for name in (ORACLE, SMA, best)}
    first = parts[SMA]
    for node in NODES:
        show(f"{short(node)} POR PERÍODO, 100k sin desfase, mil", pd.DataFrame({
            "período": first["periodo"].to_numpy(), "días": first["n_dias"].to_numpy(),
            **{name: intervals(part, short(node), 1e-3) for name, part in parts.items()},
            f"{best} - sma_7d": intervals(parts[best], f"{short(node)} menos sma_7d", 1e-3),
            **{f"Spearman {name}": [f"{value:.2f}" for value in parts[name][f"spearman {short(node)}"]]
               for name in (SMA, best)}}))
    show("CRUCERO - P.MONTT POR PERÍODO, 100k sin desfase, mil", pd.DataFrame({
        "período": first["periodo"].to_numpy(),
        **{name: intervals(part, "CRUCERO menos P.MONTT", 1e-3) for name, part in parts.items()}}))


def summary_records(table: pd.DataFrame) -> List[Row]:
    """Filas para JSON, con 8 cifras significativas."""
    plain = table.map(lambda cell: float(f"{cell:.8g}") if isinstance(cell, float) else cell)
    return list(json.loads(plain.to_json(orient="records", date_format="iso", double_precision=15)))
