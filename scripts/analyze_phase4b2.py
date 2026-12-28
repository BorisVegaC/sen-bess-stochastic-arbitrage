"""Informe de la Fase 4B.2: calibración de los escenarios, frontera riesgo-retorno, VSS y EVPI (etapa ``informe``).

Convenciones
------------
* Despacho ``1h->15min`` en los mismos 517 días de la Fase 4B.1. Las referencias se leen de las fases 4A y 4B.1.
* ``*_lo95`` y ``*_hi95``: bootstrap estacionario por días, bloque medio 14, con las mismas réplicas para todas las
  series: toda diferencia es pareada, también la de CVaR. ``p_hac14``: test sobre la media del diferencial diario con
  varianza de Newey-West. ``p_holm`` lo corrige por las comparaciones de la misma familia y ``R_rep``.
* El CVaR es el de la **utilidad** diaria realizada: la media del peor 10 % de los días [USD/MW-día]. Más alto es mejor.
* ``VSS_mean`` = neto con aversión cero menos neto del ensemble puntual: lo que vale pasar del pronóstico a la media de
  los escenarios. ``VSS_cvar(L)`` = cambio de cada métrica entre ``L`` y cero: lo que hace la aversión al riesgo.
  ``EVPI`` = neto del techo menos neto con aversión cero.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, Final, List, NamedTuple, Sequence, Tuple

import numpy as np
import pandas as pd

from analyze_phase4a_diagnostics import (
    ANNUAL,
    DOW,
    EFC,
    ENERGY,
    GROSS,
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
    intervals,
    mean_of_days,
    p_text,
    pick,
    regret_rates,
    short,
    show,
    take,
)
from analyze_phase4b1 import ENSEMBLE, LEAR, LGBM, benchmark_files, new_files
from backtest.baseline_runs import HELD, ORACLE, REACTIVE, RunSpec
from backtest.diagnostics import calendar_periods, cut_days
from backtest.inference import Estimate, estimate, holm, mean_test, percentile_interval, ratio
from backtest.metrics import daily_rank_correlation, max_drawdown
from backtest.model_selection import HOLDOUT
from backtest.probabilistic import central_interval, covered, crps, pinball, randomized_pit, sample_quantiles
from backtest.risk import lower_quantile, tail_mean, volatility
from backtest.run_store import run_files
from backtest.scenario_diagnostics import position_revenue
from backtest.scenario_selection import EVALUATION, GENERATORS, RISK_WEIGHTS, TAIL
from data.schema import CMG_COLUMN
from forecasting.quantiles import LEVELS
from physics.battery import BatteryBESS

POWER: Final[float] = BatteryBESS().power_max_mw
BASE_RREP: Final[float] = RREPS[0]
HAC: Final[int] = 14
PIT_SEED: Final[int] = 20240812
SAME_USD: Final[float] = 1e-3  # diferencia diaria bajo la cual dos corridas son la misma
NOMINAL: Final[Tuple[float, ...]] = (0.50, 0.80, 0.90)
BLOCKS: Final[Dict[str, Tuple[int, ...]]] = {"10-17 h": tuple(range(10, 18)), "18-06 h": (*range(18, 24), *range(0, 7))}
SAMPLES: Final[Dict[str, Any]] = {"validación": EVALUATION, "holdout": HOLDOUT}
REFERENCES: Final[Tuple[str, ...]] = (ORACLE, SMA, DOW, LEAR, LGBM, ENSEMBLE, REACTIVE)
NEUTRAL: Final[str] = "estoc_0.0"
MIN_ENERGY_MWH: Final[float] = 200.0  # si alguna réplica descarga menos (5 ciclos), el margen por MWh no se informa
Key = Tuple[str, float, int, str]  # barra, R_rep, desfase y modelo
Replicated = Tuple[float, np.ndarray]  # valor en la muestra y en cada réplica
Measured = Dict[Key, Dict[str, Replicated]]
Runs = Sequence[Tuple[RunSpec, Dict[str, str]]]  # corridas y sus nombres base por resolución


class Forecasts(NamedTuple):
    """Lo necesario para puntuar los escenarios de una celda en una muestra.

    Attributes:
        paths: Generador -> ``(días, S, 24)``.
        actual: Precio realizado, ``(días, 24)``.
        point: Pronóstico puntual del ensemble, ``(días, 24)``.
        position: Posición del despacho determinístico de ese pronóstico, ``(días, 24)`` [MWh/MW].
    """

    paths: Dict[str, np.ndarray]
    actual: np.ndarray
    point: np.ndarray
    position: np.ndarray


class Economics(NamedTuple):
    """Series diarias del holdout.

    Attributes:
        daily: Columna -> matriz con una fila por día y una columna por ``Key``.
        hours: Horas de cada día, en una columna.
        chosen: ``(barra, desfase)`` -> peso del riesgo de referencia.
        generator: Generador elegido.
        ablation: Serie diaria de las ablaciones.
    """

    daily: Dict[str, pd.DataFrame]
    hours: pd.DataFrame
    chosen: Dict[Tuple[str, int], float]
    generator: str
    ablation: pd.DataFrame


def model_name(weight: float) -> str:
    return f"estoc_{weight:.1f}"


# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------
def saved_runs(benchmark_dir: Path, point_dir: Path, folder: Path, point: Runs, own: Runs) -> Dict[Any, Path]:
    """JSON de cada corrida que se compara, verificada contra los parámetros con que se pide.

    Args:
        benchmark_dir: Corridas de la Fase 4A.
        point_dir: Corridas de la Fase 4B.1.
        folder: Corridas estocásticas.
        point: Modelos puntuales de la Fase 4B.1 que sirven de referencia.
        own: Corridas estocásticas.

    Returns:
        ``(barra, R_rep, desfase, resolución, modelo)`` -> ruta.

    Raises:
        ValueError: Falta alguna, o se hizo con otros datos o parámetros.
    """
    wanted = list(product(NODES, RREPS, LAGS, ("1h", HELD), (ORACLE, SMA, DOW, REACTIVE)))
    return {**benchmark_files(benchmark_dir, wanted), **new_files(point_dir, point), **new_files(folder, own)}


def load_economics(
    paths: Dict[Any, Path], chosen: Dict[Tuple[str, int], float], generator: str, ablation: pd.DataFrame
) -> Economics:
    """Lee las series diarias y comprueba que todas las fases liquidaron con los mismos precios.

    Raises:
        ValueError: Alguna corrida usó otros precios, o la ablación no reproduce al ensemble sin deformar.
    """
    tables: Dict[Key, pd.DataFrame] = {}
    prices: Dict[str, np.ndarray] = {}
    for (node, rrep, lag, resolution, model), path in paths.items():
        if resolution != HELD:
            continue
        files = run_files(path.parent, path.stem)
        tables[node, rrep, lag, model] = cut_days(pd.read_parquet(files.daily).set_index("date"), *HOLDOUT)
        ledger = pd.read_parquet(files.dispatch, columns=["timestamp_local", CMG_COLUMN])
        date = ledger["timestamp_local"].dt.tz_localize(None).dt.normalize()
        paid = ledger[CMG_COLUMN][date.between(*(pd.Timestamp(day) for day in HOLDOUT)).to_numpy()].to_numpy()
        if not np.array_equal(prices.setdefault(node, paid), paid):
            raise ValueError(f"{path.name}: se liquidó con precios distintos a los de las demás corridas.")
    names = ["node", "rrep", "lag", "model"]
    daily = {name: pd.concat({key: table[name] for key, table in tables.items()}, axis=1, names=names)
             for name in (NET, GROSS, WEAR, ENERGY, EFC)}
    for (node, lag), table in ablation[(ablation["ablacion"] == "diferencial") & (ablation["valor"] == 1.0)].groupby(
            ["node", "lag"]):
        if np.abs(table[NET].to_numpy() - daily[NET][node, BASE_RREP, lag, ENSEMBLE].to_numpy()).max() > SAME_USD:
            raise ValueError(f"{short(node)}, {lag} h: la ablación sin deformar no reproduce al ensemble guardado.")
    return Economics(daily, next(iter(tables.values()))[["n_intervals"]] / 4.0, chosen, generator, ablation)


# ---------------------------------------------------------------------------
# Calibración
# ---------------------------------------------------------------------------
def _daily(values: np.ndarray, hours: Sequence[int] = range(24)) -> np.ndarray:
    """Media de cada día sobre esas horas, sin contar la que no existe."""
    chosen = values[:, list(hours)]
    return np.asarray(np.nanmean(chosen, axis=1))


def calibration_tables(cells: Dict[Tuple[str, int, str], Forecasts], sampler: Sampler) -> Dict[str, pd.DataFrame]:
    """Puntajes de cada generador en ambas muestras.

    Con escenarios calibrados el PIT es uniforme: ``pit_media`` (su media menos 0,5) y ``pit_dispersion`` (su varianza
    sobre la uniforme, menos 1) son cero. Media positiva: el precio cae alto en los escenarios. Dispersión positiva:
    escenarios demasiado angostos, histograma en U.

    Args:
        cells: ``(barra, desfase, muestra)`` -> datos.
        sampler: Réplicas por período.
    """
    scores: List[Row] = []
    by_hour: List[Row] = []
    by_level: List[Row] = []
    by_decile: List[Row] = []
    revenue: List[Row] = []
    spreads: List[Row] = []
    tests: List[Row] = []
    for (node, lag, sample), data in cells.items():
        counts, label = sampler([SAMPLES[sample]]), {"node": node, "lag": lag, "muestra": sample}
        error = _daily(np.abs(data.point - data.actual))
        daily_scores: Dict[str, np.ndarray] = {ENSEMBLE: error}

        def mean(name: str, values: np.ndarray, counts: np.ndarray = counts) -> Row:
            return columns(name, mean_of_days(values[:, None], counts), 0)

        for generator, paths in data.paths.items():
            own = {**label, "generador": generator}
            score, quantiles = crps(paths, data.actual), sample_quantiles(paths, LEVELS)
            daily_scores[generator] = _daily(score)
            loss, expected = pinball(quantiles, data.actual, LEVELS), paths.mean(axis=1)
            pit = randomized_pit(paths, data.actual, PIT_SEED)
            row: Row = {**own, "n_dias": len(error), **mean("crps", daily_scores[generator]),
                        **columns("habilidad_pct", estimate(counts, np.column_stack(
                            [100.0 * (error - daily_scores[generator]), error]), ratio)),
                        **mean("pinball", _daily(loss.mean(axis=2))),
                        **mean("sesgo_vs_real", _daily(expected - data.actual)),
                        **mean("sesgo_vs_ensemble", _daily(expected - data.point))}
            for name, moment in (("pit_media", pit - 0.5), ("pit_dispersion", 12.0 * (pit - 0.5) ** 2 - 1.0)):
                series = _daily(moment)
                test = mean_test(series, HAC)
                row.update({**mean(name, series), f"{name}_p_hac14": test.p_value if test else None})
            for nominal in NOMINAL:
                inside, (low, high) = 100.0 * covered(paths, data.actual, nominal), central_interval(paths, nominal)
                tag = f"{100 * nominal:.0f}"
                row.update(mean(f"cobertura_{tag}", _daily(inside)))
                row.update(mean(f"ancho_{tag}", _daily(high - low)))
                for name, hours in BLOCKS.items():
                    row.update(mean(f"cobertura_{tag} {name}", _daily(inside, hours)))
                by_hour += [{**own, "nominal_pct": 100.0 * nominal, "hora": hour,
                             **columns("cobertura_pct", mean_of_days(inside[:, [hour]], counts), 0)}
                            for hour in range(24)]
            scores.append(row)
            by_level += [{**own, "nivel": level, **mean("pinball", _daily(loss[..., number])),
                          "frecuencia_bajo_pct": 100.0 * float(np.nanmean(
                              np.where(np.isfinite(data.actual), data.actual <= quantiles[..., number], np.nan)))}
                         for number, level in enumerate(LEVELS)]
            edges = np.linspace(0.0, 1.0, 11)
            for number in range(10):
                share = ((pit >= edges[number]) & (pit < edges[number + 1] + (number == 9))).astype(np.float64)
                share = np.where(np.isfinite(pit), 100.0 * share, np.nan)
                by_decile.append({**own, "decil": number + 1, **mean("frecuencia_pct", _daily(share))})
            revenue.append({**own, **_revenue_row(data, paths, counts)})
        sources = {ENSEMBLE: data.point, **{name: paths.mean(axis=1) for name, paths in data.paths.items()}}
        spreads += [{**label, "fuente": name, **_spread_row(values, data.actual, counts)}
                    for name, values in sources.items()]
        for a, b in (("mezcla", "resid_boot"), ("mezcla", "lgbm_q_schaake"), ("lgbm_q_schaake", "resid_boot"),
                     *((generator, ENSEMBLE) for generator in data.paths)):
            difference = daily_scores[a] - daily_scores[b]
            test = mean_test(difference, HAC)
            tests.append({**label, "A": a, "B": b, **mean("dif_crps", difference),
                          "p_hac14": test.p_value if test else None})
    return {"p1_calibracion": pd.DataFrame(scores), "p2_cobertura_por_hora": pd.DataFrame(by_hour),
            "p3_pinball_por_cuantil": pd.DataFrame(by_level), "p4_pit": pd.DataFrame(by_decile),
            "p5_ingreso_del_plan": pd.DataFrame(revenue), "p6_tests_crps": pd.DataFrame(tests),
            "p7_diferenciales": pd.DataFrame(spreads)}


def _spread_row(forecast: np.ndarray, actual: np.ndarray, counts: np.ndarray) -> Row:
    """Qué tan bien anticipa un pronóstico los diferenciales entre horas, que son lo que paga el arbitraje.

    ``pendiente`` es la del desvío real de cada hora respecto de la media de su día sobre el desvío pronosticado: 1 si
    los diferenciales se cumplen en promedio, y mayor que 1 si el pronóstico los aplana. El nivel del día no influye.
    """
    ahead, seen = (values - np.nanmean(values, axis=1, keepdims=True) for values in (forecast, actual))
    joint, square = np.nansum(ahead * seen, axis=1), np.nansum(ahead**2, axis=1)
    test, valid = mean_test(joint - square, HAC), np.isfinite(actual)
    order = daily_rank_correlation(actual[valid], forecast[valid], np.nonzero(valid)[0])
    return {**columns("pendiente", estimate(counts, np.column_stack([joint, square]), ratio)),
            "p_hac14_pendiente_1": test.p_value if test else None,
            **columns("spearman", mean_of_days(np.asarray(order)[:, None], counts), 0),
            **{name: float(np.nanstd(values, axis=1).mean())
               for name, values in (("desviacion_prevista", forecast), ("desviacion_real", actual))},
            **columns("sesgo_nivel", mean_of_days(_daily(forecast - actual)[:, None], counts), 0)}


def _revenue_row(data: Forecasts, paths: np.ndarray, counts: np.ndarray) -> Row:
    """Contrasta el ingreso previsto por los escenarios con el realizado, sobre un plan que no los usó."""
    realized, predicted = position_revenue(data.actual, data.position), position_revenue(paths, data.position)
    active = np.abs(data.position).sum(axis=1) > 0.0
    low, high = np.quantile(predicted, [0.05, 0.95], axis=1)
    p10, one = np.quantile(predicted, TAIL, axis=1), np.ones((1, paths.shape[1]))
    tail = np.array([tail_mean(day, TAIL, one)[0] for day in predicted])

    def mean(name: str, values: np.ndarray) -> Row:
        return columns(name, mean_of_days(np.where(active, values, np.nan)[:, None], counts), 0)

    return {"dias_con_plan": int(active.sum()),
            **mean("crps_ingreso", crps(predicted[:, :, None], realized[:, None])[:, 0]),
            **mean("cobertura_90", 100.0 * ((realized >= low) & (realized <= high))),
            **mean("dias_bajo_p10_previsto_pct", 100.0 * (realized < p10)),
            **mean("ingreso_previsto", predicted.mean(axis=1)), **mean("ingreso_realizado", realized),
            **mean("cvar90_previsto", tail)}


# ---------------------------------------------------------------------------
# Riesgo y retorno
# ---------------------------------------------------------------------------
def risk_measures(usd: np.ndarray, hours: np.ndarray, counts: np.ndarray) -> Dict[str, Replicated]:
    """Retorno y riesgo diario de una serie [USD], por MW instalado."""
    one, per_mw = np.ones((1, usd.size)), usd / POWER
    measures: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "neto_usd_mw_yr": lambda drawn: drawn @ (usd * ANNUAL) / (drawn @ hours),
        "cvar90_usd_mw_dia": lambda drawn: tail_mean(per_mw, 0.10, drawn),
        "cvar95_usd_mw_dia": lambda drawn: tail_mean(per_mw, 0.05, drawn),
        "p5_usd_mw_dia": lambda drawn: lower_quantile(per_mw, 0.05, drawn),
        "volatilidad_usd_mw_dia": lambda drawn: volatility(per_mw, drawn),
        "dias_negativos_pct": lambda drawn: 100.0 * (drawn @ (usd < -1e-6)) / drawn.sum(axis=1),
    }
    return {name: (float(measure(one)[0]), measure(counts)) for name, measure in measures.items()}


def replicated_columns(name: str, value: float, replicas: np.ndarray) -> Row:
    return columns(name, Estimate(np.array(value), *percentile_interval(replicas)))


def measure_runs(data: Economics, sampler: Sampler) -> Measured:
    """Medidas de cada corrida en la muestra y en las mismas réplicas, para que toda diferencia quede pareada."""
    counts, hours = sampler([HOLDOUT]), data.hours.to_numpy()[:, 0]
    return {key: risk_measures(data.daily[NET][key].to_numpy(), hours, counts) for key in data.daily[NET].columns}


def table_economics(data: Economics, measured: Measured, sampler: Sampler) -> pd.DataFrame:
    """Retorno, riesgo, captura, energía, margen y regret de cada corrida."""
    counts, hours, rows = sampler([HOLDOUT]), data.hours.to_numpy()[:, 0], []
    for key in data.daily[NET].columns:
        node, rrep, lag, model = key
        own, top = ({name: table[each].to_numpy() for name, table in data.daily.items()}
                    for each in (key, (node, rrep, lag, ORACLE)))
        parts = [table[name] for table in (top, own) for name in (GROSS, ENERGY, WEAR)]
        regret = estimate(counts, np.column_stack([*parts, hours]), regret_rates)

        def quotient(name: str, numerator: np.ndarray, denominator: np.ndarray) -> Row:
            return columns(name, estimate(counts, np.column_stack([numerator, denominator]), ratio))

        rows.append({
            "node": node, "rrep": rrep, "lag": lag, "model": model, "n_dias": hours.size,
            **{name: value for label, each in measured[key].items()
               for name, value in replicated_columns(label, *each).items()},
            "max_drawdown_usd_mw": max_drawdown(own[NET]) / POWER,
            **quotient("captura_pct", 100.0 * own[NET], top[NET]),
            **quotient("energia_vs_techo_pct", 100.0 * own[ENERGY], top[ENERGY]),
            **(quotient("margen_usd_mwh", own[GROSS], own[ENERGY])
               if (counts @ own[ENERGY]).min() > MIN_ENERGY_MWH else {}),
            **{name: value for number, part in enumerate(("energia", "timing", "ingreso", "desgaste", "total"))
               for name, value in columns(f"regret_{part}_usd_mw_yr", regret, number).items()},
            "efc": own[EFC].sum(),
        })
    return pd.DataFrame(rows)


def _difference(data: Economics, measured: Measured, a: Key, b: Key) -> Row:
    """``A - B`` en todas las medidas, pareado, y el test HAC sobre el neto diario."""
    ours, theirs = (data.daily[NET][key].to_numpy() for key in (a, b))
    row: Row = {}
    for name, (value, replicas) in measured[a].items():
        other, others = measured[b][name]
        row.update(replicated_columns(f"dif_{name}", value - other, replicas - others))
    test = mean_test(ours - theirs, HAC)
    row["dif_max_drawdown_usd_mw"] = (max_drawdown(ours) - max_drawdown(theirs)) / POWER
    row["t_hac14"], row["p_hac14"] = (test.t_stat, test.p_value) if test else (None, None)
    return row


def table_value(data: Economics, measured: Measured) -> pd.DataFrame:
    """``VSS_mean``, ``VSS_cvar`` y ``EVPI`` de cada celda."""
    cases = [("VSS_mean", 0.0, NEUTRAL, ENSEMBLE), ("EVPI", 0.0, ORACLE, NEUTRAL)]
    cases += [("VSS_cvar", weight, model_name(weight), NEUTRAL) for weight in RISK_WEIGHTS if weight > 0.0]
    return pd.DataFrame([
        {"node": node, "rrep": rrep, "lag": lag, "medida": name, "lambda": weight, "A": a, "B": b,
         **_difference(data, measured, (node, rrep, lag, a), (node, rrep, lag, b))}
        for node, rrep, lag in product(NODES, RREPS, LAGS) for name, weight, a, b in cases])


def table_tests(data: Economics, measured: Measured) -> pd.DataFrame:
    """Comparaciones contra los modelos puntuales, más la sensibilidad al generador y al nivel del CVaR."""
    rows = []
    for node, rrep, lag in product(NODES, RREPS, LAGS):
        best = model_name(data.chosen[node, lag])
        cases = [("neutral al riesgo", NEUTRAL, other) for other in (ENSEMBLE, LEAR, SMA)]
        if best != NEUTRAL:
            cases += [("lambda de referencia", best, other) for other in (ENSEMBLE, LEAR, SMA)]
        for generator in GENERATORS:
            cases += [("generador", f"{model}_{generator}", model) for model in dict.fromkeys((NEUTRAL, best))]
        cases += [("nivel 95 %", f"{model_name(weight)}_a95", model_name(weight)) for weight in RISK_WEIGHTS]
        rows += [{"familia": family, "node": node, "rrep": rrep, "lag": lag, "A": a, "B": b,
                  **_difference(data, measured, (node, rrep, lag, a), (node, rrep, lag, b))}
                 for family, a, b in cases if (node, rrep, lag, a) in measured]
    table = pd.DataFrame(rows)
    table["p_holm"] = table.groupby(["familia", "rrep"])["p_hac14"].transform(
        lambda values: holm(values.fillna(1.0).astype(np.float64)))
    return table


def table_calendar(data: Economics, sampler: Sampler) -> pd.DataFrame:
    """Neto y días negativos por año y trimestre."""
    rows = []
    for kind, name, spans in calendar_periods(*HOLDOUT):
        if kind == "estación":
            continue
        counts, hours = sampler(spans), take(data.hours, spans)
        for node, rrep, lag in product(NODES, RREPS, LAGS):
            models = dict.fromkeys((ORACLE, SMA, ENSEMBLE, NEUTRAL, model_name(data.chosen[node, lag])))
            usd = take(data.daily[NET][[(node, rrep, lag, model) for model in models]], spans)
            base = usd[:, [list(models).index(ENSEMBLE)]]
            rate, change = annual_rate(usd, hours, counts), annual_rate(usd - base, hours, counts)
            for number, model in enumerate(models):
                rows.append({"tipo": kind, "periodo": name, "n_dias": len(usd), "node": node, "rrep": rrep, "lag": lag,
                             "model": model, "es_referencia_de_riesgo": model == model_name(data.chosen[node, lag]),
                             **columns("neto_usd_mw_yr", rate, number), **columns("menos_ensemble", change, number),
                             "dias_negativos_pct": 100.0 * float((usd[:, number] < -1e-6).mean())})
    return pd.DataFrame(rows)


def table_ablation(data: Economics, measured: Measured, sampler: Sampler) -> pd.DataFrame:
    """Determinístico deformado: cuánto opera, cuánto gana y cómo queda contra los escenarios.

    ``menos_lambda_referencia_*`` lo compara con la aversión elegida, y ``menos_sensibilidad_*`` con esa misma aversión
    sobre los escenarios de un generador que no se eligió.
    """
    counts, hours, rows = sampler([HOLDOUT]), data.hours.to_numpy()[:, 0], []
    other = next(name for name in GENERATORS if name != data.generator)
    for (node, lag, kind, value), table in data.ablation.groupby(["node", "lag", "ablacion", "valor"], sort=False):
        best = model_name(data.chosen[node, lag])
        rivals = {"lambda_referencia": measured[node, BASE_RREP, lag, best],
                  "sensibilidad": measured[node, BASE_RREP, lag, f"{best}_{other}"]}
        top, base = (data.daily[name][node, BASE_RREP, lag, model].to_numpy()
                     for name, model in ((ENERGY, ORACLE), (NET, ENSEMBLE)))
        ours = table[NET].to_numpy()
        changed = np.abs(ours - base).max() > SAME_USD  # sin deformar queda solo redondeo: no hay nada que contrastar
        test, measures = mean_test(ours - base, HAC) if changed else None, risk_measures(ours, hours, counts)
        rows.append({
            "node": node, "lag": lag, "ablacion": kind, "valor": value,
            "energia_vs_techo_pct": 100.0 * table[ENERGY].sum() / top.sum(),
            "margen_usd_mwh": table[GROSS].sum() / table[ENERGY].sum(),
            **{name: each for label in ("neto_usd_mw_yr", "cvar90_usd_mw_dia", "dias_negativos_pct")
               for name, each in replicated_columns(label, *measures[label]).items()},
            **columns("menos_ensemble_usd_mw_yr", annual_rate((ours - base)[:, None], hours[:, None], counts), 0),
            "p_hac14": test.p_value if test else None,
            **{name: each for rival, theirs in rivals.items() for label in ("neto_usd_mw_yr", "cvar90_usd_mw_dia")
               for name, each in replicated_columns(f"menos_{rival}_{label}", measures[label][0] - theirs[label][0],
                                                    measures[label][1] - theirs[label][1]).items()},
        })
    return pd.DataFrame(rows)


def report_tables(
    cells: Dict[Tuple[str, int, str], Forecasts], data: Economics, sampler: Sampler
) -> Dict[str, pd.DataFrame]:
    """Nombre de archivo -> tabla: ``p`` son de los escenarios y ``e`` del despacho."""
    measured = measure_runs(data, sampler)
    return {
        **calibration_tables(cells, sampler),
        "e1_economia": table_economics(data, measured, sampler),
        "e2_valor_y_riesgo": table_value(data, measured),
        "e3_tests_pareados": table_tests(data, measured),
        "e4_calendario": table_calendar(data, sampler),
        "e5_ablacion": table_ablation(data, measured, sampler),
    }


# ---------------------------------------------------------------------------
# Consola
# ---------------------------------------------------------------------------
def _whole(values: pd.Series, scale: float = 1.0, digits: int = 0) -> List[str]:
    """Cifras sin intervalo; un guion donde no están definidas."""
    return ["—" if pd.isna(value) else f"{value * scale:.{digits}f}" for value in values]


def _labels(table: pd.DataFrame, rrep: bool = False) -> Dict[str, Any]:
    out = {"barra": table["node"].map(short), "desfase": table["lag"]}
    return {**out, "R_rep": (table["rrep"] / 1e3).map("{:.0f}k".format)} if rrep else out


def deformation(kind: str, value: float) -> str:
    """Nombre legible de una ablación."""
    return {"diferencial": f"diferenciales x {value:g}", "desgaste": f"R_rep visto {value / 1e3:.0f}k",
            "solo nivel": "nivel de los escenarios", "solo forma": "forma de los escenarios"}[kind]


def print_calibration(tables: Dict[str, pd.DataFrame]) -> None:
    """Puntajes de los tres generadores antes y durante el holdout."""
    data = tables["p1_calibracion"]
    for sample, (first, last) in SAMPLES.items():
        part = pick(data, muestra=sample)
        show(f"ESCENARIOS, {sample} ({first} a {last}); USD/MWh", pd.DataFrame({
            **_labels(part), "generador": part["generador"], "CRPS": intervals(part, "crps"),
            "mejora sobre MAE, %": intervals(part, "habilidad_pct", 1.0, 0),
            "pinball": _whole(part["pinball"], digits=2),
            **{f"cob. {tag} %": intervals(part, f"cobertura_{tag}", 1.0, 0) for tag in ("50", "80", "90")},
            "ancho 90 %": _whole(part["ancho_90"]), "sesgo": intervals(part, "sesgo_vs_real"),
            "media - ensemble": intervals(part, "sesgo_vs_ensemble")}))
    part = pick(data, muestra="holdout")
    show("COBERTURA DEL INTERVALO DE 80 % POR HORARIO Y MOMENTOS DEL PIT, holdout", pd.DataFrame({
        **_labels(part), "generador": part["generador"],
        **{name: intervals(part, f"cobertura_80 {name}", 1.0, 0) for name in BLOCKS},
        "PIT, media - 0,5": intervals(part, "pit_media", 1.0, 3), "p HAC": part["pit_media_p_hac14"].map(p_text),
        "PIT, dispersión": intervals(part, "pit_dispersion", 1.0, 2),
        "p HAC ": part["pit_dispersion_p_hac14"].map(p_text)}))
    part = tables["p5_ingreso_del_plan"]
    show("INGRESO DE UN PLAN FIJO (el del ensemble), USD/MW-día", pd.DataFrame({
        "muestra": part["muestra"], **_labels(part), "generador": part["generador"],
        "cob. 90 %": intervals(part, "cobertura_90", 1.0, 0),
        "% días bajo el P10 previsto": intervals(part, "dias_bajo_p10_previsto_pct", 1.0, 0),
        "previsto": _whole(part["ingreso_previsto"]), "realizado": _whole(part["ingreso_realizado"]),
        "CVaR90 previsto": _whole(part["cvar90_previsto"])}))
    part = tables["p7_diferenciales"]
    show("DIFERENCIALES ENTRE HORAS: real sobre previsto (mayor que 1: el pronóstico los aplana)", pd.DataFrame({
        "muestra": part["muestra"], **_labels(part), "pronóstico": part["fuente"],
        "pendiente": intervals(part, "pendiente", 1.0, 2), "p HAC (= 1)": part["p_hac14_pendiente_1"].map(p_text),
        "desv. prevista": _whole(part["desviacion_prevista"], digits=1),
        "desv. real": _whole(part["desviacion_real"], digits=1), "Spearman": intervals(part, "spearman", 1.0, 3),
        "sesgo del nivel": intervals(part, "sesgo_nivel")}))
    part = tables["p6_tests_crps"]
    part = part[(part["muestra"] == "holdout") & (part["B"] != ENSEMBLE)]
    show("CRPS ENTRE GENERADORES, holdout (negativo: gana A)", pd.DataFrame({
        **_labels(part), "A": part["A"], "B": part["B"], "A - B": intervals(part, "dif_crps", 1.0, 2),
        "p HAC 14": part["p_hac14"].map(p_text)}))


def print_risk(tables: Dict[str, pd.DataFrame], chosen: Dict[Tuple[str, int], float]) -> None:
    """Frontera, valor de los escenarios, energía movida y ablaciones."""
    order = [*REFERENCES, *(model_name(weight) for weight in RISK_WEIGHTS)]
    data = tables["e1_economia"]
    data = data[data["model"].isin(order)].sort_values("model", key=lambda names: names.map(order.index), kind="stable")
    for rrep, (node, lag) in product(RREPS, chosen):
        part, mark = pick(data, rrep=rrep, node=node, lag=lag), model_name(chosen[node, lag])
        show(f"RIESGO Y RETORNO, {short(node)}, {lag} h, {rrep / 1e3:.0f}k (*: lambda elegido antes del holdout)",
             pd.DataFrame({
                 "modelo": [name + (" *" if name == mark else "") for name in part["model"]],
                 "neto, mil": intervals(part, "neto_usd_mw_yr", 1e-3),
                 "CVaR90, USD/MW-día": intervals(part, "cvar90_usd_mw_dia", 1.0, 0),
                 "P5": _whole(part["p5_usd_mw_dia"]), "volat.": _whole(part["volatilidad_usd_mw_dia"]),
                 "días < 0, %": intervals(part, "dias_negativos_pct", 1.0, 0),
                 "drawdown": _whole(part["max_drawdown_usd_mw"]),
                 "energía, % techo": _whole(part["energia_vs_techo_pct"]), "margen": _whole(part["margen_usd_mwh"])}))
    data = tables["e2_valor_y_riesgo"]
    part = data[data["medida"] != "VSS_cvar"]
    show("VSS_mean Y EVPI, mil USD/MW-año", pd.DataFrame({
        "medida": part["medida"], **_labels(part, rrep=True), "valor": intervals(part, "dif_neto_usd_mw_yr", 1e-3),
        "p HAC 14": part["p_hac14"].map(p_text)}))
    part = pick(data, medida="VSS_cvar", rrep=BASE_RREP)
    show("VSS_cvar: CAMBIO RESPECTO DE LA AVERSIÓN CERO, 100k", pd.DataFrame({
        **_labels(part), "lambda": part["lambda"], "neto, mil": intervals(part, "dif_neto_usd_mw_yr", 1e-3),
        "p HAC 14": part["p_hac14"].map(p_text), "CVaR90": intervals(part, "dif_cvar90_usd_mw_dia", 1.0, 0),
        "P5": intervals(part, "dif_p5_usd_mw_dia", 1.0, 0), "volat.": _whole(part["dif_volatilidad_usd_mw_dia"]),
        "días < 0, puntos": intervals(part, "dif_dias_negativos_pct", 1.0, 0),
        "drawdown": _whole(part["dif_max_drawdown_usd_mw"])}))
    _print_volume(tables)


def _print_volume(tables: Dict[str, pd.DataFrame]) -> None:
    order = [SMA, ENSEMBLE, *(model_name(weight) for weight in RISK_WEIGHTS)]
    data = pick(tables["e1_economia"], node=PMONTT, rrep=BASE_RREP)
    data = data[data["model"].isin(order)].sort_values("model", key=lambda names: names.map(order.index), kind="stable")
    for lag in LAGS:
        part = pick(data, lag=lag)
        show(f"P.MONTT, {lag} h, 100k: CUÁNTO OPERA Y DÓNDE PIERDE, mil USD/MW-año", pd.DataFrame({
            "modelo": part["model"], "energía, % techo": intervals(part, "energia_vs_techo_pct", 1.0, 0),
            "margen, USD/MWh": intervals(part, "margen_usd_mwh", 1.0, 0),
            "neto": intervals(part, "neto_usd_mw_yr", 1e-3),
            "regret": intervals(part, "regret_total_usd_mw_yr", 1e-3, 0),
            **{name: _whole(part[f"regret_{name}_usd_mw_yr"], 1e-3) for name in ("timing", "energia", "desgaste")}}))
    part = tables["e5_ablacion"]
    show("ABLACIÓN EN P.MONTT, 100k: determinístico deformado contra el ensemble", pd.DataFrame({
        "desfase": part["lag"], "deformación": [deformation(*case) for case in zip(part["ablacion"], part["valor"])],
        "energía, % techo": _whole(part["energia_vs_techo_pct"]), "margen": _whole(part["margen_usd_mwh"]),
        "neto, mil": intervals(part, "neto_usd_mw_yr", 1e-3),
        "contra el ensemble": intervals(part, "menos_ensemble_usd_mw_yr", 1e-3),
        "p HAC 14": part["p_hac14"].map(p_text), "CVaR90": _whole(part["cvar90_usd_mw_dia"]),
        **{f"{measure} contra {name}": intervals(part, f"menos_{rival}_{column}", scale, digits)
           for rival, name in (("lambda_referencia", "lambda elegido"), ("sensibilidad", "sensibilidad"))
           for measure, column, scale, digits in (("neto", "neto_usd_mw_yr", 1e-3, 1),
                                                  ("CVaR90", "cvar90_usd_mw_dia", 1.0, 0))}}))


def print_comparisons(tables: Dict[str, pd.DataFrame], chosen: Dict[Tuple[str, int], float]) -> None:
    """Tests pareados y desglose por período."""
    data = tables["e3_tests_pareados"]
    for family in data["familia"].unique():
        part = pick(data, familia=family)
        show(f"TESTS PAREADOS, {family}: A - B", pd.DataFrame({
            **_labels(part, rrep=True), "A": part["A"], "B": part["B"],
            "neto, mil": intervals(part, "dif_neto_usd_mw_yr", 1e-3), "p HAC 14": part["p_hac14"].map(p_text),
            "p Holm": part["p_holm"].map(p_text), "CVaR90": intervals(part, "dif_cvar90_usd_mw_dia", 1.0, 0)}))
    data = tables["e4_calendario"]
    for node, lag in chosen:
        part, best = pick(data, node=node, lag=lag, rrep=BASE_RREP), model_name(chosen[node, lag])
        table: Dict[str, Any] = {"período": part["periodo"].unique()}
        for model in dict.fromkeys((ENSEMBLE, NEUTRAL, best)):
            own = pick(part, model=model)
            table[model] = [f"{value / 1e3:.1f} ({share:.0f} %)"
                            for value, share in zip(own["neto_usd_mw_yr"], own["dias_negativos_pct"])]
            if model != ENSEMBLE:
                table[f"{model} - ensemble"] = intervals(own, "menos_ensemble", 1e-3)
        show(f"POR PERÍODO, {short(node)}, {lag} h, 100k: neto en mil (y % de días negativos)", pd.DataFrame(table))
