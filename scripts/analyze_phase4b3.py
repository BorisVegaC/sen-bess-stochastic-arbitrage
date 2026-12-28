"""Informe de la Fase 4B.3: valor de la latencia, prima sub-horaria, cierre del EVPI y riesgo-retorno.

Convenciones
------------
* Todo se liquida a precios de 15 min con un solo rainflow, en los mismos 517 días de las fases 4B.1 y 4B.2. Los
  modelos day-ahead (``lear``, ``ensemble``, ``estoc_cvar``) deciden a 1 h y mantienen la potencia dentro de la hora.
* ``desfase`` es la antigüedad mínima del precio que se puede usar: 0 = el último cuarto de hora ya cerrado.
* ``*_lo95`` y ``*_hi95``: bootstrap estacionario por días, bloque medio 14, con las mismas réplicas para todas las
  series: toda diferencia es pareada. ``p_hac14``: test sobre la media del diferencial diario con varianza de
  Newey-West. ``p_holm`` lo corrige por las comparaciones de la misma familia y ``R_rep``.
* El CVaR es el de la **utilidad** diaria realizada: la media del peor 10 % de los días [USD/MW-día]. Más alto es mejor.
* **Valor de la telemetría** = neto sin desfase menos neto con desfase, del mismo controlador: lo máximo que conviene
  pagar por recibir el precio a tiempo.
* Con 1 h o 6 h de desfase, el ``ensemble`` sin desfase no se puede tener a las 00:00: le faltan las últimas horas de la
  víspera. El que ya existe a esa hora es el de 24 h, y se compara contra ambos.
* **Cierre del EVPI** = lo que gana el control intradiario sobre el despacho day-ahead neutral de la Fase 4B.2 sin
  desfase, como fracción de lo que ganaría la previsión perfecta, decidiendo a 1 h (el EVPI de esa fase) o a 15 min.
* **Riesgo-retorno** = neto medio diario por dólar de CVaR 90 % perdido, o por dólar de desviación estándar diaria. Es
  infinito donde el peor 10 % de los días gana dinero, que es su límite cuando esa pérdida tiende a cero.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any, Dict, Final, List, NamedTuple, Tuple

import numpy as np
import pandas as pd

from analyze_phase4a_diagnostics import (
    ANNUAL,
    EFC,
    ENERGY,
    FINE,
    GROSS,
    NET,
    NODES,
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
    short,
    show,
    take,
)
from analyze_phase4b1 import ENSEMBLE, LEAR, benchmark_files, new_files
from analyze_phase4b2 import (
    BASE_RREP,
    MIN_ENERGY_MWH,
    POWER,
    Key,
    Measured,
    Runs,
    difference,
    measure_runs,
    replicated_columns,
)
from backtest.baseline_runs import HELD, ORACLE, REACTIVE
from backtest.diagnostics import calendar_periods, cut_days
from backtest.inference import estimate, holm, ratio
from backtest.intraday_runs import REACTIVE_WEAR
from backtest.intraday_selection import CONTROLLERS, LAGS
from backtest.metrics import HOURS_PER_YEAR, max_drawdown
from backtest.model_selection import HOLDOUT
from backtest.run_store import run_files
from data.schema import CMG_COLUMN
from forecasting.intraday import HORIZONS, DayAheadBase

CEILING, CEILING_1H = "techo_15min", "techo_1h"
AVERSE, NEUTRAL = "estoc_cvar", "estoc_neutral"
HOURLY: Final[str] = "_1h"
PILOT: Final[str] = "mpc_resid_boot"
OLD_LAGS: Final[Tuple[int, ...]] = (0, 24)
SCORED: Final[Tuple[int, ...]] = (1, 4, 16, 32)  # cuartos adelante cuyo error se informa
RISKS: Final[Tuple[Tuple[str, str, float], ...]] = (
    ("neto_por_cvar90", "cvar90_usd_mw_dia", -1.0), ("neto_por_volatilidad", "volatilidad_usd_mw_dia", 1.0))


class Study(NamedTuple):
    """Series diarias del holdout.

    Attributes:
        daily: Columna -> matriz con una fila por día y una columna por ``(barra, R_rep, desfase, modelo)``.
        hours: Horas de cada día, en una columna.
        winner: Controlador elegido antes del holdout.
    """

    daily: Dict[str, pd.DataFrame]
    hours: pd.DataFrame
    winner: str

    @property
    def other(self) -> str:
        """El otro controlador."""
        return next(name for name in CONTROLLERS if name != self.winner)

    def has(self, key: Key) -> bool:
        """Si existe esa corrida."""
        return key in self.daily[NET].columns

    def series(self, column: str, key: Key) -> np.ndarray:
        """Serie diaria de una corrida."""
        return np.asarray(self.daily[column][key])


class NowcastCell(NamedTuple):
    """Lo necesario para medir el error de los pronósticos intradiarios de una celda.

    Attributes:
        base: Day-ahead vigente.
        prices: Precio realizado sobre ``base.index``.
        corrections: Modelo -> correcciones.
    """

    base: DayAheadBase
    prices: np.ndarray
    corrections: Dict[str, np.ndarray]


# ---------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------
def saved_runs(
    phase4a: Path, phase4b1: Path, phase4b2: Path, folder: Path, point: Runs, stochastic: Runs,
    names: Dict[Tuple[str, int, str], str], own: Runs,
) -> Dict[Key, Path]:
    """Corrida de cada modelo que se compara, verificada contra los parámetros con que se pide.

    Args:
        phase4a: Corridas de la Fase 4A.
        phase4b1: Corridas de la Fase 4B.1.
        phase4b2: Corridas de la Fase 4B.2.
        folder: Corridas intradiarias.
        point: Modelos puntuales day-ahead.
        stochastic: Despachos estocásticos de referencia.
        names: ``(barra, desfase, modelo)`` de la Fase 4B.2 -> nombre en este informe.
        own: Corridas intradiarias.

    Raises:
        ValueError: Falta alguna, o se hizo con otros datos o parámetros.
    """
    wanted = [(node, rrep, lag, resolution, model) for node, rrep, lag in product(NODES, RREPS, OLD_LAGS)
              for resolution, model in ((FINE, ORACLE), (HELD, ORACLE), (FINE, SMA), (FINE, REACTIVE))]
    out: Dict[Key, Path] = {}
    for (node, rrep, lag, resolution, model), path in benchmark_files(phase4a, wanted).items():
        label = {(FINE, ORACLE): CEILING, (HELD, ORACLE): CEILING_1H}.get((resolution, model), model)
        out[node, rrep, lag, label] = path
    for (node, rrep, lag, resolution, model), path in new_files(phase4b1, point).items():
        if resolution == HELD:
            out[node, rrep, lag, model] = path
    for (node, rrep, lag, resolution, model), path in new_files(phase4b2, stochastic).items():
        if resolution == HELD:
            out[node, rrep, lag, names[node, lag, model]] = path
    out.update({(node, rrep, lag, model): path for (node, rrep, lag, _, model), path in new_files(folder, own).items()})
    return out


def load_study(paths: Dict[Key, Path], winner: str) -> Study:
    """Lee las series diarias y comprueba que todas las fases liquidaron con los mismos precios de 15 min.

    Raises:
        ValueError: Alguna corrida usó otros precios.
    """
    tables: Dict[Key, pd.DataFrame] = {}
    prices: Dict[str, np.ndarray] = {}
    for key, path in paths.items():
        files = run_files(path.parent, path.stem)
        tables[key] = cut_days(pd.read_parquet(files.daily).set_index("date"), *HOLDOUT)
        ledger = pd.read_parquet(files.dispatch, columns=["timestamp_local", CMG_COLUMN])
        date = ledger["timestamp_local"].dt.tz_localize(None).dt.normalize()
        paid = ledger[CMG_COLUMN][date.between(*(pd.Timestamp(day) for day in HOLDOUT)).to_numpy()].to_numpy()
        if not np.array_equal(prices.setdefault(key[0], paid), paid):
            raise ValueError(f"{path.name}: se liquidó con precios distintos a los de las demás corridas.")
    names = ["node", "rrep", "lag", "model"]
    daily = {name: pd.concat({key: table[name] for key, table in tables.items()}, axis=1, names=names)
             for name in (NET, GROSS, WEAR, ENERGY, EFC)}
    return Study(daily, next(iter(tables.values()))[["n_intervals"]] / 4.0, winner)


# ---------------------------------------------------------------------------
# Tablas
# ---------------------------------------------------------------------------
def ceiling_of(key: Key, name: str = CEILING) -> Key:
    """Techo de la misma barra y ``R_rep``. La previsión perfecta no depende del desfase."""
    return key[0], key[1], 0, name


def table_economics(study: Study, measured: Measured, sampler: Sampler) -> pd.DataFrame:
    """Retorno, riesgo, captura contra el techo de 15 min, volumen, margen y desgaste de cada corrida."""
    counts, hours, rows = sampler([HOLDOUT]), study.hours.to_numpy()[:, 0], []
    for key in study.daily[NET].columns:
        own, top = ({name: study.series(name, each) for name in study.daily} for each in (key, ceiling_of(key)))

        def quotient(name: str, numerator: np.ndarray, denominator: np.ndarray) -> Row:
            return columns(name, estimate(counts, np.column_stack([numerator, denominator]), ratio))

        rows.append({
            **dict(zip(("node", "rrep", "lag", "model"), key)), "n_dias": hours.size,
            **{name: value for label, each in measured[key].items()
               for name, value in replicated_columns(label, *each).items()},
            "max_drawdown_usd_mw": max_drawdown(own[NET]) / POWER,
            **quotient("captura_pct", 100.0 * own[NET], top[NET]),
            **quotient("energia_vs_techo_pct", 100.0 * own[ENERGY], top[ENERGY]),
            **(quotient("margen_usd_mwh", own[GROSS], own[ENERGY])
               if (counts @ own[ENERGY]).min() > MIN_ENERGY_MWH else {}),
            **quotient("desgaste_usd_mw_yr", ANNUAL * own[WEAR], hours),
            **quotient("efc_por_anio", ANNUAL * POWER * own[EFC], hours),
        })
    return pd.DataFrame(rows)


def table_telemetry(study: Study, measured: Measured) -> pd.DataFrame:
    """Lo que vale recibir el precio a tiempo: el mismo controlador sin desfase menos con desfase."""
    rows = []
    for node, rrep, model in product(NODES, RREPS, (*CONTROLLERS, REACTIVE_WEAR, REACTIVE)):
        for lag in LAGS[1:]:
            current, late = (node, rrep, 0, model), (node, rrep, lag, model)
            if study.has(current) and study.has(late):
                rows.append({"node": node, "rrep": rrep, "model": model, "lag": lag,
                             **difference(study, measured, current, late)})
    return pd.DataFrame(rows)


def table_evpi(study: Study, sampler: Sampler) -> pd.DataFrame:
    """Fracción del valor de la información perfecta que captura el control intradiario."""
    counts, rows = sampler([HOLDOUT]), []
    hours = study.hours.to_numpy()
    for node, rrep, lag in product(NODES, RREPS, LAGS):
        key = (node, rrep, lag, study.winner)
        base = study.series(NET, (node, rrep, 0, NEUTRAL))
        for name, scope in ((CEILING_1H, "EVPI a 1 h (Fase 4B.2)"), (CEILING, "EVPI a 15 min")):
            top = study.series(NET, ceiling_of(key, name))
            gain, whole = study.series(NET, key) - base, top - base
            rows.append({"node": node, "rrep": rrep, "lag": lag, "alcance": scope,
                         **columns("evpi_usd_mw_yr", annual_rate(whole[:, None], hours, counts), 0),
                         **columns("ganancia_usd_mw_yr", annual_rate(gain[:, None], hours, counts), 0),
                         **columns("cerrado_pct", estimate(counts, np.column_stack([100.0 * gain, whole]), ratio))})
    return pd.DataFrame(rows)


def comparisons(study: Study) -> List[Tuple[str, str, int, str, int]]:
    """Familia, ``A``, su desfase, ``B`` y su desfase, de cada contraste."""
    best, hourly = study.winner, study.winner + HOURLY
    cases = [("contra day-ahead", best, lag, ENSEMBLE, known) for lag, known in product(LAGS, OLD_LAGS)
             if known == lag or lag not in OLD_LAGS]
    cases += [("contra day-ahead", best, 0, rival, 0) for rival in (LEAR, SMA, AVERSE)]
    cases += [("contra tiempo real", best, lag, REACTIVE, lag) for lag in OLD_LAGS]
    cases += [("contra tiempo real", best, lag, REACTIVE_WEAR, lag) for lag in LAGS]
    cases += [("solo respetar R_rep", REACTIVE_WEAR, lag, REACTIVE, lag) for lag in OLD_LAGS]
    cases += [("solo respetar R_rep", REACTIVE_WEAR, 0, ENSEMBLE, 0)]
    cases += [("entre nowcasts", study.other, lag, best, lag) for lag in OLD_LAGS]
    cases += [("prima sub-horaria", best, 0, hourly, 0), ("prima sub-horaria", CEILING, 0, CEILING_1H, 0)]
    cases += [("piloto con riesgo", model, 0, best, 0) for model in pilots(study)]
    return cases


def pilots(study: Study) -> List[str]:
    """Corridas del piloto estocástico, de menor a mayor aversión."""
    names = study.daily[NET].columns.get_level_values("model").unique()
    return sorted(name for name in names if name.startswith(PILOT))


def table_tests(study: Study, measured: Measured) -> pd.DataFrame:
    """Diferencias pareadas de cada barra y ``R_rep``, y P.MONTT contra CRUCERO."""
    rows: List[Row] = []
    for node, rrep in product(NODES, RREPS):
        for family, a, lag_a, b, lag_b in comparisons(study):
            left, right = (node, rrep, lag_a, a), (node, rrep, lag_b, b)
            if study.has(left) and study.has(right):
                rows.append({"familia": family, "node": node, "rrep": rrep, "A": a, "desfase A": lag_a, "B": b,
                             "desfase B": lag_b, **difference(study, measured, left, right)})
    models = [ENSEMBLE, REACTIVE, REACTIVE_WEAR, study.winner, CEILING]
    for rrep, (model, lag) in product(RREPS, [*((model, 0) for model in models), (study.winner, LAGS[-1])]):
        left, right = ((node, rrep, lag, model) for node in NODES)
        rows.append({"familia": "P.MONTT contra CRUCERO", "node": "ambas", "rrep": rrep, "A": f"P.MONTT {model}",
                     "desfase A": lag, "B": f"CRUCERO {model}", "desfase B": lag,
                     **difference(study, measured, left, right)})
    table = pd.DataFrame(rows)
    table["p_holm"] = table.groupby(["familia", "rrep"])["p_hac14"].transform(
        lambda values: holm(values.fillna(1.0).astype(np.float64)))
    return table


def per_risk(net: Any, risk: Any) -> np.ndarray:
    """Neto medio diario por dólar de riesgo, desde el neto anual; infinito, con el signo del neto, si no hay riesgo."""
    daily, risk = np.asarray(net) * 24.0 / HOURS_PER_YEAR, np.asarray(risk)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(risk > 0.0, daily / risk, np.copysign(np.inf, daily))


def table_risk_return(study: Study, measured: Measured) -> pd.DataFrame:
    """Neto por dólar de riesgo en cada barra, y P.MONTT menos CRUCERO con las mismas réplicas."""
    rows = []
    cases = ((ENSEMBLE, 0), (REACTIVE_WEAR, 0), (study.winner, 0), (study.winner, LAGS[-1]))
    for rrep, (model, lag), (name, risk, sign) in product(RREPS, cases, RISKS):
        row: Row = {"rrep": rrep, "model": model, "lag": lag, "medida": name}
        cells = [measured[node, rrep, lag, model] for node in NODES]
        (one, two), (ones, twos) = ([per_risk(cell["neto_usd_mw_yr"][part], sign * np.asarray(cell[risk][part]))
                                     for cell in cells] for part in (0, 1))
        with np.errstate(invalid="ignore"):  # infinito menos infinito: diferencia no definida
            for label, value, replicas in (("pmontt", one, ones), ("crucero", two, twos),
                                           ("pmontt_menos_crucero", one - two, ones - twos)):
                row.update(replicated_columns(label, float(value), replicas))
        rows.append(row)
    return pd.DataFrame(rows)


def table_calendar(study: Study, sampler: Sampler) -> pd.DataFrame:
    """Neto por año y trimestre sin desfase, y diferencia entre barras."""
    rows = []
    models = (SMA, ENSEMBLE, REACTIVE, REACTIVE_WEAR, study.winner, CEILING)
    for kind, name, spans in calendar_periods(*HOLDOUT):
        if kind == "estación":
            continue
        counts, hours = sampler(spans), take(study.hours, spans)
        for rrep, model in product(RREPS, models):
            usd = take(study.daily[NET][[(node, rrep, 0, model) for node in NODES]], spans)
            rival = take(study.daily[NET][[(node, rrep, 0, ENSEMBLE) for node in NODES]], spans)
            level, gain = annual_rate(usd, hours, counts), annual_rate(usd - rival, hours, counts)
            gap = annual_rate(usd[:, [0]] - usd[:, [1]], hours, counts)
            for number, node in enumerate(NODES):
                rows.append({"tipo": kind, "periodo": name, "n_dias": len(usd), "rrep": rrep, "model": model,
                             "node": node, **columns("neto_usd_mw_yr", level, number),
                             **columns("menos_ensemble", gain, number), **columns("pmontt_menos_crucero", gap, 0),
                             "dias_negativos_pct": 100.0 * float((usd[:, number] < -1e-6).mean())})
    return pd.DataFrame(rows)


def table_nowcasts(cells: Dict[Tuple[str, int], NowcastCell], sampler: Sampler) -> pd.DataFrame:
    """Error absoluto medio de cada pronóstico intradiario en el holdout, según cuántos cuartos adelante mira."""
    counts, rows = sampler([HOLDOUT]), []
    for (node, lag), cell in cells.items():
        days = (HOLDOUT[1] - HOLDOUT[0]).days + 1
        first = cell.base.starts.size - 1 - days
        positions = np.arange(cell.base.starts[first], cell.base.starts[-1])
        day = cell.base.day[positions] - first
        for horizon in SCORED:
            inside = positions + horizon - 1 < cell.prices.size
            kept, actual = positions[inside], cell.prices[positions[inside] + horizon - 1]
            path = cell.base.ahead(kept, horizon)
            none = np.zeros((cell.prices.size, len(HORIZONS)))
            for model, corrections in {ENSEMBLE: none, **cell.corrections}.items():
                error = np.abs(np.maximum(path + corrections[kept, HORIZONS.index(horizon)], 0.0) - actual)
                daily = np.bincount(day[inside], error, days) / np.bincount(day[inside], minlength=days)
                rows.append({"node": node, "lag": lag, "model": model, "cuartos": horizon,
                             **columns("mae_usd_mwh", mean_of_days(daily[:, None], counts), 0)})
    return pd.DataFrame(rows)


LADDER: Final[Tuple[str, ...]] = (SMA, LEAR, ENSEMBLE, AVERSE, REACTIVE, REACTIVE_WEAR)


def table_ladder(economics: pd.DataFrame, winner: str) -> pd.DataFrame:
    """Escalera de valor del repositorio sin desfase, del baseline al techo."""
    order = [*LADDER, winner + HOURLY, winner, CEILING_1H, CEILING]
    data = economics[(economics["lag"] == 0) & economics["model"].isin(order)]
    data = data.assign(escalon=data["model"].map(order.index)).sort_values(["rrep", "node", "escalon"], kind="stable")
    measures = ("neto_usd_mw_yr", "captura_pct", "cvar90_usd_mw_dia", "dias_negativos_pct")
    return data[["node", "rrep", "escalon", "model",
                 *(f"{name}{end}" for name in measures for end in ("", "_lo95", "_hi95"))]]


def report_tables(
    study: Study, cells: Dict[Tuple[str, int], NowcastCell], sampler: Sampler
) -> Dict[str, pd.DataFrame]:
    """Nombre de archivo -> tabla."""
    measured = measure_runs(study, sampler)  # type: ignore[arg-type]
    economics = table_economics(study, measured, sampler)
    return {
        "i1_economia": economics,
        "i2_valor_telemetria": table_telemetry(study, measured),
        "i3_cierre_evpi": table_evpi(study, sampler),
        "i4_tests_pareados": table_tests(study, measured),
        "i5_calendario": table_calendar(study, sampler),
        "i6_error_nowcast": table_nowcasts(cells, sampler),
        "i7_escalera": table_ladder(economics, study.winner),
        "i8_riesgo_retorno": table_risk_return(study, measured),
    }


# ---------------------------------------------------------------------------
# Consola
# ---------------------------------------------------------------------------
def _whole(values: pd.Series, scale: float = 1.0, digits: int = 0) -> List[str]:
    """Cifras sin intervalo; un guion donde no están definidas."""
    return ["—" if pd.isna(value) else f"{value * scale:.{digits}f}" for value in values]


def _cell(table: pd.DataFrame) -> Dict[str, Any]:
    return {"barra": table["node"].map(short), "R_rep": (table["rrep"] / 1e3).map("{:.0f}k".format)}


def print_report(tables: Dict[str, pd.DataFrame], winner: str) -> None:
    """Tablas del holdout. Todo va con IC de 95 % entre corchetes; mil = miles de USD/MW-año."""
    data = tables["i7_escalera"]
    for rrep, node in product(RREPS, NODES):
        part = pick(data, rrep=rrep, node=node)
        show(f"ESCALERA DE VALOR, {short(node)}, {rrep / 1e3:.0f}k, sin desfase", pd.DataFrame({
            "modelo": part["model"], "neto, mil": intervals(part, "neto_usd_mw_yr", 1e-3),
            "captura del techo 15 min, %": intervals(part, "captura_pct", 1.0, 0),
            "CVaR90, USD/MW-día": intervals(part, "cvar90_usd_mw_dia", 1.0, 0),
            "días < 0, %": intervals(part, "dias_negativos_pct", 1.0, 0)}))
    data = tables["i1_economia"]
    order = [winner, *(name for name in CONTROLLERS if name != winner), REACTIVE_WEAR, REACTIVE, ENSEMBLE]
    for rrep, node in product(RREPS, NODES):
        part = pick(data, rrep=rrep, node=node)
        part = part[part["model"].isin(order)]
        part = part.assign(place=part["model"].map(order.index)).sort_values(["place", "lag"], kind="stable")
        show(f"CURVA DE LATENCIA, {short(node)}, {rrep / 1e3:.0f}k", pd.DataFrame({
            "modelo": part["model"], "desfase": part["lag"].map("{} h".format),
            "neto, mil": intervals(part, "neto_usd_mw_yr", 1e-3), "captura, %": intervals(part, "captura_pct", 1.0, 0),
            "CVaR90": intervals(part, "cvar90_usd_mw_dia", 1.0, 0),
            "días < 0, %": _whole(part["dias_negativos_pct"]), "margen, USD/MWh": _whole(part["margen_usd_mwh"]),
            "energía, % techo": _whole(part["energia_vs_techo_pct"]), "EFC/año": _whole(part["efc_por_anio"]),
            "desgaste, mil": _whole(part["desgaste_usd_mw_yr"], 1e-3, 1)}))
    part = tables["i2_valor_telemetria"]
    show("VALOR DE LA TELEMETRÍA: neto sin desfase menos con desfase", pd.DataFrame({
        **_cell(part), "modelo": part["model"], "contra": part["lag"].map("{} h".format),
        "USD/MW-año": intervals(part, "dif_neto_usd_mw_yr", 1.0, 0), "p HAC 14": part["p_hac14"].map(p_text),
        "CVaR90": intervals(part, "dif_cvar90_usd_mw_dia", 1.0, 0)}))
    part = tables["i3_cierre_evpi"]
    show(f"CIERRE DEL EVPI con {winner}", pd.DataFrame({
        **_cell(part), "desfase": part["lag"].map("{} h".format), "alcance": part["alcance"],
        "EVPI, mil": intervals(part, "evpi_usd_mw_yr", 1e-3),
        "ganancia, mil": intervals(part, "ganancia_usd_mw_yr", 1e-3),
        "cerrado, %": intervals(part, "cerrado_pct", 1.0, 0)}))
    data = tables["i4_tests_pareados"]
    for family in data["familia"].unique():
        part = pick(data, familia=family)
        show(f"TESTS PAREADOS, {family}: A - B", pd.DataFrame({
            "barra": part["node"].map(short), "R_rep": (part["rrep"] / 1e3).map("{:.0f}k".format),
            "A": part["A"], "desf. A": part["desfase A"], "B": part["B"], "desf. B": part["desfase B"],
            "neto, mil": intervals(part, "dif_neto_usd_mw_yr", 1e-3), "p HAC 14": part["p_hac14"].map(p_text),
            "p Holm": part["p_holm"].map(p_text), "CVaR90": intervals(part, "dif_cvar90_usd_mw_dia", 1.0, 0)}))
    part = tables["i8_riesgo_retorno"]
    show("RIESGO-RETORNO: neto medio diario por dólar de riesgo", pd.DataFrame({
        "R_rep": (part["rrep"] / 1e3).map("{:.0f}k".format), "modelo": part["model"],
        "desfase": part["lag"].map("{} h".format), "medida": part["medida"],
        "P.MONTT": intervals(part, "pmontt", 1.0, 2), "CRUCERO": intervals(part, "crucero", 1.0, 2),
        "P.MONTT - CRUCERO": intervals(part, "pmontt_menos_crucero", 1.0, 2)}))
    data = pick(tables["i5_calendario"], rrep=BASE_RREP)
    for node in NODES:
        table: Dict[str, Any] = {"período": data["periodo"].unique()}
        for model in (ENSEMBLE, REACTIVE, winner, CEILING):
            part = pick(data, node=node, model=model)
            table[model] = [f"{value / 1e3:.1f} ({share:.0f} %)"
                            for value, share in zip(part["neto_usd_mw_yr"], part["dias_negativos_pct"])]
        table[f"{winner} - ensemble"] = intervals(pick(data, node=node, model=winner), "menos_ensemble", 1e-3)
        show(f"POR PERÍODO, {short(node)}, 100k sin desfase: neto en mil (y % de días negativos)", pd.DataFrame(table))
    part = pick(data, node=NODES[0])
    show("P.MONTT - CRUCERO POR PERÍODO, 100k sin desfase, mil", pd.DataFrame({
        "período": data["periodo"].unique(), **{model: intervals(pick(part, model=model), "pmontt_menos_crucero", 1e-3)
                                                for model in (ENSEMBLE, winner, CEILING)}}))
    part = tables["i6_error_nowcast"]
    wide = part.assign(texto=intervals(part, "mae_usd_mwh")).pivot_table(
        index=["node", "lag", "model"], columns="cuartos", values="texto", aggfunc="first", sort=False).reset_index()
    show("ERROR ABSOLUTO MEDIO DEL NOWCAST, USD/MWh, según cuántos cuartos adelante mira", pd.DataFrame({
        "barra": wide["node"].map(short), "desfase": wide["lag"].map("{} h".format), "modelo": wide["model"],
        **{f"{horizon}": wide[horizon] for horizon in SCORED}}))
