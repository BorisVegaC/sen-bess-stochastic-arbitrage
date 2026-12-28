"""Figuras de la Fase 4B.2, dibujadas solo a partir de sus tablas y con el estilo de las fases anteriores.

Cada barra conserva su color. Las barras de error y las bandas son el IC de 95 % de las tablas; un marcador hueco
indica que ese intervalo incluye el cero.
"""

from __future__ import annotations

from functools import partial
from itertools import product
from typing import Callable, Dict, Final, List, NamedTuple, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from phase4a_figures import (
    ACCENT,
    COLOR,
    CONTEXT,
    FAINT,
    HOLLOW,
    INK,
    MUTED,
    NODES,
    OVER_GRID,
    PMONTT,
    RATE,
    WIDTH,
    dots,
    node_legend,
    number,
    pick,
    plain_ticks,
    short,
    zero_line,
)
from phase4b1_figures import LABELS, Tables, draw, horizontal, lags_of, quarter_ticks

Chosen = Dict[Tuple[str, int], float]  # (barra, desfase) -> lambda de referencia
GENERATOR_LABELS: Final[Dict[str, str]] = {"resid_boot": "errores pasados", "lgbm_q_schaake": "cuantiles + Schaake",
                                           "mezcla": "mezcla 50/50"}
POINT: Final[Tuple[str, ...]] = ("sma_7d", "lear", "lgbm", "ensemble", "reactive_lag1")
CVAR_TEXT: Final[str] = "CVaR 90 % de la utilidad diaria, USD/MW-día"

__all__ = ["Label", "draw", "figures", "name_points"]


def _weight(model: str) -> float:
    return float(model.removeprefix("estoc_"))


def _swept(table: pd.DataFrame) -> pd.DataFrame:
    """Filas del barrido principal, ordenadas por aversión al riesgo."""
    rows = table[table["model"].str.fullmatch(r"estoc_\d\.\d")]
    return rows.assign(weight=rows["model"].map(_weight)).sort_values("weight")


class Label(NamedTuple):
    """Rótulo de un punto, en coordenadas de los datos."""

    x: float
    y: float
    text: str
    color: str


def name_points(figure: Figure, ax: Axes, labels: Sequence[Label], curves: Sequence[np.ndarray]) -> None:
    """Pone cada rótulo en la posición más libre alrededor de su punto.

    Args:
        figure: Figura ya dibujada, para conocer el tamaño de los textos.
        ax: Panel.
        labels: Rótulos, del más al menos importante: los primeros eligen lugar antes.
        curves: Trazos ``(puntos, 2)`` que ningún rótulo debería tapar.
    """
    renderer = figure.canvas.get_renderer()  # type: ignore[attr-defined]
    dense = [np.column_stack([np.interp(np.linspace(0, len(curve) - 1, 60 * len(curve)), np.arange(len(curve)), axis)
                              for axis in curve.T]) for curve in curves]
    points = ax.transData.transform([*([label.x, label.y] for label in labels), *np.vstack(curves)])
    busy = np.vstack([ax.transData.transform(np.vstack(dense)), np.repeat(points, 150, axis=0)])
    frame, taken = ax.get_window_extent(renderer), []
    around = [(0, 1), (0, -1), (1, 0), (-1, 0), (0.7, 0.8), (-0.7, 0.8), (0.7, -0.8), (-0.7, -0.8)]
    for own, label in enumerate(labels):
        others = np.hypot(*(points - points[own]).T) > 1.0
        best = None
        for reach, (right, up) in product((9.0, 15.0, 22.0), around):
            note = ax.annotate(label.text, (label.x, label.y), xytext=(right * reach, up * reach), va="center",
                               ha="center" if right == 0 else "left" if right > 0 else "right", fontsize=7.0,
                               textcoords="offset points", color=label.color)
            box = note.get_window_extent(renderer).padded(1.5)
            covered = ((busy[:, 0] > box.x0) & (busy[:, 0] < box.x1) & (busy[:, 1] > box.y0) & (busy[:, 1] < box.y1))
            outside = box.x0 < frame.x0 or box.x1 > frame.x1 or box.y0 < frame.y0 or box.y1 > frame.y1
            gaps = np.hypot(*(np.maximum(np.maximum(low - points[:, axis], points[:, axis] - high), 0.0)
                              for axis, (low, high) in enumerate(((box.x0, box.x1), (box.y0, box.y1)))))
            confusing = (gaps[others] < gaps[own] + 2.0).sum()  # más cerca de otro punto que del propio
            cost = (covered.sum() + 500.0 * sum(box.overlaps(other) for other in taken) + 200.0 * outside
                    + 60.0 * confusing + reach)
            if best is None or cost < best[0]:
                if best is not None:
                    best[1].remove()
                best = (cost, note, box)
            else:
                note.remove()
        assert best is not None
        best[1].set_in_layout(False)
        taken.append(best[2])


def _grid(nodes: Sequence[str], lags: Sequence[int], height: float, **shared: object) -> Tuple[Figure, np.ndarray]:
    figure, axes = plt.subplots(len(nodes), len(lags), figsize=(WIDTH, height), squeeze=False, **shared)  # type: ignore
    for (row, node), (column, lag) in product(enumerate(nodes), enumerate(lags)):
        axes[row, column].set_title(f"{short(node)}, " + ("sin desfase" if lag == 0 else f"{lag} h de desfase"))
    return figure, axes


# ---------------------------------------------------------------------------
# Escenarios
# ---------------------------------------------------------------------------
def coverage_by_hour(tables: Tables, generator: str) -> Figure:
    """Cobertura de los intervalos de 50, 80 y 90 % por hora local, en el holdout."""
    table = pick(tables["p2_cobertura_por_hora"], muestra="holdout", generador=generator)
    figure, axes = _grid(NODES, lags_of(table), 4.4, sharex=True, sharey=True)
    for (row, node), (column, lag) in product(enumerate(NODES), enumerate(lags_of(table))):
        ax: Axes = axes[row, column]
        for nominal in (50.0, 80.0, 90.0):
            data = pick(table, node=node, lag=lag, nominal_pct=nominal)
            ax.axhline(nominal, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
            ax.fill_between(data["hora"], data["cobertura_pct_lo95"], data["cobertura_pct_hi95"], color=COLOR[node],
                            alpha=0.14, linewidth=0.0)
            ax.plot(data["hora"], data["cobertura_pct"], color=COLOR[node])
            ax.annotate(f"{nominal:.0f} %", (23, data["cobertura_pct"].iloc[-1]), xytext=(5, 0),
                        textcoords="offset points", va="center", annotation_clip=False)
        ax.set_xticks(range(0, 24, 6), [f"{hour:02d} h" for hour in range(0, 24, 6)])
        ax.set_xlim(0, 23)
        ax.set_ylim(0, 100)
        plain_ticks(ax.yaxis)
    for ax in axes[:, 0]:
        ax.set_ylabel("días con el precio dentro, %")
    handles = [Line2D([], [], color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)), label="cobertura nominal")]
    figure.legend(handles=handles, loc="outside upper left", borderaxespad=0.2)
    return figure


def pit_histogram(tables: Tables, generator: str) -> Figure:
    """Histograma del PIT en el holdout; plano si los escenarios están calibrados."""
    table = pick(tables["p4_pit"], muestra="holdout", generador=generator)
    figure, axes = _grid(NODES, lags_of(table), 4.0, sharex=True, sharey=True)
    for (row, node), (column, lag) in product(enumerate(NODES), enumerate(lags_of(table))):
        ax: Axes = axes[row, column]
        data = pick(table, node=node, lag=lag)
        value, low, high = (data[f"frecuencia_pct{end}"].to_numpy() for end in ("", "_lo95", "_hi95"))
        ax.bar(data["decil"], value, width=0.86, color=COLOR[node], alpha=0.55)
        ax.vlines(data["decil"], low, high, color=INK, linewidth=1.0)
        ax.axhline(10.0, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.set_xticks([0.5, 5.5, 10.5], ["0", "0,5", "1"])
        plain_ticks(ax.yaxis)
    for ax in axes[:, 0]:
        ax.set_ylabel("horas, %")
    for ax in axes[-1]:
        ax.set_xlabel("posición del precio entre los escenarios (PIT)")
    handles = [Line2D([], [], color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)), label="calibración perfecta")]
    figure.legend(handles=handles, loc="outside upper left", borderaxespad=0.2)
    return figure


def crps_by_generator(tables: Tables) -> Figure:
    """CRPS de cada generador y MAE del pronóstico puntual, en ambas muestras."""
    table = tables["p1_calibracion"]
    generators, lags = list(GENERATOR_LABELS), lags_of(table)
    cases = list(product(lags, generators))
    place = np.arange(len(cases)) + 0.5 * (np.arange(len(cases)) // len(generators))
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), sharey=True, sharex=True)
    for ax, (sample, title) in zip(axes, (("validación", "validación (121 días)"), ("holdout", "holdout (517 días)"))):
        for node, shift in zip(NODES, (-0.15, 0.15)):
            data = pd.concat([pick(table, muestra=sample, node=node, lag=lag, generador=name) for lag, name in cases])
            dots(ax, place + shift, data, "crps", COLOR[node], horizontal=True)
        horizontal(ax, [f"{GENERATOR_LABELS[name]}, {lag} h" for lag, name in cases], place)
        ax.set_title(title)
        ax.set_xlabel("CRPS, USD/MWh")
    node_legend(figure)
    return figure


# ---------------------------------------------------------------------------
# Riesgo y retorno
# ---------------------------------------------------------------------------
def frontier(tables: Tables, chosen: Chosen, rrep: float, risk: Tuple[str, str]) -> Figure:
    """Neto contra una medida de riesgo realizada: barrido de la aversión y modelos puntuales en el mismo plano.

    Args:
        tables: Tablas del informe.
        chosen: Aversión elegida en cada celda.
        rrep: Costo de reemplazo.
        risk: Columna de la medida de riesgo y su rótulo.
    """
    (measure, text), table = risk, pick(tables["e1_economia"], rrep=rrep)
    figure, axes = _grid(NODES, lags_of(table), 5.4)
    panels = []
    for (row, node), (column, lag) in product(enumerate(NODES), enumerate(lags_of(table))):
        ax: Axes = axes[row, column]
        cell = pick(table, node=node, lag=lag)
        curve = _swept(cell)[[measure, "neto_usd_mw_yr", "weight"]].to_numpy() * (1.0, 1e-3, 1.0)
        ax.plot(*curve[:, :2].T, "-o", color=COLOR[node], markersize=4.5, markeredgecolor="white", markeredgewidth=0.6)
        labels = []
        for x, y, weight in curve:
            if weight == chosen[node, lag]:
                ax.plot(x, y, "o", markersize=9.0, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.1)
                labels.insert(0, Label(x, y, f"λ={number(weight, 1)}", INK))
            elif weight in (0.0, 0.2, 0.4, 1.0):
                labels.append(Label(x, y, f"λ={number(weight, 1)}", MUTED))
        for model in POINT:
            data, color = pick(cell, model=model), INK if model == "ensemble" else CONTEXT
            x, y = data[measure].iloc[0], data["neto_usd_mw_yr"].iloc[0] * 1e-3
            ax.plot(x, y, "s", markersize=4.5, color=color, markeredgecolor="white", markeredgewidth=0.6)
            if model == "ensemble":
                labels.insert(0, Label(x, y, model, INK))
            else:
                labels.append(Label(x, y, LABELS.get(model, model), MUTED))
        ax.margins(0.13)
        if ax.get_ylim()[0] < 0.0:
            zero_line(ax)
        ax.grid(axis="x")
        plain_ticks(ax.xaxis)
        plain_ticks(ax.yaxis)
        panels.append((ax, labels, [curve[:, :2]]))
    for ax in axes[:, 0]:
        ax.set_ylabel(f"neto, {RATE}")
    for ax in axes[-1]:
        ax.set_xlabel(text)
    handles = [Line2D([], [], color=MUTED, marker="o", markersize=4.5, label="estocástico, según λ"),
               Line2D([], [], linestyle="", marker="o", markersize=9.0, markerfacecolor="none", markeredgecolor=INK,
                      label="λ elegido antes del holdout"),
               Line2D([], [], linestyle="", marker="s", markersize=4.5, color=CONTEXT, label="modelos puntuales")]
    figure.legend(handles=handles, loc="outside upper left", ncols=3, borderaxespad=0.2)
    figure.draw_without_rendering()
    for ax, labels, curves in panels:
        name_points(figure, ax, labels, curves)
    return figure


def price_of_risk(tables: Tables) -> Figure:
    """Cambio del neto y del CVaR al subir la aversión, contra aversión cero."""
    table = pick(tables["e2_valor_y_riesgo"], medida="VSS_cvar", rrep=100_000.0)
    lags = lags_of(table)
    figure, axes = plt.subplots(2, len(lags), figsize=(WIDTH, 4.2), sharex=True, sharey="row", squeeze=False)
    panels = (("dif_neto_usd_mw_yr", 1e-3, f"neto,\n{RATE}"), ("dif_cvar90_usd_mw_dia", 1.0, "CVaR 90 %,\nUSD/MW-día"))
    for (row, (name, scale, text)), (column, lag) in product(enumerate(panels), enumerate(lags)):
        ax: Axes = axes[row, column]
        for node, shift in zip(NODES, (-0.13, 0.13)):
            data = pick(table, node=node, lag=lag).sort_values("lambda")
            dots(ax, np.arange(len(data)) + shift, data, name, COLOR[node], scale)
        zero_line(ax)
        ax.set_xticks(range(len(data)), [number(weight, 1) for weight in data["lambda"]])
        plain_ticks(ax.yaxis)
        if row == 0:
            ax.set_title("sin desfase" if lag == 0 else f"{lag} h de desfase")
        if column == 0:
            ax.set_ylabel(f"cambio en {text}")
    for ax in axes[-1]:
        ax.set_xlabel("aversión al riesgo, λ")
    node_legend(figure, [HOLLOW])
    return figure


def volume_and_regret(tables: Tables) -> Figure:
    """P.MONTT: energía movida contra el techo y descomposición del regret, según la aversión."""
    table = pick(tables["e1_economia"], node=PMONTT, rrep=100_000.0, lag=0)
    swept = _swept(table)
    names = ["sma_7d", "ensemble", *swept["model"]]
    data = pd.concat([pick(table, model=name) for name in names], ignore_index=True)
    texts = [f"λ = {number(_weight(name), 1)}" if name.startswith("estoc") else LABELS[name] for name in names]
    place = np.arange(len(names)) + 0.5 * (np.arange(len(names)) >= 2)
    figure, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 3.5), sharey=True, width_ratios=(0.42, 0.58))
    dots(left, place, data, "energia_vs_techo_pct", COLOR[PMONTT], horizontal=True)
    horizontal(left, texts, place)
    left.set_xlim(0, 105)
    left.set_xlabel("energía descargada, % del techo")
    start = np.zeros(len(data))
    for part, color, text in (("timing", ACCENT, "peor margen (timing)"), ("energia", CONTEXT, "menos energía"),
                              ("desgaste", FAINT, "desgaste (negativo: menos)")):
        size = data[f"regret_{part}_usd_mw_yr"].to_numpy() * 1e-3
        right.barh(place, size, left=np.where(size >= 0.0, start, 0.0), height=0.62, color=color, label=text,
                   edgecolor="white", linewidth=1.0)
        start += np.maximum(size, 0.0)
    for spot, end, value in zip(place, start, data["regret_total_usd_mw_yr"] * 1e-3):
        right.annotate(number(value), (end, spot), xytext=(5, 0), textcoords="offset points", va="center",
                       bbox=OVER_GRID)
    zero_line(right, horizontal=False)
    horizontal(right, texts, place)
    right.set_xlim(right=start.max() * 1.12)
    right.set_xlabel(f"regret contra el techo y su total, {RATE}")
    right.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=3, handlelength=1.0, columnspacing=1.0,
                 fontsize=7.0, borderaxespad=0.2)
    left.set_title("P.MONTT, sin desfase, 100k")
    return figure


def volume_or_order(tables: Tables, generator: str) -> Figure:
    """P.MONTT: deformar el determinístico o usar escenarios, a igual volumen (arriba) y a igual riesgo (abajo)."""
    ablation, economics = tables["e5_ablacion"], pick(tables["e1_economia"], node=PMONTT, rrep=100_000.0)
    lags, other = lags_of(ablation), "resid_boot" if generator != "resid_boot" else "lgbm_q_schaake"
    figure, axes = plt.subplots(2, len(lags), figsize=(WIDTH, 5.4), sharey=True, squeeze=False)
    panels = []
    texts = (("energia_vs_techo_pct", "energía descargada, % del techo"), ("cvar90_usd_mw_dia", CVAR_TEXT))
    for (row, (measure, text)), (column, lag) in product(enumerate(texts), enumerate(lags)):
        ax: Axes = axes[row, column]
        cell = pick(economics, lag=lag)
        scaled = pick(ablation, lag=lag, ablacion="diferencial").sort_values("valor").assign(
            weight=lambda data: data["valor"])
        second = cell[cell["model"].str.endswith(f"_{other}")]
        second = second.assign(weight=second["model"].str.removesuffix(f"_{other}").map(_weight)).sort_values("weight")
        labels, curves = [], [np.array([[-1e3, 0.0], [1e3, 0.0]])]  # los rótulos tampoco deben tapar el cero
        for data, color, mark, named in (
            (scaled, CONTEXT, "×", (0.5, 1.0, 1.5, 2.0, 3.0)),
            (_swept(cell), COLOR[PMONTT], "λ=", (0.0, 0.2, 0.4, 1.0)), (second, ACCENT, "", ()),
        ):
            curve = data[[measure, "neto_usd_mw_yr", "weight"]].to_numpy() * (1.0, 1e-3, 1.0)
            ax.plot(*curve[:, :2].T, "-o", color=color, markersize=4.5, markeredgecolor="white", markeredgewidth=0.6)
            labels += [Label(x, y, mark + number(value, 1), MUTED) for x, y, value in curve if value in named]
            curves.append(curve[:, :2])
        reference = pick(cell, model="sma_7d")
        x, y = reference[measure].iloc[0], reference["neto_usd_mw_yr"].iloc[0] * 1e-3
        ax.plot(x, y, "s", markersize=4.5, color=INK, markeredgecolor="white", markeredgewidth=0.6)
        labels.append(Label(x, y, "sma_7d", INK))
        zero_line(ax)
        if row == 0:
            ax.set_title("P.MONTT, " + ("sin desfase" if lag == 0 else f"{lag} h de desfase"))
        ax.set_xlabel(text)
        ax.margins(0.1)
        ax.grid(axis="x")
        plain_ticks(ax.xaxis)
        plain_ticks(ax.yaxis)
        panels.append((ax, labels, curves))
    for ax in axes[:, 0]:
        ax.set_ylabel(f"neto, {RATE}")
    names = ((CONTEXT, "ensemble, diferenciales ×k"), (COLOR[PMONTT], f"estocástico ({GENERATOR_LABELS[generator]})"),
             (ACCENT, f"sensibilidad: {GENERATOR_LABELS[other]}, λ = 0 y elegido"))
    handles = [Line2D([], [], color=color, marker="o", markersize=4.5, label=text) for color, text in names]
    figure.legend(handles=handles, loc="outside upper left", ncols=3, borderaxespad=0.2)
    figure.draw_without_rendering()
    for ax, labels, curves in panels:
        name_points(figure, ax, labels, curves)
    return figure


def by_quarter(tables: Tables, chosen: Chosen) -> Figure:
    """Neto por trimestre del ensemble, de la media de los escenarios y de la aversión elegida."""
    table = pick(tables["e4_calendario"], tipo="trimestre", rrep=100_000.0, lag=0)
    figure, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.4), sharex=True)
    for ax, node in zip(axes, NODES):
        weight = chosen[node, 0]
        series: List[Tuple[str, str, str]] = [("ensemble", CONTEXT, "ensemble"), ("estoc_0.0", ACCENT, "λ = 0")]
        if weight > 0.0:
            series.append((f"estoc_{weight:.1f}", COLOR[node], f"λ = {number(weight, 1)} (elegido)"))
        for (model, color, _), shift in zip(series, np.linspace(-0.2, 0.2, len(series))):
            data = pick(table, node=node, model=model)
            dots(ax, np.arange(len(data)) + shift, data, "neto_usd_mw_yr", color, 1e-3)
        zero_line(ax)
        ax.set_title(short(node))
        ax.set_ylabel(f"neto, {RATE}")
        plain_ticks(ax.yaxis)
        handles = [Line2D([], [], linestyle="", marker="o", markersize=5.5, color=color, label=text)
                   for _, color, text in series]
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=3, borderaxespad=0.0)
    quarter_ticks(axes[1], data["periodo"].tolist())
    return figure


def figures(
    generator: str, chosen: Chosen, rreps: Sequence[float]
) -> Tuple[Tuple[str, Callable[[Tables], Figure]], ...]:
    """Nombre de archivo y función de cada figura.

    Args:
        generator: Generador elegido antes del holdout.
        chosen: Aversión al riesgo elegida en cada celda.
        rreps: Costos de reemplazo del informe; la frontera se dibuja para cada uno.
    """
    cvar, losses = ("cvar90_usd_mw_dia", CVAR_TEXT), ("dias_negativos_pct", "días con pérdida, %")
    return (
        ("fig1_cobertura_por_hora", partial(coverage_by_hour, generator=generator)),
        ("fig2_pit", partial(pit_histogram, generator=generator)),
        ("fig3_crps", crps_by_generator),
        *((f"fig4_frontera_cvar_{rrep / 1e3:.0f}k", partial(frontier, chosen=chosen, rrep=rrep, risk=cvar))
          for rrep in rreps),
        *((f"fig5_frontera_dias_negativos_{rrep / 1e3:.0f}k", partial(frontier, chosen=chosen, rrep=rrep, risk=losses))
          for rrep in rreps),
        ("fig6_vss_cvar", price_of_risk),
        ("fig7_pmontt_energia_y_regret", volume_and_regret),
        ("fig8_pmontt_volumen_y_riesgo", partial(volume_or_order, generator=generator)),
        ("fig9_neto_por_trimestre", partial(by_quarter, chosen=chosen)),
    )
