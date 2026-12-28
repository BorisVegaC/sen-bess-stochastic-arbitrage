"""Figuras de la Fase 4B.3, dibujadas solo a partir de sus tablas y con el estilo de las fases anteriores.

Cada barra conserva su color. Las barras de error y las bandas son el IC de 95 % de las tablas; un marcador hueco
indica que ese intervalo incluye el cero.
"""

from __future__ import annotations

from functools import partial
from itertools import product
from typing import Callable, Dict, Final, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from phase4a_figures import (
    COLOR,
    CONTEXT,
    FAINT,
    HOLLOW,
    INK,
    MUTED,
    NODES,
    OVER_GRID,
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
from phase4b1_figures import Tables, draw, horizontal, quarter_ticks
from phase4b2_figures import CVAR_TEXT, Label, name_points

LAG_TEXT: Final[Dict[int, str]] = {0: "0 h", 1: "1 h", 6: "6 h", 24: "24 h"}
NAMES: Final[Dict[str, str]] = {
    "sma_7d": "sma_7d", "lear": "LEAR", "ensemble": "Ensemble day-ahead", "estoc_cvar": "Estocástico con CVaR",
    "reactive_lag1": "reactive_lag1", "reactive_rrep": "reactive_rrep", "mpc_ar_da": "MPC, corrección lineal",
    "mpc_lgbm_now": "MPC, LightGBM", "techo_1h": "Techo decidiendo a 1 h", "techo_15min": "Techo a 15 min",
}

__all__ = ["draw", "figures"]


def name_of(model: str) -> str:
    """Nombre legible de un modelo."""
    base = model.removesuffix("_1h") if model.startswith("mpc") else model
    return NAMES.get(base, base) + (", cada hora" if base != model else "")


def latency(tables: Tables, winner: str, rreps: Sequence[float]) -> Figure:
    """Neto y CVaR según el desfase con que se publica el precio: el MPC, el reactivo y el day-ahead."""
    table = tables["i1_economia"]
    cells = list(product(NODES, rreps))
    figure, axes = plt.subplots(2, len(cells), figsize=(WIDTH, 4.3), sharex=True, sharey="row", squeeze=False)
    panels = (("neto_usd_mw_yr", 1e-3, f"neto, {RATE}"), ("cvar90_usd_mw_dia", 1.0, "CVaR 90 %, USD/MW-día"))
    for (row, (name, scale, text)), (column, (node, rrep)) in product(enumerate(panels), enumerate(cells)):
        ax: Axes = axes[row, column]
        for model, color in (("reactive_rrep", CONTEXT), (winner, COLOR[node])):
            data = pick(table, node=node, rrep=rrep, model=model).sort_values("lag")
            place = [list(LAG_TEXT).index(lag) for lag in data["lag"]]
            ax.fill_between(place, data[f"{name}_lo95"] * scale, data[f"{name}_hi95"] * scale, color=color, alpha=0.15,
                            linewidth=0.0)
            ax.plot(place, data[name] * scale, "-o", color=color, markersize=4.5, markeredgecolor="white",
                    markeredgewidth=0.6)
        known = pick(table, node=node, rrep=rrep, model="ensemble").sort_values("lag")
        for lag, *values in known[["lag", name, f"{name}_lo95", f"{name}_hi95"]].itertuples(index=False):
            place, (middle, low, high) = list(LAG_TEXT).index(lag), (value * scale for value in values)
            ax.plot((place, place), (low, high), color=INK, linewidth=1.0, zorder=4)
            ax.plot(place, middle, "s", color=INK, markersize=4.5, markeredgecolor="white", markeredgewidth=0.6,
                    zorder=5)
        zero_line(ax)
        ax.set_xticks(range(len(LAG_TEXT)), list(LAG_TEXT.values()))
        plain_ticks(ax.yaxis)
        if row == 0:
            ax.set_title(f"{short(node)}, R_rep {rrep / 1e3:.0f}k")
        if column == 0:
            ax.set_ylabel(text)
    figure.supxlabel("desfase con que se publica el precio", fontsize="medium", color=MUTED)
    handles = [Line2D([], [], color=COLOR[node], marker="o", markersize=4.5, label=f"MPC, {short(node)}")
               for node in NODES]
    handles += [Line2D([], [], color=CONTEXT, marker="o", markersize=4.5, label="reactive_rrep"),
                Line2D([], [], color=INK, linestyle="", marker="s", markersize=4.5, label="ensemble day-ahead")]
    figure.legend(handles=handles, loc="outside upper left", ncols=4, borderaxespad=0.2)
    return figure


def ladder(tables: Tables, rreps: Sequence[float]) -> Figure:
    """Escalera de valor del repositorio, del baseline al techo."""
    table = tables["i7_escalera"]
    models = table.sort_values("escalon")["model"].unique().tolist()
    figure, axes = plt.subplots(1, len(rreps), figsize=(WIDTH, 3.6), sharey=True, squeeze=False)
    for ax, rrep in zip(axes[0], rreps):
        for node, shift in zip(NODES, (-0.15, 0.15)):
            data = pd.concat([pick(table, node=node, rrep=rrep, model=model) for model in models])
            dots(ax, np.arange(len(models)) + shift, data, "neto_usd_mw_yr", COLOR[node], 1e-3, horizontal=True)
        zero_line(ax, horizontal=False)
        horizontal(ax, [name_of(model) for model in models])
        ax.set_title(f"R_rep {rrep / 1e3:.0f}k, sin desfase")
        ax.set_xlabel(f"neto, {RATE}")
    node_legend(figure, [HOLLOW])
    return figure


def frontier(tables: Tables, winner: str, rreps: Sequence[float]) -> Figure:
    """Neto contra CVaR realizado: el MPC, su piloto con aversión al riesgo y lo de las fases anteriores.

    ``reactive_lag1`` se anota con sus coordenadas donde pierde dinero: estiraría los ejes hasta ocultar el resto.
    """
    table = pick(tables["i1_economia"], lag=0)
    figure, axes = plt.subplots(len(NODES), len(rreps), figsize=(WIDTH, 5.4), squeeze=False)
    panels = []
    for (row, node), (column, rrep) in product(enumerate(NODES), enumerate(rreps)):
        ax: Axes = axes[row, column]
        cell = pick(table, node=node, rrep=rrep)
        averse = sorted(name for name in cell["model"] if name.startswith("mpc_resid_boot"))
        path = pd.concat([pick(cell, model=name) for name in (winner, *averse)])
        curve = path[["cvar90_usd_mw_dia", "neto_usd_mw_yr"]].to_numpy() * (1.0, 1e-3)
        ax.plot(*curve.T, "-o", color=COLOR[node], markersize=4.5, markeredgecolor="white", markeredgewidth=0.6)
        labels = [Label(*curve[0], "MPC", INK)]
        labels += [Label(*point, f"λ={name.rsplit('_', 1)[1].replace('.', ',')}", MUTED)
                   for name, point in zip(averse, curve[1:])]
        for model, text in (("ensemble", "ensemble"), ("estoc_cvar", "estocástico DA"), ("sma_7d", "sma_7d"),
                            ("reactive_lag1", "reactive_lag1"), ("reactive_rrep", "reactive_rrep")):
            x, y = pick(cell, model=model)[["cvar90_usd_mw_dia", "neto_usd_mw_yr"]].to_numpy()[0] * (1.0, 1e-3)
            if y < 0.0:
                ax.annotate(f"fuera del panel: {text}, CVaR {number(x)} y neto {number(y)}", (0.02, 0.03),
                            xycoords="axes fraction", fontsize=7.0, color=MUTED, bbox=OVER_GRID).set_in_layout(False)
                continue
            ax.plot(x, y, "s", markersize=4.5, color=CONTEXT, markeredgecolor="white", markeredgewidth=0.6)
            labels.append(Label(x, y, text, MUTED))
        ax.set_title(f"{short(node)}, R_rep {rrep / 1e3:.0f}k, sin desfase")
        ax.margins(0.16)
        if ax.get_ylim()[0] < 0.0:
            zero_line(ax)
        ax.grid(axis="x")
        plain_ticks(ax.xaxis)
        plain_ticks(ax.yaxis)
        panels.append((ax, labels, [curve]))
    for ax in axes[:, 0]:
        ax.set_ylabel(f"neto, {RATE}")
    for ax in axes[-1]:
        ax.set_xlabel(CVAR_TEXT)
    handles = [Line2D([], [], color=COLOR[node], marker="o", markersize=4.5, label=f"MPC y piloto λ, {short(node)}")
               for node in NODES]
    handles += [Line2D([], [], linestyle="", marker="s", markersize=4.5, color=CONTEXT,
                       label="fases anteriores y reactivos")]
    figure.legend(handles=handles, loc="outside upper left", ncols=3, borderaxespad=0.2)
    figure.draw_without_rendering()
    for ax, labels, curves in panels:
        name_points(figure, ax, labels, curves)
    return figure


def by_quarter(tables: Tables, winner: str) -> Figure:
    """Neto por trimestre: day-ahead, control intradiario y techo."""
    table = pick(tables["i5_calendario"], tipo="trimestre", rrep=100_000.0)
    figure, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.4), sharex=True)
    for ax, node in zip(axes, NODES):
        series = (("ensemble", -0.2, CONTEXT, "ensemble day-ahead"), (winner, 0.0, COLOR[node], "MPC"),
                  ("techo_15min", 0.2, FAINT, "techo a 15 min"))
        for model, shift, color, _ in series:
            data = pick(table, node=node, model=model)
            dots(ax, np.arange(len(data)) + shift, data, "neto_usd_mw_yr", color, 1e-3)
        zero_line(ax)
        ax.set_title(f"{short(node)}, 100k sin desfase")
        ax.set_ylabel(f"neto, {RATE}")
        plain_ticks(ax.yaxis)
        handles = [Line2D([], [], linestyle="", marker="o", markersize=5.5, color=color, label=text)
                   for _, _, color, text in series]
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=3, borderaxespad=0.0)
    quarter_ticks(axes[1], data["periodo"].tolist())
    return figure


def telemetry_value(tables: Tables, winner: str, rreps: Sequence[float]) -> Figure:
    """Lo que se pierde por recibir el precio tarde, y lo que se gana por decidir cada 15 min."""
    late = pick(tables["i2_valor_telemetria"], model=winner)
    premium = pick(tables["i4_tests_pareados"], familia="prima sub-horaria")
    figure, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), width_ratios=(0.55, 0.45))
    cases = list(product(rreps, [lag for lag in LAG_TEXT if lag]))
    for node, shift in zip(NODES, (-0.15, 0.15)):
        data = pd.concat([pick(late, node=node, rrep=rrep, lag=lag) for rrep, lag in cases])
        dots(left, np.arange(len(cases)) + shift, data, "dif_neto_usd_mw_yr", COLOR[node], 1e-3, horizontal=True)
    zero_line(left, horizontal=False)
    horizontal(left, [f"{LAG_TEXT[lag]}, {rrep / 1e3:.0f}k" for rrep, lag in cases])
    left.set_title("Precio sin desfase contra con desfase")
    left.set_xlabel(f"diferencia de neto, {RATE}")
    rows: List[Tuple[float, str]] = [(rrep, model) for rrep in rreps for model in (winner, "techo_15min")]
    for node, shift in zip(NODES, (-0.15, 0.15)):
        data = pd.concat([pick(premium, node=node, rrep=rrep, A=model) for rrep, model in rows])
        dots(right, np.arange(len(rows)) + shift, data, "dif_neto_usd_mw_yr", COLOR[node], 1e-3, horizontal=True)
    zero_line(right, horizontal=False)
    horizontal(right, [f"{'MPC' if model == winner else 'techo'}, {rrep / 1e3:.0f}k" for rrep, model in rows])
    right.set_title("Decidir cada 15 min contra cada hora")
    right.set_xlabel(f"prima sub-horaria, {RATE}")
    node_legend(figure, [HOLLOW])
    return figure


def nowcast_error(tables: Tables, winner: str) -> Figure:
    """Error del pronóstico según cuánto adelante mira, sin desfase."""
    table = pick(tables["i6_error_nowcast"], lag=0)
    ahead = {1: "15 min", 4: "1 h", 16: "4 h", 32: "8 h"}
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    for ax, node in zip(axes, NODES):
        for model, color in (("ensemble", CONTEXT), (winner, COLOR[node])):
            data = pick(table, node=node, model=model)
            ax.fill_between(range(len(data)), data["mae_usd_mwh_lo95"], data["mae_usd_mwh_hi95"], color=color,
                            alpha=0.13, linewidth=0.0)
            ax.plot(range(len(data)), data["mae_usd_mwh"], "-o", color=color, markersize=4.5, markeredgecolor="white",
                    markeredgewidth=0.6, label="day-ahead" if model == "ensemble" else "nowcast del MPC")
        ax.set_title(short(node))
        ax.set_xticks(range(len(ahead)), list(ahead.values()))
        ax.set_ylim(bottom=0.0)
        ax.set_xlabel("horizonte del pronóstico")
        ax.legend(loc="lower right")
        plain_ticks(ax.yaxis)
    axes[0].set_ylabel("error absoluto medio, USD/MWh")
    return figure


def figures(winner: str, rreps: Sequence[float]) -> Tuple[Tuple[str, Callable[[Tables], Figure]], ...]:
    """Nombre de archivo y función de cada figura.

    Args:
        winner: Controlador elegido antes del holdout.
        rreps: Costos de reemplazo del informe.
    """
    return (
        ("fig1_curva_de_latencia", partial(latency, winner=winner, rreps=rreps)),
        ("fig2_escalera_de_valor", partial(ladder, rreps=rreps)),
        ("fig3_frontera_retorno_cvar", partial(frontier, winner=winner, rreps=rreps)),
        ("fig4_neto_por_trimestre", partial(by_quarter, winner=winner)),
        ("fig5_telemetria_y_prima_subhoraria", partial(telemetry_value, winner=winner, rreps=rreps)),
        ("fig6_error_del_nowcast", partial(nowcast_error, winner=winner)),
    )
