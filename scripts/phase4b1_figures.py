"""Figuras de la Fase 4B.1, dibujadas solo a partir de sus tablas y con el estilo de las de la Fase 4A.5.

Cada barra conserva su color. Las barras de error y las bandas son el IC de 95 % de las tablas; un marcador hueco
indica que ese intervalo incluye el cero.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Callable, Dict, Final, List, Optional, Sequence, Tuple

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
    NODES,
    OVER_GRID,
    RATE,
    STYLE,
    WIDTH,
    dots,
    node_legend,
    number,
    pick,
    plain_ticks,
    short,
    zero_line,
)
from data.atomic_io import write_files_atomically

HELD: Final[str] = "1h->15min"
LABELS: Final[Dict[str, str]] = {"lear": "LEAR", "lgbm": "LightGBM", "ensemble": "Ensemble 50/50",
                                 "sma_7d": "sma_7d", "dow_4w": "dow_4w", "oracle_48h_oos": "Techo"}
Tables = Dict[str, pd.DataFrame]


def label(model: str) -> str:
    base = model.removesuffix("_cruzado")
    return LABELS.get(base, base) + (" + otra barra" if model != base else "")


def lags_of(table: pd.DataFrame) -> List[int]:
    """Desfases que contiene la tabla."""
    return sorted(table["lag"].unique().tolist())


def quarter_ticks(ax: Axes, periods: Sequence[str]) -> None:
    """Trimestre en cada marca y el año bajo la primera de cada uno."""
    names = [f"{name[4:]}\n{name[:4]}" if place == 0 or name.endswith("Q1") else name[4:]
             for place, name in enumerate(periods)]
    ax.set_xticks(range(len(names)), names)
    ax.set_xlim(-0.5, len(names) - 0.5)


def horizontal(ax: Axes, names: Sequence[str], places: Optional[np.ndarray] = None) -> None:
    """Un renglón por nombre, de arriba hacia abajo; ``places`` permite separar grupos."""
    rows = np.arange(len(names)) if places is None else places
    ax.set_yticks(rows, names, color=INK)
    ax.set_ylim(rows[-1] + 0.5, rows[0] - 0.5)
    ax.grid(axis="x")
    ax.grid(visible=False, axis="y")
    ax.spines["left"].set_visible(False)
    plain_ticks(ax.xaxis)


# ---------------------------------------------------------------------------
# Régimen de precios
# ---------------------------------------------------------------------------
def regime(tables: Tables) -> Figure:
    """Seis medidas del precio por trimestre."""
    table = tables["regimen_trimestral"]
    panels = (
        ("spread_p90_p10_usd_mwh", "Spread diario P90\u2212P10, USD/MWh"),
        ("p95_usd_mwh", "P95 del CMg, USD/MWh"),
        ("std_intrahora_usd_mwh", "Desv. est. dentro de la hora, USD/MWh"),
        ("cero_pct", "Intervalos con CMg = 0, %"),
        ("sobre_100_pct", "Intervalos con CMg > 100 USD/MWh, %"),
        ("spearman_sma_7d", "Spearman diario de sma_7d"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.3))
    for ax, (name, title) in zip(axes.flat, panels):
        for node, shift in zip(NODES, (-0.13, 0.13)):
            data = pick(table, node=node)
            place = np.arange(len(data)) + shift
            ax.fill_between(place, data[f"{name}_lo95"], data[f"{name}_hi95"], color=COLOR[node], alpha=0.12,
                            linewidth=0.0)
            ax.plot(place, data[name], "-o", color=COLOR[node], markersize=4.0, markeredgecolor="white",
                    markeredgewidth=0.6)
        ax.set_title(title)
        ax.set_ylim(bottom=0.0)
        quarter_ticks(ax, data["trimestre"].tolist())
        plain_ticks(ax.yaxis)
    node_legend(figure)
    return figure


def hourly_profile(tables: Tables) -> Figure:
    """Precio por hora local en el segundo semestre de cada año."""
    table = pick(tables["regimen_perfil_horario"], tramo="desde el 1 de julio")
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8), sharey=True)
    for ax, node in zip(axes, NODES):
        for year, color, width in ((2025, CONTEXT, 1.3), (2026, COLOR[node], 1.9)):
            data = pick(table, node=node, anio=year)
            ax.fill_between(data["hora"], data["cmg_usd_mwh_lo95"], data["cmg_usd_mwh_hi95"], color=color, alpha=0.13,
                            linewidth=0.0)
            ax.plot(data["hora"], data["cmg_usd_mwh"], color=color, linewidth=width, label=str(year))
        ax.set_title(short(node))
        ax.set_xticks(range(0, 24, 6), [f"{hour:02d} h" for hour in range(0, 24, 6)])
        ax.set_xlim(0, 23)
        ax.set_ylim(bottom=0.0)
        ax.legend(loc="upper left", ncols=2, borderaxespad=0.2)
        plain_ticks(ax.yaxis)
    axes[0].set_ylabel("CMg medio, 1 de julio a\n13 de diciembre, USD/MWh")
    return figure


# ---------------------------------------------------------------------------
# Holdout
# ---------------------------------------------------------------------------
def _models(table: pd.DataFrame, wanted: Sequence[str]) -> List[str]:
    crossed = [name for name in table["model"].unique() if name.endswith("_cruzado")]
    return [*wanted, *crossed]


def net_by_model(tables: Tables) -> Figure:
    """Neto de cada modelo day-ahead, con y sin desfase."""
    table = pick(tables["t2_economia"], resolution=HELD, rrep=100_000.0)
    names = _models(table, ("sma_7d", "dow_4w", "lear", "lgbm", "ensemble"))
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True)
    for ax, node in zip(axes, NODES):
        for lag, shift, color in zip(lags_of(table), (-0.15, 0.15), (COLOR[node], CONTEXT)):
            data = pd.concat([pick(table, node=node, lag=lag, model=name) for name in names])
            dots(ax, np.arange(len(names)) + shift, data, "neto_usd_mw_yr", color, 1e-3, horizontal=True)
        ceiling = pick(table, node=node, lag=0, model="oracle_48h_oos")["neto_usd_mw_yr"].iloc[0] * 1e-3
        zero_line(ax, horizontal=False)
        horizontal(ax, [label(name) for name in names])
        ax.set_title(f"{short(node)} (techo: {number(ceiling)})")
        ax.set_xlabel(f"neto, {RATE}")
        handles = [Line2D([], [], linestyle="", marker="o", markersize=5.5, color=color, label=text)
                   for color, text in ((COLOR[node], "sin desfase"), (CONTEXT, "24 h de desfase"))]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.1), ncols=2, borderaxespad=0.0)
    return figure


def gain_over_reference(tables: Tables) -> Figure:
    """Diferencia pareada contra ``sma_7d``, en neto y en Spearman."""
    table = pick(tables["t3_tests_pareados"], familia="contra sma_7d", rrep=100_000.0)
    cases = list(product(lags_of(table), ("lear", "lgbm", "ensemble")))
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True)
    panels = (("neto", 1e-3, f"neto, {RATE}"), ("spearman", 1.0, "Spearman diario"))
    for ax, (measure, scale, text) in zip(axes, panels):
        for node, shift in zip(NODES, (-0.15, 0.15)):
            data = pd.concat([pick(table, medida=measure, node=node, lag=lag, A=model) for lag, model in cases])
            dots(ax, np.arange(len(cases)) + shift, data, "dif", COLOR[node], scale, horizontal=True)
        zero_line(ax, horizontal=False)
        horizontal(ax, [f"{label(model)}, {lag} h" for lag, model in cases])
        ax.set_xlabel(f"modelo \u2212 sma_7d: {text}")
    node_legend(figure, [HOLLOW])
    return figure


def cumulative_gain(tables: Tables) -> Figure:
    """Ventaja acumulada del ensemble sobre ``sma_7d``."""
    table = pick(tables["f_ventaja_acumulada"], model="ensemble")
    figure, axes = plt.subplots(1, len(lags_of(table)), figsize=(WIDTH, 2.8), sharey=True, squeeze=False)
    for ax, lag in zip(axes[0], lags_of(table)):
        for node in NODES:
            data = pick(table, node=node, lag=lag)
            days, gain = data["date"].to_numpy(), data["ventaja_acumulada_usd_mw"].to_numpy() * 1e-3
            ax.plot(days, gain, color=COLOR[node])
            ax.plot(days[-1], gain[-1], "o", color=COLOR[node], markersize=5.5, markeredgecolor="white", clip_on=False)
            ax.annotate(number(gain[-1], 1), (days[-1], gain[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", annotation_clip=False)
        zero_line(ax)
        ax.set_title("sin desfase" if lag == 0 else "24 h de desfase")
        ticks = pd.date_range("2025-10-01", "2026-10-01", freq="QS")
        ax.set_xticks(ticks, [f"{'ene abr jul oct'.split()[tick.quarter - 1]}\n{tick.year}" for tick in ticks])
        ax.margins(x=0.01)
        plain_ticks(ax.yaxis)
    axes[0, 0].set_ylabel("ensemble \u2212 sma_7d, acumulado,\nmiles de USD/MW")
    node_legend(figure, marker=None)
    return figure


def by_quarter(tables: Tables) -> Figure:
    """Neto por trimestre: referencia, ensemble y techo."""
    table = pick(tables["t4_calendario"], tipo="trimestre", rrep=100_000.0, lag=0)
    figure, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.4), sharex=True)
    for ax, node in zip(axes, NODES):
        series = (("sma_7d", -0.2, CONTEXT), ("ensemble", 0.0, COLOR[node]), ("oracle_48h_oos", 0.2, FAINT))
        for model, shift, color in series:
            data = pick(table, model=model)
            dots(ax, np.arange(len(data)) + shift, data, short(node), color, 1e-3)
        zero_line(ax)
        ax.set_title(short(node))
        ax.set_ylabel(f"neto, {RATE}")
        plain_ticks(ax.yaxis)
        handles = [Line2D([], [], linestyle="", marker="o", markersize=5.5, color=color, label=text)
                   for color, text in ((CONTEXT, "sma_7d"), (COLOR[node], "ensemble"), (FAINT, "techo"))]
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=3, borderaxespad=0.0)
    quarter_ticks(axes[1], data["periodo"].tolist())
    return figure


def regret(tables: Tables) -> Figure:
    """Componentes del regret de la referencia y del ensemble."""
    table = pick(tables["t2_economia"], resolution=HELD, rrep=100_000.0)
    cases = [(node, lag, model) for node, lag in product(NODES, lags_of(table)) for model in ("sma_7d", "ensemble")]
    data = pd.concat([pick(table, node=node, lag=lag, model=model) for node, lag, model in cases], ignore_index=True)
    place = np.arange(len(cases)) + 0.45 * (np.arange(len(cases)) // 2)  # un espacio cada dos barras
    figure, ax = plt.subplots(figsize=(WIDTH, 3.4))
    start = np.zeros(len(data))
    parts = (("timing", ACCENT, "peor margen por MWh (timing)"), ("energia", CONTEXT, "menos energía"),
             ("desgaste", FAINT, "mayor desgaste (negativo: desgasta menos)"))
    for part, color, text in parts:
        size = data[f"regret_{part}_usd_mw_yr"].to_numpy() * 1e-3
        ax.barh(place, size, left=np.where(size >= 0.0, start, 0.0), height=0.62, color=color, label=text,
                edgecolor="white", linewidth=1.0)
        start += np.maximum(size, 0.0)
    for spot, right, (_, row) in zip(place, start, data.iterrows()):
        total, low, high = (row[f"regret_total_usd_mw_yr{end}"] * 1e-3 for end in ("", "_lo95", "_hi95"))
        ax.annotate(f"{number(total)} [{number(low)}; {number(high)}]", (right, spot), xytext=(5, 0),
                    textcoords="offset points", va="center", bbox=OVER_GRID)
    zero_line(ax, horizontal=False)
    horizontal(ax, [f"{short(node)}, {lag} h, {model}" for node, lag, model in cases], place)
    ax.set_xlim(right=start.max() * 1.2)
    ax.set_xlabel(f"regret contra el techo, {RATE}; total [IC 95 %]")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=3, handlelength=1.0, borderaxespad=0.2)
    return figure


def premium(tables: Tables) -> Figure:
    """Prima de decidir a 15 min."""
    table = pick(tables["t3_tests_pareados"], familia="15 min contra 1h->15min")
    names = [name.removesuffix(" 15min") for name in table["A"].unique()]
    figure, ax = plt.subplots(figsize=(WIDTH * 0.62, 2.3))
    for node, shift in zip(NODES, (-0.14, 0.14)):
        data = pd.concat([pick(table, node=node, A=f"{name} 15min") for name in names])
        dots(ax, np.arange(len(names)) + shift, data, "dif", COLOR[node], 1e-3, horizontal=True)
    zero_line(ax, horizontal=False)
    horizontal(ax, [label(name) for name in names])
    ax.set_xlabel(f"prima de decidir a 15 min, {RATE}")
    node_legend(figure, [HOLLOW])
    return figure


REGIME_FIGURES: Final[Tuple[Tuple[str, Callable[[Tables], Figure]], ...]] = (
    ("fig1_regimen_trimestral", regime), ("fig2_regimen_perfil_horario", hourly_profile),
)
REPORT_FIGURES: Final[Tuple[Tuple[str, Callable[[Tables], Figure]], ...]] = (
    ("fig3_neto_por_modelo", net_by_model), ("fig4_ventaja_sobre_sma_7d", gain_over_reference),
    ("fig5_ventaja_acumulada", cumulative_gain), ("fig6_neto_por_trimestre", by_quarter),
    ("fig7_regret", regret), ("fig8_prima_15min", premium),
)


def draw(figures: Sequence[Tuple[str, Callable[[Tables], Figure]]], tables: Tables, folder: Path) -> List[Path]:
    """Dibuja y guarda las figuras en PNG a 300 dpi; todas o ninguna."""
    with plt.rc_context(STYLE):
        drawn = {folder / f"{name}.png": make(tables) for name, make in figures}
        try:
            write_files_atomically({
                path: lambda target, figure=figure: figure.savefig(target, format="png", metadata={"Software": None})
                for path, figure in drawn.items()
            })
        finally:
            for figure in drawn.values():
                plt.close(figure)
    return list(drawn)
