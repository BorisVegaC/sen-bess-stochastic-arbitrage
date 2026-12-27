"""Figuras del diagnóstico de la Fase 4A, dibujadas solo a partir de sus tablas.

Cada barra conserva su color en todas las figuras. Las barras de error y las bandas son el intervalo de
confianza de 95 % de las tablas; un marcador hueco indica que ese intervalo incluye el cero.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Final, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from data.atomic_io import write_files_atomically  # noqa: E402

DPI: Final[int] = 300
WIDTH: Final[float] = 7.2  # pulgadas: ancho de dos columnas
INK, MUTED, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
PMONTT, CRUCERO = NODES = ("P.MONTT_______220", "CRUCERO_______220")
COLOR: Final[Dict[str, str]] = {PMONTT: "#257de0", CRUCERO: "#f47230"}
ACCENT, CONTEXT, FAINT = "#6a4ce2", "#9c9c9c", "#d0d0d0"
RATE: Final[str] = "miles de USD/MW-año"
OVER_GRID: Final[Dict[str, Any]] = {"facecolor": "white", "edgecolor": "none", "pad": 1.0}
NAMES: Final[Dict[str, str]] = {
    "oracle_48h_oos": "Techo (oracle_48h_oos)", "sma_7d": "sma_7d", "dow_4w": "dow_4w", "reactive_lag1": "reactive_lag1"
}
STYLE: Final[Dict[str, Any]] = {
    "font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 8.0, "text.color": INK,
    "axes.titlesize": 8.5, "axes.titlelocation": "left", "axes.titlepad": 6.0, "axes.labelsize": 8.0,
    "axes.labelcolor": MUTED, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "xtick.major.size": 0.0, "ytick.major.size": 0.0, "lines.linewidth": 1.5,
    "lines.solid_capstyle": "round", "legend.frameon": False, "legend.fontsize": 8.0, "legend.handlelength": 1.4,
    "figure.constrained_layout.use": True, "savefig.dpi": DPI,
}


def short(node: str) -> str:
    return node.split("_")[0]


def number(value: float, digits: int = 0) -> str:
    """Cifra con coma decimal y signo menos tipográfico."""
    return f"{value:.{digits}f}".replace("-", "\u2212").replace(".", ",")


def plain_ticks(axis: Any) -> None:
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace("-", "\u2212").replace(".", ",")))


def pick(table: pd.DataFrame, **conditions: Any) -> pd.DataFrame:
    """Filas que cumplen todas las igualdades."""
    keep = np.ones(len(table), dtype=bool)
    for name, value in conditions.items():
        keep &= (table[name] == value).to_numpy()
    return table[keep]


def node_legend(figure: Figure, extra: Sequence[Line2D] = (), marker: Optional[str] = "o") -> None:
    """Leyenda de barras sobre los paneles."""
    style = {"marker": marker, "linestyle": "" if marker else "-", "markersize": 5.5}
    handles = [Line2D([], [], color=COLOR[node], label=short(node), **style) for node in NODES]
    figure.legend(handles=[*handles, *extra], loc="outside upper left", ncols=len(handles) + len(extra),
                  columnspacing=1.6, handletextpad=0.5, borderaxespad=0.2)


def dots(ax: Axes, position: np.ndarray, table: pd.DataFrame, name: str, color: str, scale: float = 1.0,
         horizontal: bool = False) -> None:
    """Valor con su intervalo; hueco si el intervalo incluye el cero."""
    value, low, high = (table[f"{name}{end}"].to_numpy(dtype=np.float64) * scale for end in ("", "_lo95", "_hi95"))
    for place, middle, bottom, top in zip(position, value, low, high):
        if np.isfinite(middle):
            line, point = ((bottom, top), (place, place)), (middle, place)
            if not horizontal:
                line, point = (line[1], line[0]), point[::-1]
            ax.plot(*line, color=color, linewidth=1.4, zorder=2)
            solid = bottom > 0.0 or top < 0.0
            ax.plot(*point, "o", markersize=5.5, color=color, markerfacecolor=color if solid else "white",
                    markeredgecolor="white" if solid else color, markeredgewidth=0.8 if solid else 1.2, zorder=3)


def zero_line(ax: Axes, horizontal: bool = True) -> None:
    (ax.axhline if horizontal else ax.axvline)(0.0, color=MUTED, linewidth=0.8, zorder=1)


HOLLOW: Final[Line2D] = Line2D([], [], linestyle="", marker="o", markersize=5.0, markerfacecolor="white",
                               markeredgecolor=MUTED, markeredgewidth=1.2, label="el IC 95 % incluye el cero")


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def windows(tables: Dict[str, pd.DataFrame]) -> Figure:
    """Neto de cada ventana."""
    table = pick(tables["a1_ventanas"], rrep=100_000.0, lag=0, resolution="15min")
    figure, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.7), sharey=True)
    for ax, (model, title) in zip(axes, NAMES.items()):
        for node, shift in zip(NODES, (-0.14, 0.14)):
            data = pick(table, model=model, node=node)
            dots(ax, np.arange(len(data)) + shift, data, "neto_usd_mw_yr", COLOR[node], 1e-3)
        zero_line(ax)
        ax.set_title(title)
        ax.set_xticks(range(4), [name.replace("d", "") for name in data["ventana"]])
        ax.set_xlim(-0.6, 3.6)
        ax.set_xlabel("días de la ventana")
    plain_ticks(axes[0].yaxis)
    axes[0].set_ylabel(f"neto, {RATE}")
    node_legend(figure, [HOLLOW])
    return figure


def inversion(tables: Dict[str, pd.DataFrame]) -> Figure:
    """Diferencia entre barras por trimestre."""
    table = pick(tables["a2_calendario"], rrep=100_000.0, lag=0, tipo="trimestre")
    figure, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.2), sharex=True)
    for ax, model in zip(axes, ("oracle_48h_oos", "sma_7d")):
        data = pick(table, model=model).reset_index(drop=True)
        name = "crucero_menos_pmontt_usd_mw_yr"
        for node, chosen in ((CRUCERO, data[name] > 0.0), (PMONTT, data[name] <= 0.0)):
            dots(ax, data.index[chosen].to_numpy(), data[chosen], name, COLOR[node], 1e-3)
        zero_line(ax)
        ax.set_title(NAMES[model])
        plain_ticks(ax.yaxis)
        ax.set_ylabel(f"CRUCERO \u2212 P.MONTT,\n{RATE}")
    labels = [f"{period[4:]}\n{period[:4]}" if place == 0 or period.endswith("Q1") else period[4:]
              for place, period in enumerate(data["periodo"])]
    axes[1].set_xticks(range(len(labels)), labels)
    axes[1].set_xlim(-0.5, len(labels) - 0.5)
    handles = [Line2D([], [], linestyle="", marker="o", markersize=5.5, color=COLOR[node], label=f"gana {short(node)}")
               for node in (CRUCERO, PMONTT)]
    figure.legend(handles=[*handles, HOLLOW], loc="outside upper left", ncols=3, columnspacing=1.6, handletextpad=0.5)
    return figure


def moving_net(tables: Dict[str, pd.DataFrame]) -> Figure:
    """Neto anualizado de los últimos 90 días."""
    table, holdout = tables["f3_neto_movil"], pd.Timestamp("2025-07-15")
    figure, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.4), sharex=True)
    for ax, model in zip(axes, ("oracle_48h_oos", "sma_7d")):
        for node in NODES:
            data = pick(table, model=model, node=node)
            days, rate = data["date"].to_numpy(), data["neto_usd_mw_yr"].to_numpy() * 1e-3
            ax.plot(days, rate, color=COLOR[node])
            ax.plot(days[-1], rate[-1], "o", color=COLOR[node], markersize=5.5, markeredgecolor="white", clip_on=False)
            ax.annotate(f"{short(node)}  {number(rate[-1])}", (days[-1], rate[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", annotation_clip=False)
        ax.axvline(holdout, color=MUTED, linewidth=1.0, linestyle=(0, (6, 4)), zorder=1)
        zero_line(ax)
        ax.set_title(NAMES[model])
        ax.set_ylabel(f"neto móvil de 90 días,\n{RATE}")
        plain_ticks(ax.yaxis)
        ax.margins(x=0.01)
    axes[0].annotate("inicio del holdout 4B, 15-07-2025", (holdout, axes[0].get_ylim()[1]), xytext=(4, -2),
                     textcoords="offset points", va="top", color=MUTED, fontsize=7.5)
    ticks = pd.date_range("2025-01-01", "2026-10-01", freq="QS")
    axes[1].set_xticks(ticks, [f"{'ene abr jul oct'.split()[t.quarter - 1]}\n{t.year}" if t.quarter == 1 else
                               "ene abr jul oct".split()[t.quarter - 1] for t in ticks])
    return figure


def premium(tables: Dict[str, pd.DataFrame]) -> Figure:
    """Prima de operar a 15 min."""
    table = pick(tables["b1_prima_subhoraria"], ventana="854d", rrep=100_000.0)
    cases = [("oracle_48h_oos", 0, "Techo"), ("reactive_lag1", 0, "reactive_lag1, 0 h"),
             ("reactive_lag1", 24, "reactive_lag1, 24 h"), ("sma_7d", 0, "sma_7d, 0 h"), ("sma_7d", 24, "sma_7d, 24 h")]
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True)
    panels = (("prima_15min_usd_mw_yr", 1e-3, RATE), ("prima_15min_pct", 1.0, "% del neto horario"))
    for ax, (name, scale, label) in zip(axes, panels):
        for node, shift in zip(NODES, (-0.15, 0.15)):
            data = pd.concat([pick(table, node=node, model=model, lag=lag) for model, lag, _ in cases])
            dots(ax, np.arange(len(cases)) + shift, data, name, COLOR[node], scale, horizontal=True)
            for place in np.flatnonzero(data[name].isna()):
                ax.annotate(f"{short(node)}: base no distinguible de cero", (0.0, place + shift), xytext=(5, 0),
                            textcoords="offset points", va="center", color=MUTED, fontsize=7.0, bbox=OVER_GRID)
        zero_line(ax, horizontal=False)
        ax.grid(axis="x")
        ax.grid(visible=False, axis="y")
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(f"prima de 15 min, {label}")
        plain_ticks(ax.xaxis)
    axes[0].set_yticks(range(len(cases)), [label for *_, label in cases], color=INK)
    axes[0].set_ylim(len(cases) - 0.5, -0.5)
    node_legend(figure, [HOLLOW])
    return figure


def regret(tables: Dict[str, pd.DataFrame]) -> Figure:
    """Componentes del regret de ``sma_7d`` y margen por MWh."""
    table = pick(tables["c3_regret"], rrep=100_000.0).reset_index(drop=True)
    figure, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.7), width_ratios=(1.55, 1.0), sharey=True)
    names = [f"{short(node)}, {lag} h" for node, lag in zip(table["node"], table["lag"])]
    parts = (("margen", ACCENT, "peor margen por MWh (timing)"), ("volumen", CONTEXT, "menos energía"),
             ("desgaste", FAINT, "mayor desgaste (negativo: desgasta menos)"))
    start = np.zeros(len(table))
    for part, color, label in parts:
        size = table[f"{part}_usd_mw_yr"].to_numpy() * 1e-3
        left.barh(table.index, size, left=np.where(size >= 0.0, start, 0.0), height=0.42, color=color, label=label,
                  edgecolor="white", linewidth=1.0)
        start += np.maximum(size, 0.0)
    for place, row in table.iterrows():
        total, low, high = (row[f"regret_usd_mw_yr{end}"] * 1e-3 for end in ("", "_lo95", "_hi95"))
        left.annotate(f"{number(total)} [{number(low)}; {number(high)}]", (start[place], place), xytext=(5, 0),
                      textcoords="offset points", va="center", bbox=OVER_GRID)
    zero_line(left, horizontal=False)
    left.set_xlim(right=start.max() * 1.33)
    left.set_xlabel(f"regret de sma_7d, {RATE}; total [IC 95 %]")
    left.set_yticks(table.index, names, color=INK)
    left.set_ylim(len(table) - 0.5, -0.6)
    left.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=1, handlelength=1.0, borderaxespad=0.0)

    top, own, wear = (table[f"{name}_usd_mwh"] for name in ("techo_margen", "sma_7d_margen", "sma_7d_desgaste"))
    right.hlines(table.index, own, top, color=AXIS, linewidth=1.4, zorder=1)
    points = ((top, CONTEXT, "o", "margen del techo"), (own, ACCENT, "o", "margen de sma_7d"),
              (wear, INK, "|", "desgaste de sma_7d"))
    for values, color, marker, label in points:
        right.plot(values, table.index, marker, color=color, markersize=6.0 if marker == "o" else 11.0,
                   markeredgecolor="white" if marker == "o" else color, markeredgewidth=0.8 if marker == "o" else 1.6,
                   label=label, zorder=3)
    right.set_xlim(left=0.0)
    right.set_xlabel("USD por MWh descargado")
    right.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=1, handlelength=1.0, borderaxespad=0.0)
    for ax in (left, right):
        ax.grid(axis="x")
        ax.grid(visible=False, axis="y")
        ax.spines["left"].set_visible(False)
        plain_ticks(ax.xaxis)
    return figure


def concentration(tables: Dict[str, pd.DataFrame]) -> Figure:
    """Parte del total acumulada por los mejores días."""
    table = tables["f6_curvas_concentracion"]
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    for ax, name in zip(axes, ("neto sma_7d", "regret sma_7d")):
        for tail, height in ((5, 0.15), (10, 0.06)):
            ax.text(0.60, height, f"{tail} % mayor", transform=ax.transAxes, ha="right", color=MUTED, bbox=OVER_GRID)
        for node, right in zip(NODES, (0.78, 0.97)):
            ax.text(right, 0.24, short(node), transform=ax.transAxes, ha="right", color=MUTED)
            data = pick(table, serie=name, node=node)
            share, total = data["dias_pct"].to_numpy(), data["acumulado_pct"].to_numpy()
            ax.plot(np.append(0.0, share), np.append(0.0, total), color=COLOR[node])
            for tail, height in ((5, 0.15), (10, 0.06)):
                place = int(np.argmax(share >= tail))
                ax.plot(share[place], total[place], "o", color=COLOR[node], markersize=5.5, markeredgecolor="white",
                        zorder=3)
                ax.text(right, height, f"{number(total[place])} %", transform=ax.transAxes, ha="right", bbox=OVER_GRID)
        ax.axhline(100.0, color=MUTED, linewidth=1.0, linestyle=(0, (6, 4)), zorder=1)
        ax.set_title(f"{name[0].upper()}{name[1:]}")
        ax.set_xlabel("% de los días, del mayor al menor")
        ax.set_xlim(0.0, 100.0)
        ax.set_ylim(bottom=0.0)
        plain_ticks(ax.yaxis)
    axes[0].set_ylabel("% acumulado del total")
    node_legend(figure, marker=None)
    return figure


def prices_by_hour(tables: Dict[str, pd.DataFrame]) -> Figure:
    """Perfil del precio por hora local y habilidad del pronóstico para ordenar las horas."""
    table, skill = pick(tables["c2_perfil_horario"], tipo="hora"), tables["f7_corr_rangos_diaria"]
    panels = (("media_usd_mwh", "CMg medio, USD/MWh"), ("cero_pct", "Intervalos con CMg = 0, %"),
              ("std_intrahora_usd_mwh", "Desv. est. dentro de la hora, USD/MWh"),
              ("autocorr_1d", "Autocorrelación a 1 día"), ("autocorr_7d", "Autocorrelación a 7 días"))
    figure, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.3))
    for ax, (name, title) in zip(axes.flat, panels):
        for node in NODES:
            data = pick(table, node=node)
            ax.plot(range(24), data[name], color=COLOR[node])
            if f"{name}_lo95" in data:
                ax.fill_between(range(24), data[f"{name}_lo95"], data[f"{name}_hi95"], color=COLOR[node], alpha=0.12,
                                linewidth=0.0)
        ax.set_title(title)
        ax.set_xticks(range(0, 24, 6), [f"{hour:02d} h" for hour in range(0, 24, 6)])
        ax.set_xlim(0, 23)
        ax.set_ylim(bottom=0.0)
        plain_ticks(ax.yaxis)
    for ax in axes[1, :2]:
        ax.set_ylim(0.0, 1.0)
    last, edges = axes[1, 2], np.linspace(-1.0, 1.0, 21)
    for node in NODES:
        values = pick(skill, node=node)["corr_rangos_sma_7d"].dropna()
        share = 100.0 * np.histogram(values, edges)[0] / len(values)
        last.stairs(share, edges, color=COLOR[node], linewidth=1.5)
        last.stairs(share, edges, color=COLOR[node], fill=True, alpha=0.12)
    last.set_title("Corr. de rangos de sma_7d, % de días")
    last.set_xlim(-1.0, 1.0)
    last.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    for axis in (last.xaxis, last.yaxis):
        plain_ticks(axis)
    node_legend(figure, marker=None)
    return figure


def between_nodes(tables: Dict[str, pd.DataFrame]) -> Figure:
    """Correlación por rezago y aporte del precio de la otra barra."""
    lags, extra = tables["f8_correlacion_por_rezago"], tables["c6_aporte_precio_cruzado"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 3.1), width_ratios=(1.35, 1.0))
    for target, source in ((PMONTT, CRUCERO), (CRUCERO, PMONTT)):
        cross, own = (pick(lags, objetivo=target, predictor=other) for other in (source, target))
        left.plot(own["rezago_h"], own["correlacion"], color=COLOR[target], linewidth=1.0, alpha=0.45)
        left.plot(cross["rezago_h"], cross["correlacion"], color=COLOR[target])
        left.fill_between(cross["rezago_h"], cross["correlacion_lo95"], cross["correlacion_hi95"], color=COLOR[target],
                          alpha=0.12, linewidth=0.0)
    left.axvline(24, color=MUTED, linewidth=1.0, linestyle=(0, (6, 4)), zorder=1)
    left.annotate("desde 24 h, disponible para\ntodas las horas del día siguiente", (24, 1.0), xytext=(5, -3),
                  textcoords="offset points", va="top", color=MUTED, fontsize=7.5)
    zero_line(left)
    left.set_title("Residuo horario sobre sma_7d")
    left.set_xlabel("rezago del predictor, horas")
    left.set_ylabel("correlación")
    left.set_xticks(range(0, 73, 12))
    left.set_xlim(0, 72)
    left.set_ylim(-0.2, 1.0)
    plain_ticks(left.yaxis)

    rows = [(horizon, scale) for horizon in ("d-1", "d-2") for scale in ("nivel", "asinh")]
    data = pick(extra, muestra="previo al holdout")
    for target, shift in zip(NODES, (-0.15, 0.15)):
        chosen = pd.concat([pick(data, objetivo=target, horizonte=horizon, escala=scale) for horizon, scale in rows])
        dots(right, np.arange(len(rows)) + shift, chosen, "correlacion_parcial", COLOR[target], horizontal=True)
    zero_line(right, horizontal=False)
    right.set_title("Precio de la otra barra, dada la historia propia")
    right.set_yticks(range(len(rows)), [f"{horizon}, {scale}" for horizon, scale in rows], color=INK)
    right.set_ylim(len(rows) - 0.5, -0.5)
    right.set_xlim(-0.2, 0.2)
    right.set_xticks([-0.2, -0.1, 0.0, 0.1, 0.2])
    right.set_xlabel("correlación parcial, muestra previa al holdout")
    right.grid(axis="x")
    right.grid(visible=False, axis="y")
    right.spines["left"].set_visible(False)
    plain_ticks(right.xaxis)

    handles = [Line2D([], [], color=COLOR[node], label=f"{short(node)}, con la otra barra rezagada") for node in NODES]
    handles.append(Line2D([], [], color=MUTED, linewidth=1.0, alpha=0.6, label="tenue: con su propio rezago"))
    figure.legend(handles=handles, loc="outside upper left", ncols=3, columnspacing=1.6, handletextpad=0.5)
    return figure


FIGURES: Final[Tuple[Tuple[str, Callable[[Dict[str, pd.DataFrame]], Figure]], ...]] = (
    ("fig1_ventanas", windows),
    ("fig2_crucero_menos_pmontt", inversion),
    ("fig3_neto_movil_90d", moving_net),
    ("fig4_prima_15min", premium),
    ("fig5_regret_sma_7d", regret),
    ("fig6_concentracion", concentration),
    ("fig7_precios_por_hora", prices_by_hour),
    ("fig8_correlacion_entre_barras", between_nodes),
)


def draw_figures(tables: Dict[str, pd.DataFrame], folder: Path) -> List[Path]:
    """Dibuja y guarda todas las figuras en PNG; todas o ninguna."""
    with plt.rc_context(STYLE):
        figures = {folder / f"{name}.png": draw(tables) for name, draw in FIGURES}
        try:
            # sin la versión de matplotlib en los metadatos, los mismos datos dan los mismos bytes
            write_files_atomically({
                path: lambda target, figure=figure: figure.savefig(target, format="png", metadata={"Software": None})
                for path, figure in figures.items()
            })
        finally:
            for figure in figures.values():
                plt.close(figure)
    return list(figures)
