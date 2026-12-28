"""Figuras de la Fase 5, dibujadas solo a partir de sus tablas, y copia reducida de las cinco del README."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Callable, Dict, Final, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

from data.atomic_io import write_files_atomically
from phase4a_figures import (
    COLOR,
    CONTEXT,
    FAINT,
    INK,
    MUTED,
    NODES,
    OVER_GRID,
    WIDTH,
    number,
    pick,
    plain_ticks,
    short,
    zero_line,
)
from phase4b1_figures import Tables, draw, horizontal

MUSD: Final[float] = 1e-6
CASES: Final[Tuple[Tuple[str, float, str], ...]] = (
    ("ensemble", 0.0, "Day-ahead"), ("mpc_1h", 0.0, "MPC, precio con 1 h"),
    ("mpc_15min", 0.5, "MPC 15 min, mitad de la ventaja"), ("mpc_15min", 0.0, "MPC 15 min"))
DIVERGING: Final[LinearSegmentedColormap] = LinearSegmentedColormap.from_list("vpn", ["#ec4647", "#efefef", "#257de0"])
SHOWN_FACTORS: Final[int] = 10
COVER_COLORS: Final[int] = 256

# Figura del README -> (fase, archivo original)
COVER: Final[Dict[str, Tuple[str, str]]] = {
    "1_escalera_de_valor.png": ("4b3", "fig2_escalera_de_valor.png"),
    "2_curva_de_latencia.png": ("4b3", "fig1_curva_de_latencia.png"),
    "3_frontera_retorno_cvar.png": ("4b3", "fig3_frontera_retorno_cvar.png"),
    "4_neto_por_trimestre.png": ("4b3", "fig4_neto_por_trimestre.png"),
    "5_viabilidad_y_tornado.png": ("5", "fig1_viabilidad_y_tornado.png"),
}

__all__ = ["COVER", "FIGURES", "draw", "export_cover"]


def _legend(ax: Axes, place: str) -> None:
    """Leyenda sobre fondo blanco, para que la cuadrícula no cruce los textos."""
    ax.legend(loc=place, fontsize=7.0, handlelength=1.2, labelspacing=0.3, frameon=True, facecolor="white",
              edgecolor="none", framealpha=1.0, borderpad=0.2)


def _short_number(value: float) -> str:
    """Un decimal, o dos si con uno quedaría en cero."""
    return number(value, 1 if abs(value) >= 0.05 else 2)


def _tint(color: str, share: float) -> Tuple[float, ...]:
    """``color`` mezclado con blanco."""
    base = np.array(plt.matplotlib.colors.to_rgb(color))  # type: ignore[attr-defined]
    return tuple(1.0 - share * (1.0 - base))


def _frontier(ax: Axes, tables: Tables, node: str) -> None:
    """Inversión máxima que se paga con cada pago por potencia, contra lo que cuesta hoy una batería."""
    curves, cost = pick(tables["f14_frontera_de_viabilidad"], node=node), tables["f04_arbitraje_y_potencia"]
    low, base, high = (float(pick(cost, node=node, capex=case)["capex_usd_kwh"].iloc[0]) for case in (
        "bajo", "base", "alto"))
    today = float(pick(cost, node=node, pago="regulado")["pago_usd_kw_mes"].iloc[0])
    ax.axhspan(low, high, color=FAINT, alpha=0.45, linewidth=0.0, zorder=0)
    ax.axhline(base, color=MUTED, linewidth=0.8, zorder=1)
    ax.axvline(today, color=INK, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    for (strategy, haircut, text), color in zip(
            (CASES[0], CASES[1], CASES[3]), (CONTEXT, _tint(COLOR[node], 0.55), COLOR[node])):
        data = pick(curves, estrategia=strategy, haircut=haircut)
        ax.plot(data["pago_usd_kw_mes"], data["capex_max_usd_kwh"], color=color, label=text)
    ax.annotate(f"pago de hoy\n{number(today, 1)}", (today, 430), xytext=(4, 0), textcoords="offset points",
                va="top", color=INK, fontsize=7.0, bbox=OVER_GRID)
    ax.annotate("costo CNE 2026", (15.9, base), xytext=(0, 3), textcoords="offset points", ha="right", color=MUTED,
                fontsize=7.0)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 440)
    ax.set_xticks(range(0, 17, 4))
    ax.set_title(f"{short(node)}: hasta qué inversión se paga")
    ax.set_xlabel("pago por potencia, USD/kW-mes instalado")
    plain_ticks(ax.yaxis)
    _legend(ax, "lower right")


def _ends(row: pd.Series) -> str:
    """``220 / 154 USD/kWh``: la unidad una sola vez."""
    first, last = str(row["extremo_a"]), str(row["extremo_b"])
    (one, *unit), (_, *other) = first.split(" ", 1), last.split(" ", 1)
    return f"{one if unit == other else first} / {last}"


def _tornado(ax: Axes, table: pd.DataFrame, factors: List[str], node: str) -> None:
    """Barra de cada factor entre sus dos extremos, desde el caso central."""
    middle = float(table["vpn_central_usd"].iloc[0]) * MUSD
    for place, factor in enumerate(factors):
        row = pick(table, factor=factor).iloc[0]
        for end, color in (("vpn_a_usd", CONTEXT), ("vpn_b_usd", COLOR[node])):
            ax.barh(place, row[end] * MUSD - middle, left=middle, height=0.62, color=color, linewidth=0.0, zorder=2)
    ax.axvline(middle, color=INK, linewidth=0.8, zorder=3)
    ax.axvline(0.0, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.set_title(f"{short(node)}: VPN central {number(middle, 1)} millones de USD")
    ax.set_xlabel("VPN, millones de USD (10 MW, 15 años)")


def viability(tables: Tables) -> Figure:
    """Mapa de viabilidad arriba y tornado del caso central abajo."""
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH, 6.4), height_ratios=(0.42, 0.58))
    for ax, node in zip(axes[0], NODES):
        _frontier(ax, tables, node)
    axes[0, 0].set_ylabel("inversión máxima, USD/kWh")
    table = tables["f06_tornado"]
    order = table.groupby("factor")["amplitud_usd"].sum().sort_values(ascending=False).index[:SHOWN_FACTORS].tolist()
    for ax, node in zip(axes[1], NODES):
        _tornado(ax, pick(table, node=node), order, node)
    names = [f"{factor}\n{_ends(pick(table, node=NODES[0], factor=factor).iloc[0])}" for factor in order]
    horizontal(axes[1, 0], names)
    horizontal(axes[1, 1], [""] * len(order))
    axes[1, 0].tick_params(axis="y", labelsize=6.8)
    second = tuple(Patch(color=COLOR[node]) for node in NODES)
    figure.legend([Patch(color=CONTEXT), second], ["primer valor", "segundo valor"], loc="lower left", fontsize=7.0,
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)}, borderaxespad=0.2)
    return figure


def stacking(tables: Tables) -> Figure:
    """VPN de cada combinación de pago por potencia e inversión."""
    table = pick(tables["f04_arbitraje_y_potencia"], regimen="517d", haircut=0.0)
    table = table[table["pago"] != "regulado"]
    capex, paid = ["bajo", "base", "alto"], sorted(table["pago_usd_kw_mes"].unique())
    top = float(table["vpn_usd"].abs().max()) * MUSD
    figure, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.7), sharex=True, sharey=True)
    shown = (CASES[0], CASES[1], CASES[3])
    for (row, node), (column, (strategy, _, text)) in product(enumerate(NODES), enumerate(shown)):
        ax: Axes = axes[row, column]
        data = pick(table, node=node, estrategia=strategy).pivot_table(
            index="capex", columns="pago_usd_kw_mes", values="vpn_usd").loc[capex, paid].to_numpy() * MUSD
        ax.imshow(data, cmap=DIVERGING, norm=TwoSlopeNorm(0.0, -top, top), aspect="auto")
        for (line, place), cell in np.ndenumerate(data):
            ax.text(place, line, _short_number(cell), ha="center", va="center", fontsize=7.0,
                    color="white" if abs(cell) > 0.72 * top else INK, weight="bold" if cell >= 0.0 else "normal")
        ax.set_title(f"{short(node)}, {text}", fontsize=8.0)
        ax.set_xticks(range(len(paid)), [f"{value:g}" for value in paid])
        costs = [pick(table, capex=case)["capex_usd_kwh"].iloc[0] for case in capex]
        ax.set_yticks(range(3), [f"{case}, {round(cost, 1):g}".replace(".", ",") for case, cost in zip(capex, costs)])
        ax.grid(visible=False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    figure.supxlabel("pago por potencia, USD/kW-mes instalado (hoy: cerca de 4)", fontsize="medium", color=MUTED)
    figure.supylabel("inversión, USD/kWh", fontsize="medium", color=MUTED)
    figure.suptitle("VPN en millones de USD; en negrita, lo que se paga", fontsize="medium", x=0.01, ha="left")
    return figure


def simulation(tables: Tables) -> Figure:
    """P10, P50 y P90 del VPN según cómo se remuestrean los seis trimestres."""
    table = pick(tables["f07_montecarlo"], pago="regulado")
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True, sharex=True)
    for ax, node in zip(axes, NODES):
        for place, (strategy, haircut, _) in enumerate(CASES):
            for sampling, shift, color, width in (
                    ("simple", -0.13, _tint(COLOR[node], 0.5), 3.4), ("doble", 0.13, COLOR[node], 1.6)):
                row = pick(table, node=node, estrategia=strategy, haircut=haircut, muestreo=sampling).iloc[0]
                ax.plot((row["p10"] * MUSD, row["p90"] * MUSD), (place + shift,) * 2, color=color, linewidth=width)
                ax.plot(row["p50"] * MUSD, place + shift, "o", color=color, markersize=5.5, markeredgecolor="white",
                        markeredgewidth=0.8, zorder=3)
            ax.annotate(f"{100 * row['prob_vpn_positivo']:.0f} %", (1.0, place), xycoords=("axes fraction", "data"),
                        xytext=(-2, 0), textcoords="offset points", ha="right", va="center", color=INK, bbox=OVER_GRID)
        zero_line(ax, horizontal=False)
        horizontal(ax, [text for *_, text in CASES])
        ax.margins(x=0.16)
        ax.set_title(f"{short(node)}; a la derecha, P(VPN > 0), línea fina")
        ax.set_xlabel("VPN, millones de USD")
    handles = [Line2D([], [], color=_tint(INK, 0.4), linewidth=3.4, label="solo varía el año (P10 a P90)"),
               Line2D([], [], color=INK, linewidth=1.6, label="además, duda por tener 6 trimestres (P10 a P90)")]
    figure.legend(handles=handles, loc="outside upper left", ncols=2, borderaxespad=0.2)
    return figure


def telemetry(tables: Tables) -> Figure:
    """Valor presente de ver el precio a tiempo, según cuánta ventaja se materializa."""
    table = pick(tables["f05_valor_telemetria"], regimen="517d", potencia_mw=10)
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), sharey=True)
    for ax, node in zip(axes, NODES):
        for strategy, color, text in (("mpc_15min", COLOR[node], "precio a los 15 min"),
                                      ("mpc_1h", _tint(COLOR[node], 0.55), "precio con 1 h de demora")):
            data = pick(table, node=node, estrategia=strategy).sort_values("haircut")
            ax.plot(100.0 * (1.0 - data["haircut"]), data["delta_vpn_usd"] * MUSD, "-o", color=color, label=text,
                    markeredgecolor="white", markeredgewidth=0.6, markersize=5.0)
        zero_line(ax)
        ax.set_title(short(node))
        ax.set_xticks((0, 50, 100), ("0 %", "50 %", "100 %"))
        ax.set_xlabel("ventaja del backtest que se materializa")
        _legend(ax, "upper left")
        plain_ticks(ax.yaxis)
    axes[0].set_ylabel("ΔVPN, millones de USD (10 MW)")
    return figure


FIGURES: Final[Tuple[Tuple[str, Callable[[Tables], Figure]], ...]] = (
    ("fig1_viabilidad_y_tornado", viability), ("fig2_potencia_e_inversion", stacking),
    ("fig3_montecarlo", simulation), ("fig4_valor_telemetria", telemetry),
)


def export_cover(phase4b3: Path, phase5: Path, folder: Path) -> Dict[Path, int]:
    """Copia las figuras del README con paleta de 256 colores, sin cambiar su tamaño en píxeles.

    Returns:
        Archivo -> bytes.

    Raises:
        FileNotFoundError: Falta alguna figura original.
    """
    writers = {}
    for name, (phase, original) in COVER.items():
        with Image.open((phase4b3 if phase == "4b3" else phase5) / original) as image:
            reduced = image.convert("RGB").quantize(COVER_COLORS, method=Image.Quantize.MEDIANCUT,
                                                    dither=Image.Dither.NONE)
        writers[folder / name] = lambda path, picture=reduced: picture.save(path, format="PNG", optimize=True)
    write_files_atomically(writers)
    return {path: path.stat().st_size for path in writers}
