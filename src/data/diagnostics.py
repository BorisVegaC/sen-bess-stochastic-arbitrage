"""Diagnóstico estadístico ex-post de series de CMg (1 h o 15 min) de un nodo.

Aviso de causalidad: estas estadísticas usan **toda** la muestra (momentos,
cuantiles, autocorrelación). Son descriptivas y no deben alimentar decisiones
ni pronósticos dentro de un backtest; para eso use ``CausalPriceView``.
"""

from __future__ import annotations

from typing import Any, Dict, Final, Optional, Tuple

import numpy as np
import pandas as pd

from data.schema import (
    CLP_COLUMN,
    CMG_COLUMN,
    HOUR,
    REGIME_CHANGE_LOCAL_DATE,
    Freq,
    freq_step,
    validate_canonical_df,
)

ZERO_TOL: Final[float] = 1e-6
ACF_LAGS: Final[Tuple[int, ...]] = (1, 2, 24, 48, 168)
QUANTILES: Final[Dict[str, float]] = {
    "p05": 0.05,
    "p25": 0.25,
    "p50": 0.50,
    "p75": 0.75,
    "p95": 0.95,
    "p99": 0.99,
}
EVENING_HOURS: Final[Tuple[int, int]] = (18, 23)  # hora local, ambos inclusive
SOLAR_HOURS: Final[Tuple[int, int]] = (10, 16)  # hora local, ambos inclusive
FX_JUMP_THRESHOLD: Final[float] = 0.03
FX_MIN_ABS_USD: Final[float] = 1.0  # bajo esto el cociente lo domina el redondeo
FX_REPORT_LIMIT: Final[int] = 10


def autocorrelation(x: np.ndarray, lag: int) -> float:
    """Autocorrelación muestral estándar (denominador común, sesgada).

    ``r_k = sum_{t>=k} (x_t - m)(x_{t-k} - m) / sum_t (x_t - m)^2``.
    Devuelve NaN si ``lag >= n`` o la varianza es nula.
    """
    if lag <= 0:
        raise ValueError("lag debe ser > 0.")
    if lag >= len(x):
        return float("nan")
    dev = x - x.mean()
    denom = float(dev @ dev)
    if denom == 0.0:
        return float("nan")
    return float(dev[lag:] @ dev[:-lag] / denom)


def intraday_spreads(df: pd.DataFrame, steps_per_hour: int = 1) -> pd.Series:
    """Spread diario: ``max`` punta (18:00-23:59) - ``min`` solar (10:00-16:59).

    Horas y fecha son locales (``America/Santiago``). Solo cuenta días con
    ambas ventanas completas (>= 6 h de punta y >= 7 h solares; el día de 25 h
    tiene 7 h en la punta).

    Args:
        df: DataFrame canónico.
        steps_per_hour: Observaciones por hora (1, o 4 en series de 15 min).

    Returns:
        Serie indexada por fecha local con el spread [USD/MWh].
    """
    local = df["timestamp_local"]
    hour = local.dt.hour
    day = local.dt.tz_localize(None).dt.normalize()
    price = df[CMG_COLUMN]
    ev_mask = (hour >= EVENING_HOURS[0]) & (hour <= EVENING_HOURS[1])
    so_mask = (hour >= SOLAR_HOURS[0]) & (hour <= SOLAR_HOURS[1])
    evening = price[ev_mask].groupby(day[ev_mask]).agg(["max", "count"])
    solar = price[so_mask].groupby(day[so_mask]).agg(["min", "count"])
    both = evening.join(solar, how="inner", suffixes=("_ev", "_so"))
    both = both[(both["count_ev"] >= 6 * steps_per_hour) & (both["count_so"] >= 7 * steps_per_hour)]
    return (both["max"] - both["min"]).rename("intraday_spread_usd_mwh")


def _hours(n_obs: int, steps_per_hour: int) -> float:
    """Horas equivalentes; entero si no hay horas parciales."""
    return n_obs // steps_per_hour if n_obs % steps_per_hour == 0 else n_obs / steps_per_hour


def _spread_summary(df: pd.DataFrame, steps_per_hour: int) -> Dict[str, float]:
    spreads = intraday_spreads(df, steps_per_hour)
    if spreads.empty:
        return {"n_days": 0, "mean": float("nan"), "p90": float("nan")}
    return {
        "n_days": int(len(spreads)),
        "mean": float(spreads.mean()),
        "p90": float(np.percentile(spreads.to_numpy(), 90)),
    }


def _regime_stats(sub: pd.DataFrame, steps_per_hour: int) -> Dict[str, Any]:
    cmg = sub[CMG_COLUMN]
    return {
        "n_hours": _hours(len(cmg), steps_per_hour),
        "mean": float(cmg.mean()),
        "std": float(cmg.std()),
        "p50": float(cmg.quantile(0.50)),
        "p95": float(cmg.quantile(0.95)),
        "zero_fraction": float((cmg <= ZERO_TOL).mean()),
        "negative_fraction": float((cmg < 0.0).mean()),
        "intraday_spread": _spread_summary(sub, steps_per_hour),
    }


def fx_implicit_quality(
    df: pd.DataFrame, threshold: float = FX_JUMP_THRESHOLD
) -> Optional[Dict[str, Any]]:
    """Bandera de calidad: saltos diarios del tipo de cambio implícito [CLP/USD].

    ``FX = 1000 * cmg_clp_kwh / cmg_usd_mwh``, mediana por fecha local, sin
    intervalos imputados, con ``|USD| >= 1`` y CLP distinto de cero. Cada día
    se compara con el anterior **disponible** (``prev_date``). No modifica
    precios. Marca solo cambios de nivel: un error sostenido aparece en su
    inicio y su fin, no en cada día. Los días sin ningún intervalo utilizable
    no se comparan y quedan listados en ``days_without_fx``.

    Args:
        df: DataFrame canónico (15 min o 1 h).
        threshold: Salto relativo mínimo, estricto.

    Returns:
        ``None`` si no hay columna CLP; si no, ``threshold``, ``n_days`` (días
        con FX), ``days_without_fx`` y ``jumps``.
    """
    if not threshold > 0.0:
        raise ValueError("threshold debe ser > 0.")
    if CLP_COLUMN not in df.columns:
        return None
    usd, clp = df[CMG_COLUMN], df[CLP_COLUMN]
    valid = ~df["is_imputed"] & (usd.abs() >= FX_MIN_ABS_USD) & clp.notna() & (clp != 0.0)
    day = df["timestamp_local"].dt.strftime("%Y-%m-%d")
    daily = (1000.0 * clp[valid] / usd[valid]).groupby(day[valid]).median()
    previous = daily.shift(1)
    change = daily / previous - 1.0
    dates = list(daily.index)
    jumps = [
        {
            "date": str(dates[i]),
            "prev_date": str(dates[i - 1]),
            "fx_prev": float(previous.iloc[i]),
            "fx": float(daily.iloc[i]),
            "change": float(change.iloc[i]),
        }
        for i in np.flatnonzero((change.abs() > threshold).to_numpy())
    ]
    return {
        "threshold": float(threshold),
        "n_days": int(len(daily)),
        "days_without_fx": sorted(set(day) - set(dates)),
        "jumps": jumps,
    }


def compute_market_diagnostics(df: pd.DataFrame, expected_freq: Freq = "1h") -> Dict[str, Any]:
    """Calcula estadísticas de microestructura de precios de un nodo.

    Definiciones:
      * ``zero_fraction``: fracción con ``cmg <= 1e-6`` (**incluye** valores
        negativos); ``negative_fraction``: fracción con ``cmg < 0``.
      * ``skewness`` y ``excess_kurtosis``: estimadores insesgados de pandas
        (kurtosis de Fisher, normal = 0).
      * ``intraday_spread``: ver ``intraday_spreads``.
      * ``autocorrelation``: lags siempre en horas (serie validada continua).
      * ``n_hours`` son horas; ``n_obs`` y ``n_imputed``, observaciones.
      * ``fx_implicit``: ver ``fx_implicit_quality`` (``None`` sin columna CLP).
      * ``regime_breakdown``: solo si hay horas pre y post ``2024-07-15``.

    Args:
        df: DataFrame canónico (se valida con ``validate_canonical_df``).
        expected_freq: ``"1h"`` o ``"15min"``.

    Returns:
        Diccionario anidado con tipos nativos de Python.

    Raises:
        SchemaValidationError: Si ``df`` no es canónico.
    """
    validate_canonical_df(df, expected_freq=expected_freq)
    per_hour = int(HOUR / freq_step(expected_freq))
    cmg = df[CMG_COLUMN]
    x = cmg.to_numpy(dtype=np.float64)
    n = len(x)
    post = df["is_post_jul2024_regime"].to_numpy()
    breakdown: Optional[Dict[str, Any]] = None
    if post.any() and (~post).any():
        breakdown = {
            "pre": _regime_stats(df[~post], per_hour),
            "post": _regime_stats(df[post], per_hour),
        }

    return {
        "node": str(df["node"].iloc[0]),
        "start_utc": df.index[0].isoformat(),
        "end_utc": df.index[-1].isoformat(),
        "freq": expected_freq,
        "n_obs": int(n),
        "n_hours": _hours(n, per_hour),
        "n_imputed": int(df["is_imputed"].sum()),
        "imputation_rate": float(df["is_imputed"].mean()),
        "zero_fraction": float((cmg <= ZERO_TOL).mean()),
        "negative_fraction": float((cmg < 0.0).mean()),
        "mean": float(cmg.mean()),
        "std": float(cmg.std()),
        "quantiles": {name: float(cmg.quantile(q)) for name, q in QUANTILES.items()},
        "skewness": float(cmg.skew()),
        "excess_kurtosis": float(cmg.kurt()),
        "intraday_spread": _spread_summary(df, per_hour),
        "autocorrelation": {f"lag_{k}": autocorrelation(x, k * per_hour) for k in ACF_LAGS},
        "regime_cutoff": str(REGIME_CHANGE_LOCAL_DATE.date()),
        "regime_breakdown": breakdown,
        "fx_implicit": fx_implicit_quality(df),
    }


# ---------------------------------------------------------------------------
# Reporte
# ---------------------------------------------------------------------------
def _num(value: float, fmt: str = ".2f") -> str:
    return "n/a" if value is None or (isinstance(value, float) and np.isnan(value)) else format(value, fmt)


def _pct(value: float) -> str:
    return "n/a" if np.isnan(value) else f"{100.0 * value:.2f}%"


def format_diagnostics_report(stats: Dict[str, Any]) -> str:
    """Formatea el diccionario de diagnóstico como texto sobrio para terminal."""
    q = stats["quantiles"]
    freq = stats.get("freq", "1h")
    unit = "Horas" if freq == "1h" else "Intervalos"
    imputed_label = "Horas imputadas    " if freq == "1h" else "Cuartos imputados  "
    sp = stats["intraday_spread"]
    acf = stats["autocorrelation"]
    lines = [
        "=" * 64,
        f"DIAGNÓSTICO CMg — nodo {stats['node']} ({freq})",
        "=" * 64,
        f"Periodo (UTC)      : {stats['start_utc']} -> {stats['end_utc']}",
        f"Horas totales      : {stats['n_hours']}",
        f"{imputed_label}: {stats['n_imputed']} ({_pct(stats['imputation_rate'])})",
        "-" * 64,
        f"{unit + ' cmg <= 1e-6':<23}: {_pct(stats['zero_fraction'])}   (incluye negativas)",
        f"{unit + ' cmg < 0':<23}: {_pct(stats['negative_fraction'])}",
        "-" * 64,
        f"Media / Desv.est.  : {_num(stats['mean'])} / {_num(stats['std'])} USD/MWh",
        "Cuantiles          : " + "  ".join(f"{k}={_num(v)}" for k, v in q.items()),
        f"Asimetría          : {_num(stats['skewness'], '.3f')}",
        f"Curtosis en exceso : {_num(stats['excess_kurtosis'], '.3f')}",
        "-" * 64,
        f"Spread intradiario (punta 18-23h - solar 10-16h, hora local), {sp['n_days']} días",
        f"  media / p90      : {_num(sp['mean'])} / {_num(sp['p90'])} USD/MWh",
        "-" * 64,
        "Autocorrelación    : " + "  ".join(f"{k.replace('lag_', 'L')}h={_num(v, '.3f')}" for k, v in acf.items()),
    ]
    breakdown = stats.get("regime_breakdown")
    lines.append("-" * 64)
    if breakdown is None:
        lines.append(f"Desglose pre/post {stats['regime_cutoff']}: no aplica (un solo tramo en la serie)")
    else:
        lines.append(f"Desglose pre/post {stats['regime_cutoff']} (fecha local Chile)")
        header = f"  {'':<22}{'pre':>12}{'post':>12}"
        lines.append(header)
        rows = (
            ("Horas", lambda s: str(s["n_hours"])),
            ("Media USD/MWh", lambda s: _num(s["mean"])),
            ("Desv.est. USD/MWh", lambda s: _num(s["std"])),
            ("p50 USD/MWh", lambda s: _num(s["p50"])),
            ("p95 USD/MWh", lambda s: _num(s["p95"])),
            (f"{unit} <= 1e-6", lambda s: _pct(s["zero_fraction"])),
            (f"{unit} < 0", lambda s: _pct(s["negative_fraction"])),
            ("Spread medio", lambda s: _num(s["intraday_spread"]["mean"])),
            ("Spread p90", lambda s: _num(s["intraday_spread"]["p90"])),
        )
        for label, fn in rows:
            lines.append(f"  {label:<22}{fn(breakdown['pre']):>12}{fn(breakdown['post']):>12}")
    fx = stats.get("fx_implicit")
    if fx is not None:
        lines.append("-" * 64)
        lines.append(
            f"FX implícito       : {len(fx['jumps'])} saltos diarios > {100.0 * fx['threshold']:g}% "
            f"en {fx['n_days']} días (calidad de datos)"
        )
        if fx["days_without_fx"]:
            lines.append(f"  [AVISO] {len(fx['days_without_fx'])} días sin FX calculable (ver audit.json)")
        lines += [
            f"  {j['prev_date']} -> {j['date']}: {j['fx_prev']:.2f} -> {j['fx']:.2f} ({100.0 * j['change']:+.2f}%)"
            for j in fx["jumps"][:FX_REPORT_LIMIT]
        ]
        if len(fx["jumps"]) > FX_REPORT_LIMIT:
            lines.append(f"  ... y {len(fx['jumps']) - FX_REPORT_LIMIT} más (ver audit.json)")
    lines.append("=" * 64)
    return "\n".join(lines)


def format_resolution_comparison(stats_15min: Dict[str, Any], stats_1h: Dict[str, Any]) -> str:
    """Tabla compacta 15 min vs 1 h: lo que el promedio horario oculta."""
    rows = (
        ("Observaciones", lambda s: str(s["n_obs"])),
        ("Media USD/MWh", lambda s: _num(s["mean"])),
        ("Desv.est. USD/MWh", lambda s: _num(s["std"])),
        ("Spread medio USD/MWh", lambda s: _num(s["intraday_spread"]["mean"])),
        ("Spread p90 USD/MWh", lambda s: _num(s["intraday_spread"]["p90"])),
        ("Fracción <= 1e-6", lambda s: _pct(s["zero_fraction"])),
        ("Fracción < 0", lambda s: _pct(s["negative_fraction"])),
        ("Curtosis en exceso", lambda s: _num(s["excess_kurtosis"], ".3f")),
        ("Tasa de imputación", lambda s: _pct(s["imputation_rate"])),
    )
    lines = [
        f"COMPARACIÓN DE RESOLUCIÓN — nodo {stats_1h['node']}",
        f"  {'':<22}{'15min':>12}{'1h':>12}",
    ]
    lines += [f"  {label:<22}{fn(stats_15min):>12}{fn(stats_1h):>12}" for label, fn in rows]
    return "\n".join(lines)
