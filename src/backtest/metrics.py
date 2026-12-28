"""Métricas de una corrida liquidada y comparación entre corridas.

Convenciones
------------
* ``capture_rate_*`` y ``wape`` son fracciones; ``*_pct`` y ``pct_*``, porcentajes.
* ``*_usd_mw_yr`` divide por la potencia nominal y anualiza con 8760 h.
* Los errores de pronóstico comparan cada precio realizado con el pronóstico
  vigente cuando se ejecutó ese intervalo. No se usa MAPE: con precios en cero no
  está definido; ``wape = sum|error| / sum|precio|``.
* Una métrica sin denominador válido es ``None``, nunca NaN ni infinito.
"""

from __future__ import annotations

from typing import Any, Dict, Final, Optional

import numpy as np
import pandas as pd

from backtest.inference import correlation, correlation_moments
from backtest.settlement import RECONCILIATION_TOL_USD, Settlement, soc_path
from data.schema import CMG_COLUMN, HOUR
from physics.battery import BatteryBESS

HOURS_PER_YEAR: Final[float] = 8760.0
MIN_PREMIUM_BASE_USD: Final[float] = 1.0  # bajo esto el porcentaje no significa nada (igual que en Fase 3)


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    """Cociente, o ``None`` si el denominador no es positivo."""
    return numerator / denominator if denominator > 0.0 else None


def forecast_errors(actual: np.ndarray, forecast: np.ndarray) -> Dict[str, Optional[float]]:
    """``mae``, ``rmse`` [USD/MWh] y ``wape`` (``None`` si todos los precios son cero)."""
    error = np.abs(np.asarray(forecast, dtype=np.float64) - np.asarray(actual, dtype=np.float64))
    return {
        "mae": float(error.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wape": _ratio(float(error.sum()), float(np.abs(actual).sum())),
    }


def daily_rank_correlation(actual: np.ndarray, forecast: np.ndarray, day: np.ndarray) -> np.ndarray:
    """Correlación de Spearman entre pronóstico y realizado dentro de cada día: si ordena bien sus horas.

    Args:
        actual, forecast: Un valor por intervalo.
        day: Día de cada intervalo, en orden.

    Returns:
        Un valor por día: NaN si el precio fue constante (no había orden que acertar) y 0 si el constante es el
        pronóstico.
    """
    number, days = pd.factorize(day)
    frame = pd.DataFrame({"actual": np.asarray(actual), "forecast": np.asarray(forecast)}).groupby(number)
    rank_actual, rank_forecast = (frame.rank()[name].to_numpy() for name in ("actual", "forecast"))
    value = correlation(correlation_moments(rank_actual, rank_forecast, number, len(days)))
    unranked = (frame["forecast"].nunique() == 1) & (frame["actual"].nunique() > 1)
    return np.where(unranked.to_numpy(), 0.0, value)


def max_drawdown(pnl: np.ndarray) -> float:
    """Mayor caída del resultado acumulado desde su máximo previo (partiendo de 0) [USD, >= 0]."""
    equity = np.concatenate(([0.0], np.cumsum(pnl)))
    return float((np.maximum.accumulate(equity) - equity).max())


def daily_table(ledger: pd.DataFrame, battery: BatteryBESS) -> pd.DataFrame:
    """Serie por día local; contiene lo necesario para recalcular métricas en un subrango.

    ``efc_approx`` es medio recorrido de SoC sobre ``E_nom``; sumado en todo el
    rango iguala a los EFC de rainflow. ``pnl_daily_gross_usd`` es ingreso menos
    VOM; ``pnl_daily_net_usd`` resta además el desgaste devengado en el día.
    """
    dt_h = float((ledger.index[1] - ledger.index[0]) / HOUR)
    error = (ledger["forecast_usd_mwh"] - ledger[CMG_COLUMN]).abs()
    steps = pd.DataFrame(
        {
            "date": ledger["timestamp_local"].dt.tz_localize(None).dt.normalize(),
            "n_intervals": 1,
            "ingreso_usd": ledger["ingreso_usd"],
            "vom_usd": ledger["vom_usd"],
            "desgaste_usd": ledger["desgaste_usd"],
            "energy_charged_mwh": ledger["charge_mw"] * dt_h,
            "energy_discharged_mwh": ledger["discharge_mw"] * dt_h,
            "efc_approx": np.abs(np.diff(soc_path(ledger))) / (2.0 * battery.capacity_mwh),
            "abs_error_sum": error,
            "sq_error_sum": error**2,
            "abs_price_sum": ledger[CMG_COLUMN].abs(),
        }
    )
    days = steps.groupby("date", sort=True).sum()
    days.insert(4, "pnl_daily_gross_usd", days["ingreso_usd"] - days["vom_usd"])
    days.insert(5, "pnl_daily_net_usd", days["pnl_daily_gross_usd"] - days["desgaste_usd"])
    by_day = ledger.groupby(steps["date"])
    days["soc_start_mwh"] = by_day["soc_start_mwh"].first()
    days["soc_end_mwh"] = by_day["soc_end_mwh"].last()
    return days.reset_index()


def summarize(settlement: Settlement, daily: pd.DataFrame, battery: BatteryBESS) -> Dict[str, Any]:
    """Métricas propias de una corrida; las que comparan contra otra quedan en ``None``."""
    ledger, efc = settlement.ledger, settlement.rainflow.equivalent_full_cycles
    hours = len(ledger) * float((ledger.index[1] - ledger.index[0]) / HOUR)
    gross, net = (daily[name].to_numpy() for name in ("pnl_daily_gross_usd", "pnl_daily_net_usd"))
    return {
        "ingreso_usd": settlement.ingreso_usd,
        "vom_usd": settlement.vom_usd,
        "desgaste_usd": settlement.desgaste_usd,
        "neto_usd": settlement.neto_usd,
        "neto_usd_mw_yr": settlement.neto_usd / battery.power_max_mw * HOURS_PER_YEAR / hours,
        "capture_rate_net": None,
        "capture_rate_gross": None,
        "regret_usd_mw_yr": None,
        "efc": efc,
        "wear_per_efc": _ratio(settlement.desgaste_usd, efc),
        "pct_days_negative_net": 100.0 * float((net < -RECONCILIATION_TOL_USD).mean()),
        "max_drawdown_usd_gross": max_drawdown(gross),
        "max_drawdown_usd_net": max_drawdown(net),
        "subhourly_premium_usd": None,
        "subhourly_premium_pct": None,
        **forecast_errors(ledger[CMG_COLUMN].to_numpy(), ledger["forecast_usd_mwh"].to_numpy()),
        "soc_start_mwh": float(ledger["soc_start_mwh"].iloc[0]),
        "soc_end_mwh": float(ledger["soc_end_mwh"].iloc[-1]),
        "n_days": len(daily),
        "n_intervals": len(ledger),
    }


def against_oracle(row: Dict[str, Any], oracle: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Captura y arrepentimiento respecto del techo de la misma resolución y rango."""
    return {
        "capture_rate_net": _ratio(row["neto_usd"], oracle["neto_usd"]),
        "capture_rate_gross": _ratio(row["ingreso_usd"], oracle["ingreso_usd"]),
        "regret_usd_mw_yr": oracle["neto_usd_mw_yr"] - row["neto_usd_mw_yr"],
    }


def subhourly_premium(fine: Dict[str, Any], held: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Prima neta de operar a 15 min frente al despacho horario liquidado a 15 min."""
    premium, base = fine["neto_usd"] - held["neto_usd"], held["neto_usd"]
    return {
        "subhourly_premium_usd": premium,
        "subhourly_premium_pct": 100.0 * premium / base if base > MIN_PREMIUM_BASE_USD else None,
    }
