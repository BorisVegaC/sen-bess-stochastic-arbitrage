"""Prueba por mutaciones de las Fases 4A a 5: inyecta fallas deliberadas y exige que la suite las detecte.

Uso, desde la raíz del repo::

    python scripts/run_phase4a_mutations.py [--jobs 6] [--only TEXTO ...]

Cada falla se aplica sobre una copia temporal del repo, nunca sobre el original,
y ahí se corre la suite de esas fases hasta el primer test que falle. Cuenta como
detectada solo si falla un test: un mutante que no se puede importar es un error
de esta herramienta, no un acierto. La copia sin mutar debe pasar completa.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Final, NamedTuple, Optional, Sequence, Tuple

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
TIMEOUT_S: Final[int] = 400

ENGINE: Final[str] = "src/backtest/walk_forward.py"
POLICIES: Final[str] = "src/backtest/policies.py"
SETTLEMENT: Final[str] = "src/backtest/settlement.py"
METRICS: Final[str] = "src/backtest/metrics.py"
RUNS: Final[str] = "src/backtest/baseline_runs.py"
STORE: Final[str] = "src/backtest/run_store.py"
SLOTS: Final[str] = "src/forecasting/local_slots.py"
MODELS: Final[str] = "src/forecasting/baselines.py"
PLANNER: Final[str] = "src/optimization/day_ahead.py"
RAINFLOW: Final[str] = "src/battery/rainflow.py"
CLI: Final[str] = "scripts/run_phase4a_baselines.py"
INFERENCE: Final[str] = "src/backtest/inference.py"
DIAGNOSTICS: Final[str] = "src/backtest/diagnostics.py"
ANALYSIS: Final[str] = "scripts/analyze_phase4a_diagnostics.py"
FEATURES: Final[str] = "src/forecasting/features.py"
TRANSFORMS: Final[str] = "src/forecasting/transforms.py"
HOLIDAYS: Final[str] = "src/forecasting/holidays_cl.py"
LASSO: Final[str] = "src/forecasting/lear.py"
LEARNED: Final[str] = "src/forecasting/learned.py"
FORECASTS: Final[str] = "src/backtest/forecast_store.py"
SELECTION: Final[str] = "src/backtest/model_selection.py"
MILP: Final[str] = "src/optimization/oracle_milp.py"
PIPELINE_CLI: Final[str] = "scripts/run_phase4b1.py"
REPORT: Final[str] = "scripts/analyze_phase4b1.py"
REGIME: Final[str] = "scripts/analyze_phase4b1_regime.py"
BACKENDS: Final[str] = "src/optimization/backends.py"
QUANTILES: Final[str] = "src/forecasting/quantiles.py"
GENERATORS: Final[str] = "src/forecasting/scenarios.py"
SCORES: Final[str] = "src/backtest/probabilistic.py"
RISK: Final[str] = "src/backtest/risk.py"
SCENARIOS: Final[str] = "src/backtest/scenario_store.py"
RULES: Final[str] = "src/backtest/scenario_selection.py"
CHECKS: Final[str] = "src/backtest/scenario_diagnostics.py"
STOCHASTIC_CLI: Final[str] = "scripts/run_phase4b2.py"
STOCHASTIC_REPORT: Final[str] = "scripts/analyze_phase4b2.py"
INTRADAY: Final[str] = "src/forecasting/intraday.py"
NOWCAST: Final[str] = "src/forecasting/nowcast.py"
CENTRED: Final[str] = "src/forecasting/intraday_scenarios.py"
RECEDING: Final[str] = "src/optimization/receding.py"
CONTROL_RUNS: Final[str] = "src/backtest/intraday_runs.py"
CONTROL_RULES: Final[str] = "src/backtest/intraday_selection.py"
CONTROL_CLI: Final[str] = "scripts/run_phase4b3.py"
CONTROL_REPORT: Final[str] = "scripts/analyze_phase4b3.py"
FINANCE_RULES: Final[str] = "src/finance/assumptions.py"
FINANCE_PROFILES: Final[str] = "src/finance/profiles.py"
FINANCE_BATTERY: Final[str] = "src/finance/battery_plan.py"
FINANCE_FLOWS: Final[str] = "src/finance/cashflow.py"
FINANCE_RISK: Final[str] = "src/finance/risk.py"
FINANCE_REPORT: Final[str] = "scripts/analyze_phase5.py"

FORECASTING: Final[str] = "tests/test_forecasting.py"
WALK_FORWARD: Final[str] = "tests/test_walk_forward.py"
SETTLING: Final[str] = "tests/test_settlement.py"
COMMAND_LINE: Final[str] = "tests/test_phase4a_cli.py"
STATISTICS: Final[str] = "tests/test_phase4a_diagnostics.py"
LEARNING: Final[str] = "tests/test_phase4b1_forecasting.py"
EVALUATION: Final[str] = "tests/test_phase4b1_evaluation.py"
PIPELINE: Final[str] = "tests/test_phase4b1_cli.py"
SCENARIO_TESTS: Final[str] = "tests/test_phase4b2_scenarios.py"
STOCHASTIC: Final[str] = "tests/test_phase4b2_stochastic.py"
STOCHASTIC_PIPELINE: Final[str] = "tests/test_phase4b2_cli.py"
CONTROL: Final[str] = "tests/test_phase4b3_control.py"
CONTROL_PIPELINE: Final[str] = "tests/test_phase4b3_cli.py"
FINANCE: Final[str] = "tests/test_phase5_finance.py"
FINANCE_PIPELINE: Final[str] = "tests/test_phase5_cli.py"
SUITE: Final[Tuple[str, ...]] = (
    FORECASTING, WALK_FORWARD, SETTLING, COMMAND_LINE, STATISTICS, LEARNING, EVALUATION, PIPELINE, SCENARIO_TESTS,
    STOCHASTIC, STOCHASTIC_PIPELINE, CONTROL, CONTROL_PIPELINE, FINANCE, FINANCE_PIPELINE,
)


class Mutant(NamedTuple):
    """Una falla deliberada.

    Attributes:
        name: Qué error reproduce.
        first: Archivo de tests por el que se empieza (solo ahorra tiempo).
        edits: Reemplazos ``(archivo, original, mutado)``; cada original debe
            aparecer exactamente una vez.
    """

    name: str
    first: str
    edits: Tuple[Tuple[str, str, str], ...]


def _m(name: str, first: str, *edits: Tuple[str, str, str]) -> Mutant:
    return Mutant(name, first, edits)


EVERY_DAY: Final[str] = "len(days) == 0 or len(cut) != len(days) or not (cut.index == days).all()"
CUTOFF: Final[str] = "cutoff = decision_ts - pd.Timedelta(hours=info_lag_hours)"
VISIBLE: Final[str] = 'return prices.iloc[: int(prices.index.searchsorted(cutoff, side="left"))]'
MUTANTS: Final[Tuple[Mutant, ...]] = (
    # --- Fuga de información
    _m("fuga del intervalo d 00:00", WALK_FORWARD, (ENGINE, 'side="left"', 'side="right"')),
    _m("shift(-1) sobre la historia", WALK_FORWARD, (
        ENGINE, VISIBLE, VISIBLE.replace("prices.iloc", 'prices.assign(cmg_usd_mwh=prices["cmg_usd_mwh"].shift(-1, '
                                                        "fill_value=0.0)).iloc"))),
    _m("rolling(center=True) en sma_7d", WALK_FORWARD,
       (ENGINE, CUTOFF, "cutoff = decision_ts + pd.Timedelta(days=4)"),
       (MODELS, "_days_before(decision, range(1, 8))", "_days_before(decision, range(-3, 4))")),
    _m("info_lag_hours ignorado", WALK_FORWARD, (ENGINE, CUTOFF, "cutoff = decision_ts")),
    _m("la reactiva ve pi_t", WALK_FORWARD, (
        ENGINE, "visible_history(prices, window.decision_ts, info_lag_hours)",
        'visible_history(prices, window.decision_ts + pd.Timedelta(hours=dt_h * (policy.cadence == "interval")), '
        "info_lag_hours)")),
    _m("la reactiva usa pi_{t-2}", WALK_FORWARD, (
        POLICIES, "        signal = history_df[CMG_COLUMN].to_numpy()[-1:]",
        "        signal = history_df[CMG_COLUMN].to_numpy()[-2:-1]")),
    _m("previsión perfecta en un modelo causal", COMMAND_LINE,
       (RUNS, "if spec.model == ORACLE else", 'if spec.model in (ORACLE, "sma_7d") else')),
    # --- Cambios de hora
    _m("shift(96) posicional, con drift tras el DST", FORECASTING, (
        SLOTS, "minute = np.asarray(local.hour * 60 + local.minute, dtype=np.int64)",
        "minute = np.arange(len(index_utc), dtype=np.int64) * "
        "int((index_utc[1] - index_utc[0]).total_seconds() // 60) % MINUTES_PER_DAY")),
    _m("fold=1 copia 22:00-22:45", FORECASTING,
       (SLOTS, "profile[codes % MINUTES_PER_DAY]", "profile[codes % MINUTES_PER_DAY - 60]")),
    _m("fold=1 del donante ignorado", FORECASTING, (SLOTS, "exact = profile[codes]", "exact = profile[codes % 1440]")),
    _m("00:00-00:45 ausente rellenado con 01:00", FORECASTING, (
        SLOTS, "mean[missing] = project_profile(day_profiles(history_df, day, day)[day], codes[missing])",
        "mean[missing] = mean[np.flatnonzero(missing) + int(missing.sum())]")),
    _m("días de 24 h UTC en vez de días locales", WALK_FORWARD, (
        ENGINE, "int(index.searchsorted(local_day_start_utc(day + ahead * ONE_DAY))) for ahead in (0, 1, 2)",
        "min(len(index), (offset + ahead) * int(ONE_DAY / (index[1] - index[0]))) for ahead in (0, 1, 2)")),
    # --- Modelos
    _m("persist_d7 usa d-7 también para d+1", FORECASTING,
       (MODELS, "_days_before(target, range(7, 8))", "_days_before(decision, range(7, 8))")),
    _m("dow_4w con solo 3 semanas", FORECASTING, (MODELS, "range(7, 29, 7)", "range(7, 28, 7)")),
    _m("sma_7d corrida un día", FORECASTING, (MODELS, "range(1, 8)", "range(2, 9)")),
    _m("persist_d1 usa d-2", FORECASTING,
       (MODELS, "published: [published]", "published: [published - dt.timedelta(days=1)]")),
    _m("primer día de historia incompleto aceptado", FORECASTING,
       (SLOTS, "if history_df.index[0] > start or", "if history_df.index[0] > start + ONE_DAY or")),
    _m("media dividida por todos los donantes", FORECASTING, (SLOTS, "np.maximum(count, 1)", "len(rows)")),
    # --- Estado entre días
    _m("SoC reiniciado cada día", WALK_FORWARD,
       (ENGINE, "        decision = policy.decide(", "        simulator.reset()\n        decision = policy.decide(")),
    _m("reparto por tramos no heredado", WALK_FORWARD,
       (POLICIES, "state.net_power_mw, state.memory\n", "state.net_power_mw, None\n")),
    _m("horizonte de 24 h en vez de 48 h", WALK_FORWARD, (ENGINE, "for ahead in (0, 1, 2)", "for ahead in (0, 1, 1)")),
    _m("SoC terminal libre", WALK_FORWARD,
       (PLANNER, 'OracleOptions(terminal_mode="fixed"', 'OracleOptions(terminal_mode="value_fn"')),
    _m("R_rep no llega al optimizador", COMMAND_LINE,
       (RUNS, "DayAheadPlanner(battery, degradation,", "DayAheadPlanner(battery, nmc_xu2018(),")),
    # --- Estrategias por cuantiles
    _m("Q25 y Q75 invertidos", WALK_FORWARD,
       (POLICIES, "cheap, dear = signal <= thresholds[0]", "dear, cheap = signal <= thresholds[0]")),
    _m("ventana de cuantiles de 27 días", WALK_FORWARD,
       (POLICIES, "day - window_days * ONE_DAY", "day - (window_days - 1) * ONE_DAY")),
    _m("umbrales de la reactiva nunca se actualizan", WALK_FORWARD,
       (POLICIES, "state.memory or (None, None)\n        if day != window.day:",
        "state.memory or (None, None)\n        if day is None:")),
    # --- Liquidación
    _m("rainflow día por día", SETTLING, (
        RAINFLOW, "cycles = count_cycles(values, periodic=periodic)",
        "day = 96 if values.size > 120 else 24\n"
        "    import dataclasses\n"
        "    cycles = [dataclasses.replace(c, start=c.start + k, end=c.end + k)\n"
        "              for k in range(0, values.size - 1, day)\n"
        "              for c in count_cycles(values[k : k + day + 1], periodic=periodic)]")),
    _m("VOM no descontado", SETTLING,
       (SETTLEMENT, "net = gross - vom - rainflow.cost_usd", "net = gross - rainflow.cost_usd")),
    _m("liquidación a precio pronosticado", SETTLING, (
        SETTLEMENT, "price = prices[CMG_COLUMN].to_numpy(dtype=np.float64)",
        'price = dispatch["forecast_usd_mwh"].to_numpy()')),
    _m("intervalo de 1 h para la serie de 15 min", SETTLING,
       (SETTLEMENT, "dt_h = float(freq_step(infer_freq(prices)) / HOUR)", "dt_h = 1.0")),
    _m("sin control de simultaneidad", SETTLING, (
        SETTLEMENT, '"carga y descarga simultáneas": (np.minimum(charge, discharge), SIMULTANEITY_TOL_MW),', "")),
    _m("sin control de balance de energía", SETTLING,
       (SETTLEMENT, '"balance de energía": (np.abs(end - expected), SOC_TOL_MWH),', "")),
    _m("sin control de continuidad del SoC", SETTLING, (
        SETTLEMENT, '"SoC discontinuo": (np.abs(start - np.append(start[0], end[:-1])), SOC_TOL_MWH),', "")),
    _m("conciliación con tolerancia de 1 MUSD", SETTLING,
       (SETTLEMENT, "RECONCILIATION_TOL_USD: Final[float] = 1e-6", "RECONCILIATION_TOL_USD: Final[float] = 1e6")),
    _m("desgaste repartido parejo dentro del ciclo", SETTLING, (
        SETTLEMENT, "+= np.diff(config.stress(progress)) / 2.0",
        "+= float(config.stress(np.array([depth]))[0]) / 2.0 / (progress.size - 1)")),
    # --- Métricas
    _m("captura neta sobre el ingreso del oráculo", SETTLING, (
        METRICS, '_ratio(row["neto_usd"], oracle["neto_usd"])', '_ratio(row["neto_usd"], oracle["ingreso_usd"])')),
    _m("MAPE en vez de WAPE", SETTLING, (
        METRICS, "_ratio(float(error.sum()), float(np.abs(actual).sum()))",
        "float(np.mean(error / np.maximum(np.abs(actual), 1e-9)))")),
    _m("drawdown sin el cero inicial", SETTLING,
       (METRICS, "np.concatenate(([0.0], np.cumsum(pnl)))", "np.cumsum(pnl)")),
    _m("P&L neto diario sin desgaste", SETTLING, (
        METRICS, 'days["pnl_daily_gross_usd"] - days["desgaste_usd"]', 'days["pnl_daily_gross_usd"]')),
    _m("prima sub-horaria con signo invertido", SETTLING, (
        METRICS, 'fine["neto_usd"] - held["neto_usd"], held["neto_usd"]',
        'held["neto_usd"] - fine["neto_usd"], held["neto_usd"]')),
    _m("la regla informa el WAPE de dow_4w", COMMAND_LINE,
       (RUNS, '{RULE: {"mae": None, "rmse": None, "wape": None}}', "{}")),
    # --- Persistencia y CLI
    _m("--resume no compara parámetros ni precios", COMMAND_LINE,
       (STORE, ' and _matches(report["identity"], identity)', "")),
    _m("captura con un oráculo de otros precios", COMMAND_LINE,
       (STORE, ' and _matches(report["identity"], shared_identity)', "")),
    _m("nombre de archivo sin R_rep", COMMAND_LINE,
       (CLI, 'f"rrep{format_quantity(spec.replacement_cost_usd_per_mwh)}",', "")),
    _m("nombre de archivo sin desfase", COMMAND_LINE, (CLI, 'f"lag{spec.info_lag_hours}h",', "")),
    _m("cuantiles fuera del nombre de archivo", COMMAND_LINE,
       (RUNS, "if not self.uses_quantiles or self.quantiles == DEFAULT_QUANTILES:", "if True:")),
    _m("JSON escrito antes que las series", COMMAND_LINE, (
        STORE, "{**others, files.csv: lambda path: row.to_csv(path, index=False), files.json: json_writer(report)}",
        "{files.json: json_writer(report), **others, files.csv: lambda path: row.to_csv(path, index=False)}")),
    _m("escritura no atómica", COMMAND_LINE, (
        STORE, "from data.atomic_io import json_writer, write_files_atomically\n",
        "from data.atomic_io import json_writer\n\n\n"
        "def write_files_atomically(writers):\n"
        "    for path, write in writers.items():\n"
        "        path.parent.mkdir(parents=True, exist_ok=True)\n"
        "        write(path)\n")),
    # --- Diagnóstico estadístico (4A.5)
    _m("bootstrap de días sueltos, sin bloques", STATISTICS,
       (INFERENCE, "np.where(restart[step], draw[step], (position + 1) % length)", "draw[step]")),
    _m("bloques de la mitad del largo pedido", STATISTICS, (INFERENCE, "< 1.0 / mean_block", "< 2.0 / mean_block")),
    _m("intervalo de 90 % rotulado 95 %", STATISTICS,
       (INFERENCE, "LEVEL: Final[float] = 0.95", "LEVEL: Final[float] = 0.90")),
    _m("Newey-West sin núcleo de Bartlett", STATISTICS,
       (INFERENCE, "weights = 1.0 - np.arange(lags + 1) / (lags + 1.0)", "weights = np.ones(lags + 1)")),
    _m("valor p de una cola", STATISTICS, (INFERENCE, "float(2.0 * stats.t.sf(", "float(stats.t.sf(")),
    _m("Holm sin acumular el máximo", STATISTICS,
       (INFERENCE, "np.maximum.accumulate((p.size - np.arange(p.size)) * p[order])",
        "((p.size - np.arange(p.size)) * p[order])")),
    _m("correlación de un día constante aceptada", STATISTICS,
       (INFERENCE, "FLAT: Final[float] = 1e-12", "FLAT: Final[float] = -1.0")),
    _m("ventana sin su último día", STATISTICS,
       (DIAGNOSTICS, "(table.index <= pd.Timestamp(last))]", "(table.index < pd.Timestamp(last))]"),
       (DIAGNOSTICS, EVERY_DAY, "len(cut) == 0")),
    _m("días faltantes o repetidos aceptados", STATISTICS, (DIAGNOSTICS, EVERY_DAY, "len(cut) == 0")),
    _m("ventana definitiva con un día preliminar", STATISTICS,
       (DIAGNOSTICS, '"854d": (dt.date(2024, 8, 12), dt.date(2026, 12, 13))',
        '"854d": (dt.date(2024, 8, 12), dt.date(2026, 12, 14))')),
    _m("desgaste del regret con signo invertido", STATISTICS,
       (DIAGNOSTICS, "- gross, wear - wear_top)", "- gross, wear_top - wear)")),
    _m("cola de días redondeada hacia abajo", STATISTICS, (DIAGNOSTICS, "math.ceil(", "math.floor(")),
    _m("diagnóstico con corridas de otros precios", STATISTICS,
       (ANALYSIS, "if not is_complete(folder, files.json.stem, spec.identity(resolution)):", "if False:")),
    _m("diagnóstico con series que no concilian", STATISTICS, (ANALYSIS, "if not gap < 1e-6:", "if False:")),
    _m("anualización con días de 24 h", STATISTICS,
       (ANALYSIS, 'hours = tables[required[0]][["n_intervals"]] / 4.0',
        'hours = tables[required[0]][["n_intervals"]] * 0.0 + 24.0')),
    _m("prima de 15 min con signo invertido", STATISTICS,
       (ANALYSIS, "premium = take(fine, [span]) - base", "premium = base - take(fine, [span])")),
    # --- LEAR y LightGBM (4B.1)
    _m("con 24 h de desfase el modelo usa d-1", LEARNING,
       (FEATURES, "return 1 + math.ceil(info_lag_hours / HOURS)", "return 1")),
    _m("el objetivo entra como su propio rezago", LEARNING,
       (FEATURES, "sorted({gap, gap + 1, gap + 2,", "sorted({gap - 1, gap + 1, gap + 2,")),
    _m("d+1 usa la brecha de d", LEARNING,
       (LEARNED, "gap = position - (len(published.prices.filled) - 1)", "gap = self._gap")),
    _m("el ajuste semanal ve datos posteriores al lunes", LEARNING,
       (LEARNED, "self._models.refresh(self._as_of(history_df, refit_day(day, every)))",
        "self._models.refresh(self._as_of(history_df, day))")),
    _m("la otra barra es la misma barra", LEARNING,
       (LEARNED, "daily_prices(history_df, last, CROSS_COLUMN)", "daily_prices(history_df, last)")),
    _m("días posicionales tras el cambio de hora", LEARNING,
       (FEATURES, "observed[rows[keep], codes[keep] // minutes]",
        "observed[rows[keep], np.arange(keep.sum()) % observed.shape[1]]")),
    _m("hora faltante rellenada con cero", LEARNING,
       (FEATURES, "pd.DataFrame(observed).ffill().to_numpy()", "np.nan_to_num(observed)")),
    _m("smearing que promedia antes de invertir", LEARNING, (
        TRANSFORMS, "np.nanmean(self.inverse(np.asarray(predicted) + np.asarray(residuals)), axis=0)",
        "self.inverse(np.asarray(predicted) + np.nanmean(residuals, axis=0))")),
    _m("inversa ingenua rotulada como Duan", LEARNING,
       (LEARNED, 'smearing = self._config.transform == "asinh+duan"', "smearing = False")),
    _m("BIC sin castigo por variable", LEARNING, (LASSO, "+ np.log(n) * (path != 0.0)", "+ 0.0 * (path != 0.0)")),
    _m("validación cruzada que evalúa lo ajustado", LEARNING,
       (LASSO, "score += ((values[begin:end, None] - held @ path) ** 2).sum(axis=0)",
        "score += ((values[kept, None] - design[kept] @ path) ** 2).sum(axis=0)")),
    _m("18 de septiembre no es feriado", LEARNING,
       (HOLIDAYS, '2024: "07-16 08-15 09-18', '2024: "07-16 08-15 09-17')),
    _m("se ejecuta el pronóstico de d+1", EVALUATION,
       (FORECASTS, 'table[table["horizon_day"] == 0]', 'table[table["horizon_day"] == 1]')),
    _m("residuo con signo invertido", EVALUATION,
       (FORECASTS, "RESIDUAL: actual - forecast", "RESIDUAL: forecast - actual")),
    _m("huella que no mira el pronóstico", EVALUATION,
       (FORECASTS, "    digest.update(table[FORECAST].to_numpy(dtype=np.float64).tobytes())\n", "")),
    _m("despacho horario corrido un cuarto", EVALUATION,
       (MILP, "return np.repeat(np.asarray(power_mw, dtype=np.float64), 4)",
        "return np.roll(np.repeat(np.asarray(power_mw, dtype=np.float64), 4), 1)")),
    _m("Spearman de un pronóstico plano como dato faltante", EVALUATION,
       (METRICS, "np.where(unranked.to_numpy(), 0.0, value)", "value")),
    _m("el filtro de orden no descarta a nadie", EVALUATION,
       (SELECTION, "or test.p_value >= REJECTION_LEVEL", "or True")),
    _m("se elige por orden y no por neto", EVALUATION,
       (SELECTION, "net.sum(axis=0), -np.inf", "np.nanmean(skill, axis=0), -np.inf")),
    _m("2026 comparado consigo mismo", EVALUATION,
       (REGIME, "sampler(years[year])) for year in (2025, 2026))", "sampler(years[year])) for year in (2026, 2026))")),
    _m("la selección recibe el holdout", PIPELINE,
       (PIPELINE_CLI, "cells = load_markets(args, VALIDATION[1])", "cells = load_markets(args, HOLDOUT[1])")),
    _m("ensemble que ignora a LightGBM", PIPELINE,
       (PIPELINE_CLI, "[FORECAST] for path in sources]", "[FORECAST] for path in sources[:1]]")),
    _m("la configuración congelada no llega al pronóstico", PIPELINE,
       (PIPELINE_CLI, 'markets.items()}, "frozen_sha256": frozen.sha256,', "markets.items()},"),
       (PIPELINE_CLI, '"config": job.config and config_to_dict(job.config),', "")),
    _m("captura sobre el ingreso del techo", PIPELINE,
       (REPORT, "quotient(100.0 * own[NET], top[NET])", "quotient(100.0 * own[NET], top[GROSS])")),
    _m("baselines recortados a otros días", PIPELINE,
       (REPORT, 'pd.read_parquet(files.daily).set_index("date"), *HOLDOUT)',
        'pd.read_parquet(files.daily).set_index("date").shift(1, fill_value=0.0), *HOLDOUT)')),
    # --- Escenarios (4B.2)
    _m("4B.2: con 24 h los escenarios ven d-1", SCENARIO_TESTS,
       (SCENARIOS, "local_day_start_utc(day), info_lag_hours)", "local_day_start_utc(day), 0)"),
       (SCENARIOS, "day - publication_gap(info_lag_hours) * ONE_DAY", "day - ONE_DAY")),
    _m("4B.2: los escenarios ven el día que se decide", SCENARIO_TESTS,
       (SCENARIOS, "local_day_start_utc(day), info_lag_hours)", "local_day_start_utc(day + ONE_DAY), 0)"),
       (SCENARIOS, "day - publication_gap(info_lag_hours) * ONE_DAY", "day")),
    _m("4B.2: el error de d+1 se compara con el precio de d", SCENARIO_TESTS,
       (GENERATORS, "prices.position(issued.first_day) + issued.horizon + rows",
        "prices.position(issued.first_day) + rows")),
    _m("4B.2: un día incompleto dona su error", SCENARIO_TESTS,
       (GENERATORS, "return rows[known], actual[known]", "return rows, np.nan_to_num(actual)")),
    _m("4B.2: el estrato no filtra", SCENARIO_TESTS,
       (GENERATORS, "np.searchsorted(cuts, donors) == np.searchsorted(cuts, measure(today))",
        "donors >= donors.min()")),
    _m("4B.2: volatilidad medida como nivel", SCENARIO_TESTS,
       (GENERATORS, 'np.nanmean if stratum == "nivel" else np.nanstd', "np.nanmean")),
    _m("4B.2: feriados tratados como laborables", SCENARIO_TESTS,
       (GENERATORS, "same = is_non_working(days) == is_non_working([day])[0]",
        "same = np.array([d.weekday() >= 5 for d in days]) == (day.weekday() >= 5)")),
    _m("4B.2: elegir donantes mueve la esperanza", SCENARIO_TESTS,
       (GENERATORS, "(errors.mean(axis=0) - chosen.mean(axis=0))", "0.0")),
    _m("4B.2: cada hora toma el error de otro día", SCENARIO_TESTS,
       (GENERATORS, "chosen = errors[np.resize(order, size)]",
        "chosen = np.column_stack([np.roll(errors[np.resize(order, size), h], h) for h in range(HOURS)])")),
    _m("4B.2: el sorteo no depende de la fecha", SCENARIO_TESTS,
       (GENERATORS, "[config.seed, day.toordinal(), stream]", "[config.seed, stream]")),
    _m("4B.2: escenarios con precio negativo", SCENARIO_TESTS,
       (GENERATORS, "chosen.mean(axis=0)), 0.0))", "chosen.mean(axis=0)), -1e9))")),
    _m("4B.2: la media de d+1 ignora los errores", SCENARIO_TESTS,
       (GENERATORS, "today, day, whole, max(rows.size, 1)).mean(axis=0))",
        "today, day, whole, max(rows.size, 1)).mean(axis=0) * 0.0 + np.nan_to_num(today))")),
    _m("4B.2: cuantiles cruzados", SCENARIO_TESTS,
       (QUANTILES, "return np.sort(quantiles, axis=-1)", "return np.array(quantiles)")),
    _m("4B.2: todos los modelos ajustan la mediana", SCENARIO_TESTS, (QUANTILES, "alpha=level)", "alpha=0.5)")),
    _m("4B.2: corrección conformal con signo invertido", SCENARIO_TESTS,
       (GENERATORS, "out[hours] += shift", "out[hours] -= shift")),
    _m("4B.2: conformal con los días más antiguos", SCENARIO_TESTS,
       (GENERATORS, "rows[-config.conformal_days :], actual[-config.conformal_days :]",
        "rows[: config.conformal_days], actual[: config.conformal_days]")),
    _m("4B.2: una sola corrección para todo el día", SCENARIO_TESTS,
       (GENERATORS, "np.arange(HOURS) // hours", "np.arange(HOURS) // HOURS")),
    _m("4B.2: sin cola sobre el último cuantil", SCENARIO_TESTS,
       (GENERATORS, "+ excess * np.log((1.0 - last) / (1.0 - probability[tail]))[:, None]",
        "+ 0.0 * np.log((1.0 - last) / (1.0 - probability[tail]))[:, None]")),
    _m("4B.2: Schaake pierde el orden de los días", SCENARIO_TESTS,
       (GENERATORS, "out[shuffled] = np.take_along_axis", "out[:] = np.take_along_axis")),
    _m("4B.2: la mezcla es un solo generador", SCENARIO_TESTS,
       (GENERATORS, '"mezcla": config.size // 2}', '"mezcla": config.size}')),
    _m("4B.2: el motor recibe los escenarios de ayer", SCENARIO_TESTS,
       (SCENARIOS, "self._paths[(day - self._first_day).days]", "self._paths[(day - self._first_day).days - 1]")),
    _m("4B.2: huella que no mira las trayectorias", SCENARIO_TESTS,
       (SCENARIOS, "for values in (book.paths, book.next_mean):", "for values in (book.next_mean,):")),
    # --- Puntajes, riesgo y reglas (4B.2)
    _m("4B.2: CRPS sin premiar la dispersión", SCENARIO_TESTS, (SCORES, ".mean(axis=1) - spread)", ".mean(axis=1))")),
    _m("4B.2: pinball con el nivel invertido", SCENARIO_TESTS,
       (SCORES, "np.where(gap >= 0.0,", "np.where(gap < 0.0,")),
    _m("4B.2: PIT sin repartir los empates", SCENARIO_TESTS, (SCORES, "draw * (ties + 1.0)", "0.0 * draw * ties")),
    _m("4B.2: CVaR de los mejores días", SCENARIO_TESTS,
       (RISK, "-top_sum(-np.asarray(values, dtype=np.float64), [limit], counts)[:, 0] / limit",
        "top_sum(np.asarray(values, dtype=np.float64), [limit], counts)[:, 0] / limit")),
    _m("4B.2: P5 medido desde arriba", SCENARIO_TESTS,
       (RISK, "drawn >= level * drawn[:, -1:] - 1e-9", "drawn >= (1.0 - level) * drawn[:, -1:] - 1e-9")),
    _m("4B.2: gana el menor CRPS aunque sea ruido", SCENARIO_TESTS,
       (RULES, "test is None or test.mean <= 0.0 or test.p_value >= REJECTION_LEVEL", "option == best")),
    _m("4B.2: el codo solo mira el riesgo", SCENARIO_TESTS, (RULES, " + (net - net[-1]) / cost", "")),
    _m("4B.2: la selección recibe el holdout", STOCHASTIC_PIPELINE,
       (STOCHASTIC_CLI, "markets, cells = load_markets(args, VALIDATION[1])",
        "markets, cells = load_markets(args, HOLDOUT[1])")),
    # --- Despacho con CVaR (4B.2)
    _m("4B.2: desvíos con signo de pérdida", STOCHASTIC,
       (PLANNER, "= scenarios - scenarios.mean(axis=0)", "= scenarios.mean(axis=0) - scenarios")),
    _m("4B.2: la cola es el nivel", STOCHASTIC, (PLANNER, "tail=1.0 - self._risk.level", "tail=self._risk.level")),
    _m("4B.2: escenarios que no promedian el precio", STOCHASTIC,
       (PLANNER, ".max() > MEAN_TOL_USD_MWH", ".max() > np.inf")),
    _m("4B.2: el CVaR suma en vez de promediar", STOCHASTIC,
       (BACKENDS, "p.risk_weight / (p.tail * S)", "p.risk_weight / p.tail")),
    _m("4B.2: riesgo sin duración del intervalo", STOCHASTIC,
       (BACKENDS, "gain = sp.csr_matrix(dt * p.price_deviation)",
        "gain = sp.csr_matrix(2.0 * dt * p.price_deviation)")),
    _m("4B.2: con escenarios no se hereda el reparto por tramos", STOCHASTIC,
       (POLICIES, "state.net_power_mw, state.memory, paths", "state.net_power_mw, None, paths")),
    _m("4B.2: la aversión no llega al optimizador", STOCHASTIC,
       (RUNS, "DayAheadPlanner(battery, degradation, risk=spec.risk())", "DayAheadPlanner(battery, degradation)")),
    _m("4B.2: la identidad no guarda la aversión", STOCHASTIC,
       (SCENARIOS, "return {**super().identity(resolution), **risk}", "return {**super().identity(resolution)}")),
    # --- Informe (4B.2)
    _m("4B.2: diferencias con signo invertido", STOCHASTIC_PIPELINE,
       (STOCHASTIC_REPORT, "value - other, replicas - others", "other - value, others - replicas")),
    _m("4B.2: el CVaR 90 informado es el 95", STOCHASTIC_PIPELINE,
       (STOCHASTIC_REPORT, "tail_mean(per_mw, 0.10, drawn)", "tail_mean(per_mw, 0.05, drawn)")),
    _m("4B.2: ablación liquidada al desgaste creído", SCENARIO_TESTS,
       (CHECKS, "settle(market, dispatch, battery, spec.degradation())",
        "settle(market, dispatch, battery, believed.degradation())")),
    _m("4B.2: pendiente de lo previsto sobre lo real", STOCHASTIC_PIPELINE,
       (STOCHASTIC_REPORT, "np.nansum(ahead * seen, axis=1), np.nansum(ahead**2, axis=1)",
        "np.nansum(ahead * seen, axis=1), np.nansum(seen**2, axis=1)")),
    _m("4B.2: nivel y forma intercambiados", SCENARIO_TESTS,
       (CHECKS, "shape[FORECAST] - _day_mean(shape) + _day_mean(level)",
        "shape[FORECAST] - _day_mean(level) + _day_mean(shape)")),
    _m("4B.2: diferenciales escalados que mueven la media", SCENARIO_TESTS,
       (CHECKS, "np.maximum(mean + factor * (table[FORECAST] - mean), 0.0)",
        "np.maximum(factor * table[FORECAST], 0.0)")),
    # --- Nowcast intradiario (4B.3)
    _m("4B.3: el nowcast ve el cuarto que despacha", CONTROL,
       (INTRADAY, "positions - 1 - self.lag_quarters", "positions - self.lag_quarters")),
    _m("4B.3: el desfase no llega al nowcast", CONTROL,
       (INTRADAY, "positions - 1 - self.lag_quarters", "positions - 1")),
    _m("4B.3: rige un day-ahead aún no publicado", CONTROL,
       (INTRADAY, "(into_day >= self.lag_quarters)", "(into_day >= 0)")),
    _m("4B.3: residuo contra la otra versión del day-ahead", CONTROL,
       (INTRADAY, "np.where(version == 0, *pair)", "np.where(version == 1, *pair)")),
    _m("4B.3: el decaimiento se ajusta con el holdout", CONTROL,
       (INTRADAY, "np.arange(prices.size) < known, prices, np.nan", "np.arange(prices.size) >= 0, prices, np.nan"),
       (INTRADAY, "np.arange(max(known - horizon + 1, 0))", "np.arange(prices.size - horizon + 1)")),
    _m("4B.3: phi sin contar el desfase", CONTROL,
       (INTRADAY, "age = np.array(HORIZONS) + base.lag_quarters", "age = np.array(HORIZONS)")),
    _m("4B.3: nivel y pico intercambiados", CONTROL,
       (INTRADAY, "[observed.level, observed.last - observed.level]",
        "[observed.last - observed.level, observed.level]")),
    _m("4B.3: nowcast negativo", CONTROL,
       (INTRADAY, "np.maximum(path + correction, 0.0)", "path + correction")),
    _m("4B.3: LightGBM se ajusta con lo que va a pronosticar", CONTROL,
       (NOWCAST, "int(starts[refit_day]) - base.lag_quarters", "int(starts[days[1] + 1])")),
    _m("4B.3: el objetivo no descuenta la corrección lineal", CONTROL,
       (NOWCAST, "self.base.ahead(positions, horizon) - self.linear[positions, column]",
        "self.base.ahead(positions, horizon) - 0.0 * self.linear[positions, column]")),
    _m("4B.3: usa el residuo de un día aún no publicado", CONTROL,
       (NOWCAST, "-(-(target - self._seen[positions]) // DAY_QUARTERS) * DAY_QUARTERS",
        "np.full(positions.size, DAY_QUARTERS)")),
    # --- Horizonte móvil (4B.3)
    _m("4B.3: el bloque horario suma sus cuartos", CONTROL,
       (RECEDING, "padded[near:].reshape(-1, QUARTERS).mean(axis=1)",
        "padded[near:].reshape(-1, QUARTERS).sum(axis=1)")),
    _m("4B.3: sin desempate entre horas iguales", CONTROL,
       (RECEDING, "TIE_BREAK: Final[float] = 1e-3", "TIE_BREAK: Final[float] = 0.0")),
    _m("4B.3: hereda la energía en el tramo más caro", CONTROL,
       (RECEDING, "start + cheapest_first(self._costs.caps_mwh - start, charge)",
        "start + cheapest_first((self._costs.caps_mwh - start)[::-1], charge)[::-1]")),
    _m("4B.3: el control protege la cola equivocada", CONTROL,
       (RECEDING, "padded[:, grid.first :] = scenarios - price[:steps]",
        "padded[:, grid.first :] = price[:steps] - scenarios")),
    _m("4B.3: el horizonte termina hoy", CONTROL,
       (ENGINE, 'stop = position + 1 if cadence == "interval" else horizon',
        'stop = position + 1 if cadence == "interval" else end')),
    _m("4B.3: el reactivo ignora el desgaste", CONTROL,
       (POLICIES, "self._cycle_cost = costs.c_cell_usd_per_mwh +",
        "self._cycle_cost = 0.0 * costs.c_cell_usd_per_mwh +")),
    _m("4B.3: el reactivo repone al precio alto", CONTROL,
       (POLICIES, "worth = sell - low / battery.eta_charge", "worth = sell - high / battery.eta_charge")),
    # --- Escenarios centrados (4B.3)
    _m("4B.3: dona el día en curso", CONTROL,
       (CENTRED, "np.flatnonzero(self._whole[:today] & published)", "np.flatnonzero(self._whole[: today + 1])")),
    _m("4B.3: escenarios sin centrar", CONTROL,
       (CENTRED, "paths + (nowcast - paths.mean(axis=0))", "paths + 0.0 * (nowcast - paths.mean(axis=0))")),
    _m("4B.3: errores de otra hora de decisión", CONTROL,
       (CENTRED, "self._errors[known, slots[0]][:, slots]", "self._errors[known, 0][:, slots]")),
    # --- Selección, identidad e informe (4B.3)
    _m("4B.3: gana la opción menos rentable", CONTROL,
       (CONTROL_RULES, "simplest_not_worse(-np.asarray(nets))", "simplest_not_worse(np.asarray(nets))")),
    _m("4B.3: la selección recibe el holdout", CONTROL_PIPELINE,
       (CONTROL_CLI, "    markets = load_markets(args, VALIDATION[1])",
        "    markets = load_markets(args, HOLDOUT[1])")),
    _m("4B.3: la identidad no guarda el pronóstico", CONTROL_PIPELINE,
       (CONTROL_CLI, "market.sha256, forecast_sha256=sha256,", 'market.sha256, forecast_sha256="",')),
    _m("4B.3: telemetría con signo invertido", CONTROL_PIPELINE,
       (CONTROL_REPORT, "difference(study, measured, current, late)", "difference(study, measured, late, current)")),
    _m("4B.3: captura contra el techo horario", CONTROL_PIPELINE,
       (CONTROL_REPORT, "def ceiling_of(key: Key, name: str = CEILING)",
        "def ceiling_of(key: Key, name: str = CEILING_1H)")),
    _m("4B.3: riesgo-retorno con el CVaR sin cambiar de signo", CONTROL_PIPELINE,
       (CONTROL_REPORT, '("neto_por_cvar90", "cvar90_usd_mw_dia", -1.0)',
        '("neto_por_cvar90", "cvar90_usd_mw_dia", 1.0)')),
    _m("4B.3: riesgo-retorno anual en vez de diario", CONTROL_PIPELINE,
       (CONTROL_REPORT, "np.asarray(net) * 24.0 / HOURS_PER_YEAR", "np.asarray(net) * 1.0")),
    _m("4B.3: EVPI medido desde el ensemble", CONTROL_PIPELINE,
       (CONTROL_REPORT, "base = study.series(NET, (node, rrep, 0, NEUTRAL))",
        "base = study.series(NET, (node, rrep, 0, ENSEMBLE))")),
    # --- Evaluación financiera (Fase 5)
    _m("Fase 5: el flujo descuenta también el desgaste", FINANCE,
       (FINANCE_FLOWS, "    arbitrage = gross * volume",
        "    arbitrage = (gross - life * plan.replacement_usd_kwh * KWH_PER_MWH * duration_h(battery)) * volume")),
    _m("Fase 5: USD/kWh a USD/kW con otra duración", FINANCE,
       (FINANCE_RULES, "self.energy_usd_kwh * duration_h(battery)", "self.energy_usd_kwh * 2.0")),
    _m("Fase 5: acepta un CAPEX de otra duración", FINANCE,
       (FINANCE_RULES, "    if declared != modelled:", "    if False:")),
    _m("Fase 5: potencia por horas nominales", FINANCE,
       (FINANCE_RULES, "return usable * battery.eta_discharge /", "return battery.capacity_mwh /")),
    _m("Fase 5: potencia sin ajuste a la demanda", FINANCE,
       (FINANCE_RULES, "* self.availability\n                     * self.demand_adjustment)", "* self.availability)")),
    _m("Fase 5: la tasa de impuesto nueva parte un año después", FINANCE,
       (FINANCE_RULES, 'side="right") - 1]', 'side="left") - 1]')),
    _m("Fase 5: 2026S2 como caso central", FINANCE,
       (FINANCE_RULES, 'if central.get("regimen") == "2026S2":', "if False:")),
    _m("Fase 5: anualiza con días de 24 horas", FINANCE,
       (FINANCE_PROFILES, "per_mw = HOURS_PER_YEAR / hours /", "per_mw = HOURS_PER_YEAR / (24.0 * len(days)) /")),
    _m("Fase 5: haircut al revés", FINANCE,
       (FINANCE_PROFILES, "haircut * one + (1.0 - haircut) * other", "(1.0 - haircut) * one + haircut * other")),
    _m("Fase 5: vida consumida con otro R_rep", FINANCE_PIPELINE,
       (FINANCE_PROFILES, "/ (replacement_usd_mwh * battery.capacity_mwh)", "/ (1e5 * battery.capacity_mwh)")),
    _m("Fase 5: la batería nueva no se gasta el resto del año", FINANCE,
       (FINANCE_BATTERY, "age = np.maximum(end - new, 0.0)", "age = np.where(new > 0.0, 0.0, end)")),
    _m("Fase 5: el calendario no degrada", FINANCE,
       (FINANCE_BATTERY, "life * plan.soh_loss_per_life + plan.calendar_loss", "life * plan.soh_loss_per_life")),
    _m("Fase 5: la ampliación no recupera toda la capacidad", FINANCE,
       (FINANCE_BATTERY, "np.maximum(1.0 - (size * soh)", "np.maximum(0.9 - (size * soh)")),
    _m("Fase 5: sin escudo por depreciación", FINANCE,
       (FINANCE_FLOWS, "tax_paid(operating + residual - depreciation,", "tax_paid(operating + residual,")),
    _m("Fase 5: deprecia desde el año de la compra", FINANCE,
       (FINANCE_FLOWS, "expense = (total - before)[..., :-1] / life", "expense = (total - before)[..., 1:] / life")),
    _m("Fase 5: las pérdidas no se arrastran", FINANCE,
       (FINANCE_FLOWS, "            loss = np.maximum(-base, 0.0)", "            loss = np.zeros_like(base)")),
    _m("Fase 5: el año 0 también se descuenta", FINANCE,
       (FINANCE_FLOWS, "-np.arange(np.shape(free)[-1], dtype=np.float64))",
        "-np.arange(1, np.shape(free)[-1] + 1, dtype=np.float64))")),
    _m("Fase 5: payback en el primer cruce", FINANCE,
       (FINANCE_FLOWS, "last = int(negative[-1])", "last = int(np.flatnonzero(total >= 0.0)[0]) - 1")),
    _m("Fase 5: el valor residual se recupera completo", FINANCE,
       (FINANCE_FLOWS, "plan.residual_realization * (state.remaining", "1.0 * (state.remaining")),
    _m("Fase 5: el muestreo doble es el simple", FINANCE,
       (FINANCE_RISK, '    if sampling == "simple":', "    if True:")),
    _m("Fase 5: el tornado no mueve el pago por potencia", FINANCE,
       (FINANCE_RISK, "paid *= new / float(getattr(old, field))", "paid *= 1.0")),
    _m("Fase 5: capital de trabajo con desgaste", FINANCE,
       (FINANCE_RISK, "    cash = gross - fixed_usd_day", "    cash = net - fixed_usd_day")),
    _m("Fase 5: acepta corridas de otra batería", FINANCE_PIPELINE,
       (FINANCE_REPORT, 'if any(identity["battery"][name] != getattr(battery, name) for name in physical):',
        "if False:")),
    _m("Fase 5: telemetría medida contra el MPC de 1 h", FINANCE_PIPELINE,
       (FINANCE_REPORT, "evaluation.project(node, DAY_AHEAD, regime)._replace",
        "evaluation.project(node, HOURLY_DELAY, regime)._replace")),
    _m("Fase 5: imprime un carácter que Windows no redirige", FINANCE_PIPELINE,
       (FINANCE_REPORT, '"VPN adicional, MUSD"', '"\u0394VPN, MUSD"')),
)


class Outcome(NamedTuple):
    """Resultado de correr la suite sobre una copia."""

    code: Optional[int]
    detail: str
    seconds: float


def mutate(folder: Path, mutant: Mutant) -> None:
    """Aplica una mutación en ``folder``.

    Raises:
        ValueError: El texto original no está exactamente una vez.
        SyntaxError: El resultado no es Python válido.
    """
    for name, original, replacement in mutant.edits:
        path = folder / name
        text = path.read_text(encoding="utf-8")
        if text.count(original) != 1:
            raise ValueError(f"{mutant.name}: en {name} aparece {text.count(original)} veces, no una: {original}")
        text = text.replace(original, replacement)
        ast.parse(text, name)
        path.write_text(text, encoding="utf-8")


def run_suite(files: Sequence[str], mutant: Optional[Mutant] = None) -> Outcome:
    """Corre ``files`` en una copia del repo, con la mutación o sin ninguna (control)."""
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="mut4a_", ignore_cleanup_errors=True) as name:
        folder = Path(name)
        for part in ("src", "scripts", "tests", "configs"):
            shutil.copytree(ROOT / part, folder / part, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(ROOT / "pyproject.toml", folder)
        if mutant is not None:
            try:
                mutate(folder, mutant)
            except (ValueError, SyntaxError) as exc:
                return Outcome(None, str(exc), time.perf_counter() - started)
        command = [sys.executable, "-m", "pytest", "-q", "-W", "error", "--tb=no", "-p", "no:cacheprovider",
                   f"--basetemp={folder / 'tmp'}", *(["-x"] if mutant else []), *files]
        environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
        try:
            result = subprocess.run(command, cwd=folder, env=environment, capture_output=True, encoding="utf-8",
                                    errors="replace", timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return Outcome(None, f"no terminó en {TIMEOUT_S} s", time.perf_counter() - started)
    failed = re.search(r"^(?:FAILED|ERROR) (?:tests[\\/])?(\S+)", result.stdout, re.MULTILINE)
    lines = [line for line in (result.stdout + result.stderr).splitlines() if line.strip()]
    detail = failed.group(1) if failed else (lines[-1] if lines else "sin salida")
    return Outcome(result.returncode, detail, time.perf_counter() - started)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """0 si el control pasa y se detectan todas las mutaciones; 1 si no."""
    parser = argparse.ArgumentParser(description="Mutaciones de la Fase 4A.")
    parser.add_argument("--jobs", type=int, default=6, help="Copias en paralelo (defecto %(default)s).")
    parser.add_argument("--only", nargs="+", help="Solo las mutaciones cuyo nombre contiene alguno de estos textos.")
    args = parser.parse_args(argv)
    chosen = [m for m in MUTANTS if not args.only or any(text in m.name for text in args.only)]
    outcomes: Dict[str, Outcome] = {}
    with ThreadPoolExecutor(max(args.jobs, 1)) as pool:
        control = [pool.submit(run_suite, [path]) for path in SUITE]
        futures = {
            pool.submit(run_suite, sorted(SUITE, key=lambda path: path != mutant.first), mutant): mutant.name
            for mutant in chosen
        }
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                name, outcome = futures[future], future.result()
                outcomes[name] = outcome
                verdict = "INVÁLIDA" if outcome.code not in (0, 1) else "detectada" if outcome.code else "NO DETECTADA"
                print(f"[{done:>2}/{len(chosen)}] {verdict:<13}{name:<46}{outcome.detail}  ({outcome.seconds:.0f} s)",
                      flush=True)
        except KeyboardInterrupt:
            pool.shutdown(wait=False, cancel_futures=True)  # las copias en curso terminan y se borran
            raise
        clean = [future.result() for future in control]
    passes = all(outcome.code == 0 for outcome in clean)
    caught = sum(outcome.code == 1 for outcome in outcomes.values())
    print(f"\nControl sin mutar: {'pasa' if passes else 'FALLA'}")
    for path, outcome in zip(SUITE, clean):
        print(f"  {path:<32}{outcome.detail}")
    print(f"Mutaciones detectadas: {caught} de {len(chosen)}")
    return 0 if passes and caught == len(chosen) else 1


if __name__ == "__main__":
    raise SystemExit(main())
