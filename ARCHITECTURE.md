# ARCHITECTURE — sen-bess-stochastic-arbitrage

Motor cuantitativo para evaluar estrategias de arbitraje de energía con BESS en el
Sistema Eléctrico Nacional (SEN) de Chile, usando costos marginales (CMg) horarios
del Coordinador Eléctrico Nacional (CEN).

## Reglas de ingeniería

1. Módulos pequeños y desacoplados, tipado estático (`typing`), docstrings concisos.
2. **Cero look-ahead bias**: toda decisión o pronóstico en la hora `t` solo usa
   información con timestamp `<= t-1`. Solo el Oráculo MILP (cota superior teórica)
   ve el futuro, y está marcado explícitamente como no implementable.
3. Optimización con `Pyomo` + `highspy` (HiGHS) como solver por defecto.

## Estructura

```
sen-bess-stochastic-arbitrage/
├── data/
│   ├── raw/            # CMg crudos del CEN (CSV/XLSX), inmutables
│   └── processed/      # series horarias limpias en .parquet
├── src/
│   ├── data/           # ingesta y limpieza -> parquet
│   ├── physics/        # BatteryBESS (dinámica de SoC, límites, degradación)
│   ├── forecasting/    # escenarios probabilísticos de CMg a 24 h
│   ├── optimization/   # Oráculo MILP, baseline de percentiles, MPC estocástico
│   └── backtest/       # simulador rolling-horizon y métricas financieras
└── tests/              # suite pytest
```

## Flujo de datos

```
data/raw/*.csv|xlsx
      │  (src/data: ingesta, normalización de timezone, huecos, outliers)
      ▼
data/processed/cmg_<barra>.parquet      índice horario tz-aware, columna cmg_usd_mwh
      │
      ├───────────────────────────────┐
      ▼                               ▼
src/forecasting                  src/optimization.oracle
(info <= t-1 -> N escenarios     (MILP con CMg real de todo el
 de CMg para t..t+23)             horizonte: cota superior, sin
      │                           look-ahead permitido en producción)
      ▼
src/optimization
  ├─ percentile_baseline  (umbrales de carga/descarga por percentiles históricos)
  └─ stochastic_mpc       (Pyomo+HiGHS, escenarios -> primera acción)
      │   consulta restricciones a
      ▼
src/physics.BatteryBESS   (step / check_constraints / ciclos / degradación)
      ▲
      │
src/backtest
  rolling-horizon: en cada t -> forecast(t-1) -> decisión -> battery.step(CMg real t)
  -> ledger (ingresos, costo degradación, ciclos) -> métricas financieras
```

## Contratos entre módulos

| Módulo | Entrada | Salida |
|---|---|---|
| `data` | archivos CEN en `data/raw/` | `DataFrame` horario `cmg_usd_mwh` en parquet |
| `physics` | acción `(charge_mw, discharge_mw, dt_h)` | `StepResult` + estado de SoC |
| `forecasting` | serie CMg con timestamps `<= t-1` | matriz `(n_escenarios, 24)` + probabilidades |
| `optimization` | escenarios (o CMg real en el oráculo), estado de `BatteryBESS` | plan de potencias; solo la primera acción se ejecuta |
| `backtest` | serie procesada, forecaster, estrategia, batería | ledger horario y métricas (ingreso neto, ciclos, % del oráculo, Sharpe, drawdown) |

## Garantía anti look-ahead

* El backtester entrega al forecaster y a la estrategia una vista truncada
  `series.loc[:t-1h]`; nunca el DataFrame completo.
* El CMg de la hora `t` solo se usa para liquidar la acción ya decidida.
* Los parámetros estadísticos (percentiles, ajustes de modelos) se calculan sobre
  ventanas que terminan en `t-1`.
* Los tests de `backtest` incluirán una prueba que perturba datos futuros y verifica
  que las decisiones pasadas no cambian.

## Estado de implementación

| Fase | Contenido | Estado |
|---|---|---|
| 1 | Estructura, `physics/battery.py`, `tests/test_battery.py` | **Completada** |
| 2 | `data`: ingesta y limpieza a parquet | Pendiente |
| 3 | `optimization`: oráculo MILP y baseline de percentiles | Pendiente |
| 4 | `forecasting` + MPC estocástico | Pendiente |
| 5 | `backtest` y métricas financieras | Pendiente |
