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
│   ├── battery/        # rainflow ASTM E1049-85 (conteo de ciclos, sin solver)
│   ├── forecasting/    # escenarios probabilísticos de CMg a 24 h
│   ├── optimization/   # Oráculo MILP, baseline de percentiles, MPC estocástico
│   └── backtest/       # simulador rolling-horizon y métricas financieras
├── scripts/            # utilidades de línea de comandos (fetch_sample, download_history, run_oracle_benchmark)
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

## Ingesta API v4 (15 min)

```
API v4 --(bloques de 7 días)--> data/raw/api_cache/<barra>/<inicio>_<fin>.json
   -> api_records_to_canonical_df -> data/processed/<barra>_15min.parquet
   -> resample_15min_to_hourly    -> data/processed/<barra>_1h.parquet
                                     data/processed/<barra>_audit.json
```

* `expected_freq` (`"1h"` por defecto, o `"15min"`) en validación, Parquet y diagnóstico;
  `freq` en `CausalPriceView`.
* `version` -> `cmg_status`: `REAL-DEF`=`R`, `REAL-PRE`=`P`, `EN LINEA`=`E`; imputado=`UNKNOWN`.
* Hora repetida de otoño: si la API trae una sola pasada se supone que es la primera; la
  segunda se imputa con ffill marcado o se rechaza. Otros huecos se rechazan salvo permiso
  explícito (`--max-gap-hours`).
* Un día nunca mezcla definitivo y preliminar. `--refresh-preliminary` renueva la caché
  cuando se publica el definitivo.
* `online-8b` conserva el nombre `valor`: su unidad y su huso horario no están confirmados.

## Física del BESS

`SoC[t+1] = SoC[t]·(1 - σ·dt) + η_c·P_c·dt - (P_d/η_d + P_aux)·dt`, con
`P_net = P_d - P_c`. El MILP debe replicar esta ecuación y las mismas restricciones:

* `soc_min` es límite duro; con `σ` o `P_aux` > 0 puede exigir una carga mínima.
* `soc_floor_mwh` (reserva) limita solo la descarga; no obliga a recargar.
* La rampa usa la última `P_net` aplicada (0 MW tras `reset`). Si es incompatible con
  el SoC, `step` lanza error en ambos modos en vez de violar una restricción.

## Oráculo y degradación

```
physics.BatteryBESS (límites, eficiencias, pérdidas) ─┐
optimization.DegradationConfig (Phi, R, modo) ────────┼─> dispatch_problem ─> backends
data: serie canónica 15 min o 1 h ────────────────────┘    (arreglos)       pyomo | highspy
                                                                  │
            battery.rainflow (ex-post) <─ auditoría y OracleResult <┘
```

* `physics` simula la batería; `battery` solo cuenta ciclos y no depende de solver.
* `pyomo` es el backend por defecto; `highspy` arma la misma matriz de forma dispersa.
* El costo PWL es la cuerda de una función convexa: acota por arriba a rainflow. Con
  frontera cíclica la igualdad exige contar la serie como periódica (`periodic=True`).
* La degradación del oráculo sale de `DegradationConfig`, no de
  `BatteryBESS.degradation_cost_usd_per_mwh`.
* El oráculo ve el futuro: es una cota, nunca una estrategia de backtest.

## Garantía anti look-ahead

* **Hora de operación ≠ hora de publicación.** `CausalPriceView` filtra por hora de
  operación. El CMg real se publica con rezago, así que sirve para liquidar, pero no
  puede suponerse conocido en `t-1`; el conjunto de información debe usar CMg online
  y CMg programado (PCP/PID) según su hora de publicación.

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
| 2 | `data`: `schema`, `cen_loader`, `diagnostics`, `tests/test_data.py` | **Completada** |
| 2.5 | Hooks VPP en `physics`, `data/cen_api.py` (SIP v4), `scripts/fetch_sample.py` | **Completada** |
| 2.6 | Resolución de 15 min, API v4 verificada, `scripts/download_history.py` | **Completada** |
| 3 | `battery/rainflow.py`, `optimization` (degradación PWL y oráculo MILP), `scripts/run_oracle_benchmark.py` | **Completada** |
| 3b | `optimization`: baseline de percentiles | Pendiente |
| 4 | `forecasting` + MPC estocástico | Pendiente |
| 5 | `backtest` y métricas financieras | Pendiente |
