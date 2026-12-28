# ARCHITECTURE — sen-bess-stochastic-arbitrage

Motor cuantitativo para evaluar estrategias de arbitraje de energía con BESS en el
Sistema Eléctrico Nacional (SEN) de Chile, usando costos marginales (CMg) de 15 minutos
del Coordinador Eléctrico Nacional (CEN). El resumen y los resultados están en `README.md`.

## Reglas de ingeniería

1. Módulos pequeños y desacoplados, tipado estático (`typing`), docstrings concisos.
2. **Cero look-ahead bias**: toda decisión o pronóstico en la hora `t` solo usa
   información con timestamp `<= t-1`. Solo el Oráculo MILP (cota superior teórica)
   ve el futuro, y está marcado explícitamente como no implementable.
3. Optimización con `Pyomo` + `highspy` (HiGHS) como solver por defecto.

## Estructura

```
sen-bess-stochastic-arbitrage/
├── configs/            # supuestos financieros y regulatorios de la Fase 5, con unidad, estado y fuente
├── docs/figures/       # las cinco figuras del README; lo único que se publica de results/
├── data/
│   ├── raw/            # CMg crudos del CEN (CSV/XLSX), inmutables
│   └── processed/      # series horarias limpias en .parquet
├── src/
│   ├── data/           # ingesta y limpieza -> parquet
│   ├── physics/        # BatteryBESS (dinámica de SoC, límites, degradación)
│   ├── battery/        # rainflow ASTM E1049-85 (conteo de ciclos, sin solver)
│   ├── forecasting/    # pronósticos de CMg: por slot local (4A), LEAR y LightGBM (4B.1), escenarios (4B.2),
│   │                   #   nowcast intradiario (4B.3)
│   ├── optimization/   # Oráculo MILP, planificador day-ahead con CVaR y horizonte móvil a 15 min
│   ├── backtest/       # motor walk-forward causal, liquidación, métricas, corridas guardadas e inferencia
│   └── finance/        # supuestos, perfiles observados, plan de la batería, flujos de caja y riesgo (5)
├── scripts/            # línea de comandos: fetch_sample, download_history, run_oracle_benchmark,
│                       #   run_phase4a_baselines, run_phase4a_mutations, analyze_phase4a_diagnostics
│                       #   (dibuja con phase4a_figures), run_phase4b1 (usa analyze_phase4b1,
│                       #   analyze_phase4b1_regime y phase4b1_figures), run_phase4b2, run_phase4b3 y
│                       #   run_phase5 (cada uno con su analyze_* y su *_figures)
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
  ├─ day_ahead            (el MILP del oráculo sobre un pronóstico de 48 h)
  └─ receding             (el mismo problema re-resuelto cada 15 min -> primera acción)
      │   consulta restricciones a
      ▼
src/physics.BatteryBESS   (step / check_constraints / ciclos / degradación)
      ▲
      │
src/backtest
  walk-forward: en cada decisión -> historia publicada -> pronóstico -> plan -> battery.step
  -> ledger (ingresos, costo degradación, ciclos) -> métricas financieras
      │   series diarias guardadas
      ▼
src/finance               (con configs/phase5_finance.yaml -> flujo de caja, VPN, TIR y riesgo)
```

## Contratos entre módulos

| Módulo | Entrada | Salida |
|---|---|---|
| `data` | archivos CEN en `data/raw/` | `DataFrame` horario `cmg_usd_mwh` en parquet |
| `physics` | acción `(charge_mw, discharge_mw, dt_h)` | `StepResult` + estado de SoC |
| `forecasting` | instante de decisión, horizonte e historia ya truncada | un CMg por intervalo (4A, 4B.1); 100 trayectorias equiprobables del día (4B.2) |
| `optimization` | pronóstico (o CMg real en el oráculo), estado de `BatteryBESS` | plan de potencias; solo se ejecuta el tramo hasta la próxima decisión |
| `backtest` | serie procesada, estrategia, batería | despacho, ledger por intervalo y por día, métricas (neto, ciclos, % del oráculo, drawdown) |
| `finance` | series diarias guardadas, supuestos en YAML | flujo de caja anual, VPN, TIR, puntos de equilibrio, tornado y simulación |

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

## Baselines causales walk-forward (Fase 4A)

```
data: serie canónica 15 min (la de 1 h es la media de sus cuartos)
  │
  ▼
backtest.walk_forward ── visible_history: solo timestamp < decisión - info_lag_hours
  │      ├─ ForecastMilpPolicy    pronóstico -> MILP de 48 h (optimization.day_ahead) -> ejecuta d
  │      ├─ QuantileRulePolicy    dow_4w contra Q25/Q75 de d-28..d-1                  -> ejecuta d
  │      └─ ReactiveLagPolicy     pi_{t-1} contra esos cuantiles                      -> ejecuta un intervalo
  ▼
physics.BatteryBESS (el SoC pasa de un día al siguiente; nunca se reinicia)
  ▼
backtest.settlement: precio realizado, factibilidad por paso, un solo rainflow y conciliación < 1e-6 USD
  ▼
backtest.run_store -> results/phase4a/<base>{.json, .csv, _daily.parquet, _dispatch.parquet}
```

* **Agregar un modelo:** un objeto con `name` y `predict(decision_ts, target_timestamps, history_df)`. Si es
  un baseline fijo, su entrada en `BASELINES` y su caso en `build_policy` (`backtest/baseline_runs.py`); si se
  ajusta con datos, se pasa como `forecaster` a `run_and_save`, como hace la Fase 4B.1. El motor, la
  liquidación y la persistencia no cambian.
* **Alineación:** los días pasados se proyectan por `(hora, minuto, fold)`, no por posición. Un día
  de 92 cuartos no tiene 00:00-00:45: si un objetivo lo necesita, lo aportan los demás donantes o el
  día previo más cercano que lo tenga.
* **Desfase de publicación:** solo donan días locales publicados completos, y los que faltan no se
  reemplazan por otros más antiguos. Con 24 h:

  | Modelo | Días que usa |
  |---|---|
  | `sma_7d` | **6 días**, `d-7..d-2`; no 7 (`d-8..d-2`). Falta siempre el día de la semana de `d-1` |
  | `persist_d1` | el último publicado, `d-2` |
  | cuantiles de `rule_quantile_28d` y `reactive_lag1` | 27 días, `d-28..d-2` |
  | `persist_d7`, `dow_4w` | los mismos que sin desfase |

  Por eso la pérdida de `sma_7d` entre 0 y 24 h mezcla el desfase con promediar un día menos.
* **Error de pronóstico:** `rule_quantile_28d` decide con el pronóstico de `dow_4w` y no emite uno propio:
  `mae`, `rmse` y `wape` quedan en `null` (`—` en la tabla). La señal que usó sigue en `forecast_usd_mwh`. El
  error de `reactive_lag1` es el de su señal, el último precio publicado, y no se compara con los day-ahead.
* **Techo:** `oracle_48h_oos` es el mismo motor con previsión perfecta. Reproduce a
  `solve_rolling_oracle` donde las ventanas coinciden; tras un cambio de hora no lo hacen, porque
  aquel avanza 24 h UTC y este por día local.
* **Fronteras:** las corridas por MILP terminan en el SoC inicial. Las dos reglas terminan donde
  queden (`soc_end_mwh`), por lo que en rangos de pocos días su captura incluye energía no devuelta.
* **Desgaste diario:** el rainflow es uno solo para todo el rango. Cada medio ciclo se devenga a
  medida que se profundiza, así que la serie diaria suma exactamente el costo total.
* **`--resume`** reutiliza una corrida solo si coinciden sus parámetros y la huella de sus precios. Si un
  cambio de código altera resultados hay que subir `ENGINE_VERSION`.
* Las series guardadas se recortan sin volver a optimizar:
  `daily[daily["date"].between("2024-08-12", "2026-12-13")]`; `settle` reliquida cualquier tramo contiguo
  del despacho.

## Diagnóstico estadístico (Fase 4A.5)

`scripts/analyze_phase4a_diagnostics.py` lee las 168 corridas de `results/phase4a/` y escribe tablas CSV,
`resumen.json` y figuras PNG en `results/phase4a_diagnostics/`. No optimiza nada. Se detiene si falta una
corrida, si alguna usó otros precios o parámetros, o si su serie diaria no suma lo que dice su resumen.

* **Ventanas** (`backtest.diagnostics.WINDOWS`): 861 días, los 854 con CMg definitivo (la base de todas las
  demás tablas) y, desde el 2025-07-15, los 524 y 517 del holdout de la Fase 4B.
* **Intervalos:** bootstrap estacionario por días, con bloque medio de 14 y 5000 réplicas. Las réplicas de un
  período son las mismas para todas las series, así que toda diferencia es pareada. Un trimestre contiene unos
  6 bloques: su intervalo es solo indicativo.
* **Tests:** Diebold-Mariano sobre el diferencial diario de utilidad, con varianza de Newey-West a 7 y 14
  rezagos. `p_holm` corrige por las comparaciones de la misma familia, ventana y resolución.
* **Regret** = volumen (menos energía, al margen del techo) + margen (peor precio por MWh) + desgaste.
* **Muestra previa al holdout:** es la única que puede usarse para elegir variables de la Fase 4B. Elegirlas
  con la serie completa contaminaría su evaluación.
* `backtest.inference` y `backtest.diagnostics` no dependen de los baselines: sirven igual para comparar los
  modelos de la Fase 4B. Las figuras requieren `matplotlib`, que es una dependencia opcional.

## LEAR y LightGBM day-ahead (Fase 4B.1)

```
data: 15 min y 1 h de ambas barras
  │
  ▼
run_phase4b1 regimen      precio por trimestre y 2025 contra 2026; no entrena
  │
  ▼
run_phase4b1 seleccion    precios < 2025-07-15 ── grilla ── Spearman (filtro) ── neto MILP (decide)
  │                       └─> configuraciones_congeladas.json (su huella viaja a todo lo que sigue)
  ▼
run_phase4b1 pronosticos  forecasting.learned ──> pronosticos/*.parquet (pronóstico, realizado, residuo)
  ▼
run_phase4b1 despacho     StoredForecaster ──> el mismo motor, rainflow único y formato de la Fase 4A
  ▼
run_phase4b1 informe      contra results/phase4a/ recortado a los mismos 517 días
```

* **Protocolo.** Validación walk-forward del 2025-01-15 al 2025-07-14; holdout del 2025-07-15 al 2026-12-13. La
  etapa `seleccion` corta los precios al leerlos, y un test exige que alterar todo el holdout deje el archivo
  congelado idéntico byte a byte. Cada barra y desfase elige lo suyo; el modelo puntual que pasa a las
  ablaciones es uno solo.
* **Regla** (`backtest.model_selection`): se descartan las configuraciones que ordenan las horas del día
  significativamente peor que la mejor (Spearman diario, HAC 14, 5 %) y entre las demás gana la de mayor neto. El
  Spearman tiene poco ruido pero no ve la amplitud: un pronóstico que exagera los diferenciales ordena bien y
  pierde dinero en desgaste.
* **Brecha** (`forecasting.features`): días entre el objetivo y el último utilizable. `d` y `d+1` tienen modelos
  distintos porque su brecha es distinta. Con 24 h de desfase ningún dato de `d-1` entra, ni siquiera la hora que
  queda visible al día siguiente de un día de 25 horas.

  | Desfase | Objetivo | Días que entran |
  |---|---|---|
  | 0 h | `d` | `d-1, d-2, d-3, d-7` |
  | 0 h | `d+1` | `d-1, d-2, d-3, d-6, d-7` |
  | 24 h | `d` | `d-2, d-3, d-4, d-7, d-8` |
  | 24 h | `d+1` | `d-2, d-3, d-4, d-6, d-7` |

* **LEAR:** un Lasso por hora con el perfil horario completo de esos días, resúmenes diarios y calendario; la
  media de los 7 últimos días es opcional en la grilla. Los coeficientes se recalibran cada día y la penalización se
  elige cada lunes, por BIC o validación cruzada en 5 bloques contiguos.
* **LightGBM:** un solo modelo para todas las horas, con la hora como categoría. Se recalibra cada semana.
* **Recalibración sin estado:** un ajuste usa lo que era utilizable en su fecha programada. El pronóstico de un día no
  depende de dónde comenzó el recorrido, por lo que se calcula por tramos y en paralelo.
* **Transformación:** precio crudo, o `asinh(p / escala)` con la MAD de la ventana de ajuste. La vuelta puede ser
  `sinh` (mediana) o smearing de Duan por hora (esperanza). Todo pronóstico queda entre 0 y el máximo visto.
* **Ensemble:** promedio 50/50 de ambos, sin pesos ajustados.
* **15 min nativo:** un modelo por cuarto. LEAR agrega los rezagos de ese mismo cuarto al perfil horario.
* **Rolling para 4B.2:** `pronosticos/*_20250115_20261213.parquet` trae los residuos desde el 2025-01-15. Los del
  2025-01-15 al 2025-07-14 son causales, pero sirvieron para elegir la configuración: pueden ser algo optimistas.
* **Bordes del holdout:** los modelos nuevos parten el 2025-07-15 con el SoC inicial del repo y terminan con el
  mismo; los baselines vienen corriendo desde 2024 y siguen una semana más. Con `sma_7d` y el techo corridos
  exactamente en los 517 días, eso mueve el neto a lo más 0,12 mil USD/MW-año.
* `scikit-learn` y `lightgbm` son la dependencia opcional `ml`. Los feriados son una lista fija verificada
  (`forecasting.holidays_cl`) que hay que extender para pronosticar después de 2026.

## Escenarios y despacho con CVaR (Fase 4B.2)

```
results/phase4b1: pronósticos rolling del ensemble desde el 2025-01-15, y sus despachos como referencia
  │
  ▼
run_phase4b2 seleccion    precios < 2025-07-15 ── CRPS (generador) ── frontera neto-CVaR (aversión al riesgo)
  │                       └─> escenarios_congelados.json (su huella viaja a todo lo que sigue)
  ▼
run_phase4b2 escenarios   cuantiles rolling ──> 100 trayectorias de 24 h por día y generador, y su media
  ▼
run_phase4b2 despacho     StoredScenarios ──> el mismo motor, rainflow único y formato de la Fase 4A
  ▼
run_phase4b2 ablacion     determinístico con el pronóstico o el desgaste deformados; es un diagnóstico, no elige nada
  ▼
run_phase4b2 informe      contra las fases 4A y 4B.1, en los mismos 517 días
```

* **Un solo plan.** El despacho es *here-and-now*: `u` se fija para todo el día y no hay recurso. Por eso el desgaste
  `C(u)` es el mismo en todos los escenarios y sale del CVaR:

  `(1-λ) E[π_s - C] + λ CVaR[π_s - C]  =  π̄(u) - C(u) + λ CVaR[δ_s(u)]`

  donde `π̄` usa el precio medio y `δ_s` es el ingreso del desvío del escenario `s`. Con `λ = 0` el problema **es** el
  determinístico de la Fase 4B.1 con el precio medio de los escenarios, y corre por ese mismo camino.
* **Convención del CVaR.** Es el de la utilidad, no el de la pérdida: la media del peor 10 % (`α = 0,90`) de los
  escenarios al optimizar, y de los días realizados al evaluar. Más alto es mejor.
* **Horizonte.** Igual que en 4B.1: 48 h, se ejecuta `d` y se termina en el SoC inicial. El riesgo se mide solo sobre
  `d`; `d+1` se vuelve a decidir al día siguiente, así que entra con su precio medio, el mismo para todos los generadores.
* **`resid_boot`:** pronóstico del ensemble más el vector de 24 errores de un día pasado, sin repetir donantes. La
  muestra se recentra en el error medio de todos ellos.
* **`lgbm_q_schaake`:** nueve cuantiles de LightGBM con las variables de 4B.1, recalibrados cada semana y ordenados para
  que no se crucen. La corrección conformal suma a cada cuantil el cuantil `τ` de los errores (precio menos cuantil)
  de los días ya publicados. Sobre el cuantil 95 hay una cola exponencial con el exceso medio observado. El Schaake
  shuffle ordena los valores de cada hora con los rangos de los últimos 100 días completos (`M = S = 100`).
* **`mezcla`:** 50 trayectorias de cada uno.
* **Sin precios negativos.** En toda la historia el CMg mínimo es 0 (26,4 % de las horas en P.MONTT y 39,5 % en CRUCERO):
  por eso los escenarios se truncan en 0. Truncar sube un poco la media, y eso es parte de lo que mide `VSS_mean`.
* **Regla de selección** (`backtest.scenario_selection`): los escenarios se puntúan del 2025-03-16 al 2025-07-14, tras 60
  días de errores. Gana la opción más simple cuyo CRPS no es significativamente peor que el de la mejor (HAC 14, 5 %);
  el generador es uno solo para las cuatro celdas. La aversión de referencia es el codo de la frontera entre neto y CVaR
  de esos días, por celda y con `R_rep` de 100k.
* **Qué separa el informe.** `VSS_mean`: neto con `λ = 0` menos el del ensemble, o sea lo que aporta la media calibrada.
  `VSS_cvar(λ)`: lo que cambia al agregar aversión. `EVPI`: neto del techo menos el de `λ = 0`.
* **Ingreso del plan.** Un CVaR no depende de cada hora por separado sino de cómo se mueven juntas. El informe contrasta
  también el ingreso previsto con el realizado sobre el plan del ensemble, que no se eligió mirando los escenarios.
* **Límite de la regla de selección.** El CRPS puntúa cada hora por separado: no ve si los diferenciales entre horas, que
  son lo que paga el arbitraje, quedan aplanados. El informe los mide aparte (`p7_diferenciales`: pendiente del desvío real
  sobre el previsto), y la ablación reemplaza por separado el nivel y la forma del ensemble por los de los escenarios. En
  P.MONTT el generador de mejor CRPS del holdout rinde menos que `resid_boot`; conviene que la Fase 4B.3 elija
  escenarios por el puntaje del ingreso de un plan.

## Control intradiario y valor de la latencia (Fase 4B.3)

```
results/phase4b1: ensemble day-ahead rolling, en sus dos versiones por día (con d-1 completo, o solo hasta d-2)
  │
  ▼
run_phase4b3 seleccion   precios < 2025-07-15 ── neto del MPC (decaimiento, LightGBM, controlador)
  │                      │                   └── ingreso de un plan (qué días donan escenarios)
  │                      └─> control_congelado.json (su huella viaja a todo lo que sigue)
  ▼
run_phase4b3 nowcast     corrección de cada cuarto de hora y horizonte, por barra y desfase
  ▼
run_phase4b3 despacho    horizonte móvil re-resuelto cada 15 min ──> el mismo motor y un solo rainflow
  ▼
run_phase4b3 piloto      escenarios centrados en el nowcast y CVaR sobre lo que queda del día
  ▼
run_phase4b3 informe     latencia, prima sub-horaria, EVPI, desgaste y riesgo-retorno, contra todas las fases
```

* **Qué se sabe en `t`.** El precio hasta `t - 15 min - desfase`. Con desfase 0 es el último cuarto de hora cerrado.
* **Day-ahead vigente** (`forecasting.intraday`). El ensemble que usa `d-1` completo solo existe desde las 00:00 de
  `d` más el desfase; antes rige el que usa hasta `d-2`. Se extiende por bloque horario a 15 min.
* **`mpc_ar_da`:** `max(0, DA + φ^k · residuo)`, con `k` la antigüedad del último residuo publicado. `φ` se ajusta por
  barra y desfase con lo previo al holdout. Se comparó con un coeficiente libre por horizonte y con separar el nivel
  de la última hora del pico del último cuarto: ninguno mejoró el neto de forma significativa.
* **`mpc_lgbm_now`:** un LightGBM por barra y desfase corrige lo que le falta a esa recta en las próximas 4 h, con
  rezagos cortos, rampa, volatilidad y calendario. Se reajusta cada semana solo con lo ya publicado.
* **Horizonte móvil** (`optimization.receding`). Cada 15 min se optimiza desde ahora hasta el fin de `d+1`, con el SoC
  inicial como destino, y se ejecuta un solo cuarto. Las dos primeras horas van a 15 min y el resto por hora. Es un LP
  con el mismo desgaste por tramos; el modelo se arma una vez y en cada paso cambian costos y límites.

  | Variante (121 días previos al holdout) | s por día simulado | Neto |
  |---|---|---|
  | Todo a 15 min | 5,4 | referencia (10 días) |
  | **2 h a 15 min y después por hora** | 1,1 | −2,0 a +1,3 % en esos 10 días |
  | 4 h a 15 min y después por hora | 1,2 | igual (p ≥ 0,28) |
  | Ventana de 6 h anclada al plan day-ahead | 0,5 | −4,8 mil USD/MW-año en CRUCERO (p = 0,001) |

* **Una sola solución.** Entre horas de igual precio se actúa antes, y lo ejecutado se reparte desde el tramo de
  profundidad más barato. Así el despacho no depende de la base del simplex: partir de cero o de la base anterior da
  lo mismo.
* **Sin corrección es el plan de 4B.1.** Con `φ = 0` cada hora mueve la misma energía que el day-ahead, si este hereda
  también la energía desde el tramo más barato. El planificador de las fases 4A y 4B.1 hereda en cambio el reparto que
  entregue el solver, uno entre varios de igual costo.
* **`reactive_rrep`:** la señal y los umbrales de `reactive_lag1` (Q25 y Q75 de 28 días), pero cada tramo de
  profundidad opera solo si vender a Q75 lo que se carga ahora, o reponer a Q25 lo que se descarga, paga pérdidas y
  desgaste. Un precio plano no genera arbitraje por sí solo: hace falta esa referencia de valor futuro, que es la que
  la reactiva ya usaba.
* **Versión horaria** (`*_1h`): el mismo nowcast y la misma información, pero decide al comenzar cada hora y mantiene
  la potencia. La diferencia es la prima sub-horaria.
* **Piloto `mpc_resid_boot`:** 50 trayectorias de errores del propio nowcast a esa misma hora en días previos,
  truncadas en 0 y centradas para que promedien exactamente el nowcast. Con aversión cero es el determinístico.
* **Valor de la telemetría:** neto sin desfase menos neto con desfase, del mismo controlador. Es un máximo: supone que
  el precio que se ve a los 15 min es el definitivo con que se liquida. El CMg en línea puede diferir y no está en el
  histórico descargado, así que esa diferencia hay que medirla antes de pagar por la señal.
* **Con qué se compara un precio tardío.** Con 1 h o 6 h de desfase, a las 00:00 aún faltan precios de la víspera: el
  day-ahead que existe a esa hora es el de 24 h. Contra él, a 100k, el MPC gana con 1 h de desfase 31,3 mil USD/MW-año
  [21,5; 42,3] en P.MONTT y 4,7 [2,8; 6,8] en CRUCERO; con 6 h la diferencia ya no es significativa.
* **Límite de la regla de selección.** Se eligió un solo controlador para los cuatro desfases. Sin desfase,
  `mpc_lgbm_now` rinde entre 1,0 y 2,5 mil USD/MW-año más que `mpc_ar_da` en las cuatro celdas (p ≤ 0,003), y con
  24 h no gana en ninguna. Con precio en línea conviene elegir el nowcast por desfase.
* **Riesgo-retorno entre barras:** neto medio diario por dólar de CVaR 90 % perdido, o de desviación estándar. Es
  infinito donde el peor 10 % de los días gana dinero.

## Evaluación financiera (Fase 5)

```
configs/phase5_finance.yaml   supuestos: unidad, estado (verificado | derivado | escenario) y fuente
results/phase4b1, phase4b3    lo observado: ingreso bruto, vida consumida y energía de cada día
  │
  ▼
finance.profiles      anualiza cada régimen con sus propias horas; recorta la ventaja del MPC (haircut)
finance.battery_plan  capacidad de cada año, reemplazo completo o ampliación modular, vida que sobra al final
finance.cashflow      flujo de caja libre real ──> VPN, TIR, payback, inversión y pago por potencia de equilibrio
finance.risk          tornado, Monte Carlo con los trimestres observados y liquidez
  ▼
run_phase5 evaluacion | figuras | portada
```

* **Sin doble conteo.** Al flujo entra el ingreso **bruto** y salen las baterías cuando se compran. El desgaste a
  `R_rep` es el costo de oportunidad con que decide el despacho, no una salida de caja, y `Operation` ni siquiera lo
  trae. Con tasa cero y sin impuestos, calendario ni otros costos, el VPN es exactamente los años por (bruto -
  desgaste): se comprueba en cada corrida (`f01_conciliacion`, residuo menor a 1e-8 USD).
* **Una sola duración.** Toda conversión entre USD/kWh y USD/kW usa `capacity_mwh / power_max_mw`. Si el CAPEX del YAML
  es para otra duración, la carga falla. La CNE informa el costo de 4 h; si se refiere a horas de inyección, a esta
  batería le corresponderían unos 640 USD/kW en vez de 722, así que la base es conservadora.
* **Horas que se pagan.** El DS 70 reconoce potencia según las horas que la batería puede **inyectar**. Con SoC entre
  10 % y 95 % y eficiencia de descarga de 0,95 son 3,23 h, no las 4 h nominales: 88 % en vez de 98 %. El reconocimiento
  baja además con la capacidad perdida.
* **Pago por potencia:** precio de nudo × reconocimiento × disponibilidad × ajuste a la demanda de punta. Da unos 3,9
  USD/kW-mes por kW **instalado**, contra 8,4 del precio de nudo. Usar el precio completo duplicaría ese ingreso.
* **Regímenes.** `517d` es la base; `2025S2+2026S1` quita el último semestre; `2026S2` es solo sensibilidad y la carga
  lo rechaza como caso central. Su efecto es opuesto en cada barra: casi duplica el ingreso de P.MONTT y reduce a cerca
  de la mitad el de CRUCERO. Quitarlo es prudente para la primera, no para la segunda.
* **Reposición.** `bullet` compra otra batería al cruzar `soh_min`; `modular` agrega módulos cada tres años, y cada
  camada envejece por su cuenta. El primero es el coherente con `R_rep`; el segundo suma entre 0,9 y 1,2 millones de
  USD.
* **Coherencia con `R_rep`** (`f08_desgaste_y_reposicion`). Solo se despachó con 100k y con 300k. Con reemplazo completo
  conviene el primero si reponer cuesta 100 USD/kWh y el segundo si cuesta 300. Con ampliación modular 100k rinde más
  con ambos costos, en las dos barras y con todas las estrategias: un módulo gastado sigue sirviendo, así que el desgaste
  cuesta menos de lo que supone `R_rep`. Eso vale mientras los módulos se usen hasta cerca de 60 % de su capacidad: con
  `soh_retiro_modulo` en 0,75 y reposición a 300 USD/kWh, 300k rinde más en seis de los ocho casos.
* **Impuesto.** Primera categoría sobre EBITDA menos depreciación lineal a 10 años: 24 % en 2028 y 23 % desde 2029. El
  proyecto tributa solo. Sus pérdidas se arrastran sin plazo ni tope, en términos reales porque la ley las reajusta, pero
  no se devuelven ni rebajan otras utilidades del dueño, y la que quede al final se pierde. Por eso el mismo pago por
  potencia suma menos al VPN donde el arbitraje ya cubre la depreciación: en P.MONTT, 3,6 millones de USD con el
  `ensemble` y 2,9 con el MPC a 15 min.
* **Monte Carlo.** `simple` sortea cada trimestre futuro entre los seis observados; en 60 sorteos lo bueno y lo malo se
  compensan. `doble` sortea antes qué seis trimestres son los de cada trayectoria, y agrega la duda de haber visto solo
  seis. El segundo es el que se cita.
* **Límites.** Precios constantes en términos reales, proyecto sin deuda, sin efecto de la batería sobre el CMg y con
  autodespacho. El valor de la telemetría hereda el supuesto de la Fase 4B.3: el precio en línea es el definitivo.

## Garantía anti look-ahead

* **Hora de operación ≠ hora de publicación.** `CausalPriceView` filtra por hora de
  operación. El CMg real se publica con rezago, así que sirve para liquidar, pero no
  puede suponerse conocido en `t-1`; el conjunto de información debe usar CMg online
  y CMg programado (PCP/PID) según su hora de publicación.

* El motor entrega al pronosticador y a la estrategia la historia ya truncada
  (`visible_history`); nunca el DataFrame completo. `info_lag_hours` = 0 supone el CMg conocido
  apenas termina el intervalo, lo que es optimista para el real; 24 mide esa sensibilidad.
* El CMg de la hora `t` solo se usa para liquidar la acción ya decidida.
* Los parámetros estadísticos (percentiles, ajustes de modelos) se calculan sobre
  ventanas que terminan en `t-1`.
* `tests/test_walk_forward.py` perturba todos los precios no publicados (×100 + 500), también en los
  5 días con cambio de hora, y exige que pronóstico y despacho no cambien.
  `tests/test_phase4b1_forecasting.py` hace lo mismo con LEAR y LightGBM, bit a bit, e incluso entregándoles la
  serie completa sin truncar, y `tests/test_phase4b2_scenarios.py` con los cuantiles, la corrección conformal y los
  tres generadores de escenarios. `tests/test_phase4b3_control.py` corrompe el cuarto en curso y todo lo no publicado con
  desfases de 0, 1, 6 y 24 h y exige las mismas variables, el mismo nowcast y el mismo despacho, bit a bit.
  `scripts/run_phase4a_mutations.py` inyecta fallas deliberadas (fugas, drift, contabilidad) y exige
  que la suite las detecte todas.

## Estado de implementación

| Fase | Contenido | Estado |
|---|---|---|
| 1 | Estructura, `physics/battery.py`, `tests/test_battery.py` | **Completada** |
| 2 | `data`: `schema`, `cen_loader`, `diagnostics`, `tests/test_data.py` | **Completada** |
| 2.5 | Hooks VPP en `physics`, `data/cen_api.py` (SIP v4), `scripts/fetch_sample.py` | **Completada** |
| 2.6 | Resolución de 15 min, API v4 verificada, `scripts/download_history.py` | **Completada** |
| 3 | `battery/rainflow.py`, `optimization` (degradación PWL y oráculo MILP), `scripts/run_oracle_benchmark.py` | **Completada** |
| 4A | `forecasting` (persistencias y medias por slot), `backtest` (motor, liquidación, métricas), `optimization/day_ahead.py`, `scripts/run_phase4a_baselines.py`; incluye los baselines de percentiles | **Completada** |
| 4A.5 | `backtest/inference.py`, `backtest/diagnostics.py`, `scripts/analyze_phase4a_diagnostics.py` | **Completada** |
| 4B.1 | `forecasting` (`features`, `transforms`, `lear`, `boosting`, `learned`, `holidays_cl`), `backtest` (`forecast_store`, `model_selection`), `scripts/run_phase4b1.py` | **Completada** |
| 4B.2 | `forecasting` (`quantiles`, `scenarios`), `optimization` (CVaR en `dispatch_problem`, `backends` y `day_ahead`), `backtest` (`scenario_store`, `scenario_selection`, `scenario_diagnostics`, `probabilistic`, `risk`), `scripts/run_phase4b2.py` | **Completada** |
| 4B.3 | `forecasting` (`intraday`, `nowcast`, `intraday_scenarios`), `optimization/receding.py`, `backtest` (`intraday_runs`, `intraday_selection`, cadencias y políticas intradiarias), `scripts/run_phase4b3.py` | **Completada** |
| 5 | `finance` (`assumptions`, `profiles`, `battery_plan`, `cashflow`, `risk`), `configs/phase5_finance.yaml`, `scripts/run_phase5.py`, `README.md` | **Completada** |
