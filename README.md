# Arbitraje con baterías en el Sistema Eléctrico Nacional de Chile

**¿Cuánto gana una batería que compra barato y vende caro, y alcanza para pagarla?**

Este repositorio simula una batería de 10 MW / 40 MWh en dos nodos, Puerto Montt y Crucero, con precios reales de 15 minutos y sin mirar nunca el futuro.
Compara estrategias cada vez más capaces, desde un promedio móvil hasta un control que vuelve a optimizar cada 15 minutos, contra el máximo posible con previsión perfecta.
Reaccionar al precio a tiempo multiplica por 2,6 el neto del mejor plan day-ahead en Puerto Montt y lo sube un tercio en Crucero; con 6 horas de atraso esa ventaja desaparece.
A costos de 2026 el arbitraje no paga la inversión por sí solo; sumando el pago por potencia vigente, en el caso base solo Puerto Montt con precio en línea llega a un VPN positivo.

## Resultados

517 días fuera de muestra (15-07-2025 a 13-12-2026). Todo modelo se eligió y congeló con datos anteriores.

| Estrategia | Neto Puerto Montt | Neto Crucero | VPN Puerto Montt | VPN Crucero |
|---|---|---|---|---|
| Promedio móvil (`sma_7d`) | 14,1 [6,6; 22,7] | 27,5 [20,5; 35,0] | −2,8 | −2,0 |
| Day-ahead: LEAR + LightGBM (`ensemble`) | 28,4 [20,6; 37,2] | 29,7 [22,5; 37,5] | −2,1 | −1,9 |
| Day-ahead estocástico con CVaR | 18,8 [12,8; 25,8] | 24,9 [19,3; 30,5] | no evaluado | no evaluado |
| Control predictivo (MPC), precio con 1 h de atraso | 55,9 [40,7; 73,5] | 31,6 [24,0; 39,5] | −0,3 | −1,8 |
| **MPC cada 15 min, precio en línea** | **74,7** [56,9; 94,7] | **39,4** [30,4; 49,3] | **+0,8** | −1,3 |
| Techo con previsión perfecta | 116,1 [92,5; 141,1] | 58,7 [44,1; 76,8] | +3,4 | −0,2 |

*Neto: miles de USD/MW-año, ya descontado el desgaste de la batería con un costo de reposición (`R_rep`) de 100 USD/kWh, con IC de 95 %. VPN: millones de USD después de impuestos y sin deuda, para 10 MW, 15 años, tasa real de 8 % e inversión de 180,5 USD/kWh, con arbitraje más el pago por potencia que resulta hoy de la normativa. El impuesto es de 24 % en 2028 y 23 % desde 2029; las pérdidas tributarias se arrastran a los años siguientes, sin devolución. El promedio móvil y el techo son referencias, no casos de inversión.*

**Qué se aprende**

- **Ver el precio a tiempo vale más que pronosticarlo mejor.** Una hora de atraso cuesta 18,8 mil USD/MW-año [15,4; 22,4] en Puerto Montt y 7,8 mil [5,5; 11,0] en Crucero.
- **Decidir cada 15 minutos rescata casi toda la prima sub-horaria:** +9,6 mil [7,7; 11,6] y +5,1 mil [3,8; 6,6] sobre el mismo control decidiendo cada hora.
- **Ignorar el desgaste sale caro.** Con baterías de 300 USD/kWh, la regla reactiva pasa de perder 50 mil a ganar 11 mil USD/MW-año en Crucero solo por respetarlo.
- **Solo con arbitraje no se paga.** Aun con el mejor control haría falta una inversión de 116 USD/kWh en Puerto Montt y de 53 en Crucero. La CNE informa 180,5 en promedio.
- **El único caso positivo es frágil.** Sin el segundo semestre de 2026 su VPN pasa de +0,8 a −0,5 millones de USD. Remuestreando los seis trimestres observados, la probabilidad de que sea positivo es 78 %.
- **El pago por potencia rinde menos de lo que parece.** El precio de nudo es de unos 8,4 USD/kW-mes, pero por kW instalado quedan entre 3,8 y 3,9 tras el reconocimiento por horas, la disponibilidad y el ajuste a la demanda. En Puerto Montt suma 3,6 millones de USD al VPN del `ensemble` y 2,9 al del MPC en línea: el segundo ya cubre la depreciación con su arbitraje y tributa por casi todo el pago; el primero lo usa antes para absorber pérdidas.
- **Reponer la batería por módulos cambia los casos límite.** En vez de reemplazarla completa suma entre 0,9 y 1,2 millones de USD: con eso Puerto Montt también se paga con 1 h de atraso (+0,8), y Crucero queda en el límite (−0,1).

## Figuras

Los nodos aparecen con su nombre de barra, `P.MONTT` y `CRUCERO` (220 kV).

### 1. Escalera de valor
![Neto de cada estrategia en ambos nodos, con baterías de 100 y 300 USD/kWh](docs/figures/1_escalera_de_valor.png)

*Neto con IC de 95 % (bootstrap estacionario, bloque medio de 14 días). Un marcador hueco indica que el intervalo incluye el cero. `reactive_lag1` compra y vende mirando solo el último precio; `reactive_rrep` hace lo mismo, pero únicamente cuando el ciclo paga su desgaste. "Corrección lineal" es el controlador elegido antes de ver estos datos, con una sola regla para todos los atrasos. Con precio en línea, el nowcast LightGBM rinde entre 1,0 y 2,5 mil USD/MW-año más (p ≤ 0,003): una operación real debería elegirlo por atraso.*

### 2. Cuánto vale recibir el precio a tiempo
![Neto y CVaR según el atraso con que se publica el precio](docs/figures/2_curva_de_latencia.png)

*Neto y CVaR 90 % (media del peor 10 % de los días) según el atraso del precio. **Es un máximo:** el backtest usa el CMg definitivo como si fuera el que se ve en línea. El Coordinador publica primero un valor preliminar que puede diferir, y ese histórico no está incluido.*

### 3. Retorno contra riesgo
![Neto contra CVaR 90 % de cada estrategia](docs/figures/3_frontera_retorno_cvar.png)

*Más arriba y a la derecha es mejor. λ es la aversión al riesgo: solo ofrece un canje razonable en Crucero con baterías caras. El control intradiario cierra el 62 % [56; 68] del valor de la información perfecta en Puerto Montt y el 46 % [39; 56] en Crucero. Ese valor se mide desde el despacho estocástico neutral (λ = 0), que equivale a optimizar contra el pronóstico medio.*

### 4. La ventaja no es estable en el tiempo
![Neto por trimestre en ambos nodos](docs/figures/4_neto_por_trimestre.png)

*Neto por trimestre a 100 USD/kWh. El 86 % de lo que Puerto Montt gana por sobre Crucero viene del segundo semestre de 2026, y en ese mismo semestre el arbitraje de Crucero cae a cerca de la mitad. Por eso ese semestre se usa solo como sensibilidad y nunca se proyecta como permanente.*

### 5. ¿Se paga?
![Inversión máxima según el pago por potencia, y sensibilidad del VPN](docs/figures/5_viabilidad_y_tornado.png)

*Arriba: la inversión máxima que se paga con cada pago por potencia; bajo la línea, el VPN es positivo. La banda es el rango de costo de la CNE y la línea punteada, el pago de hoy. Abajo: cuánto mueve el VPN cada factor, partiendo de un MPC del que solo se materializa la mitad de la ventaja. En Puerto Montt varios factores cambian el signo por sí solos; en Crucero, ninguno.*

## Cómo está hecho

```
precios de 15 min ──> pronóstico causal ──> optimización con desgaste ──> despacho ──> liquidación con un solo rainflow
                                                                                              │
                          VPN, TIR, tornado y Monte Carlo <── supuestos con fuente (YAML) <────┘
```

| Fase | Pregunta | Comando |
|---|---|---|
| 3 | ¿Cuál es el máximo con previsión perfecta? | `scripts/run_oracle_benchmark.py` |
| 4A | ¿Cuánto capturan reglas simples y causales? | `scripts/run_phase4a_baselines.py` |
| 4B.1 | ¿Ayuda pronosticar mejor el día siguiente? | `scripts/run_phase4b1.py` |
| 4B.2 | ¿Conviene protegerse del riesgo con escenarios? | `scripts/run_phase4b2.py` |
| 4B.3 | ¿Cuánto vale reaccionar dentro del día? | `scripts/run_phase4b3.py` |
| 5 | ¿Se paga la inversión? | `scripts/run_phase5.py` |

```
configs/   supuestos financieros y regulatorios, cada uno con su unidad, estado y fuente
docs/      figuras de este README
scripts/   línea de comandos, informes y figuras de cada fase
src/       data · physics · battery · forecasting · optimization · backtest · finance
tests/     suite pytest
```

El detalle de cada decisión está en [ARCHITECTURE.md](ARCHITECTURE.md), y los supuestos financieros, en [configs/phase5_finance.yaml](configs/phase5_finance.yaml).

## Reproducir

Requiere Python 3.11 o superior; probado con 3.13.5 en Windows. Los precios no se publican aquí: se descargan del Coordinador con una llave propia, que se guarda en `.env` como `CEN_SIP_USER_KEY=...`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy "pandas>=3.1" pyarrow openpyxl pyomo highspy scipy requests python-dotenv pyyaml "scikit-learn>=1.6" "lightgbm>=4.5" matplotlib pytest
.\.venv\Scripts\python.exe scripts\download_history.py

.\.venv\Scripts\python.exe scripts\run_phase4a_baselines.py --jobs 8 --resume
.\.venv\Scripts\python.exe scripts\run_phase4a_baselines.py --info-lag-hours 24 --jobs 8 --resume
.\.venv\Scripts\python.exe scripts\run_phase4b1.py --resume
.\.venv\Scripts\python.exe scripts\run_phase4b2.py --resume
.\.venv\Scripts\python.exe scripts\run_phase4b3.py --resume
.\.venv\Scripts\python.exe scripts\run_phase5.py
```

Las fases 4A a 4B.3 resuelven miles de problemas de optimización y se pueden interrumpir y retomar; la 4B.3 tarda cerca de dos horas con 8 procesos. La Fase 5 parte de esos resultados y tarda menos de un minuto: basta editar el YAML y volver a correrla.

## Por qué confiar en los números

- **Sin mirar el futuro.** Las pruebas alteran el precio del instante en curso y todo lo aún no publicado, y exigen que pronóstico y despacho queden idénticos bit a bit, también en los días de 23 y 25 horas.
- **Selección congelada.** Modelos y parámetros se fijaron con datos anteriores al 15-07-2025 y quedaron en un archivo con huella SHA-256 antes de evaluar.
- **Inferencia explícita.** Los netos llevan IC de 95 % por bootstrap estacionario; las diferencias son pareadas, con tests HAC corregidos por comparaciones múltiples.
- **1.184 pruebas y 187 mutaciones.** `python -m pytest` corre la suite. `python scripts/run_phase4a_mutations.py` inyecta fallas a propósito y exige que las pruebas las detecten.
- **Doble cálculo.** Los resultados de las fases 4A a 5 se rehicieron con programas aparte que no usan el código de `src/`.
- **Contraste externo.** Systep estima, con balances del Coordinador, que las baterías del SEN ganaron en 2025 cerca de 66 USD/MWh por arbitraje. La simulación da entre 60 y 70 en Crucero.

## Limitaciones y trabajo futuro

- **CMg en línea.** Falta medir cuánto difiere del definitivo. Mientras tanto, la ventaja del MPC se evalúa también recortada a la mitad y a cero.
- **Historia corta.** Seis trimestres no muestran cómo será una vida útil de 15 años. El Monte Carlo refleja la duda sobre el régimen de precios, no la cola de largo plazo.
- **Sin efecto en el precio.** La batería no mueve el CMg ni compite con las que se están construyendo, que tienden a aplanar los diferenciales. El tornado incluye esa erosión.
- **Autodespacho.** Se supone que el dueño decide la operación; en el SEN la coordina el Coordinador.
- **Desgaste.** La curva es de celdas NMC de la literatura. Un proyecto real debe usar la garantía de su fabricante.
- **Pendiente:** servicios complementarios, nowcast elegido por atraso, y datos de generación y transmisión como variables.

## Fuentes regulatorias y de costos

Consultadas el 28-12-2026; las citas exactas están en el YAML.

- [CNE, Informe de Costos de Tecnologías de Generación y Almacenamiento, mayo de 2026](https://www.cne.cl/wp-content/uploads/2026/06/ICTGA-2026.pdf), tabla 10: 722 USD/kW en promedio para baterías de 4 h, es decir, 180,5 USD/kWh. También los costos fijos.
- [Decreto 16T de 2026, Diario Oficial del 10-12-2026](https://www.diariooficial.interior.gob.cl/publicaciones/2026/12/10/44620/01/2913370.pdf), numeral 1.1: precio de nudo de la potencia de 8.410 CLP/kW-mes en Puerto Montt y 8.316 en Crucero.
- [Decreto 70 de 2023, Diario Oficial del 05-06-2024](https://energia.gob.cl/sites/default/files/dec_70_2023.pdf), art. 1° transitorio: potencia reconocida según las horas que se pueden inyectar; 88 % para las 3,23 h de esta batería.
- [Estudio CNE-24-001, parte 4, junio de 2025](https://www.cne.cl/wp-content/uploads/2025/09/Informe-Final-Parte-4.pdf), p. 23: ajuste a la demanda de punta de 54,87 %, que cambia cada año.
- [Ley General de Servicios Eléctricos, art. 225, letra ae)](https://www.bcn.cl/leychile/navegar?idNorma=258171&idParte=8721908): los retiros para almacenar no pagan los cargos de clientes finales.
- [Ley 21.850, art. 6° transitorio](https://www.bcn.cl/leychile/navegar?idNorma=1229250&idParte=10613960): impuesto de primera categoría de 25,5 % en 2027, 24 % en 2028 y 23 % desde 2029.
- [Ley sobre Impuesto a la Renta, art. 31 N° 3](https://www.bcn.cl/leychile/navegar?idNorma=6368&idParte=8656061): las pérdidas se imputan a los años siguientes, reajustadas y sin plazo.

*Trabajo de análisis y portafolio. No es una recomendación de inversión.*
