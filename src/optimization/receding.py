"""Planificador de horizonte móvil: el problema de ``dispatch_problem`` re-resuelto en cada cuarto de hora.

Es la misma formulación (tramos de profundidad de Xu et al., límites de potencia y energía final fija), con dos
cambios que la hacen resoluble unas cincuenta mil veces por corrida:

* **Grilla de dos resoluciones.** Las primeras ``near_hours`` horas de reloj, contando la actual, van de 15 en 15
  minutos; después, por hora. El pronóstico base es horario y la corrección intradiaria se desvanece, así que dentro
  de una hora lejana el precio previsto casi no varía y la potencia constante es óptima.
* **Un solo modelo para toda la corrida.** Escrito en energía de celdas, la duración de cada paso solo aparece en los
  límites, no en la matriz. El modelo se construye una vez y en cada decisión cambian costos y límites; el simplex
  parte de la base anterior.

Una sola solución
-----------------
El despacho no debe depender de la base de la que parte el solver, así que se eliminan los dos empates posibles:

* **Cuándo.** Con varias horas pronosticadas en precio cero da lo mismo cuál cargar. ``TIE_BREAK`` cobra una fracción
  ínfima por esperar: entre opciones iguales se actúa antes.
* **En qué tramo.** Llenar un tramo ahora y otro después cuesta lo mismo que al revés, pero deja otro estado. Lo
  ejecutado se reparte siempre desde el tramo más barato, que es el orden óptimo (Xu et al., 2018) y el que conserva más
  opciones.

No hay binarias: el pronóstico nunca es negativo y todos los tramos tienen costo, por lo que cargar y descargar a la
vez nunca conviene (ver ``oracle_milp``). Igual se verifica en cada plan.

Riesgo (opcional)
-----------------
Con escenarios se agrega el mismo término de la Fase 4B.2, ``peso * CVaR[desvío del ingreso]``, medido solo sobre lo que
queda del día en curso. Los escenarios promedian exactamente el pronóstico, así que con peso cero el plan es el
determinístico.
"""

from __future__ import annotations

import copy
from typing import Final, NamedTuple, Optional

import highspy
import numpy as np
import pandas as pd
import scipy.sparse as sp

from data.schema import HOUR
from optimization.day_ahead import MEAN_TOL_USD_MWH, DayAheadPlan, RiskAversion
from optimization.degradation import DegradationConfig
from optimization.dispatch_problem import OracleInfeasibleError, OracleSolveError
from physics.battery import BatteryBESS

QUARTERS: Final[int] = 4
MAX_HOURS: Final[int] = 50  # dos días locales tienen a lo más 49 horas; una de holgura
TIE_BREAK: Final[float] = 1e-3  # USD/MWh por hora de espera
PRIMAL_SIMPLEX: Final[int] = 4  # al cambiar solo precios la base anterior sigue siendo factible
SYNC_TOL_MWH: Final[float] = 1e-5
OVERLAP_TOL_MWH: Final[float] = 1e-7
DAY_HOURS: Final[int] = 25  # el riesgo se mide dentro de un día local
KEPT: Final[float] = 1e-7  # USD/MWh: un coeficiente nulo se borraría del modelo y obligaría a rearmarlo


def cheapest_first(available: np.ndarray, energy: float) -> np.ndarray:
    """Reparte ``energy`` entre los tramos, del más barato al más caro, sin exceder lo disponible en cada uno."""
    return np.clip(energy - np.r_[0.0, np.cumsum(available)[:-1]], 0.0, available)


class Grid(NamedTuple):
    """Horizonte repartido en ranuras.

    Attributes:
        price: Precio medio de cada ranura [USD/MWh].
        hours: Duración [h]; 0 en los cuartos ya pasados de la hora actual y en lo que excede el horizonte.
        first: Ranura que se ejecuta ahora.
    """

    price: np.ndarray
    hours: np.ndarray
    first: int


class RecedingPlanner:
    """Optimiza desde el intervalo actual hasta el fin del horizonte y entrega solo lo que se ejecuta ahora.

    Cumple el contrato de ``DayAheadPlanner.plan``. Lo único que guarda entre llamadas es la base del solver, que
    acelera pero no cambia el resultado; ``restarts`` cuenta las veces que no sirvió y se resolvió desde cero.

    Args:
        battery: Aporta parámetros y la energía con que debe terminar cada horizonte (su SoC actual).
        degradation: Costo de desgaste que ve el optimizador, en modo ``xu_kirschen_pwl``.
        near_hours: Horas a resolución de 15 min; 0 = todo el horizonte por hora.
        risk: Aversión al riesgo; solo actúa con ``n_scenarios`` mayor que cero.
        n_scenarios: Escenarios que recibirá cada llamada a ``plan``.

    Raises:
        ValueError: Batería con pérdidas en reposo, auxiliares o rampa, o desgaste sin costo: no se admiten aquí.
    """

    def __init__(
        self,
        battery: BatteryBESS,
        degradation: DegradationConfig,
        near_hours: int,
        risk: RiskAversion = RiskAversion(),
        n_scenarios: int = 0,
    ) -> None:
        if battery.self_discharge_per_h or battery.aux_load_mw or battery.ramp_rate_mw_per_h is not None:
            raise ValueError("El horizonte móvil no admite autodescarga, auxiliares ni rampa.")
        if not 0 <= near_hours <= MAX_HOURS:
            raise ValueError(f"near_hours debe estar entre 0 y {MAX_HOURS}.")
        costs = degradation.segment_costs(battery.capacity_mwh, battery.soc_max_frac - battery.soc_min_frac)
        if not costs.c_cell_usd_per_mwh.min() > 0.0:
            raise ValueError("Sin costo de desgaste el despacho óptimo no es único.")
        self._battery = copy.deepcopy(battery)
        self._vom = degradation.vom_usd_per_mwh
        self._costs = costs
        self._near = QUARTERS * near_hours
        self._slots = self._near + MAX_HOURS - near_hours
        self._end = battery.soc_mwh - battery.soc_min_mwh
        self._risk, self._paths = risk, n_scenarios if risk.weight > 0.0 else 0
        self._risky = self._near + DAY_HOURS - near_hours  # ranuras que pueden caer en el día en curso
        self.restarts = 0
        self._build()

    # ------------------------------------------------------------------
    # Modelo persistente
    # ------------------------------------------------------------------
    def _build(self) -> None:
        """Columnas ``c | d | s`` (MWh en celdas, por ranura y tramo); filas de balance, límites y energía final.

        Con riesgo se agregan la energía AC vendida en cada ranura del día, ``v`` y un ``z`` por escenario.
        """
        slots, segments = self._slots, self._costs.caps_mwh.size
        cells = slots * segments
        eye, per_slot = sp.identity(cells, format="csr"), sp.kron(sp.identity(slots), np.ones((1, segments)), "csr")
        empty = sp.csr_matrix((slots, cells))
        before = sp.diags([np.ones(cells - segments)], [-segments], shape=(cells, cells), format="csr")
        final = sp.csr_matrix(np.r_[np.zeros(cells - segments), np.ones(segments)])
        matrix = sp.vstack([
            sp.hstack([-eye, eye, eye - before]),  # s_t - s_{t-1} - c_t + d_t = 0 (en la primera ranura, el estado)
            sp.hstack([per_slot, empty, empty]),
            sp.hstack([empty, per_slot, empty]),
            sp.hstack([sp.csr_matrix((1, 2 * cells)), final]),
        ], format="csc")
        infinite = highspy.kHighsInf
        self._changing_rows = np.r_[np.arange(segments), np.arange(cells, matrix.shape[0])].astype(np.int32)
        cost, lower = np.zeros(3 * cells), np.zeros(3 * cells)
        upper = np.r_[np.full(2 * cells, infinite), np.tile(self._costs.caps_mwh, slots)]
        row_lower = np.r_[np.zeros(cells), np.full(2 * slots, -infinite), 0.0]
        row_upper = np.zeros(matrix.shape[0])
        if self._paths:
            paths, risky, weight = self._paths, self._risky, self._risk.weight
            battery, sold = self._battery, per_slot[:risky]
            matrix = sp.vstack([
                sp.hstack([matrix, sp.csr_matrix((matrix.shape[0], risky + 1 + paths))]),
                sp.hstack([sold / battery.eta_charge, -battery.eta_discharge * sold, empty[:risky],
                           sp.identity(risky), sp.csr_matrix((risky, 1 + paths))]),
                sp.hstack([sp.csr_matrix((paths, 3 * cells)), np.full((paths, risky), KEPT), -np.ones((paths, 1)),
                           sp.identity(paths)]),  # z_s - v + ingreso del desvío >= 0
            ], format="csc")
            self._path_rows = np.arange(matrix.shape[0] - paths, matrix.shape[0])
            self._sold_columns = np.arange(3 * cells, 3 * cells + risky)
            self._deviation = np.full((paths, risky), KEPT)  # lo que el modelo tiene escrito
            tail = (1.0 - self._risk.level) * paths
            cost = np.r_[cost, np.zeros(risky), -weight, np.full(paths, weight / tail)]
            lower = np.r_[lower, np.full(risky + 1, -infinite), np.zeros(paths)]
            upper = np.r_[upper, np.full(risky + 1 + paths, infinite)]
            row_lower = np.r_[row_lower, np.zeros(risky + paths)]
            row_upper = np.r_[row_upper, np.zeros(risky), np.full(paths, infinite)]
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = matrix.shape[1], matrix.shape[0]
        lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, lower, upper
        lp.row_lower_, lp.row_upper_ = row_lower, row_upper
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_, lp.a_matrix_.index_ = matrix.indptr, matrix.indices
        lp.a_matrix_.value_ = matrix.data
        self._solver = highspy.Highs()
        for name, value in (("output_flag", False), ("threads", 1), ("simplex_strategy", PRIMAL_SIMPLEX)):
            self._solver.setOptionValue(name, value)
        if self._solver.passModel(lp) == highspy.HighsStatus.kError:
            raise OracleSolveError("HiGHS rechazó el modelo.")
        self._wear = np.r_[np.tile(self._costs.charge_cost, slots), np.tile(self._costs.discharge_cost, slots)]
        self._flow_columns = np.arange(2 * cells, dtype=np.int32)

    def _solve(self, price: np.ndarray, hours: np.ndarray, segments_mwh: np.ndarray) -> np.ndarray:
        """Flujos y energía por ranura y tramo, ``(3, ranuras, tramos)``. Una ranura sin duración no opera."""
        battery, wait = self._battery, TIE_BREAK * (np.cumsum(hours) - hours)
        buy = price / battery.eta_charge + wait
        sell = wait - (price - self._vom) * battery.eta_discharge
        width = segments_mwh.size
        self._solver.changeColsCost(
            self._flow_columns.size, self._flow_columns,
            self._wear + np.r_[np.repeat(buy, width), np.repeat(sell, width)],
        )
        upper = np.r_[segments_mwh, battery.eta_charge * battery.power_max_mw * hours,
                      battery.discharge_power_max_mw / battery.eta_discharge * hours, self._end]
        lower = upper.copy()
        lower[width:-1] = -highspy.kHighsInf
        self._solver.changeRowsBounds(upper.size, self._changing_rows, lower, upper)
        self._solver.run()
        status = self._solver.getModelStatus()
        if status != highspy.HighsModelStatus.kOptimal:
            # La base anterior puede no servir, u otro modelo del proceso inició HiGHS con varios hilos: desde cero
            self.restarts += 1
            highspy.Highs.resetGlobalScheduler(True)
            self._solver.clearSolver()
            self._solver.run()
            status = self._solver.getModelStatus()
        if status in (highspy.HighsModelStatus.kInfeasible, highspy.HighsModelStatus.kUnboundedOrInfeasible):
            raise OracleInfeasibleError("Sin despacho factible: el SoC no alcanza a volver al final del horizonte.")
        if status != highspy.HighsModelStatus.kOptimal:
            raise OracleSolveError(f"HiGHS terminó sin óptimo: {self._solver.modelStatusToString(status)}.")
        values = np.asarray(self._solver.getSolution().col_value)
        return values[: 3 * hours.size * width].reshape(3, hours.size, width)

    def _set_scenarios(self, grid: Grid, price: np.ndarray, scenarios: np.ndarray) -> None:
        """Escribe en el modelo el desvío de cada escenario respecto del pronóstico, por ranura.

        Raises:
            ValueError: Otro número de escenarios, o no promedian el pronóstico.
        """
        paths, steps = scenarios.shape
        if paths != self._paths:
            raise ValueError(f"Se esperaban {self._paths} escenarios y llegaron {paths}.")
        if np.abs(scenarios.mean(axis=0) - price[:steps]).max() > MEAN_TOL_USD_MWH:
            raise ValueError("La media de los escenarios no coincide con el precio que ve el optimizador.")
        padded = np.zeros((paths, grid.first + steps))
        padded[:, grid.first :] = scenarios - price[:steps]
        near = min(self._near, padded.shape[1])
        far = padded[:, near:].reshape(paths, -1, QUARTERS).mean(axis=2)
        deviation = np.zeros((paths, self._risky))
        deviation[:, :near] = padded[:, :near]
        deviation[:, self._near : self._near + far.shape[1]] = far
        deviation = np.where(np.abs(deviation) < KEPT, KEPT, deviation)
        for path, slot in zip(*(places.tolist() for places in np.nonzero(deviation != self._deviation))):
            self._solver.changeCoeff(int(self._path_rows[path]), int(self._sold_columns[slot]), deviation[path, slot])
        self._deviation = deviation

    # ------------------------------------------------------------------
    # Plan
    # ------------------------------------------------------------------
    def grid(self, target_timestamps: pd.DatetimeIndex, price: np.ndarray) -> Grid:
        """Reparte el horizonte en ranuras; ver ``Grid``.

        Raises:
            ValueError: El horizonte no es de cuartos de hora, no termina en hora exacta o no cabe.
        """
        quarter = int(target_timestamps[0].minute) // 15
        if len(target_timestamps) > 1 and target_timestamps[1] - target_timestamps[0] != HOUR / QUARTERS:
            raise ValueError("El horizonte móvil decide a 15 min.")
        padded = np.r_[np.zeros(quarter), np.asarray(price, dtype=np.float64)]
        if padded.size % QUARTERS or padded.size > QUARTERS * MAX_HOURS or (quarter and not self._near):
            raise ValueError("El horizonte debe terminar en hora exacta y durar a lo más dos días.")
        near = min(self._near, padded.size)
        far = padded[near:].reshape(-1, QUARTERS).mean(axis=1)
        prices, hours = np.zeros(self._slots), np.zeros(self._slots)
        prices[:near], hours[quarter:near] = padded[:near], 1.0 / QUARTERS
        prices[self._near : self._near + far.size], hours[self._near : self._near + far.size] = far, 1.0
        return Grid(prices, hours, quarter)

    def sales(self, target_timestamps: pd.DatetimeIndex, price: np.ndarray, soc_mwh: float) -> np.ndarray:
        """Energía AC neta que el plan determinístico vende en cada cuarto del horizonte [MWh]; no ejecuta nada."""
        grid = self.grid(target_timestamps, price)
        flows = self._solve(grid.price, grid.hours, self._synchronized(soc_mwh - self._battery.soc_min_mwh, None))
        net = flows[1].sum(axis=1) * self._battery.eta_discharge - flows[0].sum(axis=1) / self._battery.eta_charge
        by_quarter = np.r_[net[: self._near], np.repeat(net[self._near :] / QUARTERS, QUARTERS)]
        return np.asarray(by_quarter[grid.first : grid.first + len(target_timestamps)])

    def plan(
        self,
        target_timestamps: pd.DatetimeIndex,
        price_usd_mwh: np.ndarray,
        n_execute: int,
        soc_mwh: float,
        net_power_mw: float,
        segments_mwh: Optional[np.ndarray],
        scenarios_usd_mwh: Optional[np.ndarray] = None,
    ) -> DayAheadPlan:
        """Ver ``DayAheadPlanner.plan``. ``n_execute`` es 1 con cuartos cercanos, o 4 si todo va por hora.

        ``scenarios_usd_mwh`` cubre desde ahora hasta el fin del día en curso, no solo lo que se ejecuta.

        Raises:
            ValueError: El reparto heredado no corresponde al SoC real, ``n_execute`` no es una ranura, o los
                escenarios no promedian el precio.
            OracleInfeasibleError: Sin despacho factible.
            OracleSolveError: Sin óptimo, o plan que carga y descarga a la vez.
        """
        if n_execute != (1 if self._near else QUARTERS):
            raise ValueError(f"No se pueden ejecutar {n_execute} cuartos con esta grilla.")
        grid = self.grid(target_timestamps, price_usd_mwh)
        if self._paths:
            if scenarios_usd_mwh is None:
                raise ValueError("Con aversión al riesgo se requieren escenarios.")
            self._set_scenarios(grid, np.asarray(price_usd_mwh), scenarios_usd_mwh)
        start = self._synchronized(soc_mwh - self._battery.soc_min_mwh, segments_mwh)
        flows = self._solve(grid.price, grid.hours, start)
        charge, discharge = flows[:2, grid.first].sum(axis=1)
        if min(charge, discharge) > OVERLAP_TOL_MWH:
            raise OracleSolveError("El plan carga y descarga a la vez.")
        return self._executable(charge - discharge, soc_mwh, n_execute, start)

    def _synchronized(self, energy: float, segments_mwh: Optional[np.ndarray]) -> np.ndarray:
        """Reparto por tramo que suma exactamente la energía real; sin reparto heredado llena desde el más barato.

        El redondeo de cada plan es ínfimo pero se acumularía en cincuenta mil pasos.
        """
        caps = self._costs.caps_mwh
        if segments_mwh is None:
            return cheapest_first(caps, energy)
        gap = energy - float(segments_mwh.sum())
        if abs(gap) > SYNC_TOL_MWH:
            raise ValueError(f"El reparto por tramos difiere en {gap:.3g} MWh del SoC real.")
        room = caps - segments_mwh if gap > 0.0 else segments_mwh
        largest = int(np.argmax(room))
        out = segments_mwh.copy()
        out[largest] += gap
        return np.clip(out, 0.0, caps)

    def _executable(self, stored: float, soc_mwh: float, n_execute: int, start: np.ndarray) -> DayAheadPlan:
        """Potencias AC que guardan ``stored`` MWh en celdas (o los extraen, si es negativo) y el reparto que dejan.

        El redondeo del solver no debe exceder los límites físicos, así que se recortan.
        """
        battery, hours = self._battery, n_execute / QUARTERS
        charge = min(max(stored, 0.0), battery.eta_charge * battery.power_max_mw * hours, battery.soc_max_mwh - soc_mwh)
        discharge = min(max(-stored, 0.0), battery.discharge_power_max_mw * hours / battery.eta_discharge,
                        soc_mwh - battery.soc_min_mwh)
        charge, discharge = max(charge, 0.0), max(discharge, 0.0)
        segments = start + cheapest_first(self._costs.caps_mwh - start, charge) - cheapest_first(start, discharge)
        return DayAheadPlan(
            np.full(n_execute, charge / (battery.eta_charge * hours)),
            np.full(n_execute, discharge * battery.eta_discharge / hours),
            np.clip(segments, 0.0, self._costs.caps_mwh),
        )
