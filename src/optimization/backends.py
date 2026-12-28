"""Backends para ``DispatchProblem``: Pyomo + HiGHS y HiGHS directo (disperso).

Ambos resuelven la misma formulación. ``pyomo`` es la referencia legible y
extensible; ``highspy`` arma la matriz dispersa con SciPy y evita el costo de
construcción de Pyomo en horizontes largos.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, Final, List, Literal, Optional

import highspy
import numpy as np
import scipy.sparse as sp

from optimization.dispatch_problem import (
    DispatchProblem,
    DispatchSolution,
    OracleInfeasibleError,
    OracleSolveError,
)

Backend = Literal["pyomo", "highspy"]

_MIP_FEASIBILITY_TOL: Final[float] = 1e-9
_INFEASIBLE: Final[str] = "Sin despacho factible: revise SoC inicial/terminal, reserva, rampa y horizonte."


def _highs_options(problem: DispatchProblem, mip_gap: float, time_limit_s: Optional[float]) -> Dict[str, Any]:
    """Opciones de HiGHS comunes a ambos backends."""
    options: Dict[str, Any] = {}
    if problem.binary.any():
        options["mip_rel_gap"] = mip_gap
        options["mip_feasibility_tolerance"] = _MIP_FEASIBILITY_TOL
    if time_limit_s is not None:
        options["time_limit"] = float(time_limit_s)
    return options


# ---------------------------------------------------------------------------
# HiGHS directo
# ---------------------------------------------------------------------------
def solve_highspy(
    problem: DispatchProblem, mip_gap: float, time_limit_s: Optional[float]
) -> DispatchSolution:
    """Resuelve con ``highspy`` a partir de matrices dispersas.

    Raises:
        OracleInfeasibleError: Problema infactible.
        OracleSolveError: Cualquier otro término no óptimo.
    """
    started = time.perf_counter()
    p, T, J = problem, problem.n_steps, problem.n_segments
    dt, n = p.dt_h, T * J
    bin_steps = np.flatnonzero(p.binary)
    nb = bin_steps.size

    # Bloques de columnas: pc | pd | u | c | d | s | v | z   (los dos últimos, solo con riesgo)
    S = p.n_scenarios
    sizes = (T, T, nb, n, n, n + J, min(S, 1), S)
    offsets = np.concatenate(([0], np.cumsum(sizes)))
    n_cols = int(offsets[-1])
    eye_t, eye_n = sp.identity(T, format="csr"), sp.identity(n, format="csr")
    sum_j = sp.kron(eye_t, np.ones((1, J)), format="csr")
    pad = sp.csr_matrix((n, J))
    state_now, state_next = sp.hstack([eye_n, pad], "csr"), sp.hstack([pad, eye_n], "csr")
    sum_state = sp.kron(sp.identity(T + 1, format="csr"), np.ones((1, J)), format="csr")

    rows: List[sp.csr_matrix] = []
    lower: List[np.ndarray] = []
    upper: List[np.ndarray] = []

    def add(blocks: Dict[int, sp.spmatrix], lo: np.ndarray, up: np.ndarray) -> None:
        m = lo.size
        full = [blocks.get(k, sp.csr_matrix((m, size))) for k, size in enumerate(sizes)]
        rows.append(sp.hstack(full, format="csr"))
        lower.append(lo)
        upper.append(up)

    leak = 1.0 - p.alpha
    zeros_t, inf_t = np.zeros(T), np.full(T, np.inf)
    add({0: -p.eta_charge * dt * eye_t, 3: sum_j}, zeros_t, zeros_t)
    parasitic = np.full(T, p.aux_mw * dt + leak * p.base_mwh)
    drain: Dict[int, sp.spmatrix] = {1: -dt / p.eta_discharge * eye_t, 4: sum_j}
    if leak != 0.0:
        drain[5] = -leak * sum_state[:T]
    add(drain, parasitic, parasitic)
    add({3: -eye_n, 4: eye_n, 5: state_next - state_now}, np.zeros(n), np.zeros(n))
    reserved = np.flatnonzero(p.min_energy > 0.0)
    if reserved.size:
        add({5: sum_state[reserved]}, p.min_energy[reserved], np.full(reserved.size, np.inf))
    if nb:
        pick = eye_t[bin_steps]
        ub_c, ub_d = p.charge_ub[bin_steps], p.discharge_ub[bin_steps]
        no_limit = np.full(nb, -np.inf)
        add({0: pick, 2: -sp.diags(ub_c)}, no_limit, np.zeros(nb))
        add({1: pick, 2: sp.diags(ub_d)}, no_limit, ub_d)
    if p.ramp_mw_per_h is not None:
        delta = p.ramp_mw_per_h * dt
        diff = sp.identity(T, format="csr") - sp.diags([np.ones(T - 1)], [-1], shape=(T, T), format="csr")
        anchor = np.zeros(T)
        anchor[0] = p.initial_net_mw
        add({0: -diff, 1: diff}, anchor - delta, anchor + delta)
    first, last = sum_state[[0]], sum_state[[T]]
    if p.initial_segments is None:
        add({5: first}, np.array([p.initial_energy]), np.array([p.initial_energy]))
    if p.terminal_mode == "fixed":
        add({5: last}, np.array([p.terminal_energy]), np.array([p.terminal_energy]))
    elif p.terminal_mode == "cyclic":
        closing = sp.diags([1.0, -1.0], [T * J, 0], shape=(J, n + J), format="csr")
        add({5: closing}, np.zeros(J), np.zeros(J))
    if S:
        gain = sp.csr_matrix(dt * p.price_deviation)
        add({0: -gain, 1: gain, 6: sp.csr_matrix(-np.ones((S, 1))), 7: sp.identity(S, format="csr")},
            np.zeros(S), np.full(S, np.inf))
    matrix = sp.vstack(rows, format="csc")

    cost = np.zeros(n_cols)
    cost[offsets[0] : offsets[1]] = p.price * dt
    cost[offsets[1] : offsets[2]] = (p.vom - p.price) * dt
    cost[offsets[3] : offsets[4]] = np.tile(p.charge_cost, T)
    cost[offsets[4] : offsets[5]] = np.tile(p.discharge_cost, T)
    if p.terminal_mode == "value_fn":
        cost[offsets[6] - J : offsets[6]] = -p.terminal_value
    col_lower, col_upper = np.zeros(n_cols), np.full(n_cols, np.inf)
    if S:
        cost[offsets[6]], cost[offsets[7] :] = -p.risk_weight, p.risk_weight / (p.tail * S)
        col_lower[offsets[6]] = -np.inf
    col_upper[offsets[0] : offsets[1]] = p.charge_ub
    col_upper[offsets[1] : offsets[2]] = p.discharge_ub
    col_upper[offsets[2] : offsets[3]] = 1.0
    col_upper[offsets[5] : offsets[6]] = np.tile(p.segment_caps, T + 1)
    if p.initial_segments is not None:
        col_lower[offsets[5] : offsets[5] + J] = p.initial_segments
        col_upper[offsets[5] : offsets[5] + J] = p.initial_segments

    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n_cols, matrix.shape[0]
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, col_lower, col_upper
    lp.row_lower_, lp.row_upper_ = np.concatenate(lower), np.concatenate(upper)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_ = matrix.indptr, matrix.indices
    lp.a_matrix_.value_ = matrix.data
    if nb:
        kinds = np.full(n_cols, highspy.HighsVarType.kContinuous, dtype=object)
        kinds[offsets[2] : offsets[3]] = highspy.HighsVarType.kInteger
        lp.integrality_ = kinds.tolist()
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    for name, value in _highs_options(p, mip_gap, time_limit_s).items():
        solver.setOptionValue(name, value)
    if solver.passModel(lp) == highspy.HighsStatus.kError:
        raise OracleSolveError("HiGHS rechazó el modelo.")
    built = time.perf_counter()
    solver.run()
    solved = time.perf_counter()

    status = solver.getModelStatus()
    if status in (highspy.HighsModelStatus.kInfeasible, highspy.HighsModelStatus.kUnboundedOrInfeasible):
        raise OracleInfeasibleError(_INFEASIBLE)
    if status != highspy.HighsModelStatus.kOptimal:
        raise OracleSolveError(f"HiGHS terminó sin óptimo: {solver.modelStatusToString(status)}.")
    x = np.asarray(solver.getSolution().col_value, dtype=np.float64)
    info = solver.getInfo()
    return DispatchSolution(
        charge=x[offsets[0] : offsets[1]],
        discharge=x[offsets[1] : offsets[2]],
        cell_charge=x[offsets[3] : offsets[4]].reshape(T, J),
        cell_discharge=x[offsets[4] : offsets[5]].reshape(T, J),
        segments=x[offsets[5] : offsets[6]].reshape(T + 1, J),
        objective=float(info.objective_function_value),
        mip_gap=float(info.mip_gap) if nb else 0.0,
        build_time_s=built - started,
        solve_time_s=solved - built,
    )


# ---------------------------------------------------------------------------
# Pyomo
# ---------------------------------------------------------------------------
def build_pyomo_model(problem: DispatchProblem) -> Any:
    """Construye el ``ConcreteModel`` equivalente (extensible para el MPC)."""
    import pyomo.environ as pyo

    p, T, J, dt = problem, problem.n_steps, problem.n_segments, problem.dt_h
    leak = 1.0 - p.alpha
    m = pyo.ConcreteModel("bess_dispatch")
    m.T = pyo.RangeSet(0, T - 1)
    m.S = pyo.RangeSet(0, T)
    m.J = pyo.RangeSet(0, J - 1)
    m.B = pyo.Set(initialize=np.flatnonzero(p.binary).tolist(), ordered=True)
    m.pc = pyo.Var(m.T, bounds=lambda _, t: (0.0, float(p.charge_ub[t])))
    m.pd = pyo.Var(m.T, bounds=lambda _, t: (0.0, float(p.discharge_ub[t])))
    m.u = pyo.Var(m.B, domain=pyo.Binary)
    m.c = pyo.Var(m.T, m.J, domain=pyo.NonNegativeReals)
    m.d = pyo.Var(m.T, m.J, domain=pyo.NonNegativeReals)
    m.s = pyo.Var(m.S, m.J, bounds=lambda _, t, j: (0.0, float(p.segment_caps[j])))

    def stored(t: int) -> Any:
        return pyo.quicksum(m.s[t, j] for j in m.J)

    m.charge_split = pyo.Constraint(
        m.T, rule=lambda _, t: pyo.quicksum(m.c[t, j] for j in m.J) == p.eta_charge * dt * m.pc[t]
    )
    m.discharge_split = pyo.Constraint(
        m.T,
        rule=lambda _, t: pyo.quicksum(m.d[t, j] for j in m.J)
        == dt / p.eta_discharge * m.pd[t]
        + p.aux_mw * dt
        + leak * p.base_mwh
        + (leak * stored(t) if leak != 0.0 else 0.0),
    )
    m.balance = pyo.Constraint(
        m.T, m.J, rule=lambda _, t, j: m.s[t + 1, j] == m.s[t, j] + m.c[t, j] - m.d[t, j]
    )
    m.R = pyo.Set(initialize=np.flatnonzero(p.min_energy > 0.0).tolist(), ordered=True)
    m.reserve = pyo.Constraint(m.R, rule=lambda _, t: stored(t) >= float(p.min_energy[t]))
    m.only_charge = pyo.Constraint(m.B, rule=lambda _, t: m.pc[t] <= float(p.charge_ub[t]) * m.u[t])
    m.only_discharge = pyo.Constraint(
        m.B, rule=lambda _, t: m.pd[t] <= float(p.discharge_ub[t]) * (1 - m.u[t])
    )
    if p.ramp_mw_per_h is not None:
        delta = p.ramp_mw_per_h * dt

        def ramp_rule(_: Any, t: int) -> Any:
            previous = p.initial_net_mw if t == 0 else m.pd[t - 1] - m.pc[t - 1]
            return (-delta, m.pd[t] - m.pc[t] - previous, delta)

        m.ramp = pyo.Constraint(m.T, rule=ramp_rule)
    if p.initial_segments is None:
        m.initial = pyo.Constraint(expr=stored(0) == p.initial_energy)
    else:
        for j in m.J:
            m.s[0, j].fix(float(p.initial_segments[j]))
    if p.terminal_mode == "fixed":
        m.terminal = pyo.Constraint(expr=stored(T) == p.terminal_energy)
    elif p.terminal_mode == "cyclic":
        m.terminal = pyo.Constraint(m.J, rule=lambda _, j: m.s[T, j] == m.s[0, j])
    energy_cost = pyo.quicksum(
        dt * (float(p.price[t]) * m.pc[t] + (p.vom - float(p.price[t])) * m.pd[t]) for t in m.T
    )
    wear = pyo.quicksum(
        float(p.charge_cost[j]) * m.c[t, j] + float(p.discharge_cost[j]) * m.d[t, j]
        for j in m.J
        if p.charge_cost[j] or p.discharge_cost[j]
        for t in m.T
    )
    final_value = p.terminal_value * stored(T) if p.terminal_mode == "value_fn" else 0.0
    risk = 0.0
    if p.n_scenarios:
        deviation = np.asarray(p.price_deviation)
        m.K = pyo.RangeSet(0, p.n_scenarios - 1)
        m.v, m.z = pyo.Var(), pyo.Var(m.K, domain=pyo.NonNegativeReals)
        m.shortfall = pyo.Constraint(m.K, rule=lambda _, k: m.z[k] >= m.v - pyo.quicksum(
            dt * float(deviation[k, t]) * (m.pd[t] - m.pc[t]) for t in m.T if deviation[k, t] != 0.0))
        risk = p.risk_weight * (m.v - pyo.quicksum(m.z[k] for k in m.K) / (p.tail * p.n_scenarios))
    m.cost = pyo.Objective(expr=energy_cost + wear - final_value - risk, sense=pyo.minimize)
    return m


def solve_pyomo(
    problem: DispatchProblem, mip_gap: float, time_limit_s: Optional[float]
) -> DispatchSolution:
    """Resuelve el modelo de Pyomo con HiGHS (``highspy``).

    Raises:
        OracleInfeasibleError: Problema infactible.
        OracleSolveError: Cualquier otro término no óptimo.
    """
    import pyomo.environ as pyo

    started = time.perf_counter()
    model = build_pyomo_model(problem)
    solver = pyo.SolverFactory("highs")
    for name, value in _highs_options(problem, mip_gap, time_limit_s).items():
        solver.options[name] = value
    built = time.perf_counter()
    results = solver.solve(model, load_solutions=False)
    solved = time.perf_counter()
    condition = results.solver.termination_condition
    if condition in (
        pyo.TerminationCondition.infeasible,
        pyo.TerminationCondition.infeasibleOrUnbounded,
    ):
        raise OracleInfeasibleError(_INFEASIBLE)
    if condition != pyo.TerminationCondition.optimal:
        raise OracleSolveError(f"Pyomo/HiGHS terminó sin óptimo: {condition}.")
    model.solutions.load_from(results)
    T, J = problem.n_steps, problem.n_segments

    def values(var: Any, *shape: int) -> np.ndarray:
        return np.fromiter((v.value for v in var.values()), dtype=np.float64).reshape(shape)

    objective = float(pyo.value(model.cost))
    bound = float(results.problem.lower_bound) if problem.binary.any() else objective
    gap = abs(objective - bound) / max(abs(objective), 1e-9) if math.isfinite(bound) else math.inf
    return DispatchSolution(
        charge=values(model.pc, T),
        discharge=values(model.pd, T),
        cell_charge=values(model.c, T, J),
        cell_discharge=values(model.d, T, J),
        segments=values(model.s, T + 1, J),
        objective=objective,
        mip_gap=gap,
        build_time_s=built - started,
        solve_time_s=solved - built,
    )


SOLVERS: Final[Dict[str, Callable[[DispatchProblem, float, Optional[float]], DispatchSolution]]] = {
    "pyomo": solve_pyomo,
    "highspy": solve_highspy,
}
