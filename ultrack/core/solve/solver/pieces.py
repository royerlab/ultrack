"""The tracking ILP solved as groups of its independent pieces, each a Gurobi model of its own,
all at once.

Nodes couple only through their links and overlaps, so the model falls apart into connected
components of the graph joining each row to its columns (1,879 for 25 level-0 DaXi frames, the
largest holding 64% of the columns). Gurobi's presolve runs on one core and grows faster than the
model: that model presolves in 45 s whole and its largest piece in 11 s, so solving the pieces
at once took 62 s where the whole model took 89 s. Each group stops within the relative gap of
its own bound, so the whole does of the sum of the bounds.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

LOG = logging.getLogger(__name__)


def pieces(matrix: sp.csr_matrix) -> Tuple[np.ndarray, np.ndarray]:
    """The independent pieces of a model with constraint `matrix`: the connected components of
    the graph joining each row to its columns. The component of each column and of each row."""
    m, n = matrix.shape
    coo = matrix.tocoo()
    graph = sp.csr_matrix(
        (np.ones(coo.nnz, np.int8), (coo.col, n + coo.row)), shape=(n + m, n + m)
    )
    labels = connected_components(graph, directed=False)[1]
    return labels[:n], labels[n:]


def groups(sizes: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Components of `sizes` (columns each) packed into `k` groups, the largest first, each onto
    the lightest group so far: the group of each component and each group's columns."""
    load = np.zeros(k, np.int64)
    group = np.empty(len(sizes), np.int64)
    for c in np.argsort(-sizes, kind="stable"):
        g = int(np.argmin(load))
        group[c] = g
        load[g] += sizes[c]
    return group, load


def _solve_group(
    matrix: sp.csr_matrix,
    senses: np.ndarray,
    rhs: np.ndarray,
    objective: np.ndarray,
    columns: np.ndarray,
    rows: np.ndarray,
    params: dict,
    log: bool,
) -> Tuple[int, Optional[np.ndarray], Optional[float]]:
    """Columns `columns` and rows `rows` of the model as a Gurobi model of its own, solved: its
    status, solution (None if none was found) and objective."""
    import gurobipy as gp
    from gurobipy import GRB

    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", int(log))
        env.start()
        with gp.Model(env=env) as model:
            for name, value in params.items():
                model.setParam(name, value)
            x = model.addMVar(len(columns), vtype=GRB.BINARY, obj=objective[columns])
            model.ModelSense = GRB.MAXIMIZE
            if len(rows):
                model.addMConstr(
                    matrix[rows][:, columns], x, senses[rows], rhs[rows]
                )
            model.optimize()
            if not model.SolCount:
                return model.Status, None, None
            return model.Status, x.X, model.ObjVal


def _combined(statuses: List[int]) -> int:
    """The groups' statuses as one: infeasible if any is, else the first that is not optimal,
    else optimal."""
    from gurobipy import GRB

    if GRB.INFEASIBLE in statuses:
        return GRB.INFEASIBLE
    return next((s for s in statuses if s != GRB.OPTIMAL), GRB.OPTIMAL)


def solve_pieces(
    matrix: sp.csr_matrix,
    senses: np.ndarray,
    rhs: np.ndarray,
    objective: np.ndarray,
    params: dict,
    cores: int,
    min_threads: int = 4,
) -> Optional[Tuple[int, Optional[np.ndarray], float]]:
    """The model (maximize `objective` over binaries, rows `matrix` `senses` `rhs`) solved as
    groups of its independent pieces (`pieces`), all at once on threads (gurobipy releases the
    GIL while it solves); the solution is the groups' put together.

    As many groups as keep each no larger than the largest piece (the critical path), no more
    than `cores` // `min_threads`; each group's threads in proportion to its columns, the largest
    group's log shown. ``(status, x, objective)``, or None where there would be one group (solve
    the model whole).
    """
    if matrix.shape[0] == 0:
        return None
    columns, rows = pieces(matrix)
    sizes = np.bincount(columns)
    k = min(cores // min_threads, -(-len(objective) // int(sizes.max())))
    if k <= 1:
        return None
    group, load = groups(sizes, k)
    threads = np.maximum(min_threads, (cores * load) // load.sum())
    lead = int(np.argmax(load))
    parts = [
        (np.flatnonzero(group[columns] == g), np.flatnonzero(group[rows] == g))
        for g in range(k)
    ]

    def solve(g: int) -> Tuple[int, Optional[np.ndarray], Optional[float]]:
        return _solve_group(
            matrix,
            senses,
            rhs,
            objective,
            *parts[g],
            {**params, "Threads": int(threads[g])},
            g == lead,
        )

    with ThreadPoolExecutor(k) as pool:
        solved = list(pool.map(solve, range(k)))
    statuses = [status for status, _, _ in solved]
    LOG.info(
        f"Solved in {k} groups of independent pieces ({len(sizes)} pieces; columns "
        f"{load.tolist()}; threads {threads.tolist()}); statuses {statuses}"
    )
    if any(x is None for _, x, _ in solved):
        return _combined(statuses), None, float("nan")
    x = np.empty(len(objective))
    for (cols, _), (_, found, _) in zip(parts, solved):
        x[cols] = found
    return _combined(statuses), x, float(sum(value for _, _, value in solved))
