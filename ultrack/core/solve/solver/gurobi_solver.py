import functools
import logging
import os
import uuid
from pathlib import Path
from typing import Any, List, Literal, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from numpy.typing import ArrayLike
from skimage.util._map_array import ArrayMap

from ultrack.config.config import TrackingConfig
from ultrack.core.solve.solver.base_solver import BaseSolver
from ultrack.core.solve.solver.pieces import solve_pieces
from ultrack.utils.array import assert_same_length, make_array_writeable
from ultrack.utils.constants import NO_PARENT

LOG = logging.getLogger(__name__)

_BLOCKS = {"node": 0, "appear": 1, "disappear": 2, "division": 3}

# python-mip's LP_Method values (TrackingConfig.method) as Gurobi's Method parameter, but for
# python-mip's default (0, Gurobi's concurrent root, Method 3): Method 3 is nondeterministic, its
# solution depending on which of its threads finishes first, so on the machine's load (one of four
# identical solves of a 25-frame window at once found a different solution, 0.01% lower, inside
# the 0.1% gap). Gurobi's deterministic concurrent method (4) gives the same solution every time.
_GUROBI_METHOD = {0: 4, 1: 1, 2: 0, 3: 2, 4: 2}


@functools.lru_cache(maxsize=None)
def gurobi_available() -> bool:
    """Whether gurobipy can be imported and its license starts an environment."""
    try:
        import gurobipy as gp

        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        env.dispose()
        return True
    except Exception as e:  # no gurobipy, or no license
        LOG.info(f"Gurobi is not available: {e}")
        return False


class GurobiSolver(BaseSolver):
    def __init__(
        self,
        config: TrackingConfig,
    ) -> None:
        """Cell-tracking ILP built in Gurobi through its matrix API.

        The same model as `MIPSolver` with Gurobi (the same variables in the same order: nodes,
        appearances, disappearances, divisions and edges; the same objective; the same rows in the
        same order; the parameters python-mip sets), given to Gurobi as arrays instead of one
        Python expression per constraint. On one million constraints the model takes about 10 s to
        build instead of 44 s.

        Parameters
        ----------
        config : TrackingConfig
            Tracking configuration parameters.
        """
        self._config = config
        self.reset()

    def reset(self) -> None:
        """Sets model to an empty state."""
        print("Using Gurobi solver")
        self._built = None
        self._var = None
        self._forward_map = None
        self._backward_map = None
        self._edges_df = None
        self._n = 0
        self._objective: List[np.ndarray] = []
        # row blocks in the order they are added:
        # ("standard",), ("pairs", sources, targets) or (columns, coefficients, sense, rhs)
        self._rows: List[tuple] = []
        self._x = None
        self._status = None

    def add_nodes(
        self,
        indices: ArrayLike,
        is_first_t: ArrayLike,
        is_last_t: ArrayLike,
        is_border: ArrayLike = False,
        nodes_prob: Optional[ArrayLike] = None,
    ) -> None:
        """Add nodes slack variables to gurobi model.

        Parameters
        ----------
        indices : ArrayLike
            Nodes indices.
        is_first_t : ArrayLike
            Boolean array indicating if it belongs to first time point and it won't receive appearance penalization.
        is_last_t : ArrayLike
            Boolean array indicating if it belongs to last time point and it won't receive disappearance penalization.
        is_border : ArrayLike
            Boolean array indicating if it belongs to the border and it won't receive (dis)apperance penalization.
            Default: False
        nodes_prob: Optional[ArrayLike]
            If provided assigns a node probability score to the objective function.
        """
        if self._n:
            raise ValueError("Nodes have already been added.")

        assert_same_length(
            indices=indices,
            is_first_t=is_first_t,
            is_last_t=is_last_t,
            nodes_prob=nodes_prob,
        )
        LOG.info("# %s nodes at starting `t`.", np.sum(is_first_t))
        LOG.info("# %s nodes at last `t`.", np.sum(is_last_t))

        appear = np.logical_not(is_first_t | is_border) * self._config.appear_weight
        disappear = (
            np.logical_not(is_last_t | is_border) * self._config.disappear_weight
        )

        indices = make_array_writeable(np.asarray(indices, dtype=int))
        self._backward_map = np.array(indices, copy=True)
        self._forward_map = ArrayMap(indices, np.arange(len(indices)))
        n = self._n = len(indices)

        if nodes_prob is None:
            node_weights = np.zeros(n)
        else:
            node_weights = self._config.apply_link_function(np.asarray(nodes_prob))

        self._objective = [
            np.broadcast_to(node_weights, (n,)).astype(float),
            np.broadcast_to(appear, (n,)).astype(float),
            np.broadcast_to(disappear, (n,)).astype(float),
            np.full(n, float(self._config.division_weight)),
        ]
        self._built = None

    def add_edges(
        self, sources: ArrayLike, targets: ArrayLike, weights: ArrayLike
    ) -> None:
        """Add edges to model and applies weights link function from config.

        Parameters
        ----------
        source : ArrayLike
            Array of integers indicating source indices.
        targets : ArrayLike
            Array of integers indicating target indices.
        weights : ArrayLike
            Array of weights, input to the link function.
        """
        if self._edges_df is not None:
            raise ValueError("Edges have already been added.")

        assert_same_length(sources=sources, targets=targets, weights=weights)

        weights = self._config.apply_link_function(weights.astype(float))
        LOG.info("transformed edge weights %s", weights)

        sources = self._forward_map[
            make_array_writeable(np.asarray(sources, dtype=int))
        ]
        targets = self._forward_map[
            make_array_writeable(np.asarray(targets, dtype=int))
        ]

        self._edges_df = pd.DataFrame(
            np.asarray([sources, targets]).T, columns=["sources", "targets"]
        )
        self._objective.append(np.asarray(weights, dtype=float))
        self._built = None

    def set_standard_constraints(self) -> None:
        """Sets standard biological/flow constraints:
        - single incoming node (no fusion);
        - flow conservation (begin and end requires slack variables);
        - divisions only from existing nodes;
        """
        if self._edges_df is None:
            raise ValueError("Edges must be added before the standard constraints.")
        self._rows.append(("standard",))
        self._built = None

    def add_overlap_constraints(self, sources: ArrayLike, targets: ArrayLike) -> None:
        """Add constraints such that `source` and `target` can't be present in the same solution.

        Parameters
        ----------
        source : ArrayLike
            Source nodes indices.
        target : ArrayLike
            Target nodes indices.
        """
        sources = self._forward_map[
            make_array_writeable(np.asarray(sources, dtype=int))
        ]
        targets = self._forward_map[
            make_array_writeable(np.asarray(targets, dtype=int))
        ]
        self._rows.append(("pairs", np.asarray(sources), np.asarray(targets)))
        self._built = None

    def _add_single_variable_rows(self, columns: np.ndarray, value: bool) -> None:
        for c in columns:
            self._rows.append(
                ([int(c)], [1.0], ">" if value else "<", 1.0 if value else 0.0)
            )
        self._built = None

    def enforce_nodes_solution_value(
        self,
        indices: ArrayLike,
        variable: Literal["appear", "disappear", "division", "node"],
        value: bool,
    ) -> None:
        """Constraints given nodes' variables to 1.

        Parameters
        ----------
        indices : ArrayLike
            Nodes indices.
        variable : str
            Slack variable to constraint.
        value : bool
            Value to constraint to.
        """
        indices = self._forward_map[
            make_array_writeable(np.asarray(indices, dtype=int))
        ]
        self._add_single_variable_rows(_BLOCKS[variable] * self._n + indices, value)

    def enforce_edges_solution_value(
        self,
        sources: ArrayLike,
        targets: ArrayLike,
        value: bool,
    ) -> None:
        """Constraints given nodes' variables to 1.

        Parameters
        ----------
        source : ArrayLike
            Array of integers indicating source indices (at time T - 1).
        targets : ArrayLike
            Array of integers indicating target indices (at time T).
        value : bool
            Value to constraint to.
        """
        if self._edges_df is None:
            raise ValueError("Edges must be added before enforcing their value.")

        sources = self._forward_map[
            make_array_writeable(np.asarray(sources, dtype=int))
        ]
        targets = self._forward_map[
            make_array_writeable(np.asarray(targets, dtype=int))
        ]

        match = pd.merge(
            self._edges_df.reset_index(),
            pd.DataFrame({"sources": sources, "targets": targets}),
            on=["sources", "targets"],
            validate="1:1",
        )
        if len(match) != len(sources):
            raise ValueError(
                f"{len(sources) - len(match)} edges were not found at `enforce_edges_solution_value`."
            )
        self._add_single_variable_rows(4 * self._n + match["index"].to_numpy(), value)

    def set_nodes_sum(self, indices: ArrayLike, total_sum: int) -> None:
        """Set indices sum to total_sum as constraint.

        sum_i nodes[i] = total_sum

        Parameters
        ----------
        indices : ArrayLike
            Nodes indices.
        total_sum : int
            Total sum of nodes' variables.
        """
        indices = self._forward_map[
            make_array_writeable(np.asarray(indices, dtype=int))
        ]
        self._rows.append(
            ([int(i) for i in indices], [1.0] * len(indices), "=", float(total_sum))
        )
        self._built = None

    def _standard_rows(self) -> sp.csr_matrix:
        """The three rows per node of `MIPSolver.set_standard_constraints`, in its order:
        (edges into i) + appear_i - node_i = 0, node_i + division_i - (edges out of i) - disappear_i = 0
        and node_i - division_i >= 0."""
        n, e = self._n, len(self._edges_df)
        nodes, appear, disappear, division, edges = 0, n, 2 * n, 3 * n, 4 * n
        src = self._edges_df["sources"].to_numpy()
        tgt = self._edges_df["targets"].to_numpy()
        # edges into and out of each node, in edge order (as pandas' groupby keeps them)
        inc = np.argsort(tgt, kind="stable")
        inc_ptr = np.searchsorted(tgt[inc], np.arange(n + 1))
        out = np.argsort(src, kind="stable")
        out_ptr = np.searchsorted(src[out], np.arange(n + 1))
        n_in, n_out = np.diff(inc_ptr), np.diff(out_ptr)

        lengths = np.stack([n_in + 2, n_out + 3, np.full(n, 2)], axis=1).ravel()
        indptr = np.concatenate([[0], np.cumsum(lengths)])
        start_in, start_flow, start_div = (indptr[r:-1:3] for r in range(3))
        cols = np.empty(indptr[-1], dtype=np.int64)
        vals = np.empty(indptr[-1])
        k = np.arange(n)

        def put(positions: np.ndarray, columns: np.ndarray, value: float) -> None:
            cols[positions] = columns
            vals[positions] = value

        # row 3k: edges into k (+1), appear_k (+1), node_k (-1)
        rank_in = np.arange(e) - inc_ptr[tgt[inc]]
        put(start_in[tgt[inc]] + rank_in, edges + inc, 1.0)
        put(start_in + n_in, appear + k, 1.0)
        put(start_in + n_in + 1, nodes + k, -1.0)
        # row 3k + 1: node_k (+1), division_k (+1), edges out of k (-1), disappear_k (-1)
        rank_out = np.arange(e) - out_ptr[src[out]]
        put(start_flow, nodes + k, 1.0)
        put(start_flow + 1, division + k, 1.0)
        put(start_flow[src[out]] + 2 + rank_out, edges + out, -1.0)
        put(start_flow + 2 + n_out, disappear + k, -1.0)
        # row 3k + 2: node_k (+1), division_k (-1)
        put(start_div, nodes + k, 1.0)
        put(start_div + 1, division + k, -1.0)
        return sp.csr_matrix((vals, cols, indptr), shape=(3 * n, 4 * n + e))

    def _matrix(self) -> tuple:
        """The constraint matrix (CSR), senses and right-hand sides, rows in the order added."""
        n, e = self._n, len(self._edges_df)
        width = 4 * n + e
        blocks, senses, rhs = [], [], []
        for row in self._rows:
            if row[0] == "standard":
                blocks.append(self._standard_rows())
                senses.append(np.array(["=", "=", ">"] * n))
                rhs.append(np.zeros(3 * n))
            elif row[0] == "pairs":
                s, t = row[1], row[2]
                m = len(s)
                columns = np.stack([s, t], axis=1).ravel()
                blocks.append(
                    sp.csr_matrix(
                        (np.ones(2 * m), columns, np.arange(0, 2 * m + 1, 2)),
                        shape=(m, width),
                    )
                )
                senses.append(np.full(m, "<"))
                rhs.append(np.ones(m))
            else:
                columns, coefficients, sense, value = row
                blocks.append(
                    sp.csr_matrix(
                        (coefficients, columns, [0, len(columns)]), shape=(1, width)
                    )
                )
                senses.append(np.array([sense]))
                rhs.append(np.array([value]))
        if not blocks:
            return sp.csr_matrix((0, width)), np.array([], dtype=str), np.zeros(0)
        return (
            sp.vstack(blocks, format="csr"),
            np.concatenate(senses),
            np.concatenate(rhs),
        )

    def _params(self) -> dict:
        """The parameters python-mip sets for Gurobi (see `_GUROBI_METHOD` for the method)."""
        config = self._config
        params = {
            "TimeLimit": config.time_limit,
            "NodeLimit": float(2**30),
            "SolutionLimit": 2**30,
            "IntFeasTol": 1e-6,
            "FeasibilityTol": 1e-6,
            "OptimalityTol": 1e-6,
            "Method": _GUROBI_METHOD.get(config.method, 4),
            "Seed": 0,
            "PoolSolutions": 10,
            "MIPGap": config.solution_gap,
            "MIPGapAbs": 1e-10,
        }
        if config.method == 4:
            params["Crossover"] = 0
        if config.n_threads >= 1:
            params["Threads"] = config.n_threads
        return params

    def _build(self, matrix: Optional[tuple] = None) -> Any:
        """The model in Gurobi, with the parameters python-mip sets for it."""
        import gurobipy as gp
        from gurobipy import GRB

        if self._edges_df is None:
            raise ValueError("Nodes and edges must be added before solving.")

        model = gp.Model()
        for name, value in self._params().items():
            model.setParam(name, value)

        objective = np.concatenate(self._objective)
        x = model.addMVar(len(objective), vtype=GRB.BINARY, obj=objective)
        model.ModelSense = GRB.MAXIMIZE
        matrix, senses, rhs = self._matrix() if matrix is None else matrix
        if matrix.shape[0]:
            model.addMConstr(matrix, x, senses, rhs)
        model.update()
        self._built, self._var = model, x
        return model

    def _cores(self) -> int:
        """Gurobi's threads: `n_threads` when set, else the cores this process may use."""
        if self._config.n_threads >= 1:
            return self._config.n_threads
        if hasattr(os, "sched_getaffinity"):
            return len(os.sched_getaffinity(0))
        return os.cpu_count() or 1

    @property
    def _model(self) -> Any:
        """The Gurobi model of the variables and constraints added so far (for example to
        `write` it)."""
        return self._built if self._built is not None else self._build()

    def optimize(self) -> float:
        """Optimizes the model: as groups of its independent pieces solved at once
        (`ultrack.core.solve.solver.pieces`) when it has more than one sizeable group, else
        whole (as also when the model was built first, through `_model`)."""
        if self._built is None:
            if self._edges_df is None:
                raise ValueError("Nodes and edges must be added before solving.")
            matrix = self._matrix()
            found = solve_pieces(
                *matrix,
                np.concatenate(self._objective),
                self._params(),
                self._cores(),
            )
            if found is not None:
                self._status, self._x, objective = found
                return objective
            self._build(matrix)
        model = self._model
        model.optimize()
        self._status = model.Status
        self._x = self._var.X if model.SolCount > 0 else None
        return model.ObjVal if model.SolCount > 0 else float("nan")

    def solution(self) -> pd.DataFrame:
        """Returns the nodes present on the solution.

        Returns
        -------
        pd.DataFrame
            Dataframe indexed by nodes as indices and their parent (NA if orphan).
        """
        from gurobipy import GRB

        if self._status == GRB.INFEASIBLE:
            model_path = Path(".") / f"{uuid.uuid4()}_tracking.lp"
            self._model.write(str(model_path.absolute()))
            raise ValueError(
                f"Infeasible solution found. Exported tracking LP to {model_path.absolute()} for debugging."
            )
        if self._x is None:
            raise ValueError(
                f"Solver must be optimized before returning solution. It had status {self._status}"
            )
        if self._status != GRB.OPTIMAL:
            LOG.warning(
                f"Solver status {self._status}. Search interrupted before conclusion."
            )

        n = self._n
        nodes = self._backward_map[np.flatnonzero(self._x[:n] > 0.5)]
        LOG.info("Solution nodes\n%s", nodes)

        if len(nodes) == 0:
            raise ValueError("Something went wrong, nodes solution is empty.")

        nodes = pd.DataFrame(data=NO_PARENT, index=nodes, columns=["parent_id"])

        chosen = np.flatnonzero(self._x[4 * n :] > 0.5)
        edges = self._backward_map[self._edges_df.loc[chosen].values]
        LOG.info("Solution edges\n%s", edges)

        if len(edges) == 0:
            raise ValueError("Something went wrong, edges solution is empty")

        edges = pd.DataFrame(data=edges[:, 0], index=edges[:, 1], columns=["parent_id"])
        nodes.update(edges)

        return nodes
