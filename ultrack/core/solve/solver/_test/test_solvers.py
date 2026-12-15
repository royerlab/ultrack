import numpy as np
import pandas as pd
import pytest

from ultrack.config.config import MainConfig
from ultrack.core.solve.solver.gurobi_solver import GurobiSolver, gurobi_available
from ultrack.core.solve.solver.mip_solver import MIPSolver
from ultrack.core.solve.sqltracking import SQLTracking, _check_inside_border

SOLVERS = pytest.mark.parametrize(
    "solver_type",
    [
        MIPSolver,
        pytest.param(
            GurobiSolver,
            marks=pytest.mark.skipif(not gurobi_available(), reason="needs Gurobi"),
        ),
    ],
)


@pytest.mark.parametrize(
    "config_content",
    [
        {
            "tracking.appear_weight": -0.25,
            "tracking.disappear_weight": -1.0,
            "tracking.division_weight": -0.5,
            "tracking.link_function": "identity",
            "tracking.bias": 0,
        }
    ],
    indirect=True,
)
@SOLVERS
def test_solvers_optimize(config_instance: MainConfig, solver_type: type) -> None:
    """
    This demo builds a very simple graph with 7 nodes and a single overlap constraint (2,5)
    and a two possible divisions on 2 and 6.

    Edge -C- denotes contraint.

    Graph:

    1 - 0.5 - 2 - 0.5 - 3 - 0.5 - 4
              |  \\             /      \\ due linting software
              C   1.0      0.9
              |       \\  /
              5 - 0.5 - 6 - 0.7 - 7

    Solution:

    1 - 0.5 - 2 - 0.5 - 3 - 0.5 - 4
                \
                  1.0
                     \
                       6 - 0.7 - 7

    Result: 0.5 + 0.5 + 1.0 + 0.7 - division_weight
    """
    solver = solver_type(config_instance.tracking_config)

    nodes = np.array([1, 2, 3, 4, 5, 6, 7])
    is_first = np.array([1, 0, 0, 0, 0, 0, 0], dtype=bool)
    is_last = np.array([0, 0, 0, 1, 0, 0, 1], dtype=bool)

    solver.add_nodes(nodes, is_first, is_last)

    edges = np.array([[1, 2], [2, 3], [2, 6], [3, 4], [5, 6], [6, 4], [6, 7]])

    weights = np.array([0.5, 0.5, 1.0, 0.5, 0.5, 0.9, 0.7])
    solver.add_edges(edges[:, 0], edges[:, 1], weights)

    solver.set_standard_constraints()

    solver.add_overlap_constraints([2], [5])

    objective = solver.optimize()
    solution = solver.solution()

    expected_solution = pd.DataFrame(
        data=[pd.NA, 1, 2, 3, 2, 6],
        index=[1, 2, 3, 4, 6, 7],
        columns=["parent_id"],
        dtype=pd.Int64Dtype(),
    )
    expected_edges = np.array([1, 1, 1, 1, 0, 0, 1], dtype=bool)

    assert solution.shape == expected_solution.shape
    assert np.all(solution.index.isin(expected_solution.index))
    assert np.all(
        expected_solution.loc[solution.index, "parent_id"] == solution["parent_id"]
    )
    assert np.allclose(
        objective,
        weights[expected_edges].sum() + config_instance.tracking_config.division_weight,
    )


@SOLVERS
def test_fixed_nodes_constraint_solver(
    config_instance: MainConfig, solver_type: type
) -> None:
    """
    Same graph as before but with a fixed division on node 6.

    Edge -C- denotes contraint.

    Graph:

    1 - 0.5 - 2 - 0.5 - 3 - 0.5 - 4
              |  \\             /      \\ due linting software
              C   1.0      0.9
              |       \\  /
              5 - 0.5 - 6 - 0.7 - 7
                        ^
                        |
            THIS WILL IS FIXED AS DIVISION

    Solution:

    1 - 0.5 - 2                   4
                \\              /
                  1.0      0.9
                     \\  /
                       6 - 0.7 - 7

    Result: 0.5 + 1.0 + 0.7 + 0.9 - division_weight
    """
    solver = solver_type(config_instance.tracking_config)

    nodes = np.array([1, 2, 3, 4, 5, 6, 7])
    is_first = np.array([1, 0, 0, 0, 0, 0, 0], dtype=bool)
    is_last = np.array([0, 0, 0, 1, 0, 0, 1], dtype=bool)

    solver.add_nodes(nodes, is_first, is_last)

    edges = np.array([[1, 2], [2, 3], [2, 6], [3, 4], [5, 6], [6, 4], [6, 7]])

    weights = np.array([0.5, 0.5, 1.0, 0.5, 0.5, 0.9, 0.7])
    solver.add_edges(edges[:, 0], edges[:, 1], weights)

    solver.set_standard_constraints()

    solver.add_overlap_constraints([2], [5])

    solver.enforce_nodes_solution_value([6], "division", True)

    objective = solver.optimize()
    solution = solver.solution()

    expected_solution = pd.DataFrame(
        data=[pd.NA, 1, 6, 2, 6],
        index=[1, 2, 4, 6, 7],
        columns=["parent_id"],
        dtype=pd.Int64Dtype(),
    )
    expected_edges = np.array([1, 0, 1, 0, 0, 1, 1], dtype=bool)

    assert solution.shape == expected_solution.shape
    assert np.all(solution.index.isin(expected_solution.index))
    assert np.all(
        expected_solution.loc[solution.index, "parent_id"] == solution["parent_id"]
    )
    assert np.allclose(
        objective,
        weights[expected_edges].sum() + config_instance.tracking_config.division_weight,
    )


@SOLVERS
def test_solver_with_node_probabilities(
    config_instance: MainConfig, solver_type: type
) -> None:
    """
    Edge -C- denotes contraint.

    Graph:

   0.3       0.7       1.0       1.0
    1 - 0.5 - 2 - 0.5 - 3 - 0.5 - 4
              |  \\             /      \\ due linting software
              C   1.0      0.9
              |       \\  /
              5 - 0.5 - 6 - 0.7 - 7
    node w.  0.5       1.0       1.0

    Solution:

   0.3       0.7       1.0       1.0
    1 - 0.5 - 2 - 0.5 - 3 - 0.5 - 4
                 \\
                  1.0
                      \\
                        6 - 0.7 - 7
    node w.  0.5       1.0       1.0

    Result: 0.3 + 0.7 + 1.0 + 1.0 + 1.0 + 1.0 +
            0.5 + 0.5 + 0.5 + 1.0 + 0.7 - division_weight
    """
    solver = solver_type(config_instance.tracking_config)

    nodes = np.array([1, 2, 3, 4, 5, 6, 7])
    nodes_probs = np.array([0.3, 0.7, 1.0, 1.0, 0.5, 1.0, 1.0])
    is_first = np.array([1, 0, 0, 0, 0, 0, 0], dtype=bool)
    is_last = np.array([0, 0, 0, 1, 0, 0, 1], dtype=bool)

    solver.add_nodes(nodes, is_first, is_last, nodes_prob=nodes_probs)

    edges = np.array([[1, 2], [2, 3], [2, 6], [3, 4], [5, 6], [6, 4], [6, 7]])

    weights = np.array([0.5, 0.5, 1.0, 0.5, 0.5, 0.9, 0.7])
    solver.add_edges(edges[:, 0], edges[:, 1], weights)

    solver.set_standard_constraints()

    solver.add_overlap_constraints([2], [5])

    objective = solver.optimize()
    solution = solver.solution()

    expected_solution = pd.DataFrame(
        data=[pd.NA, 1, 2, 3, 2, 6],
        index=[1, 2, 3, 4, 6, 7],
        columns=["parent_id"],
        dtype=pd.Int64Dtype(),
    )
    expected_edges = np.array([1, 1, 1, 1, 0, 0, 1], dtype=bool)

    assert solution.shape == expected_solution.shape
    assert np.all(solution.index.isin(expected_solution.index))
    assert np.all(
        expected_solution.loc[solution.index, "parent_id"] == solution["parent_id"]
    )
    assert np.allclose(
        objective,
        nodes_probs[expected_solution.index.to_numpy() - 1].sum()
        + weights[expected_edges].sum()
        + config_instance.tracking_config.division_weight,
    )


@SOLVERS
def test_fixed_edges_constraint_solver(
    config_instance: MainConfig, solver_type: type
) -> None:
    """
    Same graph as before but with a fixed division on node 6.

    Edge -C- denotes contraint.

    Graph:

    1 - 0.5 - 2 - 0.5 - 3 - 0.5 - 4
              |  \\             /      \\ due linting software
              C   1.0      0.9
              |       \\  /
              5 - 0.5 - 6 - 0.7 - 7
                             ^
                             |
                        FORBIDDEN EDGE

    Solution:

    1 - 0.5 - 2                   4
                \\              /
                  1.0      0.9
                     \\  /
                       6

    Result: 0.5 + 1.0 + 0.9
    """
    solver = solver_type(config_instance.tracking_config)

    nodes = np.array([1, 2, 3, 4, 5, 6, 7])
    is_first = np.array([1, 0, 0, 0, 0, 0, 0], dtype=bool)
    is_last = np.array([0, 0, 0, 1, 0, 0, 1], dtype=bool)

    solver.add_nodes(nodes, is_first, is_last)

    edges = np.array([[1, 2], [2, 3], [2, 6], [3, 4], [5, 6], [6, 4], [6, 7]])

    weights = np.array([0.5, 0.5, 1.0, 0.5, 0.5, 0.9, 0.7])
    solver.add_edges(edges[:, 0], edges[:, 1], weights)

    solver.set_standard_constraints()

    solver.add_overlap_constraints([2], [5])

    solver.enforce_edges_solution_value([6], [7], False)

    objective = solver.optimize()
    solution = solver.solution()

    expected_solution = pd.DataFrame(
        data=[pd.NA, 1, 6, 2],
        index=[1, 2, 4, 6],
        columns=["parent_id"],
        dtype=pd.Int64Dtype(),
    )
    expected_edges = np.array([1, 0, 1, 0, 0, 1, 0], dtype=bool)

    assert solution.shape == expected_solution.shape
    assert np.all(solution.index.isin(expected_solution.index))
    assert np.all(
        expected_solution.loc[solution.index, "parent_id"] == solution["parent_id"]
    )
    assert np.allclose(objective, weights[expected_edges].sum())


@pytest.mark.parametrize(
    "config_content",
    [
        {
            "tracking.image_border_size": (1, 3, 2),
        },
    ],
    indirect=True,
)
def test_add_nodes_with_is_border(config_instance: MainConfig):
    """
    Test the add_nodes method with the is_border parameter.

    Assuming TZYX shape = (10,10,10,10) and varying image_border_size
    Testing if node is inside the border in all combinations of z, y, x
    """
    solver = MIPSolver(config_instance.tracking_config)

    shape = (10, 10, 10, 10)  # TZYX

    data = {
        "id": np.arange(10),
        "t": np.concatenate([np.zeros(5), np.ones(5)]),
        "z": np.array([0, 0, 0, 0, 5, 0, 5, 9, 5, 9]),
        "y": np.array([5, 2, 2, 0, 5, 5, 2, 9, 5, 5]),
        "x": np.array([5, 5, 5, 0, 1, 1, 1, 9, 5, 9]),
    }
    df = pd.DataFrame(data)
    is_border = _check_inside_border(
        df, config_instance.tracking_config.image_border_size, shape=shape
    )

    # Assert that the is_border Series is as expected
    expected_is_border = np.asarray(
        [True, True, True, True, True, True, True, True, False, True]
    )
    np.testing.assert_array_equal(is_border, expected_is_border)

    # Add nodes to the solver
    solver.add_nodes(
        df["id"],
        # avoiding first and last nodes zero (dist)appearance cost
        np.zeros(10, dtype=bool),
        np.zeros(10, dtype=bool),
        is_border=is_border,
    )

    # Assertions to verify the nodes were added correctly
    assert solver._nodes is not None
    assert solver._appearances is not None
    assert solver._disappearances is not None
    assert solver._divisions is not None

    # Verify that the is_border values are correctly processed
    for idx, border in enumerate(is_border):
        if border:
            # Verify that appearance and disappearance weights are set to 0 for border nodes
            assert solver._appearances[idx].obj == 0
            assert solver._disappearances[idx].obj == 0
        else:
            assert (
                solver._appearances[idx].obj
                == config_instance.tracking_config.appear_weight
            )
            assert (
                solver._disappearances[idx].obj
                == config_instance.tracking_config.disappear_weight
            )


def _mip_rows(model) -> tuple:
    """A python-mip model as arrays: objective, and per row its sorted (column, coefficient) pairs, sense and rhs."""
    objective = np.array([var.obj for var in model.vars])
    rows = [
        (
            sorted((v.idx, c) for v, c in constr.expr.expr.items()),
            constr.expr.sense,
            -constr.expr.const,
        )
        for constr in model.constrs
    ]
    return objective, rows


def _construct(tracker: SQLTracking, solver) -> None:
    """`SQLTracking.construct_model`'s steps with a given solver."""
    layout = tracker._compute_layout(0)
    tracker._add_nodes(solver=solver, layout=layout)
    tracker._add_edges(solver=solver, layout=layout)
    solver.set_standard_constraints()
    tracker._add_overlap_constraints(solver=solver, layout=layout)
    tracker._add_boundary_constraints(solver=solver, layout=layout)


def test_gurobi_solver_builds_the_mip_solvers_model(
    linked_database_mock_data: MainConfig,
) -> None:
    config = linked_database_mock_data
    tracker = SQLTracking(config)
    mip_solver = MIPSolver(config.tracking_config)
    bulk = GurobiSolver(config.tracking_config)
    for solver in (mip_solver, bulk):
        _construct(tracker, solver)
        indices = solver._backward_map[:3]
        solver.enforce_nodes_solution_value(indices, "appear", True)
        solver.set_nodes_sum(indices, 2)
        edges = solver._edges_df.iloc[:2]
        solver.enforce_edges_solution_value(
            solver._backward_map[edges["sources"].to_numpy()],
            solver._backward_map[edges["targets"].to_numpy()],
            False,
        )

    objective, rows = _mip_rows(mip_solver._model)
    matrix, senses, rhs = bulk._matrix()
    np.testing.assert_array_equal(np.concatenate(bulk._objective), objective)
    assert matrix.shape[0] == len(rows) > 0
    for i, (pairs, sense, value) in enumerate(rows):
        row = matrix.getrow(i)
        assert sorted(zip(row.indices.tolist(), row.data.tolist())) == pairs
        assert senses[i] == sense and rhs[i] == value


@pytest.mark.skipif(not gurobi_available(), reason="needs Gurobi")
def test_gurobi_solver_finds_the_mip_solvers_solution(
    linked_database_mock_data: MainConfig,
) -> None:
    config = linked_database_mock_data
    config.tracking_config.solver_name = "GUROBI"
    solutions = []
    for solver_type in (MIPSolver, GurobiSolver):
        solver = solver_type(config.tracking_config)
        _construct(SQLTracking(config), solver)
        objective = solver.optimize()
        solutions.append((objective, solver.solution().sort_index()))
    (mip_objective, mip_solution), (objective, solution) = solutions
    assert objective == pytest.approx(mip_objective)
    pd.testing.assert_frame_equal(solution, mip_solution)


def test_pieces_are_packed_largest_first_onto_the_lightest_group() -> None:
    from ultrack.core.solve.solver.pieces import groups

    group, load = groups(np.array([1, 5, 3, 1, 2]), 2)
    assert load.tolist() == [6, 6] and group.tolist() == [0, 0, 1, 1, 1]


@pytest.mark.skipif(not gurobi_available(), reason="needs Gurobi")
def test_a_model_solved_in_pieces_is_feasible_and_as_good_as_whole(
    linked_database_mock_data: MainConfig,
) -> None:
    """Two copies of a model side by side, two independent pieces at least: solved as groups
    of pieces, a solution meeting every row, its objective within the gap of the optimum.
    """
    import gurobipy as gp
    import scipy.sparse as sp
    from gurobipy import GRB

    from ultrack.core.solve.solver.pieces import solve_pieces

    config = linked_database_mock_data
    solver = GurobiSolver(config.tracking_config)
    _construct(SQLTracking(config), solver)
    matrix, senses, rhs = solver._matrix()
    objective = np.concatenate(solver._objective)
    matrix = sp.block_diag([matrix, matrix], format="csr")
    senses, rhs = np.concatenate([senses, senses]), np.concatenate([rhs, rhs])
    objective = np.concatenate([objective, objective])

    status, x, found = solve_pieces(
        matrix, senses, rhs, objective, solver._params(), cores=2, min_threads=1
    )
    with gp.Model() as whole:
        y = whole.addMVar(len(objective), vtype=GRB.BINARY, obj=objective)
        whole.ModelSense = GRB.MAXIMIZE
        whole.addMConstr(matrix, y, senses, rhs)
        whole.setParam("MIPGap", 0)
        whole.optimize()
        best = whole.ObjVal

    rows = matrix @ np.round(x) - rhs
    assert status == GRB.OPTIMAL and found == pytest.approx(objective @ np.round(x))
    assert np.all(np.abs(rows[senses == "="]) < 1e-6)
    assert np.all(rows[senses == "<"] < 1e-6) and np.all(rows[senses == ">"] > -1e-6)
    assert found >= best - config.tracking_config.solution_gap * abs(best) - 1e-9
