import logging
from concurrent.futures import as_completed
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Optional, Tuple

import pandas as pd
import sqlalchemy as sqla

from ultrack.config.config import MainConfig
from ultrack.core.database import NodeDB
from ultrack.core.solve.sqltracking import SQLTracking
from ultrack.utils.multiprocessing import PinnedWorkers, WorkerDiedError, core_shares

LOG = logging.getLogger(__name__)


def _solve_window(
    config: MainConfig,
    index: int,
    use_annotations: bool,
    use_ground_truth_match: bool,
) -> Tuple[int, pd.DataFrame, Any]:
    """A window built and solved as ``SQLTracking.__call__`` does, its solution and layout
    returned, not written (the process that started this worker writes it)."""
    tracker = SQLTracking(config)
    tracker.construct_model(index)
    if use_annotations:
        tracker.fix_annotations(index)
    elif use_ground_truth_match:
        tracker.fix_ground_truth_matches(index)
    tracker.solve()
    return index, tracker.solver.solution(), tracker._layout


def window_nodes(config: MainConfig, tracker: SQLTracking) -> list:
    """The nodes in each window (overlaps included): what sizes a window's model."""
    engine = sqla.create_engine(config.data_config.database_path)
    with engine.connect() as connection:
        per_t = dict(
            connection.execute(
                sqla.select(NodeDB.t, sqla.func.count()).group_by(NodeDB.t)
            ).all()
        )
    engine.dispose()
    limits = [tracker._window_limits(i, True) for i in range(tracker.num_batches)]
    return [sum(n for t, n in per_t.items() if a <= t <= b) for a, b in limits]


def _window_workers(config: MainConfig, tracker: SQLTracking) -> int:
    """Windows solved at once: no more than a round's windows, one per 8 cores (Gurobi on 8
    threads finds the solution it finds on 32, about as fast: its presolve is serial), and no
    more than 70% of the available memory holds at ~100 kB a node of the largest window.
    """
    from ultrack.core.segmentation.parallel import available_memory

    shares = core_shares(1)[0]
    cores = len(shares) if shares else 1
    n = max(1, min((tracker.num_batches + 1) // 2, cores // 8))
    memory = available_memory()
    if memory is not None and n > 1:
        per_window = 100_000 * max(window_nodes(config, tracker))
        n = max(1, min(n, int(0.7 * memory) // per_window))
    return n


def _solve_windows(
    config: MainConfig,
    tracker: SQLTracking,
    workers: int,
    use_annotations: bool,
    use_ground_truth_match: bool,
) -> None:
    """Every window, the even ones then the odd ones as ``solve`` does, each round's windows on
    `workers` processes at once, each solution written here as it comes back.

    An even window reads no other window's solution and an odd window only the even ones', so a
    round's windows in parallel give what solving them one after another gives.
    """
    try:
        with PinnedWorkers(core_shares(workers)) as pool:
            for parity in (0, 1):
                futures = [
                    pool.submit(
                        _solve_window,
                        config,
                        index,
                        use_annotations,
                        use_ground_truth_match,
                    )
                    for index in range(parity, tracker.num_batches, 2)
                ]
                for future in as_completed(futures):
                    index, solution, layout = future.result()
                    tracker._layout = layout  # the window committed as it was solved
                    tracker.add_solution(index, solution=solution, timeout=600)
                    LOG.info(f"Solved window {index} of {tracker.num_batches}")
    except BrokenProcessPool:
        raise WorkerDiedError(
            f"A worker process died while solving ({workers} workers), most likely killed for "
            "using more memory than available. Give the job more memory."
        ) from None


def solve(
    config: MainConfig,
    batch_index: Optional[int] = None,
    overwrite: bool = False,
    use_annotations: bool = False,
    use_ground_truth_match: bool = False,
    n_workers: Optional[int] = None,
) -> None:
    """Compute tracking by selecting nodes with maximum flow from database.

    Parameters
    ----------
    config : MainConfig
        Configuration parameters.
    batch_index : Optional[int], optional
        Batch index for processing a subset of nodes, by default everything is processed.
    overwrite : bool, optional
        Resets existing solution before processing.
    use_annotations : bool, optional
        Use annotations to fix ILP variables, by default False
    use_ground_truth_match : bool
        Fix ILP variables using ground truth matching data, by default False.
    n_workers : Optional[int]
        Windows solved at once when every window is solved (``window_size`` set), each round
        of even, then odd, windows in parallel, which gives the same solution; by default as
        many as the cores (8 each) and memory allow.
    """
    tracker = SQLTracking(config)

    if overwrite and (batch_index is None or batch_index == 0):
        tracker.reset_solution()

    if use_annotations or use_ground_truth_match:
        if not overwrite:
            LOG.warning(
                "Annotations or ground-truth matches are being used without overwriting "
                "the existing solution.\nIgnore this warning if you this is your first tracking call."
            )

    kwargs = {
        "use_annotations": use_annotations,
        "use_ground_truth_match": use_ground_truth_match,
    }

    if isinstance(batch_index, int):
        LOG.info(f"Solving ILP of batch index {batch_index}")
        tracker(index=batch_index, **kwargs)
        return

    LOG.info(f"Solving ILP batch indices from 0 to {tracker.num_batches}")
    workers = 1
    if tracker.num_batches > 1:
        workers = n_workers or _window_workers(config, tracker)
    if workers > 1:
        _solve_windows(config, tracker, workers, **kwargs)
        return
    # interleaved processing
    for batch_index in range(0, tracker.num_batches, 2):
        tracker(index=batch_index, **kwargs)
    for batch_index in range(1, tracker.num_batches, 2):
        tracker(index=batch_index, **kwargs)
