import importlib
import multiprocessing as mp
import os
import uuid
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

import cloudpickle
import fasteners
from tqdm import tqdm

from ultrack.config.config import DataConfig
from ultrack.config.dataconfig import DatabaseChoices

"""
Configures multiprocessing to use multiprocessing for pickling.
This allows function to be pickled.
Reference: https://stackoverflow.com/a/69253561/6748803
"""
cloudpickle.Pickler.dumps, cloudpickle.Pickler.loads = (
    cloudpickle.dumps,
    cloudpickle.loads,
)
mp.connection._ForkingPickler = cloudpickle.Pickler


class WorkerDiedError(RuntimeError):
    """A worker process died before returning its result, most often killed by the operating system for using more
    memory than the machine (or the job) has."""


def core_shares(n_workers: int) -> List[List[int]]:
    """This process's cores split into `n_workers` consecutive shares of nearly equal size.

    A worker gets one core (shared round-robin) when there are fewer cores than workers,
    and every share is empty where CPU affinity is not available (macOS, Windows).
    """
    if not hasattr(os, "sched_getaffinity"):
        return [[] for _ in range(n_workers)]
    cores = sorted(os.sched_getaffinity(0))
    n = len(cores)
    return [
        cores[r * n // n_workers : (r + 1) * n // n_workers] or [cores[r % n]]
        for r in range(n_workers)
    ]


def prefer_openmp_in_workers() -> None:
    """Processes started from here on use numba's OpenMP threading layer, unless
    ``NUMBA_THREADING_LAYER`` is set or numba has no OpenMP.

    numba's TBB layer, its first choice where TBB is installed, hangs a worker at exit on a node
    without a GPU: its pool's unload waits for tasks that never finish (the hung workers also had
    CUDA's driver thread, started by cupy, which zarr imports when it is installed), so the pool's
    shutdown never returns. On a CPU-only node, segmentation hung in 4 runs of 4 on TBB and in
    none of 4 on OpenMP. Spawned workers read the setting when they import numba.
    """
    if "NUMBA_THREADING_LAYER" in os.environ:
        return
    try:
        importlib.import_module("numba.np.ufunc.omppool")
    except ImportError:
        return
    os.environ["NUMBA_THREADING_LAYER"] = "omp"


def _limit_numba_threads() -> None:
    """Numba's threads sized to the cores this process may use."""
    if hasattr(os, "sched_getaffinity"):
        import numba

        n = len(os.sched_getaffinity(0))
        numba.set_num_threads(max(1, min(n, numba.config.NUMBA_NUM_THREADS)))


class PinnedWorkers:
    """Spawned worker processes, each confined to its own share of the cores.

    Each worker is pinned (``os.sched_setaffinity``) by its pool initializer, before it unpickles
    anything and so before it imports ultrack. Importing ultrack imports higra and numba, whose
    thread pools are sized and placed by the cores the process may use at that moment: a worker
    pinned only after the import keeps threads spinning on every core, and a pool of such workers
    oversubscribes the machine. (A worker still imports its parent's ``__main__`` module first, as
    ``spawn`` does: a script that imports ultrack at the top level loads it before the pin.)

    `submit` sends a task to a given worker, or to the one with the fewest tasks in flight.
    A worker that dies makes its futures raise ``BrokenProcessPool``. Leaving the context after
    an exception terminates every worker instead of waiting for the others to finish.
    """

    def __init__(self, shares: Sequence[Sequence[int]]) -> None:
        prefer_openmp_in_workers()
        ctx = mp.get_context("spawn")
        self._pools = [
            ProcessPoolExecutor(
                1,
                mp_context=ctx,
                initializer=os.sched_setaffinity if cores else None,
                initargs=(0, list(cores)) if cores else (),
            )
            for cores in shares
        ]
        self._in_flight = [0] * len(self._pools)

    def __len__(self) -> int:
        return len(self._pools)

    def submit(self, fn: Callable, *args: Any, worker: Optional[int] = None) -> Future:
        if worker is None:
            worker = min(range(len(self._pools)), key=self._in_flight.__getitem__)
        self._in_flight[worker] += 1
        future = self._pools[worker].submit(fn, *args)
        future.add_done_callback(lambda _: self._done(worker))
        return future

    def _done(self, worker: int) -> None:
        self._in_flight[worker] -= 1

    def __enter__(self) -> "PinnedWorkers":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.terminate()
        # every worker told to exit before any is waited for: a worker takes ~0.8 s to exit
        # (interpreter finalization), so waiting pool by pool took 26 s for 32 workers, 1.4 s
        # all at once
        for pool in self._pools:
            pool.shutdown(wait=False, cancel_futures=exc_type is not None)
        if exc_type is None:
            for pool in self._pools:
                pool.shutdown(wait=True)

    def terminate(self) -> None:
        """Kills every worker process."""
        for pool in self._pools:
            for process in list((getattr(pool, "_processes", None) or {}).values()):
                process.terminate()


def _call_run(payload: bytes, items: Sequence[Any]) -> List[Any]:
    """A worker's task: the cloudpickled function (often a closure) on a run of items."""
    _limit_numba_threads()
    func = cloudpickle.loads(payload)
    return [func(item) for item in items]


def _consecutive_runs(sequence: Sequence[Any], k: int) -> List[List[Any]]:
    """`sequence` in `k` consecutive runs whose lengths differ by at most one."""
    items, n = list(sequence), len(sequence)
    return [items[r * n // k : (r + 1) * n // k] for r in range(k)]


def multiprocessing_apply(
    func: Callable[[Any], None],
    sequence: Sequence[Any],
    n_workers: int,
    desc: Optional[str] = None,
) -> List[Any]:
    """Applies `func` for each item in `sequence`.

    With several workers, each spawned worker gets one run of consecutive items (so linking's
    pairs (t, t + 1), (t + 1, t + 2) share a worker and read t + 1 once) and its own share of
    the cores (see `PinnedWorkers`).

    Parameters
    ----------
    func : Callable[[Any], NoneType]
        Function to be executed.
    sequence : Sequence[Any]
        Sequence of parameters.
    n_workers : int
        Number of workers for multiprocessing.
    desc : Optional[str], optional
        Description to tqdm progress bar, by default None

    Returns
    -------
    List[int]
        List of `func` outputs.

    Raises
    ------
    WorkerDiedError
        When a worker process dies (for example, killed for running out of memory). A `multiprocessing.Pool`
        replaces a killed worker and waits forever for the item it held; this pool fails instead.
    """
    length = len(sequence)
    if n_workers <= 1 or length <= 1:
        return [func(t) for t in tqdm(sequence, desc=desc)]

    runs = _consecutive_runs(sequence, min(n_workers, length))
    payload = cloudpickle.dumps(func)
    results: List[Any] = [None] * len(runs)
    try:
        with (
            PinnedWorkers(core_shares(len(runs))) as workers,
            tqdm(desc=desc, total=length) as bar,
        ):
            futures = {
                workers.submit(_call_run, payload, run, worker=r): r
                for r, run in enumerate(runs)
            }
            for future in as_completed(futures):
                r = futures[future]
                results[r] = future.result()
                bar.update(len(runs[r]))
    except BrokenProcessPool:
        raise WorkerDiedError(
            f"A worker process died during '{desc or 'multiprocessing_apply'}' "
            f"({len(runs)} workers), most likely killed for using more memory than available. "
            "Reduce `n_workers` or give the job more memory."
        ) from None

    return [x for run in results for x in run]


@contextmanager
def multiprocessing_sqlite_lock(
    data_config: DataConfig,
    n_workers: Optional[int] = None,
) -> Optional[fasteners.InterProcessLock]:
    """Write lock for writing on `sqlite` with multiprocessing. No lock otherwise."""

    lock = None
    is_parallel = n_workers is None or n_workers > 1  # unknown or > 1
    if data_config.database == DatabaseChoices.sqlite.value and is_parallel:
        identifier = uuid.uuid4().hex
        lock = fasteners.InterProcessLock(
            path=data_config.working_dir / f"{identifier}.lock"
        )

    try:
        yield lock

    finally:
        if lock is not None:
            Path(lock.path.decode("ascii")).unlink(missing_ok=True)


def batch_index_range(
    total_size: int, n_workers: int, batch_index: Optional[int]
) -> Sequence[int]:
    """Compute the range of the given `batch_index`, if None the whole `total_size` range is returned.

    Parameters
    ----------
    total_size : int
        Total size of the processing range.
    n_workers : int
        Number of workers per batch, processing window size.
    batch_index : Optional[int]
        Batch processing window index.

    Returns
    -------
    Sequence[int]
        Processing range of the given index.
    """
    if batch_index is None:
        return range(total_size)

    start = list(range(0, total_size, n_workers))[batch_index]
    return range(start, min(start + n_workers, total_size))
