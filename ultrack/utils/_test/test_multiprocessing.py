import os
import subprocess
import sys

import pytest

from ultrack.utils.multiprocessing import multiprocessing_apply


def _square(x: int) -> int:
    return x * x


def test_multiprocessing_apply_returns_results_in_order() -> None:
    assert multiprocessing_apply(_square, list(range(7)), n_workers=3) == [
        x * x for x in range(7)
    ]
    # closures are cloudpickled
    assert multiprocessing_apply(lambda x: x + 1, [1, 2], n_workers=2) == [2, 3]
    # a single item runs in this process
    assert multiprocessing_apply(_square, [3], n_workers=4) == [9]


def test_multiprocessing_apply_fails_when_a_worker_is_killed() -> None:
    # multiprocessing.Pool waits forever for the item a killed worker held,
    # so this runs in a child process with a timeout: a regression fails instead of hanging.
    code = (
        "import os, signal\n"
        "from ultrack.utils.multiprocessing import WorkerDiedError, multiprocessing_apply\n"
        "def die(x):\n"
        "    if x == 2:\n"
        "        os.kill(os.getpid(), signal.SIGKILL)\n"
        "    return x\n"
        "if __name__ == '__main__':\n"
        "    try:\n"
        "        multiprocessing_apply(die, list(range(6)), n_workers=2, desc='linking')\n"
        "    except WorkerDiedError as error:\n"
        "        print(error)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    assert "A worker process died during 'linking' (2 workers)" in done.stdout


def _affinity(_: int) -> list:
    import os

    return sorted(os.sched_getaffinity(0))


def test_consecutive_runs_and_core_shares() -> None:
    from ultrack.utils.multiprocessing import _consecutive_runs, core_shares

    assert _consecutive_runs(range(7), 3) == [[0, 1], [2, 3], [4, 5, 6]]
    shares = core_shares(3)
    assert len(shares) == 3 and all(shares)
    cores = sorted({c for share in shares for c in share})
    assert sum(map(len, shares)) == len(cores) or len(cores) < 3


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="needs CPU affinity")
def test_each_worker_runs_on_its_share_of_the_cores() -> None:
    from ultrack.utils.multiprocessing import core_shares

    seen = multiprocessing_apply(_affinity, list(range(4)), n_workers=2)
    shares = core_shares(2)
    assert seen == [shares[0], shares[0], shares[1], shares[1]]


def test_workers_use_numbas_openmp_layer_unless_one_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ultrack.utils.multiprocessing import prefer_openmp_in_workers

    pytest.importorskip("numba.np.ufunc.omppool")
    monkeypatch.delenv("NUMBA_THREADING_LAYER", raising=False)
    prefer_openmp_in_workers()
    assert os.environ["NUMBA_THREADING_LAYER"] == "omp"
    monkeypatch.setenv("NUMBA_THREADING_LAYER", "workqueue")
    prefer_openmp_in_workers()
    assert os.environ["NUMBA_THREADING_LAYER"] == "workqueue"
