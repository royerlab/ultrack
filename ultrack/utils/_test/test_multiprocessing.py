import subprocess
import sys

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
