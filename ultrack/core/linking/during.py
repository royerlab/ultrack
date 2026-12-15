"""Linking while segmentation runs: each pair of time points (t, t + 1) is linked as soon as both
of its frames are in the database, instead of after every frame is.

`segment_and_link` adds the same nodes, overlaps and links as ``segment`` then ``link``.
"""

import logging
import threading
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cloudpickle
import fasteners
import numpy as np
import sqlalchemy as sqla
from numpy.typing import ArrayLike
from sqlalchemy.orm import Session
from tqdm import tqdm

from ultrack.config.config import MainConfig
from ultrack.config.dataconfig import DatabaseChoices
from ultrack.core.database import NodeDB
from ultrack.core.linking import processing
from ultrack.core.segmentation.processing import segment
from ultrack.utils.array import check_array_chunk
from ultrack.utils.multiprocessing import (
    PinnedWorkers,
    WorkerDiedError,
    _limit_numba_threads,
    core_shares,
)

LOG = logging.getLogger(__name__)

_SETUP: Dict[bytes, tuple] = {}
"""A linking worker's (config, images, scale, lock path), unpickled from its first task."""


def _setup(payload: bytes) -> tuple:
    if payload not in _SETUP:
        _limit_numba_threads()
        _SETUP.clear()
        _SETUP[payload] = cloudpickle.loads(payload)
    return _SETUP[payload]


def _connect_args(config: MainConfig) -> dict:
    sqlite = config.data_config.database == DatabaseChoices.sqlite.value
    return {"timeout": 45} if sqlite else {}


def _features(payload: bytes, time: int) -> Tuple[int, tuple]:
    """The color filter's features of the nodes at `time` (``processing.node_features``)."""
    config, images, _, _ = _setup(payload)
    engine = sqla.create_engine(
        config.data_config.database_path, connect_args=_connect_args(config)
    )
    try:
        with Session(engine) as session:
            query = session.query(NodeDB.pickle).where(NodeDB.t == time)
            nodes = [n for n, in query]
    finally:
        engine.dispose()
    return time, processing.node_features(time, nodes, images)


def _pair(payload: bytes, time: int, features: Dict[int, tuple]) -> int:
    """Linking's pair (`time`, `time` + 1), with its two time points' `features`, if any."""
    config, images, scale, lock_path = _setup(payload)
    lock = fasteners.InterProcessLock(lock_path) if lock_path else None
    processing._FEATURES.clear()
    processing._FEATURES.update(features)
    try:
        processing._process(
            time,
            config=config.linking_config,
            db_path=config.data_config.database_path,
            images=images,
            scale=scale,
            write_lock=lock,
        )
    finally:
        processing._FEATURES.clear()
        processing._LAST_FRAMES.clear()
    return time


class Linker:
    """``link(config, images, scale)`` for `time_points`, a pair at a time as `inserted` is told
    that time points are in the database.

    With images (the color filter), the features of each time point's nodes are computed once, as
    soon as it is in, and a pair is ready when both of its time points' are; without, when both
    time points are in. Ready work goes to the next free worker in order of time, at most `during`
    at once until `segmented` (segmentation shares the memory), then up to `n_workers`. Links are
    written holding `lock`, which segmentation's inserts should hold too (SQLite).
    """

    def __init__(
        self,
        config: MainConfig,
        time_points: Sequence[int],
        images: Sequence[ArrayLike] = tuple(),
        scale: Optional[Sequence[float]] = None,
        n_workers: Optional[int] = None,
        during: Optional[int] = None,
    ) -> None:
        times = set(time_points)
        self.pairs = {t for t in times if t + 1 in times}
        self.colors = len(images) > 0
        sqlite = config.data_config.database == DatabaseChoices.sqlite.value
        self.lock_path = (
            str(Path(config.data_config.working_dir) / f"link-{id(self):x}.lock")
            if sqlite
            else None
        )
        self.lock = fasteners.InterProcessLock(self.lock_path) if sqlite else None
        workers = n_workers or config.linking_config.n_workers
        self.workers = max(1, min(workers, len(self.pairs)))
        self.limit = max(1, min(during or self.workers, self.workers))
        self.payload = cloudpickle.dumps((config, images, scale, self.lock_path))
        self.pool = PinnedWorkers(core_shares(self.workers)) if self.pairs else None
        self.have: Dict[int, Any] = {}  # time -> its features (None without images)
        self.ready: List[Tuple[int, int]] = []  # (time, 0 features | 1 pair), sorted
        self.running: set = set()
        self.finished: List[Future] = []  # pairs done, and work that failed
        self.changed = threading.Condition()

    def inserted(self, time: int) -> None:
        """Time point `time` is in the database."""
        with self.changed:
            if self.pool is None:
                return
            if self.colors:
                self.ready.append((time, 0))
            else:
                self._arrived(time, None)
            self.ready.sort()
            self._submit()

    def segmented(self) -> None:
        """Segmentation is done (its memory free): up to every worker at once."""
        with self.changed:
            self.limit = self.workers
            self._submit()

    def _arrived(self, time: int, features: Any) -> None:  # holding self.changed
        self.have[time] = features
        self.ready += [
            (p, 1)
            for p in (time - 1, time)
            if p in self.pairs and p in self.have and p + 1 in self.have
        ]

    def _submit(self) -> None:  # holding self.changed
        while self.ready and len(self.running) < self.limit:
            time, kind = self.ready.pop(0)
            if kind == 0:
                future = self.pool.submit(_features, self.payload, time)
            else:
                features = (
                    {t: self.have[t] for t in (time, time + 1)} if self.colors else {}
                )
                future = self.pool.submit(_pair, self.payload, time, features)
            future.kind = kind
            self.running.add(future)
            future.add_done_callback(self._done)

    def _done(self, future: Future) -> None:
        with self.changed:
            self.running.discard(future)
            failed = future.cancelled() or future.exception() is not None
            if future.kind == 1 or failed:
                self.finished.append(future)
            if not failed:
                if future.kind == 0:
                    self._arrived(*future.result())
                    self.ready.sort()
                self._submit()
            self.changed.notify_all()

    def wait(self) -> None:
        """Every pair linked (with a progress bar), then the workers shut down."""
        self.segmented()
        try:
            with tqdm(total=len(self.pairs), desc="Linking nodes.") as bar:
                with self.changed:
                    while True:
                        for future in self.finished:
                            future.result()  # a worker's error, or BrokenProcessPool
                        bar.update(len(self.finished) - bar.n)
                        if len(self.finished) == len(self.pairs):
                            break
                        if not self.running and not self.ready:
                            left = len(self.pairs) - len(self.finished)
                            raise RuntimeError(
                                f"Linking stopped with {left} pairs left: some time points "
                                "never reached the database."
                            )
                        self.changed.wait()
        except BrokenProcessPool:
            raise WorkerDiedError(
                "A worker process died during linking, most likely killed for using more memory "
                "than available. Reduce `linking_config.n_workers` or give the job more memory."
            ) from None
        finally:
            self.close()

    def close(self) -> None:
        """Stops the workers (any work not started is dropped) and removes the lock file."""
        if self.pool is not None:
            pool, self.pool = self.pool, None
            if self.running or self.ready:
                pool.terminate()
            pool.__exit__(None, None, None)
        if self.lock_path is not None:
            Path(self.lock_path).unlink(missing_ok=True)


def link_workers(
    config: MainConfig,
    images: Sequence[ArrayLike],
    shape: Sequence[int],
    share: float,
) -> int:
    """Linking workers that `share` of the available memory holds, each holding the chunks its
    nodes touch at two time points of every image (a quarter of each frame allowed for) and room
    for the nodes (4 GiB); no more than ``linking_config.n_workers``."""
    from ultrack.core.segmentation.parallel import available_memory

    n = config.linking_config.n_workers
    memory = available_memory()
    if memory is None:
        return n
    voxels = int(np.prod(shape[1:]))
    frame_bytes = sum(voxels * np.dtype(image.dtype).itemsize for image in images)
    per_worker = 2 * frame_bytes // 4 + (4 << 30)
    return max(1, min(n, int(share * memory) // per_worker))


def segment_and_link(
    foreground: ArrayLike,
    contours: ArrayLike,
    config: MainConfig,
    images: Sequence[ArrayLike] = tuple(),
    scale: Optional[Sequence[float]] = None,
    max_segments_per_time: int = 1_000_000,
    overwrite: bool = False,
) -> None:
    """``segment(foreground, contours, config)`` then ``link(config, images, scale)``, with each
    pair of time points linked as soon as segmentation has inserted both.

    Up to ``linking_config.n_workers`` link at once: 35% of the available memory bounds them while
    segmentation runs, 80% after (see `link_workers`).

    Parameters
    ----------
    foreground : ArrayLike
        Foreground probability array of shape (T, (Z), Y, X)
    contours : ArrayLike
        Contours array of shape (T, (Z), Y, X)
    config : MainConfig
        Configuration parameters.
    images : Sequence[ArrayLike]
        Optional sequence of images for color space filtering.
    scale : Sequence[float]
        Optional scaling for nodes' distances.
    max_segments_per_time : int
        Upper bound of segments per time point.
    overwrite : bool
        Cleans up segmentation, linking, and tracking database content before processing.
    """
    for image in images:
        check_array_chunk(image)
    shape = foreground.shape
    linker = Linker(
        config,
        range(shape[0]),
        images,
        scale,
        n_workers=link_workers(config, images, shape, 0.8),
        during=link_workers(config, images, shape, 0.35),
    )
    try:
        segment(
            foreground,
            contours,
            config,
            max_segments_per_time=max_segments_per_time,
            overwrite=overwrite,
            inserted=linker.inserted,
            lock=linker.lock,
        )
        linker.wait()
    finally:
        linker.close()
