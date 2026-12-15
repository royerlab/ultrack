"""Segmentation in three phases that keep every core busy: cut, grow and insert.

It adds to the database exactly what ``segment``'s per-frame ``_process`` adds (the same nodes,
hierarchy parents and overlaps, with the same ids), for 3D frames without edge noise or node
properties:

- cut (`n_workers` processes, fewer when memory is short): a frame's foreground is labelled by
  `ultrack.core.segmentation.components.Runs` (numba threads, no label volume), and each region
  ``create_hierarchies`` would build a hierarchy on (a connected component, or each part of one
  oversegmented above `max_area`) is cut out as a blob: its box, its label, its mask and the
  contour values in its box.
- grow (one single-threaded process per core, each pinned to its core): ultrack's own
  ``Hierarchy`` on each blob, its nodes as ``_process`` makes them, their hierarchy parents and
  overlaps as positions in the blob. Blobs of every frame share these processes, so the last
  frame's work spreads over every core instead of one worker's.
  Each node is pickled there, with a placeholder for its id.
- insert (a thread of this process): a frame's nodes in blob order, numbered by
  ``_generate_id`` (each id put into its node's pickle in place of the placeholder), in one
  transaction of bulk Core statements, while the dispatching loop goes on. Workers never write to
  the database, so SQLite needs no lock among them; ``segment_frames`` takes a lock and a
  callback for a caller that reads frames as they are inserted (linking during segmentation).
"""

import logging
import multiprocessing as mp
import os
import pickle
import queue
import struct
import threading
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.ndimage as ndi
import sqlalchemy as sqla
from numpy.typing import ArrayLike
from tqdm import tqdm

from ultrack.config.config import SegmentationConfig
from ultrack.core.database import NodeDB, OverlapDB
from ultrack.core.segmentation.components import Runs
from ultrack.utils.chunks import ChunkedFrame, frame_chunks, touched_chunks
from ultrack.utils.constants import NO_PARENT
from ultrack.utils.multiprocessing import (
    PinnedWorkers,
    WorkerDiedError,
    _limit_numba_threads,
    core_shares,
    prefer_openmp_in_workers,
)

LOG = logging.getLogger(__name__)

Blob = Tuple[Tuple[slice, ...], int, np.ndarray, np.ndarray]
"""A region to build a hierarchy on: (box in the frame, label, mask in the box, contours in the box)."""


class _Crop:
    """A volume of `shape` holding data only in `box`: what a scikit-image region reads of its
    label or intensity image (``image[region.slice]``), without the volume."""

    def __init__(
        self, shape: Tuple[int, ...], box: Tuple[slice, ...], crop: np.ndarray
    ) -> None:
        self.shape, self.ndim, self.dtype = tuple(shape), len(shape), crop.dtype
        self._box, self._crop = box, crop

    def __getitem__(self, key: Tuple[slice, ...]) -> np.ndarray:
        if key != self._box:
            raise IndexError(f"Only {self._box} is held, {key} was requested.")
        return self._crop


def _split(
    box: Tuple[slice, ...],
    mask: np.ndarray,
    contours: np.ndarray,
    offset: int,
    max_area: int,
    anisotropy_pen: float,
) -> List[Blob]:
    """A component over `max_area` as ``oversegment_components`` splits it: the area watershed on
    its mask, cut at `max_area`, parts numbered from `offset`, returned as blobs in label order.
    """
    import higra as hg
    from skimage import segmentation

    from ultrack.core.segmentation.vendored.graph import mask_to_graph

    crop = contours[box]
    dtype = np.promote_types(np.float32, contours.dtype)
    graph, weights = mask_to_graph(mask, (crop * mask).astype(dtype), anisotropy_pen)
    tree, alt = hg.watershed_hierarchy_by_area(graph, weights)
    cut = hg.labelisation_horizontal_cut_from_threshold(tree, alt, max_area)
    cut, _, _ = segmentation.relabel_sequential(cut, offset=offset)
    parts = np.zeros(mask.shape, np.int32)
    parts[mask] = cut
    origin = [s.start for s in box]
    blobs = []
    for part, found in enumerate(ndi.find_objects(parts)[offset - 1 :], start=offset):
        if found is not None:
            sub = tuple(slice(f.start + o, f.stop + o) for f, o in zip(found, origin))
            blobs.append(
                (sub, part, parts[found] == part, np.ascontiguousarray(contours[sub]))
            )
    return blobs


def _kept(runs: Runs, config: SegmentationConfig) -> np.ndarray:
    """Which components ``create_hierarchies`` keeps: those over ``min_area / min_area_factor - 1``
    voxels (``remove_small_objects``), or all when there is only one."""
    keep = runs.size > int(config.min_area / config.min_area_factor) - 1
    if runs.num_components <= 1:
        keep[:] = True
    keep[0] = False
    return keep


def _blobs(
    runs: Runs, contours: ArrayLike, config: SegmentationConfig, anisotropy_pen: float
) -> List[Blob]:
    """The kept components of `runs` (`_kept`) as blobs, in label order, each over ``max_area``
    split; `contours` is read only in their boxes."""
    order, first = runs.component_order()
    blobs: List[Blob] = []
    for c in np.flatnonzero(_kept(runs, config)):
        z0, y0, x0, z1, y1, x1 = (int(v) for v in runs.box[c])
        box = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
        mask = runs.mask(c, order, first)
        label = blobs[-1][1] + 1 if blobs else 1
        if runs.size[c] <= config.max_area:
            blobs.append((box, label, mask, np.ascontiguousarray(contours[box])))
        else:
            blobs.extend(
                _split(box, mask, contours, label, config.max_area, anisotropy_pen)
            )
    return blobs


def blobs_of_frame(
    foreground: np.ndarray,
    contours: np.ndarray,
    config: SegmentationConfig,
    anisotropy_pen: float = 0.0,
) -> List[Blob]:
    """The regions ``create_hierarchies`` builds hierarchies on, in label order, as blobs.

    Connected components of ``foreground > threshold``; those of ``min_area / min_area_factor - 1``
    voxels or fewer dropped when there are several (``remove_small_objects``), then
    ``oversegment_components``' renumbering, splitting each component over ``max_area``.
    """
    return _blobs(Runs(foreground, config.threshold), contours, config, anisotropy_pen)


_INPUTS: Dict[str, Any] = {}


def _hold_inputs(foreground: ArrayLike, contours: ArrayLike) -> None:
    """Cut pool initializer: the input arrays, sent to each worker once."""
    _INPUTS["foreground"], _INPUTS["contours"] = foreground, contours


def _cut(time: int, config: SegmentationConfig) -> List[Blob]:
    """Phase cut for one frame. With chunked contours (zarr), the foreground is read whole, made
    into runs and let go, then the contours are read only in the chunks the kept components' boxes
    touch (a blob's contours lie in its component's box): a cut holds about one frame, not two.
    Otherwise both are read whole, at once."""
    foreground, contours = _INPUTS["foreground"], _INPUTS["contours"]
    chunk = frame_chunks(contours)
    if chunk is not None and len(chunk) == 3:
        runs = Runs(foreground[time], config.threshold)
        edge = ChunkedFrame(contours, time, chunk)
        edge.read(touched_chunks(runs.box[_kept(runs, config)], edge.chunk))
        return _blobs(runs, edge, config, 0.0)
    with ThreadPoolExecutor(1) as io:
        contours_read = io.submit(lambda: np.asarray(contours[time]))
        frame = np.asarray(foreground[time])
        edge = contours_read.result()
    return blobs_of_frame(frame, edge, config)


_PLACEHOLDER = 0x7EADBEEF
"""A node's id while it is pickled in a grow worker: pickle writes every id in [2**16, 2**31) the
same way (BININT, four bytes little-endian), so the real id can be put in its place."""
_BININT = b"J"


def _pickled(node: Any) -> Tuple[Any, int]:
    """`node` pickled with `_PLACEHOLDER` as its id, and where the id's four bytes are (see
    `_with_id`); the node itself and -1 when the placeholder is not found exactly once.
    """
    node.id = _PLACEHOLDER
    data = pickle.dumps(node)  # pickling to reduce memory usage
    mark = _BININT + struct.pack("<i", _PLACEHOLDER)
    at = data.find(mark)
    if at < 0 or data.find(mark, at + 1) >= 0:
        return node, -1
    return data, at + 1


def _with_id(data: Any, at: int, node_id: int) -> bytes:
    """The pickle of `_pickled` with `node_id` in place of the placeholder: the bytes of pickling
    the node with its real id."""
    if at < 0 or not 2**16 <= node_id < 2**31:
        node = data if at < 0 else pickle.loads(data)
        node.id = node_id
        return pickle.dumps(node)
    return data[:at] + struct.pack("<i", node_id) + data[at + 4 :]


def _row(node: Any) -> tuple:
    """A node's database row but its id: its pickle (`_pickled`), centroid, area, frontier and
    height."""
    z, y, x = node.centroid
    return (
        *_pickled(node),
        int(z),
        int(y),
        int(x),
        int(node.area),
        node.frontier,
        node.height,
    )


def _grow(
    shape: Tuple[int, ...], time: int, blobs: List[Blob], config: SegmentationConfig
) -> List[tuple]:
    """Phase grow for some of a frame's blobs (`shape`: a frame's shape).

    Per blob: its nodes' database rows but their ids (each node built as ``_process`` builds it,
    time set and parent cleared, then pickled: `_row`), each node's hierarchy parent and its
    overlaps, as positions in the blob's node list.
    """
    from skimage.measure._regionprops import RegionProperties

    from ultrack.core.segmentation.hierarchy import Hierarchy

    _limit_numba_threads()
    out, offset = [], np.zeros(len(shape), dtype=int)
    for box, label, mask, edge in blobs:
        labels = np.zeros(mask.shape, np.int32)
        labels[mask] = label
        props = RegionProperties(
            box,
            label,
            _Crop(shape, box, labels),
            _Crop(shape, box, edge),
            True,
            spacing=None,
            extra_properties=None,
            offset=offset,
        )
        hierarchy = Hierarchy(
            props,
            hierarchy_fun=config.ws_hierarchy,
            max_area=config.max_area,
            min_area=config.min_area,
            min_frontier=config.min_frontier,
        )
        hierarchy.cache = True
        nodes = hierarchy.nodes
        for node in nodes:
            node.time = time
            node._parent = None  # avoiding pickling parent hierarchy
        where = {node._h_node_index: i for i, node in enumerate(nodes)}
        tree = hierarchy.tree
        parents, overlaps = [], []
        for i, node in enumerate(nodes):
            h_index = node._h_node_index
            h_parent = tree.parent(h_index)
            parents.append(where.get(h_parent, -1) if h_parent != h_index else -1)
            overlaps.extend(
                (i, where[a])
                for a in tree.ancestors(h_index)
                if a in where and a != h_index
            )
        hierarchy.cache = False
        hierarchy.free_props()
        out.append(([_row(node) for node in nodes], parents, overlaps))
    return out


def _insert(
    engine: sqla.engine.Engine, time: int, grown: List[tuple], max_segments: int
) -> int:
    """Phase insert for one frame: ``_process``' rows for its blobs' nodes, in blob order, by
    SQLAlchemy Core (the columns not given take their defaults, as with ORM rows)."""
    from ultrack.core.segmentation.processing import _generate_id

    rows, overlaps, index = [], [], 1
    for h, (blob, parents, pairs) in enumerate(grown):
        ids = [_generate_id(index + k, time, max_segments) for k in range(len(blob))]
        for k, (data, at, z, y, x, area, frontier, height) in enumerate(blob):
            parent = parents[k]
            rows.append(
                {
                    "id": ids[k],
                    "t_node_id": index + k,
                    "t_hier_id": h + 1,
                    "t": time,
                    "z": z,
                    "y": y,
                    "x": x,
                    "area": area,
                    "frontier": frontier,
                    "height": height,
                    "hier_parent_id": ids[parent] if parent >= 0 else NO_PARENT,
                    "pickle": _with_id(data, at, ids[k]),
                    "features": None,
                }
            )
        overlaps.extend({"node_id": ids[i], "ancestor_id": ids[a]} for i, a in pairs)
        index += len(blob)
        if index > max_segments:
            raise ValueError(
                f"Number of segments exceeds upper bound of {max_segments} per time."
            )
    with engine.begin() as connection:
        if rows:
            connection.execute(sqla.insert(NodeDB.__table__), rows)
        if overlaps:
            connection.execute(sqla.insert(OverlapDB.__table__), overlaps)
    return len(rows)


def available_memory() -> Optional[int]:
    """Bytes this process may still use: the smaller of the system's available memory and the
    limit of its memory cgroup (v2 or v1), or None when neither can be read."""
    limits = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
    except OSError:
        pass
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, controllers, path = line.split(":", 2)
            if controllers == "":  # v2
                files = [Path("/sys/fs/cgroup") / path.lstrip("/") / "memory.max"]
            elif "memory" in controllers.split(","):  # v1
                base = Path("/sys/fs/cgroup/memory") / path.lstrip("/")
                files = [p / "memory.limit_in_bytes" for p in (base, *base.parents)]
            else:
                continue
            for file in files:
                if file.is_file():
                    value = file.read_text().strip()
                    if value.isdigit():
                        limits.append(int(value))
                    break
    except (OSError, ValueError):
        pass
    return min(limits) if limits else None


def _cut_workers(n_workers: int, length: int, frame_bytes: int) -> int:
    """Cut processes: at most `n_workers`, one per frame, a quarter of the cores (each labels with
    numba threads), and as many as half the available memory holds (a cut holds both frames,
    room left for its blobs)."""
    n_cores = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    n = max(1, min(n_workers, length, n_cores // 4))
    memory = available_memory()
    if memory is not None:
        fit = max(1, int(0.5 * memory) // max(1, int(1.5 * frame_bytes)))
        if fit < n:
            LOG.warning(
                f"Segmenting {fit} frames at a time instead of {n}: memory holds no more."
            )
            n = fit
    return n


class _Frames:
    """Each frame's grow batches on their way. A frame whose last batch is back goes to a writer
    thread, which inserts it (holding `lock`, if any) and then calls `inserted` with its time: the
    dispatching loop never waits for the database. `finish` waits for the writes and raises a
    writer's error."""

    def __init__(
        self,
        engine: sqla.engine.Engine,
        max_segments: int,
        bar: tqdm,
        inserted: Optional[Callable[[int], None]] = None,
        lock: Any = None,
    ) -> None:
        self.engine, self.max_segments, self.bar = engine, max_segments, bar
        self.inserted, self.lock = inserted, lock
        self.parts: Dict[int, list] = {}  # time -> [results per batch, batches left]
        self.writes: queue.Queue = queue.Queue()
        self.error: Optional[BaseException] = None
        self.writer = threading.Thread(
            target=self._write, name="ultrack-insert", daemon=True
        )
        self.writer.start()

    def expect(self, time: int, batches: int) -> None:
        self.parts[time] = [[None] * batches, batches]

    def arrive(self, time: int, batch: int, grown: List[tuple]) -> None:
        if self.error is not None:
            raise self.error
        part = self.parts[time]
        part[0][batch], part[1] = grown, part[1] - 1
        if part[1] == 0:
            results = self.parts.pop(time)[0]
            self.writes.put((time, [x for b in results for x in b]))

    def _write(self) -> None:
        while (item := self.writes.get()) is not None:
            if self.error is not None:
                continue
            try:
                time, grown = item
                with self.lock if self.lock is not None else nullcontext():
                    _insert(self.engine, time, grown, self.max_segments)
                self.bar.update(1)
                if self.inserted is not None:
                    self.inserted(time)
            except BaseException as error:  # raised in the dispatching thread
                self.error = error

    def finish(self) -> None:
        self.writes.put(None)
        self.writer.join()
        if self.error is not None:
            raise self.error


def _segment_serial(
    foreground: ArrayLike,
    contours: ArrayLike,
    time_points: Sequence[int],
    config: SegmentationConfig,
    engine: sqla.engine.Engine,
    max_segments_per_time: int,
    inserted: Optional[Callable[[int], None]] = None,
    lock: Any = None,
) -> None:
    """Every phase in this process, frame after frame."""
    shape = tuple(foreground.shape[1:])
    for t in tqdm(time_points, desc="Adding nodes to database"):
        blobs = blobs_of_frame(
            np.asarray(foreground[t]), np.asarray(contours[t]), config
        )
        grown = _grow(shape, t, blobs, config)
        with lock if lock is not None else nullcontext():
            _insert(engine, t, grown, max_segments_per_time)
        if inserted is not None:
            inserted(t)


def _dispatch(
    work: dict,
    frames: _Frames,
    growers: PinnedWorkers,
    shape: Tuple[int, ...],
    config: SegmentationConfig,
    batch: int,
) -> None:
    """Hands each cut frame's blobs to the growers in batches and each grown batch to `frames`,
    until no work is left."""
    while work:
        finished, _ = wait(work, return_when=FIRST_COMPLETED)
        for future in finished:
            where = work.pop(future)
            if len(where) == 2:  # a grow batch: (time, batch)
                frames.arrive(*where, future.result())
                continue
            blobs = future.result()  # a cut: its blobs go to the growers in batches
            parts = [blobs[k : k + batch] for k in range(0, len(blobs), batch)] or [[]]
            frames.expect(where[0], len(parts))
            for b, part in enumerate(parts):
                future = growers.submit(_grow, shape, where[0], part, config)
                work[future] = (where[0], b)


def segment_frames(
    foreground: ArrayLike,
    contours: ArrayLike,
    time_points: Sequence[int],
    config: SegmentationConfig,
    database_path: str,
    max_segments_per_time: int,
    batch: int = 64,
    inserted: Optional[Callable[[int], None]] = None,
    lock: Any = None,
) -> None:
    """Adds the candidate segments of 3D `foreground` and `contours` at `time_points` to the
    database, as ``segment`` does without edge noise or node properties.

    `config.n_workers` bounds the frames held at once (the cut processes); hierarchies are grown
    on every core of this process. With one worker everything runs in this process.

    Each frame is inserted holding `lock`, if given, and then `inserted` is called with its time
    (from a thread of this process), so a caller can work on frames while others are segmented.
    """
    engine = sqla.create_engine(database_path, hide_parameters=True)
    try:
        if config.n_workers <= 1 or len(time_points) <= 1:
            _segment_serial(
                foreground,
                contours,
                time_points,
                config,
                engine,
                max_segments_per_time,
                inserted,
                lock,
            )
            return
        frame_bytes = int(np.prod(foreground.shape[1:])) * (
            np.dtype(foreground.dtype).itemsize + np.dtype(contours.dtype).itemsize
        )
        n_cut = _cut_workers(config.n_workers, len(time_points), frame_bytes)
        n_grow = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
        shape = tuple(foreground.shape[1:])
        prefer_openmp_in_workers()
        spawn = mp.get_context("spawn")
        with (
            ProcessPoolExecutor(
                n_cut,
                mp_context=spawn,
                initializer=_hold_inputs,
                initargs=(foreground, contours),
            ) as cutters,
            PinnedWorkers(core_shares(n_grow)) as growers,
            tqdm(total=len(time_points), desc="Adding nodes to database") as bar,
        ):
            work = {cutters.submit(_cut, t, config): (t,) for t in time_points}
            frames = _Frames(engine, max_segments_per_time, bar, inserted, lock)
            try:
                _dispatch(work, frames, growers, shape, config, batch)
            finally:
                frames.finish()
    except BrokenProcessPool:
        raise WorkerDiedError(
            "A worker process died during segmentation, most likely killed for using more memory "
            "than available. Reduce `segmentation_config.n_workers` or give the job more memory."
        ) from None
    finally:
        engine.dispose()
