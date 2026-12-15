import dataclasses
import importlib
import logging
import warnings
from concurrent.futures import as_completed
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import sqlalchemy as sqla
import zarr
from sqlalchemy.orm import Session
from tqdm import tqdm
from zarr.storage import StoreLike

from ultrack.config.config import MainConfig
from ultrack.core.database import NodeDB
from ultrack.core.segmentation.node import Node
from ultrack.utils.array import create_zarr, large_chunk_size
from ultrack.utils.chunks import touched_chunks
from ultrack.utils.multiprocessing import PinnedWorkers, WorkerDiedError, core_shares

LOG = logging.getLogger(__name__)


_BUFFERS: Dict[tuple, np.ndarray] = {}
"""This process's chunk buffers, by shape and dtype, zeroed between chunks: a new buffer per chunk
costs the kernel a fresh page for every page a mask touches."""


def _paint_chunk(
    start: np.ndarray,
    stop: np.ndarray,
    painted: List[Tuple[Node, int]],
    dtype: np.dtype,
) -> Tuple[np.ndarray, list]:
    """One chunk (`start` to `stop`) of a frame: each node painted with its value where its mask
    is, in the order given, so an overlap ends as painting the whole frame would leave it.

    Painted into this process's zeroed buffer for the chunk's shape: returns it and the regions
    painted, which the caller sets back to zero once the chunk is written (no regions: an empty
    chunk).
    """
    shape = tuple(int(n) for n in stop - start)
    buffer = _BUFFERS.get((shape, np.dtype(dtype)))
    if buffer is None:
        buffer = _BUFFERS[(shape, np.dtype(dtype))] = np.zeros(shape, dtype=dtype)
    ndim = len(start)
    regions = []
    for node, value in painted:
        lo, hi = np.asarray(node.bbox[:ndim]), np.asarray(node.bbox[ndim:])
        a, b = np.maximum(lo, start), np.minimum(hi, stop)
        crop = node.mask[tuple(slice(x, y) for x, y in zip(a - lo, b - lo))]
        if crop.any():
            region = tuple(slice(x, y) for x, y in zip(a - start, b - start))
            buffer[region][crop] = value
            regions.append(region)
    return buffer, regions


def _export_part(
    part: Tuple[int, int, int],
    database_path: str,
    array: zarr.Array,
    track_ids: Dict[int, int],
) -> None:
    """Part `k` of `n` (``part = (time, k, n)``) of frame `time` of the segments: the selected
    nodes in `track_ids` painted with their track id, chunk by chunk, of the chunks their bounding
    boxes touch every `n`-th from the `k`-th, in index order.

    Each chunk is handed to zarr whole and chunk-shaped (a length-1 time slice), which zarr encodes
    as it is (an integer time index made it copy the chunk into a newly filled one), and without
    zarr's check for empty chunks (it compares each chunk to a filled one): a chunk no node paints
    is left out here, as that check would leave it out.
    """
    time, k, n = part
    engine = sqla.create_engine(database_path)
    with Session(engine) as session:
        rows = list(
            session.query(NodeDB.id, NodeDB.pickle).where(
                NodeDB.t == time, NodeDB.selected
            )
        )
    engine.dispose()

    if len(rows) == 0 and k == 0:
        warnings.warn(f"Segmentation mask from t = {time} is empty.")

    chunk = np.asarray(array.chunks[1:])
    shape = np.asarray(array.shape[1:])
    touched: Dict[tuple, list] = {}
    for node_id, node in rows:
        if node_id not in track_ids:
            # ignoring nodes not present in dataset, used when exporting a subset of data
            continue
        for key in touched_chunks(node.bbox, chunk):
            touched.setdefault(key, []).append((node, track_ids[node_id]))

    for key in sorted(touched)[k::n]:
        start = np.asarray(key) * chunk
        stop = np.minimum(start + chunk, shape)
        buffer, regions = _paint_chunk(start, stop, touched[key], array.dtype)
        if not regions:
            continue
        box = tuple(slice(int(a), int(b)) for a, b in zip(start, stop))
        try:
            array[(slice(time, time + 1), *box)] = buffer[None]
        finally:
            for region in regions:
                buffer[region] = 0


def _writing_empty_chunks(array: zarr.Array) -> zarr.Array:
    """`array` set to write every chunk it is given without comparing it to an empty one (from its
    metadata in memory: a temporary store's directory may be gone); `array` itself where zarr has
    no such setting."""
    try:
        from zarr.core.array import AsyncArray

        current = array._async_array
        config = dataclasses.replace(current.config, write_empty_chunks=True)
        return zarr.Array(
            AsyncArray(
                metadata=current.metadata, store_path=current.store_path, config=config
            )
        )
    except (AttributeError, ImportError, TypeError):
        return array


def _warm() -> None:
    """An export worker's imports, done ahead (a spawned worker's imports can take seconds from a
    network file system)."""
    for module in ("sqlalchemy.orm", "ultrack.core.segmentation.node"):
        importlib.import_module(module)


class Exporter:
    """Worker processes for `tracks_to_zarr`, which can be started ahead, e.g. while the solve
    runs, so they are ready when it is done. Parts of frames go to workers as they come free.

    Use as a context manager, or call `close`.
    """

    def __init__(self, n_workers: int) -> None:
        self.n_workers = n_workers
        self.pool = PinnedWorkers(core_shares(n_workers))
        for worker in range(n_workers):
            self.pool.submit(_warm, worker=worker)

    def run(self, tasks: Sequence[Callable[[], Any]], desc: str) -> None:
        """Each of `tasks` (picklable callables) on a worker, a progress bar shown; a worker's
        error is raised."""
        futures = [self.pool.submit(task) for task in tasks]
        try:
            with tqdm(total=len(futures), desc=desc) as bar:
                for future in as_completed(futures):
                    future.result()
                    bar.update(1)
        except BrokenProcessPool:
            raise WorkerDiedError(
                "A worker process died while exporting, most likely killed for using more memory "
                "than available. Reduce `data_config.n_workers` or give the job more memory."
            ) from None
        except BaseException:
            for future in futures:
                future.cancel()
            raise

    def close(self) -> None:
        self.pool.__exit__(None, None, None)

    def __enter__(self) -> "Exporter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.pool.terminate()
        self.close()


def tracks_to_zarr(
    config: MainConfig,
    tracks_df: pd.DataFrame,
    store_or_path: Optional[StoreLike] = None,
    chunks: Optional[Tuple[int]] = None,
    overwrite: bool = False,
    exporter: Optional[Exporter] = None,
) -> zarr.Array:
    """
    Exports segmentations masks to zarr array, `track_df` assign the `track_id` to their respective segments.
    By changing the `store` this function can be used to write zarr arrays into disk.

    Each frame is painted chunk by chunk, writing only the chunks the segments touch, instead of
    through a whole-frame buffer (53 GB as int64 for a 6.7e9 voxel frame), in parts (about four
    per worker in all) handed to workers as they come free.

    Parameters
    ----------
    config : MainConfig
        Configuration parameters.
    tracks_df : pd.DataFrame
        Tracks dataframe, must have `track_id` column and be indexed by node id.
    store_or_path : Optional[StoreLike], optional
        Zarr storage or output path, if not provided a temporary store is used.
    chunks : Optional[Tuple[int]], optional
        Chunk size, if not provided it chunks time with 1 and the spatial dimensions as big as possible.
    overwrite : bool, optional
        If True, overwrites existing zarr array.
    exporter : Optional[Exporter], optional
        Workers to paint with, e.g. started while the solve ran; by default
        ``data_config.n_workers`` are started here (none: painted in this process).

    Returns
    -------
    zarr.Array
        Output zarr array.
    """

    shape = config.data_config.metadata["shape"]
    dtype = np.int32

    n_workers = config.data_config.n_workers if exporter is None else exporter.n_workers
    if isinstance(store_or_path, zarr.storage.MemoryStore) and n_workers > 1:
        raise ValueError(
            "zarr.storage.MemoryStore and multiple workers are not allowed. "
            f"Found {n_workers} workers."
        )

    if chunks is None:
        chunks = large_chunk_size(shape, dtype=dtype)

    array = create_zarr(
        shape,
        dtype=dtype,
        store_or_path=store_or_path,
        chunks=chunks,
        default_store_type=None,
        overwrite=overwrite,
    )

    if "track_id" not in tracks_df.columns:
        raise ValueError(
            f"Dataframe must have `track_id` column. Found {tracks_df.columns}"
        )

    track_ids = {
        int(i): int(v) for i, v in tracks_df["track_id"].items() if pd.notna(v)
    }
    by_time: Dict[int, Dict[int, int]] = {t: {} for t in range(shape[0])}
    engine = sqla.create_engine(config.data_config.database_path)
    with Session(engine) as session:
        for node_id, t in session.query(NodeDB.id, NodeDB.t).where(NodeDB.selected):
            if node_id in track_ids and t in by_time:
                by_time[t][node_id] = track_ids[node_id]
    engine.dispose()

    writer = _writing_empty_chunks(array)
    n = max(1, -(-4 * n_workers // shape[0]))  # parts per frame
    parts = [(time, k, n) for time in range(shape[0]) for k in range(n)]
    desc = "Exporting segmentation masks"
    path = config.data_config.database_path
    if exporter is None and n_workers <= 1:
        try:
            for part in tqdm(parts, desc=desc):
                _export_part(part, path, writer, by_time[part[0]])
        finally:
            _BUFFERS.clear()
        return array

    tasks = [
        partial(_export_part, part, path, writer, by_time[part[0]]) for part in parts
    ]
    if exporter is not None:
        exporter.run(tasks, desc)
        return array
    with Exporter(n_workers) as own:
        own.run(tasks, desc)
    return array
