import itertools
import logging
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sqlalchemy as sqla
import zarr
from sqlalchemy.orm import Session
from toolz import curry
from zarr.storage import StoreLike

from ultrack.config.config import MainConfig
from ultrack.core.database import NodeDB
from ultrack.core.segmentation.node import Node
from ultrack.utils.array import create_zarr, large_chunk_size
from ultrack.utils.multiprocessing import multiprocessing_apply

LOG = logging.getLogger(__name__)


def _paint_chunk(
    start: np.ndarray,
    stop: np.ndarray,
    painted: List[Tuple[Node, int]],
    dtype: np.dtype,
) -> np.ndarray:
    """One chunk (`start` to `stop`) of a frame: each node painted with its value where its mask
    is, in the order given, so an overlap ends as painting the whole frame would leave it.
    """
    buffer = np.zeros(stop - start, dtype=dtype)
    for node, value in painted:
        ndim = len(start)
        lo, hi = np.asarray(node.bbox[:ndim]), np.asarray(node.bbox[ndim:])
        a, b = np.maximum(lo, start), np.minimum(hi, stop)
        crop = node.mask[tuple(slice(x, y) for x, y in zip(a - lo, b - lo))]
        buffer[tuple(slice(x, y) for x, y in zip(a - start, b - start))][crop] = value
    return buffer


@curry
def _export_frame_by_chunks(
    time: int,
    database_path: str,
    array: zarr.Array,
    track_ids: Dict[int, int],
) -> None:
    """Frame `time` of the segments: the selected nodes in `track_ids` painted with their track id,
    chunk by chunk, writing only the chunks their bounding boxes touch."""
    engine = sqla.create_engine(database_path)
    with Session(engine) as session:
        rows = list(
            session.query(NodeDB.id, NodeDB.pickle).where(
                NodeDB.t == time, NodeDB.selected
            )
        )
    engine.dispose()

    if len(rows) == 0:
        warnings.warn(f"Segmentation mask from t = {time} is empty.")

    chunk = np.asarray(array.chunks[1:])
    shape = np.asarray(array.shape[1:])
    ndim = len(chunk)
    touched: Dict[tuple, list] = {}
    for node_id, node in rows:
        if node_id not in track_ids:
            # ignoring nodes not present in dataset, used when exporting a subset of data
            continue
        bbox = np.asarray(node.bbox)
        lo, hi = bbox[:ndim] // chunk, (bbox[ndim:] - 1) // chunk
        for key in itertools.product(*(range(a, b + 1) for a, b in zip(lo, hi))):
            touched.setdefault(key, []).append((node, track_ids[node_id]))

    for key, painted in touched.items():
        start = np.asarray(key) * chunk
        stop = np.minimum(start + chunk, shape)
        box = tuple(slice(int(a), int(b)) for a, b in zip(start, stop))
        array[(time, *box)] = _paint_chunk(start, stop, painted, array.dtype)


def tracks_to_zarr(
    config: MainConfig,
    tracks_df: pd.DataFrame,
    store_or_path: Optional[StoreLike] = None,
    chunks: Optional[Tuple[int]] = None,
    overwrite: bool = False,
) -> zarr.Array:
    """
    Exports segmentations masks to zarr array, `track_df` assign the `track_id` to their respective segments.
    By changing the `store` this function can be used to write zarr arrays into disk.

    Each frame is painted chunk by chunk, writing only the chunks the segments touch, instead of
    through a whole-frame buffer (53 GB as int64 for a 6.7e9 voxel frame).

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

    Returns
    -------
    zarr.Array
        Output zarr array.
    """

    shape = config.data_config.metadata["shape"]
    dtype = np.int32

    if (
        isinstance(store_or_path, zarr.storage.MemoryStore)
        and config.data_config.n_workers > 1
    ):
        raise ValueError(
            "zarr.storage.MemoryStore and multiple workers are not allowed. "
            f"Found {config.data_config.n_workers} workers in `data_config`."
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
    multiprocessing_apply(
        _export_frame_by_chunks(
            database_path=config.data_config.database_path,
            array=array,
            track_ids=track_ids,
        ),
        sequence=range(shape[0]),
        n_workers=config.data_config.n_workers,
        desc="Exporting segmentation masks",
    )
    return array
