import pickle
import sqlite3
import threading
from pathlib import Path

import numpy as np
import pytest
import scipy.ndimage as ndi
import sqlalchemy as sqla
import zarr
from sqlalchemy.orm import Session

import ultrack.core.segmentation.processing as processing
from ultrack import segment
from ultrack.config.config import MainConfig
from ultrack.core.database import Base, NodeDB
from ultrack.core.segmentation.node import Node
from ultrack.core.segmentation.parallel import (
    _PLACEHOLDER,
    _pickled,
    _with_id,
    segment_frames,
)


def _frames(seed: int, dtype: np.dtype, length: int = 3, chunks: tuple = ()) -> tuple:
    """Blobby foreground (with large components, to be split, and small ones, to be removed) and
    contours (chunked as `chunks`, whole frames by default)."""
    rng = np.random.default_rng(seed)
    shape = (length, 24, 48, 48)
    foreground = np.stack(
        [ndi.gaussian_filter(rng.random(shape[1:]), 2.0) for _ in range(length)]
    )
    foreground = (foreground - foreground.min()) / np.ptp(foreground)
    contours = np.stack([ndi.gaussian_gradient_magnitude(f, 1.0) for f in foreground])
    out = []
    for array, kind, chunk in (
        (foreground, dtype, shape[1:]),
        (contours, np.float32, chunks or shape[1:]),
    ):
        z = zarr.create_array(
            store=zarr.storage.MemoryStore(),
            shape=shape,
            chunks=(1, *chunk),
            dtype=kind,
        )
        z[:] = array.astype(kind)
        out.append(z)
    return tuple(out)


def _rows(config: MainConfig) -> tuple:
    path = config.data_config.database_path.removeprefix("sqlite:///")
    con = sqlite3.connect(path)
    nodes = set(
        con.execute(
            "select t, id, hier_parent_id, t_node_id, t_hier_id, z, y, x, area, frontier, height, pickle "
            "from nodes"
        )
    )
    overlaps = set(con.execute("select node_id, ancestor_id from overlaps"))
    return nodes, overlaps


def _config(folder: Path, n_workers: int, threshold: float) -> MainConfig:
    folder.mkdir()
    config = MainConfig()
    config.data_config.working_dir = folder
    config.segmentation_config.n_workers = n_workers
    config.segmentation_config.threshold = threshold
    config.segmentation_config.min_area = 40
    config.segmentation_config.max_area = 600
    config.segmentation_config.min_frontier = 0.0
    return config


@pytest.mark.parametrize("n_workers,chunks", [(1, ()), (3, ()), (3, (8, 16, 16))])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_parallel_segmentation_adds_the_rows_of_the_per_frame_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    n_workers: int,
    chunks: tuple,
    dtype: np.dtype,
) -> None:
    foreground, contours = _frames(0, dtype, chunks=chunks)
    threshold = (
        0.5003  # not a float16 value: float16 frames compare in float16, as NumPy does
    )

    parallel = _config(tmp_path / "parallel", n_workers, threshold)
    assert processing._segment_in_parallel(foreground, parallel, None, None)
    segment(foreground, contours, parallel)

    monkeypatch.setattr(processing, "_segment_in_parallel", lambda *args: False)
    per_frame = _config(tmp_path / "per_frame", n_workers, threshold)
    segment(foreground, contours, per_frame)

    expected, found = _rows(per_frame), _rows(parallel)
    assert len(expected[0]) > 10 and len(expected[1]) > 10
    assert found == expected


@pytest.mark.parametrize("node_id", [7, 2**16, 1_000_123, 2**31 - 1, 2**31, 2**40])
def test_a_node_pickled_with_a_placeholder_gets_the_bytes_of_its_id(
    node_id: int,
) -> None:
    mask = np.ones((2, 3, 3), dtype=bool)
    mask[0, 0, 0] = False
    node = Node.from_mask(time=2, mask=mask, bbox=np.array([1, 2, 1, 3, 5, 4]))
    data, at = _pickled(node)
    assert at > 0 and data[at : at + 4] == _PLACEHOLDER.to_bytes(4, "little")

    node.id = node_id
    assert _with_id(data, at, node_id) == pickle.dumps(node)
    assert pickle.loads(_with_id(data, at, node_id)).id == node_id


@pytest.mark.parametrize("n_workers", [1, 3])
def test_each_frame_is_inserted_holding_the_lock_before_its_callback(
    tmp_path: Path, n_workers: int
) -> None:
    foreground, contours = _frames(1, np.float32, length=4)
    config = _config(tmp_path / "db", n_workers, 0.5)
    path = config.data_config.database_path
    engine = sqla.create_engine(path)
    Base.metadata.create_all(engine)
    lock, seen = threading.Lock(), []

    def inserted(time: int) -> None:
        assert not lock.locked()  # released once the frame is in
        with Session(engine) as session:
            count = session.query(NodeDB).filter(NodeDB.t == time).count()
        seen.append((time, count))

    segment_frames(
        foreground,
        contours,
        range(4),
        config.segmentation_config,
        path,
        1_000_000,
        inserted=inserted,
        lock=lock,
    )
    assert sorted(t for t, _ in seen) == [0, 1, 2, 3]
    assert all(count > 0 for _, count in seen)
