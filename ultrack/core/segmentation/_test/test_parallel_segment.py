import sqlite3
from pathlib import Path

import numpy as np
import pytest
import scipy.ndimage as ndi
import zarr

import ultrack.core.segmentation.processing as processing
from ultrack import segment
from ultrack.config.config import MainConfig


def _frames(seed: int, dtype: np.dtype, length: int = 3) -> tuple:
    """Blobby foreground (with large components, to be split, and small ones, to be removed) and contours."""
    rng = np.random.default_rng(seed)
    shape = (length, 24, 48, 48)
    foreground = np.stack(
        [ndi.gaussian_filter(rng.random(shape[1:]), 2.0) for _ in range(length)]
    )
    foreground = (foreground - foreground.min()) / np.ptp(foreground)
    contours = np.stack([ndi.gaussian_gradient_magnitude(f, 1.0) for f in foreground])
    out = []
    for array, kind in ((foreground, dtype), (contours, np.float32)):
        z = zarr.create_array(
            store=zarr.storage.MemoryStore(),
            shape=shape,
            chunks=(1, *shape[1:]),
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


@pytest.mark.parametrize("n_workers", [1, 3])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_parallel_segmentation_adds_the_rows_of_the_per_frame_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_workers: int, dtype: np.dtype
) -> None:
    foreground, contours = _frames(0, dtype)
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
