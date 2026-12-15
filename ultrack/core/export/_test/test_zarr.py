from pathlib import Path

import numpy as np
import pytest

from ultrack import MainConfig, to_tracks_layer, tracks_to_zarr
from ultrack.core.export.utils import export_segmentation_generic
from ultrack.core.export.zarr import Exporter


@pytest.mark.parametrize("n_workers", [1, 2])
@pytest.mark.parametrize("chunks", [(1, 16, 16, 16), (1, 64, 64, 64), None])
def test_tracks_to_zarr_paints_what_whole_frames_would(
    tracked_database_mock_data: MainConfig,
    tmp_path: Path,
    n_workers: int,
    chunks: tuple,
) -> None:
    config = tracked_database_mock_data
    config.data_config.n_workers = n_workers
    tracks, _ = to_tracks_layer(config)
    tracks = tracks.set_index("id")
    shape = tuple(config.data_config.metadata["shape"])

    expected = np.zeros(shape, dtype=np.int32)

    def _write(t: int, frame: np.ndarray) -> None:
        expected[t] = frame

    config.data_config.n_workers = 1  # the expected frames are written in this process
    export_segmentation_generic(config.data_config, tracks, _write)
    config.data_config.n_workers = n_workers

    array = tracks_to_zarr(
        config, tracks, store_or_path=tmp_path / "segments.zarr", chunks=chunks
    )
    assert array.dtype == np.int32 and array.shape == shape
    assert len(np.unique(expected)) > 2
    np.testing.assert_array_equal(array[:], expected)


def test_a_started_exporter_paints_the_same_and_stores_no_empty_chunk(
    tracked_database_mock_data: MainConfig,
    tmp_path: Path,
) -> None:
    config = tracked_database_mock_data
    tracks, _ = to_tracks_layer(config)
    tracks = tracks.set_index("id")
    chunks = (1, 16, 16, 16)

    config.data_config.n_workers = 1
    expected = tracks_to_zarr(
        config, tracks, store_or_path=tmp_path / "serial.zarr", chunks=chunks
    )[:]
    with Exporter(3) as exporter:
        array = tracks_to_zarr(
            config,
            tracks,
            store_or_path=tmp_path / "exporter.zarr",
            chunks=chunks,
            exporter=exporter,
        )
    np.testing.assert_array_equal(array[:], expected)

    t, z, y, x = (n // c for n, c in zip(expected.shape, chunks))
    blocks = expected.reshape(t, 1, z, 16, y, 16, x, 16)
    painted = int((blocks != 0).any(axis=(1, 3, 5, 7)).sum())
    assert painted > 0
    assert array.nchunks_initialized == painted
