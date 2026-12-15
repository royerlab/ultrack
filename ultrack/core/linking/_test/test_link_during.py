from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import pytest
import zarr

from ultrack import link, segment
from ultrack.config import MainConfig
from ultrack.core.database import LinkDB
from ultrack.core.linking.during import Linker, segment_and_link


def _rows(config: MainConfig) -> Tuple[list, list]:
    path = config.data_config.database_path
    nodes = pd.read_sql_query("SELECT id, t, z, y, x, area FROM nodes", con=path)
    links = pd.read_sql_table(LinkDB.__tablename__, con=path)
    return (
        sorted(nodes.itertuples(index=False)),
        sorted(links[["source_id", "target_id", "weight"]].itertuples(index=False)),
    )


@pytest.mark.parametrize(
    "config_content",
    [
        {
            "segmentation.n_workers": 1,
            "linking.n_workers": 1,
            "linking.max_distance": 1000,
        },
        {
            "segmentation.n_workers": 3,
            "linking.n_workers": 3,
            "linking.max_distance": 1000,
        },
    ],
    indirect=True,
)
@pytest.mark.parametrize("timelapse_mock_data", [{"length": 5}], indirect=True)
@pytest.mark.parametrize("colors", [False, True])
def test_linking_during_segmentation_adds_the_rows_of_segment_then_link(
    tmp_path: Path,
    config_instance: MainConfig,
    timelapse_mock_data: Tuple[zarr.Array, zarr.Array, zarr.Array],
    colors: bool,
) -> None:
    foreground, contours, _ = timelapse_mock_data
    images = []
    if colors:
        values = np.random.default_rng(0).random(foreground.shape, np.float32)
        image = zarr.create_array(
            store=zarr.storage.MemoryStore(),
            shape=values.shape,
            chunks=(1, *(min(16, n) for n in values.shape[1:])),
            dtype=values.dtype,
        )
        image[:] = values
        images = [image]

    after = config_instance
    segment(foreground, contours, after)
    link(after, images=images, scale=(2, 1, 1))

    during = after.model_copy(deep=True)
    during.data_config.working_dir = tmp_path / "during"
    segment_and_link(foreground, contours, during, images=images, scale=(2, 1, 1))

    expected = _rows(after)
    assert len(expected[0]) > 0 and len(expected[1]) > 0
    assert _rows(during) == expected
    assert not list(during.data_config.working_dir.glob("*.lock"))


def test_a_linker_whose_time_points_never_arrive_stops(
    config_instance: MainConfig,
) -> None:
    linker = Linker(config_instance, range(3), n_workers=2)
    linker.inserted(0)  # 1 and 2 never reach the database
    with pytest.raises(RuntimeError, match="2 pairs left"):
        linker.wait()
