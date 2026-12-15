import numpy as np
import pytest
import scipy.ndimage as ndi

from ultrack.core.segmentation.components import Runs


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.uint8, bool])
@pytest.mark.parametrize("seed", range(4))
def test_runs_label_as_scipy_does(seed: int, dtype: np.dtype) -> None:
    rng = np.random.default_rng(seed)
    shape = tuple(int(n) for n in rng.integers(5, 40, 3))
    smooth = ndi.gaussian_filter(rng.random(shape), rng.uniform(0.5, 2))
    if dtype in (np.uint8, bool):
        frame = (smooth * 255 if dtype == np.uint8 else smooth > 0.5).astype(dtype)
        threshold = 127.5 if dtype == np.uint8 else 0.5
    else:
        frame = smooth.astype(dtype)
        frame.flat[rng.integers(0, frame.size, 3)] = [np.nan, -1, np.inf]
        threshold = float(np.quantile(smooth, rng.uniform(0.3, 0.9)))

    runs = Runs(frame, threshold, slab=int(rng.integers(1, 9)))

    expected, n = ndi.label(frame > threshold, output=np.int32)
    np.testing.assert_array_equal(runs.labels(), expected)
    assert runs.num_components == n
    np.testing.assert_array_equal(
        runs.size[1:], np.bincount(expected.ravel(), minlength=n + 1)[1:]
    )
    for c, found in enumerate(ndi.find_objects(expected), start=1):
        assert tuple(runs.box[c]) == (
            *(s.start for s in found),
            *(s.stop for s in found),
        )


@pytest.mark.parametrize(
    "threshold", [0.0, 0.3, 0.5, 1e-4, 0.2998046875, 0.30029296875, 65504.0, -0.5]
)
def test_float16_frames_compare_as_numpy_does(threshold: float) -> None:
    # every float16 value, NaNs, infinities and negatives included
    values = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16).view(np.float16)
    frame = values.reshape(1, 256, 256)
    runs = Runs(frame, threshold)
    np.testing.assert_array_equal(runs.labels() > 0, frame > threshold)
