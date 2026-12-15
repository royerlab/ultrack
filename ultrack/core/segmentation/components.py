"""Connected components of ``foreground > threshold`` without a label volume.

The components ``scipy.ndimage.label`` finds (6-connected, its default structure), numbered as it
numbers them (raster order of their first voxel), with each one's size and tight bounding box,
computed in numba threads straight from the stored dtype (float16 included, through a lookup table
of NumPy's own comparison). A 6.7e9 voxel float16 volume with ~0.2% foreground takes 0.4 s on 32
cores, against 90 s for thresholding in float32, ``ndi.label`` and ``remove_small_objects``.

The foreground is held as runs along x: a run is (row, x0, x1) with row = z * Y + y, in raster
order. Union-find over the runs links each union to the smaller index, so a component's root is its
first run in raster order, and numbering roots in run order is scipy's numbering.
"""

from typing import Tuple

import numba as nb
import numpy as np
from numpy.typing import ArrayLike


@nb.njit(inline="always")
def _is_foreground(v, lut, use_lut, threshold) -> bool:
    if use_lut:
        return lut[np.intp(v)]
    return v > threshold


@nb.njit(parallel=True, nogil=True, cache=True)
def _count_runs(det, lut, use_lut, threshold, counts) -> None:
    Z, Y, X = det.shape
    for r in nb.prange(Z * Y):
        z, y = r // Y, r % Y
        n, inside = 0, False
        for x in range(X):
            f = _is_foreground(det[z, y, x], lut, use_lut, threshold)
            if f and not inside:
                n += 1
            inside = f
        counts[r] = n


@nb.njit(parallel=True, nogil=True, cache=True)
def _fill_runs(det, lut, use_lut, threshold, offsets, run_row, run_x0, run_x1) -> None:
    Z, Y, X = det.shape
    for r in nb.prange(Z * Y):
        z, y = r // Y, r % Y
        k, inside, start = offsets[r], False, 0
        for x in range(X):
            f = _is_foreground(det[z, y, x], lut, use_lut, threshold)
            if f and not inside:
                start = x
            elif inside and not f:
                run_row[k], run_x0[k], run_x1[k] = r, start, x
                k += 1
            inside = f
        if inside:
            run_row[k], run_x0[k], run_x1[k] = r, start, X
            k += 1


@nb.njit(nogil=True, inline="always")
def _find(parent: np.ndarray, a: int) -> int:
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


@nb.njit(nogil=True, inline="always")
def _union(parent: np.ndarray, a: int, b: int) -> None:
    ra, rb = _find(parent, a), _find(parent, b)
    if ra < rb:
        parent[rb] = ra
    elif rb < ra:
        parent[ra] = rb


@nb.njit(nogil=True, inline="always")
def _join_rows(parent, offsets, run_x0, run_x1, r: int, q: int) -> None:
    """Union the runs of row r with the overlapping runs of row q (both sorted by x)."""
    i, i_end = offsets[r], offsets[r + 1]
    j, j_end = offsets[q], offsets[q + 1]
    while i < i_end and j < j_end:
        if run_x0[i] < run_x1[j] and run_x0[j] < run_x1[i]:
            _union(parent, i, j)
        if run_x1[i] < run_x1[j]:
            i += 1
        else:
            j += 1


@nb.njit(parallel=True, nogil=True, cache=True)
def _union_slabs(parent, offsets, run_x0, run_x1, Z: int, Y: int, slab: int) -> None:
    n_slabs = (Z + slab - 1) // slab
    for s in nb.prange(n_slabs):
        z0, z1 = s * slab, min(Z, (s + 1) * slab)
        for z in range(z0, z1):
            for y in range(Y):
                r = z * Y + y
                if y > 0:
                    _join_rows(parent, offsets, run_x0, run_x1, r, r - 1)
                if z > z0:
                    _join_rows(parent, offsets, run_x0, run_x1, r, r - Y)


@nb.njit(nogil=True, cache=True)
def _union_boundaries(
    parent, offsets, run_x0, run_x1, Z: int, Y: int, slab: int
) -> None:
    for zb in range(slab, Z, slab):
        for y in range(Y):
            r = zb * Y + y
            _join_rows(parent, offsets, run_x0, run_x1, r, r - Y)


@nb.njit(nogil=True, cache=True)
def _number(parent, run_row, run_x0, run_x1, Y: int) -> tuple:
    """Resolve roots (forward: a parent's index is never larger), number components in order of
    their first run, and accumulate each one's size and bounding box (z0, y0, x0, z1, y1, x1).
    """
    R = parent.shape[0]
    label = np.empty(R, np.int32)
    n = 0
    for i in range(R):
        p = parent[parent[i]]
        parent[i] = p
        if p == i:
            n += 1
            label[i] = n
        else:
            label[i] = label[p]
    size = np.zeros(n + 1, np.int64)
    box = np.empty((n + 1, 6), np.int64)
    box[:, :3] = np.iinfo(np.int64).max
    box[:, 3:] = -1
    for i in range(R):
        c = label[i]
        z, y = run_row[i] // Y, run_row[i] % Y
        size[c] += run_x1[i] - run_x0[i]
        box[c, 0] = min(box[c, 0], z)
        box[c, 1] = min(box[c, 1], y)
        box[c, 2] = min(box[c, 2], run_x0[i])
        box[c, 3] = max(box[c, 3], z + 1)
        box[c, 4] = max(box[c, 4], y + 1)
        box[c, 5] = max(box[c, 5], run_x1[i])
    return label, size, box


def _comparison(dtype: np.dtype, threshold: float) -> tuple:
    """(lookup table, whether to use it, threshold) reproducing NumPy's ``frame > threshold``.

    numba has no float16 on the CPU, so a float16 frame is read as its bits through a table of
    NumPy's own comparison of every float16 value (NaNs, infinities and negatives included). Other
    dtypes compare with the threshold cast as NumPy casts it against an array of that dtype.
    """
    if dtype == np.float16:
        values = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16).view(np.float16)
        return values > threshold, True, 0.0
    cast = (np.zeros(1, dtype=dtype) + threshold)[0]
    return np.zeros(0, dtype=bool), False, cast


class Runs:
    """The foreground of ``frame > threshold`` (a 3D frame) as runs along x.

    Attributes
    ----------
    shape : tuple
        The frame's shape (Z, Y, X).
    row, x0, x1 : np.ndarray
        Each run's row (z * Y + y) and x range (x1 exclusive), in raster order.
    label : np.ndarray
        Each run's component, numbered as ``scipy.ndimage.label`` numbers them (from 1).
    size : np.ndarray
        Each component's number of voxels (index 0 unused).
    box : np.ndarray
        Each component's bounding box (z0, y0, x0, z1, y1, x1; ends exclusive).
    """

    def __init__(self, frame: ArrayLike, threshold: float, slab: int = 16) -> None:
        frame = np.asarray(frame)
        if frame.ndim != 3:
            raise ValueError(f"Expected a 3D frame, found shape {frame.shape}.")
        Z, Y, X = self.shape = frame.shape
        lut, use_lut, cast = _comparison(frame.dtype, threshold)
        det = frame.view(np.uint16) if use_lut else frame
        if det.dtype == bool:
            det = det.view(np.uint8)
        counts = np.empty(Z * Y, np.int64)
        _count_runs(det, lut, use_lut, cast, counts)
        self.offsets = np.zeros(Z * Y + 1, np.int64)
        np.cumsum(counts, out=self.offsets[1:])
        R = int(self.offsets[-1])
        self.row = np.empty(R, np.int64)
        self.x0 = np.empty(R, np.int64)
        self.x1 = np.empty(R, np.int64)
        _fill_runs(det, lut, use_lut, cast, self.offsets, self.row, self.x0, self.x1)
        parent = np.arange(R, dtype=np.int64)
        # z-slabs in parallel, then the seams between them
        _union_slabs(parent, self.offsets, self.x0, self.x1, Z, Y, slab)
        _union_boundaries(parent, self.offsets, self.x0, self.x1, Z, Y, slab)
        self.label, self.size, self.box = _number(parent, self.row, self.x0, self.x1, Y)

    @property
    def num_components(self) -> int:
        return len(self.size) - 1

    def mask(self, component: int, order: np.ndarray, first: np.ndarray) -> np.ndarray:
        """A component's mask in its bounding box.

        `order` lists the runs sorted by component and `first[c]` is where component c starts in
        it (see `component_order`).
        """
        z0, y0, x0, z1, y1, x1 = (int(v) for v in self.box[component])
        mask = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=bool)
        Y = self.shape[1]
        for k in order[first[component] : first[component + 1]]:
            z, y = divmod(int(self.row[k]), Y)
            mask[z - z0, y - y0, self.x0[k] - x0 : self.x1[k] - x0] = True
        return mask

    def component_order(self) -> Tuple[np.ndarray, np.ndarray]:
        """(runs sorted by component, where each component starts in that order)."""
        order = np.argsort(self.label, kind="stable")
        counts = np.bincount(self.label, minlength=len(self.size))
        return order, np.concatenate([[0], np.cumsum(counts)])

    def labels(self) -> np.ndarray:
        """The label volume (int32), as ``scipy.ndimage.label`` would return it."""
        labels = np.zeros(self.shape, np.int32)
        Y = self.shape[1]
        for k in range(len(self.row)):
            z, y = divmod(int(self.row[k]), Y)
            labels[z, y, self.x0[k] : self.x1[k]] = self.label[k]
        return labels
