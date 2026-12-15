"""Reading a frame of a chunked image only in the chunks some boxes touch."""

import itertools
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike


def frame_chunks(image: ArrayLike) -> Optional[Tuple[int, ...]]:
    """The spatial chunk shape of a chunked (T, (Z), Y, X) image (zarr's ``chunks``), None otherwise."""
    chunks = getattr(image, "chunks", None)
    if chunks is None or len(chunks) != image.ndim:
        return None
    if not all(isinstance(c, (int, np.integer)) for c in chunks):
        return None  # dask arrays list every chunk's size per axis
    return tuple(int(c) for c in chunks[1:])


def touched_chunks(boxes: ArrayLike, chunk: ArrayLike) -> set:
    """Indices of the chunks any of `boxes` touches (rows of starts then ends, ends exclusive)."""
    chunk = np.asarray(chunk)
    ndim = len(chunk)
    boxes = np.asarray(boxes, dtype=np.int64).reshape(-1, 2 * ndim)
    touched = set()
    for lo, hi in zip(boxes[:, :ndim] // chunk, (boxes[:, ndim:] - 1) // chunk):
        touched.update(
            itertools.product(*(range(int(a), int(b) + 1) for a, b in zip(lo, hi)))
        )
    return touched


class ChunkedFrame:
    """One frame of a chunked image, read only in the chunks asked for, one array per chunk (a
    frame-shaped array would make most of every row a chunk touches resident).

    Indexing with integer index arrays (``frame[node.mask_indices()]``) gathers those voxels;
    indexing with slices (``frame[box]``) copies that box out. Either must lie in chunks already
    read.
    """

    def __init__(self, image: ArrayLike, time: int, chunk: Tuple[int, ...]) -> None:
        self.image, self.time = image, time
        self.shape = tuple(image.shape[1:])
        self.ndim = len(self.shape)
        self.chunk = np.asarray(chunk)
        self.dtype = np.dtype(image.dtype)
        self.chunks = {}

    def read(self, keys: set) -> None:
        """Reads the chunks in `keys` not read yet, several at once."""
        missing = [key for key in keys if key not in self.chunks]
        if not missing:
            return

        def _read(key: tuple) -> np.ndarray:
            start = np.asarray(key) * self.chunk
            stop = np.minimum(start + self.chunk, self.shape)
            box = tuple(slice(int(a), int(b)) for a, b in zip(start, stop))
            return np.asarray(self.image[(self.time, *box)])

        with ThreadPoolExecutor(min(16, len(missing))) as pool:
            for key, data in zip(missing, pool.map(_read, missing)):
                self.chunks[key] = data

    def __getitem__(self, index: tuple) -> np.ndarray:
        if all(isinstance(i, slice) for i in index):
            return self._box(index)
        coords = np.stack([np.asarray(i) for i in index])
        keys = coords // self.chunk[:, None]
        if (
            keys.shape[1] and (keys == keys[:, :1]).all()
        ):  # a node in one chunk, as a rule
            key = tuple(int(k) for k in keys[:, 0])
            return self.chunks[key][tuple(coords - keys[:, :1] * self.chunk[:, None])]
        out = np.empty(coords.shape[1], self.dtype)
        if not coords.shape[1]:
            return out
        # one number per chunk, grouped by a 1-D stable sort (np.unique over columns took 3/4 of
        # linking's time)
        grid = -(-np.asarray(self.shape) // self.chunk)
        flat = np.ravel_multi_index(tuple(keys), tuple(grid))
        order = np.argsort(flat, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(flat[order]) != 0])
        for a, b in zip(starts, np.r_[starts[1:], len(order)]):
            sel = order[a:b]
            key = tuple(int(k) for k in keys[:, sel[0]])
            local = coords[:, sel] - keys[:, sel[:1]] * self.chunk[:, None]
            out[sel] = self.chunks[key][tuple(local)]
        return out

    def _box(self, box: Tuple[slice, ...]) -> np.ndarray:
        """The voxels in `box` (slices with steps of one), copied from the chunks it touches."""
        start = np.array([s.start or 0 for s in box], dtype=np.int64)
        stop = np.array(
            [n if s.stop is None else s.stop for s, n in zip(box, self.shape)],
            dtype=np.int64,
        )
        out = np.empty(tuple(stop - start), self.dtype)
        if not out.size:
            return out
        for key in touched_chunks(np.concatenate([start, stop]), self.chunk):
            origin = np.asarray(key) * self.chunk
            lo = np.maximum(start, origin)
            hi = np.minimum(stop, origin + self.chunk)
            src = tuple(slice(int(a), int(b)) for a, b in zip(lo - origin, hi - origin))
            dst = tuple(slice(int(a), int(b)) for a, b in zip(lo - start, hi - start))
            out[dst] = self.chunks[key][src]
        return out
