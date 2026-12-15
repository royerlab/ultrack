import itertools
import logging
import shutil
import tempfile
import warnings
import weakref
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Optional, Tuple, Type, Union

import numpy as np
import zarr
import zarr.storage
from numpy.typing import ArrayLike
from tqdm import tqdm
from zarr.abc.store import Store
from zarr.storage import StoreLike

LOG = logging.getLogger(__name__)


def large_chunk_size(
    shape: Tuple[int],
    dtype: Union[str, np.dtype],
    max_size: int = 2147483647,
) -> Tuple[int]:
    """
    Computes a large chunk size for a given `shape` and `dtype`.
    Large chunks improves the performance on Elastic Storage Systems (ESS).
    Leading dimension (time) will always be chunked as 1.

    Parameters
    ----------
    shape : Tuple[int]
        Input data shape.
    dtype : Union[str, np.dtype]
        Input data type.
    max_size : int, optional
        Reference maximum size, by default 2147483647

    Returns
    -------
    Tuple[int]
        Suggested chunk size.
    """
    if not isinstance(dtype, np.dtype):
        dtype = np.dtype(dtype)

    plane_shape = np.minimum(shape[-2:], 32768)

    # used during testing, not very useful in practice
    if len(shape) == 2:
        chunks = (1, plane_shape[-1])
    elif len(shape) == 3:
        chunks = (1, *plane_shape)
    else:
        depth = min(max_size // (dtype.itemsize * np.prod(plane_shape)), shape[1])
        chunks = (1,) * (len(shape) - 3) + (depth, *plane_shape)

    # Python integers: recent zarr releases refuse NumPy integers as chunk sizes
    return tuple(int(c) for c in chunks)


def validate_and_overwrite_path(
    path: Path, overwrite: bool, msg_type: Literal["cli", "api"]
) -> None:
    """Validates and errors existance of path (or dir) and overwrites it if requested."""

    if msg_type == "cli":
        msg = f"{path} already exists. Set `--overwrite` option to overwrite it."

    elif msg_type == "api":
        msg = f"{path} already exists. Set `overwrite=True` to overwrite it."

    else:
        raise ValueError(f"Invalid `msg_type` {msg_type}, must be `cli` or `api`.")

    if path.exists():
        if overwrite:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        else:
            raise ValueError(msg)


def check_array_chunk(array: ArrayLike) -> None:
    """Checks if chunked array has chunk size of 1 on time dimension."""
    if hasattr(array, "chunks"):
        chunk_shape = array.chunks
        if isinstance(chunk_shape[0], tuple):
            # sometimes the chunk shapes items are tuple, I don't know why
            chunk_shape = chunk_shape[0]
        if chunk_shape[0] != 1:
            warnings.warn(
                f"Array not chunked over time dimension. Found chunk of shape {array.chunks}."
                "Performance will be slower."
            )


def array_apply(
    *in_arrays: ArrayLike,
    func: Callable,
    out_array: Optional[ArrayLike] = None,
    axis: Union[Tuple[int], int] = 0,
    out_zarr_kwargs: Optional[Dict[str, Any]] = {},
    **kwargs,
) -> zarr.Array:
    """Apply a function over a given dimension of an array.

    Parameters
    ----------
    in_arrays : ArrayLike
        Arrays to apply function to.
    func : function
        Function to apply over time.
    out_array : ArrayLike, optional
        Array to store result of function if not provided a new array is created, by default None.
        See `create_zarr` for more information.
    axis : Union[Tuple[int], int], optional
        Axis of data to apply func, by default 0.
    args : tuple
        Positional arguments to pass to func.
    out_zarr_kwargs : Dict[str, Any], optional
        Keyword arguments to pass to `create_zarr`.
        If `dtype` and `shape` are not provided, they are inferred from the first input array.
    **kwargs :
        Keyword arguments to pass to func.

    Returns
    -------
    zarr.Array
        `out_array` or new array with result of function.
    """
    name = func.__name__ if hasattr(func, "__name__") else type(func).__name__

    if out_array is None:
        for param in ("shape", "dtype"):
            if param not in out_zarr_kwargs:
                out_zarr_kwargs[param] = getattr(in_arrays[0], param)
        out_array = create_zarr(**out_zarr_kwargs)

    try:
        in_shape = [arr.shape for arr in in_arrays]
        np.broadcast_shapes(out_array.shape, *in_shape)
    except ValueError as e:
        LOG.warning(
            f"Warning: if you are not using multichannel operations, "
            f"this can be an error. {e}."
        )

    if isinstance(axis, int):
        axis = (axis,)

    stub_slicing = [slice(None) for _ in range(out_array.ndim)]
    multi_indices = list(itertools.product(*[range(out_array.shape[i]) for i in axis]))
    for indices in tqdm(multi_indices, f"Applying {name} ..."):
        for a, i in zip(axis, indices):
            stub_slicing[a] = i
        indexing = tuple(stub_slicing)

        func_result = func(*[a[indexing] for a in in_arrays], **kwargs)
        output_shape = out_array[indexing].shape
        out_array[indexing] = np.broadcast_to(func_result, output_shape)

    return out_array


def create_zarr(
    shape: Tuple[int, ...],
    dtype: np.dtype,
    store_or_path: Optional[StoreLike] = None,
    overwrite: bool = False,
    default_store_type: Optional[Type[Store]] = None,
    chunks: Optional[Tuple[int]] = None,
    **kwargs,
) -> zarr.Array:
    """Create a zarr array of zeros.

    Parameters
    ----------
    shape : Tuple[int, ...]
        Shape of the array.
    dtype : np.dtype
        Data type of the array.
    store_or_path : Optional[StoreLike], optional
        Path to store the array. If None, a ``default_store_type`` store is used when
        given, otherwise a temporary directory that is deleted together with the
        returned array, by default None
    overwrite : bool, optional
        Overwrite existing file, by default False
    chunks : Optional[Tuple[int]], optional
        Chunk size, if not provided it chunks time with 1 and the spatial dimensions as big as possible.

    Returns
    -------
    zarr.Array
        Zarr array of zeros.
    """
    if "path" in kwargs:
        raise ValueError("`path` is not a valid argument, use `store_or_path` instead.")

    tmp_dir = None
    if store_or_path is None:
        if default_store_type is None:
            tmp_dir = tempfile.mkdtemp()
            store = zarr.storage.LocalStore(root=tmp_dir)
        else:
            store = default_store_type()

    elif isinstance(store_or_path, Store):
        store = store_or_path

    else:
        if isinstance(store_or_path, str):
            store_or_path = Path(store_or_path)

        validate_and_overwrite_path(store_or_path, overwrite, msg_type="api")

        store = zarr.storage.LocalStore(str(store_or_path))

    if chunks is None:
        chunks = large_chunk_size(shape, dtype=dtype)

    array = zarr.zeros(shape, dtype=dtype, store=store, chunks=chunks, **kwargs)
    if tmp_dir is not None:
        # Tie the temporary directory's lifetime to the array. A TemporaryDirectory
        # held only by this function was cleaned up on return, deleting the array's
        # metadata; the first chunk write then recreated the directory, which was
        # never removed.
        weakref.finalize(array, shutil.rmtree, tmp_dir, ignore_errors=True)
    return array


def make_array_writeable(array: np.ndarray) -> np.ndarray:
    """Set the writeable flag on a numpy array in-place and return it.

    Workaround for https://github.com/scikit-image/scikit-image/issues/6378:
    skimage's map_array / relabel_sequential require writable input arrays even
    though they do not mutate them. Pandas and other libraries may return
    read-only views, so this helper clears the restriction before passing
    arrays into affected skimage functions.
    """
    array.flags.writeable = True
    return array


def assert_same_length(**kwargs) -> None:
    """Validates if key-word arguments have the same length."""
    for k1, v1 in kwargs.items():
        if v1 is None:
            continue
        for k2, v2 in kwargs.items():
            if v2 is not None and len(v2) != len(v1):
                raise ValueError(
                    f"`{k1}` and `{k2}` must have the same length. Found {len(v1)} and {len(v2)}."
                )
