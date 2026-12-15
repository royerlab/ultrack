import numpy as np
import zarr

from ultrack.utils.chunks import ChunkedFrame, frame_chunks, touched_chunks


def test_chunked_frame_gathers_the_voxels_of_a_frame() -> None:
    rng = np.random.default_rng(0)
    image = rng.random((2, 20, 30, 40)).astype(np.float16)
    frame = ChunkedFrame(image, 1, (8, 16, 16))
    frame.read({(a, b, c) for a in range(3) for b in range(2) for c in range(3)})
    inside = tuple(np.asarray(i) for i in ([1, 2, 7], [3, 4, 15], [0, 15, 9]))
    across = tuple(rng.integers(0, n, 50) for n in image.shape[1:])
    empty = tuple(np.array([], int) for _ in range(3))
    for index in (inside, across, empty):
        np.testing.assert_array_equal(frame[index], image[1][index])


def test_chunked_frame_copies_a_box_from_the_chunks_it_touches() -> None:
    rng = np.random.default_rng(1)
    image = zarr.create_array(
        store=zarr.storage.MemoryStore(),
        shape=(2, 20, 30, 40),
        chunks=(1, 8, 16, 16),
        dtype=np.float32,
    )
    image[:] = rng.random(image.shape).astype(np.float32)
    chunk = frame_chunks(image)
    assert chunk == (8, 16, 16)
    boxes = np.array(
        [[3, 5, 10, 12, 20, 37], [0, 0, 0, 1, 1, 1], [19, 29, 39, 20, 30, 40]]
    )
    frame = ChunkedFrame(image, 1, chunk)
    frame.read(touched_chunks(boxes, frame.chunk))
    # the second box lies in a chunk the first touches
    assert len(frame.chunks) == 2 * 2 * 3 + 1
    for z0, y0, x0, z1, y1, x1 in boxes:
        box = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
        np.testing.assert_array_equal(frame[box], image[1][box])


def test_only_chunked_arrays_have_frame_chunks() -> None:
    assert frame_chunks(np.zeros((2, 4, 4))) is None
    assert touched_chunks(np.array([[0, 0, 4, 4]]), (4, 4)) == {(0, 0)}
    assert touched_chunks(np.array([[3, 3, 5, 9]]), (4, 4)) == {
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 1),
        (1, 2),
    }
