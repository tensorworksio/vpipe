import ctypes
import sys

import numpy as np
import pytest
from tinygrad.dtype import DType, dtypes
from tinygrad.engine.jit import TinyJit
from tinygrad.helpers import DEBUG
from tinygrad.tensor import Tensor

from vpipe import VPipePlugin
from vpipe.plugin import Frame
from vpipe.tensor_bridge import (
    HOST,
    InputSpec,
    Letterbox,
    batch_sizes,
    crop,
    crop_batch,
    frame_tensor,
    letterbox,
    to_nchw,
    warming_up,
)

from conftest import FRAME_BYTES, SHAPE, Arena
from helpers import DEVICES


def _gradient_frame(arena: Arena) -> Frame:
    """A slot whose pixel (y, x, c) is (y + x + c) % 256, seen like a plugin sees it."""
    slot_id = arena.arena.acquire_free_slot(0)
    assert slot_id is not None
    y, x, c = np.indices(SHAPE)
    pixels = ((y + x + c) % 256).astype(np.uint8)
    ctypes.memmove(arena.arena.slot_ptr_addr(slot_id), pixels.ctypes.data, FRAME_BYTES)
    return VPipePlugin()._get_zero_copy_array(arena.memory(slot_id))


@pytest.mark.parametrize("device", DEVICES)
def test_frame_tensor_holds_the_frame(arena: Arena, device: str) -> None:
    frame = _gradient_frame(arena)
    tensor = frame_tensor(frame)

    assert tensor.shape == SHAPE
    assert tensor.device == HOST
    assert (tensor.to(device).numpy() == frame).all()
    # The frame stays read-only
    assert not frame.flags.writeable


@pytest.mark.parametrize("device", DEVICES)
def test_frame_tensor_wraps_the_slot_until_it_is_copied(
    arena: Arena, device: str
) -> None:
    frame = _gradient_frame(arena)
    before = frame.copy()
    copied = frame_tensor(frame).to(device).realize()
    wrapped = frame_tensor(frame)

    # The source refills the slot after the plugin returns
    ctypes.memset(frame.ctypes.data, 7, FRAME_BYTES)

    assert (copied.numpy() == before).all()
    assert (wrapped.to(device).numpy() == 7).all()


@pytest.mark.parametrize("device", DEVICES)
def test_a_jit_copies_each_frame_to_the_device(arena: Arena, device: str) -> None:
    @TinyJit
    def mean(image: Tensor) -> Tensor:
        result: Tensor = image.to(device).float().mean().realize()
        return result

    frames = []
    for value in (10, 20, 30):
        slot_id = arena.arena.acquire_free_slot(0)
        assert slot_id is not None
        ctypes.memset(arena.arena.slot_ptr_addr(slot_id), value, FRAME_BYTES)
        frames.append(VPipePlugin()._get_zero_copy_array(arena.memory(slot_id)))
    # Enough calls for TinyJit to capture, then replay: every call copies the
    # pixels of its own slot
    means = [mean(frame_tensor(frames[i % 3])).item() for i in range(7)]

    assert means == [10, 20, 30, 10, 20, 30, 10]


def test_frame_tensor_rejects_slices(arena: Arena) -> None:
    frame = _gradient_frame(arena)
    with pytest.raises(ValueError, match="not a slice: crop the tensor instead"):
        frame_tensor(frame[:, ::2])


@pytest.mark.parametrize("device", DEVICES)
def test_crop_widens_to_whole_pixels_and_clamps(arena: Arena, device: str) -> None:
    frame = _gradient_frame(arena)
    image = frame_tensor(frame).to(device)

    assert (crop(image, [10, 20, 30, 25]).numpy() == frame[20:25, 10:30]).all()
    assert (crop(image, [10.5, 20.2, 29.1, 24.9]).numpy() == frame[20:25, 10:30]).all()
    # A detection spilling over the border keeps the part inside the image
    assert (crop(image, [-5, 60, 70, 99]).numpy() == frame[60:64, 0:64]).all()


@pytest.mark.parametrize(
    "bbox", [[70, 0, 80, 10], [0, -10, 10, 0], [5, 5, 5, 10], [10, 10, 5, 20]]
)
def test_crop_rejects_boxes_outside_the_image(bbox: list[float]) -> None:
    image = Tensor.empty(*SHAPE)
    with pytest.raises(ValueError, match="outside the 64x64 image"):
        crop(image, bbox)


@pytest.mark.parametrize("device", DEVICES)
def test_to_nchw_makes_a_float_batch(arena: Arena, device: str) -> None:
    frame = _gradient_frame(arena)
    image = frame_tensor(frame).to(device)

    batch = to_nchw(crop(image, [0, 0, 32, 16]))
    assert batch.shape == (1, 3, 16, 32)
    expected = frame[0:16, 0:32].transpose(2, 0, 1)[None] / 255
    np.testing.assert_allclose(batch.numpy(), expected, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_to_nchw_resizes(device: str) -> None:
    from tinygrad.dtype import DType, dtypes

    # A flat image stays flat whatever the interpolation
    flat = Tensor.full((40, 30, 3), 51, dtype=dtypes.uint8, device=device)
    batch = to_nchw(flat, size=(8, 16))

    assert batch.shape == (1, 3, 8, 16)
    np.testing.assert_allclose(batch.numpy(), 0.2, rtol=1e-6)


@pytest.mark.parametrize(
    "frame_size, size, scale, pad_x, pad_y, resized",
    [
        # 1080p into 640x640: bands above and below
        ((1080, 1920), (640, 640), 1 / 3, 0, 140, (360, 640)),
        # A portrait frame: bands left and right
        ((640, 320), (320, 320), 0.5, 80, 0, (320, 160)),
        # Upscaling, into a non-square input
        ((48, 64), (480, 640), 10.0, 0, 0, (480, 640)),
        # Odd leftovers go to the bottom and right bands
        ((100, 300), (64, 64), 64 / 300, 0, 21, (21, 64)),
    ],
)
def test_letterbox_fit_keeps_the_aspect_ratio(
    frame_size: tuple[int, int],
    size: tuple[int, int],
    scale: float,
    pad_x: int,
    pad_y: int,
    resized: tuple[int, int],
) -> None:
    box = Letterbox.fit(frame_size, size)

    assert box.scale == pytest.approx(scale)
    assert (box.pad_x, box.pad_y) == (pad_x, pad_y)
    assert box.resized == resized


def test_letterbox_maps_boxes_back_to_the_frame() -> None:
    box = Letterbox.fit((1080, 1920), (640, 640))  # scale 1/3, 140 px bands

    boxes = np.array([[0, 140, 640, 500], [10, 150, 20, 170]], dtype=np.float32)
    np.testing.assert_allclose(
        box.to_frame(boxes), [[0, 0, 1920, 1080], [30, 30, 60, 90]], rtol=1e-6
    )
    # Boxes that spill into the bands are clamped to the frame
    np.testing.assert_allclose(
        box.to_frame(np.array([[-8, 100, 700, 600]])), [[0, 0, 1920, 1080]]
    )
    assert box.to_frame(np.empty((0, 4))).shape == (0, 4)


@pytest.mark.parametrize("device", DEVICES)
def test_letterbox_pads_around_the_resized_image(device: str) -> None:
    from tinygrad.dtype import DType, dtypes

    flat = Tensor.full((40, 80, 3), 51, dtype=dtypes.uint8, device=device)
    batch, box = letterbox(flat, (32, 32))

    assert batch.shape == (1, 3, 32, 32)
    assert box == Letterbox.fit((40, 80), (32, 32))
    pixels = batch.numpy()
    # 16 rows of image between two 8-row bands of gray 114
    np.testing.assert_allclose(pixels[:, :, 8:24], 0.2, rtol=1e-6)
    np.testing.assert_allclose(pixels[:, :, :8], 114 / 255, rtol=1e-6)
    np.testing.assert_allclose(pixels[:, :, 24:], 114 / 255, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_letterbox_keeps_the_pixels_when_no_resize_is_needed(
    arena: Arena, device: str
) -> None:
    frame = _gradient_frame(arena)
    image = crop(frame_tensor(frame).to(device), [0, 0, 64, 32])  # 32x64

    batch, box = letterbox(image, (64, 64), fill=0)

    assert (box.scale, box.pad_x, box.pad_y) == (1.0, 0, 16)
    expected = frame[0:32].transpose(2, 0, 1)[None] / 255
    np.testing.assert_allclose(batch.numpy()[:, :, 16:48], expected, rtol=1e-6)
    assert (batch.numpy()[:, :, :16] == 0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_crop_batch_crops_on_the_host(arena: Arena, device: str) -> None:
    frame = _gradient_frame(arena)
    # A box of the output's size, on whole pixels, is a plain copy of its pixels
    crops = crop_batch(frame, [[10, 5, 18, 9], [0, 0, 8, 4]], (4, 8))

    assert crops.shape == (2, 4, 8, 3)
    assert crops.device == HOST
    pixels = crops.to(device).numpy()
    assert (pixels[0] == frame[5:9, 10:18]).all()
    assert (pixels[1] == frame[0:4, 0:8]).all()


def test_crop_batch_interpolates_and_stretches(arena: Arena) -> None:
    frame = _gradient_frame(arena)
    # Half the size: each pixel is the mean of a 2x2 block, (y + x + c) + 1 on the
    # gradient (no wrap below 256 here)
    (half,) = crop_batch(frame, [[0, 0, 16, 8]], (4, 8)).numpy()
    y, x, c = np.indices((4, 8, 3))
    assert (half == 2 * y + 2 * x + c + 1).all()
    # A 16x8 box into a square: x is squeezed twice as much as y
    (square,) = crop_batch(frame, [[0, 0, 16, 8]], (8, 8)).numpy()
    y, x, c = np.indices((8, 8, 3))
    assert (square == np.rint(y + 2 * x + 0.5 + c)).all()


def test_crop_batch_repeats_the_border_pixels(arena: Arena) -> None:
    frame = _gradient_frame(arena)
    # A box half outside the left border: its left half repeats column 0
    (crop_,) = crop_batch(frame, [[-4, 10, 4, 12]], (2, 8)).numpy()
    assert (crop_[:, :4] == frame[10:12, 0:1]).all()
    assert (crop_[:, 4:] == frame[10:12, 0:4]).all()


def test_crop_batch_pads_to_a_fixed_batch(arena: Arena) -> None:
    frame = _gradient_frame(arena)

    crops = crop_batch(frame, [[0, 0, 8, 4]], (4, 8), batch=3).numpy()
    assert crops.shape == (3, 4, 8, 3)
    assert (crops[0] == frame[0:4, 0:8]).all()
    assert (crops[1:] == 0).all()
    assert crop_batch(frame, np.zeros((0, 4)), (4, 8), batch=2).shape == (2, 4, 8, 3)
    with pytest.raises(ValueError, match="3 boxes don't fit in a batch of 2"):
        crop_batch(frame, [[0, 0, 1, 1]] * 3, (4, 8), batch=2)


def test_crop_batch_takes_a_whole_frame(arena: Arena) -> None:
    frame = _gradient_frame(arena)
    with pytest.raises(ValueError, match=r"expected a whole \(H, W, C\) uint8 frame"):
        crop_batch(frame[:, :, 0], [[0, 0, 1, 1]], (4, 8))


def test_an_input_spec_reads_both_layouts() -> None:
    nhwc = InputSpec.read("m.onnx", ("N", 64, 128, 3), dtypes.uint8)
    assert nhwc == InputSpec("NHWC", (64, 128), 3, dtypes.uint8, None)
    nchw = InputSpec.read("m.onnx", (4, 1, 32, 16), dtypes.float32)
    assert nchw == InputSpec("NCHW", (32, 16), 1, dtypes.float32, 4)


@pytest.mark.parametrize(
    "shape, dtype, error",
    [
        ((1, 64, 128), dtypes.uint8, r"expected an \(N, H, W, C\) or \(N, C, H, W\)"),
        ((1, 4, 64, 128), dtypes.uint8, "with 1 or 3 channels"),
        ((1, 3, "h", "w"), dtypes.float32, "the input size isn't fixed"),
        ((1, 3, 8, 8), dtypes.int32, "expected a uint8 or float input"),
    ],
)
def test_an_input_spec_rejects_other_inputs(
    shape: tuple[str | int, ...], dtype: DType, error: str
) -> None:
    with pytest.raises(ValueError, match=f"^m.onnx: .*{error}"):
        InputSpec.read("m.onnx", shape, dtype)


def test_batch_sizes_double_up_to_the_largest_or_keep_a_fixed_one() -> None:
    assert batch_sizes(None, 1) == [1]
    assert batch_sizes(None, 4) == [1, 2, 4]
    assert batch_sizes(None, 6) == [1, 2, 4, 6]
    assert batch_sizes(6, 4) == [6]
    with pytest.raises(ValueError, match="at least 1"):
        batch_sizes(None, 0)


def test_warming_up_shows_tinygrad_s_progress_on_a_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = DEBUG.value
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    with warming_up():
        assert DEBUG.value == max(before, 1)
    # Only while the model compiles: it would print on every frame after
    assert DEBUG.value == before


def test_warming_up_is_quiet_when_stderr_is_not_a_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A log file would fill up with the redraws of the "compiling" bar
    before = DEBUG.value
    monkeypatch.setattr(sys.stderr, "isatty", lambda: False)
    with warming_up():
        assert DEBUG.value == before
    assert DEBUG.value == before
