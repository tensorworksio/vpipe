import ctypes
import functools

import numpy as np
import pytest
from conftest import FRAME_BYTES, SHAPE, Arena
from tinygrad.device import Device

from vpipe import VPipePlugin
from vpipe.plugin import Frame
from vpipe.tensor_bridge import crop, frame_tensor, to_nchw


@functools.cache
def _works(device: str) -> bool:
    """Whether Tinygrad can compile and run a kernel on `device`."""
    try:
        from tinygrad.tensor import Tensor

        return bool((Tensor([1, 2], device=device) + 1).tolist() == [2, 3])
    except Exception:
        return False


def _device_param(device: str) -> object:
    # The CPU device needs clang; GPUs need their driver
    return pytest.param(
        device,
        marks=pytest.mark.skipif(
            not _works(device), reason=f"Tinygrad can't run kernels on {device}"
        ),
    )


DEVICES = [_device_param("CPU")] + (
    [_device_param(Device.DEFAULT)] if Device.DEFAULT != "CPU" else []
)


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
    tensor = frame_tensor(frame, device)

    assert tensor.shape == SHAPE
    assert tensor.device == Device.canonicalize(device)
    assert (tensor.numpy() == frame).all()
    # The frame stays read-only
    assert not frame.flags.writeable


@pytest.mark.parametrize("device", DEVICES)
def test_cpu_tensors_share_the_slot_and_others_copy_it(
    arena: Arena, device: str
) -> None:
    frame = _gradient_frame(arena)
    before = frame.copy()
    tensor = frame_tensor(frame, device)

    # The source refills the slot after the plugin returns
    ctypes.memset(frame.ctypes.data, 7, FRAME_BYTES)

    if device == "CPU":
        assert (tensor.numpy() == 7).all()
    else:
        assert (tensor.numpy() == before).all()


@pytest.mark.parametrize("device", DEVICES)
def test_frame_tensor_defaults_to_tinygrad_s_device(arena: Arena, device: str) -> None:
    if device != Device.DEFAULT:
        pytest.skip("only checks the default device")
    assert frame_tensor(_gradient_frame(arena)).device == Device.DEFAULT


def test_frame_tensor_rejects_slices(arena: Arena) -> None:
    frame = _gradient_frame(arena)
    with pytest.raises(ValueError, match="not a slice: crop the tensor instead"):
        frame_tensor(frame[:, ::2])


@pytest.mark.parametrize("device", DEVICES)
def test_crop_widens_to_whole_pixels_and_clamps(arena: Arena, device: str) -> None:
    frame = _gradient_frame(arena)
    image = frame_tensor(frame, device)

    assert (crop(image, [10, 20, 30, 25]).numpy() == frame[20:25, 10:30]).all()
    assert (crop(image, [10.5, 20.2, 29.1, 24.9]).numpy() == frame[20:25, 10:30]).all()
    # A detection spilling over the border keeps the part inside the image
    assert (crop(image, [-5, 60, 70, 99]).numpy() == frame[60:64, 0:64]).all()


@pytest.mark.parametrize(
    "bbox", [[70, 0, 80, 10], [0, -10, 10, 0], [5, 5, 5, 10], [10, 10, 5, 20]]
)
def test_crop_rejects_boxes_outside_the_image(bbox: list[float]) -> None:
    from tinygrad.tensor import Tensor

    image = Tensor.empty(*SHAPE)
    with pytest.raises(ValueError, match="outside the 64x64 image"):
        crop(image, bbox)


@pytest.mark.parametrize("device", DEVICES)
def test_to_nchw_makes_a_float_batch(arena: Arena, device: str) -> None:
    frame = _gradient_frame(arena)
    image = frame_tensor(frame, device)

    batch = to_nchw(crop(image, [0, 0, 32, 16]))
    assert batch.shape == (1, 3, 16, 32)
    expected = frame[0:16, 0:32].transpose(2, 0, 1)[None] / 255
    np.testing.assert_allclose(batch.numpy(), expected, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_to_nchw_resizes(device: str) -> None:
    from tinygrad.dtype import dtypes
    from tinygrad.tensor import Tensor

    # A flat image stays flat whatever the interpolation
    flat = Tensor.full((40, 30, 3), 51, dtype=dtypes.uint8, device=device)
    batch = to_nchw(flat, size=(8, 16))

    assert batch.shape == (1, 3, 8, 16)
    np.testing.assert_allclose(batch.numpy(), 0.2, rtol=1e-6)
