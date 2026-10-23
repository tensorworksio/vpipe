"""Shared memory -> tinygrad.Tensor, for plugins that run a model.

A frame is a read-only NumPy view on a slot, which Tinygrad can't take as it is:
its copy to a GPU asks for a writable buffer. `frame_tensor` bridges the two
without an extra copy, then `crop` and `to_nchw` prepare model inputs on the device.
"""

import ctypes
import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from tinygrad.device import Device
from tinygrad.dtype import dtypes
from tinygrad.tensor import Tensor

from .plugin import Frame


def _check_whole_frame(frame: Frame) -> None:
    if frame.dtype != np.uint8 or frame.ndim != 3 or not frame.flags.c_contiguous:
        raise ValueError(
            "expected a whole (H, W, C) uint8 frame, not a slice: crop the tensor "
            "instead"
        )


def _writable_alias(frame: Frame) -> npt.NDArray[np.uint8]:
    # Tinygrad's copy to a device takes the address of its source through
    # ctypes.from_buffer, which refuses read-only buffers, although the copy only
    # reads. This alias is handed to Tinygrad and never written.
    buf = (ctypes.c_uint8 * frame.nbytes).from_address(frame.ctypes.data)
    return np.ctypeslib.as_array(buf).reshape(frame.shape)


def frame_tensor(frame: Frame, device: str | None = None) -> Tensor:
    """The frame as an (H, W, C) uint8 Tensor on `device`.

    `device` defaults to Tinygrad's default device (set with the `DEV` environment
    variable). On the CPU device, the tensor wraps the slot (Tensor.from_blob): no
    copy, but it shows the slot's current pixels, so use it before process_frame
    returns. On any other device, the frame is copied once, as uint8, before this
    function returns: the tensor no longer depends on the slot.
    """
    _check_whole_frame(frame)
    device = Device.canonicalize(device)
    if device.split(":")[0] == "CPU":
        return Tensor.from_blob(
            frame.ctypes.data, frame.shape, dtype=dtypes.uint8, device=device
        )
    return Tensor(_writable_alias(frame), device=device).realize()


def crop(image: Tensor, bbox: Sequence[float]) -> Tensor:
    """The part of an (H, W, C) image inside `bbox` = [x1, y1, x2, y2], in pixels.

    The box is widened to whole pixels and clamped to the image, so a detection
    that spills over the border still works. Raises ValueError when nothing of the
    box is left. Like any Tinygrad slice, nothing is copied until it is used.
    """
    height, width = int(image.shape[0]), int(image.shape[1])
    x1, y1, x2, y2 = bbox
    left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
    right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
    if right <= left or bottom <= top:
        raise ValueError(f"bbox {list(bbox)} is outside the {width}x{height} image")
    # Tinygrad's methods are typed as returning Any
    cropped: Tensor = image.shrink(((top, bottom), (left, right), None))
    return cropped


def to_nchw(image: Tensor, size: tuple[int, int] | None = None) -> Tensor:
    """An (H, W, C) uint8 image as the (1, C, H, W) float32 batch models take.

    Values are scaled to [0, 1]. When `size` = (height, width) is given, the image
    is resized to it with bilinear interpolation. Model-specific normalization (mean,
    std) is left to the caller.
    """
    batch: Tensor = image.permute(2, 0, 1).unsqueeze(0).float().div(255)
    if size is not None:
        batch = batch.interpolate(size, mode="linear")
    return batch
