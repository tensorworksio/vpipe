"""Shared memory -> tinygrad.Tensor, for plugins that run a model.

A frame is a read-only NumPy view on a slot, which Tinygrad can't take as it is:
its copy to a GPU asks for a writable buffer. `frame_tensor` bridges the two
without a copy, as a tensor in host memory that the model's TinyJit function moves
to the device. There, `crop`, `to_nchw` and `letterbox` prepare model inputs.
`crop_batch` is for models that only look at small parts of a frame (OCR, Re-ID,
classifiers): it resizes them on the host, so that only they are copied to the
device. `InputSpec` reads what such a model's input looks like, `batch_sizes`
the batches to compile it for, and `warming_up` shows the progress of its first
runs.

Why the copy belongs inside TinyJit: realizing a tensor outside of a JIT makes
Tinygrad look through every live tensor first, which takes milliseconds once a
model is loaded (12 ms for a 1080p frame next to a YOLO detector, RTX 2070), while
TinyJit replays the copy with the model's kernels, without scheduling anything.
"""

import contextlib
import ctypes
import math
import sys
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from tinygrad.dtype import DType, dtypes
from tinygrad.helpers import DEBUG, Context
from tinygrad.tensor import Tensor

from .plugin import Frame

# Tinygrad's device for NumPy arrays: a tensor there wraps the array, already
# realized, and `.to(device)` copies it
HOST = "NPY"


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


def frame_tensor(frame: Frame) -> Tensor:
    """The frame as an (H, W, C) uint8 Tensor in host memory, which wraps the slot
    without a copy.

    Move it to the device inside the TinyJit function that runs the model, with
    `image.to(Device.DEFAULT)`: TinyJit then copies it at each call, once, as
    uint8, with no scheduling (see the module's docstring). Tinygrad runs no kernel
    on the host tensor itself. The copy reads the slot when it runs: do it before
    process_frame returns, since the source refills the slot after the sink
    releases it.
    """
    _check_whole_frame(frame)
    return Tensor(_writable_alias(frame), device=HOST)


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


@dataclass(frozen=True)
class Letterbox:
    """Where `letterbox` put a frame inside the model input.

    The frame was scaled by `scale`, then shifted by (`pad_x`, `pad_y`) pixels:
    input pixel = frame pixel * scale + pad.
    """

    frame_size: tuple[int, int]  # (height, width) of the frame
    size: tuple[int, int]  # (height, width) of the model input
    scale: float
    pad_x: int
    pad_y: int

    @classmethod
    def fit(cls, frame_size: tuple[int, int], size: tuple[int, int]) -> "Letterbox":
        """The largest fit of a `frame_size` frame in `size`, centered."""
        (frame_h, frame_w), (height, width) = frame_size, size
        scale = min(height / frame_h, width / frame_w)
        resized_h, resized_w = cls._resized(frame_size, scale)
        return cls(
            frame_size, size, scale, (width - resized_w) // 2, (height - resized_h) // 2
        )

    @staticmethod
    def _resized(frame_size: tuple[int, int], scale: float) -> tuple[int, int]:
        return (
            max(1, round(frame_size[0] * scale)),
            max(1, round(frame_size[1] * scale)),
        )

    @property
    def resized(self) -> tuple[int, int]:
        """(height, width) of the frame once scaled, without the padding."""
        return self._resized(self.frame_size, self.scale)

    def to_frame(self, boxes: npt.NDArray[np.floating]) -> npt.NDArray[np.float32]:
        """Maps (N, 4) [x1, y1, x2, y2] boxes from input pixels to frame pixels.

        The boxes are clamped to the frame, since a model may predict a box that
        spills into the padding.
        """
        out = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
        out[:, 0::2] = (out[:, 0::2] - self.pad_x) / self.scale
        out[:, 1::2] = (out[:, 1::2] - self.pad_y) / self.scale
        np.clip(out[:, 0::2], 0, self.frame_size[1], out=out[:, 0::2])
        np.clip(out[:, 1::2], 0, self.frame_size[0], out=out[:, 1::2])
        return out


def letterbox(
    image: Tensor, size: tuple[int, int], fill: int = 114
) -> tuple[Tensor, Letterbox]:
    """An (H, W, C) uint8 image as a (1, C, height, width) float32 batch in [0, 1].

    Unlike `to_nchw(image, size)`, the aspect ratio is kept: the image is resized
    to fit `size` = (height, width), centered, and the rest is filled with the gray
    level `fill` (114 is what YOLO models are trained with). Everything runs on the
    image's device. The returned `Letterbox` maps the model's boxes back to the
    image with `to_frame`.
    """
    box = Letterbox.fit((int(image.shape[0]), int(image.shape[1])), size)
    resized = box.resized
    batch = to_nchw(image, None if resized == box.frame_size else resized)
    (height, width), (resized_h, resized_w) = size, resized
    padded: Tensor = batch.pad(
        (
            None,
            None,
            (box.pad_y, height - resized_h - box.pad_y),
            (box.pad_x, width - resized_w - box.pad_x),
        ),
        value=fill / 255,
    )
    return padded, box


def crop_batch(
    frame: Frame,
    boxes: npt.ArrayLike,
    size: tuple[int, int],
    batch: int | None = None,
) -> Tensor:
    """The parts of a frame inside `boxes`, each resized to `size` = (height,
    width), as an (N, height, width, C) uint8 Tensor in host memory.

    Each box is [x1, y1, x2, y2] in pixels of the frame, like a detection's `bbox`,
    and is stretched to `size`, with bilinear interpolation (pixel centers at +0.5,
    like OpenCV's INTER_LINEAR). A box that spills over the border repeats the
    border pixels. The crops are made on the host, from the frame in shared memory,
    so that only they are copied to the device: a few KB per box, instead of the
    whole frame, and always the same shape, which a model compiled with TinyJit
    needs. Like `frame_tensor`'s, move the tensor to the device inside the TinyJit
    function. With `batch`, the crops are padded with black ones up to that many.
    """
    _check_whole_frame(frame)
    rows = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if batch is not None and len(rows) > batch:
        raise ValueError(f"{len(rows)} boxes don't fit in a batch of {batch}")
    crops = np.zeros((batch or len(rows), *size, frame.shape[2]), dtype=np.uint8)
    if len(rows):
        crops[: len(rows)] = _sample(frame, rows, size)
    return Tensor(crops, device=HOST)


def _sample(
    frame: Frame, boxes: npt.NDArray[np.float64], size: tuple[int, int]
) -> npt.NDArray[np.uint8]:
    """Bilinear samples of (N, 4) boxes on a size grid: (N, height, width, C).

    Each box reads only the rows and the columns it covers, in float32, and is
    interpolated along y, then along x: a 64x128 crop takes about 0.3 ms, whatever
    the size of the frame.
    """
    height, width = size
    frame_h, frame_w = frame.shape[:2]
    crops = np.empty((len(boxes), height, width, frame.shape[2]), dtype=np.uint8)
    for crop, (x1, y1, x2, y2) in zip(crops, boxes.tolist()):
        # The source coordinates of each output pixel's center
        xs = x1 + (np.arange(width) + 0.5) * (x2 - x1) / width - 0.5
        ys = y1 + (np.arange(height) + 0.5) * (y2 - y1) / height - 0.5
        left, top = np.floor(xs), np.floor(ys)
        # The two neighbors on each axis, clamped to the frame
        x_a = np.clip(left, 0, frame_w - 1).astype(np.intp)
        x_b = np.clip(left + 1, 0, frame_w - 1).astype(np.intp)
        y_a = np.clip(top, 0, frame_h - 1).astype(np.intp)
        y_b = np.clip(top + 1, 0, frame_h - 1).astype(np.intp)
        # Along y, on the columns the box covers: (height, columns, C)
        first, last = int(x_a.min()), int(x_b.max()) + 1
        above = frame[y_a, first:last].astype(np.float32)
        below = frame[y_b, first:last].astype(np.float32)
        fy = (ys - top).astype(np.float32)[:, np.newaxis, np.newaxis]
        rows = above + (below - above) * fy
        # Then along x: (height, width, C)
        on_left, on_right = rows[:, x_a - first], rows[:, x_b - first]
        fx = (xs - left).astype(np.float32)[np.newaxis, :, np.newaxis]
        sampled = on_left + (on_right - on_left) * fx
        crop[...] = np.clip(np.rint(sampled), 0, 255)
    return crops


@dataclass(frozen=True)
class InputSpec:
    """What a model's image input looks like, read from the shape and dtype of an
    input of `OnnxRunner(path).graph_inputs`."""

    layout: Literal["NHWC", "NCHW"]
    size: tuple[int, int]  # (height, width)
    channels: int  # 1 (gray) or 3 (RGB)
    dtype: DType  # uint8: the model normalizes; float: in [0, 1]
    batch: int | None  # a fixed batch size, or None when the model takes any

    @classmethod
    def read(
        cls, model_path: str, shape: tuple[str | int, ...], dtype: DType
    ) -> "InputSpec":
        """The spec of an (N, H, W, C) or (N, C, H, W) input, or ValueError."""
        if len(shape) == 4 and shape[3] in (1, 3):
            layout: Literal["NHWC", "NCHW"] = "NHWC"
            batch, height, width, channels = shape
        elif len(shape) == 4 and shape[1] in (1, 3):
            layout = "NCHW"
            batch, channels, height, width = shape
        else:
            raise ValueError(
                f"{model_path}: expected an (N, H, W, C) or (N, C, H, W) image input "
                f"with 1 or 3 channels, found {shape}"
            )
        if not (isinstance(height, int) and isinstance(width, int)):
            raise ValueError(
                f"{model_path}: the input size isn't fixed ({shape}): export the "
                "model with a fixed height and width"
            )
        assert isinstance(channels, int)
        if not (dtype == dtypes.uint8 or dtypes.is_float(dtype)):
            raise ValueError(
                f"{model_path}: expected a uint8 or float input, found {dtype}"
            )
        return cls(
            layout,
            (height, width),
            channels,
            dtype,
            batch if isinstance(batch, int) else None,
        )


def batch_sizes(fixed: int | None, most: int) -> list[int]:
    """The batch sizes to compile a model for, smallest first: the model's `fixed`
    batch size when it has one, otherwise 1, 2, 4, ... up to `most`, which is
    included. TinyJit replays fixed shapes only, so each size is compiled once,
    and a frame's crops go to the smallest batch they fit in."""
    if fixed is not None:
        return [fixed]
    if most < 1:
        raise ValueError(f"the largest batch must be at least 1, not {most}")
    sizes = [1 << i for i in range(most.bit_length()) if 1 << i <= most]
    if sizes[-1] != most:
        sizes.append(most)
    return sizes


@contextlib.contextmanager
def warming_up() -> Generator[None, None, None]:
    """Shows Tinygrad's progress while a model compiles: wrap a plugin's warm-up in
    it, `with warming_up(): self.model.warmup()`.

    At DEBUG >= 1, Tinygrad shows its progress while it compiles a model (the
    kernels it schedules, a "compiling" bar), which otherwise looks stuck for half
    a minute. It is turned on for the warm-up only, since it then prints on every
    frame, and only on a terminal, where the bar can redraw itself: a log file
    would fill up with its redraws.
    """
    level = max(DEBUG.value, 1) if sys.stderr.isatty() else DEBUG.value
    with Context(DEBUG=level):  # type: ignore[no-untyped-call]
        yield
