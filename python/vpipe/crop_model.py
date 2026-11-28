"""vpipe.crop_model: the base class of a model that reads crops of a frame, such as
an image classifier, a text recognition model or a Re-ID model.

`CropModel` loads an ONNX model whose input is a batch of images of a fixed size,
and runs it on the boxes of a frame:

1. `crop_batch` cuts the boxes out of the frame in shared memory, on the host, and
   stretches them to the model's input size: only the crops go to the device.
2. A function compiled with TinyJit, one per batch size, copies them to the device,
   turns them into the model's input (gray, normalized, NCHW), runs the model,
   and keeps its first output of the expected rank.
3. `run` gives back that output for each box, as a NumPy array.

A subclass says what output it expects (`OUTPUT_RANK`, and `check_output` for the
rest), may post-process it on the device (`finish`), and turns the rows into its
results, on the host.
"""

from collections.abc import Callable, Sequence
from typing import ClassVar

import numpy as np
import numpy.typing as npt
from tinygrad.device import Device
from tinygrad.dtype import dtypes
from tinygrad.engine.jit import TinyJit
from tinygrad.nn.onnx import OnnxRunner
from tinygrad.tensor import Tensor

from .plugin import Frame
from .tensor_bridge import InputSpec, batch_sizes, crop_batch

# BT.601 luma, as OpenCV's RGB to gray conversion, for models that read gray images
GRAY = (0.299, 0.587, 0.114)


class CropModel:
    """An ONNX model that reads crops of a frame, in batches compiled with TinyJit.

    Its one input is a batch of images of a fixed size, (N, H, W, C) or
    (N, C, H, W), with C in `CHANNELS`: uint8 when the model normalizes them
    itself, float otherwise, given `(pixel - mean) / std` per channel, pixels being
    in [0, 255]. A gray input (C = 1) gets the luma of the crops, rounded, and the
    first value of `mean` and `std`.

    Of the model's outputs, the first one of rank `OUTPUT_RANK` is used: (N, ...),
    one row per crop.

    Batches: a model exported with a fixed batch size runs batches of that size.
    Any other runs batches of 1, 2, 4, ... up to `batch`, each compiled once by
    `warmup`, and a frame's boxes go to the smallest batch they fit in.
    """

    # The rank of the output to use, and how its shape reads, for error messages
    OUTPUT_RANK: ClassVar[int] = 2
    OUTPUT: ClassVar[str] = "(N, values)"
    # The number of channels of the inputs the model may take: 1 (gray), 3 (RGB)
    CHANNELS: ClassVar[tuple[int, ...]] = (3,)
    # The mean and standard deviation of a float input's pixels by default: in
    # [0, 1]. A uint8 input takes no other
    MEAN: ClassVar[tuple[float, float, float]] = (0.0, 0.0, 0.0)
    STD: ClassVar[tuple[float, float, float]] = (255.0, 255.0, 255.0)

    def __init__(
        self,
        model_path: str,
        batch: int = 4,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
    ) -> None:
        self.model_path = model_path
        probe = OnnxRunner(model_path)
        if len(probe.graph_inputs) != 1:
            raise ValueError(
                f"{model_path}: expected one input, found {list(probe.graph_inputs)}"
            )
        ((self.input_name, spec),) = probe.graph_inputs.items()
        self.input = InputSpec.read(model_path, spec.shape, spec.dtype)
        if self.input.channels not in self.CHANNELS:
            expected = (
                "an RGB input (3 channels)"
                if self.CHANNELS == (3,)
                else f"an input of {' or '.join(map(str, self.CHANNELS))} channels"
            )
            raise ValueError(f"{model_path}: expected {expected}, found {spec.shape}")
        mean = self.MEAN if mean is None else mean
        std = self.STD if std is None else std
        if len(mean) != 3 or len(std) != 3 or not all(s > 0 for s in std):
            raise ValueError("mean and std take 3 values, and std must be positive")
        self.normalize = self.input.dtype != dtypes.uint8
        if not self.normalize and (tuple(mean) != self.MEAN or tuple(std) != self.STD):
            raise ValueError(
                f"{model_path}: the model takes uint8 pixels and normalizes them "
                "itself: --mean and --std apply to float inputs only"
            )
        self.mean = tuple(float(m) for m in mean)
        self.std = tuple(float(s) for s in std)
        # TinyJit replays fixed shapes only, and Tinygrad's ONNX runner keeps the
        # batch size of its first call: one runner and one function per batch size
        sizes = batch_sizes(self.input.batch, batch)
        self.batch = sizes[-1]
        self.batch_sizes = sizes
        self._runners = {
            size: probe if size == sizes[0] else OnnxRunner(model_path)
            for size in sizes
        }
        self._jits = {size: TinyJit(self._compiled(size)) for size in sizes}
        self.output_name: str | None = None
        # The shape of the output, known once the model has run (warmup)
        self.output_shape: tuple[int, ...] | None = None

    def check_output(self, shape: tuple[int, ...]) -> None:
        """Called with the shape of the output on the model's first runs, during
        `warmup`. Override it to check the shape against what the subclass knows
        (its class names, its alphabet) and to keep its sizes: raise ValueError
        when they don't match."""

    def finish(self, output: Tensor) -> Tensor:
        """The output of the model, (size, ...), on the device, as `run` returns
        it. Runs inside the compiled function: override it to post-process the
        output there, such as scaling each row to a length of 1."""
        return output.float()

    def _compiled(self, size: int) -> Callable[[Tensor], Tensor]:
        """The function that TinyJit compiles for a batch of `size` crops."""
        runner = self._runners[size]
        channels = self.input.channels

        def model(crops: Tensor) -> Tensor:
            """(size, H, W, 3) uint8 crops on the host -> (size, ...) float rows on
            the device."""
            # The crops are copied to the device here, where TinyJit replays the copy
            images = crops.to(Device.DEFAULT)
            if channels == 1:
                weights = Tensor(GRAY, device=images.device).reshape(3, 1)
                images = (images.float() @ weights).round()
            if self.normalize:
                mean = Tensor(self.mean[:channels], device=images.device)
                std = Tensor(self.std[:channels], device=images.device)
                images = ((images.float() - mean) / std).cast(self.input.dtype)
            elif images.dtype != dtypes.uint8:
                images = images.cast(dtypes.uint8)
            if self.input.layout == "NCHW":
                images = images.permute(0, 3, 1, 2)
            outputs = runner({self.input_name: images})
            result: Tensor = self.finish(self._output(outputs)).realize()
            return result

        return model

    def _output(self, outputs: dict[str, Tensor]) -> Tensor:
        """The first output of rank `OUTPUT_RANK`, checked by `check_output`."""
        if self.output_name is None:
            ranked = [n for n, out in outputs.items() if out.ndim == self.OUTPUT_RANK]
            if not ranked:
                shapes = {name: tuple(out.shape) for name, out in outputs.items()}
                raise ValueError(
                    f"{self.model_path}: expected an {self.OUTPUT} output, found "
                    f"{shapes}"
                )
            self.output_name = ranked[0]
        output = outputs[self.output_name]
        shape = tuple(int(n) for n in output.shape)
        self.check_output(shape)
        self.output_shape = shape
        return output

    def warmup(self) -> None:
        """Compiles the model for each batch size, on black crops.

        The first runs take seconds, while Tinygrad compiles the kernels and
        TinyJit captures them: doing it before reading stdin keeps that out of the
        pipeline. Wrap it in `tensor_bridge.warming_up()` to show the progress.
        """
        black = np.zeros((1, 1, 3), dtype=np.uint8)
        for size in self._jits:
            for _ in range(2):
                self._run(black, np.zeros((size, 4)), size)

    def _run(
        self, frame: Frame, boxes: npt.NDArray[np.float64], size: int
    ) -> npt.NDArray[np.float32]:
        crops = crop_batch(frame, boxes, self.input.size, batch=size)
        rows: npt.NDArray[np.float32] = self._jits[size](crops).numpy()
        return rows[: len(boxes)]

    def run(
        self, frame: Frame, boxes: Sequence[Sequence[float]]
    ) -> npt.NDArray[np.float32]:
        """The output of the model for each box of the frame: one row per box,
        (N, ...), in the order of `boxes`. Each box is [x1, y1, x2, y2] in pixels
        of the frame, like a detection's `bbox`."""
        rows = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        chunks = []
        for start in range(0, len(rows), self.batch):
            chunk = rows[start : start + self.batch]
            size = min(s for s in self._jits if s >= len(chunk))
            chunks.append(self._run(frame, chunk, size))
        if chunks:
            return np.concatenate(chunks)
        tail = (
            self.output_shape[1:]
            if self.output_shape is not None
            else (0,) * (self.OUTPUT_RANK - 1)
        )
        return np.zeros((0, *tail), dtype=np.float32)

    def describe(self, details: str) -> str:
        """A line for the plugin's log: the input, `details` (what the output
        holds), the batch sizes and the device."""
        height, width = self.input.size
        dtype = "float" if self.normalize else "uint8"
        sizes = ", ".join(map(str, self.batch_sizes))
        return (
            f"{height}x{width} {self.input.layout} {dtype} input, {details}, "
            f"batches of {sizes}, on {Device.DEFAULT}"
        )
