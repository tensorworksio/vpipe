"""vpipe-reid: gives detections a Re-ID embedding, a vector that describes how an
object looks, with an ONNX model run by Tinygrad.

Two boxes of one person, in two cameras or a minute apart, get embeddings that
point the same way: their cosine similarity is high. A tracker uses it to tell
people apart where their places alone don't (`vpipe-track --reid`).

The boxes are cropped on the host and stretched to the model's input size
(`crop_batch`): only the crops are copied to the device, where they are
normalized, run in batches of a fixed size compiled with TinyJit, and their
embeddings scaled to a length of 1.
"""

import argparse
import sys
import time
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt
from tinygrad.device import Device
from tinygrad.dtype import dtypes
from tinygrad.engine.jit import TinyJit
from tinygrad.helpers import DEBUG, Context
from tinygrad.nn.onnx import OnnxRunner
from tinygrad.tensor import Tensor

from vpipe import (
    Frame,
    Meta,
    ProtocolError,
    VPipePlugin,
    check_detection,
    model_arg,
    models_dir,
)
from vpipe.tensor_bridge import InputSpec, batch_sizes, crop_batch

# A float input's pixels by default: normalized with ImageNet's mean and standard
# deviation, as most Re-ID models are trained (torchreid, fast-reid, NVIDIA's
# ReIdentificationNet), for pixels in [0, 255]
MEAN = (123.675, 116.28, 103.53)
STD = (58.395, 57.12, 57.375)
# Decimals of each value of an embedding in the JSON: a 256-value embedding of
# length 1 takes about 2 KB, and its cosine similarities move by less than 0.001
DECIMALS = 4


class ReidModel:
    """A Re-ID model in ONNX: NVIDIA's ReIdentificationNet, OSNet, ...

    It takes a batch of RGB images of a fixed size, (N, H, W, 3) or (N, 3, H, W):
    uint8 when the model normalizes them itself, float otherwise, given
    `(pixel - mean) / std` per channel, pixels being in [0, 255]. Its first output
    of rank 2, (N, D), holds an embedding of D values per image.
    """

    def __init__(
        self,
        model_path: str,
        mean: Sequence[float] = MEAN,
        std: Sequence[float] = STD,
        batch: int = 8,
    ) -> None:
        self.model_path = model_path
        probe = OnnxRunner(model_path)
        if len(probe.graph_inputs) != 1:
            raise ValueError(
                f"{model_path}: expected one input, found {list(probe.graph_inputs)}"
            )
        ((self.input_name, spec),) = probe.graph_inputs.items()
        self.input = InputSpec.read(model_path, spec.shape, spec.dtype)
        if self.input.channels != 3:
            raise ValueError(
                f"{model_path}: expected an RGB input (3 channels), found "
                f"{spec.shape}"
            )
        if len(mean) != 3 or len(std) != 3 or not all(s > 0 for s in std):
            raise ValueError("mean and std take 3 values, and std must be positive")
        self.normalize = self.input.dtype != dtypes.uint8
        if not self.normalize and (tuple(mean) != MEAN or tuple(std) != STD):
            raise ValueError(
                f"{model_path}: the model takes uint8 pixels and normalizes them "
                "itself: --mean and --std apply to float inputs only"
            )
        self.mean = tuple(float(m) for m in mean)
        self.std = tuple(float(s) for s in std)
        # TinyJit replays fixed shapes only, and Tinygrad's ONNX runner keeps the
        # batch size of its first call: one runner per batch size (see vpipe-ocr)
        sizes = batch_sizes(self.input.batch, batch)
        self.batch = sizes[-1]
        self.batch_sizes = sizes
        self._runners = {
            size: probe if size == sizes[0] else OnnxRunner(model_path)
            for size in sizes
        }
        self._jits = {size: TinyJit(self._embedder(size)) for size in sizes}
        self.output_name: str | None = None
        self.dims = 0  # D, known once the model has run

    def _embedder(self, size: int) -> Callable[[Tensor], Tensor]:
        """The function that TinyJit compiles for a batch of `size` crops."""
        runner = self._runners[size]

        def embeddings(crops: Tensor) -> Tensor:
            """(size, H, W, 3) uint8 crops on the host -> (size, D) embeddings of
            length 1 on the device."""
            # The crops are copied to the device here, where TinyJit replays the copy
            images = crops.to(Device.DEFAULT)
            if self.normalize:
                mean = Tensor(self.mean, device=images.device)
                std = Tensor(self.std, device=images.device)
                images = ((images.float() - mean) / std).cast(self.input.dtype)
            if self.input.layout == "NCHW":
                images = images.permute(0, 3, 1, 2)
            output = self._output(runner({self.input_name: images})).float()
            # A black crop (padding) may give zeros: its length stays 0
            length = (output * output).sum(axis=1, keepdim=True).sqrt()
            result: Tensor = (output / length.maximum(1e-12)).realize()
            return result

        return embeddings

    def _output(self, outputs: dict[str, Tensor]) -> Tensor:
        """The first output of rank 2, (N, D)."""
        if self.output_name is None:
            ranked = [name for name, out in outputs.items() if out.ndim == 2]
            if not ranked:
                shapes = {name: tuple(out.shape) for name, out in outputs.items()}
                raise ValueError(
                    f"{self.model_path}: expected an (N, D) embedding output, found "
                    f"{shapes}"
                )
            self.output_name = ranked[0]
        output = outputs[self.output_name]
        self.dims = int(output.shape[1])
        return output

    def warmup(self) -> None:
        """Compiles the model for each batch size, on black crops.

        The first runs take seconds, while Tinygrad compiles the kernels and
        TinyJit captures them: doing it before reading stdin keeps that out of the
        pipeline.
        """
        black = np.zeros((1, 1, 3), dtype=np.uint8)
        for size in self._jits:
            for _ in range(2):
                self._embed(black, np.zeros((size, 4)), size)

    def _embed(
        self, frame: Frame, boxes: npt.NDArray[np.float64], size: int
    ) -> npt.NDArray[np.float32]:
        crops = crop_batch(frame, boxes, self.input.size, batch=size)
        result: npt.NDArray[np.float32] = self._jits[size](crops).numpy()
        return result[: len(boxes)]

    def embed(
        self, frame: Frame, boxes: Sequence[Sequence[float]]
    ) -> npt.NDArray[np.float32]:
        """The embedding of each box of the frame, (N, D), each of length 1."""
        rows = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        chunks = []
        for start in range(0, len(rows), self.batch):
            chunk = rows[start : start + self.batch]
            size = min(s for s in self._jits if s >= len(chunk))
            chunks.append(self._embed(frame, chunk, size))
        if not chunks:
            return np.zeros((0, self.dims), dtype=np.float32)
        return np.concatenate(chunks)


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def _per_channel(text: str) -> tuple[float, float, float]:
    """`R,G,B`, or one value for the three channels."""
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        values = []
    if len(values) == 1:
        values *= 3
    if len(values) != 3:
        raise argparse.ArgumentTypeError(f"{text!r} is not R,G,B or one number")
    return values[0], values[1], values[2]


def _attribute(text: str) -> str:
    if not text:
        raise argparse.ArgumentTypeError("the attribute name is empty")
    return text


class ReidPlugin(VPipePlugin):
    """Gives detections a Re-ID embedding, a vector that describes how an object
    looks, with an ONNX model (NVIDIA's ReIdentificationNet, OSNet, ...).

    Put it after a detector: the boxes of the classes of --on (default: all) are
    cropped, stretched to the model's input size and run in batches. Each gets
    its embedding, scaled to a length of 1, in its attributes as --attribute
    (`reid` by default): two boxes of one person, in two cameras or a minute
    apart, point the same way. `vpipe-track --reid` uses it to tell people apart.
    A float input gets `(pixel - mean) / std`, with ImageNet's values by default:
    set --mean and --std for models trained with others.
    """

    def __init__(
        self,
        model_path: str,
        on: Sequence[str] | None = None,
        attribute: str = "reid",
        mean: Sequence[float] = MEAN,
        std: Sequence[float] = STD,
        batch: int = 8,
    ) -> None:
        super().__init__()
        if not attribute:
            raise ValueError("the attribute name is empty")
        self.model = ReidModel(model_path, mean, std, batch)
        self.on = None if on is None else set(on)
        self.attribute = attribute
        start = time.monotonic()
        with Context(DEBUG=self._warmup_debug()):  # type: ignore[no-untyped-call]
            self.model.warmup()
        spec = self.model.input
        height, width = spec.size
        dtype = "float" if self.model.normalize else "uint8"
        self._log(
            f"{model_path}: {height}x{width} {spec.layout} {dtype} input, "
            f"embeddings of {self.model.dims} values, batches of "
            f"{', '.join(map(str, self.model.batch_sizes))}, on {Device.DEFAULT}, "
            f"ready in {time.monotonic() - start:.1f}s"
        )

    @staticmethod
    def _warmup_debug() -> int:
        """Tinygrad's DEBUG level for the warm-up: its progress, on a terminal only
        (see vpipe-detect)."""
        return max(DEBUG.value, 1) if sys.stderr.isatty() else DEBUG.value

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--onnx",
            required=True,
            type=model_arg,
            help="Re-ID model (.onnx): a path, or a file name in " f"{models_dir()}",
        )
        parser.add_argument(
            "--on",
            type=lambda s: [c.strip() for c in s.split(",") if c.strip()],
            help="comma-separated classes of the detections to describe "
            "(default: all)",
        )
        parser.add_argument(
            "--attribute",
            type=_attribute,
            default="reid",
            help="the attribute that receives the embedding (default: %(default)s)",
        )
        parser.add_argument(
            "--mean",
            type=_per_channel,
            default=MEAN,
            help="R,G,B (or one value) subtracted from the pixels, in [0, 255], of "
            "a float input (default: ImageNet's, %s)" % ",".join(map(str, MEAN)),
        )
        parser.add_argument(
            "--std",
            type=_per_channel,
            default=STD,
            help="R,G,B (or one value) the pixels of a float input are then divided "
            "by (default: ImageNet's, %s)" % ",".join(map(str, STD)),
        )
        parser.add_argument(
            "--batch",
            type=_positive,
            default=8,
            help="most crops run at once, for a model without a fixed batch size: "
            "batches of 1, 2, 4, ... up to it are compiled when the plugin starts "
            "(default: %(default)s)",
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ReidPlugin":
        return cls(args.onnx, args.on, args.attribute, args.mean, args.std, args.batch)

    def process_frame(self, frame: Frame, meta: Meta) -> Meta:
        raw = meta.get("detections", [])
        if not isinstance(raw, list):
            raise ProtocolError("detections is not a list")
        detections = [check_detection(d) for d in raw]
        targets = [d for d in detections if self.on is None or d["class"] in self.on]
        if not targets:
            return meta
        embeddings = self.model.embed(frame, [d["bbox"] for d in targets])
        for detection, embedding in zip(targets, embeddings):
            attributes = detection.setdefault("attributes", {})
            attributes[self.attribute] = [round(float(v), DECIMALS) for v in embedding]
        return meta
