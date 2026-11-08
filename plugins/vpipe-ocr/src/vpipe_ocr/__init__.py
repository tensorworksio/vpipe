"""vpipe-ocr: reads the text inside detections, such as license plates, with an
ONNX text recognition model run by Tinygrad.

The boxes of the chosen classes are cropped on the host and stretched to the
model's input size (`crop_batch`): only the crops are copied to the device, where
the model reads them in batches of a fixed size, compiled with TinyJit. The model
outputs, for each crop, the probabilities of each character of the alphabet at
each position, which are decoded on the host.
"""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from tinygrad.device import Device
from tinygrad.dtype import DType, dtypes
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
from vpipe.tensor_bridge import crop_batch

from .decode import decode, probabilities

# BT.601 luma, as OpenCV's RGB to gray conversion, for models that read gray images
GRAY = (0.299, 0.587, 0.114)


@dataclass(frozen=True)
class InputSpec:
    """What a model's image input looks like."""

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


class OcrModel:
    """A text recognition model in ONNX: fast-plate-ocr's plate models, or CTC
    models (CRNN, PaddleOCR, ...) whose input is in [0, 1].

    It takes a batch of images of a fixed size, (N, H, W, C) or (N, C, H, W), with
    C = 3 (RGB) or 1 (gray): uint8 when the model normalizes them itself, float in
    [0, 1] otherwise. Its first output of rank 3, (N, T, C), holds the scores of
    the C characters of the alphabet at each of T positions. Other outputs (a
    plate's region, ...) are ignored.
    """

    def __init__(self, model_path: str, alphabet: str, batch: int = 4) -> None:
        self.model_path = model_path
        self.alphabet = alphabet
        probe = OnnxRunner(model_path)
        if len(probe.graph_inputs) != 1:
            raise ValueError(
                f"{model_path}: expected one input, found {list(probe.graph_inputs)}"
            )
        ((self.input_name, spec),) = probe.graph_inputs.items()
        self.input = InputSpec.read(model_path, spec.shape, spec.dtype)
        # TinyJit replays fixed shapes only, and Tinygrad's ONNX runner keeps the
        # batch size of its first call: one runner per batch size. A frame's crops
        # go to the smallest batch they fit in, so that one plate doesn't pay for 4
        if self.input.batch is not None:
            sizes = [self.input.batch]
        else:
            sizes = [1 << i for i in range(batch.bit_length()) if 1 << i <= batch]
            if sizes[-1] != batch:
                sizes.append(batch)
        self.batch = sizes[-1]
        self.batch_sizes = sizes
        self._runners = {
            size: probe if size == sizes[0] else OnnxRunner(model_path)
            for size in sizes
        }
        self._jits = {size: TinyJit(self._scorer(size)) for size in sizes}
        self.output_name: str | None = None
        self.positions = 0  # T, known once the model has run

    def _scorer(self, size: int) -> Callable[[Tensor], Tensor]:
        """The function that TinyJit compiles for a batch of `size` crops."""
        runner = self._runners[size]

        def scores(crops: Tensor) -> Tensor:
            """(size, H, W, 3) uint8 crops on the host -> (size, T, C) float scores
            on the device."""
            # The crops are copied to the device here, where TinyJit replays the copy
            images = crops.to(Device.DEFAULT)
            if self.input.channels == 1:
                weights = Tensor(GRAY, device=images.device).reshape(3, 1)
                images = (images.float() @ weights).round()
            if self.input.layout == "NCHW":
                images = images.permute(0, 3, 1, 2)
            if self.input.dtype == dtypes.uint8:
                images = images.cast(dtypes.uint8)
            else:
                images = (images.float() / 255).cast(self.input.dtype)
            outputs = runner({self.input_name: images})
            output = self._output(outputs)
            result: Tensor = output.float().realize()
            return result

        return scores

    def _output(self, outputs: dict[str, Tensor]) -> Tensor:
        """The first output of rank 3, (N, T, C), checked against the alphabet."""
        if self.output_name is None:
            ranked = [name for name, out in outputs.items() if out.ndim == 3]
            if not ranked:
                shapes = {name: tuple(out.shape) for name, out in outputs.items()}
                raise ValueError(
                    f"{self.model_path}: expected an (N, positions, characters) "
                    f"output, found {shapes}"
                )
            self.output_name = ranked[0]
        output = outputs[self.output_name]
        _, positions, characters = (int(n) for n in output.shape)
        if characters != len(self.alphabet):
            raise ValueError(
                f"{self.model_path}: the model scores {characters} characters per "
                f"position, but --alphabet has {len(self.alphabet)}"
            )
        self.positions = positions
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
                self._scores(black, np.zeros((size, 4)), size)

    def _scores(
        self, frame: Frame, boxes: npt.NDArray[np.float64], size: int
    ) -> npt.NDArray[np.float32]:
        crops = crop_batch(frame, boxes, self.input.size, batch=size)
        scores: npt.NDArray[np.float32] = self._jits[size](crops).numpy()
        return scores[: len(boxes)]

    def read(
        self,
        frame: Frame,
        boxes: Sequence[Sequence[float]],
        pad: str = "",
        ctc: bool = False,
    ) -> list[tuple[str, float]]:
        """The text inside each box of the frame, with its score (see `decode`)."""
        rows = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        texts: list[tuple[str, float]] = []
        for start in range(0, len(rows), self.batch):
            chunk = rows[start : start + self.batch]
            size = min(s for s in self._jits if s >= len(chunk))
            probs = probabilities(self._scores(frame, chunk, size))
            texts += decode(probs, self.alphabet, pad, ctc)
        return texts


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


class OcrPlugin(VPipePlugin):
    """Reads the text inside detections, such as license plates, with an ONNX model.

    Put it after a detector (and a tracker). The boxes of --classes are cropped,
    stretched to the model's input size and read, in batches: the text goes to the
    detection's attributes as `text`, with its confidence as `text_score`. The
    model outputs the probabilities of each character of --alphabet at each
    position: fast-plate-ocr's plate models, with --pad _, or CTC models with --ctc.
    """

    def __init__(
        self,
        model_path: str,
        alphabet: str,
        classes: Sequence[str] | None = None,
        pad: str = "_",
        ctc: bool = False,
        min_width: float = 0.0,
        batch: int = 4,
    ) -> None:
        super().__init__()
        if len(pad) > 1 or (pad and pad not in alphabet):
            raise ValueError(f"--pad {pad!r} is not a character of --alphabet")
        self.model = OcrModel(model_path, alphabet, batch)
        self.classes = None if classes is None else set(classes)
        self.pad = pad
        self.ctc = ctc
        self.min_width = min_width
        start = time.monotonic()
        with Context(DEBUG=self._warmup_debug()):  # type: ignore[no-untyped-call]
            self.model.warmup()
        spec = self.model.input
        height, width = spec.size
        dtype = "uint8" if spec.dtype == dtypes.uint8 else "float"
        self._log(
            f"{model_path}: {height}x{width} {spec.layout} {dtype} input, "
            f"{self.model.positions} positions of {len(alphabet)} characters, "
            f"batches of {', '.join(map(str, self.model.batch_sizes))}, on "
            f"{Device.DEFAULT}, ready in {time.monotonic() - start:.1f}s"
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
            help="text recognition model (.onnx): a path, or a file name in "
            f"{models_dir()}",
        )
        parser.add_argument(
            "--alphabet",
            required=True,
            help="the characters the model scores, in its order, pad or blank "
            "included (fast-plate-ocr: 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_)",
        )
        parser.add_argument(
            "--classes",
            type=lambda s: [c.strip() for c in s.split(",") if c.strip()],
            help="comma-separated classes of the detections to read (default: all)",
        )
        parser.add_argument(
            "--pad",
            default="_",
            help="the character to drop: the padding of fixed-slot models, or the "
            "blank of CTC models; '' for none (default: %(default)s)",
        )
        parser.add_argument(
            "--ctc",
            action="store_true",
            help="a CTC model: a character repeated on the next positions is read "
            "once",
        )
        parser.add_argument(
            "--min-width",
            type=float,
            default=0.0,
            help="skip the boxes narrower than this, in frame pixels: too small to "
            "read (default: %(default)s)",
        )
        parser.add_argument(
            "--batch",
            type=_positive,
            default=4,
            help="most crops read at once: batches of 1, 2, 4, ... up to it are "
            "compiled when the plugin starts (default: %(default)s)",
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "OcrPlugin":
        return cls(
            args.onnx,
            args.alphabet,
            args.classes,
            args.pad,
            args.ctc,
            args.min_width,
            args.batch,
        )

    def process_frame(self, frame: Frame, meta: Meta) -> Meta:
        raw = meta.get("detections", [])
        if not isinstance(raw, list):
            raise ProtocolError("detections is not a list")
        targets = [
            detection
            for detection in map(check_detection, raw)
            if (self.classes is None or detection["class"] in self.classes)
            and detection["bbox"][2] - detection["bbox"][0] >= self.min_width
        ]
        if not targets:
            return meta
        texts = self.model.read(frame, [d["bbox"] for d in targets], self.pad, self.ctc)
        for detection, (text, score) in zip(targets, texts):
            if text:
                attributes = detection.setdefault("attributes", {})
                attributes["text"] = text
                attributes["text_score"] = round(score, 4)
        return meta
