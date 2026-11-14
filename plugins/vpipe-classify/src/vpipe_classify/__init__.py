"""vpipe-classify: gives detections a label, such as a vehicle's kind, with an ONNX
image classifier run by Tinygrad.

The boxes come from a detector, or from fixed regions of the frame (--roi), which
are added as detections. They are cropped on the host and stretched to the model's input size
(`crop_batch`): only the crops are copied to the device, where they are normalized
and read in batches of a fixed size, compiled with TinyJit. The model outputs one
score per class for each crop: the best class becomes an attribute of the
detection.
"""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from tinygrad.device import Device
from tinygrad.dtype import dtypes
from tinygrad.engine.jit import TinyJit
from tinygrad.helpers import DEBUG, Context
from tinygrad.nn.onnx import OnnxRunner
from tinygrad.tensor import Tensor

from vpipe import (
    Detection,
    Frame,
    Meta,
    ProtocolError,
    VPipePlugin,
    check_detection,
    class_names,
    model_arg,
    models_dir,
)
from vpipe.tensor_bridge import InputSpec, batch_sizes, crop_batch

# A float input's pixels by default: in [0, 1], as Ultralytics' classifiers take them
MEAN = (0.0, 0.0, 0.0)
STD = (255.0, 255.0, 255.0)


def probabilities(scores: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """`scores` (N, C) as probabilities over the C classes of each row.

    Most models end with a softmax: their scores are returned as they are. Others
    output logits, whose rows don't sum to 1: they go through a softmax here.
    """
    if np.allclose(scores.sum(axis=-1), 1, atol=1e-3) and (scores >= 0).all():
        return scores
    shifted = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs = shifted / shifted.sum(axis=-1, keepdims=True)
    return probs.astype(np.float32)


class ClassifierModel:
    """An image classifier in ONNX: Ultralytics' YOLO26-cls, MobileNet, ResNet, ...

    It takes a batch of RGB images of a fixed size, (N, H, W, 3) or (N, 3, H, W):
    uint8 when the model normalizes them itself, float otherwise, given
    `(pixel - mean) / std` per channel, pixels being in [0, 255]. Its first output
    of rank 2, (N, C), holds the score of each of its C classes. Class names come
    from the `labels` file, or from the model's file (Ultralytics), or are numbers.
    """

    def __init__(
        self,
        model_path: str,
        labels: str | None = None,
        mean: Sequence[float] = MEAN,
        std: Sequence[float] = STD,
        batch: int = 4,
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
        if self.input.dtype == dtypes.uint8 and (
            tuple(mean) != MEAN or tuple(std) != STD
        ):
            raise ValueError(
                f"{model_path}: the model takes uint8 pixels and normalizes them "
                "itself: --mean and --std apply to float inputs only"
            )
        self.mean = tuple(float(m) for m in mean)
        self.std = tuple(float(s) for s in std)
        self.names = class_names(model_path, labels)
        self.names_from = labels or "the model"
        # TinyJit replays fixed shapes only, and Tinygrad's ONNX runner keeps the
        # batch size of its first call: one runner per batch size (see vpipe-ocr)
        sizes = batch_sizes(self.input.batch, batch)
        self.batch = sizes[-1]
        self.batch_sizes = sizes
        self._runners = {
            size: probe if size == sizes[0] else OnnxRunner(model_path)
            for size in sizes
        }
        self._jits = {size: TinyJit(self._scorer(size)) for size in sizes}
        self.output_name: str | None = None
        self.classes = 0  # C, known once the model has run

    def _scorer(self, size: int) -> Callable[[Tensor], Tensor]:
        """The function that TinyJit compiles for a batch of `size` crops."""
        runner = self._runners[size]

        def scores(crops: Tensor) -> Tensor:
            """(size, H, W, 3) uint8 crops on the host -> (size, C) float scores on
            the device."""
            # The crops are copied to the device here, where TinyJit replays the copy
            images = crops.to(Device.DEFAULT)
            if self.input.dtype != dtypes.uint8:
                mean = Tensor(self.mean, device=images.device)
                std = Tensor(self.std, device=images.device)
                images = ((images.float() - mean) / std).cast(self.input.dtype)
            if self.input.layout == "NCHW":
                images = images.permute(0, 3, 1, 2)
            outputs = runner({self.input_name: images})
            result: Tensor = self._output(outputs).float().realize()
            return result

        return scores

    def _output(self, outputs: dict[str, Tensor]) -> Tensor:
        """The first output of rank 2, (N, C), checked against the class names."""
        if self.output_name is None:
            ranked = [name for name, out in outputs.items() if out.ndim == 2]
            if not ranked:
                shapes = {name: tuple(out.shape) for name, out in outputs.items()}
                raise ValueError(
                    f"{self.model_path}: expected an (N, classes) output, found "
                    f"{shapes}"
                )
            self.output_name = ranked[0]
        output = outputs[self.output_name]
        classes = int(output.shape[1])
        if self.names and classes != len(self.names):
            raise ValueError(
                f"{self.model_path}: the model scores {classes} classes, but "
                f"{self.names_from} names {len(self.names)}"
            )
        self.classes = classes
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

    def class_name(self, class_id: int) -> str:
        return self.names.get(class_id, str(class_id))

    def classify(
        self, frame: Frame, boxes: Sequence[Sequence[float]]
    ) -> list[tuple[str, float]]:
        """The best class of each box of the frame, with its probability."""
        rows = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        results: list[tuple[str, float]] = []
        for start in range(0, len(rows), self.batch):
            chunk = rows[start : start + self.batch]
            size = min(s for s in self._jits if s >= len(chunk))
            probs = probabilities(self._scores(frame, chunk, size))
            for row in probs:
                best = int(row.argmax())
                results.append((self.class_name(best), float(row[best])))
        return results


@dataclass(frozen=True)
class Region:
    """A fixed part of the frame to classify, as a detection of class `cls`: its
    corners relative to the frame's width and height, in [0, 1]."""

    x1: float
    y1: float
    x2: float
    y2: float
    cls: str

    @classmethod
    def parse(cls, text: str) -> "Region":
        """`x1,y1,x2,y2:CLASS`, like vpipe-view's --draw points, or ValueError. The
        class may contain spaces and commas, but not `:`."""
        corners, sep, name = text.partition(":")
        if not sep or not name.strip():
            raise ValueError(f"{text!r}: expected x1,y1,x2,y2:CLASS")
        if ":" in name:
            raise ValueError(f"{text!r}: a class can't contain ':'")
        try:
            x1, y1, x2, y2 = (float(v) for v in corners.split(","))
        except ValueError:
            raise ValueError(f"{text!r}: expected 4 numbers before the class") from None
        if not all(0 <= v <= 1 for v in (x1, y1, x2, y2)):
            raise ValueError(f"{text!r}: corners are relative to the frame, in [0, 1]")
        if not (x1 < x2 and y1 < y2):
            raise ValueError(f"{text!r}: expected x1 < x2 and y1 < y2")
        return cls(x1, y1, x2, y2, name.strip())

    def detection(self, frame_size: tuple[int, int], index: int) -> Detection:
        """The region as a detection of a frame of `frame_size` = (height, width),
        with the id `det_<index>`."""
        height, width = frame_size
        bbox = [self.x1 * width, self.y1 * height, self.x2 * width, self.y2 * height]
        return {
            "id": f"det_{index}",
            "class": self.cls,
            "score": 1.0,
            "bbox": [round(v, 1) for v in bbox],
        }


def _region(text: str) -> Region:
    try:
        return Region.parse(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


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


class ClassifyPlugin(VPipePlugin):
    """Gives detections a label, such as a vehicle's kind, with an ONNX image
    classifier (yolo26n-cls, ...).

    Put it after a detector, or give it fixed regions of the frame with --roi,
    for a camera that doesn't move: each one is added as a detection on every
    frame. The regions and the boxes of the classes of --on (default: all boxes,
    when there are no regions) are cropped, stretched to the model's input size and classified, in batches: the
    best class goes to the detection's attributes as --attribute (`label` by
    default), with its probability as `<attribute>_score`. Class names come from
    the model's file (Ultralytics) or from --labels. A float input gets
    `(pixel - mean) / std`, in [0, 1] by default: set --mean and --std for models
    trained with other values (ImageNet's, for instance).
    """

    def __init__(
        self,
        model_path: str,
        labels: str | None = None,
        on: Sequence[str] | None = None,
        attribute: str = "label",
        mean: Sequence[float] = MEAN,
        std: Sequence[float] = STD,
        batch: int = 4,
        regions: Sequence[Region] = (),
    ) -> None:
        super().__init__()
        if not attribute:
            raise ValueError("the attribute name is empty")
        self.model = ClassifierModel(model_path, labels, mean, std, batch)
        self.on = None if on is None else set(on)
        self.attribute = attribute
        self.regions = list(regions)
        start = time.monotonic()
        with Context(DEBUG=self._warmup_debug()):  # type: ignore[no-untyped-call]
            self.model.warmup()
        spec = self.model.input
        height, width = spec.size
        dtype = "uint8" if spec.dtype == dtypes.uint8 else "float"
        self._log(
            f"{model_path}: {height}x{width} {spec.layout} {dtype} input, "
            f"{self.model.classes} classes, {len(self.model.names)} class names, "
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
            help="image classification model (.onnx): a path, or a file name in "
            f"{models_dir()}",
        )
        parser.add_argument(
            "--labels",
            type=model_arg,
            help="class names, one per line, for a model that has none in its file "
            "(or other ones): a path, or a file name in the models folder",
        )
        parser.add_argument(
            "--on",
            type=lambda s: [c.strip() for c in s.split(",") if c.strip()],
            help="comma-separated classes of the detections to classify "
            "(default: all)",
        )
        parser.add_argument(
            "--roi",
            type=_region,
            action="append",
            default=[],
            metavar="X1,Y1,X2,Y2:CLASS",
            help="a fixed region of the frame to classify, added as a detection of "
            "CLASS on every frame: its corners relative to the frame, in [0, 1] "
            "(repeatable)",
        )
        parser.add_argument(
            "--attribute",
            type=_attribute,
            default="label",
            help="the attribute that receives the best class, next to "
            "<attribute>_score, its probability (default: %(default)s)",
        )
        parser.add_argument(
            "--mean",
            type=_per_channel,
            default=MEAN,
            help="R,G,B (or one value) subtracted from the pixels, in [0, 255], of "
            "a float input (default: 0)",
        )
        parser.add_argument(
            "--std",
            type=_per_channel,
            default=STD,
            help="R,G,B (or one value) the pixels of a float input are then divided "
            "by (default: 255)",
        )
        parser.add_argument(
            "--batch",
            type=_positive,
            default=4,
            help="most crops classified at once, for a model without a fixed batch "
            "size: batches of 1, 2, 4, ... up to it are compiled when the plugin "
            "starts (default: %(default)s)",
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ClassifyPlugin":
        return cls(
            args.onnx,
            args.labels,
            args.on,
            args.attribute,
            args.mean,
            args.std,
            args.batch,
            args.roi,
        )

    def process_frame(self, frame: Frame, meta: Meta) -> Meta:
        if self.regions:  # they are added to the line's detections
            raw = meta.setdefault("detections", [])
        else:
            raw = meta.get("detections", [])
        if not isinstance(raw, list):
            raise ProtocolError("detections is not a list")
        detections = [check_detection(d) for d in raw]
        if self.on is not None:
            targets = [d for d in detections if d["class"] in self.on]
        else:  # all the boxes, unless the plugin was given regions only
            targets = [] if self.regions else detections
        frame_size = (int(frame.shape[0]), int(frame.shape[1]))
        for region in self.regions:
            detection = region.detection(frame_size, len(raw))
            raw.append(detection)
            targets.append(detection)
        if not targets:
            return meta
        results = self.model.classify(frame, [d["bbox"] for d in targets])
        for detection, (label, score) in zip(targets, results):
            attributes = detection.setdefault("attributes", {})
            attributes[self.attribute] = label
            attributes[f"{self.attribute}_score"] = round(score, 4)
        return meta
