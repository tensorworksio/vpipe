"""vpipe-detect: object detection with an ONNX model, run by Tinygrad.

Two kinds of model work, told apart by the shape of their output:

- an end-to-end model, like YOLO26 exported with `nms=False`, outputs its final
  detections: (1, N, 6) rows of x1, y1, x2, y2, score, class. Nothing is left to run.
- a raw YOLO head, like YOLOv8 or YOLO11 exported by Ultralytics, outputs
  (1, 4 + classes, anchors): a box and one score per class for every anchor. The
  best anchors are picked on the device, and NMS runs on the host.

Each frame is copied once to the device as uint8, then letterboxed to the model's
input and run through the model, in two JIT-compiled functions. Only the rows (a
few KB) come back to the host, to be filtered and mapped to frame pixels.
"""

import argparse
import ast
import sys
import time
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt
from tinygrad.device import Device
from tinygrad.engine.jit import TinyJit
from tinygrad.helpers import DEBUG, Context
from tinygrad.nn.onnx import OnnxPBParser, OnnxRunner
from tinygrad.tensor import Tensor

from vpipe import Detection, Frame, Meta, VPipePlugin, model_arg, models_dir
from vpipe.tensor_bridge import Letterbox, frame_tensor, letterbox

from .nms import nms

Detections = npt.NDArray[np.float32]  # (N, 6): x1, y1, x2, y2, score, class
# What the model outputs: its final detections, or a raw YOLO head that needs NMS
Head = Literal["end-to-end", "raw"]


def read_metadata(model_path: str) -> dict[str, str]:
    """The `metadata_props` of an ONNX file, where Ultralytics stores class names."""
    # Tinygrad's parser skips this field (ModelProto.metadata_props = 14): read it
    # with its protobuf reader, skipping everything else
    parser = OnnxPBParser(model_path, load_external_data=False)
    props: dict[str, str] = {}
    for field, wire_type in parser._parse_message(parser.reader.len):
        if field != 14:
            parser.reader.skip_field(wire_type)
            continue
        entry: dict[int, str] = {}
        for key, entry_wire_type in parser._parse_message(parser._decode_end_pos()):
            if key in (1, 2):  # StringStringEntryProto: key, value
                entry[key] = parser.reader.read_string()
            else:
                parser.reader.skip_field(entry_wire_type)
        props[entry.get(1, "")] = entry.get(2, "")
    return props


def class_names(metadata: dict[str, str]) -> dict[int, str]:
    """Class names from Ultralytics metadata (`{0: 'person', ...}`), or {}."""
    try:
        names = ast.literal_eval(metadata.get("names", "{}"))
    except (ValueError, SyntaxError):
        return {}
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict):
        return {}
    return {int(k): str(v) for k, v in names.items()}


def _fraction(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")
    return value


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


class DetectionModel:
    """A YOLO detector in ONNX, such as YOLO26 or YOLO11 exported by Ultralytics.

    It takes one (1, 3, height, width) RGB batch in [0, 1], letterboxed. Its output
    is either its final detections, (1, N, 6): x1, y1, x2, y2 in input pixels, score,
    class (end-to-end), or a raw head, (1, 4 + classes, anchors): cx, cy, w, h in
    input pixels, then the score of each class (in [0, 1]) for every anchor. Of a
    raw head, the `max_candidates` best anchors come back from the device, as rows
    like an end-to-end model's, and `detect` runs NMS on them.
    """

    def __init__(self, model_path: str, max_candidates: int = 1000) -> None:
        self.runner = OnnxRunner(model_path)
        if len(self.runner.graph_inputs) != 1:
            raise ValueError(
                f"{model_path}: expected one input, found "
                f"{list(self.runner.graph_inputs)}"
            )
        ((self.input_name, spec),) = self.runner.graph_inputs.items()
        self.input_dtype = spec.dtype
        self.size = self._input_size(model_path, spec.shape)
        self.output_name = self.runner.graph_outputs[0]
        self.names = class_names(read_metadata(model_path))
        self.max_candidates = max_candidates
        # Known once the model has run (see warmup): its output's kind and shape
        self.head: Head | None = None
        self.output_shape: tuple[int, ...] = ()
        # TinyJit replays fixed shapes only. The model always sees the input size,
        # so it is compiled once. Only the cheap letterbox is compiled per frame
        # shape: a camera of a new size doesn't recompile the model.
        self._infer = TinyJit(self._detections)
        self._letterboxes: dict[tuple[int, ...], Callable[[Tensor], Tensor]] = {}

    @staticmethod
    def _input_size(model_path: str, shape: tuple[str | int, ...]) -> tuple[int, int]:
        if len(shape) != 4 or shape[1] != 3:
            raise ValueError(
                f"{model_path}: expected a (batch, 3, height, width) input, "
                f"found {shape}"
            )
        height, width = shape[2], shape[3]
        if not (isinstance(height, int) and isinstance(width, int)):
            raise ValueError(
                f"{model_path}: the input size isn't fixed ({shape}): export the "
                "model with a fixed size (imgsz)"
            )
        return height, width

    def warmup(self) -> None:
        """Compiles the model on a gray image of the input size.

        The first runs of a model take seconds (half a minute for YOLO26), while
        Tinygrad schedules and compiles its kernels and TinyJit captures them, on
        the second run. Doing it before reading stdin keeps that out of the
        pipeline: the first frame of each size then only compiles its letterbox.
        """
        gray = frame_tensor(np.full((*self.size, 3), 114, dtype=np.uint8))
        for _ in range(2):
            self._run(gray)

    def class_name(self, class_id: int) -> str:
        return self.names.get(class_id, str(class_id))

    def _letterbox(self, image: Tensor) -> Tensor:
        # The frame is copied to the device here, where TinyJit replays the copy
        batch, _ = letterbox(image.to(Device.DEFAULT), self.size)
        return batch.cast(self.input_dtype).realize()

    def _head(self, shape: tuple[int, ...]) -> Head:
        """The kind of output of this shape, or ValueError."""
        if len(shape) == 3 and shape[0] == 1:
            _, channels, anchors = shape
            # A raw head has many more anchors than channels (8400 for 84), and
            # one score per class name, when the model has names
            raw_shaped = anchors > channels >= 5
            if raw_shaped and (not self.names or len(self.names) == channels - 4):
                return "raw"
            if anchors == 6:
                return "end-to-end"
            if raw_shaped:
                raise ValueError(
                    f"the output {shape} looks like a raw YOLO head with "
                    f"{channels - 4} class scores, but the model names "
                    f"{len(self.names)} classes"
                )
        raise ValueError(
            f"expected a (1, N, 6) output of final detections (an end-to-end "
            f"model, like YOLO26 exported with nms=False) or a (1, 4 + classes, "
            f"anchors) raw YOLO head (YOLOv8, YOLO11, ...), found {shape}: other "
            f"models need their own plugin"
        )

    def _detections(self, batch: Tensor) -> Tensor:
        """The model's (N, 6) rows for an input batch, on the device: its final
        detections, or the best candidates of a raw head."""
        outputs = self.runner({self.input_name: batch})
        output: Tensor = outputs[self.output_name]
        # The shape is fixed: this only runs while TinyJit captures the kernels
        self.output_shape = tuple(int(n) for n in output.shape)
        self.head = self._head(self.output_shape)
        rows: Tensor = output[0].float()
        if self.head == "raw":
            rows = self._candidates(rows)
        return rows.realize()

    def _candidates(self, head: Tensor) -> Tensor:
        """The `max_candidates` best anchors of a (4 + C, A) raw head, best first,
        as (K, 6) rows of x1, y1, x2, y2, score, class."""
        scores = head[4:]
        best, classes = scores.max(0), scores.argmax(0)
        top, index = best.topk(min(self.max_candidates, int(head.shape[1])))
        boxes = head[:4, index]
        cx, cy, w, h = boxes[0], boxes[1], boxes[2], boxes[3]
        rows: Tensor = Tensor.stack(
            cx - w / 2,
            cy - h / 2,
            cx + w / 2,
            cy + h / 2,
            top,
            classes[index].float(),
            dim=1,
        )
        return rows

    def _run(self, image: Tensor) -> Detections:
        shape = tuple(int(n) for n in image.shape)
        if shape not in self._letterboxes:
            self._letterboxes[shape] = TinyJit(self._letterbox)
        rows: Detections = self._infer(self._letterboxes[shape](image)).numpy()
        return rows

    def detect(
        self,
        image: Tensor,
        conf: float = 0.25,
        classes: set[int] | None = None,
        iou: float = 0.7,
        max_det: int = 300,
    ) -> Detections:
        """Runs the model on an (H, W, 3) uint8 image in host memory, from
        `frame_tensor`.

        Returns at most `max_det` detections scored at least `conf`, of `classes`
        (default: all), as (N, 6) rows in image pixels, in the model's order (best
        first for YOLO). The rows of a raw head go through NMS first: a box that
        overlaps a better one of its class by more than `iou` is dropped.
        """
        rows = self._run(image)
        keep = rows[:, 4] >= conf
        if classes is not None:
            keep &= np.isin(rows[:, 5].astype(np.int64), list(classes))
        rows = rows[keep]
        if self.head == "raw":
            rows = rows[nms(rows, iou)]
        rows = rows[:max_det]
        box = Letterbox.fit((int(image.shape[0]), int(image.shape[1])), self.size)
        rows[:, :4] = box.to_frame(rows[:, :4])
        return rows


class DetectPlugin(VPipePlugin):
    """Detects objects with a YOLO model in ONNX, such as YOLO26 or YOLO11.

    The model outputs either its final detections, (1, N, 6) rows of x1, y1, x2,
    y2, score, class (YOLO26 exported with `yolo export model=yolo26n.pt
    format=onnx nms=False`), or a raw YOLO head, (1, 4 + classes, anchors), on
    which NMS runs (YOLOv8, YOLO11, ...). Put it in the models folder to pass it by
    name. Adds one entry per object to `detections`, with its class, score and bbox
    in pixels of the frame. The frame is resized on the device (DEV=CUDA, METAL,
    CPU, ...) to the model's input size, keeping its aspect ratio.
    """

    def __init__(
        self,
        model_path: str,
        conf: float = 0.25,
        classes: Sequence[str] | None = None,
        iou: float = 0.7,
        max_det: int = 300,
        max_candidates: int = 1000,
    ) -> None:
        super().__init__()
        self.model = DetectionModel(model_path, max_candidates)
        self.conf = conf
        self.iou = iou
        self.max_det = max_det
        self.classes = None if classes is None else self._class_ids(classes)
        start = time.monotonic()
        with Context(DEBUG=self._warmup_debug()):  # type: ignore[no-untyped-call]
            self.model.warmup()
        height, width = self.model.size
        output = "x".join(map(str, self.model.output_shape))
        if self.model.head == "raw":
            kind = "a raw YOLO head, NMS on the host"
        else:
            kind = "final detections"
        self._log(
            f"{model_path}: {height}x{width} input, {output} output ({kind}), "
            f"{len(self.model.names)} class names, on {Device.DEFAULT}, ready in "
            f"{time.monotonic() - start:.1f}s"
        )

    @staticmethod
    def _warmup_debug() -> int:
        """Tinygrad's DEBUG level for the warm-up.

        At DEBUG >= 1, Tinygrad shows its progress while it compiles a model (the
        kernels it schedules, a "compiling" bar), which otherwise looks stuck for
        half a minute. It is turned on for the warm-up only, since it then prints
        on every frame, and only on a terminal, where the bar can redraw itself.
        """
        return max(DEBUG.value, 1) if sys.stderr.isatty() else DEBUG.value

    def _class_ids(self, classes: Sequence[str]) -> set[int]:
        ids = {name: class_id for class_id, name in self.model.names.items()}
        selected = set()
        for name in classes:
            if name in ids:
                selected.add(ids[name])
            elif name.isdigit():
                selected.add(int(name))
            else:
                known = ", ".join(ids) or "none, use class numbers"
                raise ValueError(f"unknown class {name!r} (the model has: {known})")
        return selected

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--onnx",
            required=True,
            type=model_arg,
            help="detection model (.onnx): a path, or a file name in "
            f"{models_dir()}",
        )
        parser.add_argument(
            "--conf",
            type=float,
            default=0.25,
            help="minimum score of a detection (default: %(default)s)",
        )
        parser.add_argument(
            "--classes",
            type=lambda s: [c.strip() for c in s.split(",") if c.strip()],
            help="comma-separated classes to keep, by name or number (default: all)",
        )
        parser.add_argument(
            "--iou",
            type=_fraction,
            default=0.7,
            help="NMS of a raw head: drop a box that overlaps a better one of its "
            "class by more than this intersection over union (default: %(default)s)",
        )
        parser.add_argument(
            "--max-det",
            type=_positive,
            default=300,
            help="most detections per frame (default: %(default)s)",
        )
        parser.add_argument(
            "--max-candidates",
            type=_positive,
            default=1000,
            help="best anchors of a raw head that NMS considers (default: "
            "%(default)s)",
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "DetectPlugin":
        return cls(
            args.onnx,
            args.conf,
            args.classes,
            args.iou,
            args.max_det,
            args.max_candidates,
        )

    def process_frame(self, frame: Frame, meta: Meta) -> Meta:
        rows = self.model.detect(
            frame_tensor(frame), self.conf, self.classes, self.iou, self.max_det
        )
        detections: list[Detection] = meta.setdefault("detections", [])
        for x1, y1, x2, y2, score, class_id in rows.tolist():
            detections.append(
                {
                    "id": f"det_{len(detections)}",
                    "class": self.model.class_name(int(class_id)),
                    "score": round(score, 4),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                }
            )
        return meta
