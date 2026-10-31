"""vpipe-detect: object detection with an end-to-end ONNX model, run by Tinygrad.

The model does its own post-processing: it outputs its final detections, like
YOLO26, with no NMS left to run. Each frame is copied once to the device as uint8,
then letterboxed to the model's input and run through the model, in two
JIT-compiled functions. Only the detections (a few KB) come back to the host, to be
filtered and mapped to frame pixels.
"""

import argparse
import ast
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from tinygrad.device import Device
from tinygrad.engine.jit import TinyJit
from tinygrad.helpers import DEBUG, Context
from tinygrad.nn.onnx import OnnxPBParser, OnnxRunner
from tinygrad.tensor import Tensor

from ..models import model_arg, models_dir
from ..plugin import Frame, Meta, VPipePlugin
from ..protocol import Detection
from ..tensor_bridge import Letterbox, frame_tensor, letterbox

Detections = npt.NDArray[np.float32]  # (N, 6): x1, y1, x2, y2, score, class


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


class DetectionModel:
    """An end-to-end detector in ONNX, such as YOLO26 exported by Ultralytics.

    It takes one (1, 3, height, width) RGB batch in [0, 1], letterboxed, and outputs
    its final detections as (1, N, 6): x1, y1, x2, y2 in input pixels, score, class.
    """

    def __init__(self, model_path: str) -> None:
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
        gray = Tensor(np.full((*self.size, 3), 114, dtype=np.uint8)).realize()
        for _ in range(2):
            self._run(gray)

    def class_name(self, class_id: int) -> str:
        return self.names.get(class_id, str(class_id))

    def _letterbox(self, image: Tensor) -> Tensor:
        batch, _ = letterbox(image, self.size)
        return batch.cast(self.input_dtype).realize()

    def _detections(self, batch: Tensor) -> Tensor:
        """The model's (N, 6) detections for an input batch, on the device."""
        outputs = self.runner({self.input_name: batch})
        output: Tensor = outputs[self.output_name]
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 6:
            raise ValueError(
                f"expected an end-to-end detector, with a (1, N, 6) output of "
                f"x1, y1, x2, y2, score, class (YOLO26 exported with nms=False), "
                f"found {output.shape}: other models need their own plugin"
            )
        rows: Tensor = output[0].float().realize()
        return rows

    def _run(self, image: Tensor) -> Detections:
        shape = tuple(int(n) for n in image.shape)
        if shape not in self._letterboxes:
            self._letterboxes[shape] = TinyJit(self._letterbox)
        rows: Detections = self._infer(self._letterboxes[shape](image)).numpy()
        return rows

    def detect(
        self, image: Tensor, conf: float = 0.25, classes: set[int] | None = None
    ) -> Detections:
        """Runs the model on an (H, W, 3) uint8 image (see `frame_tensor`).

        Returns the detections scored at least `conf`, of `classes` (default: all),
        as (N, 6) rows in image pixels, in the model's order (best first for YOLO).
        """
        rows = self._run(image)
        keep = rows[:, 4] >= conf
        if classes is not None:
            keep &= np.isin(rows[:, 5].astype(np.int64), list(classes))
        rows = rows[keep]
        box = Letterbox.fit((int(image.shape[0]), int(image.shape[1])), self.size)
        rows[:, :4] = box.to_frame(rows[:, :4])
        return rows


class DetectPlugin(VPipePlugin):
    """Detects objects with an end-to-end ONNX model, such as YOLO26.

    The model must output its final detections, (1, N, 6) rows of x1, y1, x2, y2,
    score, class: export YOLO26 with `yolo export model=yolo26n.pt format=onnx
    nms=False`, in the models folder to pass it by name. Adds one entry per object to `detections`, with its class, score
    and bbox in pixels of the frame. The frame is resized on the device (DEV=CUDA,
    METAL, CPU, ...) to the model's input size, keeping its aspect ratio.
    """

    def __init__(
        self,
        model_path: str,
        conf: float = 0.25,
        classes: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        self.model = DetectionModel(model_path)
        self.conf = conf
        self.classes = None if classes is None else self._class_ids(classes)
        start = time.monotonic()
        with Context(DEBUG=self._warmup_debug()):  # type: ignore[no-untyped-call]
            self.model.warmup()
        height, width = self.model.size
        self._log(
            f"{model_path}: {height}x{width} input, {len(self.model.names)} class "
            f"names, on {Device.DEFAULT}, ready in {time.monotonic() - start:.1f}s"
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
            help="end-to-end detection model (.onnx): a path, or a file name in "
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

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "DetectPlugin":
        return cls(args.onnx, args.conf, args.classes)

    def process_frame(self, frame: Frame, meta: Meta) -> Meta:
        rows = self.model.detect(frame_tensor(frame), self.conf, self.classes)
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


if __name__ == "__main__":
    DetectPlugin.main()
