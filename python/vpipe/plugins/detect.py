"""vpipe-detect: object detection with a YOLO ONNX model, run by Tinygrad.

Each frame is copied once to the device as uint8, then letterboxed, run through the
model and reduced to one candidate per anchor there, in a single JIT-compiled
function. Only those candidates (a few hundred KB) come back to the host, for the
confidence threshold and the NMS.
"""

import argparse
import ast
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from tinygrad.device import Device
from tinygrad.engine.jit import TinyJit
from tinygrad.nn.onnx import OnnxPBParser, OnnxRunner
from tinygrad.tensor import Tensor

from ..plugin import Frame, Meta, VPipePlugin
from ..tensor_bridge import Letterbox, frame_tensor, letterbox

# The input size of models whose ONNX file doesn't fix it
DEFAULT_IMGSZ = 640
# Candidates kept for the NMS, by score (as Ultralytics does)
MAX_NMS = 30000

Candidates = npt.NDArray[np.float32]  # (N, 6): x1, y1, x2, y2, score, class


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


def nms(
    boxes: npt.NDArray[np.float32], scores: npt.NDArray[np.float32], iou: float
) -> npt.NDArray[np.intp]:
    """Indices of the boxes greedy NMS keeps, by decreasing score."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(best)
        width = (np.minimum(x2[best], x2[rest]) - np.maximum(x1[best], x1[rest])).clip(
            0
        )
        height = (np.minimum(y2[best], y2[rest]) - np.maximum(y1[best], y1[rest])).clip(
            0
        )
        inter = width * height
        overlap = inter / np.maximum(areas[best] + areas[rest] - inter, 1e-9)
        order = rest[overlap <= iou]
    return np.array(keep, dtype=np.intp)


class YoloModel:
    """A YOLOv8 / YOLO11 detector exported to ONNX by Ultralytics (without NMS).

    Its output is (1, 4 + classes, anchors): a box (cx, cy, w, h) in input pixels,
    then one score per class, for each anchor.
    """

    def __init__(self, model_path: str, imgsz: int | None = None) -> None:
        self.runner = OnnxRunner(model_path)
        if len(self.runner.graph_inputs) != 1:
            raise ValueError(
                f"{model_path}: expected one input, found "
                f"{list(self.runner.graph_inputs)}"
            )
        ((self.input_name, spec),) = self.runner.graph_inputs.items()
        self.input_dtype = spec.dtype
        self.size = self._input_size(model_path, spec.shape, imgsz)
        self.output_name = self.runner.graph_outputs[0]
        self.names = class_names(read_metadata(model_path))
        # One compiled function per frame shape: TinyJit replays fixed shapes only
        self._jits: dict[tuple[int, ...], Callable[[Tensor], Tensor]] = {}

    @staticmethod
    def _input_size(
        model_path: str, shape: tuple[str | int, ...], imgsz: int | None
    ) -> tuple[int, int]:
        if len(shape) != 4 or shape[1] != 3:
            raise ValueError(
                f"{model_path}: expected a (batch, 3, height, width) input, "
                f"found {shape}"
            )
        height, width = shape[2], shape[3]
        if isinstance(height, int) and isinstance(width, int):
            if imgsz is not None and (imgsz, imgsz) != (height, width):
                raise ValueError(
                    f"{model_path} takes {height}x{width} images, not {imgsz}: "
                    "--imgsz only applies to models with a dynamic input size"
                )
            return height, width
        size = imgsz or DEFAULT_IMGSZ
        return (
            height if isinstance(height, int) else size,
            width if isinstance(width, int) else size,
        )

    def warmup(self) -> None:
        """Compiles the model on a gray image of the input size.

        The first frames through a model take seconds, while Tinygrad schedules and
        compiles its kernels and TinyJit captures them (twice). Doing it before
        reading stdin keeps those seconds out of the pipeline: later frames of
        another size only add their resize, about 2 s in all.
        """
        gray = Tensor(np.full((*self.size, 3), 114, dtype=np.uint8)).realize()
        for _ in range(2):
            self.candidates(gray)

    def class_name(self, class_id: int) -> str:
        return self.names.get(class_id, str(class_id))

    def _candidates(self, image: Tensor) -> Tensor:
        """(anchors, 6) rows of x1, y1, x2, y2, best score, its class, on the device."""
        batch, _ = letterbox(image, self.size)
        outputs = self.runner({self.input_name: batch.cast(self.input_dtype)})
        output: Tensor = outputs[self.output_name]
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] <= 4:
            raise ValueError(
                f"expected a (1, 4 + classes, anchors) output (YOLOv8 / YOLO11 "
                f"without NMS), found {output.shape}"
            )
        pred = output[0].float().transpose()  # (anchors, 4 + classes)
        center, half = pred[:, 0:2], pred[:, 2:4] / 2
        scores = pred[:, 4:]
        rows: Tensor = Tensor.cat(
            center - half,
            center + half,
            scores.max(axis=1, keepdim=True),
            scores.argmax(axis=1, keepdim=True).float(),
            dim=1,
        )
        return rows.realize()

    def candidates(self, image: Tensor) -> tuple[Candidates, Letterbox]:
        """Runs the model on an (H, W, 3) uint8 image (see `frame_tensor`).

        Returns one candidate per anchor, in model-input pixels, and the letterbox
        that maps them back to the image.
        """
        shape = tuple(int(n) for n in image.shape)
        if shape not in self._jits:
            self._jits[shape] = TinyJit(self._candidates)
        rows: Candidates = self._jits[shape](image).numpy()
        return rows, Letterbox.fit((shape[0], shape[1]), self.size)

    def detect(
        self,
        image: Tensor,
        conf: float = 0.25,
        iou: float = 0.7,
        classes: set[int] | None = None,
        max_det: int = 300,
    ) -> Candidates:
        """The detections in an image: (N, 6) rows in image pixels, best first."""
        rows, box = self.candidates(image)
        keep = rows[:, 4] >= conf
        if classes is not None:
            keep &= np.isin(rows[:, 5].astype(np.int64), list(classes))
        rows = rows[keep]
        if len(rows) > MAX_NMS:
            rows = rows[np.argsort(-rows[:, 4], kind="stable")[:MAX_NMS]]
        # Shifting each class to its own area makes the NMS per class
        offsets = rows[:, 5:6] * (max(self.size) + 1)
        kept = nms(rows[:, :4] + offsets, rows[:, 4], iou)[:max_det]
        rows = rows[kept]
        rows[:, :4] = box.to_frame(rows[:, :4])
        return rows


class DetectPlugin(VPipePlugin):
    """Detects objects with a YOLOv8 / YOLO11 ONNX model (Ultralytics export).

    Adds one entry per object to `detections`, with its class, score and bbox in
    pixels of the frame. The frame is resized on the device (DEV=CUDA, METAL,
    CPU, ...) to the model's input size, keeping its aspect ratio.
    """

    def __init__(
        self,
        model_path: str,
        conf: float = 0.25,
        iou: float = 0.7,
        classes: Sequence[str] | None = None,
        max_det: int = 300,
        imgsz: int | None = None,
    ) -> None:
        super().__init__()
        self.model = YoloModel(model_path, imgsz)
        self.conf, self.iou, self.max_det = conf, iou, max_det
        self.classes = None if classes is None else self._class_ids(classes)
        start = time.monotonic()
        self.model.warmup()
        height, width = self.model.size
        self._log(
            f"{model_path}: {height}x{width} input, {len(self.model.names)} class "
            f"names, on {Device.DEFAULT}, ready in {time.monotonic() - start:.1f}s"
        )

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
        parser.add_argument("--onnx", required=True, help="YOLO model (.onnx)")
        parser.add_argument(
            "--conf",
            type=float,
            default=0.25,
            help="minimum score of a detection (default: %(default)s)",
        )
        parser.add_argument(
            "--iou",
            type=float,
            default=0.7,
            help="overlap above which NMS removes the weaker of two boxes of the "
            "same class (default: %(default)s)",
        )
        parser.add_argument(
            "--classes",
            type=lambda s: [c.strip() for c in s.split(",") if c.strip()],
            help="comma-separated classes to keep, by name or number " "(default: all)",
        )
        parser.add_argument(
            "--max-det",
            type=int,
            default=300,
            help="maximum detections per frame (default: %(default)s)",
        )
        parser.add_argument(
            "--imgsz",
            type=int,
            help="input size of a model whose ONNX file doesn't fix it "
            f"(default: {DEFAULT_IMGSZ})",
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "DetectPlugin":
        return cls(
            args.onnx, args.conf, args.iou, args.classes, args.max_det, args.imgsz
        )

    def process_frame(self, frame: Frame, meta: Meta) -> Meta:
        rows = self.model.detect(
            frame_tensor(frame), self.conf, self.iou, self.classes, self.max_det
        )
        detections: list[Any] = meta.setdefault("detections", [])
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
