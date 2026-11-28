"""vpipe-detect: object detection with an ONNX model, run by Tinygrad.

Two kinds of model work, told apart by the shape of their output:

- an end-to-end model, like YOLO26 exported with `nms=False`, outputs its final
  detections: (batch, N, 6) rows of x1, y1, x2, y2, score, class. Nothing is left
  to run.
- a raw YOLO head, like YOLOv8 or YOLO11 exported by Ultralytics, outputs
  (batch, 4 + classes, anchors): a box and one score per class for every anchor.
  The best anchors are picked on the device, and NMS runs on the host.

A model exported with a fixed batch runs batches of that size, 1 by default. One
exported with a variable batch runs one frame of each source at once.

Each frame is copied once to the device as uint8, then letterboxed to the model's
input and run through the model, in two JIT-compiled functions. Only the rows (a
few KB) come back to the host, to be filtered and mapped to frame pixels.
"""

import argparse
import ast
import functools
import sys
import time
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt
from tinygrad.device import Device
from tinygrad.engine.jit import TinyJit
from tinygrad.helpers import DEBUG, Context
from tinygrad.nn.onnx import OnnxRunner
from tinygrad.tensor import Tensor

from vpipe import (
    Detection,
    Frame,
    Meta,
    VPipePlugin,
    class_names,
    model_arg,
    models_dir,
    onnx_metadata,
)
from vpipe.tensor_bridge import Letterbox, frame_tensor, letterbox

from .nms import nms

Detections = npt.NDArray[np.float32]  # (N, 6): x1, y1, x2, y2, score, class
# What the model outputs: its final detections, or a raw YOLO head that needs NMS
Head = Literal["end-to-end", "raw"]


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

    It takes a (batch, 3, height, width) RGB batch in [0, 1], letterboxed. Its
    output is either its final detections, (batch, N, 6): x1, y1, x2, y2 in input
    pixels, score, class (end-to-end), or a raw head, (batch, 4 + classes,
    anchors): cx, cy, w, h in input pixels, then the score of each class (in [0, 1])
    for every anchor. Of a raw head, the `max_candidates` best anchors of each image
    come back from the device, as rows like an end-to-end model's, and `detect`
    runs NMS on them. Its class names come from the `labels` file when given,
    otherwise from the file's metadata.

    A model exported with a fixed batch runs batches of that size. One exported
    with a variable batch (Ultralytics' `dynamic=True`) runs any batch size it is
    asked for, compiled once each. Its input size then comes from its metadata
    (`imgsz`), when it isn't fixed in the file.
    """

    def __init__(
        self, model_path: str, max_candidates: int = 1000, labels: str | None = None
    ) -> None:
        self.model_path = model_path
        runner = OnnxRunner(model_path)
        if len(runner.graph_inputs) != 1:
            raise ValueError(
                f"{model_path}: expected one input, found {list(runner.graph_inputs)}"
            )
        ((self.input_name, spec),) = runner.graph_inputs.items()
        self.input_dtype = spec.dtype
        self.size = self._input_size(model_path, spec.shape)
        batch = spec.shape[0]
        # The batch size of the file, or None when it takes any
        self.fixed_batch: int | None = batch if isinstance(batch, int) else None
        self.output_name = runner.graph_outputs[0]
        self.names = class_names(model_path, labels)
        self.names_from = labels or "the model"
        self.max_candidates = max_candidates
        # Known once the model has run (see warmup): its output's kind and shape
        self.head: Head | None = None
        self.output_shape: tuple[int, ...] = ()
        # TinyJit replays fixed shapes only, and Tinygrad fixes a variable batch
        # the first time a runner runs: each batch size gets its own runner and
        # TinyJit, compiled once. The model always sees the input size, and only
        # the cheap letterbox is compiled per frame shape, so a camera of a new
        # size doesn't recompile the model.
        self._unused_runner: OnnxRunner | None = runner
        self._infers: dict[int, Callable[..., Tensor]] = {}
        # One letterbox per frame shape and place in the batch: a TinyJit writes
        # each call's output into the same buffer, so the frames of a batch need
        # one each
        self._letterboxes: dict[tuple[int, tuple[int, ...]], Callable[..., Tensor]] = {}
        # Gray inputs that fill the rest of a batch, one per place in the batch
        self._fill: list[Tensor] = []

    @staticmethod
    def _input_size(model_path: str, shape: tuple[str | int, ...]) -> tuple[int, int]:
        if len(shape) != 4 or shape[1] != 3:
            raise ValueError(
                f"{model_path}: expected a (batch, 3, height, width) input, "
                f"found {shape}"
            )
        height, width = shape[2], shape[3]
        if isinstance(height, int) and isinstance(width, int):
            return height, width
        # Ultralytics' dynamic=True leaves the size variable too, and stores the
        # one it was exported at
        try:
            imgsz = ast.literal_eval(onnx_metadata(model_path).get("imgsz", ""))
        except (ValueError, SyntaxError):
            imgsz = None
        if (
            isinstance(imgsz, list)
            and len(imgsz) == 2
            and all(isinstance(n, int) and n > 0 for n in imgsz)
        ):
            return imgsz[0], imgsz[1]
        raise ValueError(
            f"{model_path}: the input size isn't fixed ({shape}), and the file has "
            "no imgsz: export the model with a fixed size (imgsz)"
        )

    def batch_size(self, wanted: int) -> int:
        """The batch size the model runs to process `wanted` frames at once: its
        fixed batch, or `wanted`."""
        return self.fixed_batch or max(1, wanted)

    def warmup(self, batch: int = 1) -> None:
        """Compiles the model for batches of `batch` frames (see `batch_size`), on
        gray images of the input size.

        The first runs of a model take seconds (half a minute for YOLO26), while
        Tinygrad schedules and compiles its kernels and TinyJit captures them, on
        the second run. Doing it before reading stdin keeps that out of the
        pipeline: the first frame of each size then only compiles its letterbox.
        """
        size = self.batch_size(batch)
        gray = frame_tensor(np.full((*self.size, 3), 114, dtype=np.uint8))
        for _ in range(2):
            self._run([gray] * size, size)

    def compiled(self, batch: int) -> bool:
        """Whether batches of `batch` frames are compiled already."""
        return self.batch_size(batch) in self._infers

    def class_name(self, class_id: int) -> str:
        return self.names.get(class_id, str(class_id))

    def _letterbox(self, image: Tensor) -> Tensor:
        # The frame is copied to the device here, where TinyJit replays the copy
        batch, _ = letterbox(image.to(Device.DEFAULT), self.size)
        return batch.cast(self.input_dtype).realize()

    def _head(self, shape: tuple[int, ...], batch: int) -> Head:
        """The kind of output of this shape, for a batch of `batch`, or
        ValueError."""
        if len(shape) == 3 and shape[0] == batch:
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
                    f"{channels - 4} class scores, but {self.names_from} names "
                    f"{len(self.names)} classes"
                )
        raise ValueError(
            f"expected a ({batch}, N, 6) output of final detections (an end-to-end "
            f"model, like YOLO26 exported with nms=False) or a ({batch}, 4 + "
            f"classes, anchors) raw YOLO head (YOLOv8, YOLO11, ...) for a batch of "
            f"{batch}, found {shape}: other models need their own plugin"
        )

    def _detections(self, runner: OnnxRunner, *images: Tensor) -> Tensor:
        """The model's (batch, N, 6) rows for letterboxed images, on the device:
        its final detections, or the best candidates of a raw head."""
        batch = images[0].cat(*images[1:]) if len(images) > 1 else images[0]
        outputs = runner({self.input_name: batch})
        output: Tensor = outputs[self.output_name]
        # The shape is fixed: this only runs while TinyJit captures the kernels
        self.output_shape = tuple(int(n) for n in output.shape)
        self.head = self._head(self.output_shape, len(images))
        rows: Tensor = output.float()
        if self.head == "raw":
            rows = Tensor.stack(
                *(self._candidates(rows[i]) for i in range(len(images)))
            )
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

    def _infer(self, size: int) -> Callable[..., Tensor]:
        """The model, compiled for batches of `size`."""
        if size not in self._infers:
            runner = self._unused_runner or OnnxRunner(self.model_path)
            self._unused_runner = None
            self._infers[size] = TinyJit(functools.partial(self._detections, runner))
        return self._infers[size]

    def _run(self, images: Sequence[Tensor], size: int) -> list[Detections]:
        """The rows of each image, for at most `size` images run as one batch."""
        inputs = []
        for place, image in enumerate(images):
            key = (place, tuple(int(n) for n in image.shape))
            if key not in self._letterboxes:
                self._letterboxes[key] = TinyJit(self._letterbox)
            inputs.append(self._letterboxes[key](image))
        while len(self._fill) < size:
            height, width = self.size
            gray = Tensor.full((1, 3, height, width), 114 / 255, dtype=self.input_dtype)
            self._fill.append(gray.contiguous().realize())
        inputs += self._fill[len(images) : size]
        rows: Detections = self._infer(size)(*inputs).numpy()
        return list(rows[: len(images)])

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
        return self.detect_batch([image], 1, conf, classes, iou, max_det)[0]

    def detect_batch(
        self,
        images: Sequence[Tensor],
        batch: int,
        conf: float = 0.25,
        classes: set[int] | None = None,
        iou: float = 0.7,
        max_det: int = 300,
    ) -> list[Detections]:
        """`detect` on several images, run in batches of `batch_size(batch)`: the
        last one is filled up with gray images, so that each size is compiled
        once. Returns the detections of each image."""
        size = self.batch_size(batch)
        results = []
        for start in range(0, len(images), size):
            chunk = images[start : start + size]
            for image, rows in zip(chunk, self._run(chunk, size)):
                results.append(self._filter(image, rows, conf, classes, iou, max_det))
        return results

    def _filter(
        self,
        image: Tensor,
        rows: Detections,
        conf: float,
        classes: set[int] | None,
        iou: float,
        max_det: int,
    ) -> Detections:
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

    The model outputs either its final detections, (batch, N, 6) rows of x1, y1,
    x2, y2, score, class (YOLO26 exported with `yolo export model=yolo26n.pt
    format=onnx nms=False`), or a raw YOLO head, (batch, 4 + classes, anchors), on
    which NMS runs (YOLOv8, YOLO11, ...). Put it in the models folder to pass it by
    name. Class names come from the model's file (Ultralytics) or from --labels.
    Adds one entry per object to `detections`, with its class, score and bbox
    in pixels of the frame. The frame is resized on the device (DEV=CUDA, METAL,
    CPU, ...) to the model's input size, keeping its aspect ratio. With several
    sources, a model exported with a variable batch (dynamic=True) runs one frame
    of each source at once, as one batch.
    """

    def __init__(
        self,
        model_path: str,
        conf: float = 0.25,
        classes: Sequence[str] | None = None,
        iou: float = 0.7,
        max_det: int = 300,
        max_candidates: int = 1000,
        labels: str | None = None,
        batch: int | None = None,
    ) -> None:
        super().__init__()
        self.model = DetectionModel(model_path, max_candidates, labels)
        self.conf = conf
        self.iou = iou
        self.max_det = max_det
        self.classes = None if classes is None else self._class_ids(classes)
        # Frames per run of the model: the number of sources when None
        self.batch = batch
        self._warned_fixed_batch = False
        start = time.monotonic()
        self._compile(batch or 1)
        height, width = self.model.size
        output = "x".join(map(str, self.model.output_shape))
        if self.model.head == "raw":
            kind = "a raw YOLO head, NMS on the host"
        else:
            kind = "final detections"
        if self.model.fixed_batch is not None:
            batches = f"batches of {self.model.fixed_batch} (fixed by the model)"
        elif batch is not None:
            batches = f"batches of {batch}"
        else:
            batches = "a batch per source (variable batch)"
        self._log(
            f"{model_path}: {height}x{width} input, {output} output ({kind}), "
            f"{len(self.model.names)} class names, {batches}, on {Device.DEFAULT}, "
            f"ready in {time.monotonic() - start:.1f}s"
        )

    def _compile(self, batch: int) -> None:
        with Context(DEBUG=self._warmup_debug()):  # type: ignore[no-untyped-call]
            self.model.warmup(batch)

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
            "--labels",
            type=model_arg,
            help="class names, one per line, for a model that has none in its file "
            "(or other ones): a path, or a file name in the models folder",
        )
        parser.add_argument(
            "--conf",
            type=_fraction,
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
        parser.add_argument(
            "--batch",
            type=_positive,
            help="frames per run of a model exported with a variable batch "
            "(dynamic=True): one frame of each source runs at once (default: the "
            "number of sources seen, each size compiled when it first comes). A "
            "model exported with a fixed batch always runs its own",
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
            args.labels,
            args.batch,
        )

    def process_frame(self, frame: Frame, meta: Meta) -> Meta:
        updated = self.process_frames([frame], [meta])[0]
        assert updated is not None
        return updated

    def process_frames(
        self, frames: list[Frame], metas: list[Meta]
    ) -> list[Meta | None]:
        batch = self.batch or self.sources
        if self.model.fixed_batch == 1 and self.sources > 1:
            if not self._warned_fixed_batch:
                self._warned_fixed_batch = True
                self._log(
                    f"{self.sources} sources, but the model was exported with a "
                    "batch of 1: it runs one frame at a time. Export it with "
                    "dynamic=True to run a frame of each source at once"
                )
        elif not self.model.compiled(batch):
            size = self.model.batch_size(batch)
            self._log(f"{self.sources} source(s): compiling batches of {size}")
            start = time.monotonic()
            self._compile(batch)
            self._log(f"batches of {size} ready in {time.monotonic() - start:.1f}s")
        images = [frame_tensor(frame) for frame in frames]
        results = self.model.detect_batch(
            images, batch, self.conf, self.classes, self.iou, self.max_det
        )
        for meta, rows in zip(metas, results):
            detections: list[Detection] = meta.setdefault("detections", [])
            for x1, y1, x2, y2, score, class_id in rows.tolist():
                detections.append(
                    {
                        "id": f"det_{len(detections)}",
                        "class": self.model.class_name(int(class_id)),
                        "score": round(score, 4),
                        "bbox": [
                            round(x1, 1),
                            round(y1, 1),
                            round(x2, 1),
                            round(y2, 1),
                        ],
                    }
                )
        return list(metas)
