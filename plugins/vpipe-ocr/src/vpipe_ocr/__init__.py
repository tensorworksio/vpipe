"""vpipe-ocr: reads the text inside detections, such as license plates, with an
ONNX text recognition model run by Tinygrad.

`CropModel` crops the boxes of the chosen classes on the host, stretched to the
model's input size: only the crops are copied to the device, where the model reads
them in batches of a fixed size, compiled with TinyJit. The model
outputs, for each crop, the probabilities of each character of the alphabet at
each position, which are decoded on the host.
"""

import argparse
import time
from collections.abc import Sequence

from vpipe import (
    Frame,
    Meta,
    ProtocolError,
    VPipePlugin,
    check_detection,
    model_arg,
    models_dir,
)
from vpipe.args import name_list, positive_int
from vpipe.crop_model import CropModel
from vpipe.tensor_bridge import warming_up

from .decode import decode, probabilities


class OcrModel(CropModel):
    """A text recognition model in ONNX: fast-plate-ocr's plate models, or CTC
    models (CRNN, PaddleOCR, ...) whose input is in [0, 1].

    It takes a batch of images of a fixed size, (N, H, W, C) or (N, C, H, W), with
    C = 3 (RGB) or 1 (gray): uint8 when the model normalizes them itself, float in
    [0, 1] otherwise. Its first output of rank 3, (N, T, C), holds the scores of
    the C characters of the alphabet at each of T positions. Other outputs (a
    plate's region, ...) are ignored.
    """

    OUTPUT_RANK = 3
    OUTPUT = "(N, positions, characters)"
    CHANNELS = (1, 3)

    def __init__(self, model_path: str, alphabet: str, batch: int = 4) -> None:
        # A frame's crops go to the smallest batch they fit in, so that one plate
        # doesn't pay for 4
        super().__init__(model_path, batch)
        self.alphabet = alphabet
        self.positions = 0  # T, known once the model has run

    def check_output(self, shape: tuple[int, ...]) -> None:
        """The number of characters per position, checked against the alphabet."""
        _, positions, characters = shape
        if characters != len(self.alphabet):
            raise ValueError(
                f"{self.model_path}: the model scores {characters} characters per "
                f"position, but --alphabet has {len(self.alphabet)}"
            )
        self.positions = positions

    def read(
        self,
        frame: Frame,
        boxes: Sequence[Sequence[float]],
        pad: str = "",
        ctc: bool = False,
    ) -> list[tuple[str, float]]:
        """The text inside each box of the frame, with its score (see `decode`)."""
        if not len(boxes):
            return []
        return decode(probabilities(self.run(frame, boxes)), self.alphabet, pad, ctc)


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
        with warming_up():
            self.model.warmup()
        details = f"{self.model.positions} positions of {len(alphabet)} characters"
        self._log(
            f"{model_path}: {self.model.describe(details)}, "
            f"ready in {time.monotonic() - start:.1f}s"
        )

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
            type=name_list,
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
            type=positive_int,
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
