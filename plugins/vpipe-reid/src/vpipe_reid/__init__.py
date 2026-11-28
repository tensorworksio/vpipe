"""vpipe-reid: gives detections a Re-ID embedding, a vector that describes how an
object looks, with an ONNX model run by Tinygrad.

Two boxes of one person, in two cameras or a minute apart, get embeddings that
point the same way: their cosine similarity is high. A tracker uses it to tell
people apart where their places alone don't (`vpipe-track --reid`).

`CropModel` crops the boxes on the host, stretched to the model's input size:
only the crops are copied to the device, where they are normalized, run in batches
of a fixed size compiled with TinyJit, and their embeddings scaled to a length of
1.
"""

import argparse
import time
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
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
from vpipe.args import attribute_name, name_list, per_channel, positive_int
from vpipe.crop_model import CropModel
from vpipe.tensor_bridge import warming_up

# A float input's pixels by default: normalized with ImageNet's mean and standard
# deviation, as most Re-ID models are trained (torchreid, fast-reid, NVIDIA's
# ReIdentificationNet), for pixels in [0, 255]
MEAN = (123.675, 116.28, 103.53)
STD = (58.395, 57.12, 57.375)
# Decimals of each value of an embedding in the JSON: a 256-value embedding of
# length 1 takes about 2 KB, and its cosine similarities move by less than 0.001
DECIMALS = 4


class ReidModel(CropModel):
    """A Re-ID model in ONNX: NVIDIA's ReIdentificationNet, OSNet, ...

    It takes a batch of RGB images of a fixed size, (N, H, W, 3) or (N, 3, H, W):
    uint8 when the model normalizes them itself, float otherwise, given
    `(pixel - mean) / std` per channel, pixels being in [0, 255]. Its first output
    of rank 2, (N, D), holds an embedding of D values per image.
    """

    OUTPUT = "(N, D) embedding"
    MEAN = MEAN
    STD = STD

    def __init__(
        self,
        model_path: str,
        mean: Sequence[float] = MEAN,
        std: Sequence[float] = STD,
        batch: int = 8,
    ) -> None:
        super().__init__(model_path, batch, mean, std)
        self.dims = 0  # D, known once the model has run

    def check_output(self, shape: tuple[int, ...]) -> None:
        self.dims = shape[1]

    def finish(self, output: Tensor) -> Tensor:
        """Each embedding scaled to a length of 1, on the device."""
        output = output.float()
        # A black crop (padding) may give zeros: its length stays 0
        length = (output * output).sum(axis=1, keepdim=True).sqrt()
        return output / length.maximum(1e-12)

    def embed(
        self, frame: Frame, boxes: Sequence[Sequence[float]]
    ) -> npt.NDArray[np.float32]:
        """The embedding of each box of the frame, (N, D), each of length 1."""
        return self.run(frame, boxes)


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
        with warming_up():
            self.model.warmup()
        details = f"embeddings of {self.model.dims} values"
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
            help="Re-ID model (.onnx): a path, or a file name in " f"{models_dir()}",
        )
        parser.add_argument(
            "--on",
            type=name_list,
            help="comma-separated classes of the detections to describe "
            "(default: all)",
        )
        parser.add_argument(
            "--attribute",
            type=attribute_name,
            default="reid",
            help="the attribute that receives the embedding (default: %(default)s)",
        )
        parser.add_argument(
            "--mean",
            type=per_channel,
            default=MEAN,
            help="R,G,B (or one value) subtracted from the pixels, in [0, 255], of "
            "a float input (default: ImageNet's, %s)" % ",".join(map(str, MEAN)),
        )
        parser.add_argument(
            "--std",
            type=per_channel,
            default=STD,
            help="R,G,B (or one value) the pixels of a float input are then divided "
            "by (default: ImageNet's, %s)" % ",".join(map(str, STD)),
        )
        parser.add_argument(
            "--batch",
            type=positive_int,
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
