"""vpipe.crop_model.CropModel, on the tiny ONNX models of tests/helpers.py."""

import math
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from tinygrad.helpers import Context
from tinygrad.tensor import Tensor

from vpipe import Frame
from vpipe.crop_model import CropModel

from helpers import CLASSIFIER_GAIN, DEVICES, tiny_classifier_onnx, tiny_ocr_onnx

# A frame whose left half is red and right half blue, and a box on each half
LEFT = [0.0, 0.0, 16.0, 16.0]
RIGHT = [16.0, 0.0, 32.0, 16.0]
RED, GREEN, BLUE = 0, 1, 2
# The tiny classifier's probability for the channel of a pure color
P = math.exp(CLASSIFIER_GAIN) / (math.exp(CLASSIFIER_GAIN) + 2)


def _frame() -> Frame:
    frame = np.zeros((16, 32, 3), dtype=np.uint8)
    frame[:, :16, 0] = 255
    frame[:, 16:, 2] = 255
    frame.flags.writeable = False  # like a frame in shared memory
    return frame


def _ready[M: CropModel](model: M) -> M:
    model.warmup()
    return model


@pytest.mark.parametrize("device", DEVICES)
def test_each_box_gets_the_row_of_its_own_pixels(tmp_path: Path, device: str) -> None:
    with Context(DEV=device):  # type: ignore[no-untyped-call]
        model = _ready(CropModel(tiny_classifier_onnx(tmp_path / "m.onnx")))
        # Enough calls for TinyJit to capture then replay: every call reads its
        # own boxes
        for boxes in ([LEFT, RIGHT, LEFT], [RIGHT], [RIGHT, LEFT], [LEFT]):
            rows = model.run(_frame(), boxes)
            assert rows.shape == (len(boxes), 3)
            expected = [RED if box == LEFT else BLUE for box in boxes]
            assert rows.argmax(axis=1).tolist() == expected
            assert rows.max(axis=1) == pytest.approx(P, abs=1e-4)


@pytest.mark.parametrize("layout", ["NHWC", "NCHW"])
@pytest.mark.parametrize("dtype", ["uint8", "float"])
def test_layouts_and_dtypes(tmp_path: Path, layout: str, dtype: str) -> None:
    path = tiny_classifier_onnx(tmp_path / "m.onnx", layout=layout, dtype=dtype)
    model = _ready(CropModel(path))

    assert (model.input.layout, model.normalize) == (layout, dtype == "float")
    assert model.run(_frame(), [LEFT, RIGHT]).argmax(axis=1).tolist() == [RED, BLUE]
    assert model.describe("3 classes").startswith(
        f"8x8 {layout} {dtype} input, 3 classes, batches of 1, 2, 4, on "
    )


def test_boxes_go_in_chunks_of_the_largest_batch(tmp_path: Path) -> None:
    model = _ready(CropModel(tiny_classifier_onnx(tmp_path / "m.onnx"), batch=3))
    assert model.batch_sizes == [1, 2, 3]

    boxes = [LEFT, RIGHT] * 4  # chunks of 3, 3 and 2
    rows = model.run(_frame(), boxes)
    assert rows.argmax(axis=1).tolist() == [RED, BLUE] * 4


def test_a_fixed_batch_size_is_the_only_one(tmp_path: Path) -> None:
    model = _ready(CropModel(tiny_classifier_onnx(tmp_path / "m.onnx", batch=2)))
    assert model.batch_sizes == [2]

    rows = model.run(_frame(), [LEFT, RIGHT, LEFT])  # padded up to 2 + 2
    assert rows.argmax(axis=1).tolist() == [RED, BLUE, RED]


def test_no_box_gives_no_row(tmp_path: Path) -> None:
    model = CropModel(tiny_classifier_onnx(tmp_path / "m.onnx"))
    # Before the model has run, the size of a row isn't known
    assert model.run(_frame(), []).shape == (0, 0)
    model.warmup()
    assert model.run(_frame(), []).shape == (0, 3)


def test_mean_and_std_normalize_a_float_input(tmp_path: Path) -> None:
    path = tiny_classifier_onnx(tmp_path / "m.onnx")
    # Red minus 255 is 0: the red crop has no brightest channel any more
    model = _ready(CropModel(path, mean=(255, 0, 0)))
    rows = model.run(_frame(), [LEFT, RIGHT])
    assert rows[0] == pytest.approx([1 / 3] * 3, abs=1e-4)
    assert rows[1].argmax() == BLUE


@pytest.mark.parametrize("dtype", ["uint8", "float"])
def test_a_gray_input_gets_the_luma_of_the_crops(tmp_path: Path, dtype: str) -> None:
    class Gray(CropModel):
        CHANNELS = (1,)

    # The tiny OCR model's (N, 2) output is the mean of its input, in [0, 1], twice
    path = tiny_ocr_onnx(tmp_path / "m.onnx", channels=1, dtype=dtype)
    model = _ready(Gray(path))
    rows = model.run(_frame(), [LEFT, RIGHT])

    red, blue = round(0.299 * 255) / 255, round(0.114 * 255) / 255
    assert rows[:, 0] == pytest.approx([red, blue], abs=1e-4)


def test_the_hooks_check_and_finish_the_output(tmp_path: Path) -> None:
    class Doubled(CropModel):
        shapes: ClassVar[list[tuple[int, ...]]] = []

        def check_output(self, shape: tuple[int, ...]) -> None:
            self.shapes.append(shape)

        def finish(self, output: Tensor) -> Tensor:
            return output.float() * 2

    model = _ready(Doubled(tiny_classifier_onnx(tmp_path / "m.onnx"), batch=2))

    # Called on the runs that TinyJit captures, for each batch size
    assert set(model.shapes) == {(1, 3), (2, 3)}
    assert model.output_shape == (2, 3)
    assert model.run(_frame(), [LEFT]).max() == pytest.approx(2 * P, abs=1e-4)


def test_check_output_can_refuse_the_model(tmp_path: Path) -> None:
    class FourClasses(CropModel):
        def check_output(self, shape: tuple[int, ...]) -> None:
            if shape[1] != 4:
                raise ValueError(f"expected 4 classes, found {shape[1]}")

    model = FourClasses(tiny_classifier_onnx(tmp_path / "m.onnx"))
    with pytest.raises(ValueError, match="expected 4 classes, found 3"):
        model.warmup()


def test_other_models_are_refused(tmp_path: Path) -> None:
    gray = tiny_ocr_onnx(tmp_path / "gray.onnx", channels=1)
    with pytest.raises(ValueError, match=r"expected an RGB input \(3 channels\)"):
        CropModel(gray)

    path = tiny_classifier_onnx(tmp_path / "m.onnx")
    with pytest.raises(ValueError, match="mean and std take 3 values"):
        CropModel(path, mean=(1, 2))
    with pytest.raises(ValueError, match="std must be positive"):
        CropModel(path, std=(0, 1, 1))

    uint8 = tiny_classifier_onnx(tmp_path / "u8.onnx", dtype="uint8")
    with pytest.raises(ValueError, match="normalizes them itself"):
        CropModel(uint8, mean=(1, 1, 1))
    # The class's own values are the ones a uint8 model takes
    CropModel(uint8, mean=CropModel.MEAN, std=CropModel.STD)

    class Rank3(CropModel):
        OUTPUT_RANK = 3
        OUTPUT = "(N, positions, characters)"

    with pytest.raises(ValueError, match=r"expected an \(N, positions, characters\)"):
        Rank3(path).warmup()
