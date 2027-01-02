"""vpipe-reid, on the tiny ONNX model of vpipe-classify's tests, read as a Re-ID
model: its output, the mean of each color channel, is an embedding that points to
the color of the crop."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tinygrad.helpers import Context

from vpipe import Frame, check_detection
from vpipe_reid import MEAN, STD, ReidPlugin

from helpers import DEVICES, check_golden, tiny_classifier_onnx

RED = [1.0, 0.0, 0.0]
BLUE = [0.0, 0.0, 1.0]

LEFT: list[float] = [0, 0, 32, 16]
RIGHT: list[float] = [32, 0, 64, 16]


@pytest.fixture
def model_path(tmp_path: Path) -> str:
    return tiny_classifier_onnx(tmp_path / "reid.onnx", softmax=False)


def unit(model_path: str, **options: Any) -> ReidPlugin:
    """The plugin, given the pixels in [0, 1], as they are: a red crop's
    embedding is (1, 0, 0)."""
    return ReidPlugin(model_path, mean=(0, 0, 0), std=(255, 255, 255), **options)


def _frame(red_left: bool = True) -> Frame:
    """A (16, 64) frame: one half red, the other blue."""
    frame = np.zeros((16, 64, 3), dtype=np.uint8)
    red, blue = (slice(None, 32), slice(32, None))
    if not red_left:
        red, blue = blue, red
    frame[:, red, 0] = 255
    frame[:, blue, 2] = 255
    frame.flags.writeable = False  # like the frames of a pipeline
    return frame


def _meta(*boxes: list[float], cls: str = "person") -> dict[str, Any]:
    return {
        "memory": {},
        "detections": [
            {"id": f"det_{i}", "class": cls, "score": 0.9, "bbox": box} for i, box in enumerate(boxes)
        ],
    }


def _embeddings(plugin: ReidPlugin, frame: Frame, meta: dict[str, Any]) -> list[Any]:
    meta = plugin.process_frame(frame, meta)
    # Whatever the model returns, the plugin writes detections the protocol accepts
    detections = [check_detection(d) for d in meta["detections"]]
    return [d.get("attributes", {}).get("reid") for d in detections]


@pytest.mark.parametrize("device", DEVICES)
def test_each_box_gets_the_embedding_of_its_own_pixels(model_path: str, device: str) -> None:
    with Context(DEV=device):
        plugin = unit(model_path)
        # Alternating frames, enough for TinyJit to capture then replay: every call
        # must read the pixels of its own frame
        results = [_embeddings(plugin, _frame(i % 2 == 0), _meta(LEFT, RIGHT)) for i in range(5)]

    for i, embeddings in enumerate(results):
        assert embeddings == ([RED, BLUE] if i % 2 == 0 else [BLUE, RED])
    assert plugin.model.dims == 3


def test_embeddings_have_a_length_of_1(tmp_path: Path) -> None:
    # The default normalization, ImageNet's: a red pixel is far from (1, 0, 0)
    plugin = ReidPlugin(tiny_classifier_onnx(tmp_path / "m.onnx", softmax=False))
    ((red,),) = [_embeddings(plugin, _frame(), _meta(LEFT))]

    pixel = (np.array([255.0, 0, 0]) - MEAN) / STD
    assert red == pytest.approx(list(pixel / np.linalg.norm(pixel)), abs=1e-4)
    assert np.linalg.norm(red) == pytest.approx(1, abs=1e-3)


def test_a_black_crop_gets_zeros(model_path: str) -> None:
    plugin = unit(model_path)
    black = np.zeros((16, 64, 3), dtype=np.uint8)

    assert _embeddings(plugin, black, _meta(LEFT)) == [[0.0, 0.0, 0.0]]


def test_on_chooses_the_classes_to_describe(model_path: str) -> None:
    plugin = unit(model_path, on=["person"], attribute="look")
    meta = _meta(LEFT, RIGHT)
    meta["detections"][1]["class"] = "car"
    meta["detections"][0]["attributes"] = {"label": "worker"}

    meta = plugin.process_frame(_frame(), meta)

    # Other attributes are kept, and a car isn't described
    assert meta["detections"][0]["attributes"] == {"label": "worker", "look": RED}
    assert "attributes" not in meta["detections"][1]


def test_crops_go_in_the_smallest_batch_they_fit_in(model_path: str) -> None:
    assert ReidPlugin(model_path).model.batch_sizes == [1, 2, 4, 8]

    plugin = unit(model_path, batch=2)
    # 5 boxes: batches of 2, 2 and 1, in order
    boxes = [LEFT, RIGHT, RIGHT, LEFT, LEFT]
    assert _embeddings(plugin, _frame(), _meta(*boxes)) == [
        RED,
        BLUE,
        BLUE,
        RED,
        RED,
    ]


def test_a_model_with_a_fixed_batch_gets_padded_batches(tmp_path: Path) -> None:
    path = tiny_classifier_onnx(tmp_path / "b4.onnx", batch=4, softmax=False)
    plugin = unit(path)

    assert plugin.model.batch_sizes == [4]
    assert _embeddings(plugin, _frame(), _meta(RIGHT)) == [BLUE]
    boxes = [LEFT, RIGHT, LEFT, LEFT, RIGHT]
    assert _embeddings(plugin, _frame(), _meta(*boxes)) == [
        RED,
        BLUE,
        RED,
        RED,
        BLUE,
    ]


def test_a_uint8_model_gets_the_pixels_as_they_are(tmp_path: Path) -> None:
    path = tiny_classifier_onnx(tmp_path / "u8.onnx", layout="NHWC", dtype="uint8", softmax=False)
    plugin = ReidPlugin(path)

    assert _embeddings(plugin, _frame(), _meta(LEFT, RIGHT)) == [RED, BLUE]
    with pytest.raises(ValueError, match="--mean and --std apply to float inputs"):
        ReidPlugin(path, mean=(128, 128, 128))


def test_a_frame_without_detections_is_left_as_it_is(model_path: str) -> None:
    plugin = ReidPlugin(model_path)

    assert plugin.process_frame(_frame(), {"memory": {}}) == {"memory": {}}


def test_describe_prints_the_golden_file() -> None:
    assert check_golden("vpipe-reid")["reads"] == "frames"
