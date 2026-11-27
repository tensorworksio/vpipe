"""vpipe-reid after vpipe-detect: an embedding for each box, from source to sink."""

from pathlib import Path

import numpy as np
import pytest

from vpipe import shm_path

from conftest import DETECT, REID, SINK, run_pipeline, source
from helpers import tiny_classifier_onnx, tiny_detector_onnx

# The tiny classifier's output, the mean of each channel, read as an embedding:
# with the pixels in [0, 1], it points to the color of the crop
COLORS = {"red": [1, 0, 0], "blue": [0, 0, 1]}


@pytest.mark.parametrize("color", ["red", "blue"])
def test_the_embedding_of_each_box_flows_from_source_to_sink(
    tmp_path: Path, shm_name: str, color: str
) -> None:
    detector = tiny_detector_onnx(tmp_path / "detector.onnx")
    model = tiny_classifier_onnx(tmp_path / "reid.onnx", batch=4, softmax=False)
    frames = f"color=c={color}:size=64x48:rate=25"
    src = source(shm_name, "--lavfi", frames, "--frames", "10", "--pool-size", "4")
    detect = [DETECT, "--onnx", detector, "--conf", "0.1"]
    reid = [REID, "--onnx", model, "--on", "car", "--mean", "0", "--std", "255"]
    lines, codes, pipeline = run_pipeline(tmp_path, [src], [detect, reid, [SINK]])

    assert codes == [0, 0, 0, 0], [pipeline.stderr(i) for i in range(4)]
    assert len(lines) == 10
    for line in lines:
        (car,) = [d for d in line["detections"] if d["class"] == "car"]
        embedding = np.array(car["attributes"]["reid"])
        assert np.linalg.norm(embedding) == pytest.approx(1, abs=1e-3)
        # The frames went through YUV: their color is close to pure, not exact
        assert embedding @ COLORS[color] > 0.99
        # Only the cars are described
        assert all("attributes" not in d for d in line["detections"] if d is not car)
    log = pipeline.stderr(2)
    assert "8x8 NCHW float input, embeddings of 3 values, batches of 4" in log
    assert not shm_path(shm_name).exists()
