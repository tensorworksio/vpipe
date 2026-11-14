"""vpipe-classify after vpipe-detect: a label for each box, from source to sink."""

from pathlib import Path

import pytest

from vpipe import shm_path

from conftest import CLASSIFY, DETECT, SINK, run_pipeline, source
from helpers import tiny_classifier_onnx, tiny_detector_onnx


@pytest.mark.parametrize("color", ["red", "blue"])
def test_the_label_of_each_box_flows_from_source_to_sink(
    tmp_path: Path, shm_name: str, color: str
) -> None:
    detector = tiny_detector_onnx(tmp_path / "detector.onnx")
    classifier = tiny_classifier_onnx(tmp_path / "classifier.onnx", batch=4)
    frames = f"color=c={color}:size=64x48:rate=25"
    src = source(shm_name, "--lavfi", frames, "--frames", "10", "--pool-size", "4")
    detect = [DETECT, "--onnx", detector, "--conf", "0.1"]
    classify = [CLASSIFY, "--onnx", classifier, "--on", "car", "--attribute", "color"]
    lines, codes, pipeline = run_pipeline(tmp_path, [src], [detect, classify, [SINK]])

    assert codes == [0, 0, 0, 0], [pipeline.stderr(i) for i in range(4)]
    assert len(lines) == 10
    for line in lines:
        (car,) = [d for d in line["detections"] if d["class"] == "car"]
        assert car["attributes"]["color"] == color
        # The frames went through YUV: their color is close to pure, not exact
        assert car["attributes"]["color_score"] > 0.99
        # Only the cars are classified
        assert all("attributes" not in d for d in line["detections"] if d is not car)
    log = pipeline.stderr(2)
    assert "8x8 NCHW float input, 3 classes, 3 class names, batches of 4" in log
    assert not shm_path(shm_name).exists()


def test_fixed_regions_are_classified_without_a_detector(
    tmp_path: Path, shm_name: str
) -> None:
    classifier = tiny_classifier_onnx(tmp_path / "classifier.onnx")
    # A red frame, with its right half blue
    frames = "color=c=red:size=64x48:rate=25,drawbox=x=32:w=32:color=blue:t=fill"
    src = source(shm_name, "--lavfi", frames, "--frames", "10", "--pool-size", "4")
    classify = [
        CLASSIFY,
        "--onnx",
        classifier,
        "--roi",
        "0,0,0.5,1:left",
        "--roi",
        "0.5,0,1,1:right",
    ]
    lines, codes, pipeline = run_pipeline(tmp_path, [src], [classify, [SINK]])

    assert codes == [0, 0, 0], [pipeline.stderr(i) for i in range(3)]
    assert len(lines) == 10
    for line in lines:
        left, right = line["detections"]
        assert (left["class"], left["bbox"]) == ("left", [0, 0, 32, 48])
        assert (right["class"], right["bbox"]) == ("right", [32, 0, 64, 48])
        assert left["attributes"]["label"] == "red"
        assert right["attributes"]["label"] == "blue"
    assert not shm_path(shm_name).exists()
