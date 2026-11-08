"""vpipe-ocr after vpipe-detect: the text inside the boxes, from source to sink."""

import math
from pathlib import Path

import pytest

from vpipe import shm_path

from conftest import DETECT, OCR, SINK, run_pipeline, source
from helpers import OCR_ALPHABET, tiny_detector_onnx, tiny_ocr_onnx

# The tiny OCR model's probability for each character it reads, but a B
P = math.exp(5) / (math.exp(5) + 4)


@pytest.mark.parametrize(
    "color, text, score", [("white", "BC", (1 + P) / 2), ("black", "AC", P)]
)
def test_the_text_of_each_box_flows_from_source_to_sink(
    tmp_path: Path, shm_name: str, color: str, text: str, score: float
) -> None:
    detector = tiny_detector_onnx(tmp_path / "detector.onnx")
    ocr = tiny_ocr_onnx(tmp_path / "ocr.onnx")
    frames = f"color=c={color}:size=64x48:rate=25"
    src = source(shm_name, "--lavfi", frames, "--frames", "10", "--pool-size", "4")
    detect = [DETECT, "--onnx", detector, "--conf", "0.1"]
    read = [OCR, "--onnx", ocr, "--alphabet", OCR_ALPHABET, "--classes", "car"]
    lines, codes, pipeline = run_pipeline(tmp_path, [src], [detect, read, [SINK]])

    assert codes == [0, 0, 0, 0], [pipeline.stderr(i) for i in range(4)]
    assert len(lines) == 10
    for line in lines:
        (car,) = [d for d in line["detections"] if d["class"] == "car"]
        assert car["attributes"] == {
            "text": text,
            "text_score": pytest.approx(score, abs=1e-4),
        }
        # Only the cars are read
        assert all("attributes" not in d for d in line["detections"] if d is not car)
    assert "8x16 NHWC uint8 input, 4 positions of 5 characters" in pipeline.stderr(2)
    assert not shm_path(shm_name).exists()
