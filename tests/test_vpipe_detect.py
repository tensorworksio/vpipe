"""vpipe-detect: detections in frame pixels, from source to sink, of end-to-end
models and of raw YOLO heads."""

from pathlib import Path

import pytest

from vpipe import shm_path

from conftest import DETECT, GRAY_RAMP, SINK, run_pipeline, source
from helpers import tiny_detector_onnx, tiny_raw_detector_onnx


def test_detections_flow_from_source_to_sink(tmp_path: Path, shm_name: str) -> None:
    # 64x48 frames into a 32x32 model: scale 0.5, 4-row gray bands
    model = tiny_detector_onnx(tmp_path / "tiny.onnx")
    src = source(shm_name, "--lavfi", GRAY_RAMP, "--frames", "30", "--pool-size", "4")
    detect = [DETECT, "--onnx", model, "--classes", "person,car"]
    lines, codes, pipeline = run_pipeline(tmp_path, [src], [detect, [SINK]])

    assert codes == [0, 0, 0], [pipeline.stderr(i) for i in range(3)]
    assert [line["frame_id"] for line in lines] == list(range(30))
    for line in lines:
        # Dark frames score the person under the threshold. The car's box is
        # (8, 8, 24, 24) in the model's input
        assert line["detections"] == [
            {"id": "det_0", "class": "car", "score": 0.4, "bbox": [16, 8, 48, 40]},
        ]
        assert line["memory"]["shape"] == [48, 64, 3]
    assert "32x32 input, 1x3x6 output (final detections), 2 class names" in (
        pipeline.stderr(1)
    )
    assert not shm_path(shm_name).exists()


def test_a_raw_head_goes_through_nms_in_a_pipeline(
    tmp_path: Path, shm_name: str
) -> None:
    model = tiny_raw_detector_onnx(tmp_path / "raw.onnx")
    src = source(shm_name, "--lavfi", GRAY_RAMP, "--frames", "20", "--pool-size", "4")
    lines, codes, pipeline = run_pipeline(
        tmp_path, [src], [[DETECT, "--onnx", model], [SINK]]
    )

    assert codes == [0, 0, 0], [pipeline.stderr(i) for i in range(3)]
    assert len(lines) == 20
    for line in lines:
        # Dark frames: anchor 0's person is under the threshold, so anchor 1, a
        # pixel right, is the person. The car suppresses anchor 4, a pixel lower
        assert line["detections"] == [
            {"id": "det_0", "class": "person", "score": 0.6, "bbox": [18, 8, 50, 40]},
            {"id": "det_1", "class": "car", "score": 0.5, "bbox": [16, 8, 48, 40]},
        ]
    assert "1x6x8 output (a raw YOLO head, NMS on the host)" in pipeline.stderr(1)
    assert not shm_path(shm_name).exists()


def test_a_variable_batch_runs_a_frame_of_each_source_at_once(
    tmp_path: Path, shm_name: str
) -> None:
    model = tiny_detector_onnx(tmp_path / "batch.onnx", input_shape=["n", 3, 32, 32])
    names = [shm_name, f"{shm_name}_b"]
    sources = [
        source(name, "--lavfi", GRAY_RAMP, "--frames", "80", "--pool-size", "4")
        for name in names
    ]
    lines, codes, pipeline = run_pipeline(
        tmp_path, sources, [[DETECT, "--onnx", model], [SINK]]
    )

    assert codes == [0, 0, 0, 0], [pipeline.stderr(i) for i in range(4)]
    for name in names:
        ids = [line["frame_id"] for line in lines if line["memory"]["shm_name"] == name]
        assert ids == list(range(80))
    for line in lines:
        # Each frame's person follows its own pixels, whatever batch it ran in:
        # the mean of a 64x48 frame of gray N, in a 32x32 input with 4-row bands
        mean = (0.75 * line["frame_id"] + 0.25 * 114) / 255
        classes = {d["class"]: d["score"] for d in line["detections"]}
        assert classes.get("person", mean) == pytest.approx(mean, abs=1e-3)
        assert ("person" in classes) == (mean >= 0.25)
    assert "a batch per source (variable batch)" in pipeline.stderr(2)
    assert "2 source(s): compiling batches of 2" in pipeline.stderr(2)
    assert not any(shm_path(name).exists() for name in names)
