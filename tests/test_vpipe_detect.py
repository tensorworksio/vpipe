"""vpipe-detect: detections in frame pixels, from source to sink."""

from pathlib import Path

from vpipe import shm_path

from conftest import DETECT, GRAY_RAMP, SINK, run_pipeline, source
from helpers import tiny_detector_onnx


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
    assert "32x32 input, 2 class names" in pipeline.stderr(1)
    assert not shm_path(shm_name).exists()
