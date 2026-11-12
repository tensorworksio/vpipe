"""vpipe-count after vpipe-sink: a tracked car that goes down across a line, into a
zone, counted once each."""

from pathlib import Path

import numpy as np

from vpipe import check_detection, shm_path

from conftest import COUNT, DETECT, SINK, TRACK, run_pipeline, source
from helpers import tiny_detector_onnx

# The car of the tiny detector, in its 32x32 input: its bottom edge moves down with
# the brightness of the frame (the input's mean, times 16)
MOVING_CAR = [[8, 2, 24, 10, 0.9, 1]]
# Frames that get brighter: the car's bottom goes from 0.33 of the frame's height
# down to 0.78
BRIGHTER = "nullsrc=size=64x48:rate=25,format=gbrp,geq=r=N*8:g=N*8:b=N*8"
PLACES = """
[[line]]
name = "middle"
points = [[0, 0.5], [1, 0.5]]

[[zone]]
name = "bottom"
points = [[0, 0.6], [1, 0.6], [1, 1], [0, 1]]
"""


def test_a_car_that_goes_down_is_counted_across_a_line_and_into_a_zone(
    tmp_path: Path, shm_name: str
) -> None:
    detector = tiny_detector_onnx(
        tmp_path / "moving.onnx",
        output=np.array([MOVING_CAR], np.float32),
        mean_at=(0, 0, 3),
        gain=16,
    )
    places = tmp_path / "places.toml"
    places.write_text(PLACES)
    src = source(shm_name, "--lavfi", BRIGHTER, "--frames", "30", "--pool-size", "4")
    stages = [[DETECT, "--onnx", detector], [TRACK], [SINK], [COUNT, str(places)]]
    lines, codes, pipeline = run_pipeline(tmp_path, [src], stages)

    assert codes == [0] * 5, [pipeline.stderr(i) for i in range(5)]
    assert [line["frame_id"] for line in lines] == list(range(30))
    counted = []
    for line in lines:
        for detection in line["detections"]:
            check_detection(detection)
            counted += detection.get("counted", [])
    # Down across a line drawn from left to right: toward its in side
    assert counted == [
        {"line": "middle", "direction": "in"},
        {"zone": "bottom", "direction": "in"},
    ]
    # The car's first frame has no track_id yet: it counts in `now` only
    assert lines[0]["counts"] == {
        "middle": {"in": {}, "out": {}},
        "bottom": {"in": {}, "out": {}, "now": {}},
    }
    assert lines[-1]["counts"] == {
        "middle": {"in": {"car": 1}, "out": {}},
        "bottom": {"in": {"car": 1}, "out": {}, "now": {"car": 1}},
    }
    assert not shm_path(shm_name).exists()
