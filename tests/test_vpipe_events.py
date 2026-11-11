"""vpipe-events after vpipe-sink: one car, its plate attached by vpipe-track and
read by vpipe-ocr, turned into the events of the car."""

from pathlib import Path

import numpy as np
import pytest

from vpipe import check_event, shm_path

from conftest import DETECT, EVENTS, OCR, SINK, TRACK, run_pipeline, source
from helpers import OCR_ALPHABET, tiny_detector_onnx, tiny_ocr_onnx

# x1, y1, x2, y2 in the model's 32x32 input, score, class (0 = person, 1 = car).
# The person stands for the car's plate: its box is inside the car's
CAR_AND_PLATE = [[0, 0, 32, 32, 0.9, 1], [12, 12, 20, 20, 0.9, 0]]


def test_a_car_and_its_plate_become_the_events_of_the_car(
    tmp_path: Path, shm_name: str
) -> None:
    detector = tiny_detector_onnx(
        tmp_path / "detector.onnx", output=np.array([CAR_AND_PLATE], np.float32)
    )
    ocr = tiny_ocr_onnx(tmp_path / "ocr.onnx")
    frames = "color=c=white:size=64x48:rate=25"
    src = source(shm_name, "--lavfi", frames, "--frames", "20", "--pool-size", "4")
    stages = [
        [DETECT, "--onnx", detector],
        [TRACK, "--attach", "person:car"],
        [OCR, "--onnx", ocr, "--alphabet", OCR_ALPHABET, "--classes", "person"],
        [SINK],
        [EVENTS],
    ]
    events, codes, pipeline = run_pipeline(tmp_path, [src], stages)

    assert codes == [0] * 6, [pipeline.stderr(i) for i in range(6)]
    for event in events:
        check_event(event)
    # Only the car's events: the frame lines stop at vpipe-events, and the plate,
    # attached to the car, has none of its own
    start, update, end = events
    assert [e["event"] for e in events] == ["track_start", "track_update", "track_end"]
    assert {e["track_id"] for e in events} == {start["track_id"]}
    assert {e["class"] for e in events} == {"car"}
    assert {e["source"] for e in events} == {shm_name}

    # The plate's text, once it was read 3 times
    assert (update["frame_id"], update["pts_ns"]) == (2, 80_000_000)
    assert (update["attribute"], update["value"]) == ("person.text", "BC")
    # At the end of the input, with the vote of the 20 frames
    assert end["attributes"] == {
        "person": {"text": "BC", "text_score": 1.0, "text_votes": 20}
    }
    assert (end["start_frame_id"], end["frame_id"], end["frames"]) == (0, 19, 20)
    assert end["duration_ns"] == pytest.approx(19 * 40_000_000)
    assert not shm_path(shm_name).exists()
