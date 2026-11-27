"""vpipe-track after vpipe-detect: one id per object, on every frame of its source."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vpipe import shm_path

from conftest import (
    DETECT,
    GRAY_RAMP,
    REID,
    SINK,
    TRACK,
    Pipeline,
    run_pipeline,
    source,
)
from helpers import tiny_classifier_onnx, tiny_detector_onnx


def _tracked(
    tmp_path: Path, sources: Sequence[list[str]]
) -> tuple[list[dict[str, Any]], list[int], Pipeline]:
    """Lines of the sources through vpipe-detect, vpipe-track and vpipe-sink.

    The tiny model's car always scores 0.4: confident for these thresholds, so it
    starts a track on the first frame. Its persons score at most 0.2, under
    --track-thresh: they never start one."""
    model = tiny_detector_onnx(tmp_path / "tiny.onnx")
    detect = [DETECT, "--onnx", model, "--conf", "0.1"]
    track = [TRACK, "--track-thresh", "0.3", "--new-track-thresh", "0.35"]
    return run_pipeline(tmp_path, sources, [detect, track, [SINK]])


def test_tracks_flow_from_source_to_sink(tmp_path: Path, shm_name: str) -> None:
    src = source(shm_name, "--lavfi", GRAY_RAMP, "--frames", "30", "--pool-size", "4")
    lines, codes, pipeline = _tracked(tmp_path, [src])

    assert codes == [0, 0, 0, 0], [pipeline.stderr(i) for i in range(4)]
    assert [line["frame_id"] for line in lines] == list(range(30))
    for line in lines:
        person, car, small_person = line["detections"]
        # The same id on every frame, and the detector's fields kept
        assert car == {
            "id": "det_1",
            "class": "car",
            "score": 0.4,
            "bbox": [16, 8, 48, 40],
            "track_id": 1,
        }
        # On the car's box but doubtful, and under --low-thresh: no track
        assert person["class"] == small_person["class"] == "person"
        assert "track_id" not in person and "track_id" not in small_person
    assert not shm_path(shm_name).exists()


def test_each_source_gets_its_own_tracks(tmp_path: Path, shm_name: str) -> None:
    second = shm_name + "_cam2"
    try:
        sources = [
            source(
                shm_name, "--lavfi", GRAY_RAMP, "--frames", "20", "--pool-size", "3"
            ),
            source(second, "--lavfi", GRAY_RAMP, "--frames", "20", "--pool-size", "3"),
        ]
        lines, codes, pipeline = _tracked(tmp_path, sources)

        assert codes == [0, 0, 0, 0, 0], [pipeline.stderr(i) for i in range(5)]
        ids: dict[str, set[int]] = {}
        for line in lines:
            (car,) = [d for d in line["detections"] if d["class"] == "car"]
            ids.setdefault(line["memory"]["shm_name"], set()).add(car["track_id"])
        # The same box in both cameras: two objects, one id each, on every frame
        assert set(ids) == {shm_name, second}
        assert sorted(next(iter(s)) for s in ids.values()) == [1, 2]
        assert all(len(s) == 1 for s in ids.values())
        assert len(lines) == 40
        assert not shm_path(second).exists()
    finally:
        shm_path(second).unlink(missing_ok=True)


def _down_camera(camera_id: str) -> dict[str, Any]:
    """A camera 5 m above (0, 0), looking down, with 64x48 frames: the tiny
    model's car, at the center of the frame, is at (0, 0)."""
    return {
        "type": "camera",
        "id": camera_id,
        "attributes": [
            {"name": "frameWidth", "value": "64"},
            {"name": "frameHeight", "value": "48"},
        ],
        "intrinsicMatrix": [[50, 0, 32], [0, 50, 24], [0, 0, 1]],
        "extrinsicMatrix": [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 5]],
    }


def test_calibrated_cameras_share_their_tracks_on_the_floor(
    tmp_path: Path, shm_name: str
) -> None:
    # Each arena is named after its camera. The second source stops first: the
    # lines of the first one stop waiting for it, though they hold all its slots
    names = [shm_name, shm_name + "_cam2"]
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        json.dumps({"sensors": [_down_camera(n.lstrip("/")) for n in names]})
    )
    try:
        sources = [
            source(name, "--lavfi", GRAY_RAMP, "--frames", frames, "--pool-size", "3")
            for name, frames in zip(names, ["20", "10"])
        ]
        model = tiny_detector_onnx(tmp_path / "tiny.onnx")
        detect = [DETECT, "--onnx", model]
        track = [TRACK, "--calibration", str(calibration), "--height", "car=1.5"]
        lines, codes, pipeline = run_pipeline(
            tmp_path, sources, [detect, track, [SINK]]
        )

        assert codes == [0, 0, 0, 0, 0], [pipeline.stderr(i) for i in range(5)]
        assert len(lines) == 30
        cars = [d for line in lines for d in line["detections"] if d["class"] == "car"]
        # One object, the same in both cameras: its id on its third frame
        assert [car.get("track_id") for car in cars] == [None, None] + [1] * 28
        assert all(car["world"] == [0.0, 0.0] for car in cars)
        for name in names:
            ids = [
                line["frame_id"] for line in lines if line["memory"]["shm_name"] == name
            ]
            assert ids == sorted(ids)
        assert not any(shm_path(name).exists() for name in names)
    finally:
        for name in names:
            shm_path(name).unlink(missing_ok=True)


def test_floor_tracks_learn_how_objects_look_from_vpipe_reid(
    tmp_path: Path, shm_name: str
) -> None:
    names = [shm_name, shm_name + "_cam2"]
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        json.dumps({"sensors": [_down_camera(n.lstrip("/")) for n in names]})
    )
    try:
        sources = [
            source(name, "--lavfi", GRAY_RAMP, "--frames", "10", "--pool-size", "3")
            for name in names
        ]
        detect = [DETECT, "--onnx", tiny_detector_onnx(tmp_path / "tiny.onnx")]
        model = tiny_classifier_onnx(tmp_path / "reid.onnx", softmax=False)
        reid = [REID, "--onnx", model, "--on", "car", "--batch", "1"]
        track = [
            *[TRACK, "--calibration", str(calibration), "--height", "car=1.5"],
            "--reid",
        ]
        lines, codes, pipeline = run_pipeline(
            tmp_path, sources, [detect, reid, track, [SINK]]
        )

        assert codes == [0] * 6, [pipeline.stderr(i) for i in range(6)]
        assert len(lines) == 20
        cars = [d for line in lines for d in line["detections"] if d["class"] == "car"]
        # One object, the same in both cameras, which keeps its embedding
        assert [car.get("track_id") for car in cars] == [None, None] + [1] * 18
        assert all(len(car["attributes"]["reid"]) == 3 for car in cars)
        assert not any(shm_path(name).exists() for name in names)
    finally:
        for name in names:
            shm_path(name).unlink(missing_ok=True)
