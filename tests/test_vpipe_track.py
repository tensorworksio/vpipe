"""vpipe-track after vpipe-detect: one id per object, on every frame of its source."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vpipe import shm_path

from conftest import (
    DETECT,
    GRAY_RAMP,
    SINK,
    TRACK,
    Pipeline,
    run_pipeline,
    source,
)
from helpers import tiny_detector_onnx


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
