"""vpipe-track, on JSON lines: track ids per source, frame ids, bad lines, options."""

import subprocess
import sys
from collections.abc import Iterator
from typing import Any

import pytest

from vpipe import ProtocolError, check_detection
from vpipe_track import TrackPlugin


def box(x: float, y: float = 100, size: float = 40) -> list[float]:
    return [x, y, x + size, y + size]


def line(
    frame_id: int | None, detections: list[dict[str, Any]], shm_name: str = "/cam1"
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "memory": {"shm_name": shm_name, "slot_id": 0, "shape": [1, 1, 3]},
        "detections": detections,
        "custom": {"kept": True},
    }
    if frame_id is not None:
        meta["frame_id"] = frame_id
    return meta


def detection(x: float, score: float = 0.9, **extra: Any) -> dict[str, Any]:
    return {"class": "car", "score": score, "bbox": box(x), **extra}


def track_ids(meta: dict[str, Any]) -> list[int | None]:
    # What the plugin writes follows the protocol
    return [check_detection(d).get("track_id") for d in meta["detections"]]


@pytest.fixture
def plugin() -> Iterator[TrackPlugin]:
    yield TrackPlugin()


def test_the_plugin_adds_track_ids_and_keeps_the_rest(plugin: TrackPlugin) -> None:
    for n in range(3):
        meta = plugin.process_meta(line(n, [detection(10 + 5 * n, id="d")]))
        assert track_ids(meta) == [1]
        assert meta["detections"][0]["id"] == "d"
        assert meta["detections"][0]["bbox"] == box(
            10 + 5 * n
        ), "boxes stay as they are"
        assert meta["custom"] == {"kept": True}


def test_a_line_without_detections_is_an_empty_frame(plugin: TrackPlugin) -> None:
    plugin.process_meta(line(0, [detection(10)]))
    meta = line(1, [])
    del meta["detections"]
    assert "detections" not in plugin.process_meta(meta)
    assert track_ids(plugin.process_meta(line(2, [detection(12)]))) == [1]


def test_an_untracked_detection_loses_an_older_track_id(plugin: TrackPlugin) -> None:
    meta = plugin.process_meta(line(0, [detection(10, score=0.3, track_id=9)]))
    assert "track_id" not in meta["detections"][0]


def test_each_source_has_its_own_tracks_and_unique_ids(plugin: TrackPlugin) -> None:
    for n in range(3):
        cam1 = plugin.process_meta(line(n, [detection(10)], "/cam1"))
        # The same box in another camera is another object
        cam2 = plugin.process_meta(line(n, [detection(10)], "/cam2"))
        assert (track_ids(cam1), track_ids(cam2)) == ([1], [2])


def test_frame_ids_count_the_frames_the_source_skipped(plugin: TrackPlugin) -> None:
    for n in [0, 1, 2, 3, 6, 9, 12]:
        # 20 px boxes moving 10 px per frame: see test_skipped_frames_are_predicted
        d = {"class": "car", "score": 0.9, "bbox": box(10 * n, size=20)}
        assert track_ids(plugin.process_meta(line(n, [d]))) == [1]


def test_lines_without_frame_id_are_counted(plugin: TrackPlugin) -> None:
    for n in range(3):
        meta = plugin.process_meta(line(None, [detection(10 + 5 * n)]))
        assert track_ids(meta) == [1]


def test_a_source_that_starts_over_starts_new_tracks(
    plugin: TrackPlugin, capsys: pytest.CaptureFixture[str]
) -> None:
    for n in range(3):
        plugin.process_meta(line(100 + n, [detection(10)]))
    # A new source with the same arena name: its frame ids start from 0 again
    assert track_ids(plugin.process_meta(line(0, [detection(10)]))) == [2]
    assert "/cam1: frame 0 after frame 102, its tracks start over" in (
        capsys.readouterr().err
    )


def test_a_bad_detection_fails_the_line_and_leaves_the_tracks(
    plugin: TrackPlugin,
) -> None:
    plugin.process_meta(line(0, [detection(10)]))
    with pytest.raises(ProtocolError, match="score is missing"):
        plugin.process_meta(line(1, [detection(12), {"class": "car"}]))
    with pytest.raises(ProtocolError, match="detections is not a list"):
        meta = line(1, [])
        meta["detections"] = {}
        plugin.process_meta(meta)
    # The failed lines didn't move frame 1 forward
    assert track_ids(plugin.process_meta(line(1, [detection(12)]))) == [1]


def test_a_line_without_memory_passes_on_unchanged(plugin: TrackPlugin) -> None:
    alert = {"alert": "a car", "detections": [detection(10)]}
    assert plugin.process_meta(dict(alert)) == alert
    # It started no source's tracks
    assert plugin._trackers == {}


@pytest.mark.parametrize(
    ("memory", "error"),
    [
        ([1], "memory is missing or not an object"),
        ({"slot_id": 0}, "memory.shm_name is missing or not a string"),
    ],
)
def test_a_bad_memory_fails_the_line(
    plugin: TrackPlugin, memory: object, error: str
) -> None:
    meta = line(0, [detection(10)])
    meta["memory"] = memory
    with pytest.raises(ProtocolError, match=error):
        plugin.process_meta(meta)


def test_the_plugin_reads_only_the_json() -> None:
    # Before the sink or after it: no arena, no slot
    plugin = TrackPlugin.from_argv([])
    meta = plugin.process_meta(line(0, [detection(10)], "/vpipe_test_gone"))
    assert meta["detections"][0]["bbox"] == box(10)
    assert plugin._arenas == {}


def test_options_are_checked() -> None:
    plugin = TrackPlugin.from_argv(["--track-thresh", "0.3", "--track-buffer", "5"])
    assert (plugin.track_thresh, plugin.track_buffer) == (0.3, 5)
    for argv, error in [
        (["--track-thresh", "1.5"], "--track-thresh: 1.5 is not between 0 and 1"),
        (["--track-buffer", "0"], "--track-buffer: 0 is not a positive integer"),
    ]:
        result = subprocess.run(
            [sys.executable, "-m", "vpipe_track", *argv],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 2
        assert error in result.stderr
