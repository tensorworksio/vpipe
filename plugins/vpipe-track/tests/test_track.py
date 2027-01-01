"""vpipe-track, on JSON lines: track ids per source, frame ids, bad lines, children
attached to their parent, options."""

import subprocess
import sys
from collections.abc import Iterator
from typing import Any

import pytest

from vpipe import Detection, ProtocolError, check_detection
from vpipe_track import TrackPlugin, attach

from helpers import check_golden


def box(x: float, y: float = 100, size: float = 40) -> list[float]:
    return [x, y, x + size, y + size]


def line(frame_id: int | None, detections: list[dict[str, Any]], shm_name: str = "/cam1") -> dict[str, Any]:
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


def track(plugin: TrackPlugin, meta: dict[str, Any]) -> dict[str, Any]:
    """The line out of plugin.process_meta, which passes each line on at once
    without a calibration."""
    out = plugin.process_meta(meta)
    assert isinstance(out, dict)
    return out


def track_ids(meta: dict[str, Any]) -> list[int | None]:
    # What the plugin writes follows the protocol
    return [check_detection(d).get("track_id") for d in meta["detections"]]


@pytest.fixture
def plugin() -> Iterator[TrackPlugin]:
    yield TrackPlugin()


def test_the_plugin_adds_track_ids_and_keeps_the_rest(plugin: TrackPlugin) -> None:
    for n in range(3):
        meta = track(plugin, line(n, [detection(10 + 5 * n, id="d")]))
        assert track_ids(meta) == [1]
        assert meta["detections"][0]["id"] == "d"
        assert meta["detections"][0]["bbox"] == box(10 + 5 * n), "boxes stay as they are"
        assert meta["custom"] == {"kept": True}


def test_a_line_without_detections_is_an_empty_frame(plugin: TrackPlugin) -> None:
    track(plugin, line(0, [detection(10)]))
    meta = line(1, [])
    del meta["detections"]
    assert "detections" not in track(plugin, meta)
    assert track_ids(track(plugin, line(2, [detection(12)]))) == [1]


def test_an_untracked_detection_loses_an_older_track_id(plugin: TrackPlugin) -> None:
    meta = track(plugin, line(0, [detection(10, score=0.3, track_id=9)]))
    assert "track_id" not in meta["detections"][0]


def test_each_source_has_its_own_tracks_and_unique_ids(plugin: TrackPlugin) -> None:
    for n in range(3):
        cam1 = track(plugin, line(n, [detection(10)], "/cam1"))
        # The same box in another camera is another object
        cam2 = track(plugin, line(n, [detection(10)], "/cam2"))
        assert (track_ids(cam1), track_ids(cam2)) == ([1], [2])


def test_frame_ids_count_the_frames_the_source_skipped(plugin: TrackPlugin) -> None:
    for n in [0, 1, 2, 3, 6, 9, 12]:
        # 20 px boxes moving 10 px per frame: see test_skipped_frames_are_predicted
        d = {"class": "car", "score": 0.9, "bbox": box(10 * n, size=20)}
        assert track_ids(track(plugin, line(n, [d]))) == [1]


def test_lines_without_frame_id_are_counted(plugin: TrackPlugin) -> None:
    for n in range(3):
        meta = track(plugin, line(None, [detection(10 + 5 * n)]))
        assert track_ids(meta) == [1]


def test_a_source_that_starts_over_starts_new_tracks(
    plugin: TrackPlugin, capsys: pytest.CaptureFixture[str]
) -> None:
    for n in range(3):
        track(plugin, line(100 + n, [detection(10)]))
    # A new source with the same arena name: its frame ids start from 0 again
    assert track_ids(track(plugin, line(0, [detection(10)]))) == [2]
    assert "/cam1: frame 0 after frame 102, its tracks start over" in (capsys.readouterr().err)


def test_a_bad_detection_fails_the_line_and_leaves_the_tracks(
    plugin: TrackPlugin,
) -> None:
    track(plugin, line(0, [detection(10)]))
    with pytest.raises(ProtocolError, match="score is missing"):
        track(plugin, line(1, [detection(12), {"class": "car"}]))
    with pytest.raises(ProtocolError, match="detections is not a list"):
        meta = line(1, [])
        meta["detections"] = {}
        track(plugin, meta)
    # The failed lines didn't move frame 1 forward
    assert track_ids(track(plugin, line(1, [detection(12)]))) == [1]


def test_a_line_without_memory_passes_on_unchanged(plugin: TrackPlugin) -> None:
    alert = {"alert": "a car", "detections": [detection(10)]}
    assert track(plugin, dict(alert)) == alert
    # It started no source's tracks
    assert plugin._trackers == {}


@pytest.mark.parametrize(
    ("memory", "error"),
    [
        ([1], "memory is missing or not an object"),
        ({"slot_id": 0}, "memory.shm_name is missing or not a string"),
    ],
)
def test_a_bad_memory_fails_the_line(plugin: TrackPlugin, memory: object, error: str) -> None:
    meta = line(0, [detection(10)])
    meta["memory"] = memory
    with pytest.raises(ProtocolError, match=error):
        track(plugin, meta)


def test_the_plugin_reads_only_the_json() -> None:
    # Before the sink or after it: no arena, no slot
    plugin = TrackPlugin.from_argv([])
    meta = track(plugin, line(0, [detection(10)], "/vpipe_test_gone"))
    assert meta["detections"][0]["bbox"] == box(10)
    assert plugin._arenas == {}


def test_a_child_gets_the_track_id_of_the_parent_that_holds_its_center() -> None:
    plugin = TrackPlugin(attach={"plate": ["car", "bus"]})
    car = {"class": "car", "score": 0.9, "bbox": [0, 0, 100, 60]}
    bus = {"class": "bus", "score": 0.9, "bbox": [300, 0, 500, 200]}
    # Its center is in the car: the parent of a child needn't hold all of it
    plate = {"class": "plate", "score": 0.9, "bbox": [80, 40, 110, 50]}
    person = {"class": "person", "score": 0.9, "bbox": [10, 10, 20, 50]}
    for n in range(2):
        meta = track(plugin, line(n, [car, bus, plate, person]))
    detections = [check_detection(d) for d in meta["detections"]]
    assert [d.get("track_id") for d in detections] == [1, 2, 3, 4]
    assert [d.get("parent_track_id") for d in detections] == [None, None, 1, None]


def test_a_child_belongs_to_the_smallest_parent_around_it() -> None:
    def car(x1: float, x2: float, track_id: int) -> Detection:
        return check_detection(
            {
                "class": "car",
                "score": 0.9,
                "bbox": [x1, 0, x2, 100],
                "track_id": track_id,
            }
        )

    plate = check_detection({"class": "plate", "score": 0.9, "bbox": [45, 45, 55, 55]})
    detections = [car(0, 200, 1), car(40, 60, 2), car(0, 100, 3), plate]
    attach(detections, {"plate": {"car"}})
    assert plate.get("parent_track_id") == 2


def test_only_a_tracked_parent_of_a_listed_class_takes_a_child() -> None:
    plate = check_detection({"class": "plate", "score": 0.9, "bbox": [45, 45, 55, 55], "parent_track_id": 9})
    around = {"score": 0.9, "bbox": [0, 0, 100, 100]}
    untracked_car = check_detection({"class": "car", **around})
    tracked_person = check_detection({"class": "person", **around, "track_id": 5})
    attach([untracked_car, tracked_person, plate], {"plate": {"car"}})
    # The parent_track_id it came with was from an earlier tracker
    assert "parent_track_id" not in plate
    # Without --attach, every parent_track_id goes too
    plate["parent_track_id"] = 9
    attach([plate], {})
    assert "parent_track_id" not in plate


def test_options_are_checked() -> None:
    plugin = TrackPlugin.from_argv(["--track-thresh", "0.3", "--track-buffer", "5"])
    assert (plugin.track_thresh, plugin.track_buffer) == (0.3, 5)
    assert plugin.attach == {}
    plugin = TrackPlugin.from_argv(
        ["--attach", "plate:car,bus", "--attach", "plate:truck", "--attach", "a:b"]
    )
    assert plugin.attach == {"plate": {"car", "bus", "truck"}, "a": {"b"}}
    for argv, error in [
        (["--track-thresh", "1.5"], "--track-thresh: 1.5 is not between 0 and 1"),
        (["--track-buffer", "0"], "--track-buffer: 0 is not a positive integer"),
        (["--attach", "plate"], "--attach: plate is not CHILD:PARENT[,PARENT...]"),
        (["--attach", ":car"], "--attach: :car is not CHILD:PARENT[,PARENT...]"),
        (["--attach", "plate:"], "--attach: plate: is not CHILD:PARENT[,PARENT...]"),
        (["--attach", "a:b,,c"], "--attach: a:b,,c is not CHILD:PARENT[,PARENT...]"),
        (["--attach", "a:b,a"], "--attach: a:b,a: a can't be its own parent"),
    ]:
        result = subprocess.run(
            [sys.executable, "-m", "vpipe_track", *argv],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 2
        assert error in result.stderr


def test_describe_prints_the_golden_file() -> None:
    description = check_golden("vpipe-track")

    # It reads only the JSON, so it can't drop a line, and no option is required
    assert description["reads"] == "meta"
    options = {option["name"]: option for option in description["options"]}
    assert options["on-error"]["choices"] == ["pass", "raise"]
    assert not any(option["required"] for option in options.values())
    assert (options["attach"]["repeatable"], options["attach"]["type_name"]) == (True, "_attachment")
    assert options["time"]["choices"] == ["pts_ns", "timestamp_ns"]
