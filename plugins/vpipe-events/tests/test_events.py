"""vpipe-events, on JSON lines: event lines only, one set of tracks per source, a
source that starts over, bad lines, the end of the input, options.

run() redirects file descriptor 1, which would break pytest's own capture: the
command runs in a subprocess.
"""

import subprocess
import sys
from typing import Any

import orjson
import pytest

from vpipe import ProtocolError, check_event
from vpipe_events import EventsPlugin


def line(
    frame_id: int | None,
    detections: list[dict[str, Any]],
    shm_name: str = "/cam1",
    **extra: Any,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "memory": {"shm_name": shm_name, "slot_id": 0, "shape": [480, 640, 3]},
        "timestamp_ns": 1_000 + (frame_id or 0),
        "detections": detections,
        **extra,
    }
    if frame_id is not None:
        meta["frame_id"] = frame_id
    return meta


def car(track_id: int | None = 1, **extra: Any) -> dict[str, Any]:
    detection: dict[str, Any] = {"class": "car", "score": 0.9, "bbox": [0, 0, 9, 9]}
    if track_id is not None:
        detection["track_id"] = track_id
    return {**detection, **extra}


def kinds(events: list[dict[str, Any]]) -> list[tuple[str, int]]:
    for event in events:
        check_event(event)
    return [(event["event"], event["track_id"]) for event in events]


@pytest.fixture
def plugin() -> EventsPlugin:
    return EventsPlugin(end_after=1, min_votes=2)


def test_frame_lines_become_events_of_their_source(plugin: EventsPlugin) -> None:
    [start] = plugin.process_line(line(7, [car()], pts_ns=280_000_000))
    assert start == {
        "event": "track_start",
        "source": "/cam1",
        "frame_id": 7,
        "timestamp_ns": 1_007,
        "pts_ns": 280_000_000,
        "track_id": 1,
        "class": "car",
        "score": 0.9,
        "bbox": [0, 0, 9, 9],
        "attributes": {},
    }
    # The frame lines stop here
    assert plugin.process_line(line(8, [car()])) == []


def test_each_source_has_its_own_tracks(plugin: EventsPlugin) -> None:
    events = plugin.process_line(line(0, [car(1)], "/cam1"))
    events += plugin.process_line(line(0, [car(2)], "/cam2"))
    # Frames of /cam2 don't age the tracks of /cam1
    for n in range(1, 5):
        events += plugin.process_line(line(n, [car(2)], "/cam2"))
    events += plugin.process_line(line(1, [car(1)], "/cam1"))
    assert kinds(events) == [("track_start", 1), ("track_start", 2)]
    assert [e["source"] for e in plugin.finish()] == ["/cam1", "/cam2"]


def test_lines_without_frame_id_or_timestamp_are_counted(
    plugin: EventsPlugin,
) -> None:
    plugin.process_line(line(None, [car()]))
    meta = line(None, [])
    del meta["timestamp_ns"]
    plugin.process_line(meta)
    # The third line is frame 2: more than --end-after frames since frame 0
    [end] = plugin.process_line(line(None, []))
    assert (end["event"], end["frame_id"], end["frames"]) == ("track_end", 0, 1)


def test_a_source_that_starts_over_ends_its_tracks(
    plugin: EventsPlugin, capsys: pytest.CaptureFixture[str]
) -> None:
    plugin.process_line(line(100, [car(1)]))
    plugin.process_line(line(101, [car(1)]))
    # A new source under the same arena name: its frame ids start from 0 again
    events = plugin.process_line(line(0, [car(1)]))
    assert kinds(events) == [("track_end", 1), ("track_start", 1)]
    assert events[0]["frame_id"] == 101
    assert "/cam1: frame 0 after frame 101, its tracks end" in capsys.readouterr().err


def test_event_lines_pass_through(plugin: EventsPlugin) -> None:
    event = {"event": "alert", "source": "/cam1", "frame_id": 0, "timestamp_ns": 0}
    assert plugin.process_line(event) == [event]


@pytest.mark.parametrize(
    "change, error",
    [
        ({"memory": None}, "memory is missing or not an object"),
        ({"detections": [{"class": "car"}]}, "score is missing"),
        ({"detections": {}}, "detections is not a list"),
        ({"frame_id": -1}, "frame_id is not an unsigned integer"),
        ({"timestamp_ns": "now"}, "timestamp_ns is not an unsigned integer"),
        ({"pts_ns": 1.5}, "pts_ns is not an unsigned integer"),
    ],
)
def test_a_bad_line_fails_and_leaves_the_tracks(
    plugin: EventsPlugin, change: dict[str, Any], error: str
) -> None:
    plugin.process_line(line(5, [car()]))
    with pytest.raises(ProtocolError, match=error):
        plugin.process_line({**line(9, [car(2)]), **change})
    # Frame 9 failed: frame 6 neither starts the source over nor ends a track
    assert plugin.process_line(line(6, [car()])) == []


def run(lines: list[dict[str, Any]], *argv: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-m", "vpipe_events", *argv],
        input=b"".join(orjson.dumps(meta) + b"\n" for meta in lines),
        capture_output=True,
        timeout=60,
    )


def test_the_command_writes_events_and_ends_every_track_at_the_end() -> None:
    plates = [
        {
            **car(2, parent_track_id=1),
            "class": "plate",
            "attributes": {"text": "AB123", "text_score": 0.9},
        }
    ]
    result = run(
        [line(n, [car(1), *plates]) for n in range(3)]
        + [{"memory": "not an object"}]
        + [line(3, [car(1)])],
        "--min-votes",
        "3",
    )
    # A line failed
    assert result.returncode == 1, result.stderr
    events = [orjson.loads(out) for out in result.stdout.splitlines()]
    assert kinds(events) == [
        ("track_start", 1),
        ("track_update", 1),
        ("track_end", 1),
    ]
    assert events[1]["attributes"] == {
        "plate": {"text": "AB123", "text_score": 1.0, "text_votes": 3}
    }
    # The bad line was dropped, and reported
    assert b"memory is missing or not an object" in result.stderr


def test_options_are_checked() -> None:
    plugin = EventsPlugin.from_argv(["--end-after", "0", "--min-votes", "5"])
    assert (plugin.end_after, plugin.min_votes) == (0, 5)
    assert plugin.on_error == "drop"
    for argv, error in [
        (["--end-after", "-1"], b"--end-after: -1 is not a number of frames"),
        (["--min-votes", "0"], b"--min-votes: 0 is not a positive integer"),
    ]:
        result = run([], *argv)
        assert result.returncode == 2
        assert error in result.stderr
