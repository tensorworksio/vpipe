"""vpipe-count, on JSON lines: lines crossed both ways or around their ends, jitter,
zones entered and left, what the zones hold now, children, several sources,
forgotten objects, bad lines, and the command's options."""

import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from vpipe import ProtocolError, check_detection
from vpipe_count import CountPlugin, Line, Places, Zone, anchor

# Frames of 100x200 pixels (width x height)
SHAPE = [200, 100, 3]
# From left to right, half-way down: going down crosses it "in"
LINE = Line("gate", ((0.2, 0.5), (0.8, 0.5)))
# The bottom-right quarter
ZONE = Zone("spot", ((0.5, 0.5), (1, 0.5), (1, 1), (0.5, 1)))


def det(
    track_id: int | None, x: float, y: float, kind: str = "car", **extra: Any
) -> dict[str, Any]:
    """A detection standing at (x, y), relative to the frame: the bottom-center of
    its box."""
    px, py = x * SHAPE[1], y * SHAPE[0]
    detection: dict[str, Any] = {
        "class": kind,
        "score": 0.9,
        "bbox": [px - 5, py - 10, px + 5, py],
        **extra,
    }
    if track_id is not None:
        detection["track_id"] = track_id
    return detection


def line(detections: list[dict[str, Any]], shm_name: str = "/cam1") -> dict[str, Any]:
    return {
        "memory": {"shm_name": shm_name, "slot_id": 0, "shape": SHAPE},
        "detections": detections,
        "custom": {"kept": True},
    }


def counted(meta: dict[str, Any]) -> list[Any]:
    """The `counted` of each detection of a line, checked by the protocol."""
    for detection in meta["detections"]:
        check_detection(detection)
    return [d.get("counted") for d in meta["detections"]]


def walk(
    plugin: CountPlugin, path: Sequence[tuple[float, float]], track_id: int = 1
) -> list[dict[str, Any]]:
    """The lines of one car standing at each point of `path` in turn."""
    return [plugin.process_meta(line([det(track_id, x, y)])) for x, y in path]


def crossings(lines: list[dict[str, Any]]) -> list[tuple[int, Any]]:
    """The frames where the line's one detection was counted, and its `counted`."""
    return [(n, c[0]) for n, meta in enumerate(lines) if (c := counted(meta))[0]]


@pytest.fixture
def plugin() -> CountPlugin:
    return CountPlugin(Places((LINE,), (ZONE,)), min_frames=2)


def test_the_anchor_is_the_bottom_center_of_the_box() -> None:
    assert anchor([10, 20, 30, 80], (100, 200)) == (0.2, 0.4)


def test_a_line_is_crossed_once_the_other_side_held(plugin: CountPlugin) -> None:
    # Down across the line, then back up, at x = 0.3: away from the zone
    ys = [0.4, 0.45, 0.55, 0.6, 0.65, 0.45, 0.4]
    lines = walk(plugin, [(0.3, y) for y in ys])
    gate_in = [{"line": "gate", "direction": "in"}]
    gate_out = [{"line": "gate", "direction": "out"}]
    assert crossings(lines) == [(3, gate_in), (6, gate_out)]
    assert lines[2]["counts"]["gate"] == {"in": {}, "out": {}}
    assert lines[3]["counts"]["gate"] == {"in": {"car": 1}, "out": {}}
    assert lines[6]["counts"] == {
        "gate": {"in": {"car": 1}, "out": {"car": 1}},
        "spot": {"in": {}, "out": {}, "now": {}},
    }
    # The rest of the line is kept
    assert lines[6]["custom"] == {"kept": True}


def test_a_box_that_jitters_on_a_line_crosses_nothing(plugin: CountPlugin) -> None:
    ys = [0.48, 0.52, 0.48, 0.52, 0.49]
    assert crossings(walk(plugin, [(0.3, y) for y in ys])) == []


def test_going_around_the_end_of_a_line_crosses_nothing(plugin: CountPlugin) -> None:
    # Down at x = 0.1, left of the line's first point
    assert crossings(walk(plugin, [(0.1, 0.4), (0.1, 0.6), (0.1, 0.7)])) == []


def test_an_object_seen_first_on_the_in_side_crossed_nothing(
    plugin: CountPlugin,
) -> None:
    assert crossings(walk(plugin, [(0.3, 0.7)] * 4)) == []


def test_a_zone_is_entered_and_left(plugin: CountPlugin) -> None:
    # Down into the zone and back up at x = 0.9, beyond the line's end
    path = [(0.9, 0.3)] * 3 + [(0.9, 0.75)] * 3 + [(0.9, 0.3)] * 2
    lines = walk(plugin, path)
    assert crossings(lines) == [
        (4, [{"zone": "spot", "direction": "in"}]),
        (7, [{"zone": "spot", "direction": "out"}]),
    ]
    assert lines[4]["counts"]["spot"] == {
        "in": {"car": 1},
        "out": {},
        "now": {"car": 1},
    }
    assert lines[7]["counts"]["spot"] == {
        "in": {"car": 1},
        "out": {"car": 1},
        "now": {},
    }


def test_crossing_a_line_into_a_zone_counts_both(plugin: CountPlugin) -> None:
    lines = walk(plugin, [(0.7, 0.4), (0.7, 0.6), (0.7, 0.6)])
    assert counted(lines[2]) == [
        [
            {"line": "gate", "direction": "in"},
            {"zone": "spot", "direction": "in"},
        ]
    ]


def test_an_object_seen_first_in_a_zone_entered_nothing(plugin: CountPlugin) -> None:
    lines = walk(plugin, [(0.75, 0.75)] * 3)
    assert crossings(lines) == []
    # But it is in the zone now
    assert lines[2]["counts"]["spot"]["now"] == {"car": 1}


def test_now_counts_every_object_in_the_zone_on_this_frame(
    plugin: CountPlugin,
) -> None:
    detections = [
        det(1, 0.6, 0.6),
        # Untracked: in `now` only
        det(None, 0.7, 0.7),
        det(2, 0.8, 0.8, "person"),
        # Outside the zone
        det(3, 0.2, 0.2),
        # A plate in car 1: its car counts for it
        det(4, 0.6, 0.6, "plate", parent_track_id=1),
    ]
    meta = plugin.process_meta(line(detections))
    assert meta["counts"]["spot"]["now"] == {"car": 2, "person": 1}
    # A track lost in the zone is gone from `now` on the next frame
    meta = plugin.process_meta(line([]))
    assert meta["counts"]["spot"]["now"] == {}


def test_children_count_nothing(plugin: CountPlugin) -> None:
    ys = [0.4, 0.45, 0.55, 0.6, 0.65]
    lines = [
        plugin.process_meta(
            line([det(1, 0.3, 0.4), det(2, 0.3, y, "plate", parent_track_id=1)])
        )
        for y in ys
    ]
    assert all(counted(meta) == [None, None] for meta in lines)
    assert lines[-1]["counts"]["gate"] == {"in": {}, "out": {}}


def test_untracked_objects_cross_nothing(plugin: CountPlugin) -> None:
    lines = [
        plugin.process_meta(line([det(None, 0.3, y)])) for y in (0.4, 0.6, 0.6, 0.6)
    ]
    assert lines[-1]["counts"]["gate"] == {"in": {}, "out": {}}


def test_counted_is_only_on_the_frame_of_the_count(plugin: CountPlugin) -> None:
    lines = walk(plugin, [(0.3, 0.4), (0.3, 0.6), (0.3, 0.6)])
    assert counted(lines[2]) != [None]
    # A `counted` that came with the line is someone else's, and stale
    meta = plugin.process_meta(line([det(1, 0.3, 0.6, counted=[{"line": "x"}])]))
    assert counted(meta) == [None]


def test_the_class_of_the_crossing_frame_counts(plugin: CountPlugin) -> None:
    for y, kind in [(0.4, "car"), (0.6, "truck"), (0.6, "truck")]:
        meta = plugin.process_meta(line([det(1, 0.3, y, kind)]))
    assert meta["counts"]["gate"]["in"] == {"truck": 1}


def test_each_source_has_its_own_counts_and_places() -> None:
    cam2_line = Line("cam2_only", ((0, 0.5), (1, 0.5)), source="/cam2")
    plugin = CountPlugin(Places((LINE, cam2_line), ()), min_frames=1)
    for y in (0.4, 0.6):
        cam1 = plugin.process_meta(line([det(1, 0.3, y)], "/cam1"))
        cam2 = plugin.process_meta(line([det(2, 0.3, y)], "/cam2"))
    assert cam1["counts"] == {"gate": {"in": {"car": 1}, "out": {}}}
    assert cam2["counts"] == {
        "gate": {"in": {"car": 1}, "out": {}},
        "cam2_only": {"in": {"car": 1}, "out": {}},
    }


def test_an_object_unseen_for_long_is_forgotten() -> None:
    plugin = CountPlugin(Places((LINE,), ()), min_frames=1, forget_after=3)
    plugin.process_meta(line([det(1, 0.3, 0.4)]))
    for _ in range(3):
        plugin.process_meta(line([]))
    # Still known: seen 3 frames ago, it crosses
    assert counted(plugin.process_meta(line([det(1, 0.3, 0.6)]))) != [None]
    for _ in range(4):
        plugin.process_meta(line([]))
    # Forgotten after 4 frames unseen: its first frame again, it crosses nothing
    assert counted(plugin.process_meta(line([det(1, 0.3, 0.4)]))) == [None]


def test_one_frame_is_enough_with_min_frames_1() -> None:
    plugin = CountPlugin(Places((LINE,), ()), min_frames=1)
    lines = walk(plugin, [(0.3, 0.4), (0.3, 0.6)])
    assert crossings(lines) == [(1, [{"line": "gate", "direction": "in"}])]


def test_a_line_without_memory_passes_unchanged(plugin: CountPlugin) -> None:
    alert = {"alert": "hello", "detections": "not even a list"}
    assert plugin.process_meta(dict(alert)) == alert


def test_a_line_without_detections_is_an_empty_frame(plugin: CountPlugin) -> None:
    meta = line([])
    del meta["detections"]
    assert plugin.process_meta(meta)["counts"]["spot"]["now"] == {}


@pytest.mark.parametrize(
    "change, error",
    [
        (lambda m: m.update(detections={}), "detections is not a list"),
        (
            lambda m: m["detections"].append({"class": "car"}),
            "score is missing or not a number between 0 and 1",
        ),
        (
            lambda m: m["memory"].update(shape=[100, 3]),
            "memory.shape must be [height, width, channels], all positive integers",
        ),
    ],
)
def test_a_bad_line_fails_and_counts_nothing(
    plugin: CountPlugin, change: Any, error: str
) -> None:
    walk(plugin, [(0.3, 0.4), (0.3, 0.6)])
    meta = line([det(1, 0.3, 0.6)])
    change(meta)
    with pytest.raises(ProtocolError, match=re.escape(error)):
        plugin.process_meta(meta)
    # The bad line didn't confirm the crossing: the next good one does
    assert counted(plugin.process_meta(line([det(1, 0.3, 0.6)]))) != [None]


def test_the_command_reads_its_file_and_options(tmp_path: Path) -> None:
    path = tmp_path / "places.toml"
    path.write_text('[[line]]\nname = "gate"\npoints = [[0.2, 0.5], [0.8, 0.5]]\n')
    plugin = CountPlugin.from_argv([str(path), "--min-frames", "5"])
    assert plugin.places == Places((LINE,), ())
    assert plugin.min_frames == 5


@pytest.mark.parametrize(
    "argv, error",
    [
        ([], "the following arguments are required: FILE"),
        (["missing.toml"], "argument FILE: missing.toml: "),
        (["{places}", "--min-frames", "0"], "0 is not a positive integer"),
        (["{bad}"], 'unknown key "dwell"'),
    ],
)
def test_bad_options_are_usage_errors(
    tmp_path: Path, argv: list[str], error: str
) -> None:
    places, bad = tmp_path / "places.toml", tmp_path / "bad.toml"
    places.write_text("")
    bad.write_text(
        '[[zone]]\nname = "z"\npoints = [[0, 0], [1, 0], [1, 1]]\ndwell = 3\n'
    )
    argv = [a.format(places=places, bad=bad) for a in argv]
    result = subprocess.run(
        [sys.executable, "-m", "vpipe_count", *argv],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert result.returncode == 2
    assert error in result.stderr
