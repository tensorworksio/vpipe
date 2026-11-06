"""vpipe-track: ByteTrack on synthetic boxes, and the plugin on JSON lines."""

import itertools
import subprocess
import sys
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from vpipe import ProtocolError, check_detection
from vpipe.plugins.bytetrack import (
    ByteTracker,
    KalmanFilter,
    boxes_to_xyah,
    iou,
    linear_assignment,
    xyah_to_box,
)
from vpipe.plugins.track import TrackPlugin

FRAME = np.zeros((1, 1, 3), dtype=np.uint8)  # the plugin never reads pixels


def box(x: float, y: float = 100, size: float = 40) -> list[float]:
    return [x, y, x + size, y + size]


def tracker(**options: Any) -> ByteTracker:
    return ByteTracker(itertools.count(1), **options)


def update(
    t: ByteTracker, frame: int, boxes: list[list[float]], score: float = 0.9
) -> list[int | None]:
    array = np.array(boxes, dtype=np.float64).reshape(-1, 4)
    return t.update(array, np.full(len(boxes), score), frame)


def test_boxes_convert_to_the_filter_s_state_and_back() -> None:
    boxes = np.array([[10.0, 20.0, 50.0, 100.0]])
    xyah = boxes_to_xyah(boxes)
    assert xyah.tolist() == [[30.0, 60.0, 0.5, 80.0]]
    assert xyah_to_box(xyah[0]).tolist() == boxes[0].tolist()
    # A box without height keeps a finite aspect ratio
    assert np.isfinite(boxes_to_xyah(np.array([[0.0, 5.0, 10.0, 5.0]]))).all()


def test_iou() -> None:
    a = np.array([[0.0, 0, 10, 10]])
    b = np.array([[0.0, 0, 10, 10], [5.0, 0, 15, 10], [20.0, 20, 30, 30]])
    assert iou(a, b).tolist() == [[1.0, pytest.approx(1 / 3), 0.0]]
    assert iou(a, np.zeros((0, 4))).shape == (1, 0)
    # An empty box overlaps nothing, without dividing by zero
    assert iou(np.array([[1.0, 1, 1, 1]]), np.array([[1.0, 1, 1, 1]])).tolist() == [
        [0.0]
    ]


def test_an_assignment_leaves_pairs_over_the_limit_unmatched() -> None:
    cost = np.array([[0.1, 0.9], [0.9, 0.2]])
    assert linear_assignment(cost, 0.8) == ([(0, 0), (1, 1)], [], [])
    assert linear_assignment(cost, 0.15) == ([(0, 0)], [1], [1])
    assert linear_assignment(np.zeros((0, 2)), 0.8) == ([], [], [0, 1])
    assert linear_assignment(np.zeros((2, 0)), 0.8) == ([], [0, 1], [])


def test_an_assignment_may_leave_two_rows_unmatched_for_a_better_pair() -> None:
    # Two pairs at 0.75 cost 1.5; one at 0.1, with a row and a column unmatched at
    # 0.4 each, costs 0.9. Like lap.lapjv's cost_limit, the second one wins.
    cost = np.array([[0.75, 0.1], [0.9, 0.75]])
    assert linear_assignment(cost, 0.8) == ([(0, 1)], [1], [0])


def test_the_filter_learns_a_constant_velocity() -> None:
    kalman = KalmanFilter()
    mean, cov = kalman.initiate(boxes_to_xyah(np.array([box(0)]))[0])
    for x in range(5, 105, 5):
        mean, cov = kalman.predict(mean, cov)
        mean, cov = kalman.update(mean, cov, boxes_to_xyah(np.array([box(x)]))[0])
    assert mean[4] == pytest.approx(5, abs=0.5)  # pixels per frame along x
    mean, _ = kalman.predict(mean, cov)
    assert xyah_to_box(mean)[0] == pytest.approx(105, abs=1)


def test_an_object_keeps_its_id_while_it_moves() -> None:
    t = tracker()
    ids = [update(t, n, [box(10 + 8 * n)]) for n in range(30)]
    # Confirmed at once on the tracker's first frame
    assert ids == [[1]] * 30


def test_a_new_object_gets_its_id_on_its_second_frame() -> None:
    t = tracker()
    update(t, 0, [box(10)])
    assert update(t, 1, [box(12), box(300)]) == [1, None]
    assert update(t, 2, [box(14), box(302)]) == [1, 2]
    # Ids count up without gaps: a detection seen once gets none
    assert update(t, 3, [box(16), box(304), box(600)]) == [1, 2, None]
    assert update(t, 4, [box(18), box(306)]) == [1, 2]
    assert update(t, 5, [box(20), box(308), box(900)]) == [1, 2, None]
    assert update(t, 6, [box(22), box(310), box(902)]) == [1, 2, 3]


def test_two_objects_keep_their_own_ids() -> None:
    t = tracker()
    for n in range(20):
        # Listed in either order: the ids follow the boxes, not their position
        boxes = [box(10 + 5 * n), box(400 - 5 * n, y=300)]
        ids = update(t, n, boxes[::-1] if n % 2 else boxes)
        assert ids == ([2, 1] if n % 2 else [1, 2])


def test_low_score_detections_keep_a_track_alive() -> None:
    t = tracker()
    for n in range(5):
        assert update(t, n, [box(10 + 5 * n)]) == [1]
    # Blurred frames: scored under --track-thresh, they still extend the track
    for n in range(5, 10):
        assert update(t, n, [box(10 + 5 * n)], score=0.3) == [1]
    # Under --low-thresh, they are ignored: the object is lost, then found again
    assert update(t, 10, [box(60)], score=0.05) == [None]
    assert update(t, 11, [box(65)]) == [1]


def test_a_low_score_detection_does_not_start_a_track() -> None:
    t = tracker()
    for n in range(5):
        assert update(t, n, [box(10)], score=0.55) == [None]


def test_an_occluded_object_gets_its_id_back_within_the_buffer() -> None:
    t = tracker(track_buffer=10)
    for n in range(10):
        update(t, n, [box(10 + 5 * n)])
    # Hidden for 8 frames: the filter keeps moving it, and finds it again
    for n in range(10, 18):
        assert update(t, n, []) == []
    assert update(t, 18, [box(10 + 5 * 18)]) == [1]


def test_an_object_lost_for_longer_than_the_buffer_gets_a_new_id() -> None:
    t = tracker(track_buffer=10)
    for n in range(10):
        update(t, n, [box(10)])
    for n in range(10, 22):
        update(t, n, [])
    assert update(t, 22, [box(10)]) == [None]
    assert update(t, 23, [box(10)]) == [2]


def test_skipped_frames_are_predicted() -> None:
    # A small, fast box: 20 px wide, 10 px per frame. Frames 12, 15, 18, ... arrive
    # (the source skipped the others): it moves 30 px between them, so without a
    # prediction of every missing frame the boxes wouldn't even overlap.
    t = tracker()
    for n in range(12):
        assert update(t, n, [box(10 * n, size=20)]) == [1]
    for n in range(12, 40, 3):
        assert update(t, n, [box(10 * n, size=20)]) == [1], f"frame {n}"


def test_frames_must_move_forward() -> None:
    t = tracker()
    update(t, 5, [box(10)])
    with pytest.raises(ValueError, match="frame 5 comes after frame 5"):
        update(t, 5, [box(10)])


# The plugin, on JSON lines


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
        meta = plugin.process_frame(FRAME, line(n, [detection(10 + 5 * n, id="d")]))
        assert track_ids(meta) == [1]
        assert meta["detections"][0]["id"] == "d"
        assert meta["detections"][0]["bbox"] == box(
            10 + 5 * n
        ), "boxes stay as they are"
        assert meta["custom"] == {"kept": True}


def test_a_line_without_detections_is_an_empty_frame(plugin: TrackPlugin) -> None:
    plugin.process_frame(FRAME, line(0, [detection(10)]))
    meta = line(1, [])
    del meta["detections"]
    assert "detections" not in plugin.process_frame(FRAME, meta)
    assert track_ids(plugin.process_frame(FRAME, line(2, [detection(12)]))) == [1]


def test_an_untracked_detection_loses_an_older_track_id(plugin: TrackPlugin) -> None:
    meta = plugin.process_frame(FRAME, line(0, [detection(10, score=0.3, track_id=9)]))
    assert "track_id" not in meta["detections"][0]


def test_each_source_has_its_own_tracks_and_unique_ids(plugin: TrackPlugin) -> None:
    for n in range(3):
        cam1 = plugin.process_frame(FRAME, line(n, [detection(10)], "/cam1"))
        # The same box in another camera is another object
        cam2 = plugin.process_frame(FRAME, line(n, [detection(10)], "/cam2"))
        assert (track_ids(cam1), track_ids(cam2)) == ([1], [2])


def test_frame_ids_count_the_frames_the_source_skipped(plugin: TrackPlugin) -> None:
    for n in [0, 1, 2, 3, 6, 9, 12]:
        # 20 px boxes moving 10 px per frame: see test_skipped_frames_are_predicted
        d = {"class": "car", "score": 0.9, "bbox": box(10 * n, size=20)}
        assert track_ids(plugin.process_frame(FRAME, line(n, [d]))) == [1]


def test_lines_without_frame_id_are_counted(plugin: TrackPlugin) -> None:
    for n in range(3):
        meta = plugin.process_frame(FRAME, line(None, [detection(10 + 5 * n)]))
        assert track_ids(meta) == [1]


def test_a_source_that_starts_over_starts_new_tracks(
    plugin: TrackPlugin, capsys: pytest.CaptureFixture[str]
) -> None:
    for n in range(3):
        plugin.process_frame(FRAME, line(100 + n, [detection(10)]))
    # A new source with the same arena name: its frame ids start from 0 again
    assert track_ids(plugin.process_frame(FRAME, line(0, [detection(10)]))) == [2]
    assert "/cam1: frame 0 after frame 102, its tracks start over" in (
        capsys.readouterr().err
    )


def test_a_bad_detection_fails_the_line_and_leaves_the_tracks(
    plugin: TrackPlugin,
) -> None:
    plugin.process_frame(FRAME, line(0, [detection(10)]))
    with pytest.raises(ProtocolError, match="score is missing"):
        plugin.process_frame(FRAME, line(1, [detection(12), {"class": "car"}]))
    with pytest.raises(ProtocolError, match="detections is not a list"):
        meta = line(1, [])
        meta["detections"] = {}
        plugin.process_frame(FRAME, meta)
    # The failed lines didn't move frame 1 forward
    assert track_ids(plugin.process_frame(FRAME, line(1, [detection(12)]))) == [1]


def test_options_are_checked() -> None:
    plugin = TrackPlugin.from_argv(["--track-thresh", "0.3", "--track-buffer", "5"])
    assert (plugin.track_thresh, plugin.track_buffer) == (0.3, 5)
    for argv, error in [
        (["--track-thresh", "1.5"], "--track-thresh: 1.5 is not between 0 and 1"),
        (["--track-buffer", "0"], "--track-buffer: 0 is not a positive integer"),
    ]:
        result = subprocess.run(
            [sys.executable, "-m", "vpipe.plugins.track", *argv],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 2
        assert error in result.stderr
