"""The tracks of a source, frame after frame: when they start and end, how their
attributes are voted on, and how children vote for their parent."""

from typing import Any

import pytest

from vpipe import Detection, check_detection, check_event
from vpipe_events.tracks import Event, Frame, Source, Votes


def frame(n: int, pts: bool = True) -> Frame:
    # 25 fps, read from the source at 1 frame per second
    return Frame("/cam1", n, 1_000_000_000 * n, 40_000_000 * n if pts else None)


def det(track_id: int | None, cls: str = "car", **extra: Any) -> Detection:
    detection: dict[str, Any] = {"class": cls, "score": 0.9, "bbox": [0, 0, 10, 10]}
    if track_id is not None:
        detection["track_id"] = track_id
    return check_detection({**detection, **extra})


def plate(
    track_id: int | None, parent: int | None, text: str, score: float = 0.9
) -> Detection:
    extra: dict[str, Any] = {"attributes": {"text": text, "text_score": score}}
    if parent is not None:
        extra["parent_track_id"] = parent
    return det(track_id, "plate", **extra)


def kinds(events: list[Event]) -> list[tuple[str, int]]:
    for event in events:
        check_event(event)
    return [(event["event"], event["track_id"]) for event in events]


@pytest.fixture
def source() -> Source:
    return Source(end_after=2, min_votes=3)


def test_a_track_starts_on_its_first_frame_and_ends_after_it_is_lost(
    source: Source,
) -> None:
    assert kinds(source.update(frame(0), [det(1), det(None)])) == [("track_start", 1)]
    assert source.update(frame(1), [det(1)]) == []
    # Not seen on frames 2 and 3: it ends on frame 4, which saw it more than
    # end_after frames ago
    assert source.update(frame(3), []) == []
    [end] = source.update(frame(4), [det(2)])[:1]
    assert kinds([end]) == [("track_end", 1)]
    # At the last frame that saw it
    assert (end["frame_id"], end["pts_ns"], end["timestamp_ns"]) == (
        1,
        40_000_000,
        1_000_000_000,
    )
    assert end["start_frame_id"] == 0
    assert (end["start_pts_ns"], end["duration_ns"], end["frames"]) == (
        0,
        40_000_000,
        2,
    )


def test_durations_use_the_clock_without_pts_ns(source: Source) -> None:
    source.update(frame(0, pts=False), [det(1)])
    source.update(frame(2, pts=False), [det(1)])
    [end] = source.end_all()
    assert "start_pts_ns" not in end and "pts_ns" not in end
    assert end["duration_ns"] == 2_000_000_000


def test_every_track_ends_at_the_end(source: Source) -> None:
    source.update(frame(0), [det(1), det(2)])
    assert kinds(source.end_all()) == [("track_end", 1), ("track_end", 2)]
    assert source.end_all() == []


def test_a_value_becomes_the_tracks_after_min_votes_reads(source: Source) -> None:
    def read(n: int, text: str, score: float = 0.9) -> list[Event]:
        detection = det(1, attributes={"text": text, "text_score": score})
        return source.update(frame(n), [detection])

    read(0, "AB123")
    assert read(1, "AB123") == []
    [update] = read(2, "AB123")
    assert kinds([update]) == [("track_update", 1)]
    assert (update["attribute"], update["value"]) == ("text", "AB123")
    assert update["attributes"] == {
        "text": "AB123",
        "text_score": 1.0,
        "text_votes": 3,
    }
    # Once reported, a value isn't reported again
    assert read(3, "AB123") == []
    # Another value takes over once it leads the weights and has its reads
    assert read(4, "XY999", 0.99) == []
    assert read(5, "XY999", 0.99) == []
    assert read(6, "XY999", 0.99) == []
    [change] = read(7, "XY999", 0.99)
    assert change["value"] == "XY999"
    assert change["attributes"]["text_votes"] == 4
    assert change["attributes"]["text_score"] == pytest.approx(3.96 / 7.56, abs=1e-4)


def test_votes_are_weighted_by_their_score() -> None:
    votes = Votes()
    for value, weight in [("A", 0.2), ("B", 0.9), ("A", 0.2), ("A", 0.2)]:
        votes.add(value, weight)
    # A was read more often, but B with more confidence
    assert votes.leader() == "B"
    assert votes.winner(1) == "B"
    assert votes.winner(2) is None
    assert votes.share("B") == pytest.approx(0.6)


def test_a_detection_without_attribute_score_votes_with_its_score(
    source: Source,
) -> None:
    for n, (state, score) in enumerate([("red", 0.9), ("green", 0.2)] * 3):
        source.update(frame(n), [det(1, score=score, attributes={"state": state})])
    [end] = source.end_all()
    assert end["attributes"]["state"] == "red"
    assert end["attributes"]["state_score"] == pytest.approx(0.8182, abs=1e-4)
    # Attributes that aren't strings are no votes
    source.update(frame(0), [det(2, attributes={"speed": 12, "text": ""})])
    assert source.end_all()[0]["attributes"] == {}


def test_a_child_votes_for_its_parent_and_has_no_events(source: Source) -> None:
    events = []
    for n in range(3):
        events += source.update(frame(n), [det(1), plate(2, 1, "AB123")])
    assert kinds(events) == [("track_start", 1), ("track_update", 1)]
    update = events[1]
    assert (update["class"], update["attribute"], update["value"]) == (
        "car",
        "plate.text",
        "AB123",
    )
    assert update["attributes"] == {
        "plate": {"text": "AB123", "text_score": 1.0, "text_votes": 3}
    }
    assert kinds(source.end_all()) == [("track_end", 1)]


def test_a_child_keeps_voting_for_its_last_parent(source: Source) -> None:
    source.update(frame(0), [det(1), plate(2, 1, "AB123")])
    # The parent wasn't tracked on these frames: vpipe-track attached nothing
    source.update(frame(1), [plate(2, None, "AB123")])
    events = source.update(frame(2), [plate(2, None, "AB123")])
    assert kinds(events) == [("track_update", 1)]


def test_untracked_children_and_missing_parents_cast_no_votes(source: Source) -> None:
    events = []
    for n in range(4):
        # vpipe-track attaches untracked plates too, but their reads are the
        # doubtful ones. Track 99 isn't one of this source's
        detections = [det(1), plate(None, 1, "AB123"), plate(5, 99, "XY999")]
        events += source.update(frame(n), detections)
    assert kinds(events) == [("track_start", 1)]


def test_a_track_that_gets_a_parent_ends_and_gives_it_its_reads(
    source: Source,
) -> None:
    # A plate tracked before its car: an object of its own, at first
    events = source.update(frame(0), [plate(2, None, "AB123")])
    events += source.update(frame(1), [plate(2, None, "AB123")])
    events += source.update(frame(2), [det(1), plate(2, 1, "AB123")])
    assert kinds(events) == [
        ("track_start", 2),
        ("track_start", 1),
        ("track_end", 2),
        ("track_update", 1),
    ]
    # 2 reads weren't enough for a value of its own, but count for the car
    assert events[2]["attributes"] == {}
    assert events[3]["attributes"]["plate"]["text_votes"] == 3
    assert kinds(source.end_all()) == [("track_end", 1)]


def test_a_track_cant_be_its_own_parent(source: Source) -> None:
    assert kinds(source.update(frame(0), [det(1, parent_track_id=1)])) == [
        ("track_start", 1)
    ]


def test_the_class_of_a_track_is_its_most_confident_one(source: Source) -> None:
    source.update(frame(0), [det(1, "car", score=0.6)])
    source.update(frame(1), [det(1, "truck", score=0.7)])
    source.update(frame(2), [det(1, "car", score=0.5)])
    [end] = source.end_all()
    assert end["class"] == "car"
    # The box and the score are the last ones
    assert end["score"] == 0.5
