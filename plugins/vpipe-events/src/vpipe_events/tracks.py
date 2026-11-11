"""The tracks of one source, and the events of their changes.

A track starts on the first frame of its `track_id`, and ends once it hasn't been
seen for more than `end_after` frames. Its string attributes (`text`, `state`, ...)
are voted on: a value is the track's once it was read `min_votes` times and has the
highest total weight. A child, attached to its parent by `parent_track_id`, votes
for its parent, under its own class, and has no events of its own.

This module knows nothing of the pipeline: it takes the checked detections of each
frame, and returns events as dictionaries.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from vpipe import Detection

Event = dict[str, Any]
# The name of a voted attribute: ("text",) for the track's own, ("License_Plate",
# "text") for the text of its children of class License_Plate
Key = tuple[str, ...]


@dataclass(frozen=True)
class Frame:
    """Where and when a frame happened: the fields that each event of it carries."""

    source: str
    frame_id: int
    timestamp_ns: int
    pts_ns: int | None = None

    def fields(self) -> Event:
        fields: Event = {
            "source": self.source,
            "frame_id": self.frame_id,
            "timestamp_ns": self.timestamp_ns,
        }
        if self.pts_ns is not None:
            fields["pts_ns"] = self.pts_ns
        return fields


def duration_ns(start: Frame, end: Frame) -> int:
    """The time between two frames: in the video when both have a pts_ns, on the
    clock of the source otherwise."""
    if start.pts_ns is not None and end.pts_ns is not None:
        return end.pts_ns - start.pts_ns
    return end.timestamp_ns - start.timestamp_ns


@dataclass
class Votes:
    """The reads of one attribute of a track: their total weight and their number,
    for each value."""

    weights: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def add(self, value: str, weight: float, count: int = 1) -> None:
        self.weights[value] = self.weights.get(value, 0.0) + weight
        self.counts[value] = self.counts.get(value, 0) + count

    def merge(self, other: "Votes") -> None:
        for value, weight in other.weights.items():
            self.add(value, weight, other.counts[value])

    def leader(self) -> str | None:
        """The value with the highest total weight, the first one read on a tie."""
        if not self.weights:
            return None
        return max(self.weights, key=lambda value: self.weights[value])

    def winner(self, min_votes: int) -> str | None:
        """The leader, once it was read at least `min_votes` times."""
        leader = self.leader()
        if leader is None or self.counts[leader] < min_votes:
            return None
        return leader

    def share(self, value: str) -> float:
        """The part of the total weight that went to `value`, in [0, 1]."""
        total = sum(self.weights.values())
        return self.weights[value] / total if total > 0 else 0.0


def _votes_of(detection: Detection) -> Iterator[tuple[str, str, float]]:
    """The string attributes of a detection, with the weight of each read: its
    `<name>_score` when it has one, the detection's `score` otherwise."""
    attributes = detection.get("attributes", {})
    for name, value in attributes.items():
        if not isinstance(value, str) or not value:
            continue
        weight = attributes.get(f"{name}_score")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            weight = detection["score"]
        yield name, value, max(float(weight), 0.0)


@dataclass
class Track:
    track_id: int
    first: Frame
    last: Frame
    detection: Detection
    frames: int = 1
    classes: Votes = field(default_factory=Votes)
    votes: dict[Key, Votes] = field(default_factory=dict)
    # The value of each attribute that the last track_update of it reported
    reported: dict[Key, str] = field(default_factory=dict)
    # A track_start was written, so a track_end will be too
    started: bool = False
    # Attached to a parent: it votes for its parent, and has no events of its own
    parent_id: int | None = None

    def see(self, frame: Frame, detection: Detection) -> None:
        if frame.frame_id != self.last.frame_id:
            self.frames += 1
        self.last = frame
        self.detection = detection
        self.classes.add(detection["class"], detection["score"])

    def vote(self, prefix: Key, detection: Detection) -> None:
        for name, value, weight in _votes_of(detection):
            self.votes.setdefault((*prefix, name), Votes()).add(value, weight)

    def attributes(self, min_votes: int) -> dict[str, Any]:
        """The voted attributes: the value, its share of the weight and its number
        of reads. A child's are under the child's class."""
        attributes: dict[str, Any] = {}
        for key, votes in self.votes.items():
            value = votes.winner(min_votes)
            if value is None:
                continue
            target = attributes
            for part in key[:-1]:
                target = target.setdefault(part, {})
            name = key[-1]
            target[name] = value
            target[f"{name}_score"] = round(votes.share(value), 4)
            target[f"{name}_votes"] = votes.counts[value]
        return attributes

    def event(self, kind: str, frame: Frame, min_votes: int) -> Event:
        return {
            "event": kind,
            **frame.fields(),
            "track_id": self.track_id,
            "class": self.classes.leader() or self.detection["class"],
            "score": self.detection["score"],
            "bbox": self.detection["bbox"],
            "attributes": self.attributes(min_votes),
        }


class Source:
    """The tracks of one source, and their events, frame after frame."""

    def __init__(self, end_after: int, min_votes: int) -> None:
        self.end_after = end_after
        self.min_votes = min_votes
        self.tracks: dict[int, Track] = {}
        self.last_frame_id: int | None = None

    def update(self, frame: Frame, detections: list[Detection]) -> list[Event]:
        """The events of one frame: the tracks that ended before it, the tracks it
        starts, then the attributes that got a value or changed it."""
        self.last_frame_id = frame.frame_id
        events = self._end_lost(frame)
        # Every track first, so that the children find their parents
        children: list[tuple[int, Detection]] = []
        seen: list[Track] = []
        for detection in detections:
            if "track_id" not in detection:
                continue
            track = self._see(frame, detection)
            # A child keeps its last parent, on a frame where it had none
            parent_id = detection.get("parent_track_id", track.parent_id)
            if parent_id is not None and parent_id != track.track_id:
                events += self._attach(track, parent_id)
                children.append((parent_id, detection))
                continue
            if not track.started:
                track.started = True
                events.append(track.event("track_start", frame, self.min_votes))
            track.vote((), detection)
            seen.append(track)
        for parent_id, detection in children:
            parent = self.tracks.get(parent_id)
            # One level: the parent of a child's parent gets nothing
            if parent is None or parent.parent_id is not None:
                continue
            parent.vote((detection["class"],), detection)
            if parent not in seen:
                seen.append(parent)
        for track in seen:
            events += self._updates(track, frame)
        return events

    def end_all(self) -> list[Event]:
        """The end of every track: at the end of the input, or when the source
        starts over."""
        events = [self._end(track) for track in self.tracks.values() if track.started]
        self.tracks.clear()
        return events

    def _see(self, frame: Frame, detection: Detection) -> Track:
        track_id = detection["track_id"]
        track = self.tracks.get(track_id)
        if track is None:
            track = self.tracks[track_id] = Track(track_id, frame, frame, detection)
            track.classes.add(detection["class"], detection["score"])
        else:
            track.see(frame, detection)
        return track

    def _attach(self, track: Track, parent_id: int) -> list[Event]:
        """Makes a track the child of another. A track that had events of its own
        (seen before its parent was tracked) ends there, and gives its parent the
        reads made until then."""
        was_child = track.parent_id is not None
        track.parent_id = parent_id
        if was_child:
            return []
        events = []
        if track.started:
            track.started = False
            events.append(self._end(track))
        parent = self.tracks.get(parent_id)
        if parent is not None and parent.parent_id is None:
            for key, votes in track.votes.items():
                prefix = (track.detection["class"], *key)
                parent.votes.setdefault(prefix, Votes()).merge(votes)
        track.votes.clear()
        track.reported.clear()
        return events

    def _updates(self, track: Track, frame: Frame) -> list[Event]:
        events = []
        for key, votes in track.votes.items():
            value = votes.winner(self.min_votes)
            if value is None or track.reported.get(key) == value:
                continue
            track.reported[key] = value
            event = track.event("track_update", frame, self.min_votes)
            event["attribute"] = ".".join(key)
            event["value"] = value
            events.append(event)
        return events

    def _end_lost(self, frame: Frame) -> list[Event]:
        events = []
        for track_id, track in list(self.tracks.items()):
            if frame.frame_id - track.last.frame_id > self.end_after:
                del self.tracks[track_id]
                if track.started:
                    events.append(self._end(track))
        return events

    def _end(self, track: Track) -> Event:
        # At the last frame that saw it
        event = track.event("track_end", track.last, self.min_votes)
        event["start_frame_id"] = track.first.frame_id
        event["start_timestamp_ns"] = track.first.timestamp_ns
        if track.first.pts_ns is not None:
            event["start_pts_ns"] = track.first.pts_ns
        event["duration_ns"] = duration_ns(track.first, track.last)
        event["frames"] = track.frames
        return event
