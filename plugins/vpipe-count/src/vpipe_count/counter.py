"""The counts of one source: the tracked objects that cross its lines, and enter and
leave its zones, by class.

An object's place is its anchor: the bottom-center of its box, where it stands on
the ground, relative to the frame like the places. A change counts once it held for
`min_frames` frames of the object in a row (debounce), so that a box that jitters on
a line or a zone's edge counts nothing. The first frame of an object only tells
where it is: an object first seen on a line's in side, or inside a zone, has
crossed or entered nothing.
"""

from dataclasses import dataclass, field
from typing import Any, cast

from vpipe import Detection

from .places import Line, Places, Point, Zone

# By direction ("in", "out", and "now" for a zone), the objects of each class
Counts = dict[str, dict[str, int]]


def anchor(bbox: list[float], size: tuple[int, int]) -> Point:
    """The bottom-center of a box in pixels, relative to a frame of `size`
    (width, height)."""
    x1, _, x2, y2 = bbox
    width, height = size
    return ((x1 + x2) / 2 / width, y2 / height)


@dataclass
class _Run:
    """A value seen on frames in a row, not confirmed yet."""

    value: object = None
    frames: int = 0
    # The anchor on the run's first frame
    point: Point | None = None

    def add(self, value: object, point: Point) -> int:
        """Adds a frame of `value`, and returns how many frames in a row had it."""
        if self.frames == 0 or value != self.value:
            self.value, self.frames, self.point = value, 0, point
        self.frames += 1
        return self.frames


@dataclass
class _LineState:
    # +1 on the line's in side, -1 on the other, None before the first frame
    side: int | None = None
    # The anchor on the last frame on that side
    point: Point | None = None
    run: _Run = field(default_factory=_Run)


@dataclass
class _ZoneState:
    # None before the first frame
    inside: bool | None = None
    run: _Run = field(default_factory=_Run)


@dataclass
class _Track:
    lines: dict[str, _LineState]
    zones: dict[str, _ZoneState]
    # The source's frame where the object was last seen
    seen: int = 0


class Counter:
    """The counts of the lines and zones of one source, kept over its frames."""

    def __init__(self, places: Places, min_frames: int, forget_after: int) -> None:
        self.places = places
        self.min_frames = min_frames
        self.forget_after = forget_after
        self.totals: dict[str, Counts] = {
            line.name: {"in": {}, "out": {}} for line in places.lines
        }
        self.totals.update({zone.name: {"in": {}, "out": {}} for zone in places.zones})
        self.frames = 0
        self._tracks: dict[int, _Track] = {}

    def update(
        self, detections: list[Detection], size: tuple[int, int]
    ) -> dict[str, Counts]:
        """Counts the objects of one frame of `size` (width, height), and returns the
        totals so far, plus what each zone holds now.

        A detection that is counted on this frame gets `counted`: the lines and
        zones it crossed, entered or left. Every other one loses the `counted` it
        had. Only tracked objects count; untracked ones count only in `now`, and
        children (with a `parent_track_id`) not at all: their parent does.
        """
        self.frames += 1
        now: dict[str, dict[str, int]] = {zone.name: {} for zone in self.places.zones}
        for detection in detections:
            # `counted` isn't a field of the protocol: only this stage writes it
            fields = cast(dict[str, Any], detection)
            fields.pop("counted", None)
            if "parent_track_id" in detection:
                continue
            kind = detection["class"]
            point = anchor(detection["bbox"], size)
            for zone in self.places.zones:
                if zone.contains(point):
                    _add(now[zone.name], kind)
            track_id = detection.get("track_id")
            if track_id is None:
                continue
            counted = self._move(self._track(track_id), point)
            for entry in counted:
                name = entry.get("line") or entry["zone"]
                _add(self.totals[name][entry["direction"]], kind)
            if counted:
                fields["counted"] = counted
        self._forget()
        counts = {name: _copy(counts) for name, counts in self.totals.items()}
        for name, objects in now.items():
            counts[name]["now"] = objects
        return counts

    def _track(self, track_id: int) -> _Track:
        track = self._tracks.get(track_id)
        if track is None:
            track = self._tracks[track_id] = _Track(
                {line.name: _LineState() for line in self.places.lines},
                {zone.name: _ZoneState() for zone in self.places.zones},
            )
        track.seen = self.frames
        return track

    def _forget(self) -> None:
        """Forgets the objects unseen for more than `forget_after` frames."""
        oldest = self.frames - self.forget_after
        for track_id in [i for i, t in self._tracks.items() if t.seen < oldest]:
            del self._tracks[track_id]

    def _move(self, track: _Track, point: Point) -> list[dict[str, str]]:
        """What the object counts for on a frame where it stands at `point`."""
        counted = []
        for line in self.places.lines:
            direction = self._line(line, track.lines[line.name], point)
            if direction is not None:
                counted.append({"line": line.name, "direction": direction})
        for zone in self.places.zones:
            direction = self._zone(zone, track.zones[zone.name], point)
            if direction is not None:
                counted.append({"zone": zone.name, "direction": direction})
        return counted

    def _line(self, line: Line, state: _LineState, point: Point) -> str | None:
        side = line.side(point)
        if side == 0:
            # On the line: on neither side yet
            return None
        sign = 1 if side > 0 else -1
        if state.side is None or sign == state.side:
            state.side, state.point, state.run.frames = sign, point, 0
            return None
        if state.run.add(sign, point) < self.min_frames:
            return None
        # The step from the last frame on the old side to the first on the new one
        assert state.point is not None and state.run.point is not None
        crossed = line.crossed(state.point, state.run.point)
        state.side, state.point, state.run.frames = sign, point, 0
        if not crossed:
            # Around one end of the line
            return None
        return "in" if sign > 0 else "out"

    def _zone(self, zone: Zone, state: _ZoneState, point: Point) -> str | None:
        inside = zone.contains(point)
        if state.inside is None or inside == state.inside:
            state.inside, state.run.frames = inside, 0
            return None
        if state.run.add(inside, point) < self.min_frames:
            return None
        state.inside, state.run.frames = inside, 0
        return "in" if inside else "out"


def _add(objects: dict[str, int], kind: str) -> None:
    objects[kind] = objects.get(kind, 0) + 1


def _copy(counts: Counts) -> Counts:
    return {direction: dict(objects) for direction, objects in counts.items()}
