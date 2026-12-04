#!/usr/bin/env -S uv run --quiet --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Turns the lines that vpipe-sink echoes into event lines: the tracked objects that
cross the lines, and enter and leave the zones, of a TOML file.

    vpipe-sink | python3 events.py cars.toml | jq ...
    python3 events.py --draw-args cars.toml    # the vpipe-view --draw options

Every input line goes on unchanged, followed by the events of its frame, one JSON
line each, without `memory`:

    {"event": "line_cross", "line": "count", "direction": "in", ...}
    {"event": "zone_enter", "zone": "lot", ...}  and  "zone_exit"
    {"event": "zone_now", "zone": "lot", "now": {"car": 2}, ...}

Each one has the frame's `source` (its arena), `frame_id` and `pts_ns`, and, but
for `zone_now`, the object's `track_id` and `class`, and `context`: the detections
of the frame with string attributes, by class (a traffic light's `state`, a
plate's `text`).

An object stands at the bottom-center of its box, or, with --anchor-part CLASS, of
the detection of CLASS attached to it (vpipe-track --attach): a car crosses a line
when its plate does, and stands nowhere on a frame where its plate isn't seen. A
change counts once it held for
--min-frames frames in a row, so a box that jitters on a line counts nothing, and
an object's first frame only tells where it is. Detections with a
`parent_track_id` are skipped: their parent counts. Untracked detections count in
`zone_now` only. An object unseen for --forget-after frames of its source is
forgotten. Each source has its own objects.

It needs Python 3.11 or later, and nothing else: `uv run --script events.py` picks
one (the inline metadata above), and so does `./events.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import tomllib
from dataclasses import dataclass, field
from typing import Any, TextIO

Point = tuple[float, float]
Event = dict[str, Any]

_KINDS = ("line", "zone")
_KEYS = ("name", "points", "source")


class PlacesError(ValueError):
    """A places file that doesn't follow the format of the README."""


@dataclass(frozen=True)
class Line:
    name: str
    points: tuple[Point, Point]
    source: str | None = None

    def side(self, point: Point) -> float:
        """Above 0 on the line's `in` side (its right, walking from its first point
        to its second one on the image), below 0 on the other one, 0 on it."""
        (ax, ay), (bx, by) = self.points
        return (bx - ax) * (point[1] - ay) - (by - ay) * (point[0] - ax)

    def crossed(self, start: Point, end: Point) -> bool:
        """Whether going from `start` to `end` crosses the line's segment, not the
        line beyond its points."""
        if self.side(start) * self.side(end) > 0:
            return False
        a, b = self.points
        path = Line("", (start, end))
        return path.side(a) * path.side(b) <= 0


@dataclass(frozen=True)
class Zone:
    name: str
    points: tuple[Point, ...]
    source: str | None = None

    def contains(self, point: Point) -> bool:
        """Whether the point is inside the polygon (even-odd rule)."""
        x, y = point
        inside = False
        for (x1, y1), (x2, y2) in zip(self.points, self.points[1:] + self.points[:1]):
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
        return inside


@dataclass(frozen=True)
class Places:
    lines: tuple[Line, ...] = ()
    zones: tuple[Zone, ...] = ()

    def of_source(self, source: str) -> Places:
        """The lines and zones of one arena: those without a `source`, and its own."""
        return Places(
            tuple(line for line in self.lines if line.source in (None, source)),
            tuple(zone for zone in self.zones if zone.source in (None, source)),
        )


def _points(value: object, least: int, most: int | None) -> tuple[Point, ...] | None:
    if not isinstance(value, list) or len(value) < least:
        return None
    if most is not None and len(value) > most:
        return None
    points = []
    for point in value:
        if not isinstance(point, list) or len(point) != 2:
            return None
        for n in point:
            if isinstance(n, bool) or not isinstance(n, (int, float)):
                return None
            if not (math.isfinite(n) and 0 <= n <= 1):
                return None
        points.append((float(point[0]), float(point[1])))
    return tuple(points)


def check_places(value: object) -> Places:
    """The places of a parsed TOML document, or PlacesError."""
    if not isinstance(value, dict):
        raise PlacesError("the places are not a table")
    for key in value:
        if key not in _KINDS:
            raise PlacesError(
                f"unknown key {json.dumps(key)}: a places file has [[line]] and "
                "[[zone]] tables"
            )
    names: set[str] = set()
    lines: list[Line] = []
    zones: list[Zone] = []
    for kind in _KINDS:
        tables = value.get(kind, [])
        if not isinstance(tables, list):
            raise PlacesError(f"{kind} is not an array of tables")
        for i, table in enumerate(tables):
            where = f"{kind}[{i}]"
            if not isinstance(table, dict):
                raise PlacesError(f"{where} is not a table")
            for key in table:
                if key not in _KEYS:
                    raise PlacesError(f"{where}: unknown key {json.dumps(key)}")
            name = table.get("name")
            if not isinstance(name, str) or not name:
                raise PlacesError(f"{where}.name is missing or not a string")
            if name in names:
                raise PlacesError(f"{where}.name {json.dumps(name)} is used twice")
            names.add(name)
            source = table.get("source")
            if "source" in table and not isinstance(source, str):
                raise PlacesError(f"{where}.source is not a string")
            if kind == "line":
                points = _points(table.get("points"), 2, 2)
                if points is None:
                    raise PlacesError(
                        f"{where}.points must be 2 points [x, y], "
                        "with x and y between 0 and 1"
                    )
                if points[0] == points[1]:
                    raise PlacesError(f"{where}.points are the same point")
                lines.append(Line(name, (points[0], points[1]), source))
            else:
                points = _points(table.get("points"), 3, None)
                if points is None:
                    raise PlacesError(
                        f"{where}.points must be 3 points [x, y] or more, "
                        "with x and y between 0 and 1"
                    )
                zones.append(Zone(name, points, source))
    return Places(tuple(lines), tuple(zones))


def load_places(path: str) -> Places:
    """The places of a TOML file, or PlacesError with the file's name."""
    try:
        with open(path, "rb") as file:
            return check_places(tomllib.load(file))
    except (OSError, tomllib.TOMLDecodeError, PlacesError) as error:
        raise PlacesError(f"{path}: {error}") from error


def draw_args(places: Places) -> list[str]:
    """The `vpipe-view --draw` options that draw the places, with their names as
    labels. A word each, so that a shell splits them right: characters that would
    split a name become `_`."""

    def token(kind: str, name: str, points: tuple[Point, ...]) -> str:
        label = "".join("_" if c in ":," or c.isspace() else c for c in name)
        return ":".join([kind, *(f"{x:g},{y:g}" for x, y in points), label])

    args = []
    for line in places.lines:
        args += ["--draw", token("line", line.name, line.points)]
    for zone in places.zones:
        args += ["--draw", token("poly", zone.name, zone.points)]
    return args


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


def context(detections: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The detections with string attributes, by class: their `track_id`, if any,
    and those attributes."""
    found: dict[str, list[dict[str, Any]]] = {}
    for detection in detections:
        attributes = detection.get("attributes")
        if not isinstance(attributes, dict):
            continue
        strings = {k: v for k, v in attributes.items() if isinstance(v, str)}
        if not strings:
            continue
        entry: dict[str, Any] = {}
        if "track_id" in detection:
            entry["track_id"] = detection["track_id"]
        found.setdefault(str(detection.get("class")), []).append(entry | strings)
    return found


class Source:
    """The objects of one source, and what its zones held on its last frame."""

    def __init__(
        self,
        places: Places,
        min_frames: int,
        forget_after: int,
        anchor_part: str | None = None,
    ) -> None:
        self.places = places
        self.min_frames = min_frames
        self.forget_after = forget_after
        self.anchor_part = anchor_part
        self.frames = 0
        self._tracks: dict[int, _Track] = {}
        self._now: dict[str, dict[str, int]] = {}

    def update(
        self, detections: list[dict[str, Any]], size: tuple[int, int]
    ) -> list[Event]:
        """The events of one frame of `size` (width, height), without the fields of
        the frame (`source`, `frame_id`, `pts_ns`)."""
        self.frames += 1
        events: list[Event] = []
        now: dict[str, dict[str, int]] = {zone.name: {} for zone in self.places.zones}
        frame_context: dict[str, list[dict[str, Any]]] | None = None
        parts = self._parts(detections)
        for detection in detections:
            if "parent_track_id" in detection:
                continue
            kind = str(detection.get("class"))
            track_id = detection.get("track_id")
            bbox = detection["bbox"]
            if self.anchor_part is not None:
                if track_id not in parts:
                    # Its part isn't seen: it stands nowhere on this frame
                    continue
                bbox = parts[track_id]
            point = anchor(bbox, size)
            for zone in self.places.zones:
                if zone.contains(point):
                    now[zone.name][kind] = now[zone.name].get(kind, 0) + 1
            if track_id is None:
                continue
            for change in self._move(self._track(track_id), point):
                if frame_context is None:
                    frame_context = context(detections)
                events.append(
                    change
                    | {"track_id": track_id, "class": kind, "context": frame_context}
                )
        self._forget()
        for name, objects in now.items():
            if objects != self._now.get(name, {}):
                events.append({"event": "zone_now", "zone": name, "now": objects})
        self._now = now
        return events

    def _parts(self, detections: list[dict[str, Any]]) -> dict[int, list[float]]:
        """The box of each object's part of class `anchor_part`, by the object's
        `track_id`: the part with the highest score among those whose center is in
        the lower half of the object's box, where a vehicle's plate is (a sign on its
        roof or a window isn't)."""
        parts: dict[int, list[float]] = {}
        best: dict[int, float] = {}
        if self.anchor_part is None:
            return parts
        boxes = {
            detection["track_id"]: detection["bbox"]
            for detection in detections
            if "track_id" in detection and "parent_track_id" not in detection
        }
        for detection in detections:
            parent = detection.get("parent_track_id")
            if not isinstance(parent, int) or parent not in boxes:
                continue
            if detection.get("class") != self.anchor_part:
                continue
            _, top, _, bottom = boxes[parent]
            _, y1, _, y2 = detection["bbox"]
            if (y1 + y2) / 2 < (top + bottom) / 2:
                continue
            score = float(detection.get("score", 0))
            if parent not in best or score > best[parent]:
                best[parent], parts[parent] = score, detection["bbox"]
        return parts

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

    def _move(self, track: _Track, point: Point) -> list[Event]:
        """The events of an object on a frame where it stands at `point`."""
        events: list[Event] = []
        for line in self.places.lines:
            direction = self._line(line, track.lines[line.name], point)
            if direction is not None:
                events.append(
                    {"event": "line_cross", "line": line.name, "direction": direction}
                )
        for zone in self.places.zones:
            entered = self._zone(zone, track.zones[zone.name], point)
            if entered is not None:
                kind = "zone_enter" if entered else "zone_exit"
                events.append({"event": kind, "zone": zone.name})
        return events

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

    def _zone(self, zone: Zone, state: _ZoneState, point: Point) -> bool | None:
        """True when the object entered the zone, False when it left it."""
        inside = zone.contains(point)
        if state.inside is None or inside == state.inside:
            state.inside, state.run.frames = inside, 0
            return None
        if state.run.add(inside, point) < self.min_frames:
            return None
        state.inside, state.run.frames = inside, 0
        return inside


class Events:
    """The sources seen, each with its own objects."""

    def __init__(
        self,
        places: Places,
        min_frames: int,
        forget_after: int,
        anchor_part: str | None = None,
    ) -> None:
        self.places = places
        self.min_frames = min_frames
        self.forget_after = forget_after
        self.anchor_part = anchor_part
        self.sources: dict[str, Source] = {}

    def of_line(self, meta: object) -> list[Event]:
        """The events of a line: none for a line without a frame."""
        if not isinstance(meta, dict) or "event" in meta:
            return []
        memory = meta.get("memory")
        if not isinstance(memory, dict):
            return []
        name = str(memory.get("shm_name"))
        height, width = memory["shape"][:2]
        source = self.sources.get(name)
        if source is None:
            source = self.sources[name] = Source(
                self.places.of_source(name),
                self.min_frames,
                self.forget_after,
                self.anchor_part,
            )
        frame = {"source": name, "frame_id": meta.get("frame_id")}
        if "pts_ns" in meta:
            frame["pts_ns"] = meta["pts_ns"]
        detections = meta.get("detections") or []
        return [event | frame for event in source.update(detections, (width, height))]


def run(events: Events, lines: TextIO, output: TextIO) -> int:
    """Copies `lines` to `output`, each line followed by its events. Returns the
    number of lines that couldn't be read."""
    failed = 0
    for number, line in enumerate(lines, 1):
        output.write(line if line.endswith("\n") else line + "\n")
        if line.strip():
            try:
                found = events.of_line(json.loads(line))
            except (ValueError, KeyError, TypeError, IndexError) as error:
                failed += 1
                print(f"events.py: line {number}: {error!r}", file=sys.stderr)
                found = []
            output.writelines(
                json.dumps(event, separators=(",", ":")) + "\n" for event in found
            )
        output.flush()
    return failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("places", help="TOML file of [[line]] and [[zone]] tables")
    parser.add_argument(
        "--draw-args",
        action="store_true",
        help="print the vpipe-view --draw options of the places, and exit",
    )
    parser.add_argument(
        "--min-frames",
        type=int,
        default=3,
        help="frames in a row a change must hold to count (default: 3)",
    )
    parser.add_argument(
        "--forget-after",
        type=int,
        default=300,
        help="frames of its source after which an unseen object is forgotten "
        "(default: 300)",
    )
    parser.add_argument(
        "--anchor-part",
        metavar="CLASS",
        help="place each tracked object at the bottom-center of its attached "
        "detection of CLASS (its parent_track_id), such as its license plate, "
        "instead of its own box; an object without one on a frame stands nowhere",
    )
    args = parser.parse_args(argv)
    if args.min_frames < 1 or args.forget_after < 1:
        parser.error("--min-frames and --forget-after must be 1 or more")
    try:
        places = load_places(args.places)
    except PlacesError as error:
        print(f"events.py: {error}", file=sys.stderr)
        return 2
    if args.draw_args:
        print(" ".join(draw_args(places)))
        return 0
    events = Events(places, args.min_frames, args.forget_after, args.anchor_part)
    failed = run(events, sys.stdin, sys.stdout)
    if failed:
        print(f"events.py: {failed} line(s) failed", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    # Exits quietly when the next command (jq, head) exits first
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
