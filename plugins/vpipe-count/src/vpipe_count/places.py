"""The places of a camera's view: named lines and zones, read from a TOML file.

A places file holds `[[line]]` and `[[zone]]` tables. Their points are `[x, y]`
relative to the frame, in [0, 1] (`[0, 0]` is the top-left corner, `[1, 1]` the
bottom-right one), so that one file fits a camera at any resolution:

    [[line]]
    name = "entrance"
    points = [[0.2, 0.6], [0.8, 0.6]]

    [[zone]]
    name = "parking"
    points = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.5], [0.1, 0.5]]
    source = "/cam1"    # optional: only on the frames of this arena

A line's `in` side is on its right, walking from its first point to its second one
on the image: objects that go down across a line drawn from left to right go `in`.
"""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

Point = tuple[float, float]

_KINDS = ("line", "zone")
_KEYS = ("name", "points", "source")


class PlacesError(ValueError):
    """A places file that doesn't follow the format above."""


def _json(value: object) -> str:
    return orjson.dumps(value).decode()


@dataclass(frozen=True)
class Line:
    name: str
    points: tuple[Point, Point]
    source: str | None = None

    def side(self, point: Point) -> float:
        """Above 0 on the line's `in` side, below 0 on the other one, 0 on it. The
        point is relative to the frame, like the line's."""
        (ax, ay), (bx, by) = self.points
        return (bx - ax) * (point[1] - ay) - (by - ay) * (point[0] - ax)

    def crossed(self, start: Point, end: Point) -> bool:
        """Whether going from `start` to `end` crosses the line: its segment, not
        the line beyond its points."""
        if self.side(start) * self.side(end) > 0:
            return False
        # And the line's points are on either side of the path, or on it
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

    def of_source(self, source: str) -> "Places":
        """The lines and zones of one arena: those without a `source`, and those of
        this one."""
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
                f"unknown key {_json(key)}: a places file has [[line]] and [[zone]] "
                "tables"
            )
    names: set[str] = set()
    entries: dict[str, list[Any]] = {"line": [], "zone": []}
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
                    raise PlacesError(f"{where}: unknown key {_json(key)}")
            name = table.get("name")
            if not isinstance(name, str) or not name:
                raise PlacesError(f"{where}.name is missing or not a string")
            if name in names:
                raise PlacesError(f"{where}.name {_json(name)} is used twice")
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
                entries[kind].append(Line(name, (points[0], points[1]), source))
                continue
            points = _points(table.get("points"), 3, None)
            if points is None:
                raise PlacesError(
                    f"{where}.points must be 3 points [x, y] or more, "
                    "with x and y between 0 and 1"
                )
            entries[kind].append(Zone(name, points, source))
    return Places(tuple(entries["line"]), tuple(entries["zone"]))


def load_places(path: str | Path) -> Places:
    """The places of a TOML file, or PlacesError with the file's name."""
    try:
        with open(path, "rb") as file:
            return check_places(tomllib.load(file))
    except (OSError, tomllib.TOMLDecodeError, PlacesError) as error:
        raise PlacesError(f"{path}: {error}") from error
