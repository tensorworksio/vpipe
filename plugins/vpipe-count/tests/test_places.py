"""vpipe_count.places: the TOML file of lines and zones, its checks, and the
geometry."""

from pathlib import Path
from typing import Any

import pytest

from vpipe_count import Line, Places, PlacesError, Zone, check_places, load_places

VALID: list[tuple[dict[str, Any], list[str], list[str]]] = [
    ({}, [], []),
    ({"line": [], "zone": []}, [], []),
    ({"line": [{"name": "a", "points": [[0, 0], [1, 1]]}]}, ["a"], []),
    (
        {"zone": [{"name": "z", "points": [[0, 0], [1, 0], [1, 1]], "source": "/c"}]},
        [],
        ["z"],
    ),
    (
        {
            "line": [{"name": "l", "points": [[0, 0], [1, 1]], "source": ""}],
            "zone": [{"name": "z", "points": [[0.5, 0.5], [0.25, 0.75], [1, 0]]}],
        },
        ["l"],
        ["z"],
    ),
]

TRIANGLE = [[0, 0], [1, 0], [1, 1]]
LINE_POINTS = "line[0].points must be 2 points [x, y], with x and y between 0 and 1"
ZONE_POINTS = (
    "zone[0].points must be 3 points [x, y] or more, with x and y between 0 and 1"
)
INVALID: list[tuple[object, str]] = [
    ([], "the places are not a table"),
    (
        {"lines": []},
        'unknown key "lines": a places file has [[line]] and [[zone]] tables',
    ),
    ({"line": {}}, "line is not an array of tables"),
    ({"zone": "parking"}, "zone is not an array of tables"),
    ({"line": [3]}, "line[0] is not a table"),
    (
        {
            "line": [
                {"name": "a", "points": [[0, 0], [1, 1]]},
                {"name": "b", "points": [[0, 0], [1, 1]], "color": "red"},
            ]
        },
        'line[1]: unknown key "color"',
    ),
    # dwell was a key of the scenes of vpipe-events: a stay needs the end of a track
    (
        {"zone": [{"name": "z", "points": TRIANGLE, "dwell": 30}]},
        'zone[0]: unknown key "dwell"',
    ),
    (
        {"line": [{"points": [[0, 0], [1, 1]]}]},
        "line[0].name is missing or not a string",
    ),
    (
        {"line": [{"name": "", "points": [[0, 0], [1, 1]]}]},
        "line[0].name is missing or not a string",
    ),
    (
        {"zone": [{"name": 7, "points": TRIANGLE}]},
        "zone[0].name is missing or not a string",
    ),
    (
        {
            "line": [{"name": "x", "points": [[0, 0], [1, 1]]}],
            "zone": [{"name": "x", "points": TRIANGLE}],
        },
        'zone[0].name "x" is used twice',
    ),
    (
        {
            "zone": [
                {"name": "z", "points": TRIANGLE},
                {"name": "z", "points": TRIANGLE},
            ]
        },
        'zone[1].name "z" is used twice',
    ),
    (
        {"line": [{"name": "a", "points": [[0, 0], [1, 1]], "source": 1}]},
        "line[0].source is not a string",
    ),
    ({"line": [{"name": "a"}]}, LINE_POINTS),
    ({"line": [{"name": "a", "points": [[0, 0]]}]}, LINE_POINTS),
    ({"line": [{"name": "a", "points": [[0, 0], [1, 1], [0, 1]]}]}, LINE_POINTS),
    ({"line": [{"name": "a", "points": [[0, 0], [1]]}]}, LINE_POINTS),
    ({"line": [{"name": "a", "points": [[0, 0], [1, 1, 1]]}]}, LINE_POINTS),
    ({"line": [{"name": "a", "points": [[0, 0], [1, 1.5]]}]}, LINE_POINTS),
    ({"line": [{"name": "a", "points": [[0, 0], [-0.1, 1]]}]}, LINE_POINTS),
    ({"line": [{"name": "a", "points": [[0, 0], [True, 1]]}]}, LINE_POINTS),
    ({"line": [{"name": "a", "points": [[0, 0], ["1", 1]]}]}, LINE_POINTS),
    ({"line": [{"name": "a", "points": [[0, 0], None]}]}, LINE_POINTS),
    ({"line": [{"name": "a", "points": "0,0 1,1"}]}, LINE_POINTS),
    (
        {"line": [{"name": "a", "points": [[0.5, 0.5], [0.5, 0.5]]}]},
        "line[0].points are the same point",
    ),
    ({"zone": [{"name": "z"}]}, ZONE_POINTS),
    ({"zone": [{"name": "z", "points": [[0, 0], [1, 1]]}]}, ZONE_POINTS),
    ({"zone": [{"name": "z", "points": [[0, 0], [1, 0], [1, 2]]}]}, ZONE_POINTS),
    ({"zone": [{"name": "z", "points": [[0, 0], [1, 0], [False, 1]]}]}, ZONE_POINTS),
]


@pytest.mark.parametrize("value, lines, zones", VALID)
def test_valid_places_are_read(
    value: dict[str, Any], lines: list[str], zones: list[str]
) -> None:
    places = check_places(value)
    assert [line.name for line in places.lines] == lines
    assert [zone.name for zone in places.zones] == zones


@pytest.mark.parametrize("value, error", INVALID, ids=[e for _, e in INVALID])
def test_invalid_places_are_rejected(value: object, error: str) -> None:
    with pytest.raises(PlacesError) as raised:
        check_places(value)
    assert str(raised.value) == error


TOML = """
[[line]]
name = "entrance"
points = [[0.2, 0.6], [0.8, 0.6]]

[[line]]
name = "exit"
points = [[0, 1], [1, 0.5]]
source = "/vpipe_cam2"

[[zone]]
name = "parking"
points = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.5], [0.1, 0.5]]

[[zone]]
name = "door"
points = [[0.5, 0.5], [0.6, 0.5], [0.6, 0.7]]
source = "/vpipe_cam1"
"""


def test_a_toml_file_is_read(tmp_path: Path) -> None:
    path = tmp_path / "places.toml"
    path.write_text(TOML)
    places = load_places(path)
    assert places.lines[1] == Line("exit", ((0.0, 1.0), (1.0, 0.5)), "/vpipe_cam2")
    assert len(places.zones[0].points) == 4
    # Entries without a source apply to every arena
    cam1, cam2 = places.of_source("/vpipe_cam1"), places.of_source("/vpipe_cam2")
    assert [line.name for line in cam1.lines] == ["entrance"]
    assert [line.name for line in cam2.lines] == ["entrance", "exit"]
    assert [zone.name for zone in cam1.zones] == ["parking", "door"]
    assert [zone.name for zone in cam2.zones] == ["parking"]


def test_a_bad_file_is_named_in_its_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text('[[line]]\nname = "a"\npoints = [[0, 0]]\n')
    with pytest.raises(PlacesError, match=f"^{path}: line\\[0\\].points must be 2"):
        load_places(path)
    path.write_text("[[line\n")
    with pytest.raises(PlacesError, match=f"^{path}: "):
        load_places(path)
    with pytest.raises(PlacesError, match="missing.toml"):
        load_places(tmp_path / "missing.toml")


# A line drawn from left to right: its `in` side is below it, on the image
LINE = Line("l", ((0.2, 0.5), (0.8, 0.5)))


def test_the_in_side_is_on_the_right_of_the_line() -> None:
    assert LINE.side((0.5, 0.9)) > 0
    assert LINE.side((0.5, 0.1)) < 0
    assert LINE.side((0.5, 0.5)) == 0
    # Drawn the other way, its sides swap
    assert Line("r", ((0.8, 0.5), (0.2, 0.5))).side((0.5, 0.9)) < 0


@pytest.mark.parametrize(
    "start, end, crossed",
    [
        ((0.5, 0.4), (0.5, 0.6), True),
        ((0.5, 0.6), (0.5, 0.4), True),
        # Diagonally, through the segment
        ((0.1, 0.1), (0.7, 0.9), True),
        # Across the line, but beyond its points
        ((0.1, 0.4), (0.1, 0.6), False),
        ((0.9, 0.4), (0.95, 0.6), False),
        # On one side only
        ((0.5, 0.1), (0.5, 0.4), False),
        # Up to the line
        ((0.5, 0.4), (0.5, 0.5), True),
    ],
)
def test_a_path_crosses_the_segment_only(
    start: tuple[float, float], end: tuple[float, float], crossed: bool
) -> None:
    assert LINE.crossed(start, end) is crossed


def test_a_zone_contains_the_points_inside_its_polygon() -> None:
    # A concave "L": the corner square [0.5, 1] x [0, 0.5] isn't in it
    zone = Zone("l", ((0, 0), (0.5, 0), (0.5, 0.5), (1, 0.5), (1, 1), (0, 1)))
    assert zone.contains((0.25, 0.25))
    assert zone.contains((0.75, 0.75))
    assert not zone.contains((0.75, 0.25))
    assert not Zone("t", ((0, 0), (1, 0), (0, 1))).contains((0.9, 0.9))


def test_empty_places_have_nothing() -> None:
    assert check_places({}) == Places()
    assert Places().of_source("/a") == Places()
