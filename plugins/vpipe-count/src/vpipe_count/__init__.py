"""vpipe-count: counts the tracked objects that cross the lines, and enter and leave
the zones, of a TOML file.

It reads only the JSON (`process_meta`): the boxes of `detections`, their `class`
and `track_id`, and `memory.shape` to scale the places to the frame. Each frame's
line gets `counts`, the running totals of its source, and a detection counted on
that frame gets `counted`.
"""

import argparse
from typing import Any

from vpipe import Meta, ProtocolError, VPipePlugin, check_detection
from vpipe.protocol import check_line

from .counter import Counter, anchor
from .places import Line, Places, PlacesError, Zone, check_places, load_places

__all__ = [
    "CountPlugin",
    "Counter",
    "Line",
    "Places",
    "PlacesError",
    "Zone",
    "anchor",
    "check_places",
    "load_places",
]


def _places(path: str) -> Places:
    try:
        return load_places(path)
    except PlacesError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


class CountPlugin(VPipePlugin):
    """Counts the tracked objects that cross the lines, and enter and leave the
    zones, of a TOML file, by class.

    Put it after vpipe-track, before or after vpipe-sink. FILE holds [[line]] and
    [[zone]] tables, with points relative to the frame, in [0, 1]:

        [[line]]
        name = "count"
        points = [[0, 0.8], [1, 0.8]]

    An object stands at the bottom-center of its box. It crosses a line "in" toward
    the line's right side, walking from its first point to its second one, and
    "out" the other way. A crossing, an entry or an exit counts once it held for
    --min-frames frames. Each frame's line gets `counts`, the totals of its source
    (plus `now`, what each zone holds on the frame), and a detection counted on the
    frame gets `counted`. A line without `memory` isn't a frame: it passes on
    unchanged.
    """

    def __init__(
        self, places: Places, min_frames: int = 3, forget_after: int = 300
    ) -> None:
        super().__init__()
        self.places = places
        self.min_frames = min_frames
        self.forget_after = forget_after
        self._counters: dict[str, Counter] = {}

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "places",
            type=_places,
            metavar="FILE",
            help="TOML file of the [[line]] and [[zone]] tables to count on",
        )
        parser.add_argument(
            "--min-frames",
            type=_positive,
            default=3,
            help="frames in a row an object must be on the other side of a line, "
            "or in or out of a zone, for it to count (default: %(default)s)",
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "CountPlugin":
        return cls(args.places, args.min_frames)

    def process_meta(self, meta: Meta) -> Meta:
        if "memory" not in meta:
            # Not the line of a frame, such as an alert: nothing to count
            return meta
        check_line(meta)
        memory: dict[str, Any] = meta["memory"]
        height, width, _ = memory["shape"]
        raw = meta.get("detections", [])
        if not isinstance(raw, list):
            raise ProtocolError("detections is not a list")
        # Every detection is checked before the counts change: a bad line leaves
        # them as they were
        detections = [check_detection(d) for d in raw]
        meta["counts"] = self._counter(memory["shm_name"]).update(
            detections, (width, height)
        )
        return meta

    def _counter(self, shm_name: str) -> Counter:
        """The counter of an arena, with the lines and zones of that arena."""
        counter = self._counters.get(shm_name)
        if counter is None:
            counter = self._counters[shm_name] = Counter(
                self.places.of_source(shm_name), self.min_frames, self.forget_after
            )
        return counter
