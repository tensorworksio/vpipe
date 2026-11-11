"""vpipe-track: follows the detections of each source across frames with ByteTrack.

It reads only the boxes and scores of `detections`, never the pixels
(`process_meta`), and adds the same `track_id` to the detections of one object,
frame after frame. Each source (arena) has its own tracks; ids are unique across
all of them. With --attach, a detection inside a tracked object (a plate in a car)
gets that object's track_id as its `parent_track_id`.
"""

import argparse
import itertools
from collections.abc import Iterable, Mapping

import numpy as np

from vpipe import Detection, Meta, ProtocolError, VPipePlugin, check_detection
from vpipe.protocol import _is_uint

from .bytetrack import ByteTracker


def _fraction(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")
    return value


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def _attachment(text: str) -> tuple[str, list[str]]:
    """`CHILD:PARENT,PARENT...` as the child class and its parent classes."""
    child, colon, parents = text.partition(":")
    names = parents.split(",")
    if not colon or not child or not all(names):
        raise argparse.ArgumentTypeError(f"{text} is not CHILD:PARENT[,PARENT...]")
    if child in names:
        raise argparse.ArgumentTypeError(f"{text}: {child} can't be its own parent")
    return child, names


def _center_inside(child: list[float], parent: list[float]) -> bool:
    x, y = (child[0] + child[2]) / 2, (child[1] + child[3]) / 2
    return parent[0] <= x <= parent[2] and parent[1] <= y <= parent[3]


def _area(box: list[float]) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def attach(detections: list[Detection], parents: Mapping[str, Iterable[str]]) -> None:
    """Gives each detection of a child class the `track_id` of the smallest tracked
    detection of one of its parent classes whose box holds its box's center, as its
    `parent_track_id`. Every other detection loses the `parent_track_id` it had."""
    for child in detections:
        child.pop("parent_track_id", None)
        classes = set(parents.get(child["class"], ()))
        candidates = [
            parent
            for parent in detections
            if parent["class"] in classes
            and "track_id" in parent
            and _center_inside(child["bbox"], parent["bbox"])
        ]
        if candidates:
            parent = min(candidates, key=lambda parent: _area(parent["bbox"]))
            child["parent_track_id"] = parent["track_id"]


class TrackPlugin(VPipePlugin):
    """Tracks objects across frames with ByteTrack, and gives each one a track_id.

    Put it after a detector. Each detection of a tracked object gets the object's
    `track_id`, the same on every frame. A new object gets its id on its second
    frame. Detections scored under --track-thresh only extend existing tracks: to
    use them, lower the detector's own threshold (vpipe-detect --conf 0.1). Only
    the boxes are read, never the pixels: about 1.5 ms per frame for 20 objects, on
    the CPU. A line without `memory` isn't a frame: it passes on unchanged.

    --attach License_Plate:car,truck,bus attaches each plate to the tracked vehicle
    that holds the center of its box (the smallest one): the plate's detection gets
    the vehicle's track_id as its parent_track_id. vpipe-view shows the text read in
    a plate after its vehicle's label.
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        match_thresh: float = 0.8,
        track_buffer: int = 30,
        attach: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        super().__init__()
        self.track_thresh = track_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh
        self.track_buffer = track_buffer
        # The parent classes of each child class
        self.attach = {child: set(parents) for child, parents in (attach or {}).items()}
        self._ids = itertools.count(1)
        self._trackers: dict[str, ByteTracker] = {}

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--track-thresh",
            type=_fraction,
            default=0.5,
            help="score of the detections matched first; lower ones only extend "
            "tracks (default: %(default)s)",
        )
        parser.add_argument(
            "--low-thresh",
            type=_fraction,
            default=0.1,
            help="detections scored at most this are ignored (default: %(default)s)",
        )
        parser.add_argument(
            "--new-track-thresh",
            type=_fraction,
            default=0.6,
            help="score a detection needs to start a track (default: %(default)s)",
        )
        parser.add_argument(
            "--match-thresh",
            type=_fraction,
            default=0.8,
            help="highest cost (1 - IoU, weighted by score) of a match "
            "(default: %(default)s)",
        )
        parser.add_argument(
            "--track-buffer",
            type=_positive,
            default=30,
            help="frames a lost object is remembered, to give it back its id "
            "(default: %(default)s)",
        )
        parser.add_argument(
            "--attach",
            type=_attachment,
            action="append",
            default=[],
            metavar="CHILD:PARENT[,PARENT...]",
            help="give each CHILD detection the track_id of the tracked PARENT that "
            "holds the center of its box, as its parent_track_id; repeatable",
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "TrackPlugin":
        return cls(
            args.track_thresh,
            args.low_thresh,
            args.new_track_thresh,
            args.match_thresh,
            args.track_buffer,
            _merge(args.attach),
        )

    def _tracker(self, shm_name: str, frame: int) -> ByteTracker:
        """The tracker of an arena, new when its frame numbers start over (a source
        restarted with the same name)."""
        tracker = self._trackers.get(shm_name)
        if tracker is not None and tracker.frame is not None and frame <= tracker.frame:
            self._log(
                f"{shm_name}: frame {frame} after frame {tracker.frame}, "
                "its tracks start over"
            )
            tracker = None
        if tracker is None:
            tracker = self._trackers[shm_name] = ByteTracker(
                self._ids,
                self.track_thresh,
                self.low_thresh,
                self.new_track_thresh,
                self.match_thresh,
                self.track_buffer,
            )
        return tracker

    def _frame_number(self, meta: Meta, shm_name: str) -> int:
        """The line's `frame_id`, which counts the frames the source skipped too.
        Without one, the next number after the arena's last frame."""
        frame_id = meta.get("frame_id")
        if isinstance(frame_id, int) and _is_uint(frame_id):
            return frame_id
        tracker = self._trackers.get(shm_name)
        if tracker is None or tracker.frame is None:
            return 0
        return tracker.frame + 1

    def process_meta(self, meta: Meta) -> Meta:
        if "memory" not in meta:
            # Not the line of a frame, such as an alert: no source to track
            return meta
        shm_name = _shm_name(meta["memory"])
        raw = meta.get("detections", [])
        if not isinstance(raw, list):
            raise ProtocolError("detections is not a list")
        # Every detection is checked before the tracks change: a bad line leaves
        # them as they were
        detections = [check_detection(d) for d in raw]
        boxes = np.array([d["bbox"] for d in detections], dtype=np.float64)
        scores = np.array([d["score"] for d in detections], dtype=np.float64)

        number = self._frame_number(meta, shm_name)
        track_ids = self._tracker(shm_name, number).update(
            boxes.reshape(-1, 4), scores, number
        )
        for detection, track_id in zip(detections, track_ids):
            if track_id is None:
                # A track_id from an earlier tracker would be wrong now
                detection.pop("track_id", None)
            else:
                detection["track_id"] = track_id
        attach(detections, self.attach)
        return meta


def _shm_name(memory: object) -> str:
    """The arena of a frame's line: the source whose tracks it continues. The
    messages are those of `vpipe.check_line`."""
    if not isinstance(memory, dict):
        raise ProtocolError("memory is missing or not an object")
    shm_name = memory.get("shm_name")
    if not isinstance(shm_name, str):
        raise ProtocolError("memory.shm_name is missing or not a string")
    return shm_name


def _merge(attachments: list[tuple[str, list[str]]]) -> dict[str, set[str]]:
    """The parent classes of each child class, over every --attach."""
    parents: dict[str, set[str]] = {}
    for child, names in attachments:
        parents.setdefault(child, set()).update(names)
    return parents
