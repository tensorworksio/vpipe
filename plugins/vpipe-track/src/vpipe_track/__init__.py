"""vpipe-track: follows the detections of each source across frames with ByteTrack,
or, with a calibration, the objects of every source together, on the floor.

It reads only the boxes and scores of `detections`, never the pixels
(`process_meta`), and adds the same `track_id` to the detections of one object,
frame after frame. Each source (arena) has its own tracks; ids are unique across
all of them. With --attach, a detection inside a tracked object (a plate in a car)
gets that object's track_id as its `parent_track_id`.

With --calibration, the sources are cameras of one scene, each named after its
camera in the file (the arena /Camera_0000 is the camera Camera_0000): each
detection gets its place on the floor, `world`, and one `track_id` per object,
the same in every camera (see `floor`).
"""

import argparse
import itertools
import threading
import time
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from vpipe import Detection, Meta, ProtocolError, VPipePlugin, check_detection
from vpipe.protocol import _is_uint

from .bytetrack import ByteTracker
from .calibration import Camera, Polygon, load_calibration
from .floor import FloorOptions, FloorTracker

# Seconds without a line after which a source no longer holds the lines of the
# others back, in the floor mode: it stopped, or lags far behind
SOURCE_TIMEOUT = 1.0
# How often the lines held are checked while no line comes, in seconds: the
# sources may be waiting for the slots that these lines hold
CHECK_EVERY = 0.1


def _fraction(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")
    return value


def _similarity(text: str) -> float:
    value = float(text)
    if not -1 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not a similarity in [-1, 1]")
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


def _non_negative(text: str) -> float:
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text} is negative")
    return value


def _per_class(text: str) -> dict[str, float]:
    """`CLASS=M,CLASS=M` as a number of meters per class."""
    values = {}
    for part in text.split(","):
        name, equal, number = part.partition("=")
        try:
            value = float(number)
        except ValueError:
            value = -1.0
        if not equal or not name or not value > 0:
            raise argparse.ArgumentTypeError(
                f"{text} is not CLASS=METERS[,CLASS=METERS...], with positive meters"
            )
        values[name] = value
    return values


def _rectangle(text: str) -> Polygon:
    """`X1,Y1,X2,Y2` as the polygon of that rectangle."""
    try:
        x1, y1, x2, y2 = (float(n) for n in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text} is not X1,Y1,X2,Y2") from None
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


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


@dataclass
class _Held:
    """A line of the floor mode, waiting for a frame of the other sources."""

    meta: Meta
    camera: Camera
    time: float  # in seconds
    detections: list[Detection]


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

    --calibration calibration.json tracks the objects of all the sources together,
    on the floor, in meters: the sources are calibrated cameras of one scene, each
    arena named after its camera in the file (vpipe-source --shm /Camera_0000).
    The file is in NVIDIA Metropolis' format. Each detection of a class of
    --height gets "world": [x, y], its place on the floor, and a track_id that
    is the same in every camera. The frames of the sources are taken in the order
    of their times (--time): a line waits for a frame of every other source.

    --reid, after vpipe-reid, has the floor tracks learn how their objects look,
    from the detections' Re-ID embeddings: a detection goes to the track it looks
    like, two people side by side who look different stay two, and a person whose
    track ended takes back their id when they are found again.
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        match_thresh: float = 0.8,
        track_buffer: int = 30,
        attach: Mapping[str, Iterable[str]] | None = None,
        cameras: Mapping[str, Camera] | None = None,
        floor: FloorOptions | None = None,
        time_field: str = "pts_ns",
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
        # The floor mode: the cameras by id, and the tracker of them all
        self.cameras = dict(cameras or {})
        self.floor: FloorTracker | None = None
        if floor is not None:
            if not self.cameras:
                raise ValueError("the floor mode needs a calibration")
            self.floor = FloorTracker(list(self.cameras.values()), floor, self._ids)
        self.time_field = time_field
        # The lines waiting for a frame of the other sources, by arena, and when
        # each source's last line came. The lock covers them and the tracks: a
        # thread checks the lines held while no line comes
        self._waiting: dict[str, deque[_Held]] = {}
        self._last_line: dict[str, float] = {}
        self._unknown: set[str] = set()
        self._clock = time.monotonic
        self._lock = threading.Lock()
        self._finished = False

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
        floor = parser.add_argument_group(
            "floor mode",
            "with --calibration: one track per object over all the sources, on the "
            "floor, in meters",
        )
        floor.add_argument(
            "--calibration",
            metavar="FILE",
            help="calibration.json of the cameras, in NVIDIA Metropolis' format: "
            "each source's arena is named after its camera (/Camera_0000)",
        )
        floor.add_argument(
            "--height",
            type=_per_class,
            metavar="CLASS=M[,CLASS=M...]",
            help="the classes to track, and their height in meters: a box's center "
            "is placed at half of it (required with --calibration)",
        )
        floor.add_argument(
            "--sigma",
            type=_per_class,
            default={},
            metavar="CLASS=M[,CLASS=M...]",
            help="how far from the object a camera places it, in meters (standard "
            "deviation; default: 0.5 for each class)",
        )
        floor.add_argument(
            "--floor",
            type=_rectangle,
            action="append",
            default=[],
            metavar="X1,Y1,X2,Y2",
            help="a rectangle of the floor, in meters, where the cameras detect "
            "objects; repeatable (default: wherever they see)",
        )
        floor.add_argument(
            "--margin",
            type=_fraction,
            default=0.05,
            help="part of each frame's width and height, along its edges, where "
            "objects may be missed (default: %(default)s)",
        )
        floor.add_argument(
            "--cut-noise",
            type=_non_negative,
            default=3.0,
            help="times less a box cut by its frame's edge counts (its standard "
            "deviation times this; default: %(default)s)",
        )
        floor.add_argument(
            "--join",
            type=_non_negative,
            default=0.5,
            help="seconds two tracks of a class must stay close to become one "
            "(default: %(default)s)",
        )
        floor.add_argument(
            "--max-age",
            type=_non_negative,
            default=2.0,
            help="seconds a track lasts where a camera should detect it but doesn't "
            "(default: %(default)s)",
        )
        floor.add_argument(
            "--blind-age",
            type=_non_negative,
            default=30.0,
            help="seconds a track lasts where no camera detects objects "
            "(default: %(default)s)",
        )
        floor.add_argument(
            "--accel",
            type=_non_negative,
            default=1.0,
            help="the standard deviation of an object's acceleration, in m/s²: how "
            "fast the place of a track that isn't detected grows uncertain "
            "(default: %(default)s)",
        )
        floor.add_argument(
            "--reid",
            nargs="?",
            const="reid",
            metavar="ATTRIBUTE",
            help="have the tracks learn how their objects look, from the detections' "
            "Re-ID embeddings, in this attribute (vpipe-reid's; default when given "
            "without a name: reid)",
        )
        floor.add_argument(
            "--reid-weight",
            type=_non_negative,
            default=10.0,
            help="with --reid: what a match costs per unit of cosine distance "
            "between a track's look and a detection's, against the squared "
            "standard deviations of their gap on the floor (default: %(default)s)",
        )
        floor.add_argument(
            "--reid-thresh",
            type=_similarity,
            default=0.7,
            help="with --reid: the cosine similarity over which two looks are one "
            "object: a new track takes back the id of an ended one, close tracks "
            "or detections become one (default: %(default)s)",
        )
        floor.add_argument(
            "--reid-age",
            type=_non_negative,
            default=60.0,
            help="with --reid: seconds an ended track can be found again by its "
            "look (default: %(default)s)",
        )
        floor.add_argument(
            "--time",
            choices=["pts_ns", "timestamp_ns"],
            default="pts_ns",
            help="the time of a frame: pts_ns, its time in its video, for files "
            "that start together; timestamp_ns, when it was read, for live cameras "
            "(default: %(default)s)",
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "TrackPlugin":
        cameras = None
        floor = None
        if args.calibration is not None:
            if args.height is None:
                raise SystemExit(
                    "vpipe-track: --calibration needs --height: the classes to track "
                    "on the floor, and their height (--height person=1.8)"
                )
            cameras = load_calibration(args.calibration)
            floor = FloorOptions(
                heights=args.height,
                sigmas=args.sigma,
                floors=args.floor,
                margin=args.margin,
                cut_noise=args.cut_noise,
                join=args.join,
                max_age=args.max_age,
                blind_age=args.blind_age,
                accel=args.accel,
                reid=args.reid,
                reid_weight=args.reid_weight,
                reid_thresh=args.reid_thresh,
                reid_age=args.reid_age,
            )
        elif args.height is not None or args.floor or args.reid is not None:
            raise SystemExit(
                "vpipe-track: --height, --floor and --reid need --calibration"
            )
        return cls(
            args.track_thresh,
            args.low_thresh,
            args.new_track_thresh,
            args.match_thresh,
            args.track_buffer,
            _merge(args.attach),
            cameras,
            floor,
            args.time,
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

    def process_meta(self, meta: Meta) -> Meta | list[Meta]:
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
        if self.floor is not None:
            return self._hold(meta, shm_name, detections)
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

    # The floor mode -----------------------------------------------------------

    def _hold(
        self, meta: Meta, shm_name: str, detections: list[Detection]
    ) -> list[Meta]:
        """Holds the line until every source that is still sending has a frame
        waiting, then tracks the waiting frames in the order of their times, and
        writes them with `emit`: the thread that checks the lines held writes
        too, and the lines of each source stay in order."""
        camera = self.cameras.get(shm_name.lstrip("/"))
        if camera is None:
            if shm_name not in self._unknown:
                self._unknown.add(shm_name)
                self._log(
                    f"{shm_name}: no camera {shm_name.lstrip('/')} in the "
                    f"calibration (it has {', '.join(self.cameras)}): its lines "
                    "pass on untracked"
                )
            return [meta]
        frame_time = meta.get(self.time_field)
        if not isinstance(frame_time, int) or isinstance(frame_time, bool):
            raise ProtocolError(
                f"{self.time_field} is missing or not an integer: the floor mode "
                "takes the frames in the order of their times (see --time)"
            )
        _frame_size(meta["memory"])  # checked now, before the line waits
        with self._lock:
            held = _Held(meta, camera, frame_time / 1e9, detections)
            self._waiting.setdefault(shm_name, deque()).append(held)
            self._last_line[shm_name] = self._clock()
            self._track_ready()
        return []

    def _track_ready(self) -> None:
        """Tracks and writes the waiting lines, oldest first, while every source
        that sent a line in the last SOURCE_TIMEOUT seconds has one waiting.
        Called with the lock held."""
        now = self._clock()
        while any(self._waiting.values()):
            sending = [
                queue
                for shm_name, queue in self._waiting.items()
                if now - self._last_line[shm_name] < SOURCE_TIMEOUT
            ]
            if not all(sending):
                return
            self.emit(self._track_oldest())

    def _track_oldest(self) -> Meta:
        queue = min((q for q in self._waiting.values() if q), key=lambda q: q[0].time)
        held = queue.popleft()
        assert self.floor is not None
        self.floor.update(
            held.time, held.camera, _frame_size(held.meta["memory"]), held.detections
        )
        attach(held.detections, self.attach)
        return held.meta

    def _check_held_lines(self) -> None:
        """Releases the lines held for a source that stopped, while no line
        comes: their sources may wait for the slots they hold."""
        while True:
            time.sleep(CHECK_EVERY)
            with self._lock:
                if self._finished:
                    return
                self._track_ready()

    def run(self) -> None:
        if self.floor is not None:
            threading.Thread(
                target=self._check_held_lines, name="vpipe-track-floor", daemon=True
            ).start()
        super().run()

    def finish(self) -> None:
        # The lines still waiting at the end of the input
        with self._lock:
            self._finished = True
            while any(self._waiting.values()):
                self.emit(self._track_oldest())


def _frame_size(memory: dict[str, object]) -> tuple[int, int]:
    """The (width, height) of a line's frame."""
    shape = memory.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or not all(isinstance(n, int) and n > 0 for n in shape)
    ):
        raise ProtocolError("memory.shape is missing or not [height, width, channels]")
    return shape[1], shape[0]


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
