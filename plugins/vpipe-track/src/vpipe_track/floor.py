"""Tracking on the floor, over the calibrated cameras of a pipeline.

Each detection of a class with a height is placed on the floor, in meters: a
pinhole camera casts the center of its box on the plane at half the height of its
class (the line of sight through the center of a box crosses the object near its
middle), and a camera known by a homography casts the bottom of its box on the
floor. The tracks live on the floor, not in the images: one constant-velocity
Kalman filter per object, which the frames of every camera update, in the order of
their times. An object that several cameras see is one track, with one track_id.

Where no camera detects objects (outside the floor areas, or outside every
camera's frame), a track keeps moving at its last velocity, its uncertainty grows,
and it waits there for a camera to find it again.
"""

import itertools
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from vpipe import Detection

from .calibration import Array, Camera, Polygon, inside_polygon

# Squared standard deviations (Mahalanobis) under which a detection may match a
# track: the 99.9% quantile of a chi-squared with 2 degrees of freedom
GATE = 13.8
# Meters under which a detection may always match a track, however certain it is
NEAR = 1.5
# Meters under which two detections of a class in one frame are one object
MERGE = 0.8
# Detections a track needs before it gets its track_id
MIN_HITS = 3
# Seconds after which a track that never got its id ends without a detection
TENTATIVE_AGE = 0.5
# Pixels from its frame's edge under which a box is cut by the edge
CUT_PIXELS = 2.0


@dataclass
class FloorOptions:
    """How the floor tracker works: the options of `vpipe-track --calibration`."""

    # The classes tracked, and their height in meters
    heights: dict[str, float]
    # The standard deviation of each class's place on the floor, in meters
    sigmas: dict[str, float] = field(default_factory=dict)
    default_sigma: float = 0.5
    # The parts of the floor where the cameras detect objects (empty: all)
    floors: list[Polygon] = field(default_factory=list)
    # The part of each frame's width and height, along its edges, where objects
    # may be missed
    margin: float = 0.05
    # Times the standard deviation of a box cut by its frame's edge
    cut_noise: float = 3.0
    # Seconds two close tracks of a class take to become one
    join: float = 0.5
    # Seconds a track lasts where a camera should detect it, but doesn't
    max_age: float = 2.0
    # Seconds a track lasts where no camera detects
    blind_age: float = 30.0
    # The standard deviation of an object's acceleration, in m/s²: how fast the
    # uncertainty of a track that isn't detected grows
    accel: float = 1.0

    def sigma(self, name: str) -> float:
        return self.sigmas.get(name, self.default_sigma)


@dataclass
class Track:
    name: str  # its class
    sigma: float  # of its class's detections on the floor, in meters
    height: float  # of the point its detections are placed at, in meters
    state: Array  # x, y, vx, vy
    cov: Array
    time: float  # of its state, in seconds
    seen: float  # of its last detection
    hits: int = 1
    track_id: int | None = None
    # Since when a camera should detect it, but doesn't
    missed_since: float | None = None

    def innovation(self, z: Array, noise: float = 1.0) -> tuple[Array, Array]:
        """The gap to a detection, and its covariance: `noise` multiplies the
        detection's standard deviation."""
        s: Array = self.cov[:2, :2] + np.eye(2) * (self.sigma * noise) ** 2
        r: Array = z - self.state[:2]
        return r, s

    def predict(self, time: float, accel: float) -> None:
        dt = max(0.0, time - self.time)
        if dt == 0:
            return
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        g = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.state = f @ self.state
        self.cov = f @ self.cov @ f.T + g @ g.T * accel**2
        self.time = time

    def update(self, z: Array, noise: float = 1.0) -> None:
        h = np.eye(2, 4)
        r, s = self.innovation(z, noise)
        gain = self.cov @ h.T @ np.linalg.inv(s)
        self.state = self.state + gain @ r
        self.cov = (np.eye(4) - gain @ h) @ self.cov
        self.seen = self.time
        self.missed_since = None
        self.hits += 1


@dataclass
class _Placed:
    """A detection placed on the floor."""

    detection: Detection
    name: str
    world: Array  # x, y
    height: float
    score: float
    noise: float  # times its class's standard deviation


class FloorTracker:
    """The tracks of the objects that the cameras see, on the floor."""

    def __init__(
        self,
        cameras: list[Camera],
        options: FloorOptions,
        ids: Iterator[int] | None = None,
    ) -> None:
        self.cameras = cameras
        self.options = options
        self.tracks: list[Track] = []
        self._ids = ids if ids is not None else itertools.count(1)
        # Since when two tracks (by their id()) are close
        self._close_since: dict[tuple[int, int], float] = {}

    def update(
        self,
        time: float,
        camera: Camera,
        frame_size: tuple[int, int],
        detections: list[Detection],
    ) -> None:
        """Tracks the detections of one frame of `camera`, of `frame_size` (width,
        height), taken at `time` (seconds). Each detection of a class with a
        height gets `world`, the place of its track on the floor, and the
        `track_id` of its track once it has one. The other detections are left
        as they are."""
        placed = self._place(camera, frame_size, detections)
        for track in self.tracks:
            track.predict(time, self.options.accel)
        names = {p.name for p in placed}
        for name in names:
            dets, duplicates = self._merge([p for p in placed if p.name == name])
            tracks = [t for t in self.tracks if t.name == name]
            matches, new = self._match(tracks, dets)
            tracked = {id(d): t for t, d in matches}
            for track, det in matches:
                track.update(det.world, det.noise)
                self._label(track, det)
            for det in new:
                sigma = self.options.sigma(name)
                track = Track(
                    name,
                    sigma,
                    det.height,
                    np.array([*det.world, 0.0, 0.0]),
                    np.diag([sigma**2, sigma**2, 4.0, 4.0]),
                    time,
                    time,
                )
                self.tracks.append(track)
                self._label(track, det)
                tracked[id(det)] = track
            for duplicate, kept in duplicates:
                self._label(tracked[id(kept)], duplicate)
        self._join(time)
        self.tracks = [t for t in self.tracks if not self._gone(t, time)]

    def _place(
        self, camera: Camera, frame_size: tuple[int, int], detections: list[Detection]
    ) -> list[_Placed]:
        frame_w, frame_h = frame_size
        width, height = camera.size or frame_size
        scale = np.array([width / frame_w, height / frame_h])
        placed = []
        for det in detections:
            name = det["class"]
            if name not in self.options.heights:
                continue
            x1, y1, x2, y2 = det["bbox"]
            if camera.pinhole:
                # The center of the box, at half the object's height
                z = self.options.heights[name] / 2
                point = np.array([[(x1 + x2) / 2, (y1 + y2) / 2]])
            else:
                # A homography only knows the floor: the bottom of the box
                z = 0.0
                point = np.array([[(x1 + x2) / 2, y2]])
            world = camera.to_world(point * scale, z)[0]
            if not np.isfinite(world).all():
                continue  # above the horizon
            # A box cut by its frame's edge has its center pulled into the frame
            cut = min(x1, y1, frame_w - x2, frame_h - y2) <= CUT_PIXELS
            noise = self.options.cut_noise if cut else 1.0
            placed.append(_Placed(det, name, world[:2], z, det["score"], noise))
        return placed

    def _match(
        self, tracks: list[Track], dets: list[_Placed]
    ) -> tuple[list[tuple[Track, _Placed]], list[_Placed]]:
        if not tracks or not dets:
            return [], dets
        # The gap in standard deviations (Mahalanobis) gates a pair: a track that
        # coasted through a blind zone is uncertain, and can be found far from
        # where it was predicted. The cost is the pair's negative log-likelihood,
        # so a certain track still wins over an uncertain one at the same place.
        # A box cut by an edge counts less in the update, but not in the gate: it
        # would match far tracks otherwise
        gap = np.zeros((len(tracks), len(dets)))
        cost = np.zeros_like(gap)
        near = np.zeros_like(gap)
        for i, track in enumerate(tracks):
            for j, det in enumerate(dets):
                r, s = track.innovation(det.world)
                gap[i, j] = r @ np.linalg.solve(s, r)
                cost[i, j] = gap[i, j] + np.log(np.linalg.det(s))
                near[i, j] = np.linalg.norm(r)
        allowed = (gap <= GATE) | (near <= NEAR)
        # Gate first: otherwise the assignment trades a close pair for two far ones
        rows, cols = linear_sum_assignment(np.where(allowed, cost, 1e6))
        matches = [(tracks[r], dets[c]) for r, c in zip(rows, cols) if allowed[r, c]]
        matched = {id(d) for _, d in matches}
        return matches, [d for d in dets if id(d) not in matched]

    @staticmethod
    def _merge(
        dets: list[_Placed],
    ) -> tuple[list[_Placed], list[tuple[_Placed, _Placed]]]:
        """One detection per object: of the detections of a frame closer than
        MERGE on the floor, the best scored one is kept, and the others, as
        (duplicate, kept) pairs, get its track."""
        kept: list[_Placed] = []
        duplicates = []
        for det in sorted(dets, key=lambda d: -d.score):
            near = [k for k in kept if np.linalg.norm(k.world - det.world) < MERGE]
            if near:
                duplicates.append((det, near[0]))
            else:
                kept.append(det)
        return kept, duplicates

    def _join(self, time: float) -> None:
        """Two tracks of a class that stay closer than 2.5 standard deviations of
        its detections for `join` seconds are one object: each camera can feed a
        track of its own when they place it apart (a box cut by a frame's edge
        has its center off). The older track is kept."""
        close_since = {}
        dropped = set()
        for i, a in enumerate(self.tracks):
            for b in self.tracks[i + 1 :]:
                if a.name != b.name or id(a) in dropped or id(b) in dropped:
                    continue
                if np.linalg.norm(a.state[:2] - b.state[:2]) > 2.5 * a.sigma:
                    continue
                key = (id(a), id(b))
                since = close_since[key] = self._close_since.get(key, time)
                if time - since >= self.options.join:
                    # The first one in self.tracks is the older
                    dropped.add(id(b))
        self._close_since = close_since
        self.tracks = [t for t in self.tracks if id(t) not in dropped]

    def _label(self, track: Track, det: _Placed) -> None:
        if track.track_id is None and track.hits >= MIN_HITS:
            track.track_id = next(self._ids)
        det.detection["world"] = [round(float(v), 2) for v in track.state[:2]]
        if track.track_id is None:
            # A track_id from an earlier stage would be wrong now
            det.detection.pop("track_id", None)
        else:
            det.detection["track_id"] = track.track_id

    def detectable(self, track: Track) -> bool:
        """Whether a camera should detect the track: all of the floor where it may
        be (2 standard deviations of its place, plus its class's) is on the floor
        areas, and in one camera's frame. A track that was last seen cut by a
        frame's edge is uncertain, and may be out of the frame."""
        x, y = track.state[:2]
        reach = 2 * float(np.sqrt(max(track.cov[0, 0], track.cov[1, 1])))
        reach += track.sigma
        points = [(x, y)] + [
            (x + dx * reach, y + dy * reach)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
        ]
        floors = self.options.floors
        if floors and not all(
            any(inside_polygon(px, py, area) for area in floors) for px, py in points
        ):
            return False
        world = np.array([(px, py, track.height) for px, py in points])
        return any(
            camera.size is not None and camera.sees(world, self.options.margin)
            for camera in self.cameras
        )

    def _gone(self, track: Track, time: float) -> bool:
        """A track ends when a camera should have detected it for `max_age`
        seconds, or after `blind_age` seconds where no camera detects."""
        if track.track_id is None:
            return time - track.seen > TENTATIVE_AGE
        if not self.detectable(track):
            track.missed_since = None
            return time - track.seen > self.options.blind_age
        if track.missed_since is None:
            track.missed_since = max(track.seen, track.time)
        return time - track.missed_since > self.options.max_age
