#!/usr/bin/env -S uv run --quiet --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Tracks the objects that several calibrated cameras see, on the floor.

    (vpipe-source ... --shm /cam0 & vpipe-source ... --shm /cam1) \\
      | vpipe-detect ... | fuse.py calibration.json --camera /cam0:Camera_0000 ...

Every line goes on, with each detection of a tracked class given:

    "world": [x, y]                 its place on the floor, in meters
    "attributes": {"gid": "F1"}     the id of its track, the same in every camera

The calibration is the one of NVIDIA's PhysicalAI-SmartSpaces: per camera, its
intrinsic and extrinsic matrices, in one world frame in meters. A detection stands
at the center of its box, at half the height of its class (--height): the line of
sight through the center of a box crosses the object near its middle.

The tracks live on the floor, not in the images: one constant-velocity Kalman
filter per object, updated by each camera's frames in turn. An object that several
cameras see is one track, and its detections in one frame of one camera are
matched to the tracks of its class only. Where no camera detects objects (outside
the --floor areas, or outside every camera's frame), a track keeps moving at its
last velocity, its uncertainty grows, and it waits there for a camera to find it.
"""

import argparse
import json
import sys
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

Array = NDArray[np.float64]


# Camera model ----------------------------------------------------------------


@dataclass
class Camera:
    """A pinhole camera, from its matrices: world (meters) → pixels."""

    k: Array  # intrinsic, 3x3
    rotation: Array  # world → camera, 3x3
    translation: Array
    width: int
    height: int

    @property
    def center(self) -> Array:
        center: Array = -self.rotation.T @ self.translation
        return center

    def project(self, world: Array) -> Array:
        """World points (N, 3) to pixels (N, 2), and NaN behind the camera."""
        cam = world @ self.rotation.T + self.translation
        uvw = cam @ self.k.T
        uv: Array = uvw[:, :2] / uvw[:, 2:]
        uv[cam[:, 2] <= 0] = np.nan
        return uv

    def unproject(self, uv: Array, z: float) -> Array:
        """Pixels (N, 2) to the world points (N, 3) on the plane at height z."""
        pixels = np.column_stack([uv, np.ones(len(uv))])
        rays = np.linalg.solve(self.k, pixels.T).T @ self.rotation
        center = self.center
        s = (z - center[2]) / rays[:, 2]
        points: Array = center + rays * s[:, None]
        return points

    def sees(self, world: Array, margin: float) -> bool:
        """Whether a world point (3,) is in the frame, --margin (relative) away from
        its edges: an object cut by an edge is often missed."""
        u, v = self.project(world[None])[0]
        mx, my = margin * self.width, margin * self.height
        return bool(mx <= u <= self.width - mx and my <= v <= self.height - my)


def load(path: str) -> dict[str, Camera]:
    """The cameras of a SmartSpaces calibration.json, by id (Camera_0000)."""
    cameras = {}
    for sensor in json.load(open(path))["sensors"]:
        if sensor.get("type") != "camera":
            continue
        attributes = {a["name"]: a["value"] for a in sensor.get("attributes", [])}
        extrinsic = np.array(sensor["extrinsicMatrix"], float)
        cameras[sensor["id"]] = Camera(
            np.array(sensor["intrinsicMatrix"], float),
            extrinsic[:, :3],
            extrinsic[:, 3],
            int(attributes.get("frameWidth", 1920)),
            int(attributes.get("frameHeight", 1080)),
        )
    return cameras


# Tracking --------------------------------------------------------------------


@dataclass
class Track:
    group: str
    sigma: float  # of its class's detections on the floor, in meters
    height: float  # of the center of its class, for the cameras' views
    state: Array  # x, y, vx, vy
    cov: Array
    time: float  # of its state
    seen: float  # of its last detection
    hits: int = 1
    gid: str | None = None
    missed_since: float | None = None  # where a camera detects, but not detected

    def innovation(self, z: Array, noise: float = 1.0) -> tuple[Array, Array]:
        """The gap to a detection and its covariance: noise multiplies the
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
        k = self.cov @ h.T @ np.linalg.inv(s)
        self.state = self.state + k @ r
        self.cov = (np.eye(4) - k @ h) @ self.cov
        self.seen = self.time
        self.missed_since = None
        self.hits += 1


@dataclass
class Detection:
    line: dict[str, Any]
    index: int
    group: str
    world: Array  # x, y
    height: float
    score: float
    noise: float  # times its class's standard deviation


class FloorTracker:
    def __init__(
        self, args: argparse.Namespace, cameras: list[Camera], sigmas: dict[str, float]
    ) -> None:
        self.args = args
        self.sigmas = sigmas
        self.cameras = cameras
        self.floors: list[tuple[float, ...]] = [
            tuple(float(n) for n in f.split(",")) for f in args.floor
        ]
        self.tracks: list[Track] = []
        self.next_id: dict[str, int] = {}
        self.close_since: dict[tuple[int, int], float] = {}

    def step(self, time: float, detections: list[Detection]) -> None:
        a = self.args
        for track in self.tracks:
            track.predict(time, a.accel)
        groups = {d.group for d in detections} | {t.group for t in self.tracks}
        for group in groups:
            dets, duplicates = self._merge([d for d in detections if d.group == group])
            tracks = [t for t in self.tracks if t.group == group]
            matches, new = self._match(tracks, dets)
            tracked = {id(d): t for t, d in matches}
            for track, det in matches:
                track.update(det.world, det.noise)
                self._label(track, det)
            for det in new:
                sigma = self.sigmas.get(group, 0.5)
                track = Track(
                    group,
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
            for dup, kept in duplicates:
                if id(kept) in tracked:
                    self._label(tracked[id(kept)], dup)
        self._join(time)
        self.tracks = [t for t in self.tracks if not self._gone(t, time)]

    def _join(self, time: float) -> None:
        """Two tracks of a class that stay closer than 2.5 standard deviations of
        its detections for --join seconds are one object: each camera can feed a
        track of its own when they place it apart (a box cut by a frame's edge has
        its center off). The older track is kept."""
        close_since = {}
        dropped = set()
        for i, a in enumerate(self.tracks):
            for b in self.tracks[i + 1 :]:
                if a.group != b.group or id(a) in dropped or id(b) in dropped:
                    continue
                if np.linalg.norm(a.state[:2] - b.state[:2]) > 2.5 * a.sigma:
                    continue
                key = (id(a), id(b))
                since = close_since[key] = self.close_since.get(key, time)
                if time - since >= self.args.join:
                    # The first one in self.tracks is the older
                    dropped.add(id(b))
        self.close_since = close_since
        self.tracks = [t for t in self.tracks if id(t) not in dropped]

    def _match(
        self, tracks: list[Track], dets: list[Detection]
    ) -> tuple[list[tuple[Track, Detection]], list[Detection]]:
        if not tracks or not dets:
            return [], dets
        # The gap in standard deviations (Mahalanobis) gates a pair: a track that
        # coasted through a blind zone is uncertain, and can be found far from
        # where it was predicted. The cost is the pair's negative log-likelihood,
        # so a certain track still wins over an uncertain one at the same place.
        gap = np.zeros((len(tracks), len(dets)))
        cost = np.zeros_like(gap)
        for i, t in enumerate(tracks):
            for j, d in enumerate(dets):
                r, s = t.innovation(d.world)
                gap[i, j] = r @ np.linalg.solve(s, r)
                cost[i, j] = gap[i, j] + np.log(np.linalg.det(s))
        near = np.array(
            [[np.linalg.norm(t.state[:2] - d.world) for d in dets] for t in tracks]
        )
        allowed = (gap <= self.args.gate) | (near <= self.args.near)
        # Gate first: otherwise the assignment trades a close pair for two far ones
        rows, cols = linear_sum_assignment(np.where(allowed, cost, 1e6))
        matches = [(tracks[r], dets[c]) for r, c in zip(rows, cols) if allowed[r, c]]
        matched = {id(d) for _, d in matches}
        return matches, [d for d in dets if id(d) not in matched]

    def _merge(
        self, dets: list[Detection]
    ) -> tuple[list[Detection], list[tuple[Detection, Detection]]]:
        """One detection per object: of the detections of a frame closer than
        --merge on the floor, the best scored one is kept, and the others, as
        (duplicate, kept) pairs, get its track."""
        kept: list[Detection] = []
        duplicates = []
        for det in sorted(dets, key=lambda d: -d.score):
            near = [
                k for k in kept if np.linalg.norm(k.world - det.world) < self.args.merge
            ]
            if near:
                duplicates.append((det, near[0]))
            else:
                kept.append(det)
        return kept, duplicates

    def _label(self, track: Track, det: Detection) -> None:
        if track.gid is None and track.hits >= self.args.min_hits:
            n = self.next_id.get(track.group, 0) + 1
            self.next_id[track.group] = n
            track.gid = f"{track.group[0].upper()}{n}"
        target = det.line["detections"][det.index]
        target["world"] = [round(float(v), 2) for v in track.state[:2]]
        if track.gid is not None:
            target.setdefault("attributes", {})["gid"] = track.gid

    def _detected(self, track: Track) -> bool:
        """Whether a camera should detect the track: all of the floor where it may
        be (2 standard deviations of its place, and its class's size) is in a
        --floor area, and in one camera's frame. A track that was last seen cut by
        a frame's edge is uncertain, and may be out of the frame."""
        x, y = track.state[:2]
        reach = 2 * float(np.sqrt(max(track.cov[0, 0], track.cov[1, 1])))
        reach += track.sigma
        points = [(x, y)] + [
            (x + dx * reach, y + dy * reach)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
        ]
        if self.floors and not all(
            any(x1 <= px <= x2 and y1 <= py <= y2 for x1, y1, x2, y2 in self.floors)
            for px, py in points
        ):
            return False
        return any(
            all(
                c.sees(np.array([px, py, track.height]), self.args.margin)
                for px, py in points
            )
            for c in self.cameras
        )

    def _gone(self, track: Track, time: float) -> bool:
        """A track ends when a camera should have detected it for --max-age
        seconds, or after --blind-age seconds where no camera detects."""
        tentative_age: float = self.args.tentative_age
        blind_age: float = self.args.blind_age
        max_age: float = self.args.max_age
        if track.gid is None:
            return time - track.seen > tentative_age
        if not self._detected(track):
            track.missed_since = None
            return time - track.seen > blind_age
        if track.missed_since is None:
            track.missed_since = max(track.seen, track.time)
        return time - track.missed_since > max_age


# Pipeline --------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("calibration", help="the scene's calibration.json")
    parser.add_argument(
        "--camera",
        action="append",
        required=True,
        metavar="SHM:ID",
        help="an arena and the id of its camera in the calibration (repeat)",
    )
    parser.add_argument(
        "--height",
        default="forklift=2.0,person=1.8",
        help="the classes to track and their height in meters: a box's center is "
        "cast at half of it (default: %(default)s)",
    )
    parser.add_argument(
        "--floor",
        action="append",
        default=[],
        metavar="X1,Y1,X2,Y2",
        help="an area of the floor, in meters, where the cameras detect objects "
        "(repeat; default: everywhere they see)",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.05,
        help="part of each frame's width and height, along its edges, where "
        "objects may be missed (default: %(default)s)",
    )
    parser.add_argument(
        "--gate", type=float, default=13.8, help="squared std devs (chi² 2 dof)"
    )
    parser.add_argument(
        "--near", type=float, default=1.5, help="meters: always close enough"
    )
    parser.add_argument("--merge", type=float, default=0.8, help="meters")
    parser.add_argument(
        "--sigma",
        default="forklift=0.8,person=0.3",
        help="the standard deviation of each class's place on the floor, in meters: "
        "a forklift's box holds its forks or not (default: %(default)s)",
    )
    parser.add_argument("--accel", type=float, default=1.0, help="m/s²")
    parser.add_argument(
        "--cut-noise",
        type=float,
        default=3.0,
        help="times the standard deviation of a box cut by its frame's edge "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--join",
        type=float,
        default=0.5,
        help="seconds two close tracks of a class take to become one",
    )
    parser.add_argument("--min-hits", type=int, default=3)
    parser.add_argument("--max-age", type=float, default=2.0, help="seconds")
    parser.add_argument("--blind-age", type=float, default=30.0, help="seconds")
    parser.add_argument("--tentative-age", type=float, default=0.5, help="seconds")
    parser.add_argument("--sync-lines", type=int, default=8)
    args = parser.parse_args()

    cameras = load(args.calibration)
    arenas: dict[str, Camera] = {}
    for spec in args.camera:
        shm, cam_id = spec.rsplit(":", 1)
        arenas[shm] = cameras[cam_id]
    heights = per_class(args.height)
    sigmas = per_class(args.sigma)
    tracker = FloorTracker(args, list(arenas.values()), sigmas)

    def process(line: dict[str, Any]) -> None:
        memory = line["memory"]
        camera = arenas[memory["shm_name"]]
        frame_h, frame_w = memory["shape"][:2]
        scale = np.array([camera.width / frame_w, camera.height / frame_h])
        dets = []
        for i, det in enumerate(line.get("detections", [])):
            name = det["class"].lower()
            if name not in heights:
                continue
            x1, y1, x2, y2 = det["bbox"]
            uv = np.array([[(x1 + x2) / 2, (y1 + y2) / 2]]) * scale
            point = camera.unproject(uv, heights[name] / 2)[0]
            # A box cut by the frame's edge has its center pulled into the frame
            cut = min(x1, y1, frame_w - x2, frame_h - y2) <= 2
            noise = args.cut_noise if cut else 1.0
            dets.append(
                Detection(line, i, name, point[:2], point[2], det["score"], noise)
            )
        tracker.step(line["pts_ns"] / 1e9, dets)
        write(line)

    # The cameras' lines come in any order: one source may run ahead. The tracker
    # takes them in time order: a line waits until every camera has one waiting,
    # or until its camera has --sync-lines waiting (a camera that stopped).
    queues: dict[str, deque[dict[str, Any]]] = {}

    def oldest() -> dict[str, Any]:
        ready = [q for q in queues.values() if q]
        return min(ready, key=lambda q: int(q[0]["pts_ns"])).popleft()

    for raw in sys.stdin:
        line = json.loads(raw)
        shm = line.get("memory", {}).get("shm_name")
        if shm not in arenas or "pts_ns" not in line:
            write(line)
            continue
        queue = queues.setdefault(shm, deque())
        queue.append(line)
        while len(queues) == len(arenas) and all(queues.values()):
            process(oldest())
        while len(queue) > args.sync_lines:
            process(oldest())
    while any(queues.values()):
        process(oldest())


def per_class(spec: str) -> dict[str, float]:
    """A number per class, from "forklift=2.0,person=1.8"."""
    return {name: float(n) for name, n in (p.split("=") for p in spec.split(","))}


def write(line: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(line, separators=(",", ":")) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except (BrokenPipeError, KeyboardInterrupt):
        sys.exit(0)
