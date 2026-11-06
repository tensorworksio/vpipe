"""ByteTrack: multi-object tracking by associating every detection box.

A port of the reference implementation (https://github.com/ifzhang/ByteTrack, MIT
license) to NumPy and SciPy. ByteTrack follows each object with a Kalman filter and
matches the filters' predictions to the detections of each frame by IoU, in two
rounds: the confident detections first, then the low-score ones, which keep a track
alive through an occlusion or a blurred frame instead of being thrown away.

Two changes from the reference:

- Frames may be missing: `update` takes the frame's number, and the filters predict
  one step per frame since the last one. A source skips frames when the pipeline is
  slower than its input (`--leaky downstream`), and the objects kept moving.
- A track gets its id when it is confirmed, so ids count up without gaps.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment

Array = npt.NDArray[np.float64]


def boxes_to_xyah(boxes: Array) -> Array:
    """(N, 4) x1, y1, x2, y2 boxes as (N, 4) center x, center y, aspect, height.

    Boxes without width or height get 1e-3 px, to keep the aspect ratio finite.
    """
    wh = np.maximum(boxes[:, 2:] - boxes[:, :2], 1e-3)
    center = boxes[:, :2] + wh / 2
    return np.column_stack([center, wh[:, 0] / wh[:, 1], wh[:, 1]])


def xyah_to_box(xyah: Array) -> Array:
    """(4,) center x, center y, aspect, height as an x1, y1, x2, y2 box."""
    x, y, aspect, height = xyah[:4]
    width = aspect * height
    return np.array([x - width / 2, y - height / 2, x + width / 2, y + height / 2])


def iou(a: Array, b: Array) -> Array:
    """(N, M) intersection over union of (N, 4) and (M, 4) x1, y1, x2, y2 boxes."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.clip(bottom_right - top_left, 0, None)
    inter = overlap[..., 0] * overlap[..., 1]
    area_a = np.prod(np.clip(a[:, 2:] - a[:, :2], 0, None), axis=1)
    area_b = np.prod(np.clip(b[:, 2:] - b[:, :2], 0, None), axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    result: Array = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
    return result


def linear_assignment(
    cost: Array, limit: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """The pairs of rows and columns of least total cost, none above `limit`.

    Like the reference's `lap.lapjv(cost, extend_cost=True, cost_limit=limit)`:
    leaving a row or a column unmatched costs `limit / 2`, so a pair is only made
    when it costs less than leaving both unmatched. Returns the pairs, then the
    unmatched rows and columns.
    """
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        return [], list(range(rows)), list(range(cols))
    # Rows and columns of dummies: row i can pair with column cols + i, and
    # column j with row rows + j, at limit / 2. Dummies pair together for free.
    extended = np.full((rows + cols, cols + rows), np.inf)
    extended[:rows, :cols] = np.where(cost <= limit, cost, np.inf)
    extended[:rows, cols:][np.diag_indices(rows)] = limit / 2
    extended[rows:, :cols][np.diag_indices(cols)] = limit / 2
    extended[rows:, cols:] = 0
    row_ind, col_ind = linear_sum_assignment(extended)
    pairs = [
        (int(r), int(c)) for r, c in zip(row_ind, col_ind) if r < rows and c < cols
    ]
    matched_rows = {r for r, _ in pairs}
    matched_cols = {c for _, c in pairs}
    return (
        pairs,
        [r for r in range(rows) if r not in matched_rows],
        [c for c in range(cols) if c not in matched_cols],
    )


class KalmanFilter:
    """A constant-velocity Kalman filter on center x, center y, aspect ratio and
    height, and their velocities: ByteTrack's (and DeepSORT's) motion model.

    The noise grows with the box's height, so that big, close objects may move more
    pixels per frame than small, far ones.
    """

    std_position = 1 / 20
    std_velocity = 1 / 160

    def __init__(self) -> None:
        self.motion = np.eye(8)
        self.motion[:4, 4:] = np.eye(4)  # one frame per step
        self.measure = np.eye(4, 8)

    def initiate(self, xyah: Array) -> tuple[Array, Array]:
        """The state of a new track at a measured box, still without velocity."""
        mean = np.concatenate([xyah, np.zeros(4)])
        height = xyah[3]
        std = [
            2 * self.std_position * height,
            2 * self.std_position * height,
            1e-2,
            2 * self.std_position * height,
            10 * self.std_velocity * height,
            10 * self.std_velocity * height,
            1e-5,
            10 * self.std_velocity * height,
        ]
        return mean, np.diag(np.square(std))

    def predict(self, mean: Array, covariance: Array) -> tuple[Array, Array]:
        """The state one frame later."""
        height = mean[3]
        std = [
            self.std_position * height,
            self.std_position * height,
            1e-2,
            self.std_position * height,
            self.std_velocity * height,
            self.std_velocity * height,
            1e-5,
            self.std_velocity * height,
        ]
        mean = self.motion @ mean
        covariance = self.motion @ covariance @ self.motion.T + np.diag(np.square(std))
        return mean, covariance

    def update(
        self, mean: Array, covariance: Array, xyah: Array
    ) -> tuple[Array, Array]:
        """The state corrected by a measured box."""
        height = mean[3]
        std = [self.std_position * height, self.std_position * height, 1e-1]
        std.append(self.std_position * height)
        projected_mean = self.measure @ mean
        projected_cov = self.measure @ covariance @ self.measure.T + np.diag(
            np.square(std)
        )
        # gain = P H^T S^-1, with S symmetric
        gain = np.linalg.solve(projected_cov, self.measure @ covariance).T
        mean = mean + gain @ (xyah - projected_mean)
        covariance = covariance - gain @ projected_cov @ gain.T
        return mean, covariance


class State(Enum):
    TRACKED = auto()  # matched on the last frame
    LOST = auto()  # unmatched since, kept for `track_buffer` frames
    REMOVED = auto()


@dataclass(eq=False)
class Track:
    mean: Array
    covariance: Array
    score: float
    start_frame: int
    # The last frame on which a detection matched the track
    frame: int
    # The detection it matched on that frame: its index in `update`'s boxes
    detection: int
    # A new track is confirmed on its second frame, or at once on the tracker's
    # first frame. Only confirmed tracks have an id.
    confirmed: bool = False
    track_id: int | None = None
    state: State = State.TRACKED

    @property
    def box(self) -> Array:
        """Where the filter puts the object, as x1, y1, x2, y2."""
        return xyah_to_box(self.mean)


def _boxes(tracks: list[Track]) -> Array:
    return np.array([t.box for t in tracks]).reshape(-1, 4)


def _fuse_score(cost: Array, scores: Array) -> Array:
    """IoU costs weighted by the detections' scores, as the reference does on its
    first round: a confident detection wins over a doubtful one that overlaps as much.
    """
    fused: Array = 1 - (1 - cost) * scores[None, :]
    return fused


class ByteTracker:
    """Tracks the detections of one video, frame by frame.

    `track_thresh`: detections scored at least this are matched in the first round;
    those above `low_thresh` only in the second, to tracks the first round left
    unmatched. `new_track_thresh`: score a detection needs to start a track.
    `match_thresh`: the highest cost (1 - IoU, weighted by score) of a first-round
    match. `track_buffer`: frames a lost track is kept, to be found again.
    `ids`: where track ids come from, shared by the trackers of several videos so
    that their ids never collide.
    """

    def __init__(
        self,
        ids: Iterator[int],
        track_thresh: float = 0.5,
        low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        match_thresh: float = 0.8,
        track_buffer: int = 30,
    ) -> None:
        self.ids = ids
        self.track_thresh = track_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh
        self.track_buffer = track_buffer
        self.kalman = KalmanFilter()
        self.tracked: list[Track] = []
        self.lost: list[Track] = []
        # The number of the last frame, None before the first one
        self.frame: int | None = None

    def update(self, boxes: Array, scores: Array, frame: int) -> list[int | None]:
        """Matches the (N, 4) x1, y1, x2, y2 `boxes` of a frame, scored `scores`.

        `frame` is the frame's number, greater than the previous one's: missing
        numbers are frames that weren't seen. Returns the track id of each box, or
        None for a box no confirmed track has.
        """
        steps = 1 if self.frame is None else frame - self.frame
        if steps < 1:
            raise ValueError(f"frame {frame} comes after frame {self.frame}")
        first = self.frame is None
        self.frame = frame
        xyah = boxes_to_xyah(boxes)

        high = np.flatnonzero(scores >= self.track_thresh)
        low = np.flatnonzero((scores > self.low_thresh) & (scores < self.track_thresh))

        unconfirmed = [t for t in self.tracked if not t.confirmed]
        pool = [t for t in self.tracked if t.confirmed] + self.lost
        for track in pool:
            if track.state is not State.TRACKED:
                track.mean[7] = 0  # a lost box stops growing or shrinking
            for _ in range(min(steps, self.track_buffer + 1)):
                track.mean, track.covariance = self.kalman.predict(
                    track.mean, track.covariance
                )

        # First round: the confident detections, to every track
        cost = _fuse_score(1 - iou(_boxes(pool), boxes[high]), scores[high])
        pairs, unmatched, left = linear_assignment(cost, self.match_thresh)
        for t, d in pairs:
            self._match(pool[t], int(high[d]), xyah, scores, frame)

        # Second round: the low-score detections, to the tracks matched on the
        # previous frame. A track that stays unmatched is lost.
        remaining = [pool[t] for t in unmatched if pool[t].state is State.TRACKED]
        cost = 1 - iou(_boxes(remaining), boxes[low])
        pairs, unmatched, _ = linear_assignment(cost, 0.5)
        for t, d in pairs:
            self._match(remaining[t], int(low[d]), xyah, scores, frame)
        for t in unmatched:
            remaining[t].state = State.LOST

        # Tracks started on the previous frame: confirmed by a confident detection,
        # or removed
        rest = high[left]
        cost = _fuse_score(1 - iou(_boxes(unconfirmed), boxes[rest]), scores[rest])
        pairs, unmatched, left = linear_assignment(cost, 0.7)
        for t, d in pairs:
            self._match(unconfirmed[t], int(rest[d]), xyah, scores, frame)
        for t in unmatched:
            unconfirmed[t].state = State.REMOVED

        # The confident detections left start new tracks
        new = []
        for d in rest[left]:
            if scores[d] >= self.new_track_thresh:
                mean, covariance = self.kalman.initiate(xyah[d])
                track = Track(mean, covariance, float(scores[d]), frame, frame, int(d))
                if first:
                    self._confirm(track)
                new.append(track)

        for track in self.lost:
            if frame - track.frame > self.track_buffer:
                track.state = State.REMOVED

        tracks = self.tracked + self.lost + new
        self.tracked = [t for t in tracks if t.state is State.TRACKED]
        self.lost = [t for t in tracks if t.state is State.LOST]
        self._remove_duplicates()

        ids: list[int | None] = [None] * len(boxes)
        for track in self.tracked:
            if track.confirmed:
                ids[track.detection] = track.track_id
        return ids

    def _match(
        self, track: Track, d: int, xyah: Array, scores: Array, frame: int
    ) -> None:
        track.mean, track.covariance = self.kalman.update(
            track.mean, track.covariance, xyah[d]
        )
        track.score = float(scores[d])
        track.frame = frame
        track.detection = d
        track.state = State.TRACKED
        self._confirm(track)

    def _confirm(self, track: Track) -> None:
        track.confirmed = True
        if track.track_id is None:
            track.track_id = next(self.ids)

    def _remove_duplicates(self) -> None:
        """A tracked and a lost track on the same object (IoU above 0.85): keeps the
        one tracked for longer, as the reference does."""
        overlap = iou(_boxes(self.tracked), _boxes(self.lost))
        for t, l in zip(*np.nonzero(overlap > 0.85)):
            tracked, lost = self.tracked[t], self.lost[l]
            if tracked.frame - tracked.start_frame > lost.frame - lost.start_frame:
                lost.state = State.REMOVED
            else:
                tracked.state = State.REMOVED
        self.tracked = [t for t in self.tracked if t.state is State.TRACKED]
        self.lost = [t for t in self.lost if t.state is State.LOST]
