"""vpipe-track: follows the detections of each source across frames with ByteTrack.

It reads only the boxes and scores of `detections`, never the pixels, and adds the
same `track_id` to the detections of one object, frame after frame. Each source
(arena) has its own tracks; ids are unique across all of them.
"""

import argparse
import itertools

import numpy as np

from ..plugin import Frame, Meta, VPipePlugin
from ..protocol import ProtocolError, _is_uint, check_detection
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


class TrackPlugin(VPipePlugin):
    """Tracks objects across frames with ByteTrack, and gives each one a track_id.

    Put it after a detector. Each detection of a tracked object gets the object's
    `track_id`, the same on every frame. A new object gets its id on its second
    frame. Detections scored under --track-thresh only extend existing tracks: to
    use them, lower the detector's own threshold (vpipe-detect --conf 0.1). Only
    the boxes are read: about 1.5 ms per frame for 20 objects, on the CPU.
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        match_thresh: float = 0.8,
        track_buffer: int = 30,
    ) -> None:
        super().__init__()
        self.track_thresh = track_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh
        self.track_buffer = track_buffer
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

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "TrackPlugin":
        return cls(
            args.track_thresh,
            args.low_thresh,
            args.new_track_thresh,
            args.match_thresh,
            args.track_buffer,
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

    def process_frame(self, frame: Frame, meta: Meta) -> Meta:
        raw = meta.get("detections", [])
        if not isinstance(raw, list):
            raise ProtocolError("detections is not a list")
        # Every detection is checked before the tracks change: a bad line leaves
        # them as they were
        detections = [check_detection(d) for d in raw]
        boxes = np.array([d["bbox"] for d in detections], dtype=np.float64)
        scores = np.array([d["score"] for d in detections], dtype=np.float64)

        shm_name = meta["memory"]["shm_name"]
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
        return meta


if __name__ == "__main__":
    TrackPlugin.main()
