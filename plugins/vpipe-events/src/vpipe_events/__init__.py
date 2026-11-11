"""vpipe-events: turns the frame lines of tracked objects into event lines.

It goes after vpipe-sink and reads the detections that vpipe-track followed: one
event line when an object appears (track_start), when one of its text attributes,
or those of the detections attached to it, gets a voted value or changes value
(track_update), and when it is gone (track_end). The frame lines stop there.
"""

import argparse
import time

from vpipe import Meta, MetaPlugin, ProtocolError, check_detection
from vpipe.protocol import _is_uint, check_line

from .tracks import Event, Frame, Source


def _frames(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text} is not a number of frames")
    return value


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


class EventsPlugin(MetaPlugin):
    """Writes an event line for each change of a tracked object, and nothing else.

    Put it after vpipe-sink, with vpipe-track before the sink. track_start: an
    object got its track_id. track_update: one of its string attributes (text,
    state...), or one of the detections attached to it (vpipe-track --attach), was
    read the same way --min-votes times and leads the vote, weighted by its
    <name>_score; or the leader changed. track_end: the object wasn't seen for more
    than --end-after frames, or the input ended. Each event carries the object's
    class, box and voted attributes: select track_end for one line per object, with
    the vote of its whole track. A line that isn't valid is reported on stderr and
    dropped.
    """

    on_error = "drop"

    def __init__(self, end_after: int = 30, min_votes: int = 3) -> None:
        super().__init__()
        self.end_after = end_after
        self.min_votes = min_votes
        self._sources: dict[str, Source] = {}

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--end-after",
            type=_frames,
            default=30,
            metavar="N",
            help="frames an object can go unseen before its track ends: match "
            "vpipe-track --track-buffer (default: %(default)s)",
        )
        parser.add_argument(
            "--min-votes",
            type=_positive,
            default=3,
            metavar="N",
            help="reads a value needs to become the attribute of a track "
            "(default: %(default)s)",
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "EventsPlugin":
        return cls(args.end_after, args.min_votes)

    def process_line(self, meta: Meta) -> list[Event]:
        if "event" in meta:
            # An event line of an earlier stage
            return [meta]
        # Every field is checked before the tracks change: a bad line leaves them
        # as they were
        check_line(meta)
        raw = meta.get("detections", [])
        if not isinstance(raw, list):
            raise ProtocolError("detections is not a list")
        detections = [check_detection(d) for d in raw]
        name = meta["memory"]["shm_name"]
        source = self._sources.get(name)
        frame_id = self._frame_id(meta, source)
        timestamp_ns = meta.get("timestamp_ns")
        if timestamp_ns is None:
            timestamp_ns = time.time_ns()
        elif not _is_uint(timestamp_ns):
            raise ProtocolError("timestamp_ns is not an unsigned integer")

        events: list[Event] = []
        last = None if source is None else source.last_frame_id
        if source is not None and last is not None and frame_id <= last:
            self._log(f"{name}: frame {frame_id} after frame {last}, its tracks end")
            events += source.end_all()
            source = None
        if source is None:
            source = self._sources[name] = Source(self.end_after, self.min_votes)
        frame = Frame(name, frame_id, timestamp_ns, meta.get("pts_ns"))
        events += source.update(frame, detections)
        return events

    def finish(self) -> list[Event]:
        return [
            event for source in self._sources.values() for event in source.end_all()
        ]

    @staticmethod
    def _frame_id(meta: Meta, source: Source | None) -> int:
        """The line's `frame_id`. Without one, the next number after the source's
        last frame."""
        frame_id = meta.get("frame_id")
        if frame_id is not None:
            if not _is_uint(frame_id):
                raise ProtocolError("frame_id is not an unsigned integer")
            return int(frame_id)
        if source is None or source.last_frame_id is None:
            return 0
        return source.last_frame_id + 1
