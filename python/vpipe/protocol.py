"""Checks that a JSONL line follows the vpipe protocol (crates/vpipe-cli/README.md)."""

import math
from typing import Any, NotRequired, TypedDict, TypeGuard, cast

import orjson

from ._core import VPIPE_VERSION

# Accepted values of the `memory` fields that describe the pixel buffer. A missing
# field means the first value.
PIXEL_FORMAT: dict[str, tuple[str, ...]] = {
    "type": ("posix_shm",),
    "dtype": ("uint8",),
    "layout": ("HWC",),
    "color": ("RGB",),
}


class ProtocolError(ValueError):
    """A JSONL line that the SDK can't read."""


# One entry of a line's `detections` list. `bbox` is [x1, y1, x2, y2] in pixels of
# the frame in shared memory, `score` is in [0, 1], `track_id` is the same for one
# object across the frames of a source (vpipe-track), `parent_track_id` is the
# track_id of the object it is part of (vpipe-track --attach), and `attributes` holds
# per-object results of later stages: `text` and `text_score` (vpipe-ocr), ...
# Stages keep the keys they don't know. The functional syntax is needed because
# `class` is a keyword.
Detection = TypedDict(
    "Detection",
    {
        "id": NotRequired[str],
        "class": str,
        "score": float,
        "bbox": list[float],
        "track_id": NotRequired[int],
        "parent_track_id": NotRequired[int],
        "attributes": NotRequired[dict[str, Any]],
    },
)


# An event line: a change in the state of a tracked object, at one frame of its
# source (vpipe-events). It has no `memory`, since it holds no slot. With a
# `track_id` come the object's `class`, `score`, `bbox` and `attributes`, with the
# rules of a detection. Each type of event adds fields of its own, which stages keep.
Event = TypedDict(
    "Event",
    {
        "event": str,
        "source": str,
        "frame_id": int,
        "timestamp_ns": int,
        "pts_ns": NotRequired[int],
        "track_id": NotRequired[int],
        "class": NotRequired[str],
        "score": NotRequired[float],
        "bbox": NotRequired[list[float]],
        "attributes": NotRequired[dict[str, Any]],
    },
)


def _json(value: object) -> str:
    """`value` as in a JSON line: error messages quote values the same way as Rust."""
    return orjson.dumps(value).decode()


def _is_uint(value: object) -> bool:
    # bool is a subclass of int, but `true` is not a slot id
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_number(value: object) -> TypeGuard[int | float]:
    # bool is a subclass of int, and JSON has no NaN or infinity
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def check_detection(value: object) -> Detection:
    """Returns `value` typed as a Detection, or raises ProtocolError.

    The messages are the ones of `vpipe_cli::protocol` in Rust: both are tested on
    `tests/fixtures/detections.json`.
    """
    if not isinstance(value, dict):
        raise ProtocolError("not a JSON object")
    if not isinstance(value.get("class"), str):
        raise ProtocolError("class is missing or not a string")
    score = value.get("score")
    if not (_is_number(score) and 0 <= score <= 1):
        raise ProtocolError("score is missing or not a number between 0 and 1")
    bbox = value.get("bbox")
    if not (
        isinstance(bbox, list)
        and len(bbox) == 4
        and all(_is_number(n) for n in bbox)
        and bbox[0] <= bbox[2]
        and bbox[1] <= bbox[3]
    ):
        raise ProtocolError(
            "bbox must be [x1, y1, x2, y2], numbers with x1 <= x2 and y1 <= y2"
        )
    if "id" in value and not isinstance(value["id"], str):
        raise ProtocolError("id is not a string")
    if "track_id" in value and not _is_uint(value["track_id"]):
        raise ProtocolError("track_id is not an unsigned integer")
    if "parent_track_id" in value and not _is_uint(value["parent_track_id"]):
        raise ProtocolError("parent_track_id is not an unsigned integer")
    attributes = value.get("attributes", {})
    if not isinstance(attributes, dict):
        raise ProtocolError("attributes is not an object")
    if "text" in attributes and not isinstance(attributes["text"], str):
        raise ProtocolError("attributes.text is not a string")
    if "text_score" in attributes:
        text_score = attributes["text_score"]
        if not (_is_number(text_score) and 0 <= text_score <= 1):
            raise ProtocolError("attributes.text_score is not a number between 0 and 1")
    return cast(Detection, value)


def check_event(value: object) -> Event:
    """Returns `value` typed as an Event, or raises ProtocolError.

    Python only: no Rust stage reads events, which come after vpipe-sink. Tested on
    `tests/fixtures/events.json`.
    """
    if not isinstance(value, dict):
        raise ProtocolError("not a JSON object")
    if not (isinstance(value.get("event"), str) and value["event"]):
        raise ProtocolError("event is missing or not a string")
    if "memory" in value:
        raise ProtocolError("an event line has no memory")
    if not isinstance(value.get("source"), str):
        raise ProtocolError("source is missing or not a string")
    for name in ("frame_id", "timestamp_ns"):
        if not _is_uint(value.get(name)):
            raise ProtocolError(f"{name} is missing or not an unsigned integer")
    if "pts_ns" in value and not _is_uint(value["pts_ns"]):
        raise ProtocolError("pts_ns is not an unsigned integer")
    if "track_id" in value:
        if not _is_uint(value["track_id"]):
            raise ProtocolError("track_id is not an unsigned integer")
        # The object's fields, with the rules of a detection
        check_detection(value)
    return cast(Event, value)


def check_line(meta: dict[str, Any]) -> None:
    """Raises ProtocolError unless `meta` points at a frame this SDK can read.

    `vpipe_version` is optional, but when present it must be the version of this
    build: stages from another version may disagree on the arena layout. The
    messages are the ones of `Memory::from_line` in `vpipe_cli::protocol` (Rust):
    both are tested on `tests/fixtures/lines.json`.
    """
    version = meta.get("vpipe_version", VPIPE_VERSION)
    if version != VPIPE_VERSION:
        raise ProtocolError(
            f"vpipe_version {_json(version)} is not supported "
            f"(this build speaks {VPIPE_VERSION})"
        )

    memory = meta.get("memory")
    if not isinstance(memory, dict):
        raise ProtocolError("memory is missing or not an object")
    if not isinstance(memory.get("shm_name"), str):
        raise ProtocolError("memory.shm_name is missing or not a string")
    if not _is_uint(memory.get("slot_id")):
        raise ProtocolError("memory.slot_id is missing or not an unsigned integer")
    shape = memory.get("shape")
    if not (
        isinstance(shape, list)
        and len(shape) == 3
        and all(_is_uint(n) and n > 0 for n in shape)
    ):
        raise ProtocolError(
            "memory.shape must be [height, width, channels], all positive integers"
        )
    if shape[2] != 3:
        raise ProtocolError(
            f"memory.shape {_json(shape)} has {shape[2]} channels, RGB has 3"
        )

    for field, accepted in PIXEL_FORMAT.items():
        value = memory.get(field, accepted[0])
        if value not in accepted:
            raise ProtocolError(
                f"memory.{field} {_json(value)} is not supported "
                f"(expected {' or '.join(map(_json, accepted))})"
            )

    # The frame's time in the video, from the first frame (vpipe-source)
    if "pts_ns" in meta and not _is_uint(meta["pts_ns"]):
        raise ProtocolError("pts_ns is not an unsigned integer")
