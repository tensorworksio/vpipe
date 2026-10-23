"""Checks that a JSONL line follows the vpipe protocol (see the root README)."""

from typing import Any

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


def _is_uint(value: object) -> bool:
    # bool is a subclass of int, but `true` is not a slot id
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def check_line(meta: dict[str, Any]) -> None:
    """Raises ProtocolError unless `meta` points at a frame this SDK can read.

    `vpipe_version` is optional, but when present it must be the version of this
    build: stages from another version may disagree on the arena layout.
    """
    version = meta.get("vpipe_version", VPIPE_VERSION)
    if version != VPIPE_VERSION:
        raise ProtocolError(
            f"vpipe_version {version!r} is not supported "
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

    for field, accepted in PIXEL_FORMAT.items():
        value = memory.get(field, accepted[0])
        if value not in accepted:
            raise ProtocolError(
                f"memory.{field} {value!r} is not supported "
                f"(expected {' or '.join(map(repr, accepted))})"
            )
