"""Stale lines: the SDK refuses a line whose slot was released and refilled, before
and after process_frame, and never releases its slot."""

import subprocess
import sys
import time
from collections.abc import Iterator

import orjson
import pytest

from vpipe import PyShmArena

from conftest import FRAME_BYTES, NUM_SLOTS, SHAPE, Arena, acquire
from helpers import temp_shm_name

# A plugin that can do, while it reads a frame, what a buggy stage and the source
# would do: release the slot, then refill it ("refill", with frame 99) or start
# to ("filling": acquired, the pixels not written yet). With "drop", it then
# returns None.
SCRIPT = """
import sys
import time
from vpipe import PyShmArena, VPipePlugin

H, W, C = 64, 64, 3

def refill(meta, done):
    memory = meta["memory"]
    arena = PyShmArena.open(memory["shm_name"])
    arena.release_slot(memory["slot_id"])
    assert arena.acquire_free_slot(memory["slot_id"]) == memory["slot_id"]
    if done:
        arena.write_frame_meta(memory["slot_id"], W, H, C, 99, time.time_ns())

class Plugin(VPipePlugin):
    on_error = sys.argv[1]
    action = sys.argv[2]

    def process_frame(self, frame, meta):
        meta["seen"] = True
        if meta.get("refill"):
            refill(meta, self.action != "filling")
            if self.action == "drop":
                return None
        return meta

class BatchPlugin(Plugin):
    def process_frames(self, frames, metas):
        assert len(metas) == 2, metas
        return [self.process_frame(f, m) for f, m in zip(frames, metas)]

(BatchPlugin if sys.argv[3:] == ["batch"] else Plugin)().run()
"""


def _run(
    lines: list[dict[str, object]], on_error: str = "pass", action: str = "refill"
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-c", SCRIPT, on_error, action],
        input=b"".join(orjson.dumps(line) + b"\n" for line in lines),
        capture_output=True,
        timeout=60,
    )


def _out(result: subprocess.CompletedProcess[bytes]) -> list[dict[str, object]]:
    return [orjson.loads(raw) for raw in result.stdout.splitlines()]


def _stale_error(arena: Arena, slot_id: int, found: int, expected: int) -> str:
    return (
        f"Slot {slot_id} of {arena.name} holds frame #{found}, not #{expected}: "
        "the slot was released and refilled"
    )


def _refilled(arena: Arena, line_frame: int) -> tuple[int, dict[str, object]]:
    """A slot that holds frame 5, and a line that points at it with `line_frame`."""
    slot_id = acquire(arena, 0, 5)
    return slot_id, {"frame_id": line_frame, "memory": arena.memory(slot_id)}


def test_a_line_whose_slot_holds_another_frame_fails_before_process_frame(
    arena: Arena,
) -> None:
    slot_id, line = _refilled(arena, 3)
    result = _run([line])

    assert result.returncode == 1
    error = _stale_error(arena, slot_id, 5, 3)
    # Passed on as it came in: the plugin never saw it
    assert _out(result) == [
        {**line, "errors": [{"stage": "Plugin", "error": f"StaleFrameError: {error}"}]}
    ]
    stderr = result.stderr.decode()
    assert f"line 1: StaleFrameError: {error}" in stderr
    assert "Traceback" not in stderr
    # The SDK left the reference of frame 5 alone
    assert arena.arena.ref_count(slot_id) == 1
    arena.arena.release_slot(slot_id)


def test_a_line_whose_frame_matches_its_slot_goes_through(arena: Arena) -> None:
    slot_id = acquire(arena, 0, 5)
    unchecked = acquire(arena, 0, 6)
    result = _run(
        [
            {"frame_id": 5, "memory": arena.memory(slot_id)},
            # Without frame_id, a line isn't checked
            arena.line(unchecked),
        ]
    )

    assert result.returncode == 0, result.stderr.decode()
    assert [line.get("seen") for line in _out(result)] == [True, True]
    for slot in (slot_id, unchecked):
        arena.arena.release_slot(slot)


@pytest.mark.parametrize(
    ("action", "found"), [("refill", "holds frame #99"), ("filling", "is being")]
)
def test_a_slot_refilled_during_process_frame_fails_the_line(
    arena: Arena, action: str, found: str
) -> None:
    slot_id = acquire(arena, 0, 5)
    line = {"frame_id": 5, "memory": arena.memory(slot_id), "refill": True}
    result = _run([line], action=action)

    assert result.returncode == 1
    [out] = _out(result)
    # The plugin's results on the torn frame are dropped
    assert "seen" not in out
    assert out["errors"][0]["error"].startswith("StaleFrameError: ")  # type: ignore[index]
    assert found in out["errors"][0]["error"]  # type: ignore[index]
    # The reference now belongs to the frame that refilled the slot
    assert arena.arena.ref_count(slot_id) == 1
    arena.arena.release_slot(slot_id)


def test_on_error_drop_drops_a_stale_line_without_releasing_its_slot(
    arena: Arena,
) -> None:
    slot_id, line = _refilled(arena, 3)
    fresh = acquire(arena, 0, 7)
    result = _run(
        [line, {"frame_id": 7, "memory": arena.memory(fresh)}], on_error="drop"
    )

    assert result.returncode == 1
    assert [line["frame_id"] for line in _out(result)] == [7]
    assert [arena.arena.ref_count(s) for s in (slot_id, fresh)] == [1, 1]
    for slot in (slot_id, fresh):
        arena.arena.release_slot(slot)


def test_on_error_raise_stops_at_a_stale_line(arena: Arena) -> None:
    slot_id, line = _refilled(arena, 3)
    result = _run([line], on_error="raise")

    assert result.returncode == 1
    assert result.stdout == b""
    assert b"StaleFrameError" in result.stderr
    assert arena.arena.ref_count(slot_id) == 1
    arena.arena.release_slot(slot_id)


def test_a_dropped_frame_whose_slot_was_refilled_is_not_released(
    arena: Arena,
) -> None:
    slot_id = acquire(arena, 0, 5)
    line = {"frame_id": 5, "memory": arena.memory(slot_id), "refill": True}
    result = _run([line], action="drop")

    assert result.returncode == 1
    assert result.stdout == b""
    error = _stale_error(arena, slot_id, 99, 5)
    assert f"line 1: {error}; its slot isn't released" in result.stderr.decode()
    assert arena.arena.ref_count(slot_id) == 1
    arena.arena.release_slot(slot_id)


@pytest.fixture
def other() -> Iterator[Arena]:
    """A second arena, for a batch of two sources."""
    with temp_shm_name() as name:
        yield Arena(name, PyShmArena.create(name, NUM_SLOTS, FRAME_BYTES))


def test_in_a_batch_only_the_refilled_frame_fails(arena: Arena, other: Arena) -> None:
    refilled = acquire(arena, 0, 5)
    kept = acquire(other, 0, 5)
    lines = [
        {"frame_id": 5, "memory": arena.memory(refilled), "refill": True},
        {"frame_id": 5, "memory": other.memory(kept)},
    ]
    # Both lines must be waiting when the plugin starts, to make one batch
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT, "pass", "refill", "batch"],
        input=b"".join(orjson.dumps(line) + b"\n" for line in lines),
        capture_output=True,
        timeout=60,
    )

    assert result.returncode == 1, result.stderr.decode()
    first, second = _out(result)
    assert "seen" not in first and "StaleFrameError" in str(first["errors"])
    assert second["seen"] is True and "errors" not in second
    assert arena.arena.ref_count(refilled) == 1
    arena.arena.release_slot(refilled)
    other.arena.release_slot(kept)


def test_acquire_writes_the_frame_id_lines_are_checked_against(arena: Arena) -> None:
    # The helper that every SDK test uses, like a source
    slot_id = acquire(arena, 0, 12)
    meta = arena.arena.frame_meta(slot_id)
    h, w, c = SHAPE
    assert (meta.width, meta.height, meta.channels, meta.frame_id) == (w, h, c, 12)
    assert 0 < meta.timestamp_ns <= time.time_ns()
    arena.arena.check_frame(slot_id, 12)
    arena.arena.release_slot(slot_id)
