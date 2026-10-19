import ctypes
import os

import pytest
from conftest import FRAME_BYTES, NUM_SLOTS, Arena

from vpipe import PyShmArena


def test_create_allocates_every_slot(arena: Arena) -> None:
    size = os.path.getsize(f"/dev/shm/{arena.name.lstrip('/')}")
    assert size == NUM_SLOTS * (64 + FRAME_BYTES)


def test_open_missing_arena_raises(shm_name: str) -> None:
    with pytest.raises(RuntimeError, match="Failed to open"):
        PyShmArena.open(shm_name, NUM_SLOTS, FRAME_BYTES)


def test_payloads_are_spaced_by_the_slot_stride(arena: Arena) -> None:
    addrs = [arena.arena.slot_ptr_addr(i) for i in range(NUM_SLOTS)]
    assert all(addr % 64 == 0 for addr in addrs)
    assert all(b - a == 64 + FRAME_BYTES for a, b in zip(addrs, addrs[1:]))


def test_writes_are_visible_through_another_mapping(arena: Arena) -> None:
    reader = PyShmArena.open(arena.name, NUM_SLOTS, FRAME_BYTES)
    slot_id = arena.arena.acquire_free_slot(0)
    assert slot_id is not None

    ctypes.memset(arena.arena.slot_ptr_addr(slot_id), 0x5A, FRAME_BYTES)

    pixels = ctypes.string_at(reader.slot_ptr_addr(slot_id), FRAME_BYTES)
    assert pixels == b"\x5a" * FRAME_BYTES


def test_acquire_wraps_around_and_reports_backpressure(arena: Arena) -> None:
    claimed = [arena.arena.acquire_free_slot(3) for _ in range(NUM_SLOTS)]
    assert claimed == [3, 0, 1, 2]
    assert arena.arena.acquire_free_slot(0) is None


def test_retain_and_release_balance(arena: Arena) -> None:
    slot_id = arena.arena.acquire_free_slot(0)
    assert slot_id is not None
    arena.arena.retain_slot(slot_id, 2)

    assert [arena.arena.release_slot(slot_id) for _ in range(3)] == [2, 1, 0]
    assert arena.arena.acquire_free_slot(slot_id) == slot_id


def test_double_free_raises_and_keeps_the_slot_usable(arena: Arena) -> None:
    slot_id = arena.arena.acquire_free_slot(0)
    assert slot_id is not None
    arena.arena.release_slot(slot_id)

    with pytest.raises(RuntimeError, match="Double free"):
        arena.arena.release_slot(slot_id)
    assert arena.arena.acquire_free_slot(slot_id) == slot_id


@pytest.mark.parametrize("slot_id", [NUM_SLOTS, NUM_SLOTS + 7])
def test_out_of_range_slots_raise_index_error(arena: Arena, slot_id: int) -> None:
    with pytest.raises(IndexError, match="out of range"):
        arena.arena.slot_ptr_addr(slot_id)
    with pytest.raises(IndexError, match="out of range"):
        arena.arena.retain_slot(slot_id, 1)
    with pytest.raises(IndexError, match="out of range"):
        arena.arena.release_slot(slot_id)


def test_negative_slot_ids_are_rejected(arena: Arena) -> None:
    with pytest.raises(OverflowError):
        arena.arena.slot_ptr_addr(-1)


def test_payloads_stay_aligned_for_odd_frame_sizes(shm_name: str) -> None:
    odd = PyShmArena.create(shm_name, NUM_SLOTS, 7 * 5 * 3)
    addrs = [odd.slot_ptr_addr(i) for i in range(NUM_SLOTS)]
    assert all(addr % 64 == 0 for addr in addrs)
