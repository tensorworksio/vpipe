import ctypes
import gc
import os
from itertools import pairwise

import pytest

from vpipe import LAYOUT_VERSION, NO_FRAME, PyShmArena, StaleFrameError, shm_dir, shm_path

from conftest import FRAME_BYTES, NUM_SLOTS, SHAPE, Arena


def test_create_allocates_every_slot(arena: Arena) -> None:
    size = os.path.getsize(shm_path(arena.name))
    assert size == 64 + NUM_SLOTS * (64 + FRAME_BYTES)


def test_the_layout_version_is_the_one_of_the_golden_files() -> None:
    # libvpipe-shm's, which tests/fixtures/interface carries: bumping it rewrites them
    assert LAYOUT_VERSION == 1


def test_open_reads_the_layout_from_the_arena(arena: Arena) -> None:
    reader = PyShmArena.open(arena.name)
    assert reader.shm_name == arena.name
    assert reader.num_slots == NUM_SLOTS
    assert reader.frame_bytes == FRAME_BYTES


def test_open_missing_arena_raises(shm_name: str) -> None:
    with pytest.raises(RuntimeError, match="Failed to open"):
        PyShmArena.open(shm_name)


def test_open_rejects_a_file_that_is_not_an_arena(shm_name: str) -> None:
    with open(shm_path(shm_name), "wb") as f:
        f.write(bytes(4096))
    with pytest.raises(RuntimeError, match="not a vpipe arena"):
        PyShmArena.open(shm_name)


def test_payloads_are_spaced_by_the_slot_stride(arena: Arena) -> None:
    addrs = [arena.arena.slot_ptr_addr(i) for i in range(NUM_SLOTS)]
    assert all(addr % 64 == 0 for addr in addrs)
    assert all(b - a == 64 + FRAME_BYTES for a, b in pairwise(addrs))


def test_writes_are_visible_through_another_mapping(arena: Arena) -> None:
    reader = PyShmArena.open(arena.name)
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


def test_retaining_a_free_slot_raises(arena: Arena) -> None:
    with pytest.raises(RuntimeError, match="Retain of free slot 0"):
        arena.arena.retain_slot(0, 1)
    assert arena.arena.ref_count(0) == 0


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


def test_slot_buffer_is_a_read_only_view_of_the_slot(arena: Arena) -> None:
    slot_id = arena.arena.acquire_free_slot(0)
    assert slot_id is not None
    ctypes.memset(arena.arena.slot_ptr_addr(slot_id), 0x11, FRAME_BYTES)

    view = memoryview(arena.arena.slot_buffer(slot_id))
    assert view.readonly
    assert len(view) == FRAME_BYTES
    assert view.tobytes() == b"\x11" * FRAME_BYTES
    with pytest.raises(TypeError, match="read-only"):
        view[0] = 0


def test_slot_buffer_keeps_its_arena_alive(arena: Arena) -> None:
    reader = PyShmArena.open(arena.name)
    view = memoryview(reader.slot_buffer(0))
    del reader
    gc.collect()

    ctypes.memset(arena.arena.slot_ptr_addr(0), 0x22, FRAME_BYTES)
    assert view.tobytes() == b"\x22" * FRAME_BYTES


def test_slot_buffer_rejects_out_of_range_slots(arena: Arena) -> None:
    with pytest.raises(IndexError, match="out of range"):
        arena.arena.slot_buffer(NUM_SLOTS)


def test_ref_count_tracks_acquire_retain_and_release(arena: Arena) -> None:
    assert arena.arena.ref_count(0) == 0
    slot_id = arena.arena.acquire_free_slot(0)
    assert slot_id == 0
    arena.arena.retain_slot(slot_id, 2)
    assert arena.arena.ref_count(slot_id) == 3
    arena.arena.release_slot(slot_id)
    assert arena.arena.ref_count(slot_id) == 2
    with pytest.raises(IndexError):
        arena.arena.ref_count(NUM_SLOTS)


def test_frame_meta_is_visible_through_another_mapping(arena: Arena) -> None:
    reader = PyShmArena.open(arena.name)
    slot_id = arena.arena.acquire_free_slot(0)
    assert slot_id is not None
    h, w, c = SHAPE

    arena.arena.write_frame_meta(slot_id, w, h, c, 42, 1_729_248_000_123_456)

    meta = reader.frame_meta(slot_id)
    assert (meta.width, meta.height, meta.channels) == (w, h, c)
    assert (meta.frame_id, meta.timestamp_ns) == (42, 1_729_248_000_123_456)


def test_acquire_clears_the_frame_of_the_slot(arena: Arena) -> None:
    slot_id = arena.arena.acquire_free_slot(0)
    assert slot_id is not None
    h, w, c = SHAPE
    arena.arena.write_frame_meta(slot_id, w, h, c, 42, 1_729_248_000_123_456)
    arena.arena.release_slot(slot_id)

    assert arena.arena.acquire_free_slot(slot_id) == slot_id
    meta = arena.arena.frame_meta(slot_id)
    assert (meta.frame_id, meta.timestamp_ns) == (NO_FRAME, 0)


def test_check_frame_raises_for_a_slot_that_holds_another_frame(arena: Arena) -> None:
    reader = PyShmArena.open(arena.name)
    slot_id = arena.arena.acquire_free_slot(0)
    assert slot_id is not None
    with pytest.raises(StaleFrameError, match="is being refilled"):
        reader.check_frame(slot_id, 42)

    h, w, c = SHAPE
    arena.arena.write_frame_meta(slot_id, w, h, c, 42, 1_729_248_000_123_456)
    reader.check_frame(slot_id, 42)
    message = f"Slot 0 of {arena.name} holds frame #42, not #3: the slot was released and refilled"
    with pytest.raises(StaleFrameError) as error:
        reader.check_frame(slot_id, 3)
    assert str(error.value) == message
    assert isinstance(error.value, RuntimeError)
    with pytest.raises(IndexError):
        reader.check_frame(NUM_SLOTS, 42)


def test_write_frame_meta_rejects_free_slots_and_wrong_sizes(arena: Arena) -> None:
    h, w, c = SHAPE
    with pytest.raises(RuntimeError, match="is free"):
        arena.arena.write_frame_meta(0, w, h, c, 0, 0)

    slot_id = arena.arena.acquire_free_slot(0)
    assert slot_id is not None
    with pytest.raises(RuntimeError, match="doesn't fill"):
        arena.arena.write_frame_meta(slot_id, w // 2, h, c, 0, 0)
    with pytest.raises(IndexError):
        arena.arena.write_frame_meta(NUM_SLOTS, w, h, c, 0, 0)


def test_unlink_removes_the_arena_but_keeps_mappings(arena: Arena) -> None:
    reader = PyShmArena.open(arena.name)
    slot_id = arena.arena.acquire_free_slot(0)
    assert slot_id is not None

    arena.arena.unlink()

    assert not shm_path(arena.name).exists()
    with pytest.raises(RuntimeError, match="Failed to open"):
        PyShmArena.open(arena.name)
    with pytest.raises(RuntimeError, match="Failed to remove"):
        arena.arena.unlink()
    assert reader.release_slot(slot_id) == 0
    assert arena.arena.ref_count(slot_id) == 0


def test_shm_path_is_in_shm_dir(arena: Arena) -> None:
    assert shm_dir().is_dir()
    assert shm_path(arena.name) == shm_dir() / arena.name.lstrip("/")
    assert shm_path(arena.name) == shm_path(arena.name.lstrip("/"))
    assert shm_path(arena.name).is_file()
