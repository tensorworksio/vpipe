"""The frames a plugin gets: read-only views on shared memory, with no copy."""

import ctypes
import gc

import numpy as np
import pytest

import vpipe.plugin
from vpipe import PyShmArena, VPipePlugin

from conftest import FRAME_BYTES, SHAPE, Arena, acquire


def test_frame_is_a_zero_copy_view(arena: Arena) -> None:
    slot_id = acquire(arena, 7)
    plugin = VPipePlugin()
    frame = plugin._get_zero_copy_array(arena.memory(slot_id))

    assert frame.shape == SHAPE
    assert frame.dtype == np.uint8
    # The view points straight into the plugin's own mapping of the slot
    assert frame.ctypes.data == plugin._arenas[arena.name].slot_ptr_addr(slot_id)
    assert (frame == 7).all()

    # A later write through another mapping shows up in the existing view
    ctypes.memset(arena.arena.slot_ptr_addr(slot_id), 42, FRAME_BYTES)
    assert (frame == 42).all()


def test_frame_is_read_only(arena: Arena) -> None:
    slot_id = acquire(arena, 7)
    frame = VPipePlugin()._get_zero_copy_array(arena.memory(slot_id))

    assert not frame.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        frame[0, 0, 0] = 1
    with pytest.raises(ValueError, match="WRITEABLE"):
        frame.flags.writeable = True
    assert (frame == 7).all()


def test_frame_outlives_its_plugin(arena: Arena) -> None:
    slot_id = acquire(arena, 7)
    frame = VPipePlugin()._get_zero_copy_array(arena.memory(slot_id))

    # The plugin and its cached arena are gone, but the view keeps the mapping alive
    gc.collect()
    assert (frame == 7).all()
    ctypes.memset(arena.arena.slot_ptr_addr(slot_id), 9, FRAME_BYTES)
    assert (frame == 9).all()


def test_arena_is_opened_once_per_process(
    arena: Arena, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []

    class CountingArena:
        @staticmethod
        def open(name: str) -> PyShmArena:
            opened.append(name)
            return PyShmArena.open(name)

    monkeypatch.setattr(vpipe.plugin, "PyShmArena", CountingArena)
    plugin = VPipePlugin()
    first, second = acquire(arena, 1), acquire(arena, 2)

    assert (plugin._get_zero_copy_array(arena.memory(first)) == 1).all()
    assert (plugin._get_zero_copy_array(arena.memory(second)) == 2).all()
    assert opened == [arena.name]


def test_shape_must_match_the_arena_frame_size(arena: Arena) -> None:
    slot_id = acquire(arena, 0)
    memory = {**arena.memory(slot_id), "shape": [32, 32, 3]}

    with pytest.raises(ValueError, match="needs 3072 bytes"):
        VPipePlugin()._get_zero_copy_array(memory)


def test_default_process_frame_returns_meta_unchanged(arena: Arena) -> None:
    slot_id = acquire(arena, 0)
    plugin = VPipePlugin()
    meta = {"memory": arena.memory(slot_id), "custom": [1, 2]}

    frame = plugin._get_zero_copy_array(arena.memory(slot_id))
    assert plugin.process_frame(frame, meta) == {
        "memory": arena.memory(slot_id),
        "custom": [1, 2],
    }
