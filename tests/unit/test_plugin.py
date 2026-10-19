import ctypes
import gc
import subprocess
import sys

import numpy as np
import orjson
import pytest
from conftest import FRAME_BYTES, SHAPE, Arena

import vpipe.plugin
from vpipe import PyShmArena, VPipePlugin


def _acquire(arena: Arena, fill: int) -> int:
    """Claims a slot and fills its pixels with `fill`, like a source would."""
    slot_id = arena.arena.acquire_free_slot(0)
    assert slot_id is not None
    ctypes.memset(arena.arena.slot_ptr_addr(slot_id), fill, FRAME_BYTES)
    return slot_id


def test_frame_is_a_zero_copy_view(arena: Arena) -> None:
    slot_id = _acquire(arena, 7)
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
    slot_id = _acquire(arena, 7)
    frame = VPipePlugin()._get_zero_copy_array(arena.memory(slot_id))

    assert not frame.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        frame[0, 0, 0] = 1
    with pytest.raises(ValueError, match="WRITEABLE"):
        frame.flags.writeable = True
    assert (frame == 7).all()


def test_frame_outlives_its_plugin(arena: Arena) -> None:
    slot_id = _acquire(arena, 7)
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
    first, second = _acquire(arena, 1), _acquire(arena, 2)

    assert (plugin._get_zero_copy_array(arena.memory(first)) == 1).all()
    assert (plugin._get_zero_copy_array(arena.memory(second)) == 2).all()
    assert opened == [arena.name]


def test_shape_must_match_the_arena_frame_size(arena: Arena) -> None:
    slot_id = _acquire(arena, 0)
    memory = {**arena.memory(slot_id), "shape": [32, 32, 3]}

    with pytest.raises(ValueError, match="needs 3072 bytes"):
        VPipePlugin()._get_zero_copy_array(memory)


def test_default_process_frame_returns_meta_unchanged(arena: Arena) -> None:
    slot_id = _acquire(arena, 0)
    plugin = VPipePlugin()
    meta = {"memory": arena.memory(slot_id), "custom": [1, 2]}

    frame = plugin._get_zero_copy_array(arena.memory(slot_id))
    assert plugin.process_frame(frame, meta) == {
        "memory": arena.memory(slot_id),
        "custom": [1, 2],
    }


PLUGIN_SCRIPT = """
from vpipe import VPipePlugin

class MeanPlugin(VPipePlugin):
    def process_frame(self, frame, meta):
        print("this log must not reach stdout")
        meta["attributes"] = {"mean": float(frame.mean())}
        return meta

MeanPlugin().run()
"""


def test_run_enriches_jsonl_and_keeps_stdout_clean(arena: Arena) -> None:
    slots = [_acquire(arena, 10), _acquire(arena, 20)]
    lines = [
        {"frame_id": i, "memory": arena.memory(slot_id), "custom": {"kept": True}}
        for i, slot_id in enumerate(slots)
    ]
    stdin = b"\n".join(orjson.dumps(line) for line in lines) + b"\n\n"

    result = subprocess.run(
        [sys.executable, "-c", PLUGIN_SCRIPT],
        input=stdin,
        capture_output=True,
        timeout=60,
        check=True,
    )

    out = [orjson.loads(raw) for raw in result.stdout.splitlines()]
    assert out == [
        {**lines[0], "attributes": {"mean": 10.0}},
        {**lines[1], "attributes": {"mean": 20.0}},
    ]
    assert result.stderr.count(b"this log must not reach stdout") == 2

    # The plugin doesn't own the slots: only the sink releases them
    for slot_id in slots:
        assert arena.arena.release_slot(slot_id) == 0
