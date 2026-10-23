import ctypes
import gc
import os
import signal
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


ECHO_SCRIPT = "from vpipe import VPipePlugin; VPipePlugin().run()"


def test_ctrl_c_exits_without_a_traceback(arena: Arena) -> None:
    line = orjson.dumps({"memory": arena.memory(_acquire(arena, 0))}) + b"\n"
    proc = subprocess.Popen(
        [sys.executable, "-c", ECHO_SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(line)
    proc.stdin.flush()
    # Once the line is echoed, the plugin waits for the next one
    assert proc.stdout.readline() == line

    proc.send_signal(signal.SIGINT)
    _, stderr = proc.communicate(timeout=30)

    assert proc.returncode == 130
    assert b"Traceback" not in stderr, stderr.decode()


def test_a_closed_stdout_exits_without_a_traceback(arena: Arena) -> None:
    read_end, write_end = os.pipe()
    os.close(read_end)  # the next stage is already gone
    line = orjson.dumps({"memory": arena.memory(_acquire(arena, 0))}) + b"\n"
    try:
        result = subprocess.run(
            [sys.executable, "-c", ECHO_SCRIPT],
            input=line * 3,
            stdout=write_end,
            stderr=subprocess.PIPE,
            timeout=30,
        )
    finally:
        os.close(write_end)

    assert result.returncode == 1
    assert b"stdout closed by the next stage" in result.stderr
    assert b"Traceback" not in result.stderr, result.stderr.decode()
    assert b"Exception ignored" not in result.stderr, result.stderr.decode()


def test_run_rejects_a_line_from_another_protocol_version(arena: Arena) -> None:
    line = {"vpipe_version": "1.0", "memory": arena.memory(_acquire(arena, 0))}
    result = subprocess.run(
        [sys.executable, "-c", ECHO_SCRIPT],
        input=orjson.dumps(line) + b"\n",
        capture_output=True,
        timeout=30,
    )

    assert result.returncode == 1
    assert result.stdout == b""
    assert b"ProtocolError: vpipe_version '1.0' is not supported" in result.stderr


FILTER_SCRIPT = """
from vpipe import VPipePlugin

class DarkFrameFilter(VPipePlugin):
    def process_frame(self, frame, meta):
        return meta if frame.mean() >= 128 else None

DarkFrameFilter().run()
"""


def test_returning_none_drops_the_frame_and_releases_its_slot(arena: Arena) -> None:
    fills = [200, 10, 255, 0]
    slots = [_acquire(arena, fill) for fill in fills]
    lines = [{"frame_id": i, "memory": arena.memory(s)} for i, s in enumerate(slots)]

    result = subprocess.run(
        [sys.executable, "-c", FILTER_SCRIPT],
        input=b"".join(orjson.dumps(line) + b"\n" for line in lines),
        capture_output=True,
        timeout=60,
        check=True,
    )

    out = [orjson.loads(raw) for raw in result.stdout.splitlines()]
    assert [line["frame_id"] for line in out] == [0, 2]
    # Dropped frames are released by the plugin, kept ones are left to the sink
    assert [arena.arena.ref_count(s) for s in slots] == [1, 0, 1, 0]
    for slot_id in (slots[0], slots[2]):
        arena.arena.release_slot(slot_id)
