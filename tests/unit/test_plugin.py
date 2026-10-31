import argparse
import ctypes
import gc
import os
import signal
import subprocess
import sys

import numpy as np
import orjson
import pytest
from conftest import FRAME_BYTES, NUM_SLOTS, SHAPE, Arena

import vpipe.plugin
from vpipe import PyShmArena, VPipePlugin, shm_path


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


LOADING_SCRIPT = """
import os
from vpipe import VPipePlugin

class LoadingPlugin(VPipePlugin):
    def __init__(self):
        super().__init__()
        print("loading the model")
        os.write(1, b"compiling kernels\\n")  # like a C library would
        print("ready")

LoadingPlugin.main([])
"""


def test_main_keeps_stdout_clean_while_the_plugin_builds(arena: Arena) -> None:
    line = {"frame_id": 0, "memory": arena.memory(_acquire(arena, 0))}

    result = subprocess.run(
        [sys.executable, "-c", LOADING_SCRIPT],
        input=orjson.dumps(line) + b"\n",
        capture_output=True,
        timeout=60,
        check=True,
    )

    assert [orjson.loads(raw) for raw in result.stdout.splitlines()] == [line]
    # In the order they were printed: print() is flushed at each line
    assert result.stderr.splitlines()[:3] == [
        b"loading the model",
        b"compiling kernels",
        b"ready",
    ]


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


FAILING_SCRIPT = """
import sys
from vpipe import VPipePlugin

class FailingPlugin(VPipePlugin):
    on_error = sys.argv[1]

    def process_frame(self, frame, meta):
        meta["half_done"] = True
        if meta["frame_id"] == 1:
            raise RuntimeError("model blew up")
        return meta

FailingPlugin().run()
"""


def _run_failing_plugin(
    on_error: str, stdin: bytes
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-c", FAILING_SCRIPT, on_error],
        input=stdin,
        capture_output=True,
        timeout=60,
    )


def _bad_lines(arena: Arena) -> tuple[list[int], bytes]:
    """Five lines, of which only the first and the last are valid."""
    slots = [_acquire(arena, 0) for _ in range(4)]
    lines = [
        orjson.dumps({"frame_id": 0, "memory": arena.memory(slots[0])}),
        # process_frame raises on frame 1
        orjson.dumps({"frame_id": 1, "memory": arena.memory(slots[1])}),
        # Another protocol version
        orjson.dumps(
            {"frame_id": 2, "vpipe_version": "1.0", "memory": arena.memory(slots[2])}
        ),
        b"{not json",
        orjson.dumps({"frame_id": 4, "memory": arena.memory(slots[3])}),
    ]
    return slots, b"\n".join(lines) + b"\n"


def test_on_error_pass_forwards_failed_lines_with_their_error(arena: Arena) -> None:
    slots, stdin = _bad_lines(arena)
    result = _run_failing_plugin("pass", stdin)

    assert result.returncode == 1
    out = [orjson.loads(raw) for raw in result.stdout.splitlines()]
    assert [line["frame_id"] for line in out] == [0, 1, 2, 4]
    assert out[0]["half_done"] and out[3]["half_done"]
    # Failed lines go on as they came in, plus the error: no half-done changes
    assert out[1] == {
        "frame_id": 1,
        "memory": arena.memory(slots[1]),
        "errors": [{"stage": "FailingPlugin", "error": "RuntimeError: model blew up"}],
    }
    assert out[2]["errors"] == [
        {
            "stage": "FailingPlugin",
            "error": 'ProtocolError: vpipe_version "1.0" is not supported '
            "(this build speaks 1.1)",
        }
    ]
    stderr = result.stderr.decode()
    assert "line 2: process_frame failed" in stderr
    assert "Traceback" in stderr and "model blew up" in stderr
    assert "line 4: JSONDecodeError" in stderr
    assert "line 4: dropped, it can't be passed on" in stderr
    assert "3 line(s) failed" in stderr
    # Every slot is still held, for the sink to release
    assert [arena.arena.release_slot(s) for s in slots] == [0, 0, 0, 0]


def test_on_error_pass_appends_to_existing_errors(arena: Arena) -> None:
    line = {
        "frame_id": 1,
        "memory": arena.memory(_acquire(arena, 0)),
        "errors": [{"stage": "Earlier", "error": "ValueError: x"}],
    }
    result = _run_failing_plugin("pass", orjson.dumps(line) + b"\n")

    assert [e["stage"] for e in orjson.loads(result.stdout)["errors"]] == [
        "Earlier",
        "FailingPlugin",
    ]


def test_on_error_drop_releases_the_slots_of_failed_lines(arena: Arena) -> None:
    slots, stdin = _bad_lines(arena)
    result = _run_failing_plugin("drop", stdin)

    assert result.returncode == 1
    out = [orjson.loads(raw) for raw in result.stdout.splitlines()]
    assert [line["frame_id"] for line in out] == [0, 4]
    assert [arena.arena.ref_count(s) for s in slots] == [1, 0, 0, 1]
    for slot_id in (slots[0], slots[3]):
        arena.arena.release_slot(slot_id)


def test_on_error_raise_stops_at_the_first_failure(arena: Arena) -> None:
    slots, stdin = _bad_lines(arena)
    result = _run_failing_plugin("raise", stdin)

    assert result.returncode == 1
    assert [orjson.loads(raw)["frame_id"] for raw in result.stdout.splitlines()] == [0]
    assert b"RuntimeError: model blew up" in result.stderr
    for slot_id in slots:
        arena.arena.release_slot(slot_id)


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


class ThresholdPlugin(VPipePlugin):
    """Keeps the frames brighter than a threshold."""

    def __init__(self, threshold: float) -> None:
        super().__init__()
        self.threshold = threshold

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--threshold", type=float, default=128.0)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ThresholdPlugin":
        return cls(args.threshold)


def test_from_argv_builds_the_plugin_from_its_options() -> None:
    plugin = ThresholdPlugin.from_argv(["--threshold", "42", "--on-error", "drop"])

    assert isinstance(plugin, ThresholdPlugin)
    assert plugin.threshold == 42.0
    assert plugin.on_error == "drop"
    # The class default is untouched
    assert ThresholdPlugin.on_error == "pass"


def test_from_argv_defaults() -> None:
    plugin = ThresholdPlugin.from_argv([])
    assert (plugin.threshold, plugin.on_error) == (128.0, "pass")

    class Strict(VPipePlugin):
        on_error = "raise"

    assert Strict.from_argv([]).on_error == "raise"


def test_help_shows_the_class_docstring_and_every_option(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        ThresholdPlugin.from_argv(["--help"])

    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "Keeps the frames brighter than a threshold." in out
    assert "--threshold" in out
    assert "--on-error {pass,drop,raise}" in out


def test_a_bad_option_exits_with_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        ThresholdPlugin.from_argv(["--on-error", "ignore"])

    assert exit_info.value.code == 2
    assert "invalid choice: 'ignore'" in capsys.readouterr().err


BUSY_SCRIPT = """
import sys, time
from vpipe import VPipePlugin

class BusyPlugin(VPipePlugin):
    def process_frame(self, frame, meta):
        print(f"processing {meta['frame_id']}", file=sys.stderr, flush=True)
        if meta["frame_id"] == 0:
            time.sleep(0.3)  # the next lines arrive meanwhile
        return meta

BusyPlugin().run()
"""


def _run_with_a_backlog(
    first: dict[str, object], backlog: list[dict[str, object]]
) -> tuple[list[dict[str, object]], str]:
    """Runs a plugin on `first`, and writes `backlog` while it processes it."""
    proc = subprocess.Popen(
        [sys.executable, "-c", BUSY_SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stderr is not None
    proc.stdin.write(orjson.dumps(first) + b"\n")
    proc.stdin.flush()
    assert proc.stderr.readline() == b"processing 0\n"
    proc.stdin.write(b"".join(orjson.dumps(line) + b"\n" for line in backlog))
    proc.stdin.close()
    stdout, stderr = proc.communicate(timeout=30)
    assert proc.returncode == 0, stderr.decode()
    return [orjson.loads(raw) for raw in stdout.splitlines()], stderr.decode()


def _frames(arena: Arena, count: int, leaky: str | None) -> list[dict[str, object]]:
    lines: list[dict[str, object]] = []
    for frame_id in range(count):
        line = {"frame_id": frame_id, "memory": arena.memory(_acquire(arena, 0))}
        if leaky is not None:
            line["leaky"] = leaky
        lines.append(line)
    return lines


def test_leaky_downstream_skips_to_the_newest_waiting_frame(arena: Arena) -> None:
    lines = _frames(arena, 4, "downstream")

    out, stderr = _run_with_a_backlog(lines[0], lines[1:])

    # Frames 1 and 2 waited behind frame 0, with a newer frame behind them
    assert out == [lines[0], lines[3]]
    slots = [arena.arena.ref_count(slot) for slot in range(arena.num_slots)]
    assert slots == [
        1,
        0,
        0,
        1,
    ]  # the skipped ones are released, the sink frees 0 and 3
    assert "2 frame(s) skipped for newer ones (leaky downstream)" in stderr


@pytest.mark.parametrize("leaky", ["no", "upstream", None])
def test_other_modes_process_every_waiting_frame(
    arena: Arena, leaky: str | None
) -> None:
    lines = _frames(arena, 4, leaky)

    out, stderr = _run_with_a_backlog(lines[0], lines[1:])

    assert out == lines
    assert [arena.arena.ref_count(slot) for slot in range(4)] == [1, 1, 1, 1]
    assert "skipped" not in stderr


def test_leaky_downstream_keeps_the_frames_of_other_sources(
    arena: Arena, shm_name: str
) -> None:
    other_name = f"{shm_name}_other"
    other = Arena(other_name, PyShmArena.create(other_name, NUM_SLOTS, FRAME_BYTES))
    try:
        lines = _frames(arena, 3, "downstream")
        camera_b = {**_frames(other, 1, "downstream")[0], "frame_id": 0}

        out, _ = _run_with_a_backlog(lines[0], [lines[1], camera_b, lines[2]])

        # Frame 1 of the first source is skipped for its frame 2. The other
        # source's only frame stays, in its place
        assert out == [lines[0], camera_b, lines[2]]
        assert [arena.arena.ref_count(slot) for slot in range(3)] == [1, 0, 1]
        assert other.arena.ref_count(0) == 1
    finally:
        shm_path(other_name).unlink(missing_ok=True)


def test_the_line_reader_tells_which_lines_are_waiting() -> None:
    read_fd, write_fd = os.pipe()
    try:
        reader = vpipe.plugin._LineReader(read_fd)
        assert reader.waiting() == []  # nothing written yet: doesn't block

        os.write(write_fd, b'{"a": 1}\n\n{"b": 2}\n{"c"')
        assert reader.waiting() == [b'{"a": 1}', b"", b'{"b": 2}']
        assert reader.waiting() == []  # {"c" isn't a whole line yet

        os.write(write_fd, b": 3}")
        os.close(write_fd)
        # At the end of the input, a last line without a newline still counts
        assert reader.wait() == [b'{"c": 3}']
        assert reader.wait() == []
        assert reader.ended
    finally:
        os.close(read_fd)
