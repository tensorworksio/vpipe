"""VPipePlugin.run(): the JSONL loop, a clean stdout, dropped frames, and stopping,
also when the next stage exits.

run() redirects file descriptor 1, which would break pytest's own capture: the
plugins run in a subprocess.
"""

import os
import signal
import subprocess
import sys
from pathlib import Path

import orjson

from vpipe.plugin import _reader_closed

from conftest import Arena, acquire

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
    slots = [acquire(arena, 10, 0), acquire(arena, 20, 1)]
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
    line = {"frame_id": 0, "memory": arena.memory(acquire(arena, 0))}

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


FILTER_SCRIPT = """
from vpipe import VPipePlugin

class DarkFrameFilter(VPipePlugin):
    def process_frame(self, frame, meta):
        return meta if frame.mean() >= 128 else None

DarkFrameFilter().run()
"""


def test_returning_none_drops_the_frame_and_releases_its_slot(arena: Arena) -> None:
    fills = [200, 10, 255, 0]
    slots = [acquire(arena, fill, i) for i, fill in enumerate(fills)]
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


ECHO_SCRIPT = "from vpipe import VPipePlugin; VPipePlugin().run()"


def test_ctrl_c_exits_without_a_traceback(arena: Arena) -> None:
    line = orjson.dumps({"memory": arena.memory(acquire(arena, 0))}) + b"\n"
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
    line = orjson.dumps({"memory": arena.memory(acquire(arena, 0))}) + b"\n"
    try:
        result = subprocess.run(
            [sys.executable, "-c", ECHO_SCRIPT],
            input=line * 3,
            stdout=write_end,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )
    finally:
        os.close(write_end)

    assert result.returncode == 1
    assert b"stdout closed by the next stage" in result.stderr
    assert b"Traceback" not in result.stderr, result.stderr.decode()
    assert b"Exception ignored" not in result.stderr, result.stderr.decode()


# A plugin that takes its time to exit after run(), like Tinygrad's teardown
LINGERING_SCRIPT = """
import time
from vpipe import VPipePlugin

VPipePlugin().run()
time.sleep(0.3)
"""


def test_the_watch_stops_when_run_closes_the_pipe(arena: Arena) -> None:
    # On macOS, a watch still running checked the closed pipe and failed with EBADF
    line = orjson.dumps({"memory": arena.memory(acquire(arena, 0))}) + b"\n"
    result = subprocess.run(
        [sys.executable, "-c", LINGERING_SCRIPT],
        input=line,
        capture_output=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr.decode()
    assert result.stdout == line
    assert result.stderr == b""


def _run_with_closed_stdout(script: str) -> tuple[int, bytes]:
    """Runs `script` as a stage whose next stage exits while no line comes: its stdin
    stays open without a line, and the read end of its stdout is closed at once.
    Returns its exit status and stderr."""
    read_end, write_end = os.pipe()
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=write_end,
        stderr=subprocess.PIPE,
    )
    os.close(write_end)
    os.close(read_end)
    assert proc.stdin is not None and proc.stderr is not None
    try:
        # Without the watch, it would wait for a line forever
        returncode = proc.wait(timeout=30)
    finally:
        proc.kill()
        proc.wait()
        proc.stdin.close()
    stderr = proc.stderr.read()
    proc.stderr.close()
    return returncode, stderr


def test_a_closed_stdout_stops_the_plugin_while_no_line_comes() -> None:
    returncode, stderr = _run_with_closed_stdout(ECHO_SCRIPT)

    assert returncode == 1
    assert stderr == b"VPipePlugin: stdout closed by the next stage, stopping\n"


BUILDING_SCRIPT = """
import time
from vpipe import VPipePlugin

class SlowPlugin(VPipePlugin):
    def __init__(self):
        super().__init__()
        time.sleep(600)  # compiling a model

SlowPlugin.main([])
"""


def test_a_closed_stdout_stops_the_plugin_while_it_builds() -> None:
    returncode, stderr = _run_with_closed_stdout(BUILDING_SCRIPT)

    assert returncode == 1
    assert stderr == b"SlowPlugin: stdout closed by the next stage, stopping\n"


def test_reader_closed_detects_a_widowed_pipe() -> None:
    read_end, write_end = os.pipe()
    try:
        assert not _reader_closed(write_end)
        os.close(read_end)
        assert _reader_closed(write_end)
    finally:
        os.close(write_end)


def test_reader_closed_detects_a_widowed_fifo(tmp_path: Path) -> None:
    # macOS reports no POLLHUP on a FIFO, unlike on a pipe
    path = tmp_path / "fifo"
    os.mkfifo(path)
    read_end = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    write_end = os.open(path, os.O_WRONLY)
    try:
        assert not _reader_closed(write_end)
        os.close(read_end)
        assert _reader_closed(write_end)
    finally:
        os.close(write_end)


def test_reader_closed_is_false_for_a_regular_file() -> None:
    with open(__file__, "rb") as file:
        assert not _reader_closed(file.fileno())
