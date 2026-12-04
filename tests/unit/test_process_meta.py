"""VPipePlugin.process_meta: a plugin that reads only the JSON, with emit() and finish().

run() redirects file descriptor 1, which would break pytest's own capture: the
plugins run in a subprocess.
"""

import subprocess
import sys
from typing import Any

import orjson
import pytest

from vpipe import VPipePlugin

from conftest import Arena, acquire

COUNTER_SCRIPT = """
import sys, threading, time
from vpipe import VPipePlugin

class CounterPlugin(VPipePlugin):
    on_error = sys.argv[1]

    def __init__(self):
        super().__init__()
        self.count = 0
        self.held = []

    def process_meta(self, meta):
        print("this log must not reach stdout")
        if meta.get("fail"):
            raise RuntimeError("failed on purpose")
        if meta.get("none"):
            return None
        if meta.get("hold"):
            self.held.append(meta)
            return []
        if meta.get("bad_list"):
            return [meta, 1]
        if meta.get("slow"):
            time.sleep(0.3)  # the next lines arrive meanwhile
        self.count += 1
        # A line written by another thread, before this line
        if meta.get("emit"):
            thread = threading.Thread(target=self.emit, args=({"emitted": meta["n"]},))
            thread.start()
            thread.join()
        meta["count"] = self.count
        if meta.get("pass_held"):
            held, self.held = self.held, []
            return held + [meta]
        return meta

    def finish(self):
        for meta in self.held:
            self.emit(meta)
        self.emit({"total": self.count})

CounterPlugin().run()
"""


def _run(
    lines: list[bytes], on_error: str = "pass"
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-c", COUNTER_SCRIPT, on_error],
        input=b"".join(line + b"\n" for line in lines),
        capture_output=True,
        timeout=60,
        check=False,
    )


def _json(*lines: dict[str, Any]) -> list[bytes]:
    return [orjson.dumps(line) for line in lines]


def _out(result: subprocess.CompletedProcess[bytes]) -> list[dict[str, Any]]:
    return [orjson.loads(raw) for raw in result.stdout.splitlines()]


def test_lines_are_enriched_and_finish_emits_at_the_end() -> None:
    result = _run(_json({"n": 0}, {"n": 1, "emit": True}) + [b"", b"  "])

    assert result.returncode == 0, result.stderr
    assert _out(result) == [
        {"n": 0, "count": 1},
        {"emitted": 1},
        {"n": 1, "emit": True, "count": 2},
        {"total": 2},
    ]
    assert result.stderr.count(b"this log must not reach stdout") == 2


def test_any_line_passes_without_an_arena() -> None:
    # After vpipe-sink, the slot is free and the arena may be gone. A line of a
    # plugin's own, such as an alert, has no memory at all
    gone = {"frame_id": 0, "memory": {"shm_name": "/vpipe_test_gone", "slot_id": 3}}
    alert = {"alert": "a car"}
    result = _run(_json(gone, alert))

    assert result.returncode == 0, result.stderr
    assert _out(result) == [
        {**gone, "count": 1},
        {**alert, "count": 2},
        {"total": 2},
    ]


def test_waiting_lines_of_a_leaky_source_all_pass_and_keep_their_slots(
    arena: Arena,
) -> None:
    lines: list[dict[str, Any]] = [
        {
            "frame_id": frame_id,
            "memory": arena.memory(acquire(arena, 0, frame_id)),
            "leaky": "downstream",
            "slow": frame_id == 0,
        }
        for frame_id in range(3)
    ]
    proc = subprocess.Popen(
        [sys.executable, "-c", COUNTER_SCRIPT, "pass"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdin = b"".join(line + b"\n" for line in _json(*lines))
    stdout, stderr = proc.communicate(stdin, timeout=60)

    assert proc.returncode == 0, stderr.decode()
    out = [orjson.loads(raw) for raw in stdout.splitlines()]
    # A plugin that reads the frames would skip frame 1 for frame 2
    assert [line.get("frame_id") for line in out] == [0, 1, 2, None]
    assert b"skipped" not in stderr
    # Every slot is still held once, for vpipe-sink to release
    for line in lines:
        memory = line["memory"]
        assert isinstance(memory, dict)
        assert arena.arena.release_slot(memory["slot_id"]) == 0


def test_returning_none_is_an_error_not_a_drop() -> None:
    result = _run(_json({"n": 0, "none": True}, {"n": 1}))

    assert result.returncode == 1
    error = (
        "TypeError: process_meta must return the line, a dict, or a list of lines "
        "to pass on, not NoneType: a plugin that reads only the JSON can't drop a "
        "line"
    )
    assert _out(result) == [
        {"n": 0, "none": True, "errors": [{"stage": "CounterPlugin", "error": error}]},
        {"n": 1, "count": 1},
        {"total": 1},
    ]


def test_held_lines_are_passed_on_later() -> None:
    result = _run(
        _json(
            {"n": 0, "hold": True},
            {"n": 1, "hold": True},
            {"n": 2, "pass_held": True},
            {"n": 3, "hold": True},
        )
    )

    assert result.returncode == 0, result.stderr
    assert _out(result) == [
        {"n": 0, "hold": True},
        {"n": 1, "hold": True},
        {"n": 2, "pass_held": True, "count": 1},
        # Still held at the end of the input: finish() passes it on
        {"n": 3, "hold": True},
        {"total": 1},
    ]


def test_a_list_must_hold_only_lines() -> None:
    result = _run(_json({"n": 0, "bad_list": True}))

    assert result.returncode == 1
    assert _out(result)[0]["errors"][0]["error"].startswith(
        "TypeError: process_meta must return the line, a dict, or a list of lines"
    )


def test_a_failing_line_is_passed_on_with_its_error() -> None:
    result = _run(_json({"n": 0, "fail": True}, {"n": 1}) + [b"not json", b"[1]"])

    assert result.returncode == 1
    error = {"stage": "CounterPlugin", "error": "RuntimeError: failed on purpose"}
    assert _out(result) == [
        {"n": 0, "fail": True, "errors": [error]},
        {"n": 1, "count": 1},
        {"total": 1},
    ]
    stderr = result.stderr.decode()
    assert "CounterPlugin: line 1: process_meta failed" in stderr
    assert "line 3: JSONDecodeError" in stderr
    assert "line 4: ProtocolError: not a JSON object" in stderr
    assert "CounterPlugin: 3 line(s) failed" in stderr


def test_a_failing_line_stops_the_plugin_on_request() -> None:
    result = _run(_json({"n": 0}, {"n": 1, "fail": True}, {"n": 2}), on_error="raise")

    assert result.returncode == 1
    assert _out(result) == [{"n": 0, "count": 1}]
    assert b"RuntimeError: failed on purpose" in result.stderr


class Reader(VPipePlugin):
    """Reads only the JSON."""

    def process_meta(self, meta: dict[str, Any]) -> dict[str, Any]:
        return meta


def test_drop_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        Reader.from_argv(["--on-error", "drop"])
    assert "invalid choice: 'drop'" in capsys.readouterr().err

    reader = Reader.from_argv([])
    assert reader.on_error == "pass"
    reader.on_error = "drop"
    with pytest.raises(ValueError, match="can't drop lines"):
        reader.run()

    with pytest.raises(TypeError, match="can't drop lines"):

        class Dropping(Reader):
            on_error = "drop"


def test_help_offers_no_drop(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        Reader.from_argv(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "Reads only the JSON." in help_text
    assert "pass it on with an error, or stop" in help_text


def test_a_plugin_reads_the_frames_or_only_the_json() -> None:
    with pytest.raises(
        TypeError, match="overrides both process_frame and process_meta"
    ):

        class Both(Reader):
            def process_frame(self, frame: Any, meta: dict[str, Any]) -> None:
                return None


FAILING_FINISH_SCRIPT = """
from vpipe import VPipePlugin

class FailingFinish(VPipePlugin):
    def process_meta(self, meta):
        return meta

    def finish(self):
        raise ValueError("no summary")

FailingFinish().run()
"""


def test_a_failing_finish_is_reported() -> None:
    result = subprocess.run(
        [sys.executable, "-c", FAILING_FINISH_SCRIPT],
        input=b'{"n": 0}\n',
        capture_output=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 1
    assert _out(result) == [{"n": 0}]
    stderr = result.stderr.decode()
    assert "FailingFinish: finish failed" in stderr
    assert "ValueError: no summary" in stderr


FRAME_FINISH_SCRIPT = """
from vpipe import VPipePlugin

class MeanPlugin(VPipePlugin):
    def __init__(self):
        super().__init__()
        self.means = []

    def process_frame(self, frame, meta):
        self.means.append(float(frame.mean()))
        return meta

    def finish(self):
        self.emit({"means": self.means})

MeanPlugin().run()
"""


def test_a_plugin_that_reads_the_frames_has_finish_and_emit(arena: Arena) -> None:
    line = {"frame_id": 0, "memory": arena.memory(acquire(arena, 10))}
    result = subprocess.run(
        [sys.executable, "-c", FRAME_FINISH_SCRIPT],
        input=orjson.dumps(line) + b"\n",
        capture_output=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert _out(result) == [line, {"means": [10.0]}]


def test_a_closed_stdout_stops_the_plugin() -> None:
    plugin = subprocess.Popen(
        [sys.executable, "-c", COUNTER_SCRIPT, "pass"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert plugin.stdin is not None and plugin.stdout is not None
    plugin.stdout.close()  # the next stage exited
    # Lines until the plugin finds out
    try:
        for n in range(10_000):
            plugin.stdin.write(orjson.dumps({"n": n}) + b"\n")
            plugin.stdin.flush()
    except BrokenPipeError:
        pass
    _, stderr = plugin.communicate(timeout=60)

    assert plugin.returncode == 1
    assert b"stdout closed by the next stage, stopping" in stderr
    assert b"Traceback" not in stderr


def test_emit_writes_only_while_run_runs() -> None:
    with pytest.raises(RuntimeError, match="while run"):
        Reader().emit({"n": 0})
