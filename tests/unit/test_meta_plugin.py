"""MetaPlugin: a stage of JSON lines only, which never maps a frame.

run() redirects file descriptor 1, which would break pytest's own capture: the
plugins run in a subprocess.
"""

import subprocess
import sys
from typing import Any

import orjson
import pytest

from vpipe import MetaPlugin

COUNTER_SCRIPT = """
import sys, threading
from vpipe import MetaPlugin

class CounterPlugin(MetaPlugin):
    on_error = sys.argv[1]

    def __init__(self):
        super().__init__()
        self.count = 0

    def process_line(self, meta):
        print("this log must not reach stdout")
        if meta.get("fail"):
            raise RuntimeError("failed on purpose")
        if meta.get("skip"):
            return []
        self.count += 1
        # Lines written by another thread, before this line's own
        if meta.get("emit"):
            thread = threading.Thread(target=self.emit, args=({"emitted": meta["n"]},))
            thread.start()
            thread.join()
        return [meta, {"copy_of": meta["n"]}] if meta.get("twice") else [meta]

    def finish(self):
        return [{"count": self.count}]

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
    )


def _json(*lines: dict[str, Any]) -> list[bytes]:
    return [orjson.dumps(line) for line in lines]


def _out(result: subprocess.CompletedProcess[bytes]) -> list[dict[str, Any]]:
    return [orjson.loads(raw) for raw in result.stdout.splitlines()]


def test_each_line_gives_the_lines_process_line_returns() -> None:
    result = _run(
        _json(
            {"n": 0},
            {"n": 1, "skip": True},
            {"n": 2, "twice": True},
            {"n": 3, "emit": True},
        )
        + [b"", b"  "]
    )

    assert result.returncode == 0, result.stderr
    assert _out(result) == [
        {"n": 0},
        {"n": 2, "twice": True},
        {"copy_of": 2},
        {"emitted": 3},
        {"n": 3, "emit": True},
        {"count": 3},  # finish(), at the end of the input
    ]
    assert result.stderr.count(b"this log must not reach stdout") == 4


def test_frame_lines_go_through_without_their_arena() -> None:
    # After vpipe-sink: the slot is free, and the arena may be gone
    line = {"frame_id": 0, "memory": {"shm_name": "/vpipe_test_gone", "slot_id": 3}}
    result = _run(_json(line))

    assert result.returncode == 0, result.stderr
    assert _out(result) == [line, {"count": 1}]


def test_a_failing_line_is_passed_on_with_its_error() -> None:
    result = _run(_json({"n": 0, "fail": True}, {"n": 1}) + [b"not json", b"[1]"])

    assert result.returncode == 1
    error = {"stage": "CounterPlugin", "error": "RuntimeError: failed on purpose"}
    assert _out(result) == [
        {"n": 0, "fail": True, "errors": [error]},
        {"n": 1},
        {"count": 1},
    ]
    stderr = result.stderr.decode()
    assert "CounterPlugin: line 1: process_line failed" in stderr
    assert "line 3: JSONDecodeError" in stderr
    assert "line 4: ProtocolError: not a JSON object" in stderr
    assert "CounterPlugin: 3 line(s) failed" in stderr


def test_a_failing_line_is_dropped_on_request() -> None:
    result = _run(_json({"n": 0, "fail": True}, {"n": 1}), on_error="drop")

    assert result.returncode == 1
    assert _out(result) == [{"n": 1}, {"count": 1}]


def test_a_failing_line_stops_the_plugin_on_request() -> None:
    result = _run(_json({"n": 0}, {"n": 1, "fail": True}, {"n": 2}), on_error="raise")

    assert result.returncode == 1
    assert _out(result) == [{"n": 0}]
    assert b"RuntimeError: failed on purpose" in result.stderr


FAILING_FINISH_SCRIPT = """
from vpipe import MetaPlugin

class FailingFinish(MetaPlugin):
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
    )

    assert result.returncode == 1
    assert _out(result) == [{"n": 0}]
    stderr = result.stderr.decode()
    assert "FailingFinish: finish failed" in stderr
    assert "ValueError: no summary" in stderr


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
        MetaPlugin().emit({"n": 0})


def test_options_are_those_of_every_plugin() -> None:
    plugin = MetaPlugin.from_argv(["--on-error", "drop"])
    assert isinstance(plugin, MetaPlugin)
    assert plugin.on_error == "drop"
