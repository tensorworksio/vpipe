"""--on-error: what a plugin does with a line that fails (pass, drop or raise)."""

import subprocess
import sys

import orjson

from conftest import Arena, acquire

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
        check=False,
    )


def _bad_lines(arena: Arena) -> tuple[list[int], bytes]:
    """Five lines, of which only the first and the last are valid."""
    slots = [acquire(arena, 0, frame_id) for frame_id in (0, 1, 2, 4)]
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
        "memory": arena.memory(acquire(arena, 0, 1)),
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
