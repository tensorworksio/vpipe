"""leaky downstream: a busy plugin skips to the newest waiting frame of each source."""

import os
import subprocess
import sys

import orjson
import pytest

import vpipe.plugin
from vpipe import PyShmArena, shm_path

from conftest import FRAME_BYTES, NUM_SLOTS, Arena, acquire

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
        line = {
            "frame_id": frame_id,
            "memory": arena.memory(acquire(arena, 0, frame_id)),
        }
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
