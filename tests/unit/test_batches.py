"""process_frames: one frame of each source at once, from the lines waiting."""

import subprocess
import sys
from collections import deque
from collections.abc import Iterator

import numpy as np
import orjson
import pytest

import vpipe.plugin
from vpipe import Frame, Meta, PyShmArena, VPipePlugin, shm_path

from conftest import FRAME_BYTES, NUM_SLOTS, SHAPE, Arena, acquire

# Logs each batch's frames as "batch <arena>:<frame_id> ...", and adds each
# frame's first pixel and the number of sources seen. Frame 0 takes a while: the
# lines behind it arrive meanwhile, and wait
BATCH_SCRIPT = """
import sys, time
from vpipe import VPipePlugin

class BatchPlugin(VPipePlugin):
    def process_frames(self, frames, metas):
        names = " ".join(f"{m['memory']['shm_name'][-1]}:{m['frame_id']}" for m in metas)
        print(f"batch {names}", file=sys.stderr, flush=True)
        if metas[0]["frame_id"] == 0:
            time.sleep(0.3)
        out = []
        for frame, meta in zip(frames, metas):
            if meta.get("drop"):
                out.append(None)
                continue
            if meta.get("fail"):
                raise RuntimeError("bad batch")
            meta["pixel"] = int(frame[0, 0, 0])
            meta["sources"] = self.sources
            out.append(meta)
        return out

BatchPlugin().run()
"""


@pytest.fixture
def arenas(shm_name: str) -> Iterator[list[Arena]]:
    """Three arenas, named ..._a, ..._b and ..._c: one per source."""
    names = [f"{shm_name}_{suffix}" for suffix in "abc"]
    try:
        yield [
            Arena(name, PyShmArena.create(name, NUM_SLOTS, FRAME_BYTES))
            for name in names
        ]
    finally:
        for name in names:
            shm_path(name).unlink(missing_ok=True)


def _line(arena: Arena, frame_id: int, **fields: object) -> dict[str, object]:
    slot = acquire(arena, 10 * frame_id + "abc".index(arena.name[-1]), frame_id)
    return {"frame_id": frame_id, "memory": arena.memory(slot), **fields}


def _run(
    first: dict[str, object], backlog: list[dict[str, object]]
) -> tuple[list[dict[str, object]], list[str], str]:
    """Runs the plugin on `first`, writes `backlog` while it processes it, and
    returns the lines out, the batches it got, and its stderr."""
    proc = subprocess.Popen(
        [sys.executable, "-c", BATCH_SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stderr is not None
    proc.stdin.write(orjson.dumps(first) + b"\n")
    proc.stdin.flush()
    assert proc.stderr.readline().startswith(b"batch ")
    proc.stdin.write(b"".join(orjson.dumps(line) + b"\n" for line in backlog))
    proc.stdin.close()
    stdout, stderr_bytes = proc.communicate(timeout=30)
    stderr = stderr_bytes.decode()
    batches = [line[6:] for line in stderr.splitlines() if line.startswith("batch ")]
    out = [orjson.loads(raw) for raw in stdout.splitlines()]
    return out, batches, f"{proc.returncode}\n{stderr}"


def test_a_batch_takes_one_waiting_frame_of_each_source(arenas: list[Arena]) -> None:
    a, b, c = arenas
    first = _line(a, 0)
    backlog = [_line(a, 1), _line(b, 1), _line(a, 2), _line(c, 1), _line(b, 2)]

    out, batches, status = _run(first, backlog)

    assert status.startswith("0\n"), status
    # c:1 passes a:2, which waits behind a:1. Each source keeps its order
    assert batches == ["a:1 b:1 c:1", "a:2 b:2"]
    ids = [(line["memory"]["shm_name"][-1], line["frame_id"]) for line in out]  # type: ignore[index]
    assert ids == [("a", 0), ("a", 1), ("b", 1), ("c", 1), ("a", 2), ("b", 2)]
    # Each frame is its own, and the sources were all read before the batch
    assert [line["pixel"] for line in out] == [0, 10, 11, 12, 20, 21]
    assert [line["sources"] for line in out] == [1, 3, 3, 3, 3, 3]


def test_a_frame_returned_as_none_is_dropped_and_released(arenas: list[Arena]) -> None:
    a, b, _ = arenas
    first = _line(a, 0)
    dropped = _line(b, 1, drop=True)

    out, _, status = _run(first, [_line(a, 1), dropped])

    assert status.startswith("0\n"), status
    assert [line["frame_id"] for line in out] == [0, 1]
    slot = dropped["memory"]["slot_id"]  # type: ignore[index]
    assert b.arena.ref_count(slot) == 0


def test_a_failed_batch_passes_each_of_its_lines_on_with_the_error(
    arenas: list[Arena],
) -> None:
    a, b, _ = arenas
    first = _line(a, 0)
    backlog = [_line(a, 1), _line(b, 1, fail=True)]

    out, _, status = _run(first, backlog)

    assert status.startswith("1\n"), status
    assert "line 2: process_frames failed" in status
    assert out[1:] == [
        {
            **line,
            "errors": [{"stage": "BatchPlugin", "error": "RuntimeError: bad batch"}],
        }
        for line in backlog
    ]


def test_a_bad_line_fails_alone_and_the_others_make_a_batch(
    arenas: list[Arena],
) -> None:
    a, b, _ = arenas
    first = _line(a, 0)
    bad = {"frame_id": 1, "memory": {"shm_name": b.name, "slot_id": 0}}

    out, batches, status = _run(first, [_line(a, 1), bad])

    assert status.startswith("1\n"), status
    assert batches == ["a:1"]
    assert out[1]["frame_id"] == 1 and "pixel" in out[1]
    assert out[2]["errors"][0]["error"].startswith("ProtocolError")  # type: ignore[index]


def test_by_default_process_frames_calls_process_frame() -> None:
    class Plugin(VPipePlugin):
        def process_frame(self, frame: Frame, meta: Meta) -> Meta | None:
            return None if meta.get("drop") else {**meta, "mean": float(frame.mean())}

    frames = [np.full(SHAPE, n, dtype=np.uint8) for n in (1, 2)]
    out = Plugin().process_frames(frames, [{"drop": True}, {}])
    assert out == [None, {"mean": 2.0}]


def test_a_plugin_cant_batch_frames_and_read_only_the_json() -> None:
    with pytest.raises(TypeError, match="overrides both process_frame"):

        class Plugin(VPipePlugin):
            def process_frames(
                self, frames: list[Frame], metas: list[Meta]
            ) -> list[Meta | None]:
                return list(metas)

            def process_meta(self, meta: Meta) -> Meta:
                return meta


def _waiting(*arenas: str | None) -> "deque[vpipe.plugin._Waiting]":
    return deque(
        vpipe.plugin._Waiting(n, b"{}", arena, None) for n, arena in enumerate(arenas)
    )


def test_one_per_arena_takes_the_first_line_of_each_source() -> None:
    waiting = _waiting("a", "a", "b", None, "c", "b")
    batch = vpipe.plugin._one_per_arena(waiting)
    assert [line.line_no for line in batch] == [0, 2, 4]
    assert [line.line_no for line in waiting] == [1, 3, 5]
    # A line without an arena goes alone, once it is first
    assert [line.line_no for line in vpipe.plugin._one_per_arena(waiting)] == [1, 5]
    assert [line.line_no for line in vpipe.plugin._one_per_arena(waiting)] == [3]
