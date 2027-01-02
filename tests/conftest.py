"""What the tests of tests/ share: arenas, and the pipelines of release binaries
that the tests directly in tests/ run, which are marked `integration` here (see
pytest.ini).

Fixtures come by name, and tests import the rest with `from conftest import ...`.
What the plugins' tests need too is in helpers.py.
"""

import ctypes
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import orjson
import pytest

from vpipe import PyShmArena

from helpers import temp_shm_name

# --- Arenas: small frames and few slots, to keep the tests fast -----------------

SHAPE = (64, 64, 3)
FRAME_BYTES = SHAPE[0] * SHAPE[1] * SHAPE[2]
NUM_SLOTS = 4


@dataclass
class Arena:
    name: str
    arena: PyShmArena
    num_slots: int = NUM_SLOTS
    frame_bytes: int = FRAME_BYTES

    def memory(self, slot_id: int) -> dict[str, object]:
        """The `memory` field of a JSONL line pointing at `slot_id`."""
        return {
            "shm_name": self.name,
            "slot_id": slot_id,
            "shape": list(SHAPE),
        }

    def line(self, slot_id: int, **fields: object) -> dict[str, Any]:
        """A JSONL line pointing at `slot_id`, with `fields`. Without a `frame_id`,
        the SDK doesn't check it against the slot header."""
        return {"memory": self.memory(slot_id), **fields}


@pytest.fixture
def shm_name() -> Iterator[str]:
    """A unique `/vpipe_test_*` arena name, whose file is removed after the test."""
    with temp_shm_name() as name:
        yield name


@pytest.fixture
def arena(shm_name: str) -> Arena:
    """A freshly created 4-slot arena of 64x64x3 frames."""
    return Arena(shm_name, PyShmArena.create(shm_name, NUM_SLOTS, FRAME_BYTES))


def acquire(arena: Arena, fill: int, frame_id: int = 0) -> int:
    """Claims a slot, fills its pixels with `fill` and writes `frame_id` in its
    header, like a source would: a line of that slot must have this `frame_id`."""
    slot_id = arena.arena.acquire_free_slot(0)
    assert slot_id is not None
    ctypes.memset(arena.arena.slot_ptr_addr(slot_id), fill, FRAME_BYTES)
    h, w, c = SHAPE
    arena.arena.write_frame_meta(slot_id, w, h, c, frame_id, time.time_ns())
    return slot_id


# --- Pipelines of release binaries and plugins (the tests directly in tests/) ---

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
BIN_DIR = Path(os.environ.get("VPIPE_BIN_DIR", ROOT / "target" / "release"))
SOURCE = str(BIN_DIR / "vpipe-source")
SINK = str(BIN_DIR / "vpipe-sink")
PROBE = str(BIN_DIR / "vpipe-probe")
VIEW = str(BIN_DIR / "vpipe-view")
TAP = str(BIN_DIR / "vpipe-tap")
TEE = str(BIN_DIR / "vpipe-tee")
# The console scripts of the Python plugins, next to the interpreter
DETECT = str(Path(sys.executable).parent / "vpipe-detect")
TRACK = str(Path(sys.executable).parent / "vpipe-track")
OCR = str(Path(sys.executable).parent / "vpipe-ocr")
CLASSIFY = str(Path(sys.executable).parent / "vpipe-classify")
REID = str(Path(sys.executable).parent / "vpipe-reid")

# Every pixel of frame N has the value N % 256: plugins can check what they read
GRAY_RAMP = "nullsrc=size=64x48:rate=25,format=gbrp,geq=r=N:g=N:b=N"
TESTSRC = "testsrc2=size=64x48:rate=25"
# A pipeline still running after this long is killed: a hung pipeline fails its
# test instead of blocking the run
PIPELINE_TIMEOUT = 60.0


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """The tests directly in tests/ run whole pipelines: they are integration tests,
    skipped when ffmpeg or the binaries are missing."""
    missing = [Path(b).name for b in (SOURCE, SINK, PROBE, VIEW, TAP, TEE) if not Path(b).exists()]
    for item in items:
        if item.path.parent != TESTS:
            continue
        item.add_marker(pytest.mark.integration)
        if shutil.which("ffmpeg") is None:
            item.add_marker(pytest.mark.skip(reason="ffmpeg is not installed"))
        if missing:
            item.add_marker(
                pytest.mark.skip(
                    reason=f"{', '.join(missing)} not built in {BIN_DIR}: run `uv run invoke integration`"
                )
            )


PLUGIN = """
import os, time
from vpipe import VPipePlugin

class TestPlugin(VPipePlugin):
    def __init__(self):
        super().__init__()
        self.delay = float(os.environ.get("PLUGIN_DELAY", "0"))
        self.crash_after = int(os.environ.get("PLUGIN_CRASH_AFTER", "-1"))
        self.count = 0

    def process_frame(self, frame, meta):
        if self.count == self.crash_after:
            raise RuntimeError("plugin crashed on purpose")
        self.count += 1
        time.sleep(self.delay)
        print(f"plugin log for frame {meta['frame_id']}")  # must end up on stderr
        meta["plugin"] = {"mean": float(frame.mean()), "shape": list(frame.shape)}
        return meta

TestPlugin.main()
"""


@pytest.fixture
def plugin(tmp_path: Path) -> list[str]:
    """Command line of the test plugin."""
    script = tmp_path / "test_plugin.py"
    script.write_text(PLUGIN)
    return [sys.executable, str(script)]


@dataclass
class Pipeline:
    """Processes connected by pipes, all in one process group (like a shell pipeline).

    Every source writes to the same pipe, which feeds the first stage. A watchdog
    kills the group after `timeout` seconds: the reads of its output then end, and
    `lines()` and `wait()` fail the test.
    """

    timeout: float = PIPELINE_TIMEOUT
    procs: list["subprocess.Popen[bytes]"] = field(default_factory=list)
    stderr_files: list[IO[bytes]] = field(default_factory=list)
    timed_out: bool = False
    watchdog: threading.Timer | None = None

    @classmethod
    def start(
        cls,
        tmp_path: Path,
        sources: Sequence[list[str]],
        stages: Sequence[list[str]],
        env: dict[str, str] | None = None,
        timeout: float = PIPELINE_TIMEOUT,
    ) -> "Pipeline":
        pipeline = cls(timeout)
        full_env = {**os.environ, **(env or {})}
        read_end, write_end = os.pipe()
        for command in sources:
            pipeline._spawn(tmp_path, command, None, write_end, full_env)
        os.close(write_end)
        stdin: int | IO[bytes] = read_end
        for i, command in enumerate(stages):
            last = i == len(stages) - 1
            proc = pipeline._spawn(tmp_path, command, stdin, subprocess.PIPE, full_env)
            # The child has its own copy: closing ours lets EOF propagate
            if isinstance(stdin, int):
                os.close(stdin)
            else:
                stdin.close()
            if not last:
                assert proc.stdout is not None
                stdin = proc.stdout
        pipeline.watchdog = threading.Timer(timeout, pipeline._expire)
        pipeline.watchdog.daemon = True
        pipeline.watchdog.start()
        return pipeline

    def _expire(self) -> None:
        if all(p.poll() is not None for p in self.procs):
            return
        self.timed_out = True
        try:
            self.signal_group(signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _fail_if_timed_out(self) -> None:
        if self.timed_out:
            pytest.fail(f"pipeline still running after {self.timeout} s: killed")

    def _spawn(
        self,
        tmp_path: Path,
        command: list[str],
        stdin: int | IO[bytes] | None,
        stdout: int,
        env: dict[str, str],
    ) -> "subprocess.Popen[bytes]":
        # Kept open: stderr() reads it back after the pipeline ends
        stderr = open(tmp_path / f"stderr_{len(self.procs)}.log", "w+b")  # noqa: SIM115
        self.stderr_files.append(stderr)
        leader = self.procs[0].pid if self.procs else 0
        proc = subprocess.Popen(
            command,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            env=env,
            # The first process leads a new group, the others join it
            process_group=leader,
        )
        self.procs.append(proc)
        return proc

    @property
    def stdout(self) -> IO[bytes]:
        out = self.procs[-1].stdout
        assert out is not None
        return out

    def lines(self) -> Iterator[dict[str, Any]]:
        """JSON lines printed by the last stage, until EOF."""
        for raw in self.stdout:
            yield orjson.loads(raw)
        self._fail_if_timed_out()

    def signal_group(self, sig: int) -> None:
        """Like Ctrl+C in a terminal: the signal reaches every process."""
        os.killpg(self.procs[0].pid, sig)

    def wait(self, timeout: float = 60) -> list[int]:
        deadline = time.monotonic() + timeout
        try:
            codes = [p.wait(max(0.1, deadline - time.monotonic())) for p in self.procs]
        except subprocess.TimeoutExpired:
            self.signal_group(signal.SIGKILL)
            raise
        finally:
            if self.watchdog is not None:
                self.watchdog.cancel()
        self._fail_if_timed_out()
        return codes

    def stderr(self, index: int) -> str:
        f = self.stderr_files[index]
        f.seek(0)
        return f.read().decode(errors="replace")


def run_pipeline(
    tmp_path: Path,
    sources: Sequence[list[str]],
    stages: Sequence[list[str]],
    env: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[int], Pipeline]:
    pipeline = Pipeline.start(tmp_path, sources, stages, env)
    lines = list(pipeline.lines())
    return lines, pipeline.wait(), pipeline


def source(shm_name: str, *args: str) -> list[str]:
    return [SOURCE, "--shm", shm_name, *args]


def probe_summary(stderr: str, name: str) -> re.Match[str]:
    match = re.search(
        rf"^vpipe-probe\[{name}\]: (\d+) line\(s\) .*, (\d+) dropped, "
        rf"latency mean ([\d.]+) ms",
        stderr,
        re.MULTILINE,
    )
    assert match, stderr
    return match
