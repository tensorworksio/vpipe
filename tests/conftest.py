"""What the tests share: arenas, Tinygrad devices, tiny detection models, and the
pipelines of release binaries that the tests directly in tests/ run.

Fixtures come by name, and tests import the rest with `from conftest import ...`.
The tests directly in tests/ are marked `integration` here (see pytest.ini).
"""

import ctypes
import functools
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import numpy as np
import numpy.typing as npt
import orjson
import pytest
from tinygrad.device import Device

from vpipe import PyShmArena, shm_path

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


@pytest.fixture
def shm_name() -> Iterator[str]:
    """A unique `/vpipe_test_*` arena name, whose file is removed after the test."""
    name = f"/vpipe_test_{uuid.uuid4().hex}"
    try:
        yield name
    finally:
        shm_path(name).unlink(missing_ok=True)


@pytest.fixture
def arena(shm_name: str) -> Arena:
    """A freshly created 4-slot arena of 64x64x3 frames."""
    return Arena(shm_name, PyShmArena.create(shm_name, NUM_SLOTS, FRAME_BYTES))


def acquire(arena: Arena, fill: int) -> int:
    """Claims a slot and fills its pixels with `fill`, like a source would."""
    slot_id = arena.arena.acquire_free_slot(0)
    assert slot_id is not None
    ctypes.memset(arena.arena.slot_ptr_addr(slot_id), fill, FRAME_BYTES)
    return slot_id


# --- Tinygrad devices: the CPU, and the default device when it is another -------


@functools.cache
def _works(device: str) -> bool:
    """Whether Tinygrad can compile and run a kernel on `device`."""
    try:
        from tinygrad.tensor import Tensor

        return bool((Tensor([1, 2], device=device) + 1).tolist() == [2, 3])
    except Exception:
        return False


def _device_param(device: str) -> object:
    # The CPU device needs clang; GPUs need their driver
    return pytest.param(
        device,
        marks=pytest.mark.skipif(
            not _works(device), reason=f"Tinygrad can't run kernels on {device}"
        ),
    )


DEVICES = [_device_param("CPU")] + (
    [_device_param(Device.DEFAULT)] if Device.DEFAULT != "CPU" else []
)


# --- Tiny ONNX detectors for vpipe-detect, built by the tests: no model file --


NAMES = "{0: 'person', 1: 'car'}"

# The model's final detections: x1, y1, x2, y2 in input pixels, score, class
# (0 = person, 1 = car), like YOLO26's. Row 0's score is the mean of the model
# input, in [0, 1]: it follows the frame's pixels. Row 2 is always under the
# default threshold (0.25).
ROWS = [
    [8, 8, 24, 24, 0.0, 0],
    [8, 8, 24, 24, 0.4, 1],
    [0, 0, 4, 4, 0.1, 0],
]


def tiny_detector_onnx(
    path: Path,
    input_shape: Sequence[int | str] = (1, 3, 32, 32),
    names: str | None = NAMES,
    output: npt.NDArray[np.float32] | None = None,
) -> str:
    """A model with a (1, 3, 6) output of ROWS, whose row 0 scores the input's mean.

    `output` replaces ROWS, with any shape, to make a model that isn't end-to-end.
    """
    import onnx  # a dev dependency, only needed by the tests that build models
    from onnx import TensorProto, helper, numpy_helper

    if output is None:
        output = np.array([ROWS], dtype=np.float32)
    mask = np.zeros_like(output)
    if output.shape[-1] == 6:
        mask[0, 0, 4] = 1
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=1),
        helper.make_node("Reshape", ["mean", "flat"], ["mean_flat"]),
        helper.make_node("Mul", ["mean_flat", "mask"], ["scaled"]),
        helper.make_node("Add", ["base", "scaled"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_detector",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, output.shape)],
        [
            numpy_helper.from_array(output, "base"),
            numpy_helper.from_array(mask, "mask"),
            numpy_helper.from_array(np.ones(output.ndim, dtype=np.int64), "flat"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    if names is not None:
        helper.set_model_props(model, {"names": names, "task": "detect"})
    onnx.save(model, path)
    return str(path)


# --- Pipelines of release binaries and plugins (the tests directly in tests/) ---

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
BIN_DIR = Path(os.environ.get("VPIPE_BIN_DIR", ROOT / "target" / "release"))
SOURCE = str(BIN_DIR / "vpipe-source")
SINK = str(BIN_DIR / "vpipe-sink")
STATS = str(BIN_DIR / "vpipe-stats")
VIEW = str(BIN_DIR / "vpipe-view")
TEE = str(BIN_DIR / "vpipe-tee")
# The console scripts of the Python plugins, next to the interpreter
DETECT = str(Path(sys.executable).parent / "vpipe-detect")
TRACK = str(Path(sys.executable).parent / "vpipe-track")

# Every pixel of frame N has the value N % 256: plugins can check what they read
GRAY_RAMP = "nullsrc=size=64x48:rate=25,format=gbrp,geq=r=N:g=N:b=N"
TESTSRC = "testsrc2=size=64x48:rate=25"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """The tests directly in tests/ run whole pipelines: they are integration tests,
    skipped when ffmpeg or the binaries are missing."""
    missing = [
        Path(b).name for b in (SOURCE, SINK, STATS, VIEW, TEE) if not Path(b).exists()
    ]
    for item in items:
        if item.path.parent != TESTS:
            continue
        item.add_marker(pytest.mark.integration)
        if shutil.which("ffmpeg") is None:
            item.add_marker(pytest.mark.skip(reason="ffmpeg is not installed"))
        if missing:
            item.add_marker(
                pytest.mark.skip(
                    reason=f"{', '.join(missing)} not built in {BIN_DIR}: "
                    "run `uv run invoke integration`"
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

    Every source writes to the same pipe, which feeds the first stage.
    """

    procs: list["subprocess.Popen[bytes]"] = field(default_factory=list)
    stderr_files: list[IO[bytes]] = field(default_factory=list)

    @classmethod
    def start(
        cls,
        tmp_path: Path,
        sources: Sequence[list[str]],
        stages: Sequence[list[str]],
        env: dict[str, str] | None = None,
    ) -> "Pipeline":
        pipeline = cls()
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
        return pipeline

    def _spawn(
        self,
        tmp_path: Path,
        command: list[str],
        stdin: int | IO[bytes] | None,
        stdout: int,
        env: dict[str, str],
    ) -> "subprocess.Popen[bytes]":
        stderr = open(tmp_path / f"stderr_{len(self.procs)}.log", "w+b")
        self.stderr_files.append(stderr)
        leader = self.procs[0].pid if self.procs else 0
        proc = subprocess.Popen(
            command,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            env=env,
            # The first process leads a new group, the others join it
            preexec_fn=lambda: os.setpgid(0, leader),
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

    def signal_group(self, sig: int) -> None:
        """Like Ctrl+C in a terminal: the signal reaches every process."""
        os.killpg(self.procs[0].pid, sig)

    def wait(self, timeout: float = 60) -> list[int]:
        deadline = time.monotonic() + timeout
        try:
            return [p.wait(max(0.1, deadline - time.monotonic())) for p in self.procs]
        except subprocess.TimeoutExpired:
            self.signal_group(signal.SIGKILL)
            raise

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


def stats_summary(stderr: str, name: str) -> re.Match[str]:
    match = re.search(
        rf"^vpipe-stats\[{name}\]: (\d+) line\(s\) .*, (\d+) dropped, "
        rf"latency mean ([\d.]+) ms",
        stderr,
        re.MULTILINE,
    )
    assert match, stderr
    return match
