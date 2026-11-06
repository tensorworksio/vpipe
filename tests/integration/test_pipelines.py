"""Integration tests: whole pipelines made of the release binaries and a real plugin.

    vpipe-source (ffmpeg) | plugin (VPipePlugin) | vpipe-sink

Run them with `uv run invoke integration`, which builds the release binaries first.
They are skipped when ffmpeg or the binaries are missing.
"""

import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import numpy as np
import orjson
import pytest
from tiny_detector import tiny_detector_onnx

from vpipe import PyShmArena, shm_path

ROOT = Path(__file__).resolve().parents[2]
BIN_DIR = Path(os.environ.get("VPIPE_BIN_DIR", ROOT / "target" / "release"))
SOURCE = str(BIN_DIR / "vpipe-source")
SINK = str(BIN_DIR / "vpipe-sink")
STATS = str(BIN_DIR / "vpipe-stats")
VIEW = str(BIN_DIR / "vpipe-view")
TEE = str(BIN_DIR / "vpipe-tee")
# The console scripts of the Python plugins, next to the interpreter
DETECT = str(Path(sys.executable).parent / "vpipe-detect")
TRACK = str(Path(sys.executable).parent / "vpipe-track")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        shutil.which("ffmpeg") is None, reason="ffmpeg is not installed"
    ),
    pytest.mark.skipif(
        not all(Path(b).exists() for b in (SOURCE, SINK, STATS, VIEW, TEE)),
        reason=f"binaries not built in {BIN_DIR}: run `uv run invoke integration`",
    ),
]

# Every pixel of frame N has the value N % 256: plugins can check what they read
GRAY_RAMP = "nullsrc=size=64x48:rate=25,format=gbrp,geq=r=N:g=N:b=N"
TESTSRC = "testsrc2=size=64x48:rate=25"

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


def test_frames_flow_from_source_to_sink(
    tmp_path: Path, shm_name: str, plugin: list[str]
) -> None:
    src = source(shm_name, "--lavfi", GRAY_RAMP, "--frames", "50", "--pool-size", "4")
    lines, codes, pipeline = run_pipeline(tmp_path, [src], [plugin, [SINK]])

    assert codes == [0, 0, 0], [pipeline.stderr(i) for i in range(3)]
    assert [line["frame_id"] for line in lines] == list(range(50))
    for line in lines:
        # The plugin read the right pixels, and every field went through the sink
        assert line["plugin"] == {"mean": float(line["frame_id"]), "shape": [48, 64, 3]}
        assert line["vpipe_version"] == "1.1"
        assert line["memory"]["shm_name"] == shm_name
        assert line["memory"]["slot_id"] < 4
    assert "plugin log for frame 49" in pipeline.stderr(1)
    assert "50 frame(s), 0 dropped" in pipeline.stderr(0)
    assert not shm_path(shm_name).exists(), "the source must remove its arena"


def test_a_video_file_through_the_pipeline(
    tmp_path: Path, shm_name: str, plugin: list[str]
) -> None:
    video = tmp_path / "ramp.mkv"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"]
        + [GRAY_RAMP.replace("64x48", "80x60"), "-frames:v", "30", "-c:v", "ffv1"]
        + [str(video)],
        check=True,
    )
    # The size is probed from the file
    src = source(shm_name, "--video", str(video), "--pool-size", "4")
    lines, codes, pipeline = run_pipeline(tmp_path, [src], [plugin, [SINK]])

    assert codes == [0, 0, 0], pipeline.stderr(0)
    assert [line["plugin"]["mean"] for line in lines] == [float(n) for n in range(30)]
    assert lines[0]["memory"]["shape"] == [60, 80, 3]
    assert not shm_path(shm_name).exists()


def test_a_slow_plugin_slows_the_source_without_losing_frames(
    tmp_path: Path, shm_name: str, plugin: list[str]
) -> None:
    src = source(shm_name, "--lavfi", TESTSRC, "--frames", "30", "--pool-size", "2")
    lines, codes, _ = run_pipeline(
        tmp_path, [src], [plugin, [SINK]], env={"PLUGIN_DELAY": "0.01"}
    )

    assert codes == [0, 0, 0]
    assert [line["frame_id"] for line in lines] == list(range(30))


def test_leaky_upstream_drops_new_frames_for_a_slow_plugin(
    tmp_path: Path, shm_name: str, plugin: list[str]
) -> None:
    src = source(
        shm_name, "--lavfi", TESTSRC, "--frames", "100", "--pool-size", "2"
    ) + ["--leaky", "upstream"]
    lines, codes, pipeline = run_pipeline(
        tmp_path, [src], [plugin, [SINK]], env={"PLUGIN_DELAY": "0.02"}
    )

    assert codes == [0, 0, 0]
    ids = [line["frame_id"] for line in lines]
    assert 0 < len(ids) < 100
    assert ids == sorted(set(ids))
    dropped = 100 - len(ids)
    assert f"{len(ids)} frame(s), {dropped} dropped" in pipeline.stderr(0)
    assert not shm_path(shm_name).exists()


def _stats_summary(stderr: str, name: str) -> re.Match[str]:
    match = re.search(
        rf"^vpipe-stats\[{name}\]: (\d+) line\(s\) .*, (\d+) dropped, "
        rf"latency mean ([\d.]+) ms",
        stderr,
        re.MULTILINE,
    )
    assert match, stderr
    return match


def test_stats_show_where_frames_wait(
    tmp_path: Path, shm_name: str, plugin: list[str]
) -> None:
    # A camera at 25 fps and a plugin that only manages 10 fps
    camera = ["--lavfi", TESTSRC, "--realtime", "--frames", "40"]
    src = source(shm_name, *camera, "--pool-size", "4", "--leaky", "upstream")
    stats = [STATS, "--interval", "0.2", "--name"]
    lines, codes, pipeline = run_pipeline(
        tmp_path,
        [src],
        [stats + ["src"], plugin, stats + ["det"], [SINK]],
        env={"PLUGIN_DELAY": "0.1"},
    )

    assert codes == [0, 0, 0, 0, 0], [pipeline.stderr(i) for i in range(5)]
    # The lines went through both vpipe-stats unchanged
    ids = [line["frame_id"] for line in lines]
    assert ids == sorted(set(ids))
    assert all("plugin" in line for line in lines)

    # Every line reached both, and the gaps are the frames the source dropped
    gaps = ids[-1] - ids[0] + 1 - len(ids)
    at_src = _stats_summary(pipeline.stderr(1), "src")
    at_det = _stats_summary(pipeline.stderr(3), "det")
    assert at_src.group(1, 2) == at_det.group(1, 2) == (str(len(ids)), str(gaps))
    assert int(at_src.group(2)) > 0
    # Frames wait in front of the slow plugin (up to 4 of them at 10 fps), not
    # between the source and the first vpipe-stats
    assert float(at_src.group(3)) < 50 < float(at_det.group(3))
    assert re.search(r"fps \| latency p50 .* \| pool \d/4$", pipeline.stderr(3), re.M)
    assert not shm_path(shm_name).exists()


def _latency_behind_a_slow_plugin(
    tmp_path: Path, shm_name: str, plugin: list[str], leaky: str
) -> tuple[re.Match[str], re.Match[str], str]:
    """A camera at 25 fps, a plugin at 10 fps and a pool of 8 slots: the vpipe-stats
    summaries in front of and behind the plugin, and the plugin's stderr."""
    camera = ["--lavfi", TESTSRC, "--realtime", "--frames", "50"]
    src = source(shm_name, *camera, "--pool-size", "8", "--leaky", leaky)
    stats = [STATS, "--interval", "0.2", "--name"]
    _, codes, pipeline = run_pipeline(
        tmp_path / leaky,
        [src],
        [stats + ["src"], plugin, stats + ["det"], [SINK]],
        env={"PLUGIN_DELAY": "0.1"},
    )
    assert codes == [0, 0, 0, 0, 0], [pipeline.stderr(i) for i in range(5)]
    assert not shm_path(shm_name).exists()
    return (
        _stats_summary(pipeline.stderr(1), "src"),
        _stats_summary(pipeline.stderr(3), "det"),
        pipeline.stderr(2),
    )


def test_leaky_downstream_keeps_a_slow_plugin_on_fresh_frames(
    tmp_path: Path, shm_name: str, plugin: list[str]
) -> None:
    (tmp_path / "upstream").mkdir()
    (tmp_path / "downstream").mkdir()
    _, queued, _ = _latency_behind_a_slow_plugin(tmp_path, shm_name, plugin, "upstream")
    at_src, fresh, plugin_stderr = _latency_behind_a_slow_plugin(
        tmp_path, shm_name, plugin, "downstream"
    )

    # Upstream: each frame waits for the whole pool in front of the plugin (8
    # frames at 10 fps). Downstream: at most for the frame being processed
    queued_ms, fresh_ms = float(queued.group(3)), float(fresh.group(3))
    assert queued_ms > 500, queued_ms
    assert fresh_ms < 300, fresh_ms
    # The plugin skipped the stale frames itself: they reached the first
    # vpipe-stats, and count as dropped at the second one
    assert int(fresh.group(2)) > int(at_src.group(2))
    assert "frame(s) skipped for newer ones (leaky downstream)" in plugin_stderr


def test_two_sources_share_one_plugin(
    tmp_path: Path, shm_name: str, plugin: list[str]
) -> None:
    second = shm_name + "_cam2"
    try:
        sources = [
            source(
                shm_name, "--lavfi", GRAY_RAMP, "--frames", "20", "--pool-size", "3"
            ),
            source(second, "--lavfi", TESTSRC, "--frames", "20", "--pool-size", "3"),
        ]
        lines, codes, _ = run_pipeline(tmp_path, sources, [plugin, [SINK]])

        assert codes == [0, 0, 0, 0]
        by_arena: dict[str, list[int]] = {}
        for line in lines:
            by_arena.setdefault(line["memory"]["shm_name"], []).append(line["frame_id"])
        # Lines of both sources are interleaved but never mixed up
        assert by_arena == {shm_name: list(range(20)), second: list(range(20))}
        assert not shm_path(second).exists()
    finally:
        shm_path(second).unlink(missing_ok=True)


def _fifo_branch(
    tmp_path: Path, stages: Sequence[list[str]], env: dict[str, str] | None = None
) -> tuple[Path, Pipeline]:
    """A branch of a vpipe-tee: a FIFO, and the stages that read it. The first
    stage opens the FIFO itself, like `stage < fifo` in a shell: so the test never
    blocks on it, and the tee sees the branch exit when that stage does."""
    fifo = tmp_path / "branch.fifo"
    os.mkfifo(fifo)
    branch_dir = tmp_path / "branch"
    branch_dir.mkdir()
    first = ["sh", "-c", 'fifo=$1; shift; exec "$@" < "$fifo"', "sh", str(fifo)]
    stages = [first + stages[0], *stages[1:]]
    # The branch has no source of its own: `true` writes nothing
    return fifo, Pipeline.start(branch_dir, [["true"]], stages, env)


def test_each_branch_of_a_tee_gets_every_frame_and_releases_it(
    tmp_path: Path, shm_name: str, plugin: list[str]
) -> None:
    # The plugin's branch is the slow one: the pool fills up behind it
    fifo, branch = _fifo_branch(tmp_path, [[SINK]])
    src = source(shm_name, "--lavfi", GRAY_RAMP, "--frames", "50", "--pool-size", "4")
    with ThreadPoolExecutor(1) as pool:
        branch_lines = pool.submit(lambda: list(branch.lines()))
        lines, codes, pipeline = run_pipeline(
            tmp_path,
            [src],
            [[TEE, str(fifo)], plugin, [SINK]],
            env={"PLUGIN_DELAY": "0.005"},
        )
        copies = branch_lines.result(timeout=60)

    assert codes == [0, 0, 0, 0], [pipeline.stderr(i) for i in range(4)]
    assert branch.wait() == [0, 0], branch.stderr(1)
    assert [line["frame_id"] for line in lines] == list(range(50))
    assert all(line["plugin"]["mean"] == line["frame_id"] for line in lines)
    # The other branch got the lines as they left the source
    assert [line["frame_id"] for line in copies] == list(range(50))
    assert not any("plugin" in line for line in copies)
    # Both sinks released their references: the source drained without waiting
    assert "still held" not in pipeline.stderr(0)
    assert not shm_path(shm_name).exists()


def test_a_branch_that_exits_stops_the_tee(
    tmp_path: Path, shm_name: str, plugin: list[str]
) -> None:
    fifo, branch = _fifo_branch(
        tmp_path,
        [plugin + ["--on-error", "raise"], [SINK]],
        env={"PLUGIN_CRASH_AFTER": "5"},
    )
    # A live input: the pipeline only stops because the branch does
    src = source(
        shm_name, "--lavfi", TESTSRC, "--pool-size", "4", "--drain-timeout", "0.5"
    )
    _, codes, pipeline = run_pipeline(tmp_path, [src], [[TEE, str(fifo)], [SINK]])
    branch_codes = branch.wait()

    assert branch_codes[1] != 0
    assert "plugin crashed on purpose" in branch.stderr(1)
    assert codes[1] == 1
    assert "closed by its branch" in pipeline.stderr(1)
    # The source noticed, gave up on the slots the crashed plugin held, and
    # cleaned up
    assert codes[0] == 0, pipeline.stderr(0)
    assert "downstream exited" in pipeline.stderr(0)
    assert not shm_path(shm_name).exists()


def test_a_crashing_plugin_does_not_leak_the_arena(
    tmp_path: Path, shm_name: str, plugin: list[str]
) -> None:
    src = source(
        shm_name, "--lavfi", TESTSRC, "--pool-size", "4", "--drain-timeout", "0.5"
    )
    lines, codes, pipeline = run_pipeline(
        tmp_path,
        [src],
        [plugin + ["--on-error", "raise"], [SINK]],
        env={"PLUGIN_CRASH_AFTER": "5"},
    )

    assert len(lines) == 5
    assert codes[1] != 0
    assert "plugin crashed on purpose" in pipeline.stderr(1)
    # The source noticed, gave up on the slots the plugin held, and cleaned up
    assert codes[0] == 0, pipeline.stderr(0)
    assert "downstream exited" in pipeline.stderr(0)
    assert not shm_path(shm_name).exists()


def test_failing_frames_flow_to_the_sink_with_their_error(
    tmp_path: Path, shm_name: str, plugin: list[str]
) -> None:
    src = source(shm_name, "--lavfi", TESTSRC, "--frames", "20", "--pool-size", "4")
    lines, codes, pipeline = run_pipeline(
        tmp_path, [src], [plugin, [SINK]], env={"PLUGIN_CRASH_AFTER": "5"}
    )

    # The plugin kept going and reports the failures, the sink released every slot
    assert codes == [0, 1, 0], [pipeline.stderr(i) for i in range(3)]
    assert [line["frame_id"] for line in lines] == list(range(20))
    assert all("plugin" in line and "errors" not in line for line in lines[:5])
    for line in lines[5:]:
        assert "plugin" not in line
        assert line["errors"] == [
            {"stage": "TestPlugin", "error": "RuntimeError: plugin crashed on purpose"}
        ]
    assert "15 line(s) failed" in pipeline.stderr(1)
    assert "20 frame(s), 0 dropped" in pipeline.stderr(0)
    assert not shm_path(shm_name).exists()


def test_ctrl_c_on_a_live_pipeline_leaves_nothing_behind(
    tmp_path: Path, shm_name: str, plugin: list[str]
) -> None:
    # An endless input paced like a camera: only Ctrl+C stops it
    src = source(shm_name, "--lavfi", TESTSRC, "--realtime", "--pool-size", "8")
    pipeline = Pipeline.start(tmp_path, [src], [plugin, [SINK]])
    lines = pipeline.lines()
    for _ in range(5):
        next(lines)

    # While it runs, the arena is fully allocated and the plugin holds some slots
    arena = PyShmArena.open(shm_name)
    path = shm_path(shm_name)
    assert path.stat().st_size == 64 + 8 * (64 + 64 * 48 * 3)
    assert path.stat().st_blocks * 512 >= path.stat().st_size
    assert all(arena.ref_count(slot) <= 1 for slot in range(8))
    del arena

    pipeline.signal_group(signal.SIGINT)
    for _ in lines:  # drain stdout until EOF
        pass
    codes = pipeline.wait(timeout=20)

    assert codes[0] == 0, pipeline.stderr(0)
    assert "vpipe-source: stopping" in pipeline.stderr(0)
    assert "Immediate exit" not in pipeline.stderr(0), "ffmpeg must get a single signal"
    assert not path.exists(), "Ctrl+C must not leave the arena file behind"


def test_a_camera_like_stream_scaled_and_resampled(
    tmp_path: Path, shm_name: str
) -> None:
    # A webcam pipeline (vpipe-source --device ... | vpipe-sink), with a
    # stream generated by ffmpeg in place of the camera: 640x480 at 30 fps, paced
    # like a capture, and stopped with Ctrl+C
    camera = ["--lavfi", "testsrc2=size=640x480:rate=30", "--realtime"]
    options = ["--width", "1280", "--height", "720", "--fps", "15"]
    src = source(shm_name, *camera, *options, "--leaky", "upstream", "--pool-size", "4")
    pipeline = Pipeline.start(tmp_path, [src], [[SINK]])
    lines = pipeline.lines()
    received = [next(lines) for _ in range(30)]

    pipeline.signal_group(signal.SIGINT)
    for _ in lines:  # drain stdout until EOF
        pass
    codes = pipeline.wait(timeout=20)

    # vpipe-sink dies of the SIGINT, like in a shell: the source must still clean up
    assert codes[0] == 0, pipeline.stderr(0)
    assert [line["frame_id"] for line in received] == list(range(30))
    assert all(line["memory"]["shape"] == [720, 1280, 3] for line in received)
    # ffmpeg may read the first half second at once: time the frames after it
    stamps = [line["timestamp_ns"] for line in received[15:]]
    interval = (stamps[-1] - stamps[0]) / (len(stamps) - 1) / 1e9
    assert 0.8 / 15 < interval < 1.25 / 15, f"{1 / interval:.1f} fps instead of 15"
    assert not shm_path(shm_name).exists()


def test_detections_flow_from_source_to_sink(tmp_path: Path, shm_name: str) -> None:
    # 64x48 frames into a 32x32 model: scale 0.5, 4-row gray bands
    model = tiny_detector_onnx(tmp_path / "tiny.onnx")
    src = source(shm_name, "--lavfi", GRAY_RAMP, "--frames", "30", "--pool-size", "4")
    detect = [DETECT, "--onnx", model, "--classes", "person,car"]
    lines, codes, pipeline = run_pipeline(tmp_path, [src], [detect, [SINK]])

    assert codes == [0, 0, 0], [pipeline.stderr(i) for i in range(3)]
    assert [line["frame_id"] for line in lines] == list(range(30))
    for line in lines:
        # Dark frames score the person under the threshold. The car's box is
        # (8, 8, 24, 24) in the model's input
        assert line["detections"] == [
            {"id": "det_0", "class": "car", "score": 0.4, "bbox": [16, 8, 48, 40]},
        ]
        assert line["memory"]["shape"] == [48, 64, 3]
    assert "32x32 input, 2 class names" in pipeline.stderr(1)
    assert not shm_path(shm_name).exists()


def test_vpipe_view_records_the_detections_drawn_on_the_frames(
    tmp_path: Path, shm_name: str
) -> None:
    model = tiny_detector_onnx(tmp_path / "tiny.onnx")
    video = tmp_path / "view.mkv"
    src = source(shm_name, "--lavfi", GRAY_RAMP, "--frames", "30", "--pool-size", "4")
    detect = [DETECT, "--onnx", model, "--classes", "car"]
    # Lossless, to compare pixels
    view = [VIEW, "--out", str(video), "--", "-c:v", "ffv1"]
    lines, codes, pipeline = run_pipeline(tmp_path, [src], [detect, view, [SINK]])

    assert codes == [0, 0, 0, 0], [pipeline.stderr(i) for i in range(4)]
    assert [line["frame_id"] for line in lines] == list(range(30))
    assert all(line["detections"][0]["class"] == "car" for line in lines)
    assert not shm_path(shm_name).exists()

    decoded = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video)]
        + ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        check=True,
        capture_output=True,
    ).stdout
    frames = np.frombuffer(decoded, dtype=np.uint8).reshape(-1, 48, 64, 3)
    # A recording keeps every frame
    assert len(frames) == 30
    # The car's box covers pixels 16..47 x 8..39, with a 1-pixel outline
    box_color = frames[0, 39, 30]
    for n, frame in enumerate(frames):
        assert (frame[39, 16:48] == box_color).all(), f"bottom edge of frame {n}"
        assert (frame[20:39, 16] == box_color).all(), f"left edge of frame {n}"
        # Inside and outside the box, the frame's own pixels: gray level n
        assert (frame[20:39, 17:47] == n).all(), f"inside of frame {n}"
        assert (frame[40:, :] == n).all(), f"below frame {n}"
    assert not (box_color == frames[0, 45, 0]).all()


def _tracked(
    tmp_path: Path, sources: Sequence[list[str]]
) -> tuple[list[dict[str, Any]], list[int], Pipeline]:
    """Lines of the sources through vpipe-detect, vpipe-track and vpipe-sink.

    The tiny model's car always scores 0.4: confident for these thresholds, so it
    starts a track on the first frame. Its persons score at most 0.2, under
    --track-thresh: they never start one."""
    model = tiny_detector_onnx(tmp_path / "tiny.onnx")
    detect = [DETECT, "--onnx", model, "--conf", "0.1"]
    track = [TRACK, "--track-thresh", "0.3", "--new-track-thresh", "0.35"]
    return run_pipeline(tmp_path, sources, [detect, track, [SINK]])


def test_tracks_flow_from_source_to_sink(tmp_path: Path, shm_name: str) -> None:
    src = source(shm_name, "--lavfi", GRAY_RAMP, "--frames", "30", "--pool-size", "4")
    lines, codes, pipeline = _tracked(tmp_path, [src])

    assert codes == [0, 0, 0, 0], [pipeline.stderr(i) for i in range(4)]
    assert [line["frame_id"] for line in lines] == list(range(30))
    for line in lines:
        person, car, small_person = line["detections"]
        # The same id on every frame, and the detector's fields kept
        assert car == {
            "id": "det_1",
            "class": "car",
            "score": 0.4,
            "bbox": [16, 8, 48, 40],
            "track_id": 1,
        }
        # On the car's box but doubtful, and under --low-thresh: no track
        assert person["class"] == small_person["class"] == "person"
        assert "track_id" not in person and "track_id" not in small_person
    assert not shm_path(shm_name).exists()


def test_each_source_gets_its_own_tracks(tmp_path: Path, shm_name: str) -> None:
    second = shm_name + "_cam2"
    try:
        sources = [
            source(
                shm_name, "--lavfi", GRAY_RAMP, "--frames", "20", "--pool-size", "3"
            ),
            source(second, "--lavfi", GRAY_RAMP, "--frames", "20", "--pool-size", "3"),
        ]
        lines, codes, pipeline = _tracked(tmp_path, sources)

        assert codes == [0, 0, 0, 0, 0], [pipeline.stderr(i) for i in range(5)]
        ids: dict[str, set[int]] = {}
        for line in lines:
            (car,) = [d for d in line["detections"] if d["class"] == "car"]
            ids.setdefault(line["memory"]["shm_name"], set()).add(car["track_id"])
        # The same box in both cameras: two objects, one id each, on every frame
        assert set(ids) == {shm_name, second}
        assert sorted(next(iter(s)) for s in ids.values()) == [1, 2]
        assert all(len(s) == 1 for s in ids.values())
        assert len(lines) == 40
        assert not shm_path(second).exists()
    finally:
        shm_path(second).unlink(missing_ok=True)
