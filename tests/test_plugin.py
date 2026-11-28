"""A VPipePlugin between a source and a sink: pixels, several sources, older frames
skipped (leaky downstream), failures, and a slot released too early."""

import re
import sys
from pathlib import Path

from vpipe import shm_path

from conftest import (
    GRAY_RAMP,
    PROBE,
    SINK,
    TESTSRC,
    probe_summary,
    run_pipeline,
    source,
)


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


def _latency_behind_a_slow_plugin(
    tmp_path: Path, shm_name: str, plugin: list[str], leaky: str
) -> tuple[re.Match[str], re.Match[str], str]:
    """A camera at 25 fps, a plugin at 10 fps and a pool of 8 slots: the vpipe-probe
    summaries in front of and behind the plugin, and the plugin's stderr."""
    camera = ["--lavfi", TESTSRC, "--realtime", "--frames", "50"]
    src = source(shm_name, *camera, "--pool-size", "8", "--leaky", leaky)
    probe = [PROBE, "--interval", "0.2", "--name"]
    _, codes, pipeline = run_pipeline(
        tmp_path / leaky,
        [src],
        [probe + ["src"], plugin, probe + ["det"], [SINK]],
        env={"PLUGIN_DELAY": "0.1"},
    )
    assert codes == [0, 0, 0, 0, 0], [pipeline.stderr(i) for i in range(5)]
    assert not shm_path(shm_name).exists()
    return (
        probe_summary(pipeline.stderr(1), "src"),
        probe_summary(pipeline.stderr(3), "det"),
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
    # The plugin skipped the older frames itself: they reached the first
    # vpipe-probe, and count as dropped at the second one
    assert int(fresh.group(2)) > int(at_src.group(2))
    assert "frame(s) skipped for newer ones (leaky downstream)" in plugin_stderr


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


# Releases the slot of frame 5 too early, as a buggy stage would, then waits until
# the source has refilled it with another frame before it returns
EARLY_RELEASE = """
import time
from vpipe import VPipePlugin

class EarlyRelease(VPipePlugin):
    def process_frame(self, frame, meta):
        if meta["frame_id"] == 5:
            memory = meta["memory"]
            arena = self._arena(memory["shm_name"])
            arena.release_slot(memory["slot_id"])
            deadline = time.monotonic() + 10
            while arena.frame_meta(memory["slot_id"]).frame_id == 5:
                assert time.monotonic() < deadline, "the slot was never refilled"
                time.sleep(0.001)
        meta["plugin"] = {"mean": float(frame.mean())}
        return meta

EarlyRelease.main()
"""


def test_a_slot_released_too_early_is_caught_and_never_released_twice(
    tmp_path: Path, shm_name: str
) -> None:
    script = tmp_path / "early_release.py"
    script.write_text(EARLY_RELEASE)
    src = source(shm_name, "--lavfi", GRAY_RAMP, "--frames", "20", "--pool-size", "2")
    lines, codes, pipeline = run_pipeline(
        tmp_path, [src], [[sys.executable, str(script)], [SINK]]
    )

    # The plugin saw the refill once it had read the frame, and the sink refused the
    # line: releasing its slot would have taken the reference of the frame that
    # refilled it
    assert codes == [0, 1, 1], [pipeline.stderr(i) for i in range(3)]
    plugin_stderr, sink_stderr = pipeline.stderr(1), pipeline.stderr(2)
    # The refill is seen once it's done, or while the source writes the new pixels
    stale = re.compile(
        rf"Slot \d of {shm_name} (holds frame #\d+, not #5|is being refilled, "
        "it no longer holds frame #5)"
    )
    assert re.search(r"line 6: StaleFrameError: " + stale.pattern, plugin_stderr)
    assert "1 line(s) failed" in plugin_stderr
    assert re.search(r"vpipe-sink: line 6: " + stale.pattern, sink_stderr)
    assert "1 line(s) failed" in sink_stderr
    # Every other frame went through with its own pixels (frame N has a gray level
    # of N), and the references balanced: the source drained and removed its arena
    assert [line["frame_id"] for line in lines] == [i for i in range(20) if i != 5]
    assert all(line["plugin"]["mean"] == line["frame_id"] for line in lines)
    assert "Double free" not in sink_stderr
    assert "20 frame(s), 0 dropped" in pipeline.stderr(0)
    assert not shm_path(shm_name).exists()
