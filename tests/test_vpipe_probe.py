"""vpipe-probe: where frames wait in a pipeline."""

import json
import re
from pathlib import Path

from vpipe import shm_path

from conftest import PROBE, SINK, TESTSRC, probe_summary, run_pipeline, source


def test_probe_json_emits_structured_events(tmp_path: Path, shm_name: str) -> None:
    src = source(shm_name, "--lavfi", TESTSRC, "--realtime", "--frames", "40")
    lines, codes, pipeline = run_pipeline(
        tmp_path,
        [src],
        [[PROBE, "--name", "src", "--interval", "0.1", "--json"], [SINK]],
    )
    assert codes == [0, 0, 0], [pipeline.stderr(i) for i in range(3)]
    assert len(lines) == 40

    events = [json.loads(line) for line in pipeline.stderr(1).splitlines() if line.strip()]
    kinds = [event["event"] for event in events]
    assert kinds[0] == "first_line"
    assert events[0]["probe"] == "src"
    assert events[0]["shm_name"] == shm_name
    assert "report" in kinds
    assert kinds[-1] == "summary"
    assert events[-1]["reason"] == "eof"
    assert events[-1]["lines"] == 40
    assert events[-1]["dropped"] == 0
    assert not shm_path(shm_name).exists()


def test_probes_show_where_frames_wait(tmp_path: Path, shm_name: str, plugin: list[str]) -> None:
    # A camera at 25 fps and a plugin that only manages 10 fps
    camera = ["--lavfi", TESTSRC, "--realtime", "--frames", "40"]
    src = source(shm_name, *camera, "--pool-size", "4", "--leaky", "upstream")
    probe = [PROBE, "--interval", "0.2", "--name"]
    lines, codes, pipeline = run_pipeline(
        tmp_path,
        [src],
        [probe + ["src"], plugin, probe + ["det"], [SINK]],
        env={"PLUGIN_DELAY": "0.1"},
    )

    assert codes == [0, 0, 0, 0, 0], [pipeline.stderr(i) for i in range(5)]
    # The lines went through both probes unchanged
    ids = [line["frame_id"] for line in lines]
    assert ids == sorted(set(ids))
    assert all("plugin" in line for line in lines)

    # Every line reached both, and the gaps are the frames the source dropped
    gaps = ids[-1] - ids[0] + 1 - len(ids)
    at_src = probe_summary(pipeline.stderr(1), "src")
    at_det = probe_summary(pipeline.stderr(3), "det")
    assert at_src.group(1, 2) == at_det.group(1, 2) == (str(len(ids)), str(gaps))
    assert int(at_src.group(2)) > 0
    # Frames wait in front of the slow plugin (up to 4 of them at 10 fps), not
    # between the source and the first vpipe-probe
    assert float(at_src.group(3)) < 50 < float(at_det.group(3))
    assert re.search(r"fps \| latency p50 .* \| pool \d/4$", pipeline.stderr(3), re.MULTILINE)
    assert not shm_path(shm_name).exists()
