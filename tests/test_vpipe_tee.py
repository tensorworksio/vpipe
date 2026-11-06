"""vpipe-tee: branches that work on the same frames, each with its own sink."""

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from conftest import GRAY_RAMP, SINK, TEE, TESTSRC, Pipeline, run_pipeline, source

from vpipe import shm_path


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
