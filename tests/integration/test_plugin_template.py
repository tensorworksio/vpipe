"""A plugin written outside the repository, from examples/plugin-template.

Does what a plugin author does: copies the template into a project of its own,
runs its tests, installs it with `uv tool install`, and runs its command in a
pipeline. vpipe comes from this checkout (a path source) instead of Git.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from test_pipelines import GRAY_RAMP, SINK, run_pipeline, source

from vpipe import shm_path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "examples" / "plugin-template"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed"),
    pytest.mark.skipif(
        shutil.which("ffmpeg") is None, reason="ffmpeg is not installed"
    ),
    pytest.mark.skipif(
        not Path(SINK).exists(),
        reason="binaries not built: run `uv run invoke integration`",
    ),
]


def _uv(env: dict[str, str], *args: str) -> None:
    result = subprocess.run(
        ["uv", *args], env=env, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_plugin_from_the_template_runs_in_a_pipeline(
    tmp_path: Path, shm_name: str
) -> None:
    project = tmp_path / "vpipe-plugin-brightness"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns(".venv"))
    pyproject = project / "pyproject.toml"
    sources = pyproject.read_text().split("[tool.uv.sources]")[0]
    pyproject.write_text(f'{sources}[tool.uv.sources]\nvpipe = {{ path = "{ROOT}" }}\n')

    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    env |= {
        "UV_TOOL_DIR": str(tmp_path / "tools"),
        "UV_TOOL_BIN_DIR": str(tmp_path / "bin"),
    }
    # uv caches the build of a path source until its pyproject.toml changes:
    # rebuild it, this checkout may have changed since
    _uv(env, "sync", "--directory", str(project), "--reinstall-package", "vpipe")
    _uv(env, "run", "--directory", str(project), "pytest", "-q")
    _uv(env, "tool", "install", "--reinstall-package", "vpipe", str(project))

    src = source(shm_name, "--lavfi", GRAY_RAMP, "--frames", "20", "--pool-size", "4")
    plugin = [str(tmp_path / "bin" / "vpipe-brightness"), "--min", "5"]
    lines, codes, pipeline = run_pipeline(tmp_path, [src], [plugin, [SINK]])

    assert codes == [0, 0, 0], [pipeline.stderr(i) for i in range(3)]
    # Frames 0 to 4 are darker than 5: the plugin drops them and frees their slot
    assert [line["frame_id"] for line in lines] == list(range(5, 20))
    assert [line["brightness"] for line in lines] == [float(n) for n in range(5, 20)]
    assert not shm_path(shm_name).exists()
