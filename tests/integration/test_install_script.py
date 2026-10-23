"""install.sh for real: builds the tools and installs them into a temporary prefix.

The requirements must already be installed (--no-deps), so it is skipped without
ffmpeg, like the pipeline tests.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        shutil.which("ffmpeg") is None, reason="ffmpeg is not installed"
    ),
]


def _install(
    *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(ROOT / "install.sh"), "--no-deps", *args],
        env={**os.environ, **(env or {})},
        capture_output=True,
        text=True,
        timeout=600,
        start_new_session=True,
    )


def test_install_then_uninstall(tmp_path: Path) -> None:
    result = _install("--prefix", str(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr

    sink = tmp_path / "bin" / "vpipe-sink"
    source = tmp_path / "bin" / "vpipe-source"
    # The installed tools run: a line without memory goes through the sink as is
    line = '{"frame_id": 1}\n'
    out = subprocess.run(
        [str(sink)], input=line, capture_output=True, text=True, check=True
    )
    assert out.stdout == line
    help_text = subprocess.run(
        [str(source), "--help"], capture_output=True, text=True, check=True
    ).stdout
    assert "--on-full" in help_text

    result = _install("--uninstall", "--prefix", str(tmp_path))
    assert result.returncode == 0
    assert not sink.exists() and not source.exists()


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_install_then_uninstall_the_plugins(tmp_path: Path) -> None:
    # uv's tool environments go to tmp_path, not to the user's
    env = {"UV_TOOL_DIR": str(tmp_path / "tools")}
    result = _install("--plugins", "--prefix", str(tmp_path), env=env)
    assert result.returncode == 0, result.stdout + result.stderr

    detect = tmp_path / "bin" / "vpipe-detect"
    help_text = subprocess.run(
        [str(detect), "--help"], capture_output=True, text=True, check=True
    ).stdout
    assert "--onnx" in help_text
    # It runs from its own environment, not from the repository's .venv
    assert (tmp_path / "tools" / "vpipe").is_dir()

    result = _install("--uninstall", "--prefix", str(tmp_path), env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not detect.exists() and not (tmp_path / "tools" / "vpipe").exists()
