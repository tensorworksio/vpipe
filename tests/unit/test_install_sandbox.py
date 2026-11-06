"""install.sh, run in a sandbox: PATH holds only stub commands and the few real
tools the script needs, so nothing is installed on the machine running the tests.

Stubs log their calls to calls.log. The script runs without a terminal
(start_new_session), so its prompts read "no" instead of waiting.
"""

import os
import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
INSTALL = ROOT / "install.sh"
TOOLS = [
    "vpipe-sink",
    "vpipe-source",
    "vpipe-stats",
    "vpipe-tee",
    "vpipe-top",
    "vpipe-view",
]

# Real tools the script uses, linked into the sandbox
REAL = ["bash", "env", "dirname", "basename", "head", "awk", "id", "mkdir"]
REAL += ["install", "rm", "tr", "cat", "chmod", "touch"]


@dataclass
class Sandbox:
    bin: Path
    home: Path
    target: Path
    log: Path

    def stub(self, name: str, body: str = "") -> None:
        """A command that logs its arguments, then runs `body`."""
        path = self.bin / name
        path.write_text(
            f'#!/bin/sh\necho "{name} $*" >> "{self.log}"\n{body}\n',
        )
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def remove(self, name: str) -> None:
        (self.bin / name).unlink()

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(self.bin / "bash"), str(INSTALL), *args],
            env={
                "PATH": str(self.bin),
                "HOME": str(self.home),
                "CARGO_TARGET_DIR": str(self.target),
            },
            capture_output=True,
            text=True,
            timeout=30,
            start_new_session=True,  # no terminal: prompts get "no"
        )


@pytest.fixture
def sandbox(tmp_path: Path) -> Sandbox:
    """A Linux machine with apt and every requirement installed."""
    box = Sandbox(
        tmp_path / "bin", tmp_path / "home", tmp_path / "target", tmp_path / "calls.log"
    )
    box.bin.mkdir()
    box.home.mkdir()
    for tool in REAL:
        real = shutil.which(tool)
        assert real, f"{tool} is needed to run these tests"
        (box.bin / tool).symlink_to(real)

    box.stub("uname", "echo Linux")
    box.stub("cc", "echo 'cc (Ubuntu 13.3.0) 13.3.0'")
    box.stub("rustc", "echo 'rustc 1.99.1 (58cf8f9c3 2026-10-13)'")
    box.stub("rustup")
    # A build writes the tools into CARGO_TARGET_DIR/release
    release = box.target / "release"
    box.stub(
        "cargo",
        f'mkdir -p "{release}"\n'
        + "".join(f'echo "#!/bin/sh" > "{release}/{t}"\n' for t in TOOLS),
    )
    box.stub("ffmpeg", "echo 'ffmpeg version 6.1.1 Copyright'")
    box.stub("ffprobe")
    box.stub("ffplay", "echo 'ffplay version 6.1.1 Copyright'")
    box.stub("uv", "echo 'uv 0.10.2'")
    box.stub("clang", "echo 'clang version 18.1.3'")
    box.stub("apt-get")
    box.stub("sudo", 'exec "$@"')
    return box


def test_help_lists_the_options_and_requirements(sandbox: Sandbox) -> None:
    result = sandbox.run("--help")

    assert result.returncode == 0
    for option in ["--prefix", "--plugins", "--dev", "--yes", "--no-deps", "--check"]:
        assert option in result.stdout
    assert "--uninstall" in result.stdout
    assert "Rust 1.95+" in result.stdout


def test_an_unknown_option_is_an_error(sandbox: Sandbox) -> None:
    result = sandbox.run("--frobnicate")

    assert result.returncode == 1
    assert "unknown option: --frobnicate" in result.stderr


def test_check_reports_installed_requirements(sandbox: Sandbox) -> None:
    result = sandbox.run("--check")

    assert result.returncode == 0, result.stderr
    assert "(linux, package manager: apt)" in result.stdout
    assert "[ok]       C compiler  cc (Ubuntu 13.3.0) 13.3.0" in result.stdout
    assert "[ok]       Rust        1.99.1" in result.stdout
    assert "[ok]       ffmpeg      6.1.1" in result.stdout
    # The dev requirements are only checked with --dev
    assert "uv" not in result.stdout
    # --check builds nothing
    assert not any(call.startswith("cargo") for call in sandbox.calls())


def test_check_reports_missing_and_outdated_requirements(sandbox: Sandbox) -> None:
    sandbox.remove("ffprobe")
    sandbox.stub("rustc", "echo 'rustc 1.94.0 (4a4ef493e 2026-03-02)'")
    result = sandbox.run("--check")

    assert result.returncode == 1
    assert (
        "[missing]  Rust        1.94.0, too old (needs 1.95+). "
        "Install: rustup update stable"
    ) in result.stdout
    assert (
        "[missing]  ffmpeg      decodes videos for vpipe-source. "
        "Install: sudo apt-get install ffmpeg"
    ) in result.stdout


def test_check_without_rustup_points_to_rustup(sandbox: Sandbox) -> None:
    for name in ["rustc", "cargo", "rustup"]:
        sandbox.remove(name)
    result = sandbox.run("--check")

    assert "Install: rustup, from https://rustup.rs" in result.stdout


def test_check_on_macos_uses_homebrew(sandbox: Sandbox) -> None:
    sandbox.stub("uname", "echo Darwin")
    sandbox.stub("brew")
    sandbox.stub("xcode-select", "exit 1")  # no command line tools
    sandbox.remove("ffmpeg")
    result = sandbox.run("--check", "--dev")

    assert "(macos, package manager: brew)" in result.stdout
    assert "Install: xcode-select --install" in result.stdout
    assert "Install: brew install ffmpeg" in result.stdout


def test_dev_checks_uv_and_treats_clang_as_optional(sandbox: Sandbox) -> None:
    sandbox.remove("clang")
    result = sandbox.run("--check", "--dev")

    assert result.returncode == 0
    assert "[ok]       uv          0.10.2" in result.stdout
    assert "[optional] clang" in result.stdout
    assert "Install: sudo apt-get install clang" in result.stdout


def test_install_builds_and_copies_the_tools(sandbox: Sandbox, tmp_path: Path) -> None:
    prefix = tmp_path / "prefix"
    result = sandbox.run("--prefix", str(prefix))

    assert result.returncode == 0, result.stderr
    assert "cargo build --release --locked --package vpipe-cli" in sandbox.calls()
    for tool in TOOLS:
        assert os.access(prefix / "bin" / tool, os.X_OK)
    assert (
        f"Installed vpipe-sink vpipe-source vpipe-stats vpipe-tee vpipe-top vpipe-view "
        f"into {prefix}/bin." in result.stdout
    )
    assert f'export PATH="{prefix}/bin:$PATH"' in result.stdout
    # Nothing was missing, so nothing was installed system-wide
    assert not any(call.startswith(("apt-get", "sudo")) for call in sandbox.calls())


def test_missing_packages_are_installed_with_yes(
    sandbox: Sandbox, tmp_path: Path
) -> None:
    sandbox.remove("ffmpeg")
    sandbox.remove("ffprobe")
    # apt-get "installs" ffmpeg into the sandbox
    sandbox.stub(
        "apt-get",
        f'[ "$1" = install ] && for t in ffmpeg ffprobe; do '
        f'printf "#!/bin/sh\\necho ffmpeg version 6.1.1\\n" > "{sandbox.bin}/$t"; '
        f'chmod +x "{sandbox.bin}/$t"; done; true',
    )
    result = sandbox.run("--yes", "--prefix", str(tmp_path / "prefix"))

    assert result.returncode == 0, result.stdout + result.stderr
    calls = sandbox.calls()
    assert calls.index("sudo apt-get update") < calls.index(
        "sudo apt-get install -y ffmpeg"
    )
    assert (tmp_path / "prefix" / "bin" / "vpipe-source").exists()


def test_a_declined_requirement_stops_the_install(
    sandbox: Sandbox, tmp_path: Path
) -> None:
    sandbox.remove("ffmpeg")
    result = sandbox.run("--prefix", str(tmp_path / "prefix"))

    assert result.returncode == 1
    assert (
        "ffmpeg is required: install it with: sudo apt-get install ffmpeg"
    ) in result.stderr
    assert not any(call.startswith(("apt-get", "cargo")) for call in sandbox.calls())


def test_no_deps_never_installs_anything(sandbox: Sandbox, tmp_path: Path) -> None:
    sandbox.remove("ffmpeg")
    result = sandbox.run("--no-deps", "--yes", "--prefix", str(tmp_path / "prefix"))

    assert result.returncode == 1
    assert "missing requirements (--no-deps)" in result.stderr
    assert not any(call.startswith(("apt-get", "cargo")) for call in sandbox.calls())


def test_a_distribution_rustc_is_not_replaced(sandbox: Sandbox, tmp_path: Path) -> None:
    sandbox.remove("rustup")
    sandbox.stub("rustc", "echo 'rustc 1.75.0 (82e1608df 2023-12-21)'")
    result = sandbox.run("--yes", "--prefix", str(tmp_path / "prefix"))

    assert result.returncode == 1
    assert "rustc 1.75.0 doesn't come from rustup: remove it" in result.stderr


def test_uninstall_removes_only_the_vpipe_tools(
    sandbox: Sandbox, tmp_path: Path
) -> None:
    bin_dir = tmp_path / "prefix" / "bin"
    bin_dir.mkdir(parents=True)
    for name in TOOLS + ["other-tool"]:
        (bin_dir / name).touch()
    result = sandbox.run("--uninstall", "--prefix", str(tmp_path / "prefix"))

    assert result.returncode == 0
    assert sorted(p.name for p in bin_dir.iterdir()) == ["other-tool"]
    assert f"Removed {len(TOOLS)} tool(s) from {bin_dir}." in result.stdout


def test_plugins_check_uv_and_treat_clang_as_optional(sandbox: Sandbox) -> None:
    sandbox.remove("clang")
    result = sandbox.run("--check", "--plugins")

    assert result.returncode == 0
    assert "[ok]       uv          0.10.2" in result.stdout
    assert "[optional] clang" in result.stdout


def test_plugins_are_installed_with_uv_next_to_the_tools(
    sandbox: Sandbox, tmp_path: Path
) -> None:
    sandbox.stub("uv", 'echo "UV_TOOL_BIN_DIR=$UV_TOOL_BIN_DIR" >> "$0.env"')
    prefix = tmp_path / "prefix"
    result = sandbox.run("--plugins", "--prefix", str(prefix))

    assert result.returncode == 0, result.stdout + result.stderr
    calls = sandbox.calls()
    # The tools first, then the plugins, rebuilt from this checkout
    install = f"uv tool install --force --reinstall-package vpipe {ROOT}"
    assert calls.index(install) > calls.index(
        "cargo build --release --locked --package vpipe-cli"
    )
    env = (sandbox.bin / "uv.env").read_text()
    assert f"UV_TOOL_BIN_DIR={prefix}/bin" in env
    assert f"Installed vpipe-detect vpipe-track into {prefix}/bin." in result.stdout


def test_without_plugins_uv_is_not_used(sandbox: Sandbox, tmp_path: Path) -> None:
    result = sandbox.run("--prefix", str(tmp_path / "prefix"))

    assert result.returncode == 0
    assert not any(call.startswith("uv") for call in sandbox.calls())


@pytest.mark.parametrize("installed", [True, False])
def test_uninstall_removes_the_plugins_installed_with_uv(
    sandbox: Sandbox, tmp_path: Path, installed: bool
) -> None:
    listing = "vpipe v0.1.0\n- vpipe-detect" if installed else "other v1.0"
    sandbox.stub("uv", f'[ "$1 $2" = "tool list" ] && printf "{listing}\n"; true')
    result = sandbox.run("--uninstall", "--prefix", str(tmp_path / "prefix"))

    assert result.returncode == 0, result.stderr
    assert ("uv tool uninstall vpipe" in sandbox.calls()) == installed
