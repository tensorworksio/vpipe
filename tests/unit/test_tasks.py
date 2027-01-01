import re
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from invoke.context import Context
from invoke.runners import Result

import tasks
from tasks import dev, release
from vpipe import VPIPE_VERSION


def test_tasks_do_not_forward_stdin() -> None:
    # invoke crashes on Python 3.14 when it forwards a key press (see tasks/__init__.py)
    assert tasks.ns.configuration()["run"]["in_stream"] is False


@pytest.mark.parametrize("integration", [True, False])
def test_check_skips_the_integration_tests_when_told_to(
    monkeypatch: pytest.MonkeyPatch, integration: bool
) -> None:
    commands: list[str] = []

    class Recording(Context):
        def run(self, command: str, **kwargs: Any) -> Result:
            commands.append(command)
            return Result()

    # The real build would replace vpipe._core, which the tests are running
    monkeypatch.setattr(dev, "build", lambda c: None)
    dev.check(Recording(), integration=integration)
    assert "ty check" in commands
    assert 'pytest -m "not integration"' in commands
    assert ("pytest -m integration -v" in commands) is integration


def test_golden_writes_what_each_tool_and_plugin_describes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[str] = []

    class Recording(Context):
        def run(self, command: str, **kwargs: Any) -> Result:
            commands.append(command)
            # Not the models folder of this machine, which a plugin's help names
            assert kwargs["env"] == {"VPIPE_MODELS": "/models"}
            # A tool prints its description on one line, with its keys in the contract's order
            name = Path(command.split()[0]).name
            return Result(stdout=f'{{"interface":1,"name":"{name}","summary":"café","options":[]}}\n')

    monkeypatch.setattr(dev, "GOLDEN", tmp_path)
    dev.golden(Recording())

    names = ["probe", "sink", "source", "tap", "tee", "top", "view"]
    tools = [f"vpipe-{name}" for name in names]
    plugins = ["vpipe-classify", "vpipe-detect", "vpipe-ocr", "vpipe-reid", "vpipe-track"]
    assert commands == [
        *(f"{dev.ROOT / 'target/release' / tool} --describe" for tool in tools),
        *(f"{Path(sys.executable).parent / plugin} --describe" for plugin in plugins),
    ]
    written = sorted(path.name for path in (tmp_path / "describe").iterdir())
    assert written == sorted(f"{command}.json" for command in tools + plugins)
    # Indented, to review its changes line by line, with the keys as the tool wrote them
    assert (tmp_path / "describe/vpipe-sink.json").read_text(encoding="utf-8") == (
        '{\n  "interface": 1,\n  "name": "vpipe-sink",\n  "summary": "café",\n  "options": []\n}\n'
    )


# The files that hold the version, copied into tmp_path by the `repo` fixture
VERSION_FILES = [
    "Cargo.toml",
    "Cargo.lock",
    "pyproject.toml",
    "uv.lock",
    "crates/libvpipe-shm/src/lib.rs",
    *(str(p.relative_to(release.ROOT)) for p in release.plugin_projects(release.ROOT)),
]
CHANGELOG = """# Changelog

## [Unreleased]

## [{version}] - 2026-11-28

Protocol {protocol} · Layout {layout}

### Added
- Everything.
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    for name in VERSION_FILES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(release.ROOT / name, tmp_path / name)
    return tmp_path


def _changelog(root: Path, version: str, protocol: str = VPIPE_VERSION) -> None:
    (root / "CHANGELOG.md").write_text(CHANGELOG.format(version=version, protocol=protocol, layout=1))


def _lock(root: Path, version: str) -> None:
    """What cargo update and uv lock would write."""
    for name, written in (
        ("Cargo.lock", release.cargo_version(version)),
        ("uv.lock", version),
    ):
        text = (root / name).read_text()
        text = re.sub(
            r'^(name = "(?:vpipe|libvpipe-shm)[^"]*"\nversion = ")[^"]*"',
            rf'\g<1>{written}"',
            text,
            flags=re.MULTILINE,
        )
        (root / name).write_text(text)


def test_this_repository_has_one_version() -> None:
    versions = set(release.versions(release.ROOT).values())
    assert len(versions) == 1
    # Only the changelog may be missing, before a release
    errors = release.release_errors(release.ROOT)
    assert all(error.startswith("CHANGELOG.md: ") for error in errors), errors


@pytest.mark.parametrize(
    ("version", "cargo", "required"),
    [
        ("0.2.0", "0.2.0", "vpipe>=0.2.0,<0.3"),
        ("0.2.1", "0.2.1", "vpipe>=0.2.1,<0.3"),
        ("0.3.0rc1", "0.3.0-rc.1", "vpipe>=0.3.0rc1,<0.4"),
        ("0.3.0b2", "0.3.0-beta.2", "vpipe>=0.3.0b2,<0.4"),
        ("1.0.0", "1.0.0", "vpipe>=1.0.0,<2"),
    ],
)
def test_versions_as_cargo_and_the_plugins_write_them(version: str, cargo: str, required: str) -> None:
    assert release.cargo_version(version) == cargo
    assert release.requirement(version) == required


@pytest.mark.parametrize("version", ["0.2", "v0.2.0", "0.2.0-rc.1", "0.2.0.post1"])
def test_bump_refuses_what_isn_t_a_version(repo: Path, version: str) -> None:
    before = {name: (repo / name).read_text() for name in VERSION_FILES}
    with pytest.raises(release.ReleaseError, match="is not a version like 0.2.0"):
        release.set_version(repo, version)
    assert {name: (repo / name).read_text() for name in VERSION_FILES} == before


def test_bump_writes_the_version_everywhere(repo: Path) -> None:
    release.set_version(repo, "0.3.0rc1")

    versions = release.versions(repo)
    assert versions.pop("Cargo.toml") == "0.3.0-rc.1"
    assert set(versions.values()) == {"0.3.0rc1"}
    for project in release.plugin_projects(repo):
        text = project.read_text()
        assert text.count('"vpipe>=0.3.0rc1,<0.4"') == 1
        # Never the keywords, nor the package's own name
        assert 'keywords = ["vpipe",' in text
    # The other dependencies are left alone
    track = (repo / "plugins/vpipe-track/pyproject.toml").read_text()
    assert '"scipy>=1.11"' in track


def test_bump_writes_nothing_when_a_plugin_has_no_vpipe_dependency(repo: Path) -> None:
    ocr = repo / "plugins/vpipe-ocr/pyproject.toml"
    ocr.write_text(re.sub(r'"vpipe>=[^"]*"', '"numpy"', ocr.read_text(), count=1))
    before = (repo / "Cargo.toml").read_text()

    with pytest.raises(release.ReleaseError, match="vpipe-ocr/pyproject.toml: no vpipe"):
        release.set_version(repo, "0.2.0")
    assert (repo / "Cargo.toml").read_text() == before


def test_a_bumped_and_locked_version_with_its_changelog_is_ready(repo: Path) -> None:
    release.set_version(repo, "0.2.0")
    _lock(repo, "0.2.0")
    _changelog(repo, "0.2.0")

    assert release.release_errors(repo) == []
    assert release.release_errors(repo, tag="v0.2.0") == []
    assert release.release_errors(repo, tag="v0.1.9") == ["tag v0.1.9 isn't v0.2.0"]


def test_release_check_finds_every_disagreement(repo: Path) -> None:
    release.set_version(repo, "0.2.0")
    _changelog(repo, "0.2.0", protocol="9.9")
    detect = repo / "plugins/vpipe-detect/pyproject.toml"
    detect.write_text(detect.read_text().replace('version = "0.2.0"', 'version = "0.1.0"'))
    track = repo / "plugins/vpipe-track/pyproject.toml"
    track.write_text(track.read_text().replace("vpipe>=0.2.0,<0.3", "vpipe>=0.1.0,<0.2"))

    errors = release.release_errors(repo)
    assert "plugins/vpipe-detect/pyproject.toml: version 0.1.0, expected 0.2.0" in errors
    assert "plugins/vpipe-track/pyproject.toml: doesn't require vpipe>=0.2.0,<0.3" in errors
    # Not locked yet
    assert "Cargo.lock: vpipe-cli isn't 0.2.0: run cargo update" in errors
    assert "uv.lock: vpipe-ocr isn't 0.2.0: run uv lock" in errors
    # The changelog must name the protocol of the code
    assert (
        f"CHANGELOG.md: the section of 0.2.0 must start with 'Protocol {VPIPE_VERSION}"
        " · Layout 1', not 'Protocol 9.9 · Layout 1'" in errors
    )


def test_release_check_wants_a_dated_section(repo: Path) -> None:
    release.set_version(repo, "0.2.0")
    _lock(repo, "0.2.0")
    (repo / "CHANGELOG.md").write_text("# Changelog\n\n## [0.2.0]\n\nProtocol 1.1\n")

    assert release.release_errors(repo) == ["CHANGELOG.md: no section '## [0.2.0] - YYYY-MM-DD'"]
