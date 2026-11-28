"""The metadata of the packages published from this repository: vpipe on PyPI, its
plugins, and the crates (which aren't published)."""

import io
import tarfile
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import pytest

from tasks import package

ROOT = Path(__file__).resolve().parents[2]
REPO = "https://github.com/tensorworksio/vpipe"
# Every Python project: vpipe, then each plugin
PROJECTS = [ROOT, *sorted(p.parent for p in ROOT.glob("plugins/*/pyproject.toml"))]


def _toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text())


def test_every_plugin_is_a_project() -> None:
    names = [p.name for p in PROJECTS[1:]]
    assert names == [
        "vpipe-classify",
        "vpipe-detect",
        "vpipe-ocr",
        "vpipe-reid",
        "vpipe-track",
    ]


@pytest.mark.parametrize("project", PROJECTS, ids=lambda p: p.name)
def test_each_package_ships_the_mit_license(project: Path) -> None:
    meta = _toml(project / "pyproject.toml")["project"]
    assert meta["license"] == "MIT"
    assert meta["license-files"] == ["LICENSE"]
    # A project can only ship files from its own folder: each plugin has a copy
    assert (project / "LICENSE").read_text() == (ROOT / "LICENSE").read_text()


@pytest.mark.parametrize("project", PROJECTS, ids=lambda p: p.name)
def test_each_package_has_its_page_on_pypi(project: Path) -> None:
    meta = _toml(project / "pyproject.toml")["project"]
    assert (project / meta["readme"]).is_file()
    assert meta["authors"] == [{"name": "TensorWorks"}]
    assert all(url.startswith(REPO) for url in meta["urls"].values())
    # The Python versions it claims are the ones it accepts
    assert meta["requires-python"] == ">=3.12"
    versions = [
        c.rsplit(" :: ", 1)[1]
        for c in meta["classifiers"]
        if c.startswith("Programming Language :: Python :: 3.")
    ]
    assert versions == ["3.12", "3.13", "3.14"]
    # PEP 639: the license is an expression, never a classifier as well
    assert not any(c.startswith("License ::") for c in meta["classifiers"])


def test_the_crates_are_mit_and_never_published() -> None:
    workspace = _toml(ROOT / "Cargo.toml")["workspace"]["package"]
    assert (workspace["license"], workspace["repository"]) == ("MIT", REPO)
    assert workspace["publish"] is False
    for member in _toml(ROOT / "Cargo.toml")["workspace"]["members"]:
        package = _toml(ROOT / member / "Cargo.toml")["package"]
        assert package["description"]
        for key in ("license", "repository", "publish"):
            assert package[key] == {"workspace": True}, (member, key)


def _wheel(path: Path, names: list[str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            archive.writestr(name, "")
    return path


def _sdist(path: Path, names: list[str]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name in names:
            archive.addfile(tarfile.TarInfo(name), io.BytesIO(b""))
    return path


TRACKED = {
    "python/vpipe/__init__.py",
    "python/vpipe/py.typed",
    "plugins/vpipe-track/src/vpipe_track/__init__.py",
    "plugins/vpipe-track/README.md",
    "Cargo.toml",
}


def test_a_wheel_holds_its_tracked_files_its_module_and_its_license(
    tmp_path: Path,
) -> None:
    clean = [
        "vpipe/__init__.py",
        "vpipe/py.typed",
        "vpipe/_core.abi3.so",
        "vpipe-0.1.0.dist-info/METADATA",
        "vpipe-0.1.0.dist-info/licenses/LICENSE",
    ]
    wheel = _wheel(tmp_path / "vpipe-0.1.0-cp312-abi3-linux_x86_64.whl", clean)
    assert package.archive_errors(wheel, TRACKED) == []

    # What a local tree holds besides: caches, a module built for one Python
    stray = ["vpipe/__pycache__/plugin.cpython-314.pyc", "vpipe/plugins/x.py"]
    wheel = _wheel(wheel, [*clean[:3], *stray, "vpipe-0.1.0.dist-info/METADATA"])
    assert package.archive_errors(wheel, TRACKED) == [
        f"{wheel.name}: {stray[0]} isn't a tracked file",
        f"{wheel.name}: {stray[1]} isn't a tracked file",
        f"{wheel.name}: no LICENSE",
    ]


def test_a_plugin_s_wheel_and_sdist_hold_its_tracked_files(tmp_path: Path) -> None:
    wheel = _wheel(
        tmp_path / "vpipe_track-0.1.0-py3-none-any.whl",
        [
            "vpipe_track/",
            "vpipe_track/__init__.py",
            "vpipe_track/calibration.json",
            "vpipe_track-0.1.0.dist-info/licenses/LICENSE",
        ],
    )
    assert package.archive_errors(wheel, TRACKED) == [
        f"{wheel.name}: vpipe_track/calibration.json isn't a tracked file"
    ]

    sdist = _sdist(
        tmp_path / "vpipe_track-0.1.0.tar.gz",
        [
            "vpipe_track-0.1.0/PKG-INFO",
            "vpipe_track-0.1.0/README.md",
            "vpipe_track-0.1.0/.env",
        ],
    )
    assert package.archive_errors(sdist, TRACKED) == [
        "vpipe_track-0.1.0.tar.gz: .env isn't a tracked file"
    ]
    sdist = _sdist(tmp_path / "vpipe-0.1.0.tar.gz", ["vpipe-0.1.0/Cargo.toml"])
    assert package.archive_errors(sdist, TRACKED) == []


def test_pypi_readmes_point_at_github_at_the_tag() -> None:
    text = (
        "[the CLI](./crates/vpipe-cli/README.md#vpipe-sink), [a folder](examples), "
        "![demo](./examples/car-counting/demo.gif), [ok](https://example.com), "
        '[here](#install), <img src="docs/logo.png">'
    )
    blob = f"https://github.com/{package.REPO}/blob/v0.1.0"
    assert package.absolute_links(text, "README.md", "v0.1.0", package.ROOT) == (
        f"[the CLI]({blob}/crates/vpipe-cli/README.md#vpipe-sink), "
        f"[a folder](https://github.com/{package.REPO}/tree/v0.1.0/examples), "
        f"![demo](https://raw.githubusercontent.com/{package.REPO}/v0.1.0/"
        "examples/car-counting/demo.gif), [ok](https://example.com), "
        f'[here](#install), <img src="https://raw.githubusercontent.com/'
        f'{package.REPO}/v0.1.0/docs/logo.png">'
    )
    # From a plugin's README, relative to its folder
    plugin = package.absolute_links(
        "[the guide](../README.md#run-a-model)",
        "plugins/vpipe-detect/README.md",
        "v0.1.0",
        package.ROOT,
    )
    assert plugin == f"[the guide]({blob}/plugins/README.md#run-a-model)"
    with pytest.raises(ValueError, match="outside the repository"):
        package.absolute_links("[x](../../x)", "plugins/README.md", "v0", package.ROOT)


def test_every_pypi_readme_has_only_absolute_links_once_rewritten() -> None:
    for readme in package.pypi_readmes(ROOT):
        name = str(readme.relative_to(ROOT))
        text = package.absolute_links(readme.read_text(), name, "v0.1.0", ROOT)
        for match in package._LINK.finditer(text):
            target = match.group(2) or match.group(5)
            assert target.startswith(("https://", "#", "mailto:")), (name, target)
