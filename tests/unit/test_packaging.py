"""The metadata of the packages published from this repository: vpipe on PyPI, its
plugins, and the crates (which aren't published)."""

import tomllib
from pathlib import Path
from typing import Any

import pytest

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
