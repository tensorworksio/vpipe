"""Release tasks: one version for the whole repository (see AGENTS.md §7).

vpipe, its plugins and the crates share one version. `bump` writes it everywhere,
and `release-check` fails when the files disagree, or when CHANGELOG.md has no
section for it with the protocol and layout of the code.
"""

import re
from pathlib import Path

from invoke.context import Context
from invoke.tasks import task

ROOT = Path(__file__).resolve().parent.parent

# A release (0.2.0) or a pre-release (0.2.0a1, 0.2.0b1, 0.2.0rc1), as Python writes it
_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?")
# How Cargo writes the pre-releases (semver)
_CARGO_PRE = {"a": "alpha", "b": "beta", "rc": "rc"}
# The vpipe requirement of a plugin, bounded or not (never vpipe-detect, ...)
_REQUIREMENT = re.compile(r'"vpipe(?:\s*[<>=!~][^"]*)?"')
CRATES = ("libvpipe-shm", "vpipe-cli", "vpipe-py")


class ReleaseError(Exception):
    """A version that can't be written, or files that disagree."""


def _parse(version: str) -> re.Match[str]:
    match = _VERSION.fullmatch(version)
    if match is None:
        raise ReleaseError(
            f"{version!r} is not a version like 0.2.0, or 0.2.0rc1 for a pre-release"
        )
    return match


def cargo_version(version: str) -> str:
    """The version as Cargo writes it: 0.2.0rc1 is 0.2.0-rc.1."""
    major, minor, patch, pre, number = _parse(version).groups()
    base = f"{major}.{minor}.{patch}"
    return base if pre is None else f"{base}-{_CARGO_PRE[pre]}.{number}"


def requirement(version: str) -> str:
    """What a plugin of this release requires of vpipe: this release or a later one,
    up to the next one that may break it (the next minor while on 0.x)."""
    major, minor = (int(n) for n in _parse(version).groups()[:2])
    upper = f"{major}.{minor + 1}" if major == 0 else f"{major + 1}"
    return f"vpipe>={version},<{upper}"


def plugin_projects(root: Path) -> list[Path]:
    return sorted(root.glob("plugins/*/pyproject.toml"))


def _section(text: str, header: str) -> tuple[int, int]:
    """Start and end of a TOML table's body."""
    match = re.search(rf"^{re.escape(header)}\n", text, re.MULTILINE)
    if match is None:
        raise ReleaseError(f"no {header} table")
    end = text.find("\n[", match.end())
    return match.end(), len(text) if end == -1 else end


def _version_in(text: str, header: str) -> str:
    start, end = _section(text, header)
    match = re.search(r'^version = "([^"]*)"$', text[start:end], re.MULTILINE)
    if match is None:
        raise ReleaseError(f"no version in {header}")
    return match.group(1)


def _set_version_in(text: str, header: str, version: str) -> str:
    start, end = _section(text, header)
    body = re.sub(
        r'^version = "[^"]*"$',
        f'version = "{version}"',
        text[start:end],
        count=1,
        flags=re.MULTILINE,
    )
    return text[:start] + body + text[end:]


def _locked(text: str, name: str) -> str | None:
    """The version of a package in Cargo.lock or uv.lock."""
    match = re.search(
        rf'^name = "{re.escape(name)}"\nversion = "([^"]*)"$', text, re.MULTILINE
    )
    return None if match is None else match.group(1)


def versions(root: Path) -> dict[str, str]:
    """Each file's version, by path from `root`."""
    found = {
        "Cargo.toml": _version_in(
            (root / "Cargo.toml").read_text(), "[workspace.package]"
        ),
        "pyproject.toml": _version_in(
            (root / "pyproject.toml").read_text(), "[project]"
        ),
    }
    for project in plugin_projects(root):
        found[str(project.relative_to(root))] = _version_in(
            project.read_text(), "[project]"
        )
    return found


def _set_requirement(text: str, version: str) -> str:
    """Sets the vpipe requirement in the dependencies of [project]."""
    start, end = _section(text, "[project]")
    deps = re.search(
        r"^dependencies = \[.*?\]$", text[start:end], re.MULTILINE | re.DOTALL
    )
    if deps is None:
        raise ReleaseError("no dependencies in [project]")
    body, count = _REQUIREMENT.subn(f'"{requirement(version)}"', deps.group(0))
    if count != 1:
        raise ReleaseError("no vpipe in the dependencies of [project]")
    return text[: start + deps.start()] + body + text[start + deps.end() :]


def set_version(root: Path, version: str) -> None:
    """Writes `version` in every project, and the matching vpipe requirement in each
    plugin. The lock files are left to Cargo and uv. Nothing is written unless every
    file can be."""
    cargo = cargo_version(version)
    texts: dict[Path, str] = {}
    path = root / "Cargo.toml"
    texts[path] = _set_version_in(path.read_text(), "[workspace.package]", cargo)
    path = root / "pyproject.toml"
    texts[path] = _set_version_in(path.read_text(), "[project]", version)
    for project in plugin_projects(root):
        try:
            text = _set_version_in(project.read_text(), "[project]", version)
            texts[project] = _set_requirement(text, version)
        except ReleaseError as error:
            raise ReleaseError(f"{project.relative_to(root)}: {error}") from None
    for path, text in texts.items():
        path.write_text(text)


def _protocol(root: Path) -> tuple[str, str]:
    """VPIPE_VERSION and LAYOUT_VERSION, from libvpipe-shm."""
    code = (root / "crates/libvpipe-shm/src/lib.rs").read_text()
    protocol = re.search(r'pub const VPIPE_VERSION: &str = "([^"]+)";', code)
    layout = re.search(r"pub const LAYOUT_VERSION: u32 = (\d+);", code)
    assert protocol and layout, "libvpipe-shm has no VPIPE_VERSION or LAYOUT_VERSION"
    return protocol.group(1), layout.group(1)


def release_errors(root: Path, tag: str | None = None) -> list[str]:
    """What stops a release of the files of `root`: nothing when the list is empty."""
    found = versions(root)
    version = found["pyproject.toml"]
    try:
        cargo = cargo_version(version)
    except ReleaseError as error:
        return [f"pyproject.toml: {error}"]
    errors = []
    for path, other in found.items():
        expected = cargo if path == "Cargo.toml" else version
        if other != expected:
            errors.append(f"{path}: version {other}, expected {expected}")
    for project in plugin_projects(root):
        text = project.read_text()
        try:
            expected_text = _set_requirement(text, version)
        except ReleaseError as error:
            errors.append(f"{project.relative_to(root)}: {error}")
            continue
        if expected_text != text:
            errors.append(
                f"{project.relative_to(root)}: doesn't require {requirement(version)}"
            )

    cargo_lock = (root / "Cargo.lock").read_text()
    for crate in CRATES:
        if _locked(cargo_lock, crate) != cargo:
            errors.append(f"Cargo.lock: {crate} isn't {cargo}: run cargo update")
    uv_lock = (root / "uv.lock").read_text()
    for name in ["vpipe", *(p.parent.name for p in plugin_projects(root))]:
        if _locked(uv_lock, name) != version:
            errors.append(f"uv.lock: {name} isn't {version}: run uv lock")

    changelog = root / "CHANGELOG.md"
    text = changelog.read_text() if changelog.exists() else ""
    section = re.search(
        rf"^## \[{re.escape(version)}\] - \d{{4}}-\d{{2}}-\d{{2}}\n+(.*)$",
        text,
        re.MULTILINE,
    )
    protocol, layout = _protocol(root)
    if section is None:
        errors.append(f"CHANGELOG.md: no section '## [{version}] - YYYY-MM-DD'")
    elif section.group(1) != f"Protocol {protocol} · Layout {layout}":
        errors.append(
            f"CHANGELOG.md: the section of {version} must start with "
            f"'Protocol {protocol} · Layout {layout}', not {section.group(1)!r}"
        )
    if tag is not None and tag != f"v{version}":
        errors.append(f"tag {tag} isn't v{version}")
    return errors


@task(help={"version": "The new version: 0.2.0, or 0.2.0rc1 for a pre-release."})
def bump(c: Context, version: str) -> None:
    """Write VERSION in every project and lock file (see AGENTS.md §7)."""
    try:
        set_version(ROOT, version)
    except ReleaseError as error:
        raise SystemExit(f"bump: {error}")
    c.run("cargo update --workspace --quiet")
    c.run("uv lock --quiet")
    print(f"Now {version}: add its section to CHANGELOG.md, then run release-check")


@task(help={"tag": "The Git tag being released (vX.Y.Z): it must match the version."})
def release_check(c: Context, tag: str | None = None) -> None:
    """Fail unless every file has the same version and CHANGELOG.md a section for it."""
    errors = release_errors(ROOT, tag)
    for error in errors:
        print(f"release-check: {error}")
    if errors:
        raise SystemExit(1)
    print(f"release-check: {versions(ROOT)['pyproject.toml']} is ready")
