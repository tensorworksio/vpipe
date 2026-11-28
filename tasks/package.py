"""Packaging tasks: the wheels and sdists of PyPI, and their READMEs.

`wheels` builds every package into target/wheels, checks that each holds only
files tracked by Git (and vpipe's compiled module), then installs them all in a
new environment and runs each command. `pypi-readme` makes the READMEs' relative
links absolute, since PyPI can't follow them: the release job runs it in its own
checkout, never in yours.
"""

import posixpath
import re
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

from invoke.context import Context
from invoke.tasks import task

ROOT = Path(__file__).resolve().parent.parent
WHEELS = ROOT / "target/wheels"
REPO = "tensorworksio/vpipe"
# What PyPI shows as images: the raw file, not GitHub's page for it
IMAGES = (".gif", ".png", ".jpg", ".jpeg", ".svg", ".webp")

# A Markdown link or image target, or an HTML src or href
_LINK = re.compile(r"(\]\()([^)\s]+)(\))|((?:src|href)=\")([^\"]+)(\")")


def tracked_files(root: Path) -> set[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True
    ).stdout
    return set(out.splitlines())


def _project(package: str) -> tuple[str, str]:
    """Where the files of a distribution come from: its folder in the repository,
    and where its modules are within it."""
    if package == "vpipe":
        return "", "python/"
    name = package.replace("_", "-")
    return f"plugins/{name}/", f"plugins/{name}/src/"


def archive_errors(path: Path, tracked: set[str]) -> list[str]:
    """The files of a wheel or an sdist that aren't the package's own tracked
    files: a stray build output or cache would ship with it."""
    if path.suffix == ".whl":
        package = path.name.split("-", 1)[0]
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
        _, modules = _project(package)
        errors = []
        for name in names:
            # uv_build writes folders too
            if name.endswith("/") or (
                name.startswith(f"{package}-") and ".dist-info/" in name
            ):
                continue
            if package == "vpipe" and re.fullmatch(r"vpipe/_core\.[\w.-]+\.so", name):
                continue
            if modules + name not in tracked:
                errors.append(f"{path.name}: {name} isn't a tracked file")
        if not any(n.endswith(".dist-info/licenses/LICENSE") for n in names):
            errors.append(f"{path.name}: no LICENSE")
        return errors

    package, _ = path.name.removesuffix(".tar.gz").rsplit("-", 1)
    folder, _ = _project(package)
    with tarfile.open(path) as archive:
        members = [m for m in archive.getmembers() if m.isfile()]
    errors = []
    for member in members:
        _, _, name = member.name.partition("/")
        if name != "PKG-INFO" and folder + name not in tracked:
            errors.append(f"{path.name}: {name} isn't a tracked file")
    return errors


def absolute_links(text: str, readme: str, ref: str, root: Path) -> str:
    """The README `readme` (a path from the repository's root) with every relative
    link pointing at GitHub, at `ref`: images at their raw file, folders at their
    tree, files at their page. Absolute links and anchors are kept."""

    def rewrite(target: str) -> str:
        if re.match(r"[a-z][a-z0-9+.-]*:|#|/", target):
            return target
        path, hash_, anchor = target.partition("#")
        resolved = posixpath.normpath(posixpath.join(posixpath.dirname(readme), path))
        if resolved.startswith(".."):
            raise ValueError(f"{readme}: {target} is outside the repository")
        if resolved.lower().endswith(IMAGES):
            url = f"https://raw.githubusercontent.com/{REPO}/{ref}/{resolved}"
        else:
            kind = "tree" if (root / resolved).is_dir() else "blob"
            url = f"https://github.com/{REPO}/{kind}/{ref}/{resolved}"
        return url + hash_ + anchor

    def replace(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            return match.group(1) + rewrite(match.group(2)) + match.group(3)
        return match.group(4) + rewrite(match.group(5)) + match.group(6)

    return _LINK.sub(replace, text)


def pypi_readmes(root: Path) -> list[Path]:
    """The README of each package: the repository's for vpipe, then each plugin's."""
    return [root / "README.md", *sorted(root.glob("plugins/*/README.md"))]


@task(help={"ref": "The Git tag or commit the links point at, such as v0.1.0."})
def pypi_readme(c: Context, ref: str) -> None:
    """Make the links of the packages' READMEs absolute, for PyPI (in a release
    checkout only: it modifies them)."""
    for readme in pypi_readmes(ROOT):
        name = str(readme.relative_to(ROOT))
        readme.write_text(absolute_links(readme.read_text(), name, ref, ROOT))
        print(f"pypi-readme: {name} points at {ref}")


@task
def wheels(c: Context) -> None:
    """Build every package into target/wheels, check what each one holds, then
    install them in a new environment and run each command."""
    WHEELS.mkdir(parents=True, exist_ok=True)
    for old in [*WHEELS.glob("vpipe*.whl"), *WHEELS.glob("vpipe*.tar.gz")]:
        old.unlink()
    # --no-sources: built as on PyPI, without the workspace
    c.run(f"uv build --all-packages --no-sources -o {WHEELS}", echo=True)

    built = sorted([*WHEELS.glob("vpipe*.whl"), *WHEELS.glob("vpipe*.tar.gz")])
    tracked = tracked_files(ROOT)
    errors = [error for path in built for error in archive_errors(path, tracked)]
    for error in errors:
        print(f"wheels: {error}")
    if errors:
        raise SystemExit(1)

    plugins = sorted(p.parent.name for p in ROOT.glob("plugins/*/pyproject.toml"))
    with tempfile.TemporaryDirectory() as env:
        python = f"{env}/bin/python"
        c.run(f"uv venv -q {env}", echo=True)
        files = " ".join(str(p) for p in built if p.suffix == ".whl")
        c.run(f"uv pip install -q --python {python} {files}", echo=True)
        c.run(f"{python} -I -c 'import vpipe; print(vpipe.__version__)'", echo=True)
        for plugin in plugins:
            c.run(f"{env}/bin/{plugin} --version", echo=True)
    print(f"wheels: {len(built)} files in {WHEELS.relative_to(ROOT)}")
