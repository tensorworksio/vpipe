"""Packaging tasks: the wheels and sdists of vpipe and its plugins.

`wheels` builds every package into target/wheels, checks that each holds only
files tracked by Git (and vpipe's compiled module), then installs them all in a
new environment and runs each command: what a stray build output or a missing
file would break, before install.sh or a user's project builds them.
"""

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


@task
def wheels(c: Context) -> None:
    """Build every package into target/wheels, check what each one holds, then
    install them in a new environment and run each command."""
    WHEELS.mkdir(parents=True, exist_ok=True)
    for old in [*WHEELS.glob("vpipe*.whl"), *WHEELS.glob("vpipe*.tar.gz")]:
        old.unlink()
    # --no-sources: built as a user's project builds them, without the workspace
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
