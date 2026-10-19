"""Development tasks for vpipe (run with `uv run invoke <task>`, list with `uv run invoke --list`)."""

import os
import time
from pathlib import Path

from invoke.context import Context
from invoke.tasks import task

PY_PATHS = "python tests tasks.py"
SHM_DIR = Path("/dev/shm")


@task(help={"check": "Only check the formatting, don't modify any file."})
def fmt(c: Context, check: bool = False) -> None:
    """Format Python (isort + black) and Rust (rustfmt) code."""
    paths = PY_PATHS
    if check:
        c.run(f"isort --check-only --diff {paths}", echo=True)
        c.run(f"black --check --diff {paths}", echo=True)
        c.run("cargo fmt --all -- --check", echo=True)
    else:
        c.run(f"isort {paths}", echo=True)
        c.run(f"black {paths}", echo=True)
        c.run("cargo fmt --all", echo=True)


@task
def lint(c: Context) -> None:
    """Lint Rust code with clippy (warnings are errors)."""
    c.run("cargo clippy --workspace --all-targets -- -D warnings", echo=True)


@task
def typecheck(c: Context) -> None:
    """Type-check Python code with mypy (strict mode, see pyproject.toml)."""
    c.run(f"mypy {PY_PATHS}", echo=True)


@task(help={"debug": "Build in debug mode instead of release."})
def build(c: Context, debug: bool = False) -> None:
    """Build the native Python module (vpipe._core) and the Rust CLI binaries."""
    profile = "" if debug else " --release"
    c.run(f"maturin develop{profile}", echo=True)
    c.run(f"cargo build --workspace{profile}", echo=True)


@task
def test(c: Context) -> None:
    """Run the Rust tests and the Python unit tests."""
    c.run("cargo test --workspace", echo=True)
    c.run('pytest -m "not integration"', echo=True)


def _integration(c: Context) -> None:
    c.run("pytest -m integration -v", echo=True)


@task(pre=[build])
def integration(c: Context) -> None:
    """Build, then run whole pipelines (source | plugin | sink). Needs ffmpeg."""
    _integration(c)


@task
def check(c: Context) -> None:
    """Run every check without modifying files (formatting, lint, types, build, tests)."""
    fmt(c, check=True)
    lint(c)
    typecheck(c)
    build(c)
    test(c)
    _integration(c)


@task(pre=[fmt, lint, typecheck, build, test, integration], default=True)
def all(c: Context) -> None:
    """Format the code, then lint, type-check, build and test it."""


def _human(size: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    raise AssertionError("unreachable")


def _mapping_processes() -> dict[str, list[str]]:
    """Maps each /dev/shm file name to the processes that have it mmapped."""
    users: dict[str, set[str]] = {}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            maps = (proc / "maps").read_text()
            comm = (proc / "comm").read_text().strip()
        except OSError:
            continue  # gone, or not ours
        for line in maps.splitlines():
            path = line.split(maxsplit=5)[-1]
            if path.startswith(f"{SHM_DIR}/"):
                name = path.removeprefix(f"{SHM_DIR}/").removesuffix(" (deleted)")
                users.setdefault(name, set()).add(f"{proc.name} {comm}")
    return {name: sorted(procs) for name, procs in users.items()}


def _shm_report() -> str:
    from vpipe import PyShmArena

    fs = os.statvfs(SHM_DIR)
    total = fs.f_blocks * fs.f_frsize
    used = total - fs.f_bfree * fs.f_frsize
    lines = [
        f"{SHM_DIR}: {_human(used)} used of {_human(total)} "
        f"({100 * used / max(total, 1):.0f}%)",
        "",
        f"{'ARENA':<28} {'SIZE':>10} {'SLOTS':>5} {'BUSY':>4} {'FRAME':>11}  PROCESSES",
    ]
    users = _mapping_processes()
    count = 0
    for path in sorted(SHM_DIR.iterdir()):
        if not path.is_file() or path.stat().st_uid != os.getuid():
            continue
        try:
            arena = PyShmArena.open(path.name)
        except RuntimeError:
            continue  # not a vpipe arena
        busy = sum(arena.ref_count(slot) > 0 for slot in range(arena.num_slots))
        procs = ", ".join(users.get(path.name, [])) or "none: stale, remove it with rm"
        lines.append(
            f"/{path.name:<27} {_human(path.stat().st_size):>10} "
            f"{arena.num_slots:>5} {busy:>4} {_human(arena.frame_bytes):>11}  {procs}"
        )
        count += 1
    if count == 0:
        lines.append("(no vpipe arena)")
    return "\n".join(lines)


@task(help={"watch": "Refresh every second until Ctrl+C."})
def shm_status(c: Context, watch: bool = False) -> None:
    """List the vpipe arenas in /dev/shm: size, busy slots, processes using them."""
    while True:
        report = _shm_report()
        if watch:
            print("\033[2J\033[H", end="")  # clear the screen
        print(report)
        if not watch:
            return
        try:
            time.sleep(1)
        except KeyboardInterrupt:
            return
