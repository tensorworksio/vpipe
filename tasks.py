"""Development tasks for vpipe (run with `uv run invoke <task>`, list with `uv run invoke --list`)."""

import sys
from pathlib import Path

from invoke.context import Context
from invoke.tasks import task

PYTEST_NO_TESTS_COLLECTED = 5


def _py_paths() -> str:
    """Python paths to format, skipping the ones that don't exist yet (e.g. tests/)."""
    candidates = ["python", "tests", "tasks.py"]
    return " ".join(p for p in candidates if Path(p).exists())


@task(help={"check": "Only check the formatting, don't modify any file."})
def fmt(c: Context, check: bool = False) -> None:
    """Format Python (isort + black) and Rust (rustfmt) code."""
    paths = _py_paths()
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
    c.run("mypy python/ tasks.py", echo=True)


@task(help={"debug": "Build in debug mode instead of release."})
def build(c: Context, debug: bool = False) -> None:
    """Build the native Python module (vpipe._core) and the Rust CLI binaries."""
    profile = "" if debug else " --release"
    c.run(f"maturin develop{profile}", echo=True)
    c.run(f"cargo build --workspace{profile}", echo=True)


@task
def test(c: Context) -> None:
    """Run the Rust tests and the Python tests."""
    c.run("cargo test --workspace", echo=True)
    result = c.run("pytest", echo=True, warn=True)
    if result is None:
        return
    if result.exited == PYTEST_NO_TESTS_COLLECTED:
        print("pytest: no tests collected yet, skipping.", file=sys.stderr)
    elif result.exited != 0:
        sys.exit(result.exited)


@task
def check(c: Context) -> None:
    """Run every check without modifying files (formatting, lint, types, build, tests)."""
    fmt(c, check=True)
    lint(c)
    typecheck(c)
    build(c)
    test(c)


@task(pre=[fmt, lint, typecheck, build, test], default=True)
def all(c: Context) -> None:
    """Format the code, then lint, type-check, build and test it."""
