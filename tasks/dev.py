"""Format, lint, type-check, build and test tasks."""

from pathlib import Path

from invoke.context import Context
from invoke.tasks import task

CODE_PATHS = "python tests tasks plugins"
PY_PATHS = f"{CODE_PATHS} examples"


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
    """Lint Rust code with clippy (warnings are errors), and install.sh and the
    examples' scripts with shellcheck."""
    c.run("cargo clippy --workspace --all-targets -- -D warnings", echo=True)
    scripts = ["install.sh", *sorted(map(str, Path("examples").glob("**/*.sh")))]
    c.run(f"shellcheck {' '.join(scripts)}", echo=True)


@task
def typecheck(c: Context) -> None:
    """Type-check Python code with mypy (strict mode, see pyproject.toml). Each
    example is checked on its own, since examples stand alone and may hold scripts
    of the same name (events.py)."""
    c.run(f"mypy {CODE_PATHS}", echo=True)
    for example in sorted(Path("examples").iterdir()):
        if example.is_dir() and any(example.glob("**/*.py")):
            c.run(f"mypy {example}", echo=True)


@task(help={"debug": "Build in debug mode instead of release."})
def build(c: Context, debug: bool = False) -> None:
    """Build the native Python module (vpipe._core) and the Rust CLI binaries."""
    profile = "" if debug else " --release"
    # The module is built for the stable ABI (_core.abi3.so), which Python loads
    # after a module of its own version: remove those of older builds, or the
    # stale one would run
    for module in Path("python/vpipe").glob("_core.*.so"):
        module.unlink()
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
