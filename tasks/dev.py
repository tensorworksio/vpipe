"""Format, lint, type-check, build and test tasks."""

from pathlib import Path

from invoke.context import Context
from invoke.tasks import task


@task(help={"check": "Only check the formatting, don't modify any file."})
def fmt(c: Context, check: bool = False) -> None:
    """Sort the imports and format Python (ruff), and Rust (rustfmt) code."""
    if check:
        c.run("ruff check --select I --diff", echo=True)
        c.run("ruff format --check --diff", echo=True)
        c.run("cargo fmt --all -- --check", echo=True)
    else:
        c.run("ruff check --select I --fix", echo=True)
        c.run("ruff format", echo=True)
        c.run("cargo fmt --all", echo=True)


@task
def lint(c: Context) -> None:
    """Lint Python code with ruff, Rust code with clippy (warnings are errors), and
    install.sh and the examples' scripts with shellcheck."""
    c.run("ruff check", echo=True)
    c.run("cargo clippy --workspace --all-targets -- -D warnings", echo=True)
    scripts = ["install.sh", *sorted(map(str, Path("examples").glob("**/*.sh")))]
    c.run(f"shellcheck {' '.join(scripts)}", echo=True)


@task
def typecheck(c: Context) -> None:
    """Type-check Python code with ty (the files and rules are in pyproject.toml)."""
    c.run("ty check", echo=True)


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


@task(
    help={
        "integration": "Also run the integration tests (default): --no-integration "
        "skips them."
    }
)
def check(c: Context, integration: bool = True) -> None:
    """Run every check without modifying files (formatting, lint, types, build, tests)."""
    fmt(c, check=True)
    lint(c)
    typecheck(c)
    build(c)
    test(c)
    if integration:
        _integration(c)


@task(pre=[fmt, lint, typecheck, build, test, integration], default=True)
def all(c: Context) -> None:
    """Format the code, then lint, type-check, build and test it."""
