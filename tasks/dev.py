"""Format, lint, type-check, build and test tasks."""

import json
import sys
from pathlib import Path

from invoke.context import Context
from invoke.tasks import task

from .release import plugin_projects

ROOT = Path(__file__).resolve().parent.parent
# The golden files of INTERFACE.md: what the tools print for a program, which the
# tests check and a client copies
GOLDEN = ROOT / "tests/fixtures/interface"
# A plugin names its models folder in the help of --onnx: the golden files are
# written with this one, wherever the models of the machine are
GOLDEN_MODELS = "/models"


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


def described_commands(root: Path) -> list[Path]:
    """The commands that take --describe: the tools of vpipe-cli, as built, and the
    official plugins, as installed next to the interpreter."""
    tools = sorted(path.name for path in (root / "crates/vpipe-cli/src/bin").iterdir() if path.is_dir())
    plugins = sorted(project.parent.name for project in plugin_projects(root))
    return [
        *(root / "target/release" / tool for tool in tools),
        *(Path(sys.executable).parent / plugin for plugin in plugins),
    ]


@task(pre=[build])
def golden(c: Context) -> None:
    """Build, then rewrite the golden files of INTERFACE.md (tests/fixtures/interface)
    from what the tools and the official plugins print. Review their diff: programs
    read it."""
    folder = GOLDEN / "describe"
    folder.mkdir(parents=True, exist_ok=True)
    for command in described_commands(ROOT):
        result = c.run(f"{command} --describe", hide="out", echo=True, env={"VPIPE_MODELS": GOLDEN_MODELS})
        assert result is not None
        description = json.loads(result.stdout)
        text = json.dumps(description, indent=2, ensure_ascii=False) + "\n"
        (folder / f"{command.name}.json").write_text(text, encoding="utf-8")


@task(help={"integration": "Also run the integration tests (default): --no-integration skips them."})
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
