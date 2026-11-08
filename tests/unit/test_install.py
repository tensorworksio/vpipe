import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_cargo_lock_is_committed() -> None:
    # install.sh builds with `cargo build --locked`, which fails on a clone without it
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", "Cargo.lock"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )


def test_cargo_lock_matches_the_manifests() -> None:
    # --locked fails when a Cargo.toml changed without its Cargo.lock
    subprocess.run(
        ["cargo", "metadata", "--locked", "--offline", "--format-version", "1"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
