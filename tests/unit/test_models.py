"""Where plugins find their models (`vpipe.models`)."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vpipe import find_model, model_arg, models_dir


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake home with no $VPIPE_MODELS or $XDG_DATA_HOME, as the current directory."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("VPIPE_MODELS", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def test_the_folder_is_in_the_user_data_directory(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert models_dir() == home / ".local" / "share" / "vpipe" / "models"
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "data"))
    assert models_dir() == home / "data" / "vpipe" / "models"
    monkeypatch.setenv("VPIPE_MODELS", "~/models")
    assert models_dir() == home / "models"


def test_a_bare_file_name_is_found_in_the_folder(home: Path) -> None:
    model = _touch(models_dir() / "yolo26n.onnx")
    assert find_model("yolo26n.onnx") == model


def test_an_existing_path_wins_over_the_folder(home: Path) -> None:
    _touch(models_dir() / "yolo26n.onnx")
    local = _touch(home / "yolo26n.onnx")
    assert find_model("yolo26n.onnx") == Path("yolo26n.onnx")
    assert find_model(str(local)) == local
    assert find_model("~/yolo26n.onnx") == local


def test_a_path_with_a_directory_is_not_looked_up_in_the_folder(home: Path) -> None:
    _touch(models_dir() / "yolo26n.onnx")
    with pytest.raises(
        FileNotFoundError, match=r"^model other/yolo26n.onnx not found$"
    ):
        find_model("other/yolo26n.onnx")


def test_a_missing_model_says_where_it_was_looked_for(home: Path) -> None:
    with pytest.raises(FileNotFoundError) as error:
        find_model("yolo26n.onnx")
    assert str(error.value) == (
        "model yolo26n.onnx not found, neither in the current directory nor in "
        f"{models_dir()} (set $VPIPE_MODELS to use another folder)"
    )


def test_a_directory_is_not_a_model(home: Path) -> None:
    (home / "yolo26n.onnx").mkdir()
    model = _touch(models_dir() / "yolo26n.onnx")
    assert find_model("yolo26n.onnx") == model


def test_a_missing_model_is_a_usage_error(home: Path) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=model_arg)
    model = _touch(models_dir() / "a.onnx")
    assert parser.parse_args(["--onnx", "a.onnx"]).onnx == str(model)
    with pytest.raises(argparse.ArgumentTypeError, match="model b.onnx not found"):
        model_arg("b.onnx")


def test_vpipe_detect_reports_a_missing_model_without_a_traceback(
    tmp_path: Path,
) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "vpipe.plugins.detect", "--onnx", "missing.onnx"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "VPIPE_MODELS": str(tmp_path / "models")},
    )
    assert result.returncode == 2
    assert "error: argument --onnx: model missing.onnx not found" in result.stderr
    assert "Traceback" not in result.stderr
