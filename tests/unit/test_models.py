"""Where plugins find their models (`vpipe.models`)."""

import argparse
from pathlib import Path

import pytest

from vpipe import (
    class_names,
    find_model,
    model_arg,
    models_dir,
    onnx_metadata,
    read_labels,
)

from helpers import NAMES, tiny_detector_onnx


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


def test_the_metadata_of_an_onnx_file_is_read(tmp_path: Path) -> None:
    model = tiny_detector_onnx(tmp_path / "tiny.onnx")
    assert onnx_metadata(model) == {"names": NAMES, "task": "detect"}
    assert onnx_metadata(tiny_detector_onnx(tmp_path / "anon.onnx", names=None)) == {}


@pytest.mark.parametrize(
    "names, expected",
    [
        (NAMES, {0: "person", 1: "car"}),
        ("['a', 'b']", {0: "a", 1: "b"}),
        (None, {}),
        ("not python", {}),
        ("42", {}),
    ],
)
def test_class_names_come_from_the_ultralytics_metadata(
    tmp_path: Path, names: str | None, expected: dict[int, str]
) -> None:
    model = tiny_detector_onnx(tmp_path / "tiny.onnx", names=names)
    assert class_names(model) == expected


def test_a_labels_file_wins_over_the_metadata(tmp_path: Path) -> None:
    model = tiny_detector_onnx(tmp_path / "tiny.onnx")
    labels = tmp_path / "labels.txt"
    labels.write_text("green\nleft,red\ntraffic light  \n\n")
    assert class_names(model, str(labels)) == {
        0: "green",
        1: "left,red",
        2: "traffic light",
    }


def test_a_labels_file_without_a_final_newline_is_read(tmp_path: Path) -> None:
    labels = tmp_path / "labels.txt"
    labels.write_text("red\ngreen")
    assert read_labels(str(labels)) == ["red", "green"]


@pytest.mark.parametrize(
    "content, error",
    [("", "no class names"), ("\n \n", "no class names"), ("a\n\nb\n", "line 2")],
)
def test_a_labels_file_without_a_name_on_a_line_is_rejected(
    tmp_path: Path, content: str, error: str
) -> None:
    labels = tmp_path / "labels.txt"
    labels.write_text(content)
    with pytest.raises(ValueError, match=f"labels.txt: {error}"):
        read_labels(str(labels))
