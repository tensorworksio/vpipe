"""Where plugins find their models: `--onnx yolo26n.onnx` works from any directory.

vpipe hosts and downloads no model. Users export or copy their ONNX files into one
folder, and a bare file name is looked up there.
"""

import argparse
import os
from pathlib import Path

MODELS_ENV = "VPIPE_MODELS"


def models_dir() -> Path:
    """The folder of the models: `$VPIPE_MODELS`, or `vpipe/models` in the user's
    data directory (`$XDG_DATA_HOME`, `~/.local/share` by default, on macOS too)."""
    if os.environ.get(MODELS_ENV):
        return Path(os.environ[MODELS_ENV]).expanduser()
    data_home = os.environ.get("XDG_DATA_HOME") or "~/.local/share"
    return Path(data_home).expanduser() / "vpipe" / "models"


def find_model(name: str) -> Path:
    """The model file `name` refers to.

    A path to an existing file is used as is (`~` is expanded). Otherwise, a bare
    file name (no directory in it) is looked up in `models_dir()`. Raises
    FileNotFoundError, saying where it looked, when neither exists.
    """
    path = Path(name).expanduser()
    if path.is_file():
        return path
    if path.name == name:
        candidate = models_dir() / name
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(
            f"model {name} not found, neither in the current directory nor in "
            f"{models_dir()} (set ${MODELS_ENV} to use another folder)"
        )
    raise FileNotFoundError(f"model {name} not found")


def model_arg(value: str) -> str:
    """An argparse `type` for a model option: `--onnx yolo26n.onnx` becomes the path
    of the file, and a missing model is a usage error instead of a traceback."""
    try:
        return str(find_model(value))
    except FileNotFoundError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
