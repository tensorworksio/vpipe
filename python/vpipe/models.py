"""Where plugins find their models: `--onnx yolo26n.onnx` works from any directory.

vpipe hosts and downloads no model. Users export or copy their ONNX files into one
folder, and a bare file name is looked up there. A model's class names come from
the file itself, as Ultralytics stores them, or from a labels file next to it.
"""

import argparse
import ast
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


def onnx_metadata(model_path: str) -> dict[str, str]:
    """The `metadata_props` of an ONNX file, where Ultralytics stores class names."""
    # Imported here: `import vpipe` doesn't need Tinygrad (vpipe-track reads no model)
    from tinygrad.nn.onnx import OnnxPBParser

    # Tinygrad's parser skips this field (ModelProto.metadata_props = 14): read it
    # with its protobuf reader, skipping everything else
    parser = OnnxPBParser(model_path, load_external_data=False)
    props: dict[str, str] = {}
    for field, wire_type in parser._parse_message(parser.reader.len):
        if field != 14:
            parser.reader.skip_field(wire_type)
            continue
        entry: dict[int, str] = {}
        for key, entry_wire_type in parser._parse_message(parser._decode_end_pos()):
            if key in (1, 2):  # StringStringEntryProto: key, value
                entry[key] = parser.reader.read_string()
            else:
                parser.reader.skip_field(entry_wire_type)
        props[entry.get(1, "")] = entry.get(2, "")
    return props


def read_labels(path: str) -> list[str]:
    """The class names of a labels file: one per line, in the order of the model's
    classes. Trailing spaces and blank lines at the end are ignored. An empty file,
    or a blank line before the last name, is a ValueError."""
    lines = [line.rstrip() for line in Path(path).read_text().splitlines()]
    while lines and not lines[-1]:
        lines.pop()
    if not lines:
        raise ValueError(f"{path}: no class names")
    for number, line in enumerate(lines, 1):
        if not line:
            raise ValueError(f"{path}: line {number} is empty")
    return lines


def class_names(model_path: str, labels: str | None = None) -> dict[int, str]:
    """A model's class names, by class number: those of the `labels` file when
    given (see `read_labels`), otherwise the `names` that Ultralytics stores in the
    ONNX file (`{0: 'person', ...}`), otherwise none ({}). Classes without a name
    are then known by their number."""
    if labels is not None:
        return dict(enumerate(read_labels(labels)))
    try:
        names = ast.literal_eval(onnx_metadata(model_path).get("names", "{}"))
    except (ValueError, SyntaxError):
        return {}
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict):
        return {}
    return {int(k): str(v) for k, v in names.items()}
