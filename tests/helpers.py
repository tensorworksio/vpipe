"""What the plugins' tests (plugins/*/tests/) share with the tests of tests/:
test arena names, Tinygrad devices, tiny detection models, and the golden files of
interface/README.md.

pytest.ini puts tests/ on the path, so every test imports them with
`from helpers import ...`. Fixtures and hooks stay in conftest.py, which only the
tests of tests/ see.
"""

import functools
import json
import os
import subprocess
import sys
import uuid
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from tinygrad.device import Device

from vpipe import shm_path

# --- Test arenas ----------------------------------------------------------------


@contextmanager
def temp_shm_name() -> Generator[str]:
    """A unique `/vpipe_test_*` arena name, whose file is removed on exit."""
    name = f"/vpipe_test_{uuid.uuid4().hex}"
    try:
        yield name
    finally:
        shm_path(name).unlink(missing_ok=True)


# --- The golden files of interface/README.md: what each command prints for a program ---

GOLDEN = Path(__file__).resolve().parent.parent / "interface"
# A plugin names its models folder in the help of --onnx: the golden files were
# written with this one (`uv run invoke golden`)
GOLDEN_MODELS = "/models"


def run_command(command: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Runs the console script `command`, next to the interpreter, with no input,
    and with the models folder of the golden files."""
    return subprocess.run(
        [str(Path(sys.executable).parent / command), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
        env={**os.environ, "VPIPE_MODELS": GOLDEN_MODELS},
    )


def describe_command(command: str, *args: str) -> dict[str, Any]:
    """What `command` prints with --describe (and `args`): one JSON object on one
    line of stdout, and nothing else."""
    result = run_command(command, "--describe", *args)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout.endswith("\n") and result.stdout.count("\n") == 1, result.stdout
    description = json.loads(result.stdout)
    assert isinstance(description, dict)
    return description


def check_golden(command: str) -> dict[str, Any]:
    """Checks what `command` describes against its golden file, and that it holds
    every option of --help, in its order. Returns the description.
    `uv run invoke golden` rewrites the file, which a change of options calls for."""
    path = GOLDEN / "describe" / f"{command}.json"
    description = describe_command(command)
    assert description == json.loads(path.read_text(encoding="utf-8")), (
        f"{command} --describe no longer prints {path}: if its options changed on "
        "purpose, run `uv run invoke golden` and review the diff"
    )
    assert description["name"] == command
    in_help = help_options(run_command(command, "--help").stdout)
    assert {"help", "version", "describe"} < set(in_help)
    assert [option["name"] for option in description["options"]] == [
        option for option in in_help if option not in ("help", "version", "describe")
    ]
    return description


def help_options(help_text: str) -> list[str]:
    """The options of a plugin's --help, in its order, by their long flag without
    its dashes. argparse starts the line of an option with 2 spaces; its help
    text is further in."""
    options = []
    for line in help_text.splitlines():
        if line.startswith("  -"):
            flag = next(word for word in line.replace(",", " ").split() if word.startswith("--"))
            options.append(flag.removeprefix("--"))
    return options


# --- Tinygrad devices: the CPU, and the default device when it is another -------


@functools.cache
def _works(device: str) -> bool:
    """Whether Tinygrad can compile and run a kernel on `device`."""
    try:
        from tinygrad.tensor import Tensor

        return bool((Tensor([1, 2], device=device) + 1).tolist() == [2, 3])
    # Any failure means the device can't run here
    except Exception:  # noqa: BLE001
        return False


def _device_param(device: str) -> object:
    # The CPU device needs clang; GPUs need their driver
    return pytest.param(
        device,
        marks=pytest.mark.skipif(not _works(device), reason=f"Tinygrad can't run kernels on {device}"),
    )


DEVICES = [_device_param("CPU")] + ([_device_param(Device.DEFAULT)] if Device.DEFAULT != "CPU" else [])


# --- Tiny ONNX detectors for vpipe-detect, built by the tests: no model file --


NAMES = "{0: 'person', 1: 'car'}"

# The model's final detections: x1, y1, x2, y2 in input pixels, score, class
# (0 = person, 1 = car), like YOLO26's. Row 0's score is the mean of the model
# input, in [0, 1]: it follows the frame's pixels. Row 2 is always under the
# default threshold (0.25).
ROWS = [
    [8, 8, 24, 24, 0.0, 0],
    [8, 8, 24, 24, 0.4, 1],
    [0, 0, 4, 4, 0.1, 0],
]


# A raw YOLO head, (1, 4 + 2 classes, 8 anchors), given here one anchor per row:
# cx, cy, w, h in input pixels, then the person and car scores. Anchor 0's person
# score is the mean of the model input. Anchors 1 and 4 overlap anchors 0 and 2
# with the same class and lower scores (IoU 0.88), so NMS drops them; anchor 2
# has anchor 0's box, but another class. Anchor 3 and the empty ones are under the
# default threshold (0.25).
RAW_ANCHORS = [
    [16, 16, 16, 16, 0.0, 0.0],
    [17, 16, 16, 16, 0.6, 0.0],
    [16, 16, 16, 16, 0.0, 0.5],
    [4, 4, 4, 4, 0.1, 0.0],
    [16, 17, 16, 16, 0.0, 0.45],
    [0, 0, 0, 0, 0.0, 0.0],
    [0, 0, 0, 0, 0.0, 0.0],
    [0, 0, 0, 0, 0.0, 0.0],
]


def tiny_detector_onnx(
    path: Path,
    input_shape: Sequence[int | str] = (1, 3, 32, 32),
    names: str | None = NAMES,
    output: npt.NDArray[np.float32] | None = None,
    mean_at: tuple[int, ...] | None = None,
    metadata: dict[str, str] | None = None,
) -> str:
    """A model with a (1, 3, 6) output of ROWS, whose row 0 scores the input's mean.

    `output` replaces ROWS, with any shape, and `mean_at` is then the index of the
    output value that the input's mean is added to (none by default). With a
    batch of images, the output has one such entry per image, scored with the
    mean of its own image. `metadata` adds to the file's metadata.
    """
    import onnx  # a dev dependency, only needed by the tests that build models
    from onnx import TensorProto, helper, numpy_helper

    if output is None:
        output = np.array([ROWS], dtype=np.float32)
        mean_at = (0, 0, 4)
    mask = np.zeros_like(output)
    if mean_at is not None:
        mask[mean_at] = 1
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["mean"], axes=[1, 2, 3]),
        helper.make_node("Reshape", ["mean", "flat"], ["mean_flat"]),
        helper.make_node("Mul", ["mean_flat", "mask"], ["scaled"]),
        helper.make_node("Add", ["base", "scaled"], ["output0"]),
    ]
    # One output per image, when the output's batch is 1
    output_shape: list[int | str] = list(output.shape)
    if output.shape[0] == 1:
        output_shape[0] = input_shape[0]
    flat = np.array([-1] + [1] * (output.ndim - 1), dtype=np.int64)
    graph = helper.make_graph(
        nodes,
        "tiny_detector",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, output_shape)],
        [
            numpy_helper.from_array(output, "base"),
            numpy_helper.from_array(mask, "mask"),
            numpy_helper.from_array(flat, "flat"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    props = {} if names is None else {"names": names, "task": "detect"}
    props.update(metadata or {})
    if props:
        helper.set_model_props(model, props)
    onnx.save(model, path)
    return str(path)


def tiny_raw_detector_onnx(
    path: Path,
    names: str | None = NAMES,
    input_shape: Sequence[int | str] = (1, 3, 32, 32),
) -> str:
    """A model whose output is the raw YOLO head RAW_ANCHORS, (1, 6, 8): anchor 0
    scores a person with the input's mean."""
    head = np.array(RAW_ANCHORS, dtype=np.float32).T[np.newaxis]
    return tiny_detector_onnx(path, input_shape, names=names, output=head, mean_at=(0, 4, 0))


# --- A tiny ONNX text recognition model for vpipe-ocr --------------------------

# The characters the tiny OCR model scores, the last one being its padding
OCR_ALPHABET = "ABCD_"


def tiny_ocr_onnx(
    path: Path,
    layout: str = "NHWC",
    dtype: str = "uint8",
    channels: int = 3,
    batch: int | str = "N",
    size: tuple[int, int] = (8, 16),
) -> str:
    """A model that reads "BC" in bright images and "AC" in dark ones.

    Its input is a batch of `size` images, uint8 (normalized in the model) or float
    in [0, 1]. Its outputs are a (N, 2) score that vpipe-ocr must ignore, then the
    probabilities of the 5 characters of OCR_ALPHABET at 4 positions, (N, 4, 5),
    through a softmax: position 0 reads B when the image's mean is over 0.25, A
    otherwise, position 1 reads C, and the others the padding.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    height, width = size
    if layout == "NHWC":
        shape: list[int | str] = [batch, height, width, channels]
    else:
        shape = [batch, channels, height, width]
    base = np.zeros((4, 5), dtype=np.float32)
    base[0, 0] = base[1, 2] = base[2, 4] = base[3, 4] = 5
    mask = np.zeros((4, 5), dtype=np.float32)
    mask[0, 1] = 20
    nodes = []
    image = "input"
    if dtype == "uint8":
        nodes += [
            helper.make_node("Cast", ["input"], ["as_float"], to=TensorProto.FLOAT),
            helper.make_node("Div", ["as_float", "max"], ["scaled"]),
        ]
        image = "scaled"
    nodes += [
        helper.make_node("ReduceMean", [image], ["mean"], axes=[1, 2, 3], keepdims=0),
        helper.make_node("Reshape", ["mean", "column"], ["mean_3d"]),
        helper.make_node("Mul", ["mean_3d", "mask"], ["shift"]),
        helper.make_node("Add", ["base", "shift"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["chars"], axis=-1),
        helper.make_node("Reshape", ["mean", "pair"], ["mean_2d"]),
        helper.make_node("Mul", ["mean_2d", "two"], ["region"]),
    ]
    elem = TensorProto.UINT8 if dtype == "uint8" else TensorProto.FLOAT
    graph = helper.make_graph(
        nodes,
        "tiny_ocr",
        [helper.make_tensor_value_info("input", elem, shape)],
        [
            helper.make_tensor_value_info("region", TensorProto.FLOAT, [batch, 2]),
            helper.make_tensor_value_info("chars", TensorProto.FLOAT, [batch, 4, 5]),
        ],
        [
            numpy_helper.from_array(np.array(255, dtype=np.float32), "max"),
            numpy_helper.from_array(base, "base"),
            numpy_helper.from_array(mask, "mask"),
            numpy_helper.from_array(np.array([-1, 1, 1], dtype=np.int64), "column"),
            numpy_helper.from_array(np.array([-1, 1], dtype=np.int64), "pair"),
            numpy_helper.from_array(np.ones((1, 2), dtype=np.float32), "two"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, path)
    return str(path)


# --- A tiny ONNX image classifier for vpipe-classify -----------------------------

# The classes of the tiny classifier: the color channel that is brightest
CLASSIFIER_NAMES = "{0: 'red', 1: 'green', 2: 'blue'}"
# Its logits are this many times the mean of each channel of the (normalized) input
CLASSIFIER_GAIN = 10.0


def tiny_classifier_onnx(
    path: Path,
    layout: str = "NCHW",
    dtype: str = "float",
    batch: int | str = "N",
    names: str | None = CLASSIFIER_NAMES,
    softmax: bool = True,
    classes: int = 3,
    size: tuple[int, int] = (8, 8),
) -> str:
    """A model that scores each color channel of its input: a red crop is `red`.

    Its input is a batch of `size` RGB images, float (normalized by the plugin) or
    uint8 (the model divides it by 255 itself). Its output, (N, `classes`), is
    CLASSIFIER_GAIN times the mean of each channel, through a softmax unless
    `softmax` is False, padded with zeros for `classes` > 3.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    height, width = size
    if layout == "NHWC":
        shape: list[int | str] = [batch, height, width, 3]
        axes = [1, 2]
    else:
        shape = [batch, 3, height, width]
        axes = [2, 3]
    nodes = []
    image = "input"
    if dtype == "uint8":
        nodes += [
            helper.make_node("Cast", ["input"], ["as_float"], to=TensorProto.FLOAT),
            helper.make_node("Div", ["as_float", "max"], ["scaled"]),
        ]
        image = "scaled"
    nodes += [
        helper.make_node("ReduceMean", [image], ["mean"], axes=axes, keepdims=0),
        helper.make_node("Mul", ["mean", "gain"], ["gained"]),
        helper.make_node("Pad", ["gained", "pads"], ["logits"]),
    ]
    output = "logits"
    if softmax:
        nodes.append(helper.make_node("Softmax", ["logits"], ["probs"], axis=-1))
        output = "probs"
    elem = TensorProto.UINT8 if dtype == "uint8" else TensorProto.FLOAT
    graph = helper.make_graph(
        nodes,
        "tiny_classifier",
        [helper.make_tensor_value_info("input", elem, shape)],
        [helper.make_tensor_value_info(output, TensorProto.FLOAT, [batch, classes])],
        [
            numpy_helper.from_array(np.array(255, dtype=np.float32), "max"),
            numpy_helper.from_array(np.array(CLASSIFIER_GAIN, np.float32), "gain"),
            numpy_helper.from_array(np.array([0, 0, 0, classes - 3], dtype=np.int64), "pads"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    if names is not None:
        helper.set_model_props(model, {"names": names, "task": "classify"})
    onnx.save(model, path)
    return str(path)
