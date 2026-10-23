"""Tiny end-to-end detection models in ONNX, built by the tests so no model file is
committed."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnx
from onnx import TensorProto, helper, numpy_helper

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


def tiny_detector_onnx(
    path: Path,
    input_shape: Sequence[int | str] = (1, 3, 32, 32),
    names: str | None = NAMES,
    output: npt.NDArray[np.float32] | None = None,
) -> str:
    """A model with a (1, 3, 6) output of ROWS, whose row 0 scores the input's mean.

    `output` replaces ROWS, with any shape, to make a model that isn't end-to-end.
    """
    if output is None:
        output = np.array([ROWS], dtype=np.float32)
    mask = np.zeros_like(output)
    if output.shape[-1] == 6:
        mask[0, 0, 4] = 1
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=1),
        helper.make_node("Reshape", ["mean", "flat"], ["mean_flat"]),
        helper.make_node("Mul", ["mean_flat", "mask"], ["scaled"]),
        helper.make_node("Add", ["base", "scaled"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_detector",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, output.shape)],
        [
            numpy_helper.from_array(output, "base"),
            numpy_helper.from_array(mask, "mask"),
            numpy_helper.from_array(np.ones(output.ndim, dtype=np.int64), "flat"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    if names is not None:
        helper.set_model_props(model, {"names": names, "task": "detect"})
    onnx.save(model, path)
    return str(path)
