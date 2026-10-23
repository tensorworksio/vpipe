"""Tiny YOLO-shaped ONNX models, built by the tests so no model file is committed."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnx
from onnx import TensorProto, helper, numpy_helper

NAMES = "{0: 'person', 1: 'car'}"
# Each anchor's box (cx, cy, w, h) in input pixels, and scores for (person, car).
# Anchor 1 overlaps anchor 0 (same class), anchor 2 is anchor 0's box for "car".
# Anchor 0's person score is the mean of the model input, in [0, 1].
BOXES = [[16, 16, 16, 16], [17, 16, 16, 16], [16, 16, 16, 16]]
SCORES = [[0.0, 0.0], [0.6, 0.0], [0.0, 0.4]]


def tiny_yolo_onnx(
    path: Path,
    input_shape: Sequence[int | str] = (1, 3, 32, 32),
    names: str | None = NAMES,
    output: npt.NDArray[np.float32] | None = None,
) -> str:
    """A (1, 4 + 2, 3) YOLOv8-like model whose anchor 0 scores the input's mean."""
    if output is None:
        rows = np.concatenate([np.array(BOXES), np.array(SCORES)], axis=1)
        output = rows.T[None].astype(np.float32)  # (1, 6, 3)
    mask = np.zeros_like(output)
    if output.ndim == 3 and output.shape[1] > 4:
        mask[0, 4, 0] = 1
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=1),
        helper.make_node("Reshape", ["mean", "flat"], ["mean_flat"]),
        helper.make_node("Mul", ["mean_flat", "mask"], ["scaled"]),
        helper.make_node("Add", ["base", "scaled"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_yolo",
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
