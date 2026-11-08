"""Non-maximum suppression, for detectors that don't run it in their graph."""

import numpy as np
import numpy.typing as npt


def nms(rows: npt.NDArray[np.float32], iou: float) -> npt.NDArray[np.intp]:
    """The rows to keep among (N, 6) rows of x1, y1, x2, y2, score, class.

    A row is dropped when it overlaps a better-scored row of the same class by more
    than `iou` (intersection over union). Returns the indices of the kept rows, best
    score first, like Ultralytics' NMS (torchvision's `batched_nms`).
    """
    boxes = rows[:, :4].astype(np.float64)
    # Shifts each class to its own region of the plane, so that boxes of different
    # classes never overlap: one pass then handles every class
    boxes += (rows[:, 5:6] * (boxes.max(initial=0) + 1)).astype(np.float64)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    # A stable sort keeps the model's order between equal scores
    order = np.argsort(-rows[:, 4], kind="stable")
    keep: list[int] = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        x1 = np.maximum(boxes[best, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[best, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[best, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[best, 3], boxes[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        union = areas[best] + areas[rest] - inter
        overlap = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[overlap <= iou]
    return np.array(keep, dtype=np.intp)
