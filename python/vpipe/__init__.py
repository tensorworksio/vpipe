from importlib import metadata as _metadata

from ._core import (
    LAYOUT_VERSION,
    NO_FRAME,
    VPIPE_VERSION,
    PyShmArena,
    StaleFrameError,
    shm_dir,
    shm_path,
)
from .models import (
    class_names,
    find_model,
    model_arg,
    models_dir,
    onnx_metadata,
    read_labels,
)
from .plugin import Frame, Meta, VPipePlugin
from .protocol import Detection, ProtocolError, check_detection

# The release of the installed package (0.1.0)
__version__ = _metadata.version("vpipe")

__all__ = [
    "LAYOUT_VERSION",
    "NO_FRAME",
    "VPIPE_VERSION",
    "Detection",
    "Frame",
    "Meta",
    "ProtocolError",
    "PyShmArena",
    "StaleFrameError",
    "VPipePlugin",
    "__version__",
    "check_detection",
    "class_names",
    "find_model",
    "model_arg",
    "models_dir",
    "onnx_metadata",
    "read_labels",
    "shm_dir",
    "shm_path",
]
