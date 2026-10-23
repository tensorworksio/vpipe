"""process_frame takes a NumPy frame and a dict: it can be tested without a pipeline."""

import numpy as np
from vpipe_plugin_brightness import BrightnessPlugin

from vpipe import Frame


def _frame(value: int) -> Frame:
    frame = np.full((48, 64, 3), value, dtype=np.uint8)
    frame.flags.writeable = False  # like the frames of a pipeline
    return frame


def test_adds_the_brightness() -> None:
    meta = BrightnessPlugin().process_frame(_frame(100), {"frame_id": 7})

    assert meta == {"frame_id": 7, "brightness": 100.0}


def test_drops_dark_frames() -> None:
    plugin = BrightnessPlugin.from_argv(["--min", "50"])

    assert plugin.process_frame(_frame(10), {}) is None
    assert plugin.process_frame(_frame(60), {}) is not None
