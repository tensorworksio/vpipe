"""A vpipe plugin: adds the mean brightness of each frame to its line."""

import argparse

from vpipe import Frame, Meta, VPipePlugin


class BrightnessPlugin(VPipePlugin):
    """Adds the mean brightness of each frame (0-255) as `brightness`.

    With --min, drops the frames darker than that.
    """

    def __init__(self, min_brightness: float = 0.0) -> None:
        super().__init__()
        self.min_brightness = min_brightness

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--min",
            type=float,
            default=0.0,
            help="drop the frames darker than this (default: keep them all)",
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "BrightnessPlugin":
        return cls(args.min)

    def process_frame(self, frame: Frame, meta: Meta) -> Meta | None:
        # frame: read-only (H, W, 3) uint8 RGB view on shared memory
        brightness = float(frame.mean())
        if brightness < self.min_brightness:
            return None  # dropped: the SDK releases its slot
        meta["brightness"] = brightness
        return meta
