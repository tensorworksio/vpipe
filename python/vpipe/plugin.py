import os
import sys
from typing import Any

import numpy as np
import numpy.typing as npt
import orjson

from ._core import PyShmArena

Frame = npt.NDArray[np.uint8]
Meta = dict[str, Any]


class VPipePlugin:
    def __init__(self) -> None:
        self._arenas: dict[str, PyShmArena] = {}

    def _get_zero_copy_array(self, mem_info: dict[str, Any]) -> Frame:
        shm_name = mem_info["shm_name"]
        h, w, c = mem_info["shape"]
        frame_bytes = h * w * c

        # Opens and mmaps the /dev/shm arena only once, on the first frame
        if shm_name not in self._arenas:
            self._arenas[shm_name] = PyShmArena.open(shm_name)

        arena = self._arenas[shm_name]
        if frame_bytes != arena.frame_bytes:
            raise ValueError(
                f"shape {[h, w, c]} needs {frame_bytes} bytes, "
                f"but the slots of {shm_name} hold {arena.frame_bytes}"
            )
        # Read-only view straight on the slot (zero copy). The buffer keeps the arena
        # mapped for as long as the view exists, and NumPy refuses writes to it.
        buf = arena.slot_buffer(mem_info["slot_id"])
        frame: Frame = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, c)
        return frame

    def process_frame(self, frame: Frame, meta: Meta) -> Meta:
        """Override in your plugins (e.g. YOLO, Re-ID, OCR)"""
        return meta

    def run(self) -> None:
        # Protects the JSONL pipe: redirects every standard print() to stderr
        real_stdout_fd = os.dup(1)
        os.dup2(2, 1)
        pipe_out = os.fdopen(real_stdout_fd, "wb", buffering=0)

        for raw_line in sys.stdin.buffer:
            if not raw_line.strip():
                continue
            meta = orjson.loads(raw_line)
            frame_view = self._get_zero_copy_array(meta["memory"])

            # Runs the plugin logic (read-only access to frame_view)
            updated_meta = self.process_frame(frame_view, meta)

            pipe_out.write(orjson.dumps(updated_meta) + b"\n")
