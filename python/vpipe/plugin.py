import os
import sys
from typing import Any, BinaryIO

import numpy as np
import numpy.typing as npt
import orjson

from ._core import PyShmArena
from .protocol import ProtocolError, check_line

Frame = npt.NDArray[np.uint8]
Meta = dict[str, Any]


class VPipePlugin:
    def __init__(self) -> None:
        self._arenas: dict[str, PyShmArena] = {}

    def _get_zero_copy_array(self, mem_info: dict[str, Any]) -> Frame:
        shm_name = mem_info["shm_name"]
        h, w, c = mem_info["shape"]
        frame_bytes = h * w * c

        # Opens and mmaps the arena only once, on the first frame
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

    def process_frame(self, frame: Frame, meta: Meta) -> Meta | None:
        """Override in your plugins (e.g. YOLO, Re-ID, OCR).

        Returns the enriched `meta`, or None to drop the frame: the SDK then
        releases its slot, since no later stage will see the line.
        """
        return meta

    def _log(self, message: str) -> None:
        print(f"{type(self).__name__}: {message}", file=sys.stderr)

    def run(self) -> None:
        """Processes the JSONL lines of stdin until EOF.

        Ctrl+C exits with status 130, and a closed stdout (the next stage exited)
        with status 1, both without a traceback.
        """
        # Protects the JSONL pipe: redirects every standard print() to stderr
        real_stdout_fd = os.dup(1)
        os.dup2(2, 1)
        pipe_out = os.fdopen(real_stdout_fd, "wb")

        try:
            self._process_lines(pipe_out)
            pipe_out.close()
        except KeyboardInterrupt:
            sys.exit(130)
        except BrokenPipeError:
            self._log("stdout closed by the next stage, stopping")
            # The writer flushes what's left of its buffer at exit: send it to
            # /dev/null instead of the broken pipe, which would raise again
            os.dup2(os.open(os.devnull, os.O_WRONLY), real_stdout_fd)
            sys.exit(1)

    def _process_lines(self, pipe_out: BinaryIO) -> None:
        for raw_line in sys.stdin.buffer:
            if not raw_line.strip():
                continue
            meta = orjson.loads(raw_line)
            if not isinstance(meta, dict):
                raise ProtocolError("not a JSON object")
            check_line(meta)
            frame_view = self._get_zero_copy_array(meta["memory"])

            # Runs the plugin logic (read-only access to frame_view)
            updated_meta = self.process_frame(frame_view, meta)
            if updated_meta is None:
                memory = meta["memory"]
                self._arenas[memory["shm_name"]].release_slot(memory["slot_id"])
                continue

            # A buffered write sends the whole line, even a long one, then the flush
            # passes it on at once
            pipe_out.write(orjson.dumps(updated_meta) + b"\n")
            pipe_out.flush()
