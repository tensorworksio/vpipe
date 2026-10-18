import os
import sys
import ctypes
import orjson
import numpy as np
from ._core import PyShmArena

class VPipePlugin:
    def __init__(self):
        self._arenas: dict[str, PyShmArena] = {}

    def _get_zero_copy_array(self, mem_info: dict) -> np.ndarray:
        shm_name = mem_info["shm_name"]
        h, w, c = mem_info["shape"]
        frame_bytes = h * w * c

        # Ouvre et mmap l'arène /dev/shm une seule fois au 1er passage
        if shm_name not in self._arenas:
            self._arenas[shm_name] = PyShmArena.open(
                shm_name, mem_info["num_slots"], frame_bytes
            )

        arena = self._arenas[shm_name]
        ptr_addr = arena.slot_ptr_addr(mem_info["slot_id"])

        # Crée une vue directe sur le pointeur mémoire (0 copie !)
        c_buf = (ctypes.c_uint8 * frame_bytes).from_address(ptr_addr)
        return np.ndarray(shape=(h, w, c), dtype=np.uint8, buffer=c_buf)

    def process_frame(self, frame: np.ndarray, meta: dict) -> dict:
        """À surcharger dans vos plugins (ex: YOLO, Re-ID, OCR)"""
        return meta

    def run(self):
        # Protège le pipe JSONL : redirige tout print() standard vers stderr
        real_stdout_fd = os.dup(1)
        os.dup2(2, 1)
        pipe_out = os.fdopen(real_stdout_fd, "wb", buffering=0)

        for raw_line in sys.stdin.buffer:
            if not raw_line.strip():
                continue
            meta = orjson.loads(raw_line)
            frame_view = self._get_zero_copy_array(meta["memory"])
            
            # Exécute la logique du plugin (lecture seule sur frame_view)
            updated_meta = self.process_frame(frame_view, meta)
            
            pipe_out.write(orjson.dumps(updated_meta) + b"\n")