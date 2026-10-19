import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass

import pytest

from vpipe import PyShmArena

SHAPE = (64, 64, 3)
FRAME_BYTES = SHAPE[0] * SHAPE[1] * SHAPE[2]
NUM_SLOTS = 4


@dataclass
class Arena:
    name: str
    arena: PyShmArena
    num_slots: int = NUM_SLOTS
    frame_bytes: int = FRAME_BYTES

    def memory(self, slot_id: int) -> dict[str, object]:
        """The `memory` field of a JSONL line pointing at `slot_id`."""
        return {
            "shm_name": self.name,
            "slot_id": slot_id,
            "num_slots": self.num_slots,
            "shape": list(SHAPE),
        }


@pytest.fixture
def shm_name() -> Iterator[str]:
    """A unique `/vpipe_test_*` arena name, removed from /dev/shm after the test."""
    name = f"/vpipe_test_{uuid.uuid4().hex}"
    try:
        yield name
    finally:
        path = f"/dev/shm/{name.lstrip('/')}"
        if os.path.exists(path):
            os.unlink(path)


@pytest.fixture
def arena(shm_name: str) -> Arena:
    """A freshly created 4-slot arena of 64x64x3 frames."""
    return Arena(shm_name, PyShmArena.create(shm_name, NUM_SLOTS, FRAME_BYTES))
