from pathlib import Path
from typing import Any

import orjson
import pytest

from vpipe import VPIPE_VERSION, ProtocolError, check_detection
from vpipe.protocol import check_line


def _line(**memory: Any) -> dict[str, Any]:
    return {
        "vpipe_version": VPIPE_VERSION,
        "frame_id": 3,
        "memory": {"shm_name": "/vpipe_cam1", "slot_id": 2, "shape": [48, 64, 3]}
        | memory,
    }


def test_a_line_written_by_vpipe_source_is_accepted() -> None:
    check_line(
        _line(type="posix_shm", num_slots=4, dtype="uint8", layout="HWC", color="RGB")
    )


def test_optional_fields_may_be_missing() -> None:
    line = _line()
    del line["vpipe_version"]
    check_line(line)


def test_the_version_matches_libvpipe_shm() -> None:
    assert VPIPE_VERSION == "1.1"


@pytest.mark.parametrize("version", ["1.0", "2.1", "1.1.0", 1.1])
def test_another_protocol_version_is_rejected(version: object) -> None:
    line = _line()
    line["vpipe_version"] = version
    with pytest.raises(ProtocolError, match="vpipe_version .* is not supported"):
        check_line(line)


def test_a_line_without_memory_is_rejected() -> None:
    with pytest.raises(ProtocolError, match="memory is missing"):
        check_line({"frame_id": 1})
    with pytest.raises(ProtocolError, match="memory is missing"):
        check_line({"memory": [1, 2]})


@pytest.mark.parametrize(
    ("memory", "error"),
    [
        ({"shm_name": None}, "memory.shm_name"),
        ({"slot_id": -1}, "memory.slot_id"),
        ({"slot_id": "2"}, "memory.slot_id"),
        ({"slot_id": True}, "memory.slot_id"),
        ({"shape": [48, 64]}, "memory.shape"),
        ({"shape": [48, 0, 3]}, "memory.shape"),
        ({"shape": "48x64x3"}, "memory.shape"),
    ],
)
def test_bad_memory_fields_are_rejected(memory: dict[str, Any], error: str) -> None:
    with pytest.raises(ProtocolError, match=error):
        check_line(_line(**memory))


@pytest.mark.parametrize(
    ("field", "value"),
    [("type", "cuda_ipc"), ("dtype", "float32"), ("layout", "CHW"), ("color", "NV12")],
)
def test_unknown_pixel_formats_are_rejected(field: str, value: str) -> None:
    with pytest.raises(ProtocolError, match=f"memory.{field} '{value}'"):
        check_line(_line(**{field: value}))


# Shared with the Rust tests (crates/vpipe-cli/src/protocol.rs)
DETECTIONS = orjson.loads(
    (Path(__file__).parents[1] / "fixtures" / "detections.json").read_bytes()
)


@pytest.mark.parametrize("detection", DETECTIONS["valid"])
def test_valid_detections_are_accepted(detection: dict[str, Any]) -> None:
    assert check_detection(detection) is detection


@pytest.mark.parametrize(
    "case", DETECTIONS["invalid"], ids=lambda case: str(case["detection"])
)
def test_invalid_detections_are_rejected_with_the_rust_message(
    case: dict[str, Any],
) -> None:
    with pytest.raises(ProtocolError) as error:
        check_detection(case["detection"])
    assert str(error.value) == case["error"]
