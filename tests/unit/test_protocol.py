from pathlib import Path
from typing import Any

import orjson
import pytest

from vpipe import VPIPE_VERSION, ProtocolError, check_detection, check_event
from vpipe.protocol import check_line

# Shared with the Rust tests (crates/vpipe-cli/src/protocol.rs)
FIXTURES = Path(__file__).parents[1] / "fixtures"
LINES = orjson.loads((FIXTURES / "lines.json").read_bytes())


def test_the_version_matches_libvpipe_shm() -> None:
    # The version of the fixtures, too
    assert VPIPE_VERSION == "1.1"


@pytest.mark.parametrize("line", LINES["valid"])
def test_valid_lines_are_accepted(line: dict[str, Any]) -> None:
    check_line(line)


@pytest.mark.parametrize("case", LINES["invalid"], ids=lambda case: case["error"])
def test_invalid_lines_are_rejected_with_the_rust_message(
    case: dict[str, Any],
) -> None:
    with pytest.raises(ProtocolError) as error:
        check_line(case["line"])
    assert str(error.value) == case["error"]


DETECTIONS = orjson.loads((FIXTURES / "detections.json").read_bytes())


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


EVENTS = orjson.loads((FIXTURES / "events.json").read_bytes())


@pytest.mark.parametrize("event", EVENTS["valid"], ids=lambda event: event["event"])
def test_valid_events_are_accepted(event: dict[str, Any]) -> None:
    assert check_event(event) is event


@pytest.mark.parametrize("case", EVENTS["invalid"], ids=lambda case: case["error"])
def test_invalid_events_are_rejected(case: dict[str, Any]) -> None:
    with pytest.raises(ProtocolError) as error:
        check_event(case["line"])
    assert str(error.value) == case["error"]
