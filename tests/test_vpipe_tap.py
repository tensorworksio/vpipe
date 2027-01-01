"""vpipe-tap: a program connects to a running pipeline and gets its frames."""

import json
import os
import socket
import struct
import tempfile
import time
from collections.abc import Iterator
from io import BufferedRWPair
from pathlib import Path
from typing import Any

import pytest

from vpipe import shm_path

from conftest import DETECT, GRAY_RAMP, SINK, TAP, Pipeline, source
from helpers import tiny_detector_onnx


@pytest.fixture
def socket_path() -> Iterator[Path]:
    # Not in tmp_path, which can be longer than what the address of a socket holds
    with tempfile.TemporaryDirectory(prefix="vpipe_tap_") as folder:
        yield Path(folder) / "tap.sock"


def connect(path: Path) -> BufferedRWPair:
    client = socket.socket(socket.AF_UNIX)
    client.settimeout(60)
    while True:
        try:
            client.connect(os.fspath(path))
            return client.makefile("rwb")
        except (FileNotFoundError, ConnectionRefusedError):
            time.sleep(0.01)


def receive(stream: BufferedRWPair) -> tuple[dict[str, Any], bytes]:
    header, payload = struct.unpack("<II", stream.read(8))
    return json.loads(stream.read(header)), stream.read(payload)


def test_a_client_gets_each_frame_with_its_results(tmp_path: Path, shm_name: str, socket_path: Path) -> None:
    model = tiny_detector_onnx(tmp_path / "tiny.onnx")
    # In real time: the client connects while frames go past
    src = source(shm_name, "--lavfi", GRAY_RAMP, "--frames", "100", "--realtime", "--pool-size", "4")
    detect = [DETECT, "--onnx", model, "--classes", "car"]
    tap = [TAP, "--socket", str(socket_path), "--name", "det"]
    pipeline = Pipeline.start(tmp_path, [src], [detect, tap, [SINK]])

    stream = connect(socket_path)
    hello, _ = receive(stream)
    assert (hello["type"], hello["name"]) == ("hello", "det")
    ask = json.dumps({"type": "subscribe", "frames": True, "max_width": 32}).encode()
    stream.write(struct.pack("<II", len(ask), 0) + ask)
    stream.flush()

    seen = []
    while True:
        header, pixels = receive(stream)
        if header["type"] == "end":
            break
        assert (header["width"], header["height"]) == (32, 24)
        # Every pixel of frame N has the value N: these are the pixels of this line
        assert set(pixels) == {header["frame_id"]}
        assert header["line"]["frame_id"] == header["frame_id"]
        assert header["line"]["detections"][0]["class"] == "car"
        seen.append(header["frame_id"])

    lines = list(pipeline.lines())
    codes = pipeline.wait()
    assert codes == [0, 0, 0, 0], [pipeline.stderr(i) for i in range(4)]
    assert seen
    assert seen == sorted(set(seen))
    ids = [line["frame_id"] for line in lines]
    assert set(seen) <= set(ids)
    assert not shm_path(shm_name).exists()
    assert not socket_path.exists()
