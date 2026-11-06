"""vpipe-view: the detections drawn on the frames, recorded with --out."""

import subprocess
from pathlib import Path

import numpy as np

from vpipe import shm_path

from conftest import (
    DETECT,
    GRAY_RAMP,
    SINK,
    VIEW,
    run_pipeline,
    source,
)
from helpers import tiny_detector_onnx


def test_vpipe_view_records_the_detections_drawn_on_the_frames(
    tmp_path: Path, shm_name: str
) -> None:
    model = tiny_detector_onnx(tmp_path / "tiny.onnx")
    video = tmp_path / "view.mkv"
    src = source(shm_name, "--lavfi", GRAY_RAMP, "--frames", "30", "--pool-size", "4")
    detect = [DETECT, "--onnx", model, "--classes", "car"]
    # Lossless, to compare pixels
    view = [VIEW, "--out", str(video), "--", "-c:v", "ffv1"]
    lines, codes, pipeline = run_pipeline(tmp_path, [src], [detect, view, [SINK]])

    assert codes == [0, 0, 0, 0], [pipeline.stderr(i) for i in range(4)]
    assert [line["frame_id"] for line in lines] == list(range(30))
    assert all(line["detections"][0]["class"] == "car" for line in lines)
    assert not shm_path(shm_name).exists()

    decoded = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video)]
        + ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        check=True,
        capture_output=True,
    ).stdout
    frames = np.frombuffer(decoded, dtype=np.uint8).reshape(-1, 48, 64, 3)
    # A recording keeps every frame
    assert len(frames) == 30
    # The car's box covers pixels 16..47 x 8..39, with a 1-pixel outline
    box_color = frames[0, 39, 30]
    for n, frame in enumerate(frames):
        assert (frame[39, 16:48] == box_color).all(), f"bottom edge of frame {n}"
        assert (frame[20:39, 16] == box_color).all(), f"left edge of frame {n}"
        # Inside and outside the box, the frame's own pixels: gray level n
        assert (frame[20:39, 17:47] == n).all(), f"inside of frame {n}"
        assert (frame[40:, :] == n).all(), f"below frame {n}"
    assert not (box_color == frames[0, 45, 0]).all()
