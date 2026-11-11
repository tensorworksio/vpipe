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


def test_a_recording_with_skipped_frames_keeps_the_timing_of_its_input(
    tmp_path: Path, shm_name: str
) -> None:
    # A still scene: one new image per second, which mpdecimate keeps once
    still = "testsrc2=size=64x48:rate=1:duration=4,fps=25"
    video = tmp_path / "still.mkv"
    src = source(shm_name, "--lavfi", still, "--vf", "mpdecimate", "--pool-size", "4")
    view = [VIEW, "--out", str(video), "--", "-c:v", "ffv1"]
    lines, codes, pipeline = run_pipeline(tmp_path, [src], [view, [SINK]])

    assert codes == [0, 0, 0], [pipeline.stderr(i) for i in range(3)]
    assert [line["pts_ns"] for line in lines] == [n * 1_000_000_000 for n in range(4)]
    assert not shm_path(shm_name).exists()

    # Each frame at its time in the input, instead of 1/25 s after the previous one
    times = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "frame=pts_time"]
        + ["-of", "csv=p=0", str(video)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert [float(t) for t in times] == [0.0, 1.0, 2.0, 3.0]
