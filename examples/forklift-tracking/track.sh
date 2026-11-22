#!/usr/bin/env bash
# Tracks the forklifts and the people that three overlapping cameras of a warehouse
# see, on its floor: one id per object, the same in every camera, kept while the
# forklift drives where no camera detects it. Each detection of a tracked class
# gets "world": [x, y], in meters, and a track_id shared by every camera, which
# vpipe-view shows in its labels. The videos, calibration and map come from
# NVIDIA's PhysicalAI-SmartSpaces (Warehouse_018): get-models.sh downloads them.
#
#   ./track.sh                                                   # a window per camera
#   ./track.sh --out cam0.mp4 -- -c:v libx264 -pix_fmt yuv420p    # records the first one
#   REVIEW=review.mp4 ./track.sh                                 # a video to check the ids
#
# REVIEW=FILE shows no window: at the end, review.py writes FILE, a video with the
# three cameras in a column and the scene's map beside them, the ids in color. The
# options go to vpipe-view, and the lines of vpipe-sink to stdout. FPS (default 5)
# is the frame rate each camera is read at.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
data=$here/data
fps=${FPS:-5}
# Where the cameras detect objects: the room, and the lit entrance of the loading
# bay. Deeper in the bay, the forklift is too dark to detect
floor=-10,-21,15.5,0
# Tinygrad searches the fastest GPU kernels of each model, once, and caches them:
# the two detectors then keep up with 3 cameras at 5 fps, where they would run at a
# third of it. The first run takes about half an hour, the next ones start in about
# a minute and a half. JITBEAM=0 turns it off
export JITBEAM=${JITBEAM:-2}

if [ -n "${REVIEW:-}" ]; then
  view=(cat)
  review=(uv run --quiet --script "$here/review.py" "$REVIEW"
    "$data/calibration.json" "$data/map.png" --fps "$fps" --floor "$floor")
  # Top to bottom, like on the map
  for cam in 2 0 1; do
    review+=(--camera "Camera_000$cam=$data/Camera_000$cam.mp4")
  done
else
  view=(vpipe-view ${1+"$@"})
  review=(cat)
fi

# The three cameras feed one pipeline, each in an arena named after its camera in
# calibration.json, for vpipe-track. The subshell becomes the last source (exec):
# it must not hold the pipe open itself, since vpipe-track keeps its last lines
# until the end of its input, and a source waits for its slots before exiting.
# People come from yolo26n (COCO), and forklifts from a forklift detector: its own
# person class finds fewer of them. Both are exported with a variable batch, and each
# runs a frame of every camera at once: --batch 3, compiled before the first frame
# (without it, vpipe-detect would compile a batch of 1 first, then one of 3 when it
# has seen the three cameras)
(
  vpipe-source --video "$data/Camera_0000.mp4" --shm /Camera_0000 --fps "$fps" &
  vpipe-source --video "$data/Camera_0001.mp4" --shm /Camera_0001 --fps "$fps" &
  exec vpipe-source --video "$data/Camera_0002.mp4" --shm /Camera_0002 --fps "$fps"
) | vpipe-detect --onnx yolo26n_dynamic.onnx --batch 3 --classes person \
  | vpipe-detect --onnx forklift_yolov8m_dynamic.onnx --batch 3 --classes forklift \
  | vpipe-track --calibration "$data/calibration.json" \
      --height forklift=2.0,person=1.8 --sigma forklift=0.8,person=0.3 \
      --floor "$floor" \
  | "${view[@]}" \
  | vpipe-sink \
  | "${review[@]}"
