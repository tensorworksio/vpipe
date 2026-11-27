#!/usr/bin/env bash
# Tracks the people that four overlapping cameras of a warehouse see, on its floor,
# with how they look: one id per person, the same in every camera, kept when
# people cross, walk side by side, or leave and come back. Each person gets
# "world": [x, y], in meters, a track_id shared by every camera, which vpipe-view
# shows in its labels, and the Re-ID embedding that vpipe-track compares. The
# videos and calibration come from NVIDIA's PhysicalAI-SmartSpaces (scene_046):
# get-models.sh downloads them.
#
#   ./track.sh                                                   # a window per camera
#   ./track.sh --out cam.mp4 -- -c:v libx264 -pix_fmt yuv420p     # records the first one
#   REVIEW=review.mp4 ./track.sh                                 # a video to check the ids
#   REID=0 ./track.sh                                            # without Re-ID, to compare
#
# REVIEW=FILE shows no window: at the end, review.py writes FILE, a video with the
# four cameras in a column and the floor beside them, the ids in color. The options
# go to vpipe-view, and the lines of vpipe-sink to stdout. FPS (default 5) is the
# frame rate each camera is read at.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
data=$here/data
fps=${FPS:-5}
cameras="0406 0407 0408 0409"
# Tinygrad searches the fastest GPU kernels of each model, once, and caches them.
# JITBEAM=0 turns it off
export JITBEAM=${JITBEAM:-2}

if [ -n "${REVIEW:-}" ]; then
  view=(cat)
  review=(uv run --quiet --script "$here/review.py" "$REVIEW"
    "$data/calibration.json" --fps "$fps")
  for cam in $cameras; do
    review+=(--camera "Camera_$cam=$data/Camera_$cam.mp4")
  done
else
  view=(vpipe-view ${1+"$@"})
  review=(cat)
fi

# Without Re-ID, the tracks follow the places of the people only
if [ "${REID:-1}" = 0 ]; then
  reid=(cat)
  track_reid=()
else
  reid=(vpipe-reid --onnx resnet50_market1501_aicity156.onnx --on person)
  track_reid=(--reid)
fi

# The four cameras feed one pipeline, each in an arena named after its camera in
# calibration.json, for vpipe-track. The subshell becomes the last source (exec):
# it must not hold the pipe open itself, since vpipe-track keeps its last lines
# until the end of its input, and a source waits for its slots before exiting.
(
  vpipe-source --video "$data/Camera_0406.mp4" --shm /Camera_0406 --fps "$fps" &
  vpipe-source --video "$data/Camera_0407.mp4" --shm /Camera_0407 --fps "$fps" &
  vpipe-source --video "$data/Camera_0408.mp4" --shm /Camera_0408 --fps "$fps" &
  exec vpipe-source --video "$data/Camera_0409.mp4" --shm /Camera_0409 --fps "$fps"
) | vpipe-detect --onnx yolo26n.onnx --classes person \
  | "${reid[@]}" \
  | vpipe-track --calibration "$data/calibration.json" \
      --height person=1.8 --sigma person=0.3 ${track_reid[@]+"${track_reid[@]}"} \
  | "${view[@]}" \
  | vpipe-sink \
  | "${review[@]}"
