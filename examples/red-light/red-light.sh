#!/usr/bin/env bash
# Reports the vehicles of a video file or a camera that cross the stop line of
# stop.toml, with the state of the traffic light when they do, and shows them in a
# window with the line drawn. Prints one JSON line per crossing, with "red": true
# when the light was red. Run ./get-models.sh first.
#
#   ./red-light.sh hongkong.mp4
#   ./red-light.sh hongkong.mp4 --out red-light.mp4 -- -c:v libx264 -pix_fmt yuv420p
#   LIGHT=0.40,0.10,0.43,0.22 PLACES=camera.toml ./red-light.sh /dev/video0
#
# LIGHT is the traffic light's box, x1,y1,x2,y2 relative to the frame's width and
# height (hongkong.mp4's by default). PLACES is the file of the stop line (stop.toml
# by default). The options after the input go to vpipe-view: --out records the frames
# instead of showing them.
set -euo pipefail

input=${1:?usage: red-light.sh VIDEO|DEVICE [vpipe-view options]}
shift
here=$(cd "$(dirname "$0")" && pwd)
places=${PLACES:-$here/stop.toml}
light=${LIGHT:-0.9115,0.0296,0.9740,0.2964}
case $input in
  /dev/video* | [0-9]) source_args=(--device "$input") ;;
  *) source_args=(--video "$input") ;;
esac
# events.py needs Python 3.11 or later: uv picks one
events=(uv run --quiet --script "$here/events.py")

# The lines of the file, drawn by vpipe-view: one word per option
draw_args=$("${events[@]}" --draw-args "$places")
read -r -a draw <<< "$draw_args"

vpipe-source "${source_args[@]}" \
  | vpipe-detect --onnx yolo26n.onnx --conf 0.1 --classes car,truck,bus,motorcycle \
  | vpipe-classify --onnx traffic_light_classifier_mobilenetv2_batch_1.onnx \
      --labels lamp_labels.txt --mean 123.675,116.28,103.53 --std 58.395,57.12,57.375 \
      --roi "$light:traffic light" --attribute state \
  | vpipe-track \
  | vpipe-view ${draw[@]+"${draw[@]}"} ${1+"$@"} \
  | vpipe-sink \
  | "${events[@]}" "$places" \
  | jq -c --unbuffered 'select(.event == "line_cross")
      | (.context["traffic light"][0].state // "none") as $light
      | {at_s: ((.pts_ns // 0) / 1e9), track_id, class, line, direction,
         light: $light, red: ($light | split(",") | index("red") != null)}'
