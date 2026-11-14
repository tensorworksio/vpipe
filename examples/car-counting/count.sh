#!/usr/bin/env bash
# Counts the vehicles of a video file or a webcam that cross the line of cars.toml,
# shows them in a window with the line drawn, and prints one JSON line per vehicle
# counted, with the totals so far. Run ./get-models.sh first.
#
#   ./count.sh paris.mp4
#   PLACES=webcam.toml ./count.sh /dev/video0    # a webcam (Linux; 0 on macOS)
#   ./count.sh paris.mp4 --out cars.mp4 -- -c:v libx264 -pix_fmt yuv420p
#
# PLACES is the file of lines and zones to count on (cars.toml by default). The
# options after the input go to vpipe-view: --out records the frames instead of
# showing them.
set -euo pipefail

input=${1:?usage: count.sh VIDEO|DEVICE [vpipe-view options]}
shift
here=$(cd "$(dirname "$0")" && pwd)
places=${PLACES:-$here/cars.toml}
case $input in
  /dev/video* | [0-9]) source_args=(--device "$input") ;;
  *) source_args=(--video "$input") ;;
esac
# events.py needs Python 3.11 or later: uv picks one
events=(uv run --quiet --script "$here/events.py")

# The lines and zones of the file, drawn by vpipe-view: one word per option
draw_args=$("${events[@]}" --draw-args "$places")
read -r -a draw <<< "$draw_args"

vpipe-source "${source_args[@]}" \
  | vpipe-detect --onnx yolo26n.onnx --conf 0.1 --classes car,truck,bus,motorcycle \
  | vpipe-track \
  | vpipe-view ${draw[@]+"${draw[@]}"} ${1+"$@"} \
  | vpipe-sink \
  | "${events[@]}" "$places" \
  | jq -n -c --unbuffered 'foreach (inputs | select(.event == "line_cross")) as $e ({};
      .[$e.line][$e.direction][$e.class] += 1;
      {at_s: (($e.pts_ns // 0) / 1e9), track_id: $e.track_id, class: $e.class,
       line: $e.line, direction: $e.direction, totals: .[$e.line]})'
