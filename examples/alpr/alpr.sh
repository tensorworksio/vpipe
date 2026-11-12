#!/usr/bin/env bash
# Reads the license plates of the vehicles of a video file or a webcam, shows them in
# a window, and prints the vehicles of each frame whose plate was read, as JSON lines.
# Run ./get-models.sh first.
#
#   ./alpr.sh paris.mp4
#   ./alpr.sh /dev/video0        # a webcam (Linux; 0 on macOS)
#   ./alpr.sh paris.mp4 --out plates.mp4 -- -c:v libx264 -pix_fmt yuv420p
#
# The options after the input go to vpipe-view: --out records the frames instead of
# showing them.
set -euo pipefail

input=${1:?usage: alpr.sh VIDEO|DEVICE [vpipe-view options]}
shift
case $input in
  /dev/video* | [0-9]) source_args=(--device "$input") ;;
  *) source_args=(--video "$input") ;;
esac

vehicles=car,truck,bus,motorcycle
vpipe-source "${source_args[@]}" \
  | vpipe-detect --onnx yolo26n.onnx --conf 0.1 --classes "$vehicles" \
  | vpipe-detect --onnx alpr_26n.onnx --conf 0.1 \
  | vpipe-track --attach "License_Plate:$vehicles" \
  | vpipe-ocr --onnx cct_s_v2_global.onnx --classes License_Plate --min-width 40 \
      --alphabet 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_ --pad _ \
  | vpipe-view ${1+"$@"} \
  | vpipe-sink \
  | jq -c --unbuffered '.detections as $all | {frame_id, vehicles: [$all[]
      | select(.track_id != null and .parent_track_id != null and .attributes.text)
      | . as $plate | $all[] | select(.track_id == $plate.parent_track_id)
      | {track_id, class, plate: $plate.attributes.text,
         score: $plate.attributes.text_score}]}
      | select(.vehicles != [])'
