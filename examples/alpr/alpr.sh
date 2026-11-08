#!/usr/bin/env bash
# Reads the license plates of a video file or a webcam, shows them in a window, and
# prints the tracked plates of each frame as JSON lines. Run ./get-models.sh first.
#
#   ./alpr.sh paris.mp4
#   ./alpr.sh /dev/video0        # a webcam (Linux; 0 on macOS)
#   ./alpr.sh paris.mp4 --out plates.mp4 --fps 30 -- -c:v libx264 -pix_fmt yuv420p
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

vpipe-source "${source_args[@]}" \
  | vpipe-detect --onnx alpr_26n.onnx --conf 0.1 \
  | vpipe-track \
  | vpipe-ocr --onnx cct_s_v2_global.onnx --classes License_Plate --min-width 40 \
      --alphabet 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_ --pad _ \
  | vpipe-view ${1+"$@"} \
  | vpipe-sink \
  | jq -c --unbuffered '{frame_id, plates: [.detections[]
      | select(.track_id != null and .attributes.text)
      | {track_id, text: .attributes.text, score: .attributes.text_score}]}
      | select(.plates != [])'
