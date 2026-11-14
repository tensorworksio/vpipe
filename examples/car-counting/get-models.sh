#!/usr/bin/env bash
# Downloads the sample video of the car counting example next to this script, and
# checks that the vehicle detector, yolo26n.onnx, is in vpipe's models folder
# ($VPIPE_MODELS, or ~/.local/share/vpipe/models), where --onnx finds it by name. It
# is exported with Ultralytics: the script says how when it's missing. Files already
# there are kept.
set -euo pipefail

models=${VPIPE_MODELS:-$HOME/.local/share/vpipe/models}
here=$(cd "$(dirname "$0")" && pwd)

# Pinned to a commit, so that the example keeps counting the same video
video=https://huggingface.co/0xnu/european-license-plate-recognition/resolve/1de419af2ea28347250044557feca718a7ed46ed/examples

# 10 s of a street in Paris, 1080p (MIT repository)
if [ -s "$here/paris.mp4" ]; then
  echo "$here/paris.mp4: already there"
else
  echo "$here/paris.mp4 <- $video/paris_la_grande_arche.mp4"
  curl -fL --retry 3 --retry-all-errors -o "$here/paris.mp4.part" \
    "$video/paris_la_grande_arche.mp4"
  mv "$here/paris.mp4.part" "$here/paris.mp4"
fi

# Vehicle detector: YOLO26n trained on COCO, exported by Ultralytics (AGPL-3.0). Its
# export downloads PyTorch, so it isn't done here
if [ -s "$models/yolo26n.onnx" ]; then
  echo "$models/yolo26n.onnx: already there"
else
  echo "$models/yolo26n.onnx is missing. Export it with Ultralytics:" >&2
  echo "  mkdir -p $models && cd $models && uvx --from ultralytics yolo export model=yolo26n.pt format=onnx nms=False" >&2
  exit 1
fi
