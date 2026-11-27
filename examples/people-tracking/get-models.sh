#!/usr/bin/env bash
# Downloads what the people tracking example needs: the start of four overlapping
# cameras of NVIDIA's PhysicalAI-SmartSpaces scene_046 (MTMC_Tracking_2024), with
# their calibration, into data/ next to this script, and NVIDIA's Re-ID model into
# vpipe's models folder ($VPIPE_MODELS, or ~/.local/share/vpipe/models), where
# --onnx finds models by name. Files already there are kept. The person detector,
# yolo26n.onnx, is exported with Ultralytics: it says how when it is missing.
set -euo pipefail

models=${VPIPE_MODELS:-$HOME/.local/share/vpipe/models}
here=$(cd "$(dirname "$0")" && pwd)
data=$here/data
seconds=120
cameras="0406 0407 0408 0409"

# Hugging Face files are pinned to a commit, so that the example keeps working
scene=https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/d38193be60906679124732a4be9a6516821e2bed/MTMC_Tracking_2024/val/scene_046
reid=https://api.ngc.nvidia.com/v2/models/org/nvidia/team/tao/reidentificationnet/deployable_v1.2/files
reid_file=resnet50_market1501_aicity156.onnx
reid_sha256=0e21d09278508ec835955f422a9fdd3cd59b2a6ecdef98d705f388f33cebac2b

fetch() { # URL FILE
  local url=$1 file=$2
  if [ -s "$file" ]; then
    echo "$file: already there"
    return
  fi
  echo "$file <- $url"
  curl -fL --retry 3 --retry-all-errors -o "$file.part" "$url"
  mv "$file.part" "$file"
}

sha256() { # FILE: its SHA-256, on Linux and macOS
  if command -v sha256sum >/dev/null; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

mkdir -p "$models" "$data"
# The scene (CC BY 4.0): the calibration of its cameras, and the start of each
# one's 13-minute video, read over HTTP by ffmpeg and copied without re-encoding
fetch "$scene/calibration_2025_format.json" "$data/calibration.json"
for cam in $cameras; do
  file=$data/Camera_$cam.mp4
  if [ -s "$file" ]; then
    echo "$file: already there"
    continue
  fi
  echo "$file <- $scene/camera_$cam/video.mp4 (first $seconds s)"
  ffmpeg -v error -y -i "$scene/camera_$cam/video.mp4" -t "$seconds" -c copy \
    -f mp4 "$file.part"
  mv "$file.part" "$file"
done

# NVIDIA's ReIdentificationNet (NGC, "ready for commercial use"): a ResNet50 trained
# on Market-1501 and on the people of the AI City Challenge 2023, most of them
# synthetic like this scene's. Checked against the digest NGC publishes
fetch "$reid?redirect=true&path=$reid_file" "$models/$reid_file"
if [ "$(sha256 "$models/$reid_file")" != "$reid_sha256" ]; then
  echo "$models/$reid_file: unexpected SHA-256, delete it and run again" >&2
  exit 1
fi

# The person detector is exported by Ultralytics (AGPL-3.0), whose export downloads
# PyTorch, so it isn't done here
if [ -s "$models/yolo26n.onnx" ]; then
  echo "$models/yolo26n.onnx: already there"
else
  echo "$models/yolo26n.onnx is missing. Export it with Ultralytics:" >&2
  echo "  (cd \"$models\" && uvx --from ultralytics yolo export model=yolo26n.pt format=onnx nms=False)" >&2
  exit 1
fi
