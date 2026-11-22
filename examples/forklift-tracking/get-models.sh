#!/usr/bin/env bash
# Downloads what the forklift tracking example needs: 65 s of the three cameras of
# NVIDIA's PhysicalAI-SmartSpaces scene Warehouse_018, with its calibration and map,
# into data/ next to this script, and the forklift detector's PyTorch weights into
# vpipe's models folder ($VPIPE_MODELS, or ~/.local/share/vpipe/models), where --onnx
# finds models by name. Files already there are kept. The detectors are exported to
# ONNX with Ultralytics: it says how when one is missing.
set -euo pipefail

models=${VPIPE_MODELS:-$HOME/.local/share/vpipe/models}
here=$(cd "$(dirname "$0")" && pwd)
data=$here/data
seconds=65

# Hugging Face files are pinned to a commit, so that the example keeps working
scene=https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/d38193be60906679124732a4be9a6516821e2bed/MTMC_Tracking_2026/train/Warehouse_018
forklift=https://huggingface.co/keremberke/yolov8m-forklift-detection/resolve/6ec7a4f19deca016c4f6f5d87b8e90b98b5ec415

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

mkdir -p "$models" "$data"
# The scene (CC BY 4.0): its calibration, its map, and the start of each camera's
# 5-minute video, read over HTTP by ffmpeg and copied without re-encoding
fetch "$scene/calibration.json" "$data/calibration.json"
fetch "$scene/map.png" "$data/map.png"
for cam in 0 1 2; do
  file=$data/Camera_000$cam.mp4
  if [ -s "$file" ]; then
    echo "$file: already there"
    continue
  fi
  echo "$file <- $scene/videos/Camera_000$cam.mp4 (first $seconds s)"
  ffmpeg -v error -y -i "$scene/videos/Camera_000$cam.mp4" -t "$seconds" -c copy \
    -f mp4 "$file.part"
  mv "$file.part" "$file"
done

# Forklift detector: YOLOv8m trained on a forklift dataset (CC BY 4.0) with
# Ultralytics, classes forklift and person
fetch "$forklift/best.pt" "$models/forklift_yolov8m.pt"

# Both detectors are exported by Ultralytics (AGPL-3.0), whose export downloads
# PyTorch, so it isn't done here. They are exported with a variable batch
# (dynamic=True), so that vpipe-detect runs a frame of each camera at once, under
# names of their own: other examples use yolo26n.onnx with a batch of 1
missing=0
if [ -s "$models/yolo26n_dynamic.onnx" ]; then
  echo "$models/yolo26n_dynamic.onnx: already there"
else
  echo "$models/yolo26n_dynamic.onnx is missing. Export it with Ultralytics:" >&2
  echo "  (cd \"\$(mktemp -d)\" && uvx --from ultralytics yolo export model=yolo26n.pt format=onnx nms=False dynamic=True && mv yolo26n.onnx \"$models/yolo26n_dynamic.onnx\")" >&2
  missing=1
fi
if [ -s "$models/forklift_yolov8m_dynamic.onnx" ]; then
  echo "$models/forklift_yolov8m_dynamic.onnx: already there"
else
  echo "$models/forklift_yolov8m_dynamic.onnx is missing. Export it with Ultralytics:" >&2
  echo "  (cd \"\$(mktemp -d)\" && cp \"$models/forklift_yolov8m.pt\" . && uvx --from ultralytics yolo export model=forklift_yolov8m.pt format=onnx dynamic=True && mv forklift_yolov8m.onnx \"$models/forklift_yolov8m_dynamic.onnx\")" >&2
  missing=1
fi
exit "$missing"
