#!/usr/bin/env bash
# Downloads what the red-light example needs: the traffic light classifier and its
# labels, and the plate detector and OCR, into vpipe's models folder ($VPIPE_MODELS,
# or ~/.local/share/vpipe/models), where --onnx and --labels find them by name, and a
# sample video next to this script. Files already there are kept. The vehicle
# detector, yolo26n.onnx, is exported with Ultralytics: it says how when it's
# missing.
set -euo pipefail

models=${VPIPE_MODELS:-$HOME/.local/share/vpipe/models}
here=$(cd "$(dirname "$0")" && pwd)

# Autoware's traffic light classifier, pinned to the commit of its v4.0 tag
autoware=https://huggingface.co/AutowareFoundation/traffic_light_classifier/resolve/e17bc9873938b55f5fe8a19441b8ca1b27caca3c
# The plate models of the ALPR example: Hugging Face files pinned to a commit, and
# the assets of fast-plate-ocr's arg-plates release
# (https://github.com/ankandrew/fast-plate-ocr/releases/tag/arg-plates), through
# GitHub's API, which answers when the release's download links time out
plates=https://huggingface.co/ishaqinu/yolo26n-license-plate-detection/resolve/b9162ec575eae48a1c3c3d42cd24e87fea83214b
ocr=https://api.github.com/repos/ankandrew/fast-plate-ocr/releases/assets
# A public Kaggle dataset, version 1: its API sends one file of it as a zip, with no
# account, to a client that names itself
kaggle=https://www.kaggle.com/api/v1/datasets/download/farzadnekouei/license-plate-recognition-for-red-light-violation

fetch() { # URL FILE [CURL OPTION...]
  local url=$1 file=$2
  shift 2
  if [ -s "$file" ]; then
    echo "$file: already there"
    return
  fi
  echo "$file <- $url"
  curl -fL --retry 3 --retry-all-errors -o "$file.part" ${1+"$@"} "$url"
  mv "$file.part" "$file"
}

mkdir -p "$models"
# Traffic light classifier: MobileNetV2, 11 states, batch of 1 (Apache-2.0)
fetch "$autoware/traffic_light_classifier_mobilenetv2_batch_1.onnx" \
  "$models/traffic_light_classifier_mobilenetv2_batch_1.onnx"
fetch "$autoware/lamp_labels.txt" "$models/lamp_labels.txt"
# License plate detector: YOLO26n trained on license plates (AGPL-3.0)
fetch "$plates/alpr_26n.onnx" "$models/alpr_26n.onnx"
# Plate OCR: fast-plate-ocr's cct_s_v2_global (MIT repository)
fetch "$ocr/373528983" "$models/cct_s_v2_global.onnx" -H "Accept: application/octet-stream"

# 27 s of a street in Hong Kong at night, with a traffic light drawn in its corner
if [ -s "$here/hongkong.mp4" ]; then
  echo "$here/hongkong.mp4: already there"
else
  fetch "$kaggle/traffic_video_modified.mp4?datasetVersionNumber=1" \
    "$here/hongkong.zip" -A vpipe-example
  unzip -p "$here/hongkong.zip" traffic_video_modified.mp4 > "$here/hongkong.mp4.part"
  mv "$here/hongkong.mp4.part" "$here/hongkong.mp4"
  rm "$here/hongkong.zip"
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
