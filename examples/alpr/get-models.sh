#!/usr/bin/env bash
# Downloads what the ALPR example needs: its plate models into vpipe's models folder
# ($VPIPE_MODELS, or ~/.local/share/vpipe/models), where --onnx finds them by name,
# and a sample video next to this script. Files already there are kept. The vehicle
# detector, yolo26n.onnx, is exported with Ultralytics: it says how when it's missing.
set -euo pipefail

models=${VPIPE_MODELS:-$HOME/.local/share/vpipe/models}
here=$(cd "$(dirname "$0")" && pwd)

# Hugging Face files are pinned to a commit, so that the example keeps working
plates=https://huggingface.co/ishaqinu/yolo26n-license-plate-detection/resolve/b9162ec575eae48a1c3c3d42cd24e87fea83214b
video=https://huggingface.co/0xnu/european-license-plate-recognition/resolve/1de419af2ea28347250044557feca718a7ed46ed/examples
# The assets of fast-plate-ocr's arg-plates release
# (https://github.com/ankandrew/fast-plate-ocr/releases/tag/arg-plates), through
# GitHub's API, which answers when the release's download links time out
ocr=https://api.github.com/repos/ankandrew/fast-plate-ocr/releases/assets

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
# License plate detector: YOLO26n trained on license plates (AGPL-3.0)
fetch "$plates/alpr_26n.onnx" "$models/alpr_26n.onnx"
# Plate OCR: fast-plate-ocr's cct_s_v2_global, and its alphabet (MIT repository)
asset=(-H "Accept: application/octet-stream")
fetch "$ocr/373528983" "$models/cct_s_v2_global.onnx" "${asset[@]}"
fetch "$ocr/373528962" "$models/cct_s_v2_global_plate_config.yaml" "${asset[@]}"
# 10 s of a street in Paris, 1080p (MIT repository)
fetch "$video/paris_la_grande_arche.mp4" "$here/paris.mp4"

# Vehicle detector: YOLO26n trained on COCO, exported by Ultralytics (AGPL-3.0). Its
# export downloads PyTorch, so it isn't done here
if [ -s "$models/yolo26n.onnx" ]; then
  echo "$models/yolo26n.onnx: already there"
else
  echo "$models/yolo26n.onnx is missing. Export it with Ultralytics:" >&2
  echo "  cd $models && uvx --from ultralytics yolo export model=yolo26n.pt format=onnx nms=False" >&2
  exit 1
fi
