# ALPR — Reading license plates

Reads the license plates of a video file or a webcam, with vpipe's generic stages and two pretrained ONNX models downloaded as published. None of it is specific to plates: a detector boxes them, a tracker follows each one across frames, and an OCR model reads the text inside the boxes.

```mermaid
flowchart LR
    SRC["vpipe-source<br/>video or webcam"] --> DET["vpipe-detect<br/>alpr_26n.onnx:<br/>License_Plate boxes"]
    DET --> TRK["vpipe-track<br/>track_id"]
    TRK --> OCR["vpipe-ocr<br/>cct_s_v2_global.onnx:<br/>attributes.text"]
    OCR --> VIEW["vpipe-view<br/>window or --out"]
    VIEW --> SINK["vpipe-sink"]
    SINK --> JQ["jq<br/>the tracked plates<br/>of each frame"]
```

## Run it

It needs the `vpipe-*` tools and the official plugins (`./install.sh --plugins`, see [Install](../../README.md#install)), `curl` and `jq`.

```bash
./get-models.sh              # the two models into ~/.local/share/vpipe/models, and paris.mp4 here
./alpr.sh paris.mp4          # a window shows the plates, and stdout prints them
./alpr.sh /dev/video0        # a webcam (0 on macOS)
./alpr.sh paris.mp4 --out plates.mp4 --fps 30 -- -c:v libx264 -pix_fmt yuv420p   # records instead
```

The options after the input go to [`vpipe-view`](../../crates/vpipe-cli/README.md#vpipe-view). `vpipe-detect` and `vpipe-ocr` compile their models for about 20 seconds before the first frame. Each frame with a tracked plate prints one line:

```json
{"frame_id":151,"plates":[{"track_id":5,"text":"AJ415TR","score":0.9969}]}
```

`vpipe-view` shows the text in each plate's label: `License_Plate #5 0.64 AJ415TR`.

## One plate per vehicle

A single frame can misread a character, mostly while the plate is small or blurred: track 5 reads `AJ415TR` 63 times, but also `AJ413TM` or `AJ15TR`. The tracker gives every read of a plate the same `track_id`, so the reads can be compared. Here, each track keeps the text with the highest total score, if it was read at least 3 times:

```bash
./alpr.sh paris.mp4 | tee plates.jsonl
jq -s -c '[.[].plates[]] | group_by(.track_id)[]
  | {track_id: .[0].track_id, frames: length}
    + (group_by(.text) | max_by(map(.score) | add) | {plate: .[0].text, reads: length})
  | select(.reads >= 3)' plates.jsonl
```

```json
{"track_id":1,"frames":31,"plate":"DW111SN","reads":4}
{"track_id":3,"frames":94,"plate":"CN582QM","reads":14}
{"track_id":4,"frames":19,"plate":"DG706NT","reads":3}
{"track_id":5,"frames":99,"plate":"AJ415TR","reads":63}
{"track_id":9,"frames":100,"plate":"DX279BR","reads":42}
{"track_id":10,"frames":36,"plate":"CA648AC","reads":14}
```

Those are the six plates readable in `paris.mp4`. The tracks dropped by `select` never read the same text 3 times: their plates stay too small or slanted to read.

## How the stages are set

| Stage | Option | Why |
| :--- | :--- | :--- |
| `vpipe-detect` | `--conf 0.1` | `vpipe-track` uses the low-score boxes to keep following a plate that becomes blurred, as ByteTrack does |
| `vpipe-ocr` | `--classes License_Plate` | Reads only the plates, if another detector adds vehicles to the same lines |
| `vpipe-ocr` | `--min-width 40` | Plates under 40 pixels wide are rarely readable, and skipping them saves time |
| `vpipe-ocr` | `--alphabet 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_ --pad _` | The model's alphabet and padding, from `cct_s_v2_global_plate_config.yaml` |
| `jq` | `select(.track_id != null ...)` | Boxes without a `track_id` (low scores that extend no track, or the first frame of a track) are mostly misread: on `paris.mp4`, their median `text_score` is 0.44, against 0.82 for tracked plates |

`jq` comes **after** `vpipe-sink`, since it drops lines: see [Building pipelines](../../crates/vpipe-cli/README.md#building-pipelines).

## Speed

Measured on an RTX 2070 (CUDA) with `paris.mp4` (1080p), without `vpipe-view`:

| | Default | `JITBEAM=2` |
| :--- | :--- | :--- |
| The whole pipeline | 45 fps | ~85 fps |
| `vpipe-detect` alone | 68 fps | 85 fps |
| `vpipe-ocr`, one plate: crop, copy, model and readback | ~5 ms | ~2 ms |
| `vpipe-ocr`, four plates | ~13 ms | ~5 ms |
| Start, before the first frame | ~20 s | ~1 min |

Both models share the GPU, so the pipeline runs at the speed of their sum. Recording with `--out` (x264, on the CPU) ran at 44 fps with the default kernels.

**Faster kernels with `JITBEAM=2`.** Tinygrad then searches the fastest version of each kernel of the models, by timing them on the GPU, and keeps the results in its cache (`~/.cache/tinygrad` on Linux). The search takes about 20 minutes for the detector and 25 for the OCR, once: run each model alone the first time, so that they don't time their kernels against each other. Later starts read the cache, in about a minute:

```bash
JITBEAM=2 vpipe-detect --onnx alpr_26n.onnx < /dev/null    # ~20 min, once
JITBEAM=2 vpipe-ocr --onnx cct_s_v2_global.onnx --alphabet 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_ < /dev/null   # ~25 min, once
JITBEAM=2 ./alpr.sh paris.mp4
```

The first frame of a new size also searches the kernels of its letterbox, for a few seconds.

## Models and sample video

`get-models.sh` downloads them from their authors. They aren't part of vpipe, and keep their own licenses:

| File | What it is | Source | License |
| :--- | :--- | :--- | :--- |
| `alpr_26n.onnx` | YOLO26n trained on license plates, one class `License_Plate`, a raw YOLO head `(1, 5, 8400)` that `vpipe-detect` runs NMS on | [ishaqinu/yolo26n-license-plate-detection](https://huggingface.co/ishaqinu/yolo26n-license-plate-detection) | AGPL-3.0. Trained on Roboflow's [License Plate Recognition dataset](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e/dataset/11) (CC BY 4.0) |
| `cct_s_v2_global.onnx`, `cct_s_v2_global_plate_config.yaml` | A plate OCR for 65 countries: a `64×128` RGB crop in, up to 10 characters out | [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), release `arg-plates` | MIT (repository) |
| `paris.mp4` | 10 seconds of the avenue toward La Grande Arche, 1080p | [0xnu/european-license-plate-recognition](https://huggingface.co/0xnu/european-license-plate-recognition) | MIT (repository) |

The Hugging Face files are pinned to a commit, so that the example keeps reading the same models. `VPIPE_MODELS` changes the models folder.
