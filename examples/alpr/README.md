# ALPR — Reading license plates

![The avenue toward La Grande Arche: each vehicle boxed with its track id, and each plate boxed with the text read on it, like License_Plate #15 AJ415TR](demo.gif)

*`./alpr.sh paris.mp4`, cropped to the road: each plate is boxed, attached to its vehicle, and read.*

Reads the license plates of the vehicles of a video file or a webcam, with vpipe's generic stages and three pretrained ONNX models. None of it is specific to plates: two detectors box the vehicles and the plates, a tracker follows each one across frames and attaches each plate to its vehicle, and an OCR model reads the text inside the plates.

```mermaid
flowchart LR
    SRC["vpipe-source<br/>video or webcam"] --> VEH["vpipe-detect<br/>yolo26n.onnx:<br/>vehicle boxes"]
    VEH --> DET["vpipe-detect<br/>alpr_26n.onnx:<br/>License_Plate boxes"]
    DET --> TRK["vpipe-track --attach<br/>track_id, and the<br/>parent_track_id of each plate"]
    TRK --> OCR["vpipe-ocr<br/>cct_s_v2_global.onnx:<br/>attributes.text"]
    OCR --> VIEW["vpipe-view<br/>window or --out"]
    VIEW --> SINK["vpipe-sink"]
    SINK --> JQ["jq<br/>the vehicles of each frame,<br/>with their plate"]
```

## Run it

It needs the `vpipe-*` tools and the official plugins (`./install.sh --plugins`, see [Install](../../README.md#install)), `curl` and `jq`, and the vehicle detector `yolo26n.onnx`, which you export with Ultralytics, as in the [Quick start](../../README.md#4-detect-objects). `get-models.sh` checks that it's there, and says how to make it otherwise.

```bash
./get-models.sh              # the plate models into ~/.local/share/vpipe/models, and paris.mp4 here
./alpr.sh paris.mp4          # a window shows the vehicles and their plates, and stdout prints them
./alpr.sh /dev/video0        # a webcam (0 on macOS)
./alpr.sh paris.mp4 --out plates.mp4 -- -c:v libx264 -pix_fmt yuv420p   # records instead
```

The options after the input go to [`vpipe-view`](../../crates/vpipe-cli/README.md#vpipe-view). The models compile for about 30 seconds before the first frame. Each frame with a vehicle whose plate was read prints one line, with the vehicle's `track_id` and the plate's text:

```json
{"frame_id":170,"vehicles":[{"track_id":14,"class":"car","plate":"AJ415TR","score":0.9916}]}
```

`vpipe-view` shows the text read in each plate twice: in the plate's label (`License_Plate #15 0.69 AJ415TR`), and at the end of its vehicle's (`car #14 0.92 AJ415TR`).

## One plate per vehicle

A single frame can misread a character, mostly while the plate is small or blurred: car 14's plate reads `AJ415TR` 63 times, but also `AJ413TM` or `AJ15TR`. `vpipe-track` follows the car across frames and attaches its plate to it (`--attach`), so every read of the plate comes with the car's `track_id`, and the reads can be compared. Here, each vehicle keeps the text with the highest total score, if it was read at least 3 times:

```bash
./alpr.sh paris.mp4 | tee plates.jsonl
jq -s -c '[.[].vehicles[]] | group_by(.track_id)[]
  | {track_id: .[0].track_id, class: .[0].class, frames: length}
    + (group_by(.plate) | max_by(map(.score) | add) | {plate: .[0].plate, reads: length})
  | select(.reads >= 3)' plates.jsonl
```

```json
{"track_id":1,"class":"car","frames":31,"plate":"DW111SN","reads":4}
{"track_id":4,"class":"car","frames":36,"plate":"CA648AC","reads":14}
{"track_id":6,"class":"car","frames":96,"plate":"CN582QM","reads":14}
{"track_id":10,"class":"car","frames":19,"plate":"DG706NT","reads":3}
{"track_id":14,"class":"car","frames":99,"plate":"AJ415TR","reads":63}
{"track_id":22,"class":"car","frames":104,"plate":"DX279BR","reads":42}
```

Those are the six plates readable in `paris.mp4`, one per vehicle. The vehicles dropped by `select` never had the same text read 3 times: their plates stay too small or slanted to read.

## A watchlist of plates

The lines of `alpr.sh` are the end of the pipeline: what to do with them is up to the tools that read JSON lines, with no stage of vpipe. To alert when a plate of `watchlist.txt` (one plate per line) is seen, `jq` keeps the vehicles whose plate is on the list, and writes the first one of each `track_id` only, with its frame:

```bash
printf '%s\n' AJ415TR DX279BR > watchlist.txt
./alpr.sh paris.mp4 | jq -n -c --unbuffered --rawfile list watchlist.txt '
  ($list | split("\n") | map(select(length > 0))) as $watch
  | foreach (inputs | . as {$frame_id} | .vehicles[] | select(.plate | IN($watch[])) | . + {$frame_id}) as $v
      ({}; .[$v.track_id | tostring] += 1; if .[$v.track_id | tostring] == 1 then $v else empty end)'
```

```json
{"track_id":14,"class":"car","plate":"AJ415TR","score":0.9945,"frame_id":106}
{"track_id":22,"class":"car","plate":"DX279BR","score":0.9831,"frame_id":201}
```

To publish each alert to an [MQTT](https://mqtt.org) broker, pipe them to Mosquitto's `mosquitto_pub` (from the `mosquitto-clients` package), which sends one message per line with `-l`. `jq --unbuffered` writes each alert as soon as it is found, so the message goes out at once:

```bash
./alpr.sh paris.mp4 | jq -n -c --unbuffered ... | mosquitto_pub -h localhost -t vpipe/plates -l
```

**Exact or fuzzy.** `jq` needs the exact text, and is deterministic, instant and free. But a plate is read by a model, frame after frame, and a read can be off by a character: car 14's plate also reads `AJ413TM` or `AJ15TR`, which the list above misses. Close matches, or rules in plain language ("a truck with a plate that starts with AB"), are where an LLM earns its place: feed the same lines to the command-line client of an LLM, with the rule in its prompt, after `jq` has kept one line per vehicle. Its answers are a model's, which can miss a plate or match a wrong one: keep `jq` for the rules that must not fail.

## How the stages are set

| Stage | Option | Why |
| :--- | :--- | :--- |
| `vpipe-detect` (both) | `--conf 0.1` | `vpipe-track` uses the low-score boxes to keep following a vehicle or a plate that becomes blurred, as ByteTrack does |
| `vpipe-detect` (vehicles) | `--classes car,truck,bus,motorcycle` | Keeps only the vehicles of YOLO26n's 80 COCO classes |
| `vpipe-track` | `--attach License_Plate:car,truck,bus,motorcycle` | Gives each plate the `track_id` of the vehicle around it, as its `parent_track_id`: `vpipe-view` shows the plate's text in the vehicle's label, and `jq` prints it with the vehicle |
| `vpipe-ocr` | `--classes License_Plate` | Reads only the plates, not the vehicles |
| `vpipe-ocr` | `--min-width 40` | Plates under 40 pixels wide are rarely readable, and skipping them saves time |
| `vpipe-ocr` | `--alphabet 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_ --pad _` | The model's alphabet and padding, from `cct_s_v2_global_plate_config.yaml` |
| `jq` | `select(.track_id != null and .parent_track_id != null ...)` | Plates without a `track_id` (low scores that extend no track, or the first frame of a track) are mostly misread: on `paris.mp4`, their median `text_score` is 0.44, against 0.82 for tracked plates. Plates without a `parent_track_id` are in no tracked vehicle |

`jq` comes **after** `vpipe-sink`, since it drops lines: see [Building pipelines](../../crates/vpipe-cli/README.md#building-pipelines).

## Speed

Measured on an RTX 2070 (CUDA) with `paris.mp4` (1080p), without `vpipe-view`:

| | Default | `JITBEAM=2` |
| :--- | :--- | :--- |
| The whole pipeline | 28 fps | not measured |
| Without the vehicle detector and `--attach` | 45 fps | ~85 fps |
| `vpipe-detect` alone, with `alpr_26n.onnx` | 68 fps | 85 fps |
| `vpipe-ocr`, one plate: crop, copy, model and readback | ~5 ms | ~2 ms |
| `vpipe-ocr`, four plates | ~13 ms | ~5 ms |
| `vpipe-track --attach`: 18 detections per frame, on the CPU | ~0.9 ms | — |
| Start, before the first frame | ~30 s | ~1 min |

The three models share the GPU, so the pipeline runs at the speed of their sum: the vehicle detector takes it from 45 to 28 fps. Recording with `--out` (x264, on the CPU) ran at 44 fps without the vehicle detector, with the default kernels.

**Faster kernels with `JITBEAM=2`.** Tinygrad then searches the fastest version of each kernel of the models, by timing them on the GPU, and keeps the results in its cache (`~/.cache/tinygrad` on Linux). The search takes about 20 minutes for the plate detector and 25 for the OCR, once: run each model alone the first time, so that they don't time their kernels against each other. Later starts read the cache, in about a minute:

```bash
JITBEAM=2 vpipe-detect --onnx yolo26n.onnx < /dev/null     # once
JITBEAM=2 vpipe-detect --onnx alpr_26n.onnx < /dev/null    # ~20 min, once
JITBEAM=2 vpipe-ocr --onnx cct_s_v2_global.onnx --alphabet 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_ < /dev/null   # ~25 min, once
JITBEAM=2 ./alpr.sh paris.mp4
```

The first frame of a new size also searches the kernels of its letterbox, for a few seconds.

## Models and sample video

`get-models.sh` downloads them from their authors, except the vehicle detector. They aren't part of vpipe, and keep their own licenses:

| File | What it is | Source | License |
| :--- | :--- | :--- | :--- |
| `yolo26n.onnx` | YOLO26n trained on COCO's 80 classes, end-to-end `(1, 300, 6)`. Exported by you, not downloaded: `get-models.sh` prints the command | [Ultralytics](https://docs.ultralytics.com/models/yolo26/) | AGPL-3.0 |
| `alpr_26n.onnx` | YOLO26n trained on license plates, one class `License_Plate`, a raw YOLO head `(1, 5, 8400)` that `vpipe-detect` runs NMS on | [ishaqinu/yolo26n-license-plate-detection](https://huggingface.co/ishaqinu/yolo26n-license-plate-detection) | AGPL-3.0. Trained on Roboflow's [License Plate Recognition dataset](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e/dataset/11) (CC BY 4.0) |
| `cct_s_v2_global.onnx`, `cct_s_v2_global_plate_config.yaml` | A plate OCR for 65 countries: a `64×128` RGB crop in, up to 10 characters out | [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), release `arg-plates` | MIT (repository) |
| `paris.mp4` | 10 seconds of the avenue toward La Grande Arche, 1080p | [0xnu/european-license-plate-recognition](https://huggingface.co/0xnu/european-license-plate-recognition) | MIT (repository) |

The Hugging Face files are pinned to a commit, so that the example keeps reading the same models. `VPIPE_MODELS` changes the models folder.
