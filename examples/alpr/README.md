# ALPR — Reading license plates

Reads the license plates of the vehicles of a video file or a webcam, and prints one line per vehicle with its plate. It uses vpipe's generic stages and three pretrained ONNX models. None of it is specific to plates: two detectors box the vehicles and the plates, a tracker follows each one across frames and attaches each plate to its vehicle, an OCR model reads the text inside the plates, and `vpipe-events` votes on the reads of each vehicle.

```mermaid
flowchart LR
    SRC["vpipe-source<br/>video or webcam"] --> VEH["vpipe-detect<br/>yolo26n.onnx:<br/>vehicle boxes"]
    VEH --> DET["vpipe-detect<br/>alpr_26n.onnx:<br/>License_Plate boxes"]
    DET --> TRK["vpipe-track --attach<br/>track_id, and the<br/>parent_track_id of each plate"]
    TRK --> OCR["vpipe-ocr<br/>cct_s_v2_global.onnx:<br/>attributes.text"]
    OCR --> VIEW["vpipe-view<br/>window or --out"]
    VIEW --> SINK["vpipe-sink"]
    SINK --> EV["vpipe-events<br/>track_start, track_update,<br/>track_end per vehicle"]
    EV --> JQ["jq<br/>the vehicles<br/>with a plate"]
```

## Run it

It needs the `vpipe-*` tools and the official plugins (`./install.sh --plugins`, see [Install](../../README.md#install)), `curl` and `jq`, and the vehicle detector `yolo26n.onnx`, which you export with Ultralytics, as in [Run a pipeline](../../README.md#run-a-pipeline). `get-models.sh` checks that it's there, and says how to make it otherwise.

```bash
./get-models.sh              # the plate models into ~/.local/share/vpipe/models, and paris.mp4 here
./alpr.sh paris.mp4          # a window shows the plates, and stdout prints the vehicles
./alpr.sh /dev/video0        # a webcam (0 on macOS)
./alpr.sh paris.mp4 --out plates.mp4 -- -c:v libx264 -pix_fmt yuv420p   # records instead
```

The options after the input go to [`vpipe-view`](../../crates/vpipe-cli/README.md#vpipe-view). The models compile for about 30 seconds before the first frame. Each vehicle whose plate was read prints one line, once it's gone:

```json
{"track_id":14,"class":"car","plate":"AJ415TR","reads":63,"from_s":2.9029,"seconds":7.140466666}
```

`from_s` is when it appeared in the video, and `seconds` how long it stayed. `vpipe-view` shows the text read in each plate twice: in the plate's label (`License_Plate #15 0.69 AJ415TR`), and after its vehicle's (`car #14 0.92 AJ415TR`), which is larger.

## One plate per vehicle

A single frame can misread a character, mostly while the plate is small or blurred: car 14 reads `AJ415TR` 63 times, but also `AJ413TM` or `AJ15TR`. `vpipe-track` gives every read of a plate the same `track_id`, and attaches the plate to the car around it (`--attach`), so [`vpipe-events`](../../plugins/vpipe-events/README.md) can vote on the reads of each car. When the car is gone, its `track_end` event holds the text with the highest total score, if it was read at least 3 times. On `paris.mp4`:

```json
{"track_id":1,"class":"car","plate":"DW111SN","reads":4,"from_s":0,"seconds":2.268933333}
{"track_id":10,"class":"car","plate":"DG706NT","reads":3,"from_s":1.534866666,"seconds":1.868533334}
{"track_id":6,"class":"car","plate":"CN582QM","reads":14,"from_s":0.5005,"seconds":6.239566666}
{"track_id":4,"class":"car","plate":"CA648AC","reads":14,"from_s":0,"seconds":9.075733333}
{"track_id":14,"class":"car","plate":"AJ415TR","reads":63,"from_s":2.9029,"seconds":7.140466666}
{"track_id":22,"class":"car","plate":"DX279BR","reads":42,"from_s":6.3063,"seconds":3.737066666}
```

Those are the six plates readable in `paris.mp4`, one line each. The other vehicles never had the same text read 3 times: their plates stay too small or slanted to read. A recording made with `--out` keeps the video's timing, so `from_s` finds the car in it: `ffmpeg -ss 2.9 -i plates.mp4 -frames:v 1 car14.jpg`.

**Sooner, but less sure.** `vpipe-events` also writes a `track_update` as soon as a vehicle's plate gets a value, or another value takes the lead. The first one can be a misread that a later one corrects, as the plate gets closer: car 14 reads `AJ15TR` 3 times at frame 103, before `AJ415TR` takes the lead at frame 108. Use it for an alert that must come at once, and `track_end` for a record. To see every event, end `alpr.sh` at `vpipe-events`, without its `jq`.

## How the stages are set

| Stage | Option | Why |
| :--- | :--- | :--- |
| `vpipe-detect` (both) | `--conf 0.1` | `vpipe-track` uses the low-score boxes to keep following a vehicle or a plate that becomes blurred, as ByteTrack does |
| `vpipe-detect` (vehicles) | `--classes car,truck,bus,motorcycle` | Keeps only the vehicles of YOLO26n's 80 COCO classes |
| `vpipe-track` | `--attach License_Plate:car,truck,bus,motorcycle` | Gives each plate the `track_id` of the vehicle around it, as its `parent_track_id`: `vpipe-view` shows the plate's text in the vehicle's label (`car #14 0.92 AJ415TR`), and `vpipe-events` counts its reads as the vehicle's |
| `vpipe-ocr` | `--classes License_Plate` | Reads only the plates, not the vehicles |
| `vpipe-ocr` | `--min-width 40` | Plates under 40 pixels wide are rarely readable, and skipping them saves time |
| `vpipe-ocr` | `--alphabet 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_ --pad _` | The model's alphabet and padding, from `cct_s_v2_global_plate_config.yaml` |
| `vpipe-events` | its defaults | A vehicle's plate is the text with the highest total `text_score` among its tracked plates, if it was read at least 3 times (`--min-votes`). Untracked plates (low scores that extend no track, or the first frame of a track) don't vote: on `paris.mp4`, their median `text_score` is 0.44, against 0.82 for tracked plates |
| `jq` | `select(.event == "track_end" and .attributes.License_Plate.text)` | The end of each vehicle with a plate: it holds the vote of all its frames |

`vpipe-events` and `jq` come **after** `vpipe-sink`, since they drop lines: see [Building pipelines](../../crates/vpipe-cli/README.md#building-pipelines).

## Speed

Measured on an RTX 2070 (CUDA) with `paris.mp4` (1080p), without `vpipe-view`:

| | Default | `JITBEAM=2` |
| :--- | :--- | :--- |
| The whole pipeline | 23 fps | not measured |
| Without the vehicle detector, `--attach` and `vpipe-events` | 45 fps | ~85 fps |
| `vpipe-detect` alone, with `alpr_26n.onnx` | 68 fps | 85 fps |
| `vpipe-ocr`, one plate: crop, copy, model and readback | ~5 ms | ~2 ms |
| `vpipe-ocr`, four plates | ~13 ms | ~5 ms |
| `vpipe-track --attach`, `vpipe-events`: 18 detections per frame, on the CPU | ~0.9 ms, ~0.06 ms | — |
| Start, before the first frame | ~30 s | ~1 min |

The three models share the GPU, so the pipeline runs at the speed of their sum: the vehicle detector halves it. Recording with `--out` (x264, on the CPU) ran at 44 fps without the vehicle detector, with the default kernels.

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
