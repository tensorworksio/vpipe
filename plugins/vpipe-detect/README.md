# `vpipe-detect` — Object detection with a YOLO model in ONNX

Detects objects in every frame with a YOLO model in ONNX, such as YOLO26 or YOLO11, and adds them to `detections`. It runs **end-to-end** models, whose output is their final detections, as they are, and runs NMS on the others (see [Models](#models)):

```bash
vpipe-source --video street.mp4 \
  | vpipe-detect --onnx yolo26n.onnx --classes person,car \
  | vpipe-sink | jq -c '.detections'
```

YOLO26n on a 1280×720 photo of two people:

```json
[{"id":"det_0","class":"person","score":0.916,"bbox":[745.2,40.3,1150.0,710.5]},
 {"id":"det_1","class":"person","score":0.9067,"bbox":[119.4,202.0,995.0,713.5]},
 {"id":"det_2","class":"tie","score":0.5271,"bbox":[433.7,430.9,525.3,714.8]}]
```

| Field | Content |
| :--- | :--- |
| `id` | `det_<n>`, its position in `detections`. Detections already in the line (from another stage) are kept, and new ones come after them |
| `class` | The class name stored in the model, or its number when the model has none |
| `score` | Confidence in `[0, 1]`, rounded to 4 decimals |
| `bbox` | `[x1, y1, x2, y2]` in **pixels of the frame in shared memory**, whatever the model's input size, rounded to 0.1 px |

## Options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--onnx PATH` | required | The model: a path, or a file name in the [models folder](#models) (`--onnx yolo26n.onnx`) |
| `--labels FILE` | the model's | Class names, one per line, in the order of the model's classes: a path, or a file name in the [models folder](#models). For a model that has none in its file, or to rename its classes |
| `--conf C` | 0.25 | Minimum score of a detection, between 0 and 1 |
| `--classes A,B` | all | Classes to keep, by name (`person,car`) or number (`0,2`). An unknown name is an error that lists the model's classes |
| `--iou F` | 0.7 | NMS of a raw head: a box that overlaps a better one of its class by more than this intersection over union is dropped. Ultralytics uses the same default |
| `--max-det N` | 300 | Most detections kept per frame, best first |
| `--max-candidates N` | 1000 | Best anchors of a raw head that come back from the device for NMS |
| `--batch N` | the number of sources | Frames per run of a model exported with a variable batch: see [Several sources, one batch](#several-sources-one-batch). A model exported with a fixed batch always runs its own |
| `--on-error` | `pass` | See [When a line fails](../../python/vpipe/README.md#when-a-line-fails) |

## Models

`vpipe-detect` reads the shape of the model's output to know what to do with it, and logs it when it starts (`640x640 input, 1x300x6 output (final detections)`):

| Output | Kind of model | Post-processing |
| :--- | :--- | :--- |
| `(B, N, 6)`: `x1, y1, x2, y2` in input pixels, `score`, `class` | **End-to-end**: YOLO26 exported with `nms=False`, YOLOv10 | None: the rows are the detections |
| `(B, 4 + C, A)`: for each of the A anchors, `cx, cy, w, h` in input pixels, then the scores of the C classes, in `[0, 1]` | **Raw YOLO head**: YOLOv8, YOLO11, YOLO12, or YOLO26 exported without its end-to-end head. Most detection models published as ONNX, on Hugging Face for instance, are of this kind | The best anchors are picked on the device, then NMS runs on the host |

Both kinds of model must have:

- one `(B, 3, H, W)` input, RGB in `[0, 1]`, of a fixed size `H, W`, or of a variable one with the size it was exported at in its metadata (`imgsz`), as Ultralytics' `dynamic=True` writes it. `B` is the batch: 1, another fixed size, or variable (see [Several sources, one batch](#several-sources-one-batch)),
- their class names in the file's metadata (`names`), as Ultralytics writes them, or in a labels file given with `--labels` (one name per line), as models exported by other tools often ship them. Without names, classes are numbers. A raw head must have one score per name.

Any other model is rejected when it loads, with the shape that was found. YOLOv5's `(1, anchors, 5 + C)` output, with its objectness score, and DETR's pair of outputs, for instance, need their own plugin, which takes a few lines with the SDK: see [Write your first plugin](../README.md#write-your-first-plugin).

**Getting a model.** vpipe downloads no model itself. Download an ONNX file, or export one with [Ultralytics](https://docs.ultralytics.com/modes/export/), into the models folder, `~/.local/share/vpipe/models` (or `$VPIPE_MODELS`):

```bash
mkdir -p ~/.local/share/vpipe/models && cd ~/.local/share/vpipe/models
uvx --from ultralytics yolo export model=yolo26n.pt format=onnx nms=False
# downloads yolo26n.pt, writes yolo26n.onnx (640x640 input, end-to-end) next to it
```

`--onnx yolo26n.onnx` then finds it from any directory. A path still works, and a file of that name in the current directory wins over the folder. [`uvx`](https://docs.astral.sh/uv/guides/tools/) runs Ultralytics in a throwaway environment: it pulls PyTorch, which is too heavy to be a dependency of vpipe. If the export asks for packages it can't install (`onnx`, `onnxslim`, ...), add them with `--with onnx --with onnxslim`.

With YOLO26, prefer the end-to-end export: its NMS-free head is what it was trained for, and nothing runs on the host. Pass `nms=False` explicitly: with Ultralytics 8.4.184, an export without it produced YOLO26's raw head, `(1, 84, 8400)`, which `vpipe-detect` now runs too, through NMS.

**Raw heads and NMS.** Of the `A` anchors (8400 at 640 px), each one's best class and score are computed on the device, in the same compiled function as the model, then the `--max-candidates` best anchors (1000) come back as rows like an end-to-end model's: 24 KB instead of the whole head. On the host, `--conf` and `--classes` filter them, then a class-aware NMS drops each box that overlaps a better box of its class by more than `--iou`, like Ultralytics' own NMS, and `--max-det` keeps the best ones.

The one pre-processing step `vpipe-detect` does is the resize, which can't be in the model, since it depends on the camera: the frame is letterboxed to the model's input (resized without stretching, padded with gray 114), as YOLO models expect.

## Several sources, one batch

When several sources feed one pipeline, `vpipe-detect` runs one frame of each source at once, as a batch. It takes a model exported with a variable batch:

```bash
uvx --from ultralytics yolo export model=yolo26n.pt format=onnx nms=False dynamic=True
```

- **The batch is the number of sources**, counted from the lines read so far. Each batch size is compiled the first time it comes, and logged (`3 source(s): compiling batches of 3`): with `JITBEAM`, that means a new kernel search. `--batch N` compiles one size before the first frame instead.
- **It never waits for a frame.** A batch takes the frames that already wait, one per source, and is filled up with gray images. When the detector keeps up, a batch holds one frame and runs the gray ones for nothing, but it keeps up. When it falls behind, the frames wait, and the batches fill up.
- **A model exported with a batch of 1**, the default of Ultralytics, runs the frames one by one, and says so once when a second source shows up. One exported with a fixed batch (`batch=4`) always runs batches of that size.

What it gains, measured on an RTX 2070 with `JITBEAM=2`, on the three 1080p cameras of the [forklift example](../../examples/forklift-tracking/README.md):

| | Batch of 1 | Batch of 3 |
| :--- | :--- | :--- |
| YOLOv8m alone, frames per second | 37.8 | 49.1 (+30%) |
| The example's two detectors, chained, frames per second | 27.0 | 28.8 (+7%) |
| Kernel search, once | | about 30 min for yolo26n, 25 min for YOLOv8m |

The pipeline gains much less than the model alone: the work around the model (the letterbox of each 1080p frame, NMS, the JSON) is done frame by frame, and isn't faster in a batch. With three cameras, batching is a proof of concept more than a speed-up. It is meant for many cameras, where larger batches may gain more: that isn't measured yet.

## How a frame is processed

Everything up to the model's output runs on the device, in two functions compiled with `TinyJit`. The letterbox is compiled for each frame size, and starts with the frame's copy to the device: `frame_tensor` only wraps the slot, and `TinyJit` replays the copy with the kernels (see [Copy inside `TinyJit`](../../python/vpipe/README.md#from-frames-to-tinygrad-tensors-vpipetensor_bridge)). The model, with the candidate selection of a raw head, is compiled once, for its input size, so a camera of a new size doesn't recompile it. Only the 300 × 6 floats of an end-to-end model (7 KB), or the 1000 × 6 of a raw head's candidates (24 KB), come back to the host.

```mermaid
flowchart LR
    SHM[("Frame in shared memory<br/>1920×1080 uint8")] -->|"frame_tensor wraps it,<br/>the letterbox's TinyJit<br/>copies it as uint8"| GPU
    subgraph GPU ["On the device"]
        direction TB
        LB["letterbox (TinyJit per frame size):<br/>resize to 640×360,<br/>gray bands to 640×640, float"] --> YOLO["model (TinyJit, once)"]
        YOLO -->|"end-to-end:<br/>(1, 300, 6)"| ROWS["rows"]
        YOLO -->|"raw head:<br/>(1, 4 + C, 8400)"| TOPK["best class per anchor,<br/>--max-candidates best anchors"] --> ROWS
    end
    GPU -->|"7 to 24 KB"| HOST
    subgraph HOST ["On the host (NumPy)"]
        direction TB
        CONF["--conf, --classes"] --> NMS["raw head only:<br/>NMS (--iou), --max-det"] --> MAP["Letterbox.to_frame:<br/>boxes in frame pixels"]
    end
    HOST --> JSON["detections[] in the line"]
```

The frame stays at full resolution in shared memory: resizing is the model's pre-processing, done on the device after the copy, so the next stages (Re-ID crops, a visual sink) work on the original pixels. Keep `vpipe-source` at the camera's resolution, and use its `--width/--height` only when no stage needs the full resolution (a 4K camera with a 640 px detector, for instance: the arena and the copy are then 4× smaller or more).

## Speed

Measured with YOLO26n on an RTX 2070 (CUDA), 1080p frames:

| Step | Time |
| :--- | :--- |
| Copy of the uint8 frame to the GPU, and letterbox (one `TinyJit`) | ~1.8 ms per frame |
| Model + readback | ~12.5 ms per frame |
| Whole pipeline `vpipe-source --video \| vpipe-detect \| vpipe-probe \| vpipe-sink` | 68 fps |
| Same pipeline with a raw head, YOLO26n trained on license plates, `(1, 5, 8400)` | 68 fps |
| Warm-up, before the first frame | ~26 s |

With `JITBEAM=2`, Tinygrad searches faster kernels, once, and caches them: the plate detector went from 68 to 85 fps, after a 20-minute first start. See the [ALPR example](../../examples/alpr/README.md#speed).

**Warm-up.** Tinygrad schedules and compiles the model's kernels the first time it runs it, and `TinyJit` captures them on the second run. `vpipe-detect` does both on a gray image when it starts, before reading `stdin`, and logs how long it took. When `stderr` is a terminal, it shows Tinygrad's own progress meanwhile (`DEBUG=1` for the warm-up only): the kernels scheduled and a `compiling` bar. In a log file it stays quiet, since the bar redraws itself. YOLO26 takes about 26 s, mostly in its `TopK` (YOLOv8 took 8 s). After that, the first frame of each new size takes about 1.5 s, for its letterbox. Live sources drop frames meanwhile (`--leaky`). For a short input, such as a single image, raise the source's `--drain-timeout`: it otherwise gives up on the slots after 2 s without progress and removes the arena before the detector has read the frame.

```bash
vpipe-source --video photo.jpg --drain-timeout 60 | vpipe-detect --onnx yolo26n.onnx | vpipe-sink
```

## Testing

[`tests/test_detect.py`](./tests/test_detect.py) builds tiny models with the `onnx` package (a dev dependency, see `tiny_detector_onnx` and `tiny_raw_detector_onnx` in the repository's [`tests/helpers.py`](../../tests/helpers.py)), so no model file is needed. The raw head has overlapping anchors of two classes, to check that NMS drops the right ones. Their first detection is scored with the mean of the model's input, which checks that every frame reaches the model, including when `TinyJit` replays its kernels on the CPU's zero-copy tensors. The repository's [`tests/test_vpipe_detect.py`](../../tests/test_vpipe_detect.py) runs the `vpipe-detect` command between `vpipe-source` and `vpipe-sink`, and checks the boxes in frame pixels.

## Need a variant?

A model with another output format, or a detector that keeps its own state across frames, is a plugin of its own: start from [Write your first plugin](../README.md#write-your-first-plugin), then [Run a model](../README.md#run-a-model). This plugin's [`__init__.py`](./src/vpipe_detect/__init__.py) shows how to run a model on whole frames, in batches.
