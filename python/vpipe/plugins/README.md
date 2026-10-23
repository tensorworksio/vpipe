# `python/vpipe/plugins` — Official plugins

Pipeline stages built on the [Python SDK](../README.md). Each one is a `VPipePlugin` with its own command, declared in `[project.scripts]` of `pyproject.toml`. Models are ONNX files run by Tinygrad, on the device set by `DEV` (`CUDA`, `METAL`, `AMD`, `CL`, `CPU`, …; Tinygrad picks the best available one when it's unset).

| Command | Module | Status | What it adds |
| :--- | :--- | :--- | :--- |
| `vpipe-detect` | `detect.py` | ✅ Available | `detections[]` from a YOLOv8 / YOLO11 model |
| `vpipe-reid` | — | 🚧 Planned | A Re-ID embedding per detection |
| `vpipe-ocr` | — | 🚧 Planned | Text read inside detections |

In the development environment, run them with `uv run vpipe-detect ...`, or put `.venv/bin` on your `PATH`.

---

## `vpipe-detect`

Detects objects in every frame and adds them to `detections`:

```bash
vpipe-source --video street.mp4 \
  | vpipe-detect --onnx yolo11n.onnx --classes person,car \
  | vpipe-sink | jq -c '.detections'
```

YOLO11n on a 1280×720 photo of two people:

```json
[{"id":"det_0","class":"person","score":0.8614,"bbox":[748.9,41.4,1149.5,710.9]},
 {"id":"det_1","class":"person","score":0.7887,"bbox":[142.6,200.8,1136.3,712.5]},
 {"id":"det_2","class":"tie","score":0.5052,"bbox":[360.8,438.3,524.7,716.0]}]
```

| Field | Content |
| :--- | :--- |
| `id` | `det_<n>`, its position in `detections`. Detections already in the line (from another stage) are kept, and new ones come after them |
| `class` | The class name stored in the model, or its number when the model has none |
| `score` | Confidence in `[0, 1]`, rounded to 4 decimals |
| `bbox` | `[x1, y1, x2, y2]` in **pixels of the frame in shared memory**, whatever the model's input size, rounded to 0.1 px |

### Options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--onnx PATH` | required | The model |
| `--conf C` | 0.25 | Minimum score of a detection |
| `--iou T` | 0.7 | NMS: of two boxes of the same class that overlap by more than `T` (intersection over union), only the best one stays |
| `--classes A,B` | all | Classes to keep, by name (`person,car`) or number (`0,2`). An unknown name is an error that lists the model's classes |
| `--max-det N` | 300 | At most `N` detections per frame, best first |
| `--imgsz N` | 640 | Input size of a model exported with a dynamic input size. A model with a fixed size (the usual export) is run at that size, and `--imgsz` must match it |
| `--on-error` | `pass` | See [When a line fails](../README.md#when-a-line-fails) |

### Models

`vpipe-detect` runs YOLOv8 and YOLO11 models exported to ONNX by [Ultralytics](https://docs.ultralytics.com/modes/export/) without NMS, which is the default export:

```bash
yolo export model=yolo11n.pt format=onnx    # writes yolo11n.onnx, 640x640 input
```

Such a model has one `(1, 3, H, W)` input and one `(1, 4 + classes, anchors)` output: a box (center, size) and one score per class for each anchor. The class names come from the metadata that Ultralytics writes into the file (`names`). Other layouts are rejected when the model loads, with the shape that was found: models with NMS built in (YOLOv10, YOLO26 end-to-end, `nms=True` exports) and YOLOv5-style outputs aren't supported yet.

### How a frame is processed

Everything up to one candidate per anchor runs on the device, in a single function compiled with `TinyJit` (one per frame size). Only the candidates come back to the host: 8400 × 6 floats (200 KB) for a 640×640 model, instead of the model's 8400 × 84 output.

```mermaid
flowchart LR
    SHM[("Frame in shared memory<br/>1920×1080 uint8")] -->|"frame_tensor:<br/>one uint8 copy"| GPU
    subgraph GPU ["On the device (TinyJit)"]
        direction TB
        LB["letterbox: resize to 640×360,<br/>gray bands to 640×640, float"] --> YOLO["YOLO (ONNX)<br/>(1, 84, 8400)"]
        YOLO --> BEST["per anchor: box corners,<br/>best score and its class<br/>(8400, 6)"]
    end
    GPU -->|"200 KB"| HOST
    subgraph HOST ["On the host (NumPy)"]
        direction TB
        CONF["--conf, --classes"] --> NMS["NMS per class (--iou),<br/>--max-det"]
        NMS --> MAP["Letterbox.to_frame:<br/>boxes in frame pixels"]
    end
    HOST --> JSON["detections[] in the line"]
```

The frame stays at full resolution in shared memory: resizing is the model's pre-processing, done on the device after the copy, so the next stages (Re-ID crops, a visual sink) work on the original pixels. Keep `vpipe-source` at the camera's resolution, and use its `--width/--height` only when no stage needs the full resolution (a 4K camera with a 640 px detector, for instance: the arena and the copy are then 4× smaller or more).

### Speed

Measured with YOLOv8n on an RTX 2070 (CUDA), 1080p frames:

| Step | Time per frame |
| :--- | :--- |
| Copy of the uint8 frame to the GPU | ~8 ms |
| Letterbox + model + candidates + readback + NMS | ~17.5 ms |
| Whole pipeline `vpipe-source --video \| vpipe-detect \| vpipe-stats \| vpipe-sink` | 39 fps |

On Tinygrad's CPU device, the same model takes about 0.7 s per frame.

**Warm-up.** Tinygrad compiles the model's kernels the first time it runs it, then `TinyJit` captures them. `vpipe-detect` does both on a gray image when it starts, before reading `stdin`, and logs how long it took (8 to 11 s for YOLOv8n / YOLO11n on CUDA; compiled kernels are cached on disk, so later starts are faster). The first frame of each new frame size still takes about 2 s, for its resize. Live sources drop frames meanwhile (`--on-full drop`). For a short input, such as a single image, raise the source's `--drain-timeout`: it otherwise gives up on the slots after 2 s without progress and removes the arena before the detector has read the frame.

```bash
vpipe-source --video photo.jpg --drain-timeout 60 | vpipe-detect --onnx yolo11n.onnx | vpipe-sink
```

### Testing

`tests/unit/test_detect.py` builds tiny YOLO-shaped models with the `onnx` package (a dev dependency), so no model file is needed. One of them scores an anchor with the mean of its input, which checks that every frame reaches the model, including when `TinyJit` replays its kernels on the CPU's zero-copy tensors. `tests/integration/` runs the `vpipe-detect` command between `vpipe-source` and `vpipe-sink`, and checks the boxes in frame pixels.
