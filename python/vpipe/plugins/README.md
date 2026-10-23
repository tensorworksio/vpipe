# `python/vpipe/plugins` — Official plugins

Pipeline stages built on the [Python SDK](../README.md). Each one is a `VPipePlugin` with its own command, declared in `[project.scripts]` of `pyproject.toml`. Models are ONNX files run by Tinygrad, on the device set by `DEV` (`CUDA`, `METAL`, `AMD`, `CL`, `CPU`, …; Tinygrad picks the best available one when it's unset).

| Command | Module | Status | What it adds |
| :--- | :--- | :--- | :--- |
| `vpipe-detect` | `detect.py` | ✅ Available | `detections[]` from an end-to-end model such as YOLO26 |
| `vpipe-reid` | — | 🚧 Planned | A Re-ID embedding per detection |
| `vpipe-ocr` | — | 🚧 Planned | Text read inside detections |

`./install.sh --plugins` installs them into `~/.local/bin`, next to the `vpipe-*` tools, in an environment of their own managed by `uv`. In the development environment, run them with `uv run vpipe-detect ...`, or put `.venv/bin` on your `PATH`.

---

## `vpipe-detect`

Detects objects in every frame with an **end-to-end** ONNX model, such as YOLO26, and adds them to `detections`:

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

### Options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--onnx PATH` | required | The model: a path, or a file name in the [models folder](#models) (`--onnx yolo26n.onnx`) |
| `--conf C` | 0.25 | Minimum score of a detection |
| `--classes A,B` | all | Classes to keep, by name (`person,car`) or number (`0,2`). An unknown name is an error that lists the model's classes |
| `--on-error` | `pass` | See [When a line fails](../README.md#when-a-line-fails) |

### Models

`vpipe-detect` assumes the model does its own post-processing: its output is the final list of detections, with no NMS or decoding left to run. YOLO26 works this way. Export it with [Ultralytics](https://docs.ultralytics.com/modes/export/), into the models folder, `~/.local/share/vpipe/models` (or `$VPIPE_MODELS`):

```bash
mkdir -p ~/.local/share/vpipe/models && cd ~/.local/share/vpipe/models
uvx --from ultralytics yolo export model=yolo26n.pt format=onnx nms=False
# downloads yolo26n.pt, writes yolo26n.onnx (640x640 input) next to it
```

`--onnx yolo26n.onnx` then finds it from any directory. A path still works, and a file of that name in the current directory wins over the folder. vpipe downloads no model itself. [`uvx`](https://docs.astral.sh/uv/guides/tools/) runs Ultralytics in a throwaway environment: it pulls PyTorch, which is too heavy to be a dependency of vpipe. If the export asks for packages it can't install (`onnx`, `onnxslim`, ...), add them with `--with onnx --with onnxslim`.

Pass `nms=False` explicitly: with Ultralytics 8.4.184, an export without it produced YOLO26's older head, `(1, 84, 8400)`, which `vpipe-detect` rejects.

Such a model has:

- one `(1, 3, H, W)` input, of a fixed size, RGB in `[0, 1]`,
- one `(1, N, 6)` output: `x1, y1, x2, y2` in input pixels, `score`, `class` (N = 300 for YOLO26),
- its class names in the file's metadata (`names`), as Ultralytics writes them.

Any other model is rejected when it loads, with the shape that was found. That includes YOLOv8 and YOLO11, whose `(1, 4 + classes, anchors)` output still needs NMS. A model with another pre- or post-processing needs its own plugin, which takes a few lines with the [SDK](../README.md#writing-a-plugin).

The one pre-processing step `vpipe-detect` does is the resize, which can't be in the model, since it depends on the camera: the frame is letterboxed to the model's input (resized without stretching, padded with gray 114), as YOLO models expect.

### How a frame is processed

Everything up to the model's output runs on the device, in two functions compiled with `TinyJit`. The letterbox is compiled for each frame size. The model is compiled once, for its input size, so a camera of a new size doesn't recompile it. Only the model's 300 × 6 floats (7 KB) come back to the host.

```mermaid
flowchart LR
    SHM[("Frame in shared memory<br/>1920×1080 uint8")] -->|"frame_tensor:<br/>one uint8 copy"| GPU
    subgraph GPU ["On the device"]
        direction TB
        LB["letterbox (TinyJit per frame size):<br/>resize to 640×360,<br/>gray bands to 640×640, float"] --> YOLO["YOLO26 (TinyJit, once):<br/>(1, 300, 6) detections"]
    end
    GPU -->|"7 KB"| HOST
    subgraph HOST ["On the host (NumPy)"]
        direction TB
        CONF["--conf, --classes"] --> MAP["Letterbox.to_frame:<br/>boxes in frame pixels"]
    end
    HOST --> JSON["detections[] in the line"]
```

The frame stays at full resolution in shared memory: resizing is the model's pre-processing, done on the device after the copy, so the next stages (Re-ID crops, a visual sink) work on the original pixels. Keep `vpipe-source` at the camera's resolution, and use its `--width/--height` only when no stage needs the full resolution (a 4K camera with a 640 px detector, for instance: the arena and the copy are then 4× smaller or more).

### Speed

Measured with YOLO26n on an RTX 2070 (CUDA), 1080p frames:

| Step | Time |
| :--- | :--- |
| Copy of the uint8 frame to the GPU | ~8 ms per frame |
| Letterbox + model + readback | ~16.5 ms per frame |
| Whole pipeline `vpipe-source --video \| vpipe-detect \| vpipe-stats \| vpipe-sink` | 45 fps |
| Warm-up, before the first frame | ~26 s |

**Warm-up.** Tinygrad schedules and compiles the model's kernels the first time it runs it, and `TinyJit` captures them on the second run. `vpipe-detect` does both on a gray image when it starts, before reading `stdin`, and logs how long it took. YOLO26 takes about 26 s, mostly in its `TopK` (YOLOv8 took 8 s). After that, the first frame of each new size takes about 1.5 s, for its letterbox. Live sources drop frames meanwhile (`--on-full drop`). For a short input, such as a single image, raise the source's `--drain-timeout`: it otherwise gives up on the slots after 2 s without progress and removes the arena before the detector has read the frame.

```bash
vpipe-source --video photo.jpg --drain-timeout 60 | vpipe-detect --onnx yolo26n.onnx | vpipe-sink
```

### Testing

`tests/unit/test_detect.py` builds tiny end-to-end models with the `onnx` package (a dev dependency, see `tests/tiny_detector.py`), so no model file is needed. Their first detection is scored with the mean of the model's input, which checks that every frame reaches the model, including when `TinyJit` replays its kernels on the CPU's zero-copy tensors. `tests/integration/` runs the `vpipe-detect` command between `vpipe-source` and `vpipe-sink`, and checks the boxes in frame pixels.
