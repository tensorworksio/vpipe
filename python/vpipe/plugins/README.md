# `python/vpipe/plugins` — Official plugins

Pipeline stages built on the [Python SDK](../README.md). Each one is a `VPipePlugin` with its own command, declared in `[project.scripts]` of `pyproject.toml`. Models are ONNX files run by Tinygrad, on the device set by `DEV` (`CUDA`, `METAL`, `AMD`, `CL`, `CPU`, …). When it's unset, Tinygrad picks the best available one: Metal on macOS, a GPU or the CPU on Linux. To write your own, see [Writing a plugin](#writing-a-plugin).

| Command | Module | Status | What it adds |
| :--- | :--- | :--- | :--- |
| `vpipe-detect` | `detect.py` | ✅ Available | `detections[]` from an end-to-end model such as YOLO26 |
| `vpipe-track` | `track.py`, `bytetrack.py` | ✅ Available | A `track_id` per detection, the same for one object on every frame (ByteTrack) |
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

**Warm-up.** Tinygrad schedules and compiles the model's kernels the first time it runs it, and `TinyJit` captures them on the second run. `vpipe-detect` does both on a gray image when it starts, before reading `stdin`, and logs how long it took. When `stderr` is a terminal, it shows Tinygrad's own progress meanwhile (`DEBUG=1` for the warm-up only): the kernels scheduled and a `compiling` bar. In a log file it stays quiet, since the bar redraws itself. YOLO26 takes about 26 s, mostly in its `TopK` (YOLOv8 took 8 s). After that, the first frame of each new size takes about 1.5 s, for its letterbox. Live sources drop frames meanwhile (`--leaky`). For a short input, such as a single image, raise the source's `--drain-timeout`: it otherwise gives up on the slots after 2 s without progress and removes the arena before the detector has read the frame.

```bash
vpipe-source --video photo.jpg --drain-timeout 60 | vpipe-detect --onnx yolo26n.onnx | vpipe-sink
```

### Testing

`tests/unit/test_detect.py` builds tiny end-to-end models with the `onnx` package (a dev dependency, see `tests/tiny_detector.py`), so no model file is needed. Their first detection is scored with the mean of the model's input, which checks that every frame reaches the model, including when `TinyJit` replays its kernels on the CPU's zero-copy tensors. `tests/integration/` runs the `vpipe-detect` command between `vpipe-source` and `vpipe-sink`, and checks the boxes in frame pixels.

---

## `vpipe-track`

Follows each object across frames with [ByteTrack](https://arxiv.org/abs/2110.06864), and gives its detections the same `track_id` on every frame. Put it after a detector:

```bash
vpipe-source --video street.mp4 \
  | vpipe-detect --onnx yolo26n.onnx --conf 0.1 \
  | vpipe-track \
  | vpipe-sink | jq -c '[.detections[] | {class, track_id}]'
```

```json
[{"class":"person","track_id":1},{"class":"car","track_id":2},{"class":"car","track_id":null}]
```

It reads the boxes and scores of `detections`, never the pixels, and runs no model: about 1.5 ms per frame for 20 objects, on the CPU. A model can't track by itself, since it keeps nothing from one frame to the next: Ultralytics' `model.track()`, for instance, runs its trackers in Python around the model too.

| Field | Content |
| :--- | :--- |
| `track_id` | Added to each detection of a tracked object: an integer, the same on every frame of that object, counting from 1. A detection without a confirmed track has none (a new object on its first frame, a doubtful detection), and loses any `track_id` it came with |

### How a frame is processed

Each track has a Kalman filter that predicts where its object is now, from its position and speed. The predictions are matched to the detections by IoU (the overlap of the boxes), with an optimal assignment ([SciPy's `linear_sum_assignment`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)), in two rounds:

```mermaid
flowchart TD
    DET["detections of the frame"] --> SPLIT{"score"}
    SPLIT -->|"≥ --track-thresh"| HIGH["confident"]
    SPLIT -->|"between --low-thresh<br/>and --track-thresh"| LOW["doubtful"]
    SPLIT -->|"≤ --low-thresh"| DROP["ignored"]
    TRACKS["every track: predicted to this frame"] --> R1
    HIGH --> R1["round 1: IoU weighted by score"]
    R1 -->|"tracks left that were<br/>matched on the last frame"| R2["round 2: IoU"]
    LOW --> R2
    R2 -->|"still unmatched"| LOST["lost: predicted on,<br/>forgotten after --track-buffer frames"]
    R1 -->|"confident detections left"| NEW["new track when ≥ --new-track-thresh:<br/>its id on its 2nd frame"]
```

The second round is ByteTrack's idea: a doubtful detection that lines up with a track is the same object, blurred or partly hidden, so it keeps the track alive instead of being thrown away. A detection that matches no track only starts one when it is confident.

- **Sources.** Each arena (`memory.shm_name`) has its own tracks, so the same box in two cameras is two objects. Ids are unique across all of them.
- **Skipped frames.** The filters predict one step per frame since the last one, counted with `frame_id`. That count includes the frames that a live source skipped while the pipeline was busy (`--leaky downstream`), so a fast object is still found where it went. The still frames that `mpdecimate` removes aren't counted: nothing moved during them. A line without `frame_id` counts as the next frame. When `frame_id` goes back (a source restarted under the same name), the tracks of that arena start over.
- **Classes.** Like the reference, boxes of all classes are matched together: a car that the detector calls a truck on one frame keeps its id. Each detection keeps its own `class`.
- **Doubtful detections need a low `--conf`.** `vpipe-detect` drops detections scored under its `--conf` (0.25 by default). Lower it to 0.1 to give the second round the detections between 0.1 and 0.5: `vpipe-track` keeps them out of new tracks anyway.

### Options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--track-thresh S` | 0.5 | Detections scored at least `S` are matched in the first round. Lower ones only extend tracks, in the second |
| `--low-thresh S` | 0.1 | Detections scored at most `S` are ignored |
| `--new-track-thresh S` | 0.6 | Score a detection needs to start a track |
| `--match-thresh C` | 0.8 | Highest cost of a first-round match: `1 − IoU × score` |
| `--track-buffer N` | 30 | Frames a lost object is remembered, to give it back its id when it reappears |
| `--on-error` | `pass` | See [When a line fails](../README.md#when-a-line-fails). A line whose `detections` aren't valid fails, and leaves the tracks as they were |

The defaults are those of the [reference implementation](https://github.com/ifzhang/ByteTrack) (MIT), which `bytetrack.py` ports to NumPy and SciPy.

### Testing

`tests/unit/test_track.py` runs the tracker on synthetic boxes: objects that move, cross, get occluded, blurred (low scores) or seen only every third frame, in one source or several. The port was also checked against [supervision](https://github.com/roboflow/supervision)'s ByteTrack, another port of the reference: on 20 random scenes of 6 moving objects, with missed detections, low scores and false positives, both gave the same tracks to all 24,086 detections. `tests/integration/` runs the `vpipe-track` command after `vpipe-detect`, on one source and on two, and checks that each source's object keeps one id of its own.

---

## Writing a plugin

A plugin is any executable that reads JSONL on `stdin` and writes JSONL on `stdout`, so it can be written in any language. In Python, subclass `VPipePlugin` and override `process_frame`. This one reads each frame without copying it and adds one field. Save it as `mean_plugin.py`:

```python
from vpipe import VPipePlugin


class MeanPlugin(VPipePlugin):
    """Adds the mean pixel value of each frame (shown by --help)."""

    def process_frame(self, frame, meta):
        # frame: (H, W, C) uint8 array that points straight into shared memory. Read it, never write to it.
        print("logs are safe here: they go to stderr")
        meta["mean_pixel"] = float(frame.mean())
        return meta  # or None, to drop the frame


if __name__ == "__main__":
    MeanPlugin.main()
```

Run it on synthetic frames, where every pixel of frame N has the value N, from the development environment (`./install.sh --dev`):

```bash
vpipe-source --lavfi "nullsrc=size=640x480:rate=30,format=gbrp,geq=r=N:g=N:b=N" --frames 20 --pool-size 8 \
  | uv run python mean_plugin.py \
  | vpipe-sink \
  | jq -c '{frame_id, slot: .memory.slot_id, mean_pixel}'
```

20 frames go through only 8 slots, because `vpipe-sink` returns each slot to the pool:

```json
{"frame_id":0,"slot":0,"mean_pixel":0.0}
...
{"frame_id":19,"slot":3,"mean_pixel":19.0}
```

`main()` parses the command line (`--help`, `--on-error`, and your own options), then `run()` reads `stdin`, checks each line, maps the arena once, and protects `stdout`, so that a stray `print()` can't corrupt the stream. An exception doesn't stop the pipeline: by default the line goes on with an `errors` entry. The [SDK README](../README.md#writing-a-plugin) covers the `process_frame` contract, detections, command-line options, models and running a model with Tinygrad.

**As a command.** A plugin doesn't need to live in this repository: copy [`examples/plugin-template`](../../../examples/plugin-template/README.md), a project of its own that depends on `vpipe` and declares its command. `uv tool install .` then puts the command on the `PATH`, and it goes anywhere in a pipeline:

```bash
uv tool install .   # vpipe-brightness goes into ~/.local/bin
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx | vpipe-brightness | vpipe-sink
```
