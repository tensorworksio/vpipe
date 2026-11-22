# `python/vpipe` — Python Plugin SDK

This package is what plugin authors import. It provides **`VPipePlugin`**, a base class that turns one method into a complete pipeline stage: `process_frame()` for a plugin that reads the pixels, or `process_meta()` for one that reads only the JSON. It also re-exports the native **`PyShmArena`** from [`vpipe._core`](../../crates/vpipe-py/README.md). The official plugins are projects of their own in [`plugins/`](../../plugins/README.md), built like the plugin of [Writing a plugin](#writing-a-plugin).

| File | Content |
| :--- | :--- |
| `__init__.py` | Public API: `PyShmArena`, `VPipePlugin`, `Frame`, `Meta`, `Detection`, `check_detection`, `ProtocolError`, `find_model`, `model_arg`, `models_dir`, `class_names`, `read_labels`, `onnx_metadata`, `VPIPE_VERSION`, `shm_dir`, `shm_path` |
| `py.typed` | Tells type checkers that the package has type annotations |
| `plugin.py` | `VPipePlugin`: stdio loop, `stdout` protection, zero-copy frame view, `process_frames`, `process_meta`, `emit`, `finish` |
| `models.py` | `models_dir()`, `find_model()`, `model_arg()`: where plugins find their models. `class_names()`, `read_labels()`, `onnx_metadata()`: their class names |
| `protocol.py` | `check_line()`: checks that a JSONL line points at a frame the SDK can read. `Detection` and `check_detection()`: one entry of `detections` |
| `tensor_bridge.py` | `frame_tensor()`, `crop()`, `to_nchw()`, `letterbox()`, `crop_batch()`: frames → `tinygrad.Tensor` model inputs. `InputSpec`, `batch_sizes()`: the input of a model that reads crops, and the batches to compile it for |
| `_core.pyi` | Type stub for the compiled Rust module |
| `_core.*.so` | Compiled Rust module (build output, not committed) |

---

## Writing a plugin

A plugin is any executable that reads JSONL on `stdin` and writes JSONL on `stdout`, so it can be written in any language. In Python, subclass `VPipePlugin` and override `process_frame`, or `process_meta` for a plugin that reads only the JSON (see [Plugins that read only the JSON](#plugins-that-read-only-the-json-process_meta)): the SDK reads the lines, maps the frames, protects `stdout`, and handles errors and command-line options. A plugin needs no change to vpipe, and no fork of this repository: it is a project of its own that depends on `vpipe` and installs its command, which then goes anywhere in a pipeline, like the official plugins.

### A plugin as a project of its own

This one adds the mean brightness of each frame to its line, and drops the frames darker than `--min`. The plugin is a package: the plugin class in `__init__.py`, `__main__.py` to run it with `python -m`, and next to them any module that only it uses. The [official plugins](../../plugins/README.md) are built the same way.

```text
vpipe-brightness/
├── pyproject.toml           # depends on vpipe, declares the vpipe-brightness command
├── README.md                # the command: what it adds, its options
├── src/vpipe_brightness/
│   ├── __init__.py          # BrightnessPlugin(VPipePlugin)
│   └── __main__.py          # python -m vpipe_brightness
└── tests/
    └── test_brightness.py   # process_frame on a NumPy frame, no pipeline needed
```

```mermaid
flowchart LR
    SRC["vpipe-source"] -->|"JSONL"| PLUGIN["vpipe-brightness<br/>(your process_frame)"]
    PLUGIN -->|"JSONL + brightness"| SINK["vpipe-sink"]
    SHM[("shared memory")] -.->|"read-only frame"| PLUGIN
```

`pyproject.toml` declares the command, as `vpipe-<name> = "<package>:<Class>.main"`:

```toml
[project]
name = "vpipe-brightness"
version = "0.1.0"
description = "A vpipe plugin that adds the mean brightness of each frame"
requires-python = ">=3.12"
dependencies = ["vpipe"]

# The commands this package installs: each one is a pipeline stage
[project.scripts]
vpipe-brightness = "vpipe_brightness:BrightnessPlugin.main"

[dependency-groups]
dev = ["pytest>=8.0"]

[build-system]
requires = ["uv_build>=0.10,<0.11"]
build-backend = "uv_build"

# vpipe isn't on PyPI yet: see Where vpipe comes from
[tool.uv.sources]
vpipe = { git = "https://github.com/tensorworksio/vpipe" }
```

`src/vpipe_brightness/__init__.py`, the plugin. Its docstring is what `--help` shows:

```python
"""A vpipe plugin: adds the mean brightness of each frame to its line."""

import argparse

from vpipe import Frame, Meta, VPipePlugin


class BrightnessPlugin(VPipePlugin):
    """Adds the mean brightness of each frame (0-255) as `brightness`.

    With --min, drops the frames darker than that.
    """

    def __init__(self, min_brightness: float = 0.0) -> None:
        super().__init__()
        self.min_brightness = min_brightness

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--min",
            type=float,
            default=0.0,
            help="drop the frames darker than this (default: keep them all)",
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "BrightnessPlugin":
        return cls(args.min)

    def process_frame(self, frame: Frame, meta: Meta) -> Meta | None:
        # frame: read-only (H, W, 3) uint8 RGB view on shared memory
        brightness = float(frame.mean())
        if brightness < self.min_brightness:
            return None  # dropped: the SDK releases its slot
        meta["brightness"] = brightness
        return meta
```

`src/vpipe_brightness/__main__.py`:

```python
from . import BrightnessPlugin

BrightnessPlugin.main()
```

`tests/test_brightness.py`. `process_frame` takes a NumPy array and a `dict`, so it is tested without a pipeline:

```python
import numpy as np
from vpipe_brightness import BrightnessPlugin

from vpipe import Frame


def _frame(value: int) -> Frame:
    frame = np.full((48, 64, 3), value, dtype=np.uint8)
    frame.flags.writeable = False  # like the frames of a pipeline
    return frame


def test_adds_the_brightness() -> None:
    meta = BrightnessPlugin().process_frame(_frame(100), {"frame_id": 7})
    assert meta == {"frame_id": 7, "brightness": 100.0}


def test_drops_dark_frames() -> None:
    plugin = BrightnessPlugin.from_argv(["--min", "50"])
    assert plugin.process_frame(_frame(10), {}) is None
    assert plugin.process_frame(_frame(60), {}) is not None
```

`Frame` (the read-only `(H, W, C)` uint8 array) and `Meta` (the line, a `dict`) are exported by `vpipe` for type annotations, and the package ships a `py.typed` marker, so `mypy --strict` checks plugins against the SDK.

#### Where vpipe comes from

`vpipe` isn't on PyPI yet, so `[tool.uv.sources]` tells `uv` where to get it:

| Source | Line in `[tool.uv.sources]` | Notes |
| :--- | :--- | :--- |
| Git (default) | `vpipe = { git = "https://github.com/tensorworksio/vpipe" }` | Pin a release with `tag = "..."` or `rev = "..."`. The repository is private for now: `git` must be able to clone it (an SSH key or a credential helper) |
| A local checkout | `vpipe = { path = "../vpipe" }` | `uv` caches the build until vpipe's `pyproject.toml` changes: after a `git pull` there, rebuild it with `uv sync --reinstall-package vpipe` |

Either way, `uv` builds vpipe from source, which needs Rust: run vpipe's `./install.sh` first, which also installs `vpipe-source` and `vpipe-sink`.

#### Run it, test it, install it

```bash
uv run pytest                      # the tests, in .venv (created on the first run)
uv run vpipe-brightness --help     # the docstring and the options
```

Run it on synthetic frames, where every pixel of frame N has the value N:

```bash
vpipe-source --lavfi "nullsrc=size=640x480:rate=30,format=gbrp,geq=r=N:g=N:b=N" --frames 20 --pool-size 8 \
  | uv run vpipe-brightness --min 5 \
  | vpipe-sink \
  | jq -c '{frame_id, slot: .memory.slot_id, brightness}'
```

Frames 0 to 4 are darker than 5: the plugin drops them, and the SDK frees their slots. The other 15 go through only 8 slots, because `vpipe-sink` returns each slot to the pool:

```json
{"frame_id":5,"slot":5,"brightness":5.0}
...
{"frame_id":19,"slot":3,"brightness":19.0}
```

Then install the command, in an environment of its own:

```bash
uv tool install .                  # vpipe-brightness goes into ~/.local/bin
uv tool install --reinstall .      # after a change
uv tool uninstall vpipe-brightness
```

It goes anywhere in a pipeline, like the official plugins:

```bash
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx | vpipe-brightness | vpipe-sink
```

`main()` parses the command line (`--help`, `--on-error`, and your own options) and builds the plugin. Then `run()` reads `stdin`, checks each line, maps the arena once, and protects `stdout`: a `print()` goes to `stderr`, and can't corrupt the stream. An exception doesn't stop the pipeline: by default the line goes on with an `errors` entry (see [When a line fails](#when-a-line-fails)). `BrightnessPlugin().run()` also works, without the command-line options.

To try an idea in vpipe's development environment (`./install.sh --dev`), a plugin can also be a single script that ends with `BrightnessPlugin.main()`, run with `uv run python brightness.py`.

### The `process_frame` contract

| | |
| :--- | :--- |
| **`frame`** | Read-only `np.ndarray` of shape `(H, W, C)`, `uint8`, RGB, pointing **into shared memory**. Writing to it raises `ValueError`. Copy it (`frame.copy()`) if you need its pixels after returning: once the sink releases the slot, the source refills it with a new frame. |
| **`meta`** | The parsed JSON line. Add your results (usually in `meta["detections"]`, or in `det["attributes"]` for per-object data) and keep every field you don't know. |
| **return** | The enriched `meta`. It becomes the next line on `stdout`. Return `None` to drop the frame (a filter): the SDK releases its slot, since no later stage will see the line. |
| **logging** | `print()` and `logging` are safe. They go to `stderr`. |
| **slots** | Don't call `release_slot`. The sink releases the frames you pass on, and the SDK the ones you drop. |

### One frame of each source at once (`process_frames`)

A model runs faster on a batch of frames than on each frame alone: about 30% more frames per second for YOLOv8m at a batch of 3, on an RTX 2070. When several sources feed one pipeline, a plugin can override `process_frames(frames, metas)` instead of `process_frame`: it gets the lines that are already waiting, at most **one per source** (arena), and returns one entry per frame, the enriched `meta` or `None`, like `process_frame`.

- The SDK never waits to fill a batch: when the plugin keeps up, a batch holds one frame. It fills up when the plugin falls behind, which is when it helps.
- `self.sources` is the number of sources seen so far: the most a batch holds, and the batch size to compile a model for.
- The lines of each source stay in order. A line may pass a line of another source, when that one waits behind another line of its own source.
- A line that fails on its own (invalid JSON, a `ProtocolError`) is handled alone, and the others still make a batch. If `process_frames` raises, every line of the batch fails (see [When a line fails](#when-a-line-fails)).

The default `process_frames` calls `process_frame` on each frame. Batch the frames of one source with `vpipe.tensor_bridge` instead, as `vpipe-ocr` does with the crops of a frame: that doesn't need several sources.

### Plugins that read only the JSON (`process_meta`)

Some plugins work during the frame lifecycle, between `vpipe-source` and `vpipe-sink`, without reading the pixels: a tracker reads only the boxes of the lines. Such a plugin overrides `process_meta(meta)` instead of `process_frame`: the SDK then maps no arena and releases no slot, and the plugin costs nothing per frame beyond its own work. What consumes the finished stream after `vpipe-sink` (counting, alerts, MQTT) isn't a plugin: it is `jq` or a script of your own, reading the lines that the sink echoes (see the [examples](../../examples)). This one adds the number of detections of each class to each line, and writes the totals at the end:

```python
from collections import Counter

from vpipe import Meta, VPipePlugin


class ClassesPlugin(VPipePlugin):
    """Adds the number of detections of each class to each line, and writes the
    totals at the end."""

    def __init__(self) -> None:
        super().__init__()
        self.totals: Counter[str] = Counter()

    def process_meta(self, meta: Meta) -> Meta:
        classes = Counter(d["class"] for d in meta.get("detections", []))
        self.totals.update(classes)
        meta["classes"] = dict(classes)
        return meta

    def finish(self) -> None:
        self.emit({"totals": dict(self.totals)})
```

```bash
vpipe-source --video street.mp4 | vpipe-detect --onnx yolo26n.onnx | vpipe-classes \
  | vpipe-sink | jq -c '.classes // .totals'
```

| | |
| :--- | :--- |
| **`meta`** | Any JSON object: the line of a frame, with or without its slot, or a line that another plugin wrote with `emit`. The SDK doesn't check it. Keep every field you don't know. |
| **return** | The enriched `meta`, always. The plugin can't tell whether `vpipe-sink` already released the line's slot, so it can't drop the line: returning `None` is an error, and `--on-error drop` isn't offered. Filter after `vpipe-sink`, with `jq 'select(...)'`. |
| **holding lines** | A plugin that needs the next lines before it can finish this one, such as a tracker that takes one frame of every source in the order of their times, returns a **list** of the lines to pass on now: `[]` holds `meta`, and a later call returns it in its list. It must pass on every line it holds, by `finish()` at the latest (with `emit`): before `vpipe-sink`, a held line holds its slot too, and its source waits for free slots. |
| **`emit(meta)`** | Writes a line of the plugin's own, at once: a summary, a result that arrives late. It works from any thread while `run()` runs, for a worker that answers later. Called from `process_meta`, the line comes before the one being processed. Plugins that override `process_frame` have it too. |
| **`finish()`** | Called at the end of the input, after the last line, while `emit` still works: write a summary, wait for a worker. If it raises, the plugin exits with status 1. Plugins that override `process_frame` have it too. |
| **stale frames** | Not skipped: without the pixels, a stale line costs nothing to pass on. |

A plugin overrides one of the two methods: overriding both raises `TypeError` when the class is defined. Like any plugin, it is a project of its own: [`vpipe-track`](../../plugins/vpipe-track/README.md) is one.

### Detections

Results about objects go in `meta["detections"]`, in the format of the [protocol](../../crates/vpipe-cli/README.md#the-message-format-jsonl), so any later stage can use them without knowing your plugin: `vpipe-view` draws them, Re-ID crops them. `vpipe.Detection` types one entry for mypy:

```python
from vpipe import Detection

detections: list[Detection] = meta.setdefault("detections", [])
detections.append({"class": "person", "score": 0.9, "bbox": [x1, y1, x2, y2]})
```

| Key | Type | |
| :--- | :--- | :--- |
| `class` | `str` | Required. The label shown by viewers |
| `score` | `float` in [0, 1] | Required |
| `bbox` | `[x1, y1, x2, y2]` | Required. Pixels of the frame in shared memory, with `x1 <= x2` and `y1 <= y2` |
| `id` | `str` | Optional. Unique within the line (`det_0`, …) |
| `track_id` | `int` ≥ 0 | Optional. The same for one object across the frames of a source, written by a tracker such as [`vpipe-track`](../../plugins/vpipe-track/README.md) |
| `parent_track_id` | `int` ≥ 0 | Optional. The `track_id` of the object this one is part of, such as the car of a plate (`vpipe-track --attach`) |
| `attributes` | `dict` | Optional. Per-object results of later stages, such as `reid` |

Keep the keys you don't know, in a detection as in the line. `vpipe.check_detection(d)` returns `d` typed as a `Detection`, or raises `ProtocolError`: call it in your plugin's tests on what it writes. The SDK doesn't check the detections it passes on.

### Command-line options

Every plugin started with `main()` gets `--help` (which shows the class docstring) and `--on-error pass|drop|raise`, or `pass|raise` with `process_meta` (see [When a line fails](#when-a-line-fails)). To add options, override two class methods: `add_arguments` declares them on an `argparse` parser, and `from_args` builds the plugin from the parsed values.

```python
class ThresholdPlugin(VPipePlugin):
    """Keeps the frames brighter than a threshold."""

    def __init__(self, threshold: float) -> None:
        super().__init__()
        self.threshold = threshold

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--threshold", type=float, default=128.0)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ThresholdPlugin":
        return cls(args.threshold)

    def process_frame(self, frame: np.ndarray, meta: dict[str, Any]) -> dict[str, Any] | None:
        return meta if frame.mean() > self.threshold else None
```

```bash
... | python threshold.py --threshold 100 --on-error drop | vpipe-sink
```

`from_argv(argv)` does the same as `main()` without running the plugin, which is handy in tests.

Conventions, so that every plugin takes the same flags:

- A model plugin takes its model as `--onnx PATH`, with `type=vpipe.model_arg` (see [Models](#models)).
- The Tinygrad device isn't a flag: Tinygrad reads it from the `DEV` environment variable (`DEV=CUDA`, `DEV=METAL`, `DEV=CPU`, …), and picks the best available one when it's unset.

### Models

vpipe hosts and downloads no model: users export or copy their ONNX files themselves. To spare them a path on every command line, the models live in one folder, `vpipe.models_dir()`: `$VPIPE_MODELS`, or `vpipe/models` in the user's data directory (`$XDG_DATA_HOME`, `~/.local/share` by default, on macOS too).

```python
parser.add_argument("--onnx", required=True, type=model_arg, help="Re-ID model")
```

With `type=vpipe.model_arg`, `--onnx` takes a path, or a bare file name looked up in that folder (`--onnx osnet.onnx`), and passes the plugin the file's path. A path to an existing file always wins. A missing model is a usage error (exit status 2) that says where it was looked for, instead of a traceback from the model loader. `vpipe.find_model(name)` does the lookup outside `argparse`.

A model's classes have names in its file when Ultralytics exported it (the `names` entry of the ONNX metadata), and often in a labels file next to it otherwise: one name per line, in the order of the model's classes. `vpipe.class_names(model_path, labels)` returns them by class number: those of the labels file when one is given, otherwise those of the file's metadata, otherwise none (`{}`), and the classes are then known by their number. A plugin takes the labels file as `--labels FILE`, with `type=model_arg` too, so that a labels file in the models folder is found by name:

```python
parser.add_argument("--labels", type=model_arg, help="class names, one per line")
...
names = class_names(args.onnx, args.labels)  # {0: "green", 1: "left,red", ...}
```

### Running a model with Tinygrad (sketch)

Models are ONNX files, run through Tinygrad so the same plugin works on CUDA, Metal, AMD, OpenCL or CPU. Kernels are compiled on the first frame and cached. With `@TinyJit`, later frames replay the compiled kernels without going through the Python graph again.

```python
import argparse
from typing import Any

import numpy as np
from tinygrad import Device, Tensor, TinyJit
from tinygrad.nn.onnx import OnnxRunner

from vpipe import VPipePlugin, model_arg
from vpipe.tensor_bridge import crop_batch


class ReIDPlugin(VPipePlugin):
    """Adds a Re-ID embedding to every person."""

    def __init__(self, model_path: str) -> None:
        super().__init__()
        self.runner = OnnxRunner(model_path)  # loaded once, not on every frame
        self.embed = TinyJit(self._embed)

    def _embed(self, person: Tensor) -> Tensor:
        # The crop is copied to the GPU here, inside the JIT, then normalized
        inp = person.to(Device.DEFAULT).permute(0, 3, 1, 2).float() / 255
        return next(iter(self.runner({"input": inp}).values())).realize()

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--onnx", required=True, type=model_arg, help="Re-ID model")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ReIDPlugin":
        return cls(args.onnx)

    def process_frame(self, frame: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
        people = [d for d in meta.get("detections", []) if d["class"] == "person"]
        if not people:
            return meta
        for det in people:
            # (1, 256, 128, 3) uint8, resized on the host: only the crop goes to the GPU
            person = crop_batch(frame, [det["bbox"]], (256, 128))
            emb = self.embed(person).numpy()
            det.setdefault("attributes", {})["reid"] = emb.ravel().tolist()
        return meta


if __name__ == "__main__":
    ReIDPlugin.main()
```

Model-specific normalization (mean, std) goes after the division. Every crop has the same shape, whatever the size of the person: the model then runs on fixed shapes, which `TinyJit` compiles once, on its first two calls, and replays after. See below for what each helper does, and why the copy to the GPU belongs inside the `TinyJit` function.

### From frames to Tinygrad tensors (`vpipe.tensor_bridge`)

`Tensor(frame)` doesn't work on a GPU: the frame is a read-only view, and Tinygrad's copy to a device asks for a writable buffer. The bridge handles that, and prepares model inputs:

| Function | Returns |
| :--- | :--- |
| `frame_tensor(frame)` | The frame as an `(H, W, C)` uint8 tensor **in host memory**, which wraps the slot without a copy. `.to(device)` copies it **once, as uint8** (3 bytes per pixel, 4× less than float32), when it runs: do it inside the model's `TinyJit` function, and before `process_frame` returns, since the source refills the slot after the sink releases it |
| `crop(image, bbox)` | The part of the image inside `[x1, y1, x2, y2]`, widened to whole pixels and clamped to the image. `ValueError` when nothing is left. Lazy: computed on the device, with no copy back to the host |
| `to_nchw(image, size=None)` | The `(1, C, H, W)` float32 batch most models take, scaled to `[0, 1]`, and resized to `size = (height, width)` with bilinear interpolation when given |
| `letterbox(image, size, fill=114)` | The same batch, resized to fit `size` **without stretching**: the image is centered and the rest is filled with gray `fill`, as YOLO models expect. Also returns a `Letterbox`, whose `to_frame(boxes)` maps `[x1, y1, x2, y2]` boxes from the model input back to the image's pixels |
| `crop_batch(frame, boxes, size, batch=None)` | The parts of the **frame** (not a tensor) inside `boxes`, each stretched to `size = (height, width)` with bilinear interpolation, as an `(N, height, width, C)` uint8 tensor in host memory, like `frame_tensor`'s. The crops are made on the host (about 0.3 ms for a 64×128 crop), so that only they are copied: a few KB per box instead of the whole frame. A box that spills over the border repeats the border pixels. With `batch`, the crops are padded with black ones up to that many, for a model compiled for a fixed batch |
| `InputSpec.read(path, shape, dtype)` | What the image input of a model that reads crops looks like, from its shape and dtype in `OnnxRunner(path).graph_inputs`: its `layout` (`NHWC` or `NCHW`), `size`, `channels` (1 or 3), `dtype` (uint8 when the model normalizes the pixels itself, float otherwise) and fixed `batch` (or `None`). Any other input is a `ValueError` that names the model |
| `batch_sizes(fixed, most)` | The batch sizes to compile such a model for: its `fixed` batch, or 1, 2, 4, … up to `most`. Give each size its own `OnnxRunner` and `TinyJit`, which replay fixed shapes only, and send a frame's crops to the smallest batch they fit in |

Use `letterbox` for detectors, which look at the whole frame, and `crop_batch` for models that look at small parts of it (OCR, Re-ID, classifiers). A detector's boxes come out in model-input pixels: map them back with `to_frame` before writing them to `meta`, since every `bbox` in the protocol is in pixels of the frame in shared memory.

```python
@TinyJit
def detect(frame: Tensor) -> Tensor:
    image = frame.to(Device.DEFAULT)            # one uint8 copy to the GPU
    batch, _ = letterbox(image, (640, 640))     # resize + pad + float, on the GPU
    return model(batch).realize()

rows = detect(frame_tensor(frame)).numpy()     # the frame wrapped, not copied
box = Letterbox.fit(frame.shape[:2], (640, 640))
boxes = box.to_frame(rows[:, :4])              # (N, 4) model pixels -> frame pixels
```

**Copy inside `TinyJit`.** `frame_tensor` and `crop_batch` return tensors in host memory (Tinygrad's `NPY` device), already realized, which a `TinyJit` function takes as inputs. Their `.to(device)` inside the function is captured with the model's kernels and replayed at each call. Outside of a JIT, realizing a tensor makes Tinygrad look through every live tensor first, which takes milliseconds once a model is loaded: next to a YOLO detector, copying a 1080p frame took 12 ms that way, against 1.8 ms inside the JIT, letterbox included (RTX 2070). Tinygrad runs no kernel on a host tensor: move it to the device before cropping or resizing it.

Resizing in the plugin rather than in `vpipe-source` (`--width/--height`) keeps the full-resolution frame in shared memory for the next stages: the sink draws on it, and Re-ID crops it. Once the frame is on the GPU, the resize costs about 0.25 ms for 1080p → 640×640 (RTX 2070, JIT-compiled).

`Device.DEFAULT` is Tinygrad's default device, set with the `DEV` environment variable. `frame_tensor` takes whole frames only: to work on a part of the frame on the device, crop the tensor once it is there. For small parts that a model takes at a fixed size, prefer `crop_batch`: copying a 1080p frame (6 MB) to read a few plates of 25 KB wastes time, and `crop`'s shape changes with every box, so Tinygrad compiles new kernels for each new size, while `crop_batch`'s doesn't.

Tinygrad's CPU device needs `clang` to compile its kernels (`apt install clang` on Linux, the Xcode command line tools on macOS).

---

## Execution loop of `VPipePlugin.run()`

```mermaid
flowchart TD
    START["plugin.run()"] --> DUP["Protect stdout:<br/>real_out = os.dup(1)<br/>os.dup2(2, 1), so print() goes to stderr"]
    DUP --> READ["read the lines waiting on stdin<br/>(blocks only when none waits)"]
    READ --> SKIP["leaky downstream: skip the frames that have<br/>a newer one of their arena waiting, release their slots<br/>(not with process_meta)"]
    SKIP --> NEXT["take the next waiting line (blank lines are ignored),<br/>or with process_frames the first waiting line of each arena"]
    NEXT --> PARSE["orjson.loads(line)"]
    PARSE --> MODE{"overrides<br/>process_meta?"}
    MODE -->|"yes"| META["process_meta(meta)<br/>your code: enrich meta, no frame"]
    META --> WRITE
    MODE -->|"no"| CHECK["check_line(meta)<br/>version, memory fields, pixel format"]
    CHECK --> VIEW["_get_zero_copy_array(meta['memory'])<br/>opens the arena on first use, then wraps the slot as an np.ndarray"]
    VIEW --> PROC["process_frame(frame, meta), or process_frames(frames, metas)<br/>your code: inference, enrich meta"]
    PROC --> DROP{"returned None?"}
    DROP -->|"yes"| REL["release_slot(slot_id)<br/>the frame is dropped"]
    REL --> READ
    DROP -->|"no"| WRITE["real_out.write(orjson.dumps(meta) + newline)"]
    WRITE --> READ
    READ -->|"EOF"| FINISH["finish()<br/>your code: emit a summary"] --> END["exit<br/>(status 1 if any line or finish() failed)"]
    PARSE -->|"error"| FAIL{"on_error"}
    CHECK -->|"ProtocolError"| FAIL
    PROC -->|"exception"| FAIL
    META -->|"exception, or None"| FAIL
    FAIL -->|"pass"| ERR["the line as it came in<br/>+ an entry in errors"] --> WRITE
    FAIL -->|"drop"| REL
    FAIL -->|"raise"| CRASH["exit 1 with the traceback"]
```

### Why `stdout` is redirected

A stray `printf("Loading model...")` from a C++ library, or a `print()` from your own code, would corrupt the JSONL stream for the next process. So, before anything else runs, the SDK:

1. duplicates the real `stdout` (fd 1) to a private descriptor that only the SDK writes to,
2. points fd 1 at `stderr` (fd 2).

From then on, any output from any library ends up in the terminal logs, and only valid JSON lines reach the pipe.

`main()` does this right after parsing the command line (so `--help` still prints to `stdout`), **before** it builds the plugin: what the plugin's `__init__` prints, while a library loads or compiles a model, can't reach the pipe either. `run()` does it too, for plugins started without `main()`. Ctrl+C while the plugin builds exits with status 130, without a traceback.

Each line is flushed as soon as it is written, so the next stage gets it without delay. The lines of `emit()` go through the same descriptor, one whole line at a time, from any thread.

### Skipping stale frames (`leaky` downstream)

A live source can't wait for a slow plugin, so frames queue up in front of it: a plugin at 10 fps behind a pool of 16 slots works on frames up to 1.6 s old. When a line has `"leaky": "downstream"` (the default of `vpipe-source` for cameras, see [`--leaky`](../../crates/vpipe-cli/README.md#vpipe-source)), the SDK keeps the plugin on the freshest frame instead:

1. Before each frame, it reads every line already waiting on `stdin`, without blocking.
2. Of the waiting lines of one arena, it only keeps the newest. It releases the slots of the others, since no later stage will see their lines.
3. It processes the next waiting line.

Lines of other arenas (several cameras into one plugin), and lines of another `leaky` mode, are never skipped, and keep their order. So a frame waits at most for the frame being processed, instead of the whole pool. Plugins need no code for it. At the end of `stdin`, the plugin prints the number of frames it skipped, and a `vpipe-probe` after it counts them as dropped.

### When a line fails

A line fails when it isn't valid JSON, when `check_line()` rejects it, when `process_frame` raises, or when `process_meta` raises or returns something else than a `dict`. The class attribute `on_error` decides what happens next:

| `on_error` | The line | Its slot |
| :--- | :--- | :--- |
| `"pass"` *(default)* | Passed on **as it came in**, without the changes `process_frame` made before raising, plus an entry in its `errors` list: `{"stage": "MyPlugin", "error": "RuntimeError: ..."}` | Released by the sink, as usual |
| `"drop"` | Dropped (`process_frame` only) | Released by the SDK |
| `"raise"` | The plugin stops with the traceback, exit status 1 | Released by the source's drain timeout |

```python
class StrictPlugin(VPipePlugin):
    on_error = "raise"
```

Each failure is logged on `stderr` with its line number, plus the traceback when `process_frame` or `process_meta` raised. A line that isn't a JSON object is always dropped, since it can't be passed on. At the end of `stdin`, the plugin prints `N line(s) failed` and exits with status 1, like `vpipe-sink`.

With `"pass"`, one bad frame or a model error doesn't stop the pipeline, and the next stages can see what went wrong: `jq 'select(.errors)'` lists the failed frames.

### Stopping

`run()` returns at the end of `stdin`, when the previous stage closes its output. Two other exits are quiet, without a traceback:

| Event | Exit status |
| :--- | :--- |
| Ctrl+C (`SIGINT`) | 130 |
| The next stage exited | 1, with `stdout closed by the next stage, stopping` on `stderr` |

The SDK checks every 50 ms that `stdout` still has a reader, from the moment `main()` starts, so a plugin stops within 50 ms of the next stage, even while it builds its model or waits for a line. Waiting for a write to fail could hang the pipeline: the next stage took the slots of its lines with it, and the source may be waiting for them, so no line would come. Only a reader that is gone stops the plugin, never a quiet input. It exits at once, like a Unix filter killed by `SIGPIPE`: `finish()` isn't called, since what it would emit has nowhere to go.

Lines the plugin read but didn't pass on still hold their slots. The source gives up on them after its `--drain-timeout`.

### Which lines are accepted

Before building the frame, `check_line()` (in `vpipe.protocol`) checks the line and raises `vpipe.ProtocolError` when:

- the line isn't a JSON object, or has no `memory` object,
- `memory.shm_name` isn't a string, `memory.slot_id` isn't an unsigned integer, or `memory.shape` isn't `[height, width, channels]` with 3 channels (RGB),
- `vpipe_version` is present and differs from `vpipe.VPIPE_VERSION`, the version of this build (stages of different versions may disagree on the arena layout),
- `memory.type`, `dtype`, `layout` or `color` is present with a value other than `posix_shm`, `uint8`, `HWC` or `RGB`, the only pixel format that exists today,
- `pts_ns`, the frame's time in the video, is present and isn't an unsigned integer.

Fields the SDK doesn't know are passed through untouched.

`vpipe-view` checks lines with the same rules and messages, in Rust (`Memory::from_line` in `vpipe_cli::protocol`). Both are tested on the cases of `tests/fixtures/lines.json`.

### How the frame view is built

On the first frame from a given `shm_name`, the plugin opens the arena with `PyShmArena.open(shm_name)` and caches it. It checks that `memory.shape` matches the slot size stored in the arena header (`ValueError` otherwise). For every frame after that:

```python
buf = arena.slot_buffer(meta["memory"]["slot_id"])          # read-only buffer protocol object
frame = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, c)  # no copy
```

Accessing a frame costs a pointer lookup: no system call and no memory copy. Two guarantees come from `slot_buffer`:

- **The frame is read-only.** `frame.flags.writeable` is `False`, writes raise `ValueError`, and NumPy won't let you set the flag back to `True`.
- **The frame never dangles.** The buffer holds a reference to its arena, so the mapping stays valid as long as the array (or any slice of it) exists, even after the plugin is gone.

---

## Development

```bash
uv run invoke fmt         # isort + black (and rustfmt)
uv run invoke typecheck   # mypy, strict mode: every function needs full type annotations
uv run invoke test        # pytest (and cargo test)
```

The Python unit tests live in [`tests/unit/`](../../tests/unit), one file per theme: `test_core.py` covers the `PyShmArena` binding, and `VPipePlugin` is covered by `test_frames.py` (zero-copy views, arena caching), `test_run.py` (the JSONL loop of `run()`, a clean `stdout`, stopping), `test_errors.py` (`on_error`), `test_options.py`, `test_leaky.py` and `test_process_meta.py` (`process_meta`, `emit`, `finish`). Use the `arena` fixture of [`tests/conftest.py`](../../tests/conftest.py) to get a temporary 64×64×3 arena whose file is always removed afterwards.

If you change the Rust binding, rebuild it (`uv run invoke build`) and update `_core.pyi`. See [`AGENTS.md`](../../AGENTS.md).
