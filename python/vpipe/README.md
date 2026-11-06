# `python/vpipe` — Python Plugin SDK

This package is what plugin authors import. It provides **`VPipePlugin`**, a base class that turns a single `process_frame()` method into a complete pipeline stage, and re-exports the native **`PyShmArena`** from [`vpipe._core`](../../crates/vpipe-py/README.md). The official ONNX plugins running on **Tinygrad** live in [`plugins/`](./plugins/README.md): `vpipe-detect` today, `vpipe-reid` and `vpipe-ocr` later.

| File | Content |
| :--- | :--- |
| `__init__.py` | Public API: `PyShmArena`, `VPipePlugin`, `Frame`, `Meta`, `Detection`, `check_detection`, `ProtocolError`, `find_model`, `model_arg`, `models_dir`, `VPIPE_VERSION`, `shm_dir`, `shm_path` |
| `py.typed` | Tells type checkers that the package has type annotations |
| `plugin.py` | `VPipePlugin`: stdio loop, `stdout` protection, zero-copy frame view |
| `models.py` | `models_dir()`, `find_model()`, `model_arg()`: where plugins find their models |
| `protocol.py` | `check_line()`: checks that a JSONL line points at a frame the SDK can read. `Detection` and `check_detection()`: one entry of `detections` |
| `tensor_bridge.py` | `frame_tensor()`, `crop()`, `to_nchw()`, `letterbox()`: frames → `tinygrad.Tensor` model inputs |
| `_core.pyi` | Type stub for the compiled Rust module |
| `_core.*.so` | Compiled Rust module (build output, not committed) |
| `plugins/` | Official Tinygrad ONNX plugins: [`vpipe-detect`](./plugins/README.md#vpipe-detect) |

---

## Execution loop of `VPipePlugin.run()`

```mermaid
flowchart TD
    START["plugin.run()"] --> DUP["Protect stdout:<br/>real_out = os.dup(1)<br/>os.dup2(2, 1), so print() goes to stderr"]
    DUP --> READ["read the lines waiting on stdin<br/>(blocks only when none waits)"]
    READ --> SKIP["leaky downstream: skip the frames that have<br/>a newer one of their arena waiting, release their slots"]
    SKIP --> NEXT["take the next waiting line (blank lines are ignored)"]
    NEXT --> PARSE["orjson.loads(line)"]
    PARSE --> CHECK["check_line(meta)<br/>version, memory fields, pixel format"]
    CHECK --> VIEW["_get_zero_copy_array(meta['memory'])<br/>opens the arena on first use, then wraps the slot as an np.ndarray"]
    VIEW --> PROC["process_frame(frame, meta)<br/>your code: inference, enrich meta"]
    PROC --> DROP{"returned None?"}
    DROP -->|"yes"| REL["release_slot(slot_id)<br/>the frame is dropped"]
    REL --> READ
    DROP -->|"no"| WRITE["real_out.write(orjson.dumps(meta) + newline)"]
    WRITE --> READ
    READ -->|"EOF"| END["exit<br/>(status 1 if any line failed)"]
    PARSE -->|"error"| FAIL{"on_error"}
    CHECK -->|"ProtocolError"| FAIL
    PROC -->|"exception"| FAIL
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

Each line is flushed as soon as it is written, so the next stage gets it without delay.

### Skipping stale frames (`leaky` downstream)

A live source can't wait for a slow plugin, so frames queue up in front of it: a plugin at 10 fps behind a pool of 16 slots works on frames up to 1.6 s old. When a line has `"leaky": "downstream"` (the default of `vpipe-source` for cameras, see [`--leaky`](../../crates/vpipe-cli/README.md#vpipe-source)), the SDK keeps the plugin on the freshest frame instead:

1. Before each frame, it reads every line already waiting on `stdin`, without blocking.
2. Of the waiting lines of one arena, it only keeps the newest. It releases the slots of the others, since no later stage will see their lines.
3. It processes the next waiting line.

Lines of other arenas (several cameras into one plugin), and lines of another `leaky` mode, are never skipped, and keep their order. So a frame waits at most for the frame being processed, instead of the whole pool. Plugins need no code for it. At the end of `stdin`, the plugin prints the number of frames it skipped, and a `vpipe-stats` after it counts them as dropped.

### When a line fails

A line fails when it isn't valid JSON, when `check_line()` rejects it, or when `process_frame` raises. The class attribute `on_error` decides what happens next:

| `on_error` | The line | Its slot |
| :--- | :--- | :--- |
| `"pass"` *(default)* | Passed on **as it came in**, without the changes `process_frame` made before raising, plus an entry in its `errors` list: `{"stage": "MyPlugin", "error": "RuntimeError: ..."}` | Released by the sink, as usual |
| `"drop"` | Dropped | Released by the SDK |
| `"raise"` | The plugin stops with the traceback, exit status 1 | Released by the source's drain timeout |

```python
class StrictPlugin(VPipePlugin):
    on_error = "raise"
```

Each failure is logged on `stderr` with its line number, plus the traceback when `process_frame` raised. A line that isn't a JSON object is always dropped, since it can't be passed on. At the end of `stdin`, the plugin prints `N line(s) failed` and exits with status 1, like `vpipe-sink`.

With `"pass"`, one bad frame or a model error doesn't stop the pipeline, and the next stages can see what went wrong: `jq 'select(.errors)'` lists the failed frames.

### Stopping

`run()` returns at the end of `stdin`, when the previous stage closes its output. Two other exits are quiet, without a traceback:

| Event | Exit status |
| :--- | :--- |
| Ctrl+C (`SIGINT`) | 130 |
| The next stage exited, so writing to `stdout` fails | 1, with `stdout closed by the next stage, stopping` on `stderr` |

Lines the plugin read but didn't pass on still hold their slots. The source gives up on them after its `--drain-timeout`.

### Which lines are accepted

Before building the frame, `check_line()` (in `vpipe.protocol`) checks the line and raises `vpipe.ProtocolError` when:

- the line isn't a JSON object, or has no `memory` object,
- `memory.shm_name` isn't a string, `memory.slot_id` isn't an unsigned integer, or `memory.shape` isn't `[height, width, channels]` with 3 channels (RGB),
- `vpipe_version` is present and differs from `vpipe.VPIPE_VERSION`, the version of this build (stages of different versions may disagree on the arena layout),
- `memory.type`, `dtype`, `layout` or `color` is present with a value other than `posix_shm`, `uint8`, `HWC` or `RGB`, the only pixel format that exists today.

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

## Writing a plugin

Subclass `VPipePlugin`, override `process_frame`, and call `main()`:

```python
#!/usr/bin/env python3
from typing import Any

import numpy as np

from vpipe import VPipePlugin


class BrightnessPlugin(VPipePlugin):
    """Adds the mean brightness of each frame."""

    def process_frame(self, frame: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
        meta["brightness"] = float(frame.mean())
        return meta


if __name__ == "__main__":
    BrightnessPlugin.main()
```

`main()` parses the command line, builds the plugin and calls `run()`. `BrightnessPlugin().run()` also works, without the command-line options.

### The `process_frame` contract

| | |
| :--- | :--- |
| **`frame`** | Read-only `np.ndarray` of shape `(H, W, C)`, `uint8`, RGB, pointing **into shared memory**. Writing to it raises `ValueError`. Copy it (`frame.copy()`) if you need its pixels after returning: once the sink releases the slot, the source refills it with a new frame. |
| **`meta`** | The parsed JSON line. Add your results (usually in `meta["detections"]`, or in `det["attributes"]` for per-object data) and keep every field you don't know. |
| **return** | The enriched `meta`. It becomes the next line on `stdout`. Return `None` to drop the frame (a filter): the SDK releases its slot, since no later stage will see the line. |
| **logging** | `print()` and `logging` are safe. They go to `stderr`. |
| **slots** | Don't call `release_slot`. The sink releases the frames you pass on, and the SDK the ones you drop. |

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
| `track_id` | `int` ≥ 0 | Optional. The same for one object across the frames of a source, written by a tracker such as [`vpipe-track`](./plugins/README.md#vpipe-track) |
| `attributes` | `dict` | Optional. Per-object results of later stages, such as `reid` |

Keep the keys you don't know, in a detection as in the line. `vpipe.check_detection(d)` returns `d` typed as a `Detection`, or raises `ProtocolError`: call it in your plugin's tests on what it writes. The SDK doesn't check the detections it passes on.

### Command-line options

Every plugin started with `main()` gets `--help` (which shows the class docstring) and `--on-error pass|drop|raise` (see [When a line fails](#when-a-line-fails)). To add options, override two class methods: `add_arguments` declares them on an `argparse` parser, and `from_args` builds the plugin from the parsed values.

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

### Running a model with Tinygrad (sketch)

Models are ONNX files, run through Tinygrad so the same plugin works on CUDA, Metal, AMD, OpenCL or CPU. Kernels are compiled on the first frame and cached. With `@TinyJit`, later frames replay the compiled kernels without going through the Python graph again.

```python
import argparse
from typing import Any

import numpy as np
from tinygrad.nn.onnx import OnnxRunner

from vpipe import VPipePlugin
from vpipe.tensor_bridge import crop, frame_tensor, to_nchw


class ReIDPlugin(VPipePlugin):
    """Adds a Re-ID embedding to every person."""

    def __init__(self, model_path: str) -> None:
        super().__init__()
        self.runner = OnnxRunner(model_path)  # loaded once, not on every frame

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
        image = frame_tensor(frame)                        # one copy to the GPU, as uint8
        for det in people:
            inp = to_nchw(crop(image, det["bbox"]), size=(256, 128))  # on the GPU
            emb = next(iter(self.runner({"input": inp}).values()))
            det.setdefault("attributes", {})["reid"] = emb.numpy().ravel().tolist()
        return meta


if __name__ == "__main__":
    ReIDPlugin.main()
```

Model-specific normalization (mean, std) goes after `to_nchw`. See below for what the three helpers do.

### From frames to Tinygrad tensors (`vpipe.tensor_bridge`)

`Tensor(frame)` doesn't work on a GPU: the frame is a read-only view, and Tinygrad's copy to a device asks for a writable buffer. The bridge handles that, and prepares model inputs on the device:

| Function | Returns |
| :--- | :--- |
| `frame_tensor(frame, device=None)` | The frame as an `(H, W, C)` uint8 tensor. On a GPU, it is copied **once, as uint8** (3 bytes per pixel, 4× less than float32), before the function returns, so the tensor no longer depends on the slot. On the CPU device, the tensor wraps the slot through `Tensor.from_blob`, without a copy: use it before `process_frame` returns, since the source refills the slot after the sink releases it |
| `crop(image, bbox)` | The part of the image inside `[x1, y1, x2, y2]`, widened to whole pixels and clamped to the image. `ValueError` when nothing is left. Lazy: computed on the device, with no copy back to the host |
| `to_nchw(image, size=None)` | The `(1, C, H, W)` float32 batch most models take, scaled to `[0, 1]`, and resized to `size = (height, width)` with bilinear interpolation when given |
| `letterbox(image, size, fill=114)` | The same batch, resized to fit `size` **without stretching**: the image is centered and the rest is filled with gray `fill`, as YOLO models expect. Also returns a `Letterbox`, whose `to_frame(boxes)` maps `[x1, y1, x2, y2]` boxes from the model input back to the image's pixels |

Use `to_nchw` for crops that a model takes stretched (Re-ID), and `letterbox` for detectors. A detector's boxes come out in model-input pixels: map them back with `to_frame` before writing them to `meta`, since every `bbox` in the protocol is in pixels of the frame in shared memory.

```python
image = frame_tensor(frame)                    # one uint8 copy to the GPU
batch, box = letterbox(image, (640, 640))      # resize + pad + float, on the GPU
boxes = box.to_frame(model_boxes)              # (N, 4) model pixels -> frame pixels
```

Resizing in the plugin rather than in `vpipe-source` (`--width/--height`) keeps the full-resolution frame in shared memory for the next stages: the sink draws on it, and Re-ID crops it. Once the frame is on the GPU, the resize costs about 0.25 ms for 1080p → 640×640 (RTX 2070, JIT-compiled).

`device` defaults to Tinygrad's default device, set with the `DEV` environment variable. Crop the tensor rather than the frame: `frame_tensor` takes whole frames only, and many crops of one frame then cost a single copy to the GPU.

Tinygrad's CPU device needs `clang` to compile its kernels (`apt install clang` on Linux, the Xcode command line tools on macOS).

### Publishing a plugin from another repository

A plugin is a Python package that depends on `vpipe` and declares its command. [`examples/plugin-template`](../../examples/plugin-template/README.md) is one, ready to copy out of this repository: a `pyproject.toml`, the plugin, and a test.

```toml
[project]
name = "vpipe-plugin-brightness"
dependencies = ["vpipe"]

[project.scripts]
vpipe-brightness = "vpipe_plugin_brightness:BrightnessPlugin.main"

[tool.uv.sources]   # vpipe isn't on PyPI yet
vpipe = { git = "https://github.com/tensorworksio/vpipe" }
```

`Frame` (the read-only `(H, W, C)` uint8 array) and `Meta` (the line, a `dict`) are exported by `vpipe` for type annotations, and the package ships a `py.typed` marker, so `mypy --strict` checks plugins against the SDK.

After `uv tool install .`, the `vpipe-brightness` command can go anywhere in a pipeline:

```bash
vpipe-source --video test.mp4 | vpipe-brightness | vpipe-sink
```

---

## Development

```bash
uv run invoke fmt         # isort + black (and rustfmt)
uv run invoke typecheck   # mypy, strict mode: every function needs full type annotations
uv run invoke test        # pytest (and cargo test)
```

The Python unit tests live in [`tests/unit/`](../../tests/unit). `test_core.py` covers the `PyShmArena` binding and `test_plugin.py` covers `VPipePlugin` (zero-copy views, arena caching, the JSONL loop of `run()`). Use the `arena` fixture from `tests/conftest.py` to get a temporary 64×64×3 arena whose file is always removed afterwards.

If you change the Rust binding, rebuild it (`uv run invoke build`) and update `_core.pyi`. See [`AGENTS.md`](../../AGENTS.md).
