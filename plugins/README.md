# `plugins/` — Official plugins, and how to write your own

A **plugin** is a stage of a pipeline written in Python, with vpipe's [SDK](../python/vpipe/README.md). For each JSON line on `stdin`, it gets the frame that the line points to, as a read-only NumPy array in shared memory. It adds its results to the line, and writes the line to `stdout`. The SDK does everything else: it reads and writes the lines, maps the shared memory once, frees the frames a plugin drops, keeps `print()` away from the pipe, and stops with the pipeline.

```mermaid
flowchart LR
    IN["a JSON line<br/>on stdin"] --> PLUGIN["your plugin:<br/>process_frame(frame, meta)"]
    SHM[("the frame, read-only,<br/>in shared memory")] -.-> PLUGIN
    PLUGIN --> OUT["the line, with your results,<br/>on stdout"]
```

This README lists the official plugins, then shows how to write yours: a project of its own, whose command installs next to the `vpipe-*` tools, with no fork of vpipe.

1. [The official plugins](#the-official-plugins)
2. [Write your first plugin](#write-your-first-plugin)
3. [Pick the method to override](#pick-the-method-to-override)
4. [Run a model](#run-a-model)
5. [Before you share a plugin](#before-you-share-a-plugin)
6. [The official plugins in this repository](#the-official-plugins-in-this-repository)

---

## The official plugins

| Command | Reads | What it adds |
| :--- | :--- | :--- |
| [`vpipe-detect`](./vpipe-detect/README.md) | Frames | `detections[]` from a YOLO model in ONNX: end-to-end, such as YOLO26, or a raw head, through NMS |
| [`vpipe-track`](./vpipe-track/README.md) | JSON only | A `track_id` per detection, the same for one object on every frame (ByteTrack), or, with a calibration, in every camera, with its place on the floor |
| [`vpipe-ocr`](./vpipe-ocr/README.md) | Frames | The text read inside detections (`attributes.text`), such as license plates |
| [`vpipe-classify`](./vpipe-classify/README.md) | Frames | A label for detections, or for fixed regions of the frame, from an image classifier (`attributes.<name>`), such as a vehicle's kind |
| [`vpipe-reid`](./vpipe-reid/README.md) | Frames | A Re-ID embedding per detection (`attributes.reid`): how it looks, which `vpipe-track --reid` compares to tell people apart |

`./install.sh --plugins` installs them all. Their models are ONNX files run by Tinygrad, on the device set by `DEV` (`CUDA`, `METAL`, `AMD`, `CL`, `CPU`, …). When it's unset, Tinygrad picks the best available one: Metal on macOS, a GPU or the CPU on Linux.

A plugin that reads frames goes before `vpipe-sink`, while the frames are in shared memory. One that reads only the JSON, like `vpipe-track`, works there too, without the pixels. What consumes the stream after `vpipe-sink` (counting, alerts, MQTT) is `jq` or a script, not a plugin: see the [examples](../examples/README.md).

---

## Write your first plugin

This tutorial builds **`vpipe-brightness`**, a plugin that adds the mean brightness of each frame to its line, then learns to drop the dark frames. Run vpipe's `./install.sh` first: it brings Rust, `uv`, `vpipe-source` and `vpipe-sink`.

### 1. Create the project

A plugin is a Python package, in a project of its own. The official plugins have the [same layout](#the-official-plugins-in-this-repository):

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

**Where vpipe comes from.** vpipe isn't on PyPI yet, so `[tool.uv.sources]` tells `uv` where to get it:

| Source | Line in `[tool.uv.sources]` | Notes |
| :--- | :--- | :--- |
| Git (default) | `vpipe = { git = "https://github.com/tensorworksio/vpipe" }` | Pin a release with `tag = "..."` or `rev = "..."`. The repository is private for now: `git` must be able to clone it (an SSH key or a credential helper) |
| A local checkout | `vpipe = { path = "../vpipe" }` | `uv` caches the build until vpipe's `pyproject.toml` changes: after a `git pull` there, rebuild it with `uv sync --reinstall-package vpipe` |

Either way, `uv` builds vpipe from source, which needs Rust.

### 2. Write the plugin

Subclass `VPipePlugin` and override `process_frame`. It gets two arguments:

- `frame`, a read-only `(H, W, 3)` uint8 NumPy array of RGB pixels, which points into shared memory: nothing was copied;
- `meta`, the frame's JSON line as a `dict`.

It returns `meta` with its results added. `src/vpipe_brightness/__init__.py`:

```python
"""A vpipe plugin: adds the mean brightness of each frame to its line."""

from vpipe import Frame, Meta, VPipePlugin


class BrightnessPlugin(VPipePlugin):
    """Adds the mean brightness of each frame (0-255) as `brightness`."""

    def process_frame(self, frame: Frame, meta: Meta) -> Meta:
        meta["brightness"] = float(frame.mean())
        return meta
```

The class docstring is what `--help` shows. `src/vpipe_brightness/__main__.py` runs the plugin with `python -m vpipe_brightness`:

```python
from . import BrightnessPlugin

BrightnessPlugin.main()
```

`Frame` and `Meta` are exported by `vpipe` for type annotations, and the package ships a `py.typed` marker, so a type checker (ty, mypy) checks your plugin against the SDK.

### 3. Run it

```bash
uv run vpipe-brightness --help     # the first run creates .venv and builds vpipe
```

Run it on synthetic frames, where every pixel of frame N has the value N:

```bash
vpipe-source --lavfi "nullsrc=size=640x480:rate=30,format=gbrp,geq=r=N:g=N:b=N" --frames 20 --pool-size 8 \
  | uv run vpipe-brightness \
  | vpipe-sink \
  | jq -c '{frame_id, slot: .memory.slot_id, brightness}'
```

```text
{"frame_id":0,"slot":0,"brightness":0.0}
{"frame_id":1,"slot":1,"brightness":1.0}
...
{"frame_id":19,"slot":3,"brightness":19.0}
```

`main()` parses the command line and builds the plugin. Then `run()` reads `stdin`, checks each line, maps the arena once, and protects `stdout`: a `print()` goes to `stderr`, so it can't corrupt the stream. An exception doesn't stop the pipeline: by default, the line goes on with an entry in its `errors` (see [When a line fails](../python/vpipe/README.md#when-a-line-fails)). The 20 frames went through only 8 slots, because `vpipe-sink` returns each slot to the pool.

### 4. Add an option

Give the plugin a `--min` option, and drop the frames darker than it. Two class methods add options: `add_arguments` declares them on an `argparse` parser, and `from_args` builds the plugin from their values. To drop a frame, `process_frame` returns `None`: the SDK then frees its slot, since no later stage will see its line.

For the usual kinds of values (a positive integer, a score between 0 and 1, a list of classes), [`vpipe.args`](../python/vpipe/README.md#command-line-options) has argparse types that check them, and `UsageError` reports options that don't go together.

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
        brightness = float(frame.mean())
        if brightness < self.min_brightness:
            return None  # dropped: the SDK releases its slot
        meta["brightness"] = brightness
        return meta
```

```bash
vpipe-source --lavfi "nullsrc=size=640x480:rate=30,format=gbrp,geq=r=N:g=N:b=N" --frames 20 --pool-size 8 \
  | uv run vpipe-brightness --min 5 \
  | vpipe-sink \
  | jq -c '{frame_id, slot: .memory.slot_id, brightness}'
```

Frames 0 to 4 are darker than 5: the plugin drops them, and the SDK frees their slots.

```text
{"frame_id":5,"slot":5,"brightness":5.0}
...
{"frame_id":19,"slot":3,"brightness":19.0}
```

Besides your options, every plugin started with `main()` gets `--help`, `--on-error`, and `--describe`, which tells a program what the plugin is and the options it takes: see [Command-line options](../python/vpipe/README.md#command-line-options).

### 5. Test it

`process_frame` takes a NumPy array and a `dict`, so it's tested without a pipeline. `tests/test_brightness.py`:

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

```bash
uv run pytest
```

`from_argv(argv)` builds the plugin from command-line options, like `main()` does, without running it.

### 6. Install it

```bash
uv tool install .                  # vpipe-brightness goes into ~/.local/bin, in an environment of its own
uv tool install --reinstall .      # after a change
uv tool uninstall vpipe-brightness
```

It then goes anywhere in a pipeline, like the official plugins:

```bash
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx | vpipe-brightness | vpipe-sink
```

To try an idea quickly in vpipe's development environment (`./install.sh --dev`), a plugin can also be a single script that ends with `BrightnessPlugin.main()`, run with `uv run python brightness.py`.

---

## Pick the method to override

| Override | It gets | Use it for | Official plugins |
| :--- | :--- | :--- | :--- |
| `process_frame(frame, meta)` | Each frame, read-only, with its line | A model that looks at the frame, or at the boxes of the stages before | `vpipe-detect`, `vpipe-ocr`, `vpipe-classify`, `vpipe-reid` |
| `process_frames(frames, metas)` | The frames already waiting, at most one per source, with their lines | A model that runs faster in batches, fed by several cameras | `vpipe-detect` |
| `process_meta(meta)` | The line only: no frame, no shared memory | Work on the JSON during the frame lifecycle, such as tracking the boxes | `vpipe-track` |

- A plugin reads frames, or only the JSON: overriding `process_meta` along with `process_frame` or `process_frames` raises `TypeError` when the class is defined.
- `process_frame` returns `None` to drop a frame, and the SDK frees its slot. Never call `release_slot` yourself.
- `process_meta` can't drop a line, since it can't tell whether the slot was already freed. It can hold lines, and pass them on later, by returning a list.
- Every plugin can write lines of its own with `emit(meta)`, and act at the end of the input in `finish()`.

The [SDK reference](../python/vpipe/README.md#the-plugin-api) gives the contract of each method.

---

## Run a model

Models are standard ONNX files, run with [Tinygrad](https://github.com/tinygrad/tinygrad) (`OnnxRunner` and `TinyJit`), so the same plugin runs on CUDA, Metal, AMD, OpenCL or the CPU. The official plugins all follow this recipe:

1. **Take the model as `--onnx PATH`, with `type=vpipe.model_arg`.** A bare file name is then found in vpipe's models folder (`~/.local/share/vpipe/models`, or `$VPIPE_MODELS`), and a missing model is a usage error that says where it was looked for. See [Models](../python/vpipe/README.md#models), for class names too.
2. **Load it once, in `__init__`**, never on each frame.
3. **Build its input with `vpipe.tensor_bridge`.** `frame_tensor` wraps the whole frame, for a detector that resizes it on the device with `letterbox`. `crop_batch` cuts out the boxes, for a model that reads small parts of the frame (OCR, Re-ID, classifiers). `Tensor(frame)` fails on GPUs, since frames are read-only. See [From frames to Tinygrad tensors](../python/vpipe/README.md#from-frames-to-tinygrad-tensors-vpipetensor_bridge).
4. **Run it in a `TinyJit` function that copies its input to the device itself**, with `.to(Device.DEFAULT)`: the copy is then replayed with the model's kernels. A copy outside of a JIT costs milliseconds per frame once a model is loaded.
5. **Warm it up in `__init__`**, on a black frame or black crops. The first runs compile the kernels, for seconds: that stays out of the pipeline. Wrap the warm-up in `with vpipe.tensor_bridge.warming_up():` to show Tinygrad's progress on a terminal meanwhile.
6. **Leave the device to Tinygrad.** It reads `DEV` (`DEV=CUDA`, `DEV=METAL`, `DEV=CPU`, …), so a plugin has no `--device` flag.

**A model that reads crops** (a classifier, an OCR, a Re-ID model) gets steps 3 to 5 from the SDK: subclass [`vpipe.crop_model.CropModel`](../python/vpipe/README.md#models-on-crops-vpipecrop_model). It loads the model, compiles it for batches of 1, 2, 4, … boxes, and runs a frame's boxes through it. A sketch of a plugin that gives each person a Re-ID embedding:

```python
import argparse

from tinygrad.tensor import Tensor

from vpipe import Frame, Meta, VPipePlugin, model_arg
from vpipe.crop_model import CropModel
from vpipe.tensor_bridge import warming_up


class ReIDModel(CropModel):
    """A Re-ID model: one embedding per crop, (N, D)."""

    # The model takes float pixels, normalized as ImageNet's
    MEAN = (123.675, 116.28, 103.53)
    STD = (58.395, 57.12, 57.375)

    def finish(self, output: Tensor) -> Tensor:
        # On the device, inside the JIT: each embedding gets a length of 1
        output = output.float()
        return output / (output * output).sum(axis=1, keepdim=True).sqrt()


class ReIDPlugin(VPipePlugin):
    """Adds a Re-ID embedding to every person."""

    def __init__(self, model_path: str) -> None:
        super().__init__()
        self.model = ReIDModel(model_path)  # loaded once, not on every frame
        with warming_up():
            self.model.warmup()  # compiled before the first frame

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--onnx", required=True, type=model_arg, help="Re-ID model")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ReIDPlugin":
        return cls(args.onnx)

    def process_frame(self, frame: Frame, meta: Meta) -> Meta:
        people = [d for d in meta.get("detections", []) if d["class"] == "person"]
        # One row per box, in a single batch, cropped on the host
        embeddings = self.model.run(frame, [d["bbox"] for d in people])
        for det, embedding in zip(people, embeddings):
            det.setdefault("attributes", {})["reid"] = embedding.round(4).tolist()
        return meta


if __name__ == "__main__":
    ReIDPlugin.main()
```

`check_output` checks the output's shape on the first runs, such as a classifier's number of classes. See [Models on crops](../python/vpipe/README.md#models-on-crops-vpipecrop_model) for every attribute.

To start a real one, copy the official plugin closest to yours: [`vpipe-classify`](./vpipe-classify/README.md), [`vpipe-ocr`](./vpipe-ocr/README.md) and [`vpipe-reid`](./vpipe-reid/README.md) are built on `CropModel`, and [`vpipe-detect`](./vpipe-detect/README.md) runs a model on whole frames.

---

## Before you share a plugin

- [ ] The class docstring says what the plugin adds: `--help` shows it.
- [ ] It never writes to `frame`, and keeps every field of `meta` that it doesn't know.
- [ ] Its results follow the protocol: boxes in `detections`, in pixels of the frame, and per-object results in their `attributes` (see [Detections](../python/vpipe/README.md#detections)). Its tests check them with `vpipe.check_detection`.
- [ ] Each option has an `argparse` type that checks it, so a bad value is a usage error before the first frame.
- [ ] A model is `--onnx` with `type=model_arg`, loaded and warmed up in `__init__`, on the device of `DEV`.
- [ ] Its tests run `process_frame` on small read-only NumPy frames, without a pipeline. A model plugin's tests build a tiny ONNX model with `onnx.helper`, as vpipe's [`tests/helpers.py`](../tests/helpers.py) does.
- [ ] Its README says what it adds, with a pipeline and its output, then its options and the models it runs.

---

## The official plugins in this repository

```text
plugins/
├── vpipe-classify/
│   ├── pyproject.toml           # depends on vpipe, declares vpipe-classify
│   ├── README.md
│   ├── src/vpipe_classify/
│   │   ├── __init__.py          # ClassifyPlugin(VPipePlugin)
│   │   └── __main__.py          # python -m vpipe_classify
│   └── tests/
│       └── test_classify.py
├── vpipe-detect/
│   ├── pyproject.toml           # depends on vpipe, declares the vpipe-detect command
│   ├── README.md                # the command: options, models, speed
│   ├── src/vpipe_detect/
│   │   ├── __init__.py          # DetectPlugin(VPipePlugin)
│   │   └── __main__.py          # python -m vpipe_detect
│   └── tests/
│       └── test_detect.py
├── vpipe-ocr/
│   ├── pyproject.toml           # depends on vpipe, declares vpipe-ocr
│   ├── README.md
│   ├── src/vpipe_ocr/
│   │   ├── __init__.py          # OcrPlugin(VPipePlugin)
│   │   ├── __main__.py          # python -m vpipe_ocr
│   │   └── decode.py            # characters from the model's probabilities
│   └── tests/
│       └── test_ocr.py
├── vpipe-reid/
│   ├── pyproject.toml           # depends on vpipe, declares vpipe-reid
│   ├── README.md
│   ├── src/vpipe_reid/
│   │   ├── __init__.py          # ReidPlugin(VPipePlugin)
│   │   └── __main__.py          # python -m vpipe_reid
│   └── tests/
│       └── test_reid.py
└── vpipe-track/
    ├── pyproject.toml           # depends on vpipe and SciPy, declares vpipe-track
    ├── README.md
    ├── src/vpipe_track/
    │   ├── __init__.py          # TrackPlugin(VPipePlugin), with process_meta
    │   ├── __main__.py          # python -m vpipe_track
    │   ├── bytetrack.py         # the tracker, which knows nothing of vpipe
    │   ├── calibration.py       # the cameras of a calibration.json
    │   └── floor.py             # the tracker on the floor, over all the cameras
    └── tests/
        ├── test_bytetrack.py
        ├── test_floor.py
        └── test_track.py
```

Living in vpipe's repository makes three differences with a plugin of yours:

- **vpipe comes from this checkout.** The plugins are members of the uv workspace that the repository's `pyproject.toml` declares, and take `vpipe = { workspace = true }` instead of a Git source. `uv sync --dev` installs them in the development environment, editable: run them with `uv run vpipe-detect ...`, or put `.venv/bin` on your `PATH`.
- **They ship vpipe's license.** Each one holds a copy of the repository's `LICENSE`, since a package can only include the files of its own folder. `tests/unit/test_packaging.py` checks that the copies match, along with their metadata.
- **Their tests run with vpipe's.** They import what they share with vpipe's tests from the repository's [`tests/helpers.py`](../tests/helpers.py) (test arena names, Tinygrad devices, tiny ONNX models), and `uv run invoke test` runs them. The pipelines that run their commands are in the repository's [`tests/`](../tests), one file per command (`test_vpipe_detect.py`, `test_vpipe_ocr.py`, `test_vpipe_classify.py`, `test_vpipe_reid.py`, `test_vpipe_track.py`).

`./install.sh --plugins` installs each one as you would install yours, with `uv tool install plugins/<name>`: in an environment of its own, with its command linked into `~/.local/bin` (`<prefix>/bin`), next to the `vpipe-*` tools. vpipe and the plugins go into these environments as wheels built from this checkout, not as links to it, so run `./install.sh --plugins` again after a `git pull`: it rebuilds them.
