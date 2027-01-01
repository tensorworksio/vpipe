# `python/vpipe` — Python Plugin SDK

This package is what plugin authors import. It provides **`VPipePlugin`**, a base class that turns one method into a complete pipeline stage: `process_frame()` for a plugin that reads the pixels, or `process_meta()` for one that reads only the JSON. It also re-exports the native **`PyShmArena`** from [`vpipe._core`](../../crates/vpipe-py/README.md).

This README is the SDK's reference. To write a plugin, start with [Write your first plugin](../../plugins/README.md#write-your-first-plugin), in `plugins/`: it builds one step by step, as a project of its own, like the official plugins.

| File | Content |
| :--- | :--- |
| `__init__.py` | Public API: `PyShmArena`, `StaleFrameError`, `NO_FRAME`, `VPipePlugin`, `Frame`, `Meta`, `Detection`, `check_detection`, `ProtocolError`, `find_model`, `model_arg`, `models_dir`, `class_names`, `read_labels`, `onnx_metadata`, `VPIPE_VERSION`, `LAYOUT_VERSION`, `shm_dir`, `shm_path`, and `__version__`, the release of the installed package |
| `py.typed` | Tells type checkers that the package has type annotations |
| `plugin.py` | `VPipePlugin`: stdio loop, `stdout` protection, zero-copy frame view, `process_frames`, `process_meta`, `emit`, `finish` |
| `args.py` | `positive_int()`, `fraction()`, `name_list()`, `per_channel()`, `attribute_name()`: argparse types for the options of plugins. `UsageError`: options that don't go together (see [Command-line options](#command-line-options)) |
| `describe.py` | What `--describe` prints: a plugin's description, read from its `argparse` parser (see [Describing a plugin to a program](#describing-a-plugin-to-a-program)) |
| `models.py` | `models_dir()`, `find_model()`, `model_arg()`: where plugins find their models. `class_names()`, `read_labels()`, `onnx_metadata()`: their class names |
| `protocol.py` | `check_line()`: checks that a JSONL line points at a frame the SDK can read. `Detection` and `check_detection()`: one entry of `detections` |
| `tensor_bridge.py` | `frame_tensor()`, `crop()`, `to_nchw()`, `letterbox()`, `crop_batch()`: frames → `tinygrad.Tensor` model inputs. `InputSpec`, `batch_sizes()`: the input of a model that reads crops, and the batches to compile it for. `warming_up()`: shows Tinygrad's progress while a model compiles |
| `crop_model.py` | `CropModel`: the base class of a model that reads crops of a frame, in batches compiled with `TinyJit` (see [Models on crops](#models-on-crops-vpipecrop_model)) |
| `_core.pyi` | Type stub for the compiled Rust module |
| `_core.abi3.so` | Compiled Rust module, for every Python from 3.12 (build output, not committed) |

---

## The plugin API

A plugin is any executable that reads JSONL on `stdin` and writes JSONL on `stdout`, so it can be written in any language. In Python, subclass `VPipePlugin` and override one method: `process_frame` to read the pixels, `process_frames` to read one frame of each source at once, or `process_meta` to read only the JSON. The SDK reads the lines, maps the frames, protects `stdout`, and handles errors and command-line options. [Write your first plugin](../../plugins/README.md#write-your-first-plugin) builds one step by step; this section is the reference.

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

Some plugins work during the frame lifecycle, between `vpipe-source` and `vpipe-sink`, without reading the pixels: a tracker reads only the boxes of the lines. Such a plugin overrides `process_meta(meta)` instead of `process_frame`: the SDK then maps no arena and releases no slot, and the plugin costs nothing per frame beyond its own work. What consumes the finished stream after `vpipe-sink` (counting, alerts, MQTT) isn't a plugin: it is `jq` or a script of your own, reading the lines that the sink echoes (see the [examples](../../examples/README.md)). This one adds the number of detections of each class to each line, and writes the totals at the end:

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
| **older frames** | Not skipped: without the pixels, an older line costs nothing to pass on. |

A plugin overrides one of the two methods: overriding both raises `TypeError` when the class is defined. Like any plugin, it is a project of its own: [`vpipe-track`](../../plugins/vpipe-track/README.md) is one.

### Detections

Results about objects go in `meta["detections"]`, in the format of the [protocol](../../crates/vpipe-cli/README.md#the-message-format-jsonl), so any later stage can use them without knowing your plugin: `vpipe-view` draws them, Re-ID crops them. `vpipe.Detection` types one entry for a type checker:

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

Every plugin started with `main()` gets `--help`, which shows the class docstring, `--on-error pass|drop|raise`, or `pass|raise` with `process_meta` (see [When a line fails](#when-a-line-fails)), `--describe` (see [Describing a plugin to a program](#describing-a-plugin-to-a-program)), and `--version` (`-V`). That prints the release of the plugin's package, then vpipe's and the protocol it speaks: `vpipe-detect 0.1.0 (vpipe 0.1.0, protocol 1.1)`. The package is the one named after the plugin's top-level module (`vpipe_detect` is `vpipe-detect`), or else the one that installed it. A plugin run as a script prints vpipe's alone. Override the class method `version()` to print something else. To add options, override two class methods: `add_arguments` declares them on an `argparse` parser, and `from_args` builds the plugin from the parsed values. Step 4 of the guide, [Add an option](../../plugins/README.md#4-add-an-option), adds one.

`from_argv(argv)` does the same as `main()` without running the plugin, which is handy in tests: `BrightnessPlugin.from_argv(["--min", "50"])`.

`vpipe.args` holds the argparse types that the official plugins share, so that an option is read and checked the same way everywhere, with the same message when a value is refused:

| Type | Takes | Refuses |
| :--- | :--- | :--- |
| `positive_int` | An integer of at least 1: a batch size | `0`, `-3` |
| `fraction` | A number from 0 to 1: a score, an overlap | `1.5` |
| `name_list` | Comma-separated names, such as classes: `car, truck,,bus` gives `["car", "truck", "bus"]` | — |
| `per_channel` | `R,G,B`, or one number for the three channels: a mean or a standard deviation | `1,2` |
| `attribute_name` | The name of an attribute of the detections | an empty name |

```python
from vpipe.args import name_list, positive_int

parser.add_argument("--on", type=name_list, help="comma-separated classes")
parser.add_argument("--batch", type=positive_int, default=4)
```

Options that are wrong together, such as one that needs another, are checked in `from_args`: raise `vpipe.args.UsageError` there. The SDK reports it as argparse reports a bad value, with the usage, the message and status 2:

```text
$ vpipe-track --reid
usage: vpipe-track [-h] [--on-error {pass,raise}] ...
vpipe-track: error: --height, --floor and --reid need --calibration
```

Conventions, so that every plugin takes the same flags:

- A model plugin takes its model as `--onnx PATH`, with `type=vpipe.model_arg` (see [Models](#models)).
- The Tinygrad device isn't a flag: Tinygrad reads it from the `DEV` environment variable (`DEV=CUDA`, `DEV=METAL`, `DEV=CPU`, …), and picks the best available one when it's unset.

### Describing a plugin to a program

`--help` is written for people. A program that builds pipelines, such as [vpipe-studio](https://github.com/tensorworksio/vpipe-studio), asks a plugin what it is with `--describe`, as it asks [every `vpipe-*` tool](../../crates/vpipe-cli/README.md#driving-vpipe-from-a-program). Every plugin started with `main()` takes it, with nothing to write:

```bash
vpipe-detect --describe
```

It prints one JSON object on one line of `stdout`, cut short here, and exits with status 0:

```json
{"interface": 1, "name": "vpipe-detect", "version": "0.1.0", "vpipe": "0.1.0", "protocol": "1.1", "layout": 1,
 "kind": "stage", "reads": "frames",
 "summary": "Detects objects with a YOLO model in ONNX, such as YOLO26 or YOLO11.",
 "description": "The model outputs either its final detections, ...",
 "options": [
   {"name": "on-error", "flags": ["--on-error"], "type": "choice", "metavar": "{pass,drop,raise}", "default": "pass",
    "choices": ["pass", "drop", "raise"], "required": false, "repeatable": false, "help": "what to do with a line that fails: ..."},
   {"name": "onnx", "flags": ["--onnx"], "type": "model", "metavar": "ONNX", "required": true, "repeatable": false,
    "help": "detection model (.onnx): a path, or a file name in /home/me/.local/share/vpipe/models"},
   {"name": "conf", "flags": ["--conf"], "type": "fraction", "metavar": "CONF", "default": 0.25, "min": 0, "max": 1,
    "required": false, "repeatable": false, "help": "minimum score of a detection (default: 0.25)"}
 ],
 "groups": [], "positionals": [], "trailing": null}
```

The plugin isn't built: no model is loaded, and the options it requires, such as `--onnx`, aren't needed. Those given are still checked, so a bad one is a usage error, with status 2.

The SDK reads the object from the plugin's class and from the parser that `add_arguments` fills, so it follows the options by itself:

| Key | Comes from |
| :--- | :--- |
| `name` | The command, as `--help` shows it |
| `version`, `vpipe`, `protocol`, `layout` | The release of the plugin's package, as `--version` finds it (`null` for a plugin that no package holds, such as a script), vpipe's, and the protocol and the arena layout it speaks |
| `kind`, `reads` | `stage`, and the method the class overrides: `meta` with `process_meta`, `frames` otherwise |
| `summary`, `description` | The class docstring: its first paragraph, then the rest, each paragraph on one line |
| `options` | Every option of `--help`, in its order, but `--help`, `--version` and `--describe`, with what `add_argument` was given: its flags, `metavar`, `default`, `choices`, `required`, and `help` with its `%(default)s` filled in. An option with `action="append"` is `repeatable`. An empty list or mapping is no `default` |
| `groups` | The groups of `add_mutually_exclusive_group`: options of which one at most may be given |
| `positionals` | The arguments without a flag |

The `type` of an option is the name of its argparse `type`. A program knows how to ask for each of these, so prefer them to a function of your own:

| `type=` in `add_argument` | `type` in the description | Bounds |
| :--- | :--- | :--- |
| none, `str` | `string` | |
| `int`, `float` | `int`, `float` | |
| `pathlib.Path` | `path` | |
| `choices=[...]` | `choice`, with its `choices` | |
| `action="store_true"` | `flag` | |
| `vpipe.model_arg` | `model` | |
| `vpipe.args.positive_int` | `positive_int` | `min` 1 |
| `vpipe.args.fraction` | `fraction` | `min` 0, `max` 1 |
| `vpipe.args.name_list`, `per_channel`, `attribute_name` | `name_list`, `per_channel`, `attribute_name` | |
| Any other function | `string`, with the function's name as `type_name` | |

What `from_args` checks, such as an option that needs another (`UsageError`), isn't described: argparse doesn't know it.

**A model's classes.** With `--onnx`, and `--labels` when the plugin has it, the description gains what the plugin would read in the model, so that a program can offer its classes without parsing ONNX:

```bash
vpipe-detect --describe --onnx yolo26n.onnx
```

```json
{"interface": 1, "name": "vpipe-detect", "...": "...",
 "model": {"onnx": "/home/me/.local/share/vpipe/models/yolo26n.onnx", "classes": ["person", "bicycle", "car"]}}
```

`classes` holds the names that [`vpipe.class_names`](#models) gives, each at the place of its class number, and is empty for a model without names. Only the metadata of the file is read: the model is neither loaded nor compiled. A model that can't be found or read is a usage error, with status 2. A plugin gets this by following the conventions above: its model is `--onnx`, its labels file `--labels`.

[`INTERFACE.md`](../../INTERFACE.md) is the reference: every key and every type. [`tests/fixtures/interface/describe/`](../../tests/fixtures/interface/describe) holds what each official plugin prints, which its tests compare (`helpers.check_golden`): after a change of options, `uv run invoke golden` rewrites the files.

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

### From frames to Tinygrad tensors (`vpipe.tensor_bridge`)

[Run a model](../../plugins/README.md#run-a-model), in the guide, gives the recipe that the official plugins follow, and a sketch of a plugin that uses these helpers.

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

### Models on crops (`vpipe.crop_model`)

`CropModel` runs an ONNX model on the boxes of a frame: an image classifier, a text recognition model, a Re-ID model. It does steps 2 to 5 of [Run a model](../../plugins/README.md#run-a-model) for you. A subclass says what output it expects, and turns the rows into its results. `vpipe-classify`, `vpipe-ocr` and `vpipe-reid` are built on it.

```python
from vpipe.crop_model import CropModel
from vpipe.tensor_bridge import warming_up


class ColorModel(CropModel):
    """A classifier whose output is (N, 3): one score per color."""

    def check_output(self, shape: tuple[int, ...]) -> None:
        if shape[1] != 3:
            raise ValueError(f"{self.model_path}: expected 3 scores, found {shape[1]}")


model = ColorModel("colors.onnx", batch=4)
with warming_up():
    model.warmup()                              # compiles batches of 1, 2 and 4
scores = model.run(frame, [d["bbox"] for d in detections])   # (N, 3) NumPy array
```

What it does with each frame's boxes:

1. **Crops on the host.** `crop_batch` cuts the boxes out of the frame and stretches them to the model's input size, so that only the crops go to the device.
2. **Batches of fixed sizes.** A model exported with a fixed batch size runs batches of that size. Any other runs batches of 1, 2, 4, … up to `batch`, each compiled with `TinyJit` by `warmup`. A frame's boxes go to the smallest batch they fit in, so one box doesn't pay for four.
3. **The model's input, on the device.** Inside the compiled function, the crops are copied to the device, turned to gray for a 1-channel input (BT.601 luma, rounded), normalized as `(pixel - mean) / std` for a float input, and permuted for an NCHW input. A uint8 input is the model's to normalize: it refuses another `mean` or `std` than the class's.
4. **One output.** The first output of rank `OUTPUT_RANK` is kept, one row per crop. `finish` runs on it, still on the device.

| Class attribute or method | Default | Override it to |
| :--- | :--- | :--- |
| `OUTPUT_RANK`, `OUTPUT` | `2`, `"(N, values)"` | Use another output: `3` and `"(N, positions, characters)"` for an OCR model. `OUTPUT` is the shape in the error message |
| `CHANNELS` | `(3,)` | Take gray inputs too: `(1, 3)` |
| `MEAN`, `STD` | `(0, 0, 0)`, `(255, 255, 255)`: pixels in [0, 1] | Change the normalization by default, such as ImageNet's. `mean` and `std` change it for one model |
| `check_output(shape)` | Accepts any shape | Check the output's shape on the first runs, and keep its sizes (the number of classes): raise `ValueError` when it doesn't fit |
| `finish(output)` | `output.float()` | Post-process the output on the device, inside the compiled function: `vpipe-reid` scales each embedding to a length of 1 |

`run(frame, boxes)` returns the rows, `(N, ...)`, in the order of the boxes: `(0, ...)` for no box. `describe(details)` gives the line for the plugin's log: `64x128 NHWC uint8 input, <details>, batches of 1, 2, 4, on CUDA`.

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
    CHECK --> VIEW["_get_zero_copy_array(meta)<br/>opens the arena on first use, check_frame,<br/>then wraps the slot as an np.ndarray"]
    VIEW --> PROC["process_frame(frame, meta), or process_frames(frames, metas)<br/>your code: inference, enrich meta"]
    PROC --> DROP{"returned None?"}
    DROP -->|"yes"| REL["release_slot(slot_id)<br/>the frame is dropped"]
    REL --> READ
    DROP -->|"no"| AFTER["check_frame again:<br/>was the slot refilled meanwhile?"]
    AFTER --> WRITE["real_out.write(orjson.dumps(meta) + newline)"]
    WRITE --> READ
    READ -->|"EOF"| FINISH["finish()<br/>your code: emit a summary"] --> END["exit<br/>(status 1 if any line or finish() failed)"]
    PARSE -->|"error"| FAIL{"on_error"}
    CHECK -->|"ProtocolError"| FAIL
    VIEW -->|"StaleFrameError"| FAIL
    AFTER -->|"StaleFrameError"| FAIL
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

### Skipping older frames (`leaky` downstream)

A live source can't wait for a slow plugin, so frames queue up in front of it: a plugin at 10 fps behind a pool of 16 slots works on frames up to 1.6 s old. When a line has `"leaky": "downstream"` (the default of `vpipe-source` for cameras, see [`--leaky`](../../crates/vpipe-cli/README.md#vpipe-source)), the SDK keeps the plugin on the freshest frame instead:

1. Before each frame, it reads every line already waiting on `stdin`, without blocking.
2. Of the waiting lines of one arena, it only keeps the newest. It releases the slots of the others, since no later stage will see their lines.
3. It processes the next waiting line.

Lines of other arenas (several cameras into one plugin), and lines of another `leaky` mode, are never skipped, and keep their order. So a frame waits at most for the frame being processed, instead of the whole pool. Plugins need no code for it. At the end of `stdin`, the plugin prints the number of frames it skipped, and a `vpipe-probe` after it counts them as dropped.

### When a line fails

A line fails when it isn't valid JSON, when `check_line()` rejects it, when its slot no longer holds its frame (see [stale lines](#stale-lines)), when `process_frame` raises, or when `process_meta` raises or returns something else than a `dict`. The class attribute `on_error` decides what happens next:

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

### Stale lines

A line's `frame_id` is also written in its slot's header, by the source. When the two differ, the slot was released and refilled with another frame: a stage released it too early (a bug), or the lines were saved and replayed. The line then holds no reference to the slot, and its pixels are another frame's.

So the SDK calls `check_frame` (see [`libvpipe-shm`](../../crates/libvpipe-shm/README.md#stale-lines)) before it gives a frame to `process_frame`, and again after: the slot may be refilled while the plugin reads it. A stale line fails with `vpipe.StaleFrameError`, logged without a traceback:

```text
Plugin: line 12: StaleFrameError: Slot 2 of /vpipe_cam1 holds frame #57, not #3: the slot was released and refilled
```

The results of `process_frame` on that frame are dropped, and `on_error` applies as for any failure. But the SDK never releases the slot of a stale line, even with `"drop"`: that would take a reference away from the frame that refilled it. `vpipe-sink` and `vpipe-tee` follow the same rule. A line without `frame_id` isn't checked.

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
- `frame_id` or `pts_ns`, the frame's time in the video, is present and isn't an unsigned integer.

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
uv run invoke fmt         # ruff: imports and formatting (and rustfmt)
uv run invoke lint        # ruff check: every function needs full type annotations
uv run invoke typecheck   # ty
uv run invoke test        # pytest (and cargo test)
```

The Python unit tests live in [`tests/unit/`](../../tests/unit), one file per theme: `test_core.py` covers the `PyShmArena` binding, and `VPipePlugin` is covered by `test_frames.py` (zero-copy views, arena caching), `test_run.py` (the JSONL loop of `run()`, a clean `stdout`, stopping), `test_errors.py` (`on_error`), `test_options.py`, `test_leaky.py`, `test_stale_frames.py` (lines whose slot was refilled) and `test_process_meta.py` (`process_meta`, `emit`, `finish`). Use the `arena` fixture of [`tests/conftest.py`](../../tests/conftest.py) to get a temporary 64×64×3 arena whose file is always removed afterwards.

If you change the Rust binding, rebuild it (`uv run invoke build`) and update `_core.pyi`. See [`AGENTS.md`](../../AGENTS.md).
