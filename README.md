# VPipe — Zero-Copy Unix Video Pipeline

**VPipe** lets you chain computer-vision stages (detection, tracking, Re-ID, OCR, …) in a plain Linux shell with the standard pipe operator `|`, without ever copying or re-encoding frames between processes.

```bash
vpipe-source --rtsp rtsp://cam1 --pool-size 32 \
  | vpipe-detect --onnx yolov8n.onnx \
  | jq -c 'select(.detections | length > 0)' \
  | vpipe-reid --onnx osnet_x0_25.onnx --target person \
  | vpipe-sink > events.jsonl
```

The trick: only a small **JSON line** (~300 bytes per frame) travels through the pipe. The pixels stay in a pre-allocated **ring buffer in `/dev/shm`** that each stage reads directly through `mmap`. Because the pipe carries plain text, any Unix tool (`jq`, `grep`, `tee`, `pv`, `awk`) can sit in the middle of a 4K video pipeline.

> [!NOTE]
> VPipe is at an early prototype stage. The shared-memory core, the Python SDK, `vpipe-source` and `vpipe-sink` work today. `vpipe-tee`, `vpipe-join` and the ONNX plugins (`vpipe-detect`, `vpipe-reid`, `vpipe-ocr`) are **planned**. See [Project status](#project-status). Commands that use planned tools show the target syntax, and their flags may still change.

---

## Table of contents

1. [How it works](#how-it-works)
2. [Project status](#project-status)
3. [Installation](#installation)
4. [Quick start (works today)](#quick-start-works-today)
5. [Building pipelines](#building-pipelines)
6. [The message format (JSONL)](#the-message-format-jsonl)
7. [Writing a plugin](#writing-a-plugin)
8. [Rules every stage must follow](#rules-every-stage-must-follow)
9. [Repository layout](#repository-layout)
10. [Contributing](#contributing)

---

## How it works

VPipe splits each pipeline into two planes:

| Plane | Carried by | Content | Size per frame |
| :--- | :--- | :--- | :--- |
| **Control plane** | Unix pipe (`stdin` → `stdout`) | One JSON object per line (JSONL): frame id, location in shared memory, accumulated detections | ~300 B |
| **Data plane** | POSIX shared memory (`/dev/shm`) | Raw RGB pixels in a fixed-size ring buffer of slots | H × W × C bytes |

```mermaid
flowchart LR
    subgraph CP ["Control plane: Unix pipe, JSONL on stdin/stdout"]
        direction LR
        SRC["vpipe-source<br/>(Rust)"] -->|"JSONL ~300 B"| DET["vpipe-detect<br/>(Tinygrad ONNX)"]
        DET -->|"JSONL"| JQ["jq / vpipe-tee<br/>(filter or split)"]
        JQ -->|"JSONL"| REID["vpipe-reid<br/>(Tinygrad ONNX)"]
        REID -->|"JSONL"| SINK["vpipe-sink<br/>(Rust)"]
    end

    subgraph DP ["Data plane: POSIX shared memory, zero copy"]
        SHM[("Ring buffer in /dev/shm<br/>slot 0, slot 1, ..., slot N-1<br/>64 B header (atomic ref_count) + RGB pixels")]
    end

    SRC ==>|"1. writes frame<br/>ref_count = 1"| SHM
    SHM -.->|"2. mmap read"| DET
    SHM -.->|"3. ROI crop read"| REID
    SINK ==>|"4. releases slot<br/>ref_count = 0"| SHM
```

The lifecycle of one frame:

1. **`vpipe-source`** claims a free slot in the ring buffer (`ref_count` 0 → 1), writes the frame into it, and prints one JSON line describing where the frame lives.
2. **Plugins** read the line, `mmap` the arena once (on the first frame), and get a NumPy/Tinygrad view on the pixels with **no copy and no system call**. They add their results to the JSON and print it again.
3. **`vpipe-sink`** decrements `ref_count`. When it reaches 0 the slot is free again, and the source can reuse it.

Since slots are never freed and re-allocated, the kernel does no per-frame work (no new inodes, no new page tables).

---

## Project status

| Component | Language | Status | Role |
| :--- | :--- | :--- | :--- |
| [`libvpipe-shm`](./crates/libvpipe-shm/README.md) | Rust | ✅ Available | Ring buffer in `/dev/shm`, atomic `ref_count` |
| [`vpipe-py`](./crates/vpipe-py/README.md) (`vpipe._core`) | Rust / PyO3 | ✅ Available | Exposes the ring buffer to Python |
| [`VPipePlugin`](./python/vpipe/README.md) | Python | ✅ Available | Base class for plugins: stdio loop, stdout protection, zero-copy frame view |
| [`vpipe-sink`](./crates/vpipe-cli/README.md) | Rust | ✅ Available | Releases slots, passes JSONL through |
| [`vpipe-source`](./crates/vpipe-cli/README.md#vpipe-source) | Rust | ✅ Available | Decodes video/RTSP/webcam (through ffmpeg) into `/dev/shm` |
| `vpipe-tee` / `vpipe-join` | Rust | 🚧 Planned | Fan-out and merge for parallel branches (MIMO) |
| `vpipe-detect` / `vpipe-reid` / `vpipe-ocr` | Python / Tinygrad | 🚧 Planned | Official ONNX plugins |
| Tinygrad tensor bridge | Python | 🚧 Planned | `/dev/shm` → `tinygrad.Tensor` via `Tensor.from_blob` |

---

## Installation

### Prerequisites

- Linux with `/dev/shm` (any modern distribution)
- Rust toolchain ([`rustup`](https://rustup.rs/), `cargo`)
- [`ffmpeg`](https://ffmpeg.org/) (with `ffprobe`), used by `vpipe-source` to decode videos
- [`uv`](https://docs.astral.sh/uv/), the Python package manager. It installs Python 3.14 (pinned in `.python-version`) automatically.

### Build

```bash
git clone <repo-url> vpipe && cd vpipe

# 1. Create the virtual environment and install the dev tools (invoke, maturin, black, isort, mypy, pytest)
uv sync --dev

# 2. Compile the native Python module (vpipe._core) and the Rust CLI binaries (vpipe-sink, ...)
uv run invoke build

# 3. Optional: put the binaries on your PATH for this shell
export PATH="$PWD/target/release:$PATH"
```

Check the install:

```bash
uv run python -c "import vpipe; print(vpipe.PyShmArena, vpipe.VPipePlugin)"
```

---

## Quick start (works today)

`vpipe-source` doesn't exist yet, so this example uses a tiny Python source built on the same ring buffer. It runs a full **source → plugin → sink** pipeline.

**1. A test source.** It creates an 8-slot arena, fills each frame with a constant value and prints one JSON line per frame. At the end, it waits for the sink to release every slot, then removes the arena. Save it as `demo_source.py`:

```python
import ctypes, sys, time

import numpy as np
import orjson

from vpipe import PyShmArena

H, W, C, SLOTS = 480, 640, 3, 8
arena = PyShmArena.create("/vpipe_demo", SLOTS, H * W * C)

hint = 0
for frame_id in range(int(sys.argv[1])):
    while (slot := arena.acquire_free_slot(hint)) is None:  # every slot busy: wait (backpressure)
        time.sleep(0.001)
    hint = slot + 1

    buf = (ctypes.c_uint8 * (H * W * C)).from_address(arena.slot_ptr_addr(slot))
    np.ndarray((H, W, C), np.uint8, buffer=buf)[:] = frame_id % 256  # "decode" a frame
    timestamp_ns = time.time_ns()
    arena.write_frame_meta(slot, W, H, C, frame_id, timestamp_ns)

    meta = {
        "vpipe_version": "1.1",
        "frame_id": frame_id,
        "timestamp_ns": timestamp_ns,
        "memory": {"shm_name": "/vpipe_demo", "num_slots": SLOTS, "slot_id": slot,
                   "shape": [H, W, C], "dtype": "uint8", "layout": "HWC", "color": "RGB"},
    }
    sys.stdout.buffer.write(orjson.dumps(meta) + b"\n")
    sys.stdout.flush()

sys.stdout.close()  # EOF for the plugin
while any(arena.ref_count(i) for i in range(SLOTS)):  # drain: wait for the sink
    time.sleep(0.001)
arena.unlink()
```

**2. A plugin.** It reads the frame without copying it and adds one field. Save it as `mean_plugin.py`:

```python
from vpipe import VPipePlugin


class MeanPlugin(VPipePlugin):
    def process_frame(self, frame, meta):
        print("logs are safe here: they go to stderr")
        meta["mean_pixel"] = float(frame.mean())
        return meta


if __name__ == "__main__":
    MeanPlugin().run()
```

**3. Run it.**

```bash
uv run python demo_source.py 20 \
  | uv run python mean_plugin.py \
  | ./target/release/vpipe-sink \
  | jq -c '{frame_id, slot: .memory.slot_id, mean_pixel}'
```

You'll see 20 frames go through only 8 slots, because `vpipe-sink` returns each slot to the pool:

```json
{"frame_id":0,"slot":0,"mean_pixel":0.0}
...
{"frame_id":19,"slot":3,"mean_pixel":19.0}
```

> [!TIP]
> If the pipeline is interrupted (Ctrl+C), the source doesn't get to remove the arena. Remove it with `rm /dev/shm/vpipe_demo`.

---

## Building pipelines

### 1. Linear pipeline (SISO)

One source, a chain of plugins, one sink. `ref_count` stays at 1 from start to end.

```bash
vpipe-source --video test.mp4 \
  | vpipe-detect --onnx yolov8n.onnx \
  | vpipe-reid --onnx osnet_x0_25.onnx --target person \
  | vpipe-ocr --onnx ppocr_v4.onnx --target license_plate \
  | vpipe-sink > events.jsonl
```

### 2. Mixing in standard Unix tools

The control plane is plain JSONL, so standard tools just work:

```bash
# Drop frames with no detection before running the expensive Re-ID model
... | vpipe-detect --onnx yolov8n.onnx \
    | jq -c 'select(.detections | length > 0)' \
    | vpipe-reid --onnx osnet.onnx | vpipe-sink

# Measure throughput (lines per second = FPS)
... | pv -l -r > /dev/null

# Log every message to a file while the pipeline keeps running
... | tee debug.jsonl | vpipe-sink
```

> [!WARNING]
> A filter that **drops** a line (like `jq select` or `grep`) also drops the only reference to that slot, so the slot is never released. Until a release-aware filter exists, put such filters **after** `vpipe-sink`, or make sure they only drop frames when you can afford to leak slots. Rewriting a line is safe; dropping one isn't.

### 3. Parallel branches: fan-out and join (MIMO)

To run two heavy models on the same frame **in parallel**, split the stream with `vpipe-tee` and merge it back with `vpipe-join`. Named pipes (`mkfifo`) connect the branches.

```mermaid
flowchart LR
    SRC["vpipe-source<br/>acquire: ref = 1"] --> DET["vpipe-detect"]
    DET --> TEE["vpipe-tee<br/>retain: ref = 2"]
    TEE -->|"FIFO A"| REID["vpipe-reid"]
    TEE -->|"FIFO B"| OCR["vpipe-ocr"]
    REID --> JOIN["vpipe-join<br/>merge by frame_id<br/>release: ref = 1"]
    OCR --> JOIN
    JOIN --> SINK["vpipe-sink<br/>release: ref = 0"]
```

```bash
mkfifo /tmp/vp_a /tmp/vp_b /tmp/vp_a_out /tmp/vp_b_out

# Start the branches and the join first (they block on their FIFOs)
vpipe-reid --onnx osnet.onnx < /tmp/vp_a > /tmp/vp_a_out &
vpipe-ocr  --onnx ppocr.onnx < /tmp/vp_b > /tmp/vp_b_out &
vpipe-join /tmp/vp_a_out /tmp/vp_b_out | vpipe-sink > events.jsonl &

# Then feed the tee
vpipe-source --rtsp rtsp://cam1 \
  | vpipe-detect --onnx yolov8n.onnx \
  | vpipe-tee /tmp/vp_a /tmp/vp_b
```

How the slot stays safe: before duplicating a line to N branches, `vpipe-tee` adds N − 1 references. `vpipe-join` waits for all N copies of the same `(shm_name, frame_id)`, merges them into one line and releases N − 1 references. `vpipe-sink` releases the last one.

### 4. Several cameras into one model (MISO)

The kernel guarantees that a `write()` of at most `PIPE_BUF` (4096 bytes on Linux) to a pipe is atomic. A JSON line is far smaller, so several sources can share one pipe without their lines ever getting interleaved. Each source owns its own arena.

```bash
( vpipe-source --rtsp rtsp://cam1 --shm /vpipe_cam1 &
  vpipe-source --rtsp rtsp://cam2 --shm /vpipe_cam2 ) \
  | vpipe-detect --onnx yolov8n.onnx --batch-size 2 \
  | vpipe-sink
```

### Topology summary

| Topology | Shell pattern | `ref_count` mechanism | Typical use |
| :--- | :--- | :--- | :--- |
| **SISO** (linear) | `src \| detect \| reid \| sink` | Stays at 1 | One stream, chain of models |
| **SIMO** (fan-out) | `... \| vpipe-tee A B` | +N − 1 before the split, each branch's copy gets released downstream | Pose, Re-ID and OCR at the same time on the same frame |
| **MISO** (multi-camera) | `(src1 & src2) \| detect` | One arena per source | Batch several cameras onto one GPU |
| **MIMO** (diamond) | `vpipe-tee` + FIFOs + `vpipe-join` | `join` waits for N copies and releases N − 1 | Run two heavy models in parallel, emit one merged line |

### Backpressure

Linux pipes buffer 64 KiB by default. If a stage is slower than the camera, its `stdin` fills up, the upstream `write()` blocks, and the pressure travels back to the source. Every slot then stays busy, and `acquire_free_slot()` returns `None`. The source decides what to do:

- **Blocking** (video files): wait for a free slot, never lose a frame. The quick-start source does this.
- **Drop frame** (live cameras): skip the frame and don't emit a line until a slot frees up. `frame_id` then has gaps.

`vpipe-source` picks **drop** for `--rtsp` and `--device`, **blocking** otherwise. Override it with `--on-full block|drop`.

---

## The message format (JSONL)

One line = one frame = one JSON object, ending with `\n`.

```json
{
  "vpipe_version": "1.1",
  "frame_id": 1042,
  "timestamp_ns": 1729248000123456,
  "memory": {
    "type": "posix_shm",
    "shm_name": "/vpipe_cam1",
    "num_slots": 32,
    "slot_id": 14,
    "shape": [1080, 1920, 3],
    "dtype": "uint8",
    "layout": "HWC",
    "color": "RGB"
  },
  "detections": [
    {
      "id": "det_0",
      "class": "person",
      "score": 0.94,
      "bbox": [120, 80, 240, 510],
      "attributes": { "reid": [0.021, -0.114, 0.882] }
    }
  ]
}
```

| Field | Required | Description |
| :--- | :---: | :--- |
| `memory.shm_name` | ✅ | Arena name, mapped to `/dev/shm/<name>` |
| `memory.slot_id` | ✅ | Slot that holds this frame. Stages reject an id outside the arena |
| `memory.shape` | ✅ | `[height, width, channels]`. H × W × C must equal the slot size stored in the arena header |
| `memory.num_slots` | — | Informational. Stages read the layout from the arena header, not from this field |
| `frame_id` | Recommended | Monotonic frame counter per source. `vpipe-join` uses it as the merge key |
| `timestamp_ns` | Recommended | Capture time in nanoseconds |
| `vpipe_version` | Recommended | Protocol version. `1.1` added the arena header (`LAYOUT_VERSION` 1): 1.0 and 1.1 stages can't share an arena |
| `memory.type`, `dtype`, `layout`, `color` | Recommended | Describe the pixel buffer. Only `posix_shm` / `uint8` / `HWC` / `RGB` exist today |
| `detections[]` | Optional | Results added by plugins. Each one has `class`, `score` and `bbox` as `[x1, y1, x2, y2]`, plus free-form `attributes` |

Stages must **pass through every field they don't know**, so that plugins from different authors can be combined.

---

## Writing a plugin

A plugin is any executable that reads JSONL on `stdin` and writes JSONL on `stdout`. You can write one in any language. In Python, subclass `VPipePlugin` and override `process_frame`:

```python
from vpipe import VPipePlugin


class MyPlugin(VPipePlugin):
    def process_frame(self, frame, meta):
        # frame: np.ndarray (H, W, C) uint8 that points straight into /dev/shm. Read it, never write to it.
        meta.setdefault("detections", []).append({"class": "thing", "score": 1.0, "bbox": [0, 0, 10, 10]})
        return meta


if __name__ == "__main__":
    MyPlugin().run()
```

`run()` handles reading `stdin`, parsing with `orjson`, mapping the arena, and protecting `stdout` so that a stray `print()` can't corrupt the stream. See [`python/vpipe/README.md`](./python/vpipe/README.md) for the internals and a Tinygrad/ONNX example.

To ship a plugin from **your own repository**, depend on `vpipe` and declare a console script. The command is then available on the `PATH` like any other stage:

```toml
[project]
dependencies = ["vpipe"]

[project.scripts]
vpipe-depth = "my_plugin:main"
```

---

## Rules every stage must follow

1. **`stdout` is JSONL only.** Logs, progress bars and warnings go to `stderr`.
2. **Never write to the frame.** Plugins enrich the JSON. The pixels are shared and read-only.
3. **Each reference is released exactly once.** Only the sink (or `vpipe-join` for extra branches) releases. A second release on a free slot is reported as a *double free*.
4. **Never drop a line before the sink** unless your stage releases the slot itself (see the [warning above](#2-mixing-in-standard-unix-tools)).
5. **Keep unknown fields.** Pass through everything you don't understand.
6. **Models are ONNX**, run through Tinygrad (`OnnxRunner` + `@TinyJit`) so the same plugin works on CUDA, Metal, AMD, OpenCL or CPU.

---

## Repository layout

```text
vpipe/
├── Cargo.toml            # Rust workspace
├── pyproject.toml        # Python package (built by maturin) + tool configs
├── AGENTS.md             # Conventions for contributors and AI agents
├── crates/
│   ├── libvpipe-shm/     # Ring buffer in /dev/shm + atomic ref counting
│   ├── vpipe-py/         # PyO3 binding, compiled into vpipe._core
│   └── vpipe-cli/        # Unix CLI binaries (vpipe-sink, ...)
└── python/vpipe/         # Python SDK (VPipePlugin) and, later, the official plugins
```

| Directory | Documentation |
| :--- | :--- |
| `crates/libvpipe-shm/` | [Memory layout and `ref_count` lifecycle](./crates/libvpipe-shm/README.md) |
| `crates/vpipe-py/` | [Zero-copy Rust → Python bridge](./crates/vpipe-py/README.md) |
| `crates/vpipe-cli/` | [CLI tools and MIMO routing](./crates/vpipe-cli/README.md) |
| `python/vpipe/` | [Plugin SDK and execution loop](./python/vpipe/README.md) |

---

## Contributing

Read [`AGENTS.md`](./AGENTS.md) before changing code. It covers dependency management (`uv`, `cargo`), formatting (`black`, `isort`, `rustfmt`), type checking (`mypy`), linting (`clippy`) and tests.

Every routine command is an [invoke](https://www.pyinvoke.org/) task defined in [`tasks.py`](./tasks.py):

```bash
uv run invoke --list    # fmt, lint, typecheck, build, test, check, all
uv run invoke fmt       # format Python and Rust code
uv run invoke check     # what CI runs: formatting check, clippy, mypy, build, tests
```

## License

MIT (see `Cargo.toml`).
