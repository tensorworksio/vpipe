# VPipe — Zero-Copy Unix Video Pipeline

**VPipe** lets you chain computer-vision stages (detection, tracking, Re-ID, OCR, …) in a plain Unix shell (Linux or macOS) with the standard pipe operator `|`, without ever copying or re-encoding frames between processes.

```bash
vpipe-source --rtsp rtsp://cam1 --pool-size 32 \
  | vpipe-detect --onnx yolo26n.onnx \
  | jq -c 'select(.detections | length > 0)' \
  | vpipe-reid --onnx osnet_x0_25.onnx --target person \
  | vpipe-sink > events.jsonl
```

The trick: only a small **JSON line** (~300 bytes per frame) travels through the pipe. The pixels stay in a pre-allocated **ring buffer in shared memory** (`/dev/shm` on Linux) that each stage reads directly through `mmap`. Because the pipe carries plain text, any Unix tool (`jq`, `grep`, `tee`, `pv`, `awk`) can sit in the middle of a 4K video pipeline.

> [!NOTE]
> VPipe is at an early prototype stage. The shared-memory core, the Python SDK, `vpipe-source`, `vpipe-detect`, `vpipe-stats`, `vpipe-view` and `vpipe-sink` work today. `vpipe-tee`, `vpipe-join`, `vpipe-reid` and `vpipe-ocr` are **planned**. See [Project status](#project-status). Commands that use planned tools show the target syntax, and their flags may still change.

---

## Table of contents

1. [How it works](#how-it-works)
2. [Project status](#project-status)
3. [Installation](#installation)
4. [Quick start (works today)](#quick-start-works-today)
5. [Building pipelines](#building-pipelines)
6. [Monitoring](#monitoring)
7. [The message format (JSONL)](#the-message-format-jsonl)
8. [Writing a plugin](#writing-a-plugin)
9. [Rules every stage must follow](#rules-every-stage-must-follow)
10. [Repository layout](#repository-layout)
11. [Contributing](#contributing)

---

## How it works

VPipe splits each pipeline into two planes:

| Plane | Carried by | Content | Size per frame |
| :--- | :--- | :--- | :--- |
| **Control plane** | Unix pipe (`stdin` → `stdout`) | One JSON object per line (JSONL): frame id, location in shared memory, accumulated detections | ~300 B |
| **Data plane** | Shared memory (a file in `/dev/shm` on Linux, `$TMPDIR` on macOS) | Raw RGB pixels in a fixed-size ring buffer of slots | H × W × C bytes |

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
        SHM[("Ring buffer in shared memory<br/>slot 0, slot 1, ..., slot N-1<br/>64 B header (atomic ref_count) + RGB pixels")]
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
| [`libvpipe-shm`](./crates/libvpipe-shm/README.md) | Rust | ✅ Available | Ring buffer in shared memory, atomic `ref_count` |
| [`vpipe-py`](./crates/vpipe-py/README.md) (`vpipe._core`) | Rust / PyO3 | ✅ Available | Exposes the ring buffer to Python |
| [`VPipePlugin`](./python/vpipe/README.md) | Python | ✅ Available | Base class for plugins: stdio loop, stdout protection, zero-copy frame view |
| [`vpipe-sink`](./crates/vpipe-cli/README.md) | Rust | ✅ Available | Releases slots, passes JSONL through |
| [`vpipe-source`](./crates/vpipe-cli/README.md#vpipe-source) | Rust | ✅ Available | Decodes video/RTSP/webcam (through ffmpeg) into shared memory |
| [`vpipe-stats`](./crates/vpipe-cli/README.md#vpipe-stats) | Rust | ✅ Available | Pass-through probe: frame rate, latency, dropped frames and pool occupancy on `stderr` |
| [`vpipe-view`](./crates/vpipe-cli/README.md#vpipe-view) | Rust | ✅ Available | Pass-through viewer: shows the frames with their detections drawn (`ffplay`), or records them (`ffmpeg --out`) |
| `vpipe-tee` / `vpipe-join` | Rust | 🚧 Planned | Fan-out and merge for parallel branches (MIMO) |
| [`vpipe-detect`](./python/vpipe/plugins/README.md#vpipe-detect) | Python / Tinygrad | ✅ Available | Object detection with an end-to-end ONNX model (YOLO26), resized on the GPU |
| `vpipe-reid` / `vpipe-ocr` | Python / Tinygrad | 🚧 Planned | Re-ID embeddings and text, per detection |
| [Tinygrad tensor bridge](./python/vpipe/README.md#from-frames-to-tinygrad-tensors-vpipetensor_bridge) | Python | ✅ Available | Shared memory → `tinygrad.Tensor`, plus ROI crops and model-input helpers |

---

## Installation

### Prerequisites

- Linux with `/dev/shm` (any modern distribution), or macOS. See [Linux and macOS](#linux-and-macos)
- Rust **1.95** or later ([`rustup`](https://rustup.rs/), `cargo`). Update it with `rustup update stable`
- [`ffmpeg`](https://ffmpeg.org/) (with `ffprobe`), used by `vpipe-source` to decode videos
- `clang`, only to run models on Tinygrad's CPU device (`apt install clang`, or the Xcode command line tools on macOS). GPUs don't need it
- [`uv`](https://docs.astral.sh/uv/), the Python package manager. It installs Python 3.14 (pinned in `.python-version`) automatically.

### Build

```bash
git clone <repo-url> vpipe && cd vpipe
./install.sh            # builds the vpipe-* tools and installs them into ~/.local/bin
./install.sh --plugins  # the same, plus the official Python plugins (vpipe-detect, ...)
./install.sh --dev      # the tools, plus the development environment (Python SDK, dev tools)
./install.sh --check    # only reports which requirements are installed
```

The script checks the [requirements](#requirements) first. For each one that is missing, it shows the command it would run and asks before running it: `apt-get` on Linux, Homebrew on macOS, [`rustup`](https://rustup.rs/) for Rust (distribution packages of Rust are too old), and the official installer for `uv`. Then it builds the tools from `Cargo.lock` (`cargo build --release --locked`) and copies them into `<prefix>/bin`.

| Option | Effect |
| :--- | :--- |
| `--prefix DIR` | Install into `DIR/bin` instead of `~/.local/bin`. A prefix you can't write to, like `/usr/local`, is installed with `sudo` after asking |
| `--plugins` | Also check `uv` (and offer `clang`), then install the Python plugins (`vpipe-detect`, …) with `uv tool install`. They get their own environment, which `uv` manages (`uv tool dir`), and their commands go into `<prefix>/bin` next to the tools. That prefix must be writable. Run it again after a `git pull` to update them |
| `--dev` | Also check `uv` (and offer `clang`), then run `uv sync --dev` and `uv run invoke build` |
| `-y`, `--yes` | Install missing requirements without asking |
| `--no-deps` | Never install a requirement: stop if one is missing |
| `--check` | Report the requirements and exit: status 0 when nothing required is missing |
| `--uninstall` | Remove the `vpipe-*` tools from `<prefix>/bin`, and the plugins' environment (`uv tool uninstall vpipe`). Requirements stay installed |

Debian and Ubuntu are supported through `apt-get`. On other distributions, the script still checks everything and tells you what to install with your package manager.

> [!NOTE]
> apt and Homebrew packages of the vpipe tools are planned. They will install the same files at the same place (`<prefix>/bin/vpipe-*`), and replace this script for users.

### Requirements

| Software | Version | Needed for | Debian / Ubuntu | macOS |
| :--- | :--- | :--- | :--- | :--- |
| Linux with `/dev/shm`, or macOS | — | Shared memory, see [Linux and macOS](#linux-and-macos) | — | — |
| C compiler | any | Linking the Rust code | `apt install build-essential` | `xcode-select --install` |
| Rust (`rustc`, `cargo`) | **1.95+** (tested 1.99) | Building the tools and the Python module | [`rustup`](https://rustup.rs/), then `rustup update stable` | same |
| `ffmpeg` and `ffprobe` | tested 6.1 | `vpipe-source`, integration tests | `apt install ffmpeg` | `brew install ffmpeg` |
| [`uv`](https://docs.astral.sh/uv/) | tested 0.10 | Python environment, plugins, dev tools | [installer](https://docs.astral.sh/uv/getting-started/installation/) | `brew install uv` |
| Python | **3.12+** | The `vpipe` package and plugins. The dev environment uses 3.14 (`.python-version`), which `uv` installs | installed by `uv` | same |
| `ffplay` | tested 6.1 | *Optional*: `vpipe-view`'s window. Comes with the `ffmpeg` packages | `apt install ffmpeg` | `brew install ffmpeg` |
| `clang` | any | *Optional*: Tinygrad's CPU device | `apt install clang` | `xcode-select --install` |
| GPU driver | — | *Optional*: Tinygrad on a GPU. NVIDIA needs the driver and CUDA's `nvrtc` library; Metal is built into macOS | NVIDIA driver + CUDA toolkit | built in |

Python packages are pinned in `uv.lock` (Tinygrad 0.14, NumPy, orjson, and the dev tools) and Rust crates in `Cargo.lock`: `uv` and `cargo` install them, nothing else needs to be installed by hand.

### Manual build

What `./install.sh --dev` runs, once the requirements are installed:

```bash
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

### Linux and macOS

VPipe runs on Linux and macOS. An arena is a plain file that every stage maps with `mmap(MAP_SHARED)`. Only its directory and a few system details differ:

| | Linux | macOS |
| :--- | :--- | :--- |
| Arena directory (`vpipe.shm_dir()`) | `/dev/shm` (`tmpfs`, in RAM) | `$TMPDIR` (per user, on disk) |
| Pre-allocation | `posix_fallocate` | `fcntl(F_PREALLOCATE)` |
| `--device` | V4L2 path, e.g. `/dev/video0` | AVFoundation camera index or name, e.g. `0` |
| `PIPE_BUF` (atomic pipe write) | 4096 bytes | **512 bytes**, see [MISO](#4-several-cameras-into-one-model-miso) |
| `shm-status` finds processes with | `/proc/<pid>/maps` | `lsof` |
| Tinygrad default device | CUDA, AMD, OpenCL or CPU | Metal |

Set `VPIPE_SHM_DIR` to put the arenas in another directory. Every stage of a pipeline must see the same value.

On macOS the frames still live in RAM (the page cache), but the system writes modified pages back to the disk from time to time. That's fine for development. For throughput measurements, put the arenas on a RAM disk:

```bash
# 2 GiB RAM disk (4194304 sectors of 512 bytes), mounted on /Volumes/vpipe
diskutil erasevolume HFS+ vpipe $(hdiutil attach -nomount ram://4194304)
export VPIPE_SHM_DIR=/Volumes/vpipe
# Remove it with: hdiutil detach /Volumes/vpipe
```

---

## Quick start (works today)

This runs a full **source → plugin → sink** pipeline on synthetic frames, so no video file is needed.

**1. A plugin.** It reads each frame without copying it and adds one field. Save it as `mean_plugin.py`:

```python
from vpipe import VPipePlugin


class MeanPlugin(VPipePlugin):
    def process_frame(self, frame, meta):
        print("logs are safe here: they go to stderr")
        meta["mean_pixel"] = float(frame.mean())
        return meta


if __name__ == "__main__":
    MeanPlugin.main()
```

**2. Run it.** `vpipe-source` generates 20 frames with ffmpeg, where every pixel of frame N has the value N:

```bash
./target/release/vpipe-source --lavfi "nullsrc=size=640x480:rate=30,format=gbrp,geq=r=N:g=N:b=N" \
    --frames 20 --pool-size 8 \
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

**3. Try a webcam.** This is a good first test on a real camera: `vpipe-source` captures 1280×720 frames at 15 fps, and `vpipe-sink` prints one line per frame and frees its slot. Put the binaries on your `PATH` first:

```bash
export PATH="$PWD/target/release:$PATH"
vpipe-source --device /dev/video0 --width 1280 --height 720 --fps 15 | vpipe-sink
```

On macOS, use `--device 0` (the first AVFoundation camera). The terminal may ask for camera access the first time. Press Ctrl+C to stop: `vpipe-source` releases the camera and removes its arena.

**4. Detect objects.** Put a YOLO26 model between the source and the sink, exported to ONNX by Ultralytics with its post-processing built in, into vpipe's models folder, where `--onnx yolo26n.onnx` finds it from any directory (see [Models](./python/vpipe/plugins/README.md#models)):

```bash
mkdir -p ~/.local/share/vpipe/models && cd ~/.local/share/vpipe/models
uvx --from ultralytics yolo export model=yolo26n.pt format=onnx nms=False
```

Then `vpipe-detect` runs it on the GPU (Tinygrad picks it; set `DEV=CPU` to force the CPU) and adds a `detections` list to each line, with boxes in the camera's pixels:

```bash
vpipe-source --device /dev/video0 --width 1280 --height 720 --fps 15 \
  | vpipe-detect --onnx yolo26n.onnx --classes person \
  | vpipe-stats --name det \
  | vpipe-sink | jq -c '[.detections[] | {class, score, bbox}]'
```

To see the boxes, put [`vpipe-view`](./crates/vpipe-cli/README.md#vpipe-view) before the sink: it opens an `ffplay` window with the detections drawn on the frames, and passes the lines on unchanged.

```bash
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx | vpipe-view | vpipe-sink > /dev/null
```

`vpipe-detect` comes with `./install.sh --plugins` (or run it as `uv run vpipe-detect` in the development environment). It takes about half a minute to compile the model before the first frame. See [`vpipe-detect`](./python/vpipe/plugins/README.md#vpipe-detect) for its options and the supported models.

**5. Use a real video.** Replace the `--lavfi ...` input with `--video your_video.mp4` (add `--realtime` to play it at its native frame rate) or `--rtsp rtsp://...`. See [`vpipe-source`](./crates/vpipe-cli/README.md#vpipe-source) for every option.

> [!TIP]
> When the input ends, or on Ctrl+C, `vpipe-source` waits for the pipeline to release its slots, then removes its arena. `ls /dev/shm` (`ls $TMPDIR` on macOS) shows no `vpipe_*` file afterwards. See [Monitoring](#monitoring) to watch a running pipeline.

---

## Building pipelines

### 1. Linear pipeline (SISO)

One source, a chain of plugins, one sink. `ref_count` stays at 1 from start to end.

```bash
vpipe-source --video test.mp4 \
  | vpipe-detect --onnx yolo26n.onnx \
  | vpipe-reid --onnx osnet_x0_25.onnx --target person \
  | vpipe-ocr --onnx ppocr_v4.onnx --target license_plate \
  | vpipe-sink > events.jsonl
```

### 2. Mixing in standard Unix tools

The control plane is plain JSONL, so standard tools just work:

```bash
# Drop frames with no detection before running the expensive Re-ID model
... | vpipe-detect --onnx yolo26n.onnx \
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
  | vpipe-detect --onnx yolo26n.onnx \
  | vpipe-tee /tmp/vp_a /tmp/vp_b
```

How the slot stays safe: before duplicating a line to N branches, `vpipe-tee` adds N − 1 references. `vpipe-join` waits for all N copies of the same `(shm_name, frame_id)`, merges them into one line and releases N − 1 references. `vpipe-sink` releases the last one.

### 4. Several cameras into one model (MISO)

The kernel guarantees that a `write()` of at most `PIPE_BUF` bytes to a pipe is atomic. On Linux, `PIPE_BUF` is 4096 bytes. A JSON line is far smaller, so several sources can share one pipe without their lines ever getting interleaved. Each source owns its own arena.

> [!WARNING]
> On macOS, `PIPE_BUF` is only 512 bytes. Source lines (~300 bytes) fit, so the pattern below works. But lines enriched by plugins (lists of detections) easily exceed 512 bytes: on macOS, never let several stages that emit enriched lines write into one shared pipe, or their lines can interleave.

```bash
( vpipe-source --rtsp rtsp://cam1 --shm /vpipe_cam1 &
  vpipe-source --rtsp rtsp://cam2 --shm /vpipe_cam2 ) \
  | vpipe-detect --onnx yolo26n.onnx \
  | vpipe-sink
```

`vpipe-detect` runs the frames one at a time, whatever arena they come from. Batching frames from several cameras into one model call is planned.

### Topology summary

| Topology | Shell pattern | `ref_count` mechanism | Typical use |
| :--- | :--- | :--- | :--- |
| **SISO** (linear) | `src \| detect \| reid \| sink` | Stays at 1 | One stream, chain of models |
| **SIMO** (fan-out) | `... \| vpipe-tee A B` | +N − 1 before the split, each branch's copy gets released downstream | Pose, Re-ID and OCR at the same time on the same frame |
| **MISO** (multi-camera) | `(src1 & src2) \| detect` | One arena per source | Batch several cameras onto one GPU |
| **MIMO** (diamond) | `vpipe-tee` + FIFOs + `vpipe-join` | `join` waits for N copies and releases N − 1 | Run two heavy models in parallel, emit one merged line |

### Backpressure

Linux pipes buffer 64 KiB by default (macOS starts at 16 KiB and grows up to 64 KiB). If a stage is slower than the camera, its `stdin` fills up, the upstream `write()` blocks, and the pressure travels back to the source. Every slot then stays busy, and `acquire_free_slot()` returns `None`. The source decides what to do:

- **Blocking** (video files): wait for a free slot, never lose a frame.
- **Drop frame** (live cameras): skip the frame and don't emit a line until a slot frees up. `frame_id` then has gaps.

`vpipe-source` picks **drop** for `--rtsp` and `--device`, **blocking** otherwise. Override it with `--on-full block|drop`.

---

## Monitoring

Each arena takes `64 + pool_size × (64 + W × H × 3)` bytes (rounded up to 64 per slot) of RAM in the arena directory (`/dev/shm` on Linux), allocated in full when the source starts. For example, 16 slots of 1920×1080 RGB take 95 MiB, and 16 slots of 1280×720 take 42 MiB.

**The vpipe arenas.** `shm-status` lists every arena with its size, the number of busy slots (`ref_count` > 0) and the processes that map it. An arena that no process maps is stale (a source was killed with `SIGKILL`): remove it with `rm`.

```bash
uv run invoke shm-status            # once
uv run invoke shm-status --watch    # refresh every second, Ctrl+C to quit
```

```text
/dev/shm: 150.8 MiB used of 7.7 GiB (2%)

ARENA                              SIZE SLOTS BUSY       FRAME  PROCESSES
/vpipe_cam1                    42.2 MiB    16    2     2.6 MiB  92251 vpipe-source, 92253 vpipe-sink, 92258 python3
```

**RAM used by `/dev/shm` (Linux).** It's a `tmpfs`: its files live in RAM and count as *shared* memory.

```bash
df -h /dev/shm                                   # used / total (the limit is 50% of RAM by default)
ls -lh /dev/shm/vpipe_*                          # one file per arena
grep -E '^(Shmem|MemAvailable):' /proc/meminfo   # all shared memory, and what's left
free -h                                          # the "shared" column
watch -n1 'df -h /dev/shm; ls -lh /dev/shm/vpipe_*'
sudo mount -o remount,size=16G /dev/shm          # raise the limit until the next reboot
```

**Who uses an arena.** Every stage maps the arena once. Its pages are shared, so they are counted once in RAM even if they appear in the RSS of every process.

```bash
fuser -v /dev/shm/vpipe_cam1                     # processes that map it
pmap -x <pid> | grep vpipe                       # size and RSS of the mapping in one process
grep -A6 vpipe_cam1 /proc/<pid>/smaps | grep -E '^(Rss|Pss)'   # Pss = this process's share
```

**On macOS** the arenas are files in `$TMPDIR` (or `$VPIPE_SHM_DIR`):

```bash
ls -lh "$TMPDIR"/vpipe_*                         # one file per arena
lsof "$TMPDIR"/vpipe_cam1                        # processes that map it
vmmap <pid> | grep vpipe                         # the mapping in one process
```

**Throughput and latency.** Put [`vpipe-stats`](./crates/vpipe-cli/README.md#vpipe-stats) anywhere in the pipe, as many times as you like: it passes the lines through unchanged and reports every second, on `stderr`, the frame rate, the latency (now − `timestamp_ns`, the capture time), the frames dropped before that point and the busy slots. Two of them around a plugin show whether frames wait in front of it:

```bash
vpipe-source --rtsp rtsp://cam1/stream \
  | vpipe-stats --name src | plugin | vpipe-stats --name det \
  | vpipe-sink > /dev/null
```

```text
vpipe-stats[src]: 10.0 fps | latency p50 0.1 ms, max 0.2 ms | 15 dropped | pool 4/4
vpipe-stats[det]: 10.0 fps | latency p50 348 ms, max 349 ms | 15 dropped | pool 4/4
```

`vpipe-source` also prints a summary on `stderr` when it stops: frames streamed and frames dropped (in `--on-full drop` mode).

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
| `memory.shm_name` | ✅ | Arena name, mapped to `<shm_dir>/<name>` (`/dev/shm/<name>` on Linux) |
| `memory.slot_id` | ✅ | Slot that holds this frame. Stages reject an id outside the arena |
| `memory.shape` | ✅ | `[height, width, channels]`, with 3 channels (RGB). H × W × C must equal the slot size stored in the arena header |
| `memory.num_slots` | — | Informational. Stages read the layout from the arena header, not from this field |
| `frame_id` | Recommended | Monotonic frame counter per source. `vpipe-join` uses it as the merge key |
| `timestamp_ns` | Recommended | Capture time in nanoseconds |
| `vpipe_version` | Recommended | Protocol version. `1.1` added the arena header (`LAYOUT_VERSION` 1): 1.0 and 1.1 stages can't share an arena |
| `memory.type`, `dtype`, `layout`, `color` | Recommended | Describe the pixel buffer. Only `posix_shm` / `uint8` / `HWC` / `RGB` exist today |
| `detections[]` | Optional | Results added by plugins. Each one has a `class` (string), a `score` in [0, 1] and a `bbox` as `[x1, y1, x2, y2]` with `x1 <= x2` and `y1 <= y2`, plus an optional `id` (string, unique in the line) and optional free-form `attributes` (an object). A `bbox` is always in **pixels of the frame in shared memory** (`memory.shape`), whatever size a model resized it to: a plugin maps its boxes back (`Letterbox.to_frame`), so the next stages can crop and draw without knowing what another stage did. `vpipe.check_detection` (Python) and `vpipe_cli::protocol::Detection` (Rust) check an entry, with the same rules |
| `errors[]` | Optional | Added by a Python plugin that failed on this frame and passed it on: `{"stage": "MyPlugin", "error": "RuntimeError: ..."}`. See [When a line fails](./python/vpipe/README.md#when-a-line-fails) |

Stages must **pass through every field they don't know**, so that plugins from different authors can be combined.

The schema grows with the stages that produce its fields: a field is added when the first stage that writes it is, such as `track_id` with a tracker or `attributes.text` with OCR. A new optional field keeps `vpipe_version`, since older stages pass it through. Only a breaking change (a new binary layout, or a field that changes meaning or disappears) bumps it.

Stages that read pixels (Python plugins, `vpipe-view`) check each line before reading its frame: a missing `memory` field, another `vpipe_version`, or a pixel format other than `posix_shm` / `uint8` / `HWC` / `RGB` is an error (`vpipe.ProtocolError` in Python). Python and Rust apply the same rules with the same messages. See the [SDK README](./python/vpipe/README.md#which-lines-are-accepted). Stages that only release slots read `memory.shm_name` and `memory.slot_id` alone, so that a line no stage could read is still released.

---

## Writing a plugin

A plugin is any executable that reads JSONL on `stdin` and writes JSONL on `stdout`. You can write one in any language. In Python, subclass `VPipePlugin` and override `process_frame`:

```python
from vpipe import VPipePlugin


class MyPlugin(VPipePlugin):
    """Shown by --help."""

    def process_frame(self, frame, meta):
        # frame: np.ndarray (H, W, C) uint8 that points straight into the shared arena. Read it, never write to it.
        meta.setdefault("detections", []).append({"class": "thing", "score": 1.0, "bbox": [0, 0, 10, 10]})
        return meta


if __name__ == "__main__":
    MyPlugin.main()
```

`main()` parses the command line (`--help`, `--on-error`, and your own options), then `run()` handles reading `stdin`, checking and parsing each line, mapping the arena, and protecting `stdout` so that a stray `print()` can't corrupt the stream. Return `None` from `process_frame` to drop a frame. An exception doesn't stop the pipeline: by default the line goes on with an `errors` entry. See [`python/vpipe/README.md`](./python/vpipe/README.md) for the internals and a Tinygrad/ONNX example.

A plugin doesn't need to live in this repository: start from [`examples/plugin-template`](./examples/plugin-template/README.md), a project of its own that depends on `vpipe` and declares its command. `uv tool install .` then puts the command on the `PATH`, like any other stage:

```toml
[project]
dependencies = ["vpipe"]

[project.scripts]
vpipe-depth = "my_plugin:MyPlugin.main"

[tool.uv.sources]   # until vpipe is on PyPI
vpipe = { git = "https://github.com/tensorworksio/vpipe" }
```

```bash
uv tool install .   # vpipe-depth goes into ~/.local/bin
vpipe-source --video clip.mp4 | vpipe-depth | vpipe-sink
```

---

## Rules every stage must follow

1. **`stdout` is JSONL only.** Logs, progress bars and warnings go to `stderr`.
2. **Never write to the frame.** Plugins enrich the JSON. The pixels are shared and read-only.
3. **Each reference is released exactly once.** Only the sink (or `vpipe-join` for extra branches) releases. A second release on a free slot is reported as a *double free*.
4. **Never drop a line before the sink** unless your stage releases the slot itself (see the [warning above](#2-mixing-in-standard-unix-tools)). A Python plugin drops a frame by returning `None` from `process_frame`, and the SDK releases the slot for it.
5. **Keep unknown fields.** Pass through everything you don't understand.
6. **Models are ONNX**, run through Tinygrad (`OnnxRunner` + `@TinyJit`) so the same plugin works on CUDA, Metal, AMD, OpenCL or CPU.

---

## Repository layout

```text
vpipe/
├── Cargo.toml            # Rust workspace
├── pyproject.toml        # Python package (built by maturin) + tool configs
├── AGENTS.md             # Conventions for contributors and AI agents
├── install.sh            # Installs the requirements and the vpipe-* tools (./install.sh --help)
├── tasks/                # invoke tasks: format, lint, type-check, build, test, shm-status
├── crates/
│   ├── libvpipe-shm/     # Shared-memory ring buffer + atomic ref counting
│   ├── vpipe-py/         # PyO3 binding, compiled into vpipe._core
│   └── vpipe-cli/        # Unix CLI binaries (vpipe-source, vpipe-stats, vpipe-view, vpipe-sink, ...)
├── examples/
│   └── plugin-template/  # A plugin in a project of its own, to copy out of the repository
├── python/vpipe/         # Python SDK (VPipePlugin, tensor bridge)
│   └── plugins/          # Official plugins (vpipe-detect)
└── tests/
    ├── unit/             # Python unit tests (SDK, binding, tasks)
    └── integration/      # Whole pipelines: release binaries + a real plugin
```

| Directory | Documentation |
| :--- | :--- |
| `crates/libvpipe-shm/` | [Memory layout and `ref_count` lifecycle](./crates/libvpipe-shm/README.md) |
| `crates/vpipe-py/` | [Zero-copy Rust → Python bridge](./crates/vpipe-py/README.md) |
| `crates/vpipe-cli/` | [CLI tools and MIMO routing](./crates/vpipe-cli/README.md) |
| `python/vpipe/` | [Plugin SDK and execution loop](./python/vpipe/README.md) |
| `python/vpipe/plugins/` | [Official plugins: `vpipe-detect`](./python/vpipe/plugins/README.md) |
| `examples/plugin-template/` | [Writing a plugin outside this repository](./examples/plugin-template/README.md) |

---

## Contributing

Read [`AGENTS.md`](./AGENTS.md) before changing code. It covers dependency management (`uv`, `cargo`), formatting (`black`, `isort`, `rustfmt`), type checking (`mypy`), linting (`clippy`) and tests.

Every routine command is an [invoke](https://www.pyinvoke.org/) task defined in [`tasks/`](./tasks):

```bash
uv run invoke --list          # fmt, lint, typecheck, build, test, integration, check, shm-status, all
uv run invoke fmt             # format Python and Rust code
uv run invoke test            # Rust tests + Python unit tests
uv run invoke integration     # build, then run whole pipelines (needs ffmpeg)
uv run invoke check           # what CI runs: formatting check, clippy, mypy, build, all tests
```

The **unit tests** (`tests/unit/`) need no binary and run in under a second. The **integration tests** (`tests/integration/`) run real pipelines made of the release binaries and a real `VPipePlugin` script: ffmpeg generates every input on the fly (synthetic `lavfi` streams and a small video file), so no test media is needed. The frames go through `vpipe-source | plugin | vpipe-sink`, with checks on the pixels the plugin reads. They also cover a slow plugin (blocking and drop modes), two sources feeding one plugin, a plugin that crashes, Ctrl+C on a live pipeline, the latency measured by `vpipe-stats` in front of and behind a slow plugin, `vpipe-detect` with a tiny end-to-end model generated by the test, `vpipe-view` recording its boxes drawn on every frame (checked pixel by pixel), and the [webcam pipeline](#quick-start-works-today) on a camera-like stream (paced, scaled to 1280×720 and resampled to 15 fps). Every test also checks that no arena file is left behind.

## License

MIT (see `Cargo.toml`).
