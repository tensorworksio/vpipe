# VPipe — Zero-Copy Unix Video Pipeline

**VPipe** chains computer-vision stages (detection, tracking, Re-ID, OCR, …) in a plain Unix shell, on Linux or macOS, with the pipe operator `|`:

```bash
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx | vpipe-view | vpipe-sink > /dev/null
```

The frames stay in shared memory, and only one small JSON line per frame goes through the pipe, so any Unix tool (`jq`, `tee`, `pv`, …) can sit in the middle. [How a pipeline works](./crates/vpipe-cli/README.md#how-a-pipeline-works) explains it.

> [!NOTE]
> VPipe is an early prototype. The tools below work today. `vpipe-tee`, `vpipe-join`, `vpipe-reid` and `vpipe-ocr` are planned.

---

## Table of contents

1. [Tools](#tools)
2. [Requirements](#requirements)
3. [Install](#install)
4. [Build from source](#build-from-source)
5. [Run a pipeline](#run-a-pipeline)
6. [Monitoring](#monitoring)
7. [Testing](#testing)
8. [Documentation](#documentation)

---

## Tools

| Command | Role |
| :--- | :--- |
| [`vpipe-source`](./crates/vpipe-cli/README.md#vpipe-source) | Decodes a video, an RTSP stream or a webcam (with ffmpeg) into shared memory |
| [`vpipe-detect`](./python/vpipe/plugins/README.md#vpipe-detect) | Detects objects with an end-to-end ONNX model such as YOLO26, on the GPU |
| [`vpipe-view`](./crates/vpipe-cli/README.md#vpipe-view) | Shows the frames with their detections drawn (`ffplay`), or records them (`--out`) |
| [`vpipe-stats`](./crates/vpipe-cli/README.md#vpipe-stats) | Reports frame rate, latency, dropped frames and busy slots on `stderr` |
| [`vpipe-sink`](./crates/vpipe-cli/README.md#vpipe-sink) | Ends every pipeline: frees each frame's slot and prints its line |

To write your own stage, see [Writing a plugin](./python/vpipe/plugins/README.md#writing-a-plugin).

---

## Requirements

| Software | Version | Needed for | Debian / Ubuntu | macOS |
| :--- | :--- | :--- | :--- | :--- |
| Linux with `/dev/shm`, or macOS | — | Shared memory, see [Linux and macOS](./crates/libvpipe-shm/README.md#linux-and-macos) | — | — |
| C compiler | any | Linking the Rust code | `apt install build-essential` | `xcode-select --install` |
| Rust (`rustc`, `cargo`) | **1.95+** (tested 1.99) | Building the tools and the Python module | [`rustup`](https://rustup.rs/), then `rustup update stable` | same |
| `ffmpeg` and `ffprobe` | tested 6.1 | `vpipe-source`, integration tests | `apt install ffmpeg` | `brew install ffmpeg` |
| [`uv`](https://docs.astral.sh/uv/) | tested 0.10 | Python environment, plugins, dev tools | [installer](https://docs.astral.sh/uv/getting-started/installation/) | `brew install uv` |
| Python | **3.12+** | The `vpipe` package and plugins. The dev environment uses 3.14 (`.python-version`), which `uv` installs | installed by `uv` | same |
| `ffplay` | tested 6.1 | *Optional*: `vpipe-view`'s window. Comes with the `ffmpeg` packages | `apt install ffmpeg` | `brew install ffmpeg` |
| `clang` | any | *Optional*: Tinygrad's CPU device | `apt install clang` | `xcode-select --install` |
| GPU driver | — | *Optional*: Tinygrad on a GPU. NVIDIA needs the driver and CUDA's `nvrtc` library; Metal is built into macOS | NVIDIA driver + CUDA toolkit | built in |

Python packages are pinned in `uv.lock` and Rust crates in `Cargo.lock`: `uv` and `cargo` install them.

---

## Install

```bash
git clone https://github.com/tensorworksio/vpipe.git vpipe && cd vpipe
./install.sh --plugins  # the vpipe-* tools and the official plugins (vpipe-detect, ...) into ~/.local/bin
./install.sh            # the vpipe-* tools only
./install.sh --check    # only report which requirements are installed
```

The script checks the [requirements](#requirements) first, and asks before installing a missing one (`apt-get` on Linux, Homebrew on macOS, `rustup`, `uv`'s installer). On distributions without `apt-get`, it tells you what to install. Then it builds the tools (`cargo build --release --locked`) and copies them into `<prefix>/bin`.

| Option | Effect |
| :--- | :--- |
| `--prefix DIR` | Install into `DIR/bin` instead of `~/.local/bin` (with `sudo`, after asking, when `DIR` isn't writable) |
| `--plugins` | Also install the Python plugins with `uv tool install`, in their own environment. Run it again after a `git pull` to update them |
| `--dev` | Also set up the development environment (`uv sync --dev`, `uv run invoke build`) |
| `-y`, `--yes` | Install missing requirements without asking |
| `--no-deps` | Never install a requirement: stop if one is missing |
| `--check` | Report the requirements and exit: status 0 when nothing required is missing |
| `--uninstall` | Remove the `vpipe-*` tools and the plugins. Requirements stay installed |

---

## Build from source

What `./install.sh --dev` runs, once the requirements are installed:

```bash
uv sync --dev                              # virtual environment + dev tools
uv run invoke build                        # vpipe._core and the release binaries in target/release
export PATH="$PWD/target/release:$PWD/.venv/bin:$PATH"   # vpipe-* tools and plugins, in this shell
```

Rebuild with `uv run invoke build` after changing Rust code. `uv run invoke --list` lists every task.

---

## Run a pipeline

**1. Get a model.** `vpipe-detect` runs end-to-end ONNX models such as YOLO26. Export one with Ultralytics into vpipe's models folder, where `--onnx yolo26n.onnx` finds it from any directory (see [Models](./python/vpipe/plugins/README.md#models)):

```bash
mkdir -p ~/.local/share/vpipe/models && cd ~/.local/share/vpipe/models
uvx --from ultralytics yolo export model=yolo26n.pt format=onnx nms=False
```

**2. Detect objects on a webcam** and watch them in an `ffplay` window:

```bash
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx | vpipe-view | vpipe-sink > /dev/null   # Linux
vpipe-source --device 0           | vpipe-detect --onnx yolo26n.onnx | vpipe-view | vpipe-sink > /dev/null   # macOS
```

`vpipe-detect` compiles the model for about half a minute before the first frame. On macOS, the terminal may ask for camera access the first time. Press Ctrl+C to stop: every stage exits and no arena file is left behind.

**3. Change the input or the output:**

```bash
# A video file, played at its frame rate, or an RTSP camera
vpipe-source --video clip.mp4 --realtime | vpipe-detect --onnx yolo26n.onnx | vpipe-view | vpipe-sink > /dev/null
vpipe-source --rtsp rtsp://cam1/stream   | vpipe-detect --onnx yolo26n.onnx | vpipe-view | vpipe-sink > /dev/null

# Keep only some classes, and save the detections of each frame
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx --classes person,car \
  | vpipe-sink | jq -c '{frame_id, detections}' > events.jsonl

# Record the boxes to a video file instead of showing them
vpipe-source --video clip.mp4 | vpipe-detect --onnx yolo26n.onnx \
  | vpipe-view --out boxes.mp4 --fps 25 -- -c:v libx264 -pix_fmt yuv420p | vpipe-sink > /dev/null
```

Tinygrad picks the GPU; set `DEV=CPU` (or `CUDA`, `METAL`, …) to choose. See [`vpipe-source`](./crates/vpipe-cli/README.md#vpipe-source), [`vpipe-detect`](./python/vpipe/plugins/README.md#vpipe-detect) and [`vpipe-view`](./crates/vpipe-cli/README.md#vpipe-view) for every option, and [Building pipelines](./crates/vpipe-cli/README.md#building-pipelines) for more shapes of pipeline.

> [!WARNING]
> Filters that drop lines (`jq select`, `grep`) go **after** `vpipe-sink`: a line dropped before it never frees its slot.

---

## Monitoring

**Throughput and latency.** Put [`vpipe-stats`](./crates/vpipe-cli/README.md#vpipe-stats) anywhere in the pipe, as many times as you like. It reports every second on `stderr`; two of them around a plugin show whether frames wait in front of it:

```bash
vpipe-source --device /dev/video0 --fps 25 --pool-size 4 \
  | vpipe-stats --name src | vpipe-detect --onnx yolo26n.onnx | vpipe-stats --name det \
  | vpipe-sink > /dev/null
```

```text
vpipe-stats[src]: 10.0 fps | latency p50 0.1 ms, max 0.2 ms | 15 dropped | pool 4/4
vpipe-stats[det]: 10.0 fps | latency p50 348 ms, max 349 ms | 15 dropped | pool 4/4
```

**The arenas.** Each source allocates about `pool_size × W × H × 3` bytes of shared memory when it starts (16 slots of 1080p take 95 MiB). `shm-status` lists the arenas, their busy slots and the processes that map them. An arena that no process maps was left by a source killed with `SIGKILL`: remove it with `rm`.

```bash
uv run invoke shm-status            # once
uv run invoke shm-status --watch    # refresh every second, Ctrl+C to quit
```

```text
/dev/shm: 150.8 MiB used of 7.7 GiB (2%)

ARENA                              SIZE SLOTS BUSY       FRAME  PROCESSES
/vpipe_cam1                    42.2 MiB    16    2     2.6 MiB  92251 vpipe-source, 92253 vpipe-sink, 92258 python3
```

**Shared memory on Linux** (`/dev/shm`, a `tmpfs` in RAM):

```bash
df -h /dev/shm                                   # used / total (50% of RAM by default)
ls -lh /dev/shm/vpipe_*                          # one file per arena
fuser -v /dev/shm/vpipe_cam1                     # processes that map an arena
sudo mount -o remount,size=16G /dev/shm          # raise the limit until the next reboot
```

**On macOS** the arenas are files in `$TMPDIR`:

```bash
ls -lh "$TMPDIR"/vpipe_*                         # one file per arena
lsof "$TMPDIR"/vpipe_cam1                        # processes that map an arena
```

Set `VPIPE_SHM_DIR` to put the arenas somewhere else (a RAM disk on macOS, say: see [Linux and macOS](./crates/libvpipe-shm/README.md#linux-and-macos)). Every stage of a pipeline must see the same value.

---

## Testing

```bash
uv run invoke test          # Rust tests + Python unit tests
uv run invoke integration   # build, then run whole pipelines (needs ffmpeg)
uv run invoke check         # formatting, clippy, mypy, build and every test: run it before each commit
uv run invoke fmt           # format the Python and Rust code
```

The unit tests need no binary. The integration tests (`tests/integration/`) run real pipelines of release binaries and plugins on inputs that ffmpeg generates on the fly, so no test media is needed. Every test checks that no arena file is left behind.

Read [`AGENTS.md`](./AGENTS.md) before changing code: it covers dependencies, formatting, typing, tests and the git workflow.

---

## Documentation

| README | What it covers |
| :--- | :--- |
| [`crates/vpipe-cli`](./crates/vpipe-cli/README.md) | How a pipeline works, the JSONL message format, the rules of a stage, every `vpipe-*` tool, and building pipelines (fan-out, several cameras, backpressure) |
| [`python/vpipe/plugins`](./python/vpipe/plugins/README.md) | The official plugins (`vpipe-detect`), their models, and writing a plugin |
| [`python/vpipe`](./python/vpipe/README.md) | The Python SDK: `VPipePlugin`, its execution loop, options, models and the Tinygrad tensor bridge |
| [`examples/plugin-template`](./examples/plugin-template/README.md) | A plugin as a project of its own, to copy out of this repository |
| [`crates/libvpipe-shm`](./crates/libvpipe-shm/README.md) | The ring buffer in shared memory: memory layout, `ref_count` lifecycle, Linux and macOS |
| [`crates/vpipe-py`](./crates/vpipe-py/README.md) | The Rust → Python binding (`vpipe._core`) |

## License

MIT (see `Cargo.toml`).
