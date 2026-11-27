# VPipe — Zero-Copy Unix Video Pipeline

**VPipe** chains computer-vision stages (detection, tracking, Re-ID, OCR, …) in a plain Unix shell, on Linux or macOS, with the pipe operator `|`:

```bash
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx | vpipe-view | vpipe-sink > /dev/null
```

The frames stay in shared memory, and only one small JSON line per frame goes through the pipe, so any Unix tool (`jq`, `tee`, `pv`, …) can sit in the middle. [How a pipeline works](./crates/vpipe-cli/README.md#how-a-pipeline-works) explains it.

> [!NOTE]
> VPipe is an early prototype.

---

## Table of contents

1. [Tools](#tools)
2. [Requirements](#requirements)
3. [Install](#install)
4. [Build from source](#build-from-source)
5. [Run a pipeline](#run-a-pipeline)
6. [What it can do](#what-it-can-do)
7. [Monitoring](#monitoring)
8. [Testing](#testing)
9. [Documentation](#documentation)

---

## Tools

| Command | Role |
| :--- | :--- |
| [`vpipe-source`](./crates/vpipe-cli/README.md#vpipe-source) | Decodes a webcam, a video file or an RTSP stream (with ffmpeg) into shared memory |
| [`vpipe-detect`](./plugins/vpipe-detect/README.md) | Detects objects with a YOLO model in ONNX, such as YOLO26 or YOLO11, on the GPU |
| [`vpipe-track`](./plugins/vpipe-track/README.md) | Follows each detected object across frames (ByteTrack), with the same `track_id` on every frame, or across calibrated cameras, on the floor (`--calibration`) |
| [`vpipe-ocr`](./plugins/vpipe-ocr/README.md) | Reads the text inside detections, such as license plates, with an ONNX model |
| [`vpipe-classify`](./plugins/vpipe-classify/README.md) | Gives detections a label with an image classifier in ONNX, such as a vehicle's kind |
| [`vpipe-reid`](./plugins/vpipe-reid/README.md) | Gives detections a Re-ID embedding, how they look, with an ONNX model: `vpipe-track --reid` compares them to tell people apart |
| [`vpipe-view`](./crates/vpipe-cli/README.md#vpipe-view) | Shows the frames with their detections drawn (`ffplay`), or records them (`--out`) |
| [`vpipe-tee`](./crates/vpipe-cli/README.md#vpipe-tee) | Splits a pipeline into branches that work on the same frames, each ending with its own `vpipe-sink` |
| [`vpipe-probe`](./crates/vpipe-cli/README.md#vpipe-probe) | Reports frame rate, latency, dropped frames and busy slots on `stderr` |
| [`vpipe-sink`](./crates/vpipe-cli/README.md#vpipe-sink) | Ends every pipeline: frees each frame's slot and prints its line |
| [`vpipe-top`](./crates/vpipe-cli/README.md#vpipe-top) | Shows the running pipelines from outside: their arenas, busy slots, frame rate and processes |

To write your own stage, see [Writing a plugin](./python/vpipe/README.md#writing-a-plugin): a project of its own that installs its command next to these, with no fork of vpipe.

---

## Requirements

| Software | Version | Needed for | Debian / Ubuntu | macOS |
| :--- | :--- | :--- | :--- | :--- |
| Linux with `/dev/shm`, or macOS | — | Shared memory, see [Linux and macOS](./crates/libvpipe-shm/README.md#linux-and-macos) | — | — |
| C compiler | any | Linking the Rust code | `apt install build-essential` | `xcode-select --install` |
| Rust (`rustc`, `cargo`) | **1.95+** (tested 1.99) | Building the tools and the Python module | [`rustup`](https://rustup.rs/), then `rustup update stable` | same |
| `ffmpeg` and `ffprobe` | **6.1+** (tested 6.1) | `vpipe-source`, integration tests | `apt install ffmpeg` | `brew install ffmpeg` |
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
| `--plugins` | Also install the official plugins ([`plugins/`](./plugins/README.md)) with `uv tool install`, each in an environment of its own. Run it again after a `git pull` to update them |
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

**1. Get a model.** `vpipe-detect` runs YOLO models in ONNX: end-to-end ones such as YOLO26, and raw heads such as YOLO11 or most detectors published as ONNX, on which it runs NMS. Export YOLO26 with Ultralytics into vpipe's models folder, where `--onnx yolo26n.onnx` finds it from any directory (see [Models](./plugins/vpipe-detect/README.md#models)):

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
# A video file, played at its frame rate (--loop replays it forever)
vpipe-source --video clip.mp4 --realtime | vpipe-detect --onnx yolo26n.onnx | vpipe-view | vpipe-sink > /dev/null

# Keep only some classes, and save the detections of each frame
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx --classes person,car \
  | vpipe-sink | jq -c '{frame_id, detections}' > events.jsonl

# Publish them to an MQTT broker, one message per frame that has detections (mosquitto_pub
# comes with the mosquitto-clients package; jq --unbuffered sends each line at once)
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx \
  | vpipe-sink | jq -c --unbuffered 'select(.detections | length > 0) | {frame_id, detections}' \
  | mosquitto_pub -h localhost -t vpipe/detections -l

# Record the boxes to a video file instead of showing them
vpipe-source --video clip.mp4 | vpipe-detect --onnx yolo26n.onnx \
  | vpipe-view --out boxes.mp4 -- -c:v libx264 -pix_fmt yuv420p | vpipe-sink > /dev/null

# Record a webcam on one branch while detecting on the other (bash or zsh). The recording
# keeps the capture's timing, even where the source skipped the frames of a still scene
vpipe-source --device /dev/video0 \
  | vpipe-tee >(vpipe-view --out webcam.mp4 -- -c:v libx264 -pix_fmt yuv420p | vpipe-sink > /dev/null) \
  | vpipe-detect --onnx yolo26n.onnx | vpipe-view | vpipe-sink > /dev/null
```

A network camera works the same way with `--rtsp rtsp://HOST/STREAM`. Tinygrad picks the GPU; set `DEV=CPU` (or `CUDA`, `METAL`, …) to choose. See [`vpipe-source`](./crates/vpipe-cli/README.md#vpipe-source), [`vpipe-detect`](./plugins/vpipe-detect/README.md), [`vpipe-view`](./crates/vpipe-cli/README.md#vpipe-view) and [`vpipe-tee`](./crates/vpipe-cli/README.md#vpipe-tee) for every option, and [Building pipelines](./crates/vpipe-cli/README.md#building-pipelines) for more shapes of pipeline.

> [!WARNING]
> Filters that drop lines (`jq select`, `grep`) go **after** `vpipe-sink`: a line dropped before it never frees its slot.

## What it can do

Each capability is a stage, or a few, in the same chain. The commands below show the chain; each links to an example that runs it on real data, with its models, its settings and what it prints.

### Detect objects

Any YOLO model in ONNX, on the GPU, with the classes you keep (see [Run a pipeline](#run-a-pipeline)):

```bash
vpipe-source --video street.mp4 | vpipe-detect --onnx yolo26n.onnx --classes person,car \
  | vpipe-sink | jq -c '[.detections[] | {class, score, bbox}]'
```

### Track objects across frames

`vpipe-track` gives the detections of one object the same `track_id` on every frame (ByteTrack). After `vpipe-sink`, a script or `jq` turns the tracks into events: a vehicle crossed a line, entered a zone.

```bash
vpipe-source --video traffic.mp4 | vpipe-detect --onnx yolo26n.onnx --conf 0.1 --classes car,truck,bus \
  | vpipe-track | vpipe-view | vpipe-sink | jq -c '[.detections[] | {class, track_id}]'
```

Example: [`examples/car-counting`](./examples/car-counting/README.md) counts the vehicles that cross a line, with `vpipe-view --draw` showing the line, and `events.py` and `jq` after the sink.

### Read text (OCR)

`vpipe-ocr` reads the text inside detections, such as license plates, in a batch of crops per frame. `vpipe-track --attach` gives each plate the track of its vehicle, so a plate read on any frame belongs to its vehicle.

```bash
vpipe-source --video traffic.mp4 \
  | vpipe-detect --onnx yolo26n.onnx --conf 0.1 --classes car,truck,bus \
  | vpipe-detect --onnx alpr_26n.onnx --conf 0.1 \
  | vpipe-track --attach License_Plate:car,truck,bus \
  | vpipe-ocr --onnx cct_s_v2_global.onnx --classes License_Plate \
      --alphabet 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_ --pad _ \
  | vpipe-sink | jq -c '[.detections[] | select(.attributes.text) | {parent_track_id, text: .attributes.text}]'
```

Example: [`examples/alpr`](./examples/alpr/README.md) downloads the plate detector and the OCR model, and prints each vehicle with its plate.

### Classify

`vpipe-classify` gives detections a label with an image classifier (`--on car`: a vehicle's kind), or a fixed region of the frame (`--roi`: a traffic light's state).

```bash
vpipe-source --video crossing.mp4 \
  | vpipe-classify --onnx traffic_light_classifier_mobilenetv2_batch_1.onnx --labels lamp_labels.txt \
      --mean 123.675,116.28,103.53 --std 58.395,57.12,57.375 \
      --roi "0.91,0.03,0.97,0.30:traffic light" --attribute state \
  | vpipe-sink | jq -c '[.detections[] | {class, state: .attributes.state}]'
```

Example: [`examples/red-light`](./examples/red-light/README.md) reports each vehicle that crosses the stop line on red, with the light's state and the vehicle's plate.

### Several cameras, one pipeline

Several sources feed one pipeline, each in its own arena. `vpipe-detect` runs a frame of each camera at once, in one batch, with a model exported with a variable batch (`dynamic=True`). With a calibration of the cameras (NVIDIA's format), `vpipe-track` places each box on the floor, in meters, and tracks the objects there: one `track_id` per object, the same in every camera, kept where no camera sees it. Each arena is named after its camera in the calibration.

```bash
(
  vpipe-source --video cam0.mp4 --shm /Camera_0000 &
  vpipe-source --video cam1.mp4 --shm /Camera_0001 &
  exec vpipe-source --video cam2.mp4 --shm /Camera_0002
) | vpipe-detect --onnx yolo26n_dynamic.onnx --classes person \
  | vpipe-track --calibration calibration.json --height person=1.8 \
  | vpipe-sink | jq -c '[.memory.shm_name, [.detections[] | {track_id, world}]]'
```

Without `--calibration`, `vpipe-track` tracks each camera on its own. Example: [`examples/forklift-tracking`](./examples/forklift-tracking/README.md) tracks a forklift and a person across the three cameras of a public synthetic warehouse, through a loading bay that no camera sees into, and draws the cameras beside the warehouse's map.

`vpipe-reid` gives each person's box a Re-ID embedding, how they look, and `vpipe-track --reid` compares them: two people who cross or walk side by side keep their own ids, and a person whose track ended gets their id back. Example: [`examples/people-tracking`](./examples/people-tracking/README.md) tracks 24 people across four cameras of another synthetic warehouse, where Re-ID cuts the id switches by almost two thirds.

---

## Monitoring

**The running pipelines.** `vpipe-top` shows every arena from outside the pipelines, refreshed every second until Ctrl+C: one block per source, with its busy slots, frame rate, and one line per process that maps it. An arena that no process maps was left by a source killed with `SIGKILL`: it shows the `rm` command that removes it.

```bash
vpipe-top            # live, Ctrl+C to quit
vpipe-top --once     # print once (also when the output isn't a terminal)
```

```text
vpipe-top  /dev/shm  74.7 MiB of 7.8 GiB used  ░░░░░░░░░░░░░░░░░░░░  1%

/vpipe_cam1  1280×720 · 16 slots · 42.2 MiB · 25.0 fps · newest frame #116, 16 ms old
  slots  ░░░░░█░░░░░░░░░░  1/16 busy
    69973  vpipe-source --device /dev/video0 --shm /vpipe_cam1 --pool-size 16
    69974  vpipe-detect --onnx yolo26n.onnx
    69977  vpipe-sink

/vpipe_clip  640×480 · 8 slots · 7.0 MiB · 30.0 fps · newest frame #150, 20 ms old
  slots  ░░░█░░░░  1/8 busy
    69975  vpipe-source --video clip.mp4 --realtime --loop --shm /vpipe_clip --pool-size 8
    69978  vpipe-sink
```

**Throughput and latency at one point of a pipeline.** Put [`vpipe-probe`](./crates/vpipe-cli/README.md#vpipe-probe) anywhere in the pipe, as many times as you like. It reports every second on `stderr`, one color per `--name`. Two of them around a plugin show whether frames wait in front of it:

```bash
vpipe-source --device /dev/video0 --fps 25 --pool-size 4 \
  | vpipe-probe --name src | vpipe-detect --onnx yolo26n.onnx | vpipe-probe --name det \
  | vpipe-sink > /dev/null
```

```text
vpipe-probe[src]: 10.0 fps | latency p50 0.1 ms, max 0.2 ms | 15 dropped | pool 4/4
vpipe-probe[det]: 10.0 fps | latency p50 348 ms, max 349 ms | 15 dropped | pool 4/4
```

**Shared memory.** Each source allocates about `pool_size × W × H × 3` bytes when it starts (16 slots of 1080p take 95 MiB). On Linux, `/dev/shm` is a `tmpfs` in RAM, limited to half the RAM by default:

```bash
df -h /dev/shm                                   # used / total
sudo mount -o remount,size=16G /dev/shm          # raise the limit until the next reboot
```

On macOS the arenas are files in `$TMPDIR`. Set `VPIPE_SHM_DIR` to put them somewhere else (a RAM disk on macOS, say: see [Linux and macOS](./crates/libvpipe-shm/README.md#linux-and-macos)). Every stage of a pipeline must see the same value.

---

## Testing

```bash
uv run invoke test          # Rust tests + Python unit tests
uv run invoke integration   # build, then run whole pipelines (needs ffmpeg)
uv run invoke check         # formatting, clippy, mypy, build and every test: run it before each commit
uv run invoke fmt           # format the Python and Rust code
```

The unit tests (`tests/unit/`) need no binary. The integration tests (directly in `tests/`, one file per stage) run real pipelines of release binaries and plugins on inputs that ffmpeg generates on the fly, so no test media is needed. Every test checks that no arena file is left behind, and a pipeline still running after 60 s is killed, which fails its test instead of blocking the run.

Read [`AGENTS.md`](./AGENTS.md) before changing code: it covers dependencies, formatting, typing, tests and the git workflow.

---

## Documentation

| README | What it covers |
| :--- | :--- |
| [`crates/vpipe-cli`](./crates/vpipe-cli/README.md) | How a pipeline works, the JSONL message format, the rules of a stage, every `vpipe-*` tool, and building pipelines (fan-out, several cameras, backpressure) |
| [`python/vpipe`](./python/vpipe/README.md) | The Python SDK: [writing a plugin](./python/vpipe/README.md#writing-a-plugin) as a project of its own, `VPipePlugin`'s execution loop, options, models and the Tinygrad tensor bridge |
| [`plugins`](./plugins/README.md) | The official plugins (`vpipe-detect`, `vpipe-track`, `vpipe-ocr`, `vpipe-classify`, `vpipe-reid`), each a project like a plugin of yours, and their models |
| [`examples/alpr`](./examples/alpr/README.md) | Reading license plates with downloaded models: the pipeline, how its stages are set, one plate per vehicle, and a watchlist |
| [`examples/car-counting`](./examples/car-counting/README.md) | Counting the vehicles that cross a line: the places file, the event lines that `events.py` writes after `vpipe-sink`, and `jq` recipes |
| [`examples/red-light`](./examples/red-light/README.md) | Reporting the vehicles that cross a stop line on red: a traffic light read from a fixed region, its state in each event, each vehicle's plate, and `jq` recipes |
| [`examples/forklift-tracking`](./examples/forklift-tracking/README.md) | Tracking forklifts and people across three overlapping cameras, on the floor: a calibration, one id per object in every camera, blind zones, and a video of the cameras beside the map |
| [`examples/people-tracking`](./examples/people-tracking/README.md) | Tracking 24 people across four overlapping cameras, on the floor and by how they look (`vpipe-reid`, `vpipe-track --reid`), measured against the scene's ground truth |
| [`crates/libvpipe-shm`](./crates/libvpipe-shm/README.md) | The ring buffer in shared memory: memory layout, `ref_count` lifecycle, Linux and macOS |
| [`crates/vpipe-py`](./crates/vpipe-py/README.md) | The Rust → Python binding (`vpipe._core`) |

## License

MIT (see `Cargo.toml`).
