# VPipe — Computer vision with Unix pipes

![The avenue toward La Grande Arche: each vehicle boxed with its track id, crossing the yellow counting line](./examples/car-counting/demo.gif)

*The [car counting example](./examples/car-counting/README.md): four stages detect and follow the vehicles, then a small script counts the ones that cross the line.*

**VPipe** runs computer vision on video in a plain Unix shell, on Linux or macOS. Each step is a small command, a *stage*: one reads a camera or a video file, others detect objects, follow them from frame to frame, read text or classify them, and `vpipe-sink` ends the pipeline. You chain the stages you need with `|`, as you would chain `grep` and `sort`:

```bash
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx | vpipe-view | vpipe-sink > /dev/null
```

This one reads a webcam, detects the objects of each frame with a YOLO model, and shows them in a window. Models are standard ONNX files, run by [Tinygrad](https://github.com/tinygrad/tinygrad) on your GPU (CUDA, Metal, AMD, OpenCL) or your CPU.

> [!NOTE]
> VPipe is an early prototype.

1. [How it works in one minute](#how-it-works-in-one-minute)
2. [Install](#install)
3. [Quick start](#quick-start)
4. [Tools](#tools)
5. [Examples](#examples)
6. [Write your own plugin](#write-your-own-plugin)
7. [Run the tests](#run-the-tests)
8. [Documentation](#documentation)

---

## How it works in one minute

```mermaid
flowchart LR
    SRC["vpipe-source<br/>decodes the video"] -->|"one JSON line per frame"| DET["vpipe-detect<br/>adds detections"]
    DET -->|"the line, with detections"| VIEW["vpipe-view<br/>draws them"]
    VIEW -->|"the same line"| SINK["vpipe-sink<br/>frees the frame"]
    SRC ==>|"writes each frame once"| SHM[("shared memory:<br/>a ring of frame slots")]
    SHM -.->|"read in place"| DET
    SHM -.->|"read in place"| VIEW
    SINK ==>|"frees its slot"| SHM
```

- **The pixels stay in shared memory.** `vpipe-source` writes each frame once, into a *slot* of a ring buffer in shared memory, its *arena*. The stages read the frame there: no stage copies it to the next.
- **The pipe carries one JSON line per frame.** The line says where its frame is (the arena and the slot), and each stage adds its results to it: `detections`, then a `track_id`, the text of a plate, …
- **Any Unix tool can read the stream.** It's text, so `jq`, `tee` or `mosquitto_pub` work on it like on any other.
- **`vpipe-sink` ends every pipeline.** It frees the slot of each frame, so the source can reuse it, and prints the line.

[How a pipeline works](./crates/vpipe-cli/README.md#how-a-pipeline-works) tells the whole story, with the format of the lines, and [Words used here](./crates/vpipe-cli/README.md#words-used-here) defines each term.

---

## Install

`install.sh` builds the tools and installs them into `~/.local/bin`. It checks the requirements first, and asks before installing one that's missing (with `apt-get` on Linux, Homebrew on macOS, `rustup` or `uv`'s installer):

```bash
git clone https://github.com/tensorworksio/vpipe.git vpipe && cd vpipe
./install.sh --plugins   # the vpipe-* tools and the official plugins (vpipe-detect, ...)
./install.sh --check     # only report which requirements are installed
```

It tells you when `~/.local/bin` isn't on your `PATH`, and how to add it.

| Requirement | Version | Debian / Ubuntu | macOS |
| :--- | :--- | :--- | :--- |
| Linux with `/dev/shm`, or macOS | — | — | — |
| C compiler | any | `apt install build-essential` | `xcode-select --install` |
| Rust (`rustc`, `cargo`) | **1.95+** (tested 1.99) | [`rustup`](https://rustup.rs/), then `rustup update stable` | same |
| `ffmpeg` and `ffprobe` | **6.1+** (tested 6.1) | `apt install ffmpeg` | `brew install ffmpeg` |
| [`uv`](https://docs.astral.sh/uv/) | tested 0.10 | [installer](https://docs.astral.sh/uv/getting-started/installation/) | `brew install uv` |
| Python | **3.12+** | installed by `uv` | same |

| Optional | Needed for | Debian / Ubuntu | macOS |
| :--- | :--- | :--- | :--- |
| `ffplay` (tested 6.1) | `vpipe-view`'s window | comes with `ffmpeg` | comes with `ffmpeg` |
| GPU driver | Tinygrad on a GPU. NVIDIA needs the driver and CUDA's `nvrtc` library | NVIDIA driver + CUDA toolkit | Metal is built in |
| `clang` | Tinygrad on the CPU (`DEV=CPU`) | `apt install clang` | `xcode-select --install` |

Python packages are pinned in `uv.lock` and Rust crates in `Cargo.lock`: `uv` and `cargo` install them. See [Linux and macOS](./crates/libvpipe-shm/README.md#linux-and-macos) for where each system keeps the shared memory.

| `install.sh` option | Effect |
| :--- | :--- |
| `--prefix DIR` | Install into `DIR/bin` instead of `~/.local/bin` (with `sudo`, after asking, when `DIR` isn't writable) |
| `--plugins` | Also install the official plugins ([`plugins/`](./plugins/README.md)) with `uv tool install`, each in an environment of its own. Run it again after a `git pull` to update them |
| `--dev` | Also set up the development environment (see [Run the tests](#run-the-tests)) |
| `-y`, `--yes` | Install missing requirements without asking |
| `--no-deps` | Never install a requirement: stop if one is missing |
| `--check` | Report the requirements and exit: status 0 when nothing required is missing |
| `--uninstall` | Remove the `vpipe-*` tools and the plugins. Requirements stay installed |

---

## Quick start

### 1. Check the tools, with no model

```bash
vpipe-source --lavfi testsrc2=size=640x480:rate=30 --realtime --frames 300 | vpipe-view | vpipe-sink > /dev/null
```

A window plays ffmpeg's test pattern for 10 seconds. `--lavfi` makes the frames with an ffmpeg filter, so no video file is needed. Each frame goes from `vpipe-source`, through shared memory, to `vpipe-view`'s window, and `vpipe-sink` frees it. When the pattern ends, every stage exits, and nothing is left in shared memory.

The window needs `ffplay` and a display. Without them, record a file instead: `vpipe-view --out test.mp4 -- -c:v libx264 -pix_fmt yuv420p`.

### 2. Look at the stream

Without `vpipe-view`, you see what goes through the pipe: one JSON line per frame.

```bash
vpipe-source --lavfi testsrc2=size=640x480:rate=30 --frames 3 | vpipe-sink
```

```json
{"vpipe_version":"1.1","frame_id":0,"timestamp_ns":1795854795109884305,"pts_ns":0,"leaky":"no","memory":{"type":"posix_shm","shm_name":"/vpipe_src_40063","num_slots":16,"slot_id":0,"shape":[480,640,3],"dtype":"uint8","layout":"HWC","color":"RGB"}}
{"vpipe_version":"1.1","frame_id":1,"timestamp_ns":1795854795111092067,"pts_ns":33333333,"leaky":"no","memory":{"type":"posix_shm","shm_name":"/vpipe_src_40063","num_slots":16,"slot_id":1,"shape":[480,640,3],"dtype":"uint8","layout":"HWC","color":"RGB"}}
{"vpipe_version":"1.1","frame_id":2,"timestamp_ns":1795854795112383935,"pts_ns":66666666,"leaky":"no","memory":{"type":"posix_shm","shm_name":"/vpipe_src_40063","num_slots":16,"slot_id":2,"shape":[480,640,3],"dtype":"uint8","layout":"HWC","color":"RGB"}}
```

| Field | What it says |
| :--- | :--- |
| `memory.shm_name`, `memory.slot_id` | Where the pixels are: the arena `/vpipe_src_40063`, named after the source's process id, and the slot |
| `memory.shape` | The frame's size: 480 rows of 640 pixels, with 3 colors each (RGB) |
| `frame_id`, `pts_ns` | The frame's number, and its time in the video, in nanoseconds: these frames are 1/30 s apart |
| `timestamp_ns` | When the source read the frame, to measure how long it takes to get through the pipeline |
| `leaky` | Which frames give way when the pipeline is slower than the input: `no` for files and test patterns, which wait |

The stages that follow add their fields to this line, and pass on every field, even those they don't know. The logs (`vpipe-source: 640x480 frames into /vpipe_src_40063 (16 slots, 14.1 MiB)`) go to `stderr`, so the pipe only carries the lines.

### 3. Watch it run

Two tools watch a pipeline without changing it. `vpipe-probe` goes anywhere in the pipe, and prints on `stderr`, every second, how fast the lines go past that point:

```bash
vpipe-source --lavfi testsrc2=size=640x480:rate=30 --realtime --frames 300 \
  | vpipe-probe --name src | vpipe-sink > /dev/null
```

```text
vpipe-probe[src]: 30.0 fps | latency p50 0.0 ms, max 0.1 ms | 0 dropped | pool 1/16
vpipe-probe[src]: 30.0 fps | latency p50 0.0 ms, max 0.1 ms | 0 dropped | pool 1/16
…
vpipe-probe[src]: 300 line(s) in 9.5 s (31.6 fps), 0 dropped, latency mean 0.0 ms, max 0.1 ms
```

| Field | What it says |
| :--- | :--- |
| `fps` | Lines per second at this point of the pipe |
| `latency` | How old the frames are when they get here, since the source read them (median and max) |
| `dropped` | Frames that never got here: skipped by the source or a stage when the pipeline falls behind a camera, or dropped by a plugin on purpose |
| `pool` | Busy slots of the arena, out of its size. When they are all busy, the source has to wait or drop frames |

`vpipe-top` shows every pipeline of the machine at once, from another terminal, while they run:

```bash
vpipe-top            # refreshes every second; vpipe-top --once prints it once
```

```text
vpipe-top  /dev/shm  14.1 MiB of 7.8 GiB used  ░░░░░░░░░░░░░░░░░░░░  0%

/vpipe_src_74883  640×480 · 16 slots · 14.1 MiB · newest frame #127, 17 ms old
  slots  █░░░░░░░░░░░░░░░  1/16 busy
    74883  vpipe-source --lavfi testsrc2=size=640x480:rate=30 --realtime --frames 300
    74884  vpipe-probe --name src
    74885  vpipe-sink
```

It lists each arena, its busy slots, and the processes that map it. A probe on each side of a slow stage, such as the detector of the next step, shows whether frames wait in front of it: see [Monitoring a pipeline](./crates/vpipe-cli/README.md#monitoring-a-pipeline).

### 4. Detect objects

`vpipe-detect` runs YOLO models in ONNX. Export YOLO26n, trained on the 80 classes of COCO (person, car, dog, …), with Ultralytics, into vpipe's models folder, where `--onnx yolo26n.onnx` finds it from any directory. The export downloads PyTorch once; vpipe itself never needs it.

```bash
mkdir -p ~/.local/share/vpipe/models && cd ~/.local/share/vpipe/models
uvx --from ultralytics yolo export model=yolo26n.pt format=onnx nms=False
```

[Models](./plugins/vpipe-detect/README.md#models) lists the other models that `vpipe-detect` runs. Then detect objects on a webcam, in a video file, or on a network camera:

```bash
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx | vpipe-view | vpipe-sink > /dev/null   # --device 0 on macOS
vpipe-source --video clip.mp4 --realtime | vpipe-detect --onnx yolo26n.onnx | vpipe-view | vpipe-sink > /dev/null
vpipe-source --rtsp rtsp://HOST/STREAM | vpipe-detect --onnx yolo26n.onnx | vpipe-view | vpipe-sink > /dev/null
```

`vpipe-detect` compiles the model for about half a minute before the first frame. On macOS, the terminal may ask for access to the camera the first time. `--realtime` plays the file at its frame rate, like a camera; without it, the frames go as fast as the stages take them. `--rtsp` takes your camera's stream address, and pulls it over TCP. Press Ctrl+C to stop: every stage exits, and nothing is left in shared memory.

Each line now has `detections`. Keep the classes you want, and print them with `jq`:

```bash
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx --classes person \
  | vpipe-sink | jq -c '[.detections[] | .class]'      # --device 0 on macOS
```

With you in front of the camera, each frame prints:

```json
["person"]
```

Each detection holds a class, a score between 0 and 1, and a box, `[x1, y1, x2, y2]`, in the pixels of the frame. A car in a street video:

```json
{"id":"det_0","class":"car","score":0.8997,"bbox":[1167.0,719.2,1412.3,905.3]}
```

### 5. Use the results

`vpipe-sink` prints every line, so what comes after it is ordinary shell:

```bash
# Save the detections of each frame
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx --classes person,car \
  | vpipe-sink | jq -c '{frame_id, detections}' > detections.jsonl

# Publish them to an MQTT broker, one message per frame that has some (mosquitto_pub
# comes with the mosquitto-clients package; jq --unbuffered sends each line at once)
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx \
  | vpipe-sink | jq -c --unbuffered 'select(.detections | length > 0) | {frame_id, detections}' \
  | mosquitto_pub -h localhost -t vpipe/detections -l

# Record the boxes to a video file instead of showing them
vpipe-source --video clip.mp4 | vpipe-detect --onnx yolo26n.onnx \
  | vpipe-view --out boxes.mp4 -- -c:v libx264 -pix_fmt yuv420p | vpipe-sink > /dev/null
```

> [!WARNING]
> Filters that drop lines (`jq select`, `grep`) go **after** `vpipe-sink`. A line dropped before it never frees its slot, and the source runs out of slots.

Tinygrad picks the GPU: set `DEV=CPU` (or `CUDA`, `METAL`, …) to choose. To go further, add [`vpipe-track`](./plugins/vpipe-track/README.md) to follow each object from frame to frame, try one of the [examples](#examples), or see [Building pipelines](./crates/vpipe-cli/README.md#building-pipelines) for branches and several cameras.

---

## Tools

| Role | Command | What it does |
| :--- | :--- | :--- |
| **Start** | [`vpipe-source`](./crates/vpipe-cli/README.md#vpipe-source) | Decodes a webcam, a video file or an RTSP stream (with ffmpeg) into shared memory |
| **Add results** | [`vpipe-detect`](./plugins/vpipe-detect/README.md) | Detects objects with a YOLO model in ONNX, such as YOLO26 or YOLO11 |
| | [`vpipe-track`](./plugins/vpipe-track/README.md) | Gives each object the same `track_id` on every frame (ByteTrack), or in every camera, on the floor, with a calibration |
| | [`vpipe-ocr`](./plugins/vpipe-ocr/README.md) | Reads the text inside detections, such as license plates |
| | [`vpipe-classify`](./plugins/vpipe-classify/README.md) | Gives detections, or fixed regions of the frame, a label from an image classifier |
| | [`vpipe-reid`](./plugins/vpipe-reid/README.md) | Describes how each detection looks (a Re-ID embedding), which `vpipe-track --reid` compares to tell people apart |
| **Watch and branch** | [`vpipe-view`](./crates/vpipe-cli/README.md#vpipe-view) | Shows the frames with their detections drawn (`ffplay`), or records them (`--out`) |
| | [`vpipe-probe`](./crates/vpipe-cli/README.md#vpipe-probe) | Reports the frame rate, latency, dropped frames and busy slots at its place in the pipe, on `stderr` |
| | [`vpipe-tap`](./crates/vpipe-cli/README.md#vpipe-tap) | Sends the frames, with their results, to the programs that ask for them on a socket |
| | [`vpipe-tee`](./crates/vpipe-cli/README.md#vpipe-tee) | Splits a pipeline into branches that work on the same frames, each ending with its own `vpipe-sink` |
| **End** | [`vpipe-sink`](./crates/vpipe-cli/README.md#vpipe-sink) | Ends every pipeline: frees the slot of each frame and prints its line |
| **Outside** | [`vpipe-top`](./crates/vpipe-cli/README.md#vpipe-top) | Shows the running pipelines from another terminal: their arenas, busy slots, frame rates and processes |

The binaries in Rust ([`crates/vpipe-cli`](./crates/vpipe-cli/README.md)) do the plumbing, and the plugins in Python ([`plugins/`](./plugins/README.md)) run the models. [Monitoring a pipeline](./crates/vpipe-cli/README.md#monitoring-a-pipeline) shows how to watch one at work.

---

## Examples

Each example runs one use case on a public video, with a script that downloads what it needs. They go from the simplest to the most involved: [`examples/`](./examples/README.md) says what each one shows, downloads and needs.

| Example | What it does | Stages |
| :--- | :--- | :--- |
| [Car counting](./examples/car-counting/README.md) | Counts the vehicles that cross a line, in each direction | `vpipe-detect`, `vpipe-track`, `vpipe-view --draw`, then a script and `jq` after the sink |
| [ALPR](./examples/alpr/README.md) | Reads the license plate of each vehicle | `vpipe-detect` twice (vehicles, then plates), `vpipe-track --attach`, `vpipe-ocr` |
| [Red light](./examples/red-light/README.md) | Reports the vehicles that cross a stop line on red, with their plate | ALPR's stages, plus `vpipe-classify --roi` for the light, then a script and `jq` after the sink |
| [Forklift tracking](./examples/forklift-tracking/README.md) | Gives each forklift and person one id across three warehouse cameras | Three sources, `vpipe-detect` twice, in batches, `vpipe-track --calibration` |
| [People tracking](./examples/people-tracking/README.md) | Gives each of 24 people one id across four cameras, by place and by look | Four sources, `vpipe-detect`, `vpipe-reid`, `vpipe-track --calibration --reid` |

---

## Write your own plugin

A plugin is a Python class with one method. It gets each frame as a read-only NumPy array, with its JSON line, and returns the line with its results added:

```python
class BrightnessPlugin(VPipePlugin):
    def process_frame(self, frame: Frame, meta: Meta) -> Meta:
        meta["brightness"] = float(frame.mean())
        return meta
```

The SDK does the rest: it reads the pipe, maps the shared memory, frees the frames you drop, and stops with the pipeline. Your plugin is a project of its own, whose command installs next to the `vpipe-*` tools, with no fork of vpipe: [Write your first plugin](./plugins/README.md#write-your-first-plugin) builds one step by step.

---

## Run the tests

Set up the development environment once. `./install.sh --dev` runs the first two commands, after checking the requirements:

```bash
uv sync --dev                                            # virtual environment + dev tools
uv run invoke build                                      # vpipe._core and the release binaries in target/release
export PATH="$PWD/target/release:$PWD/.venv/bin:$PATH"   # this checkout's tools and plugins, in this shell
```

Then run the tests:

```bash
uv run invoke test          # Rust tests + Python unit tests
uv run invoke integration   # build, then run whole pipelines (needs ffmpeg)
uv run invoke check         # formatting, lint, types, build and every test: run it before each commit
uv run invoke fmt           # format the Python and Rust code
uv run pre-commit install   # once: format before each commit; build, ty and unit tests before each push
```

The unit tests (`tests/unit/`, and the `tests/` of each plugin) need no binary. The integration tests, directly in `tests/` with one file per stage, run real pipelines of release binaries and plugins on inputs that ffmpeg makes on the fly, so no test media is needed. Every test checks that no arena file is left behind, and a pipeline still running after 60 s is killed, which fails its test instead of blocking the run. Rebuild with `uv run invoke build` after changing Rust code, and `uv run invoke --list` lists every task.

Read [`AGENTS.md`](./AGENTS.md) before changing code: it covers dependencies, formatting, typing, tests and the git workflow.

---

## Documentation

| README | Read it to |
| :--- | :--- |
| [`crates/vpipe-cli`](./crates/vpipe-cli/README.md) | Understand how a pipeline works, the format of its lines and the rules of a stage, look up every `vpipe-*` tool, build pipelines of several branches or cameras, and monitor them |
| [`plugins`](./plugins/README.md) | Use the official plugins (`vpipe-detect`, `vpipe-track`, `vpipe-ocr`, `vpipe-classify`, `vpipe-reid`), and write your own, step by step |
| [`python/vpipe`](./python/vpipe/README.md) | Look up the plugin SDK: `VPipePlugin` and its methods, options, models, the Tinygrad tensor bridge, and how a plugin runs |
| [`crates/libvpipe-shm`](./crates/libvpipe-shm/README.md) | See how the ring buffer in shared memory works: its layout, the `ref_count` of a slot, Linux and macOS |
| [`crates/vpipe-py`](./crates/vpipe-py/README.md) | See the Rust → Python binding (`vpipe._core`) |
| [`interface`](./interface/README.md) | Drive vpipe from a program: what `--describe` prints for every tool and plugin, its golden files, and everything else a program may rely on |

The [examples](./examples/README.md) each have their own README, and an index.

## License

MIT, © 2026 TensorWorks: see [`LICENSE`](./LICENSE). The models and videos that the examples download keep their own licenses, listed in each example's README.
