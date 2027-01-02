# `vpipe-cli` — Unix Orchestration Tools

This crate holds the native binaries that do the **plumbing** of a pipeline: they bring frames into shared memory, route JSONL lines between parallel branches, and give slots back to the pool. They run no inference, start in milliseconds, and only touch shared memory through [`libvpipe-shm`](../libvpipe-shm/README.md).

This README defines the [words used here](#words-used-here), and explains [how a pipeline works](#how-a-pipeline-works), the [message format](#the-message-format-jsonl) every stage reads and writes, the [rules](#rules-every-stage-must-follow) every stage follows, how to [build pipelines](#building-pipelines) of several branches or cameras, how to [monitor](#monitoring-a-pipeline) them, and how a [program](#driving-vpipe-from-a-program) asks a tool what it is.

| Binary | Status | Role | `ref_count` effect |
| :--- | :--- | :--- | :--- |
| [`vpipe-sink`](#vpipe-sink) | ✅ Available | End of the pipeline: releases the slot, passes the line through | −1 |
| [`vpipe-source`](#vpipe-source) | ✅ Available | Decodes a webcam, a video file or an RTSP stream into the ring buffer | 0 → 1 |
| [`vpipe-probe`](#vpipe-probe) | ✅ Available | Passes lines through and reports frame rate, latency, drops and pool occupancy | none |
| [`vpipe-view`](#vpipe-view) | ✅ Available | Passes lines through and shows their frames with the detections drawn (ffplay), or records them (ffmpeg) | none |
| [`vpipe-tap`](#vpipe-tap) | ✅ Available | Passes lines through and sends their frames to the programs that ask for them, on a Unix socket | none |
| [`vpipe-top`](#vpipe-top) | ✅ Available | Shows every arena from outside the pipelines: busy slots, frame rate, processes | none |
| [`vpipe-tee`](#vpipe-tee) | ✅ Available | Copies each line to `stdout` and to each FILE given: one branch each, ending with its own sink | +1 per FILE |

## Words used here

| Word | Meaning |
| :--- | :--- |
| **Stage** | A process of a pipeline: it reads JSON lines on `stdin` and writes them on `stdout`. A `vpipe-*` binary, a [plugin](../../plugins/README.md), or any tool that keeps the lines whole |
| **Line** | One JSON object on one line of a pipe, for one frame: where its pixels are (`memory`) and what the stages found in it (`detections`). See [The message format](#the-message-format-jsonl) |
| **Arena** | A file in shared memory that one source creates and names (`--shm /vpipe_cam`): a header, then a ring of slots. It lives in `/dev/shm` on Linux, `$TMPDIR` on macOS |
| **Slot** | One frame's place in an arena: a 64-byte header, then the raw pixels. It is used again once its frame is released |
| **`ref_count`** | The number of references to a slot still in the pipeline, an atomic counter in its header. The source sets it to 1, `vpipe-tee` adds one per branch, each sink takes one away: at 0, the slot is free |
| **Source** | `vpipe-source`: it decodes a video, a webcam or a stream into its arena, and writes one line per frame |
| **Sink** | `vpipe-sink`, at the end of each branch: it releases the line's slot and writes the line on. After it, the frame is gone, but every field of its line is kept |
| **Frame lifecycle** | From the source to the sink, while the slot holds the frame: where stages work. What reads the lines after the sink (`jq`, a script) is not a stage |
| **Leaky** | What gives way when the pipeline is slower than its input (`vpipe-source --leaky`): `no` waits, `upstream` drops the new frames, `downstream` lets the stages skip the older ones. See *Backpressure* in [`vpipe-source`](#vpipe-source) |
| **Stale line** | A line whose slot was released and refilled with another frame, after a stage released it too early or when saved lines are replayed: its `frame_id` isn't the one in the slot header. It holds no reference, so no stage reads, releases or retains its slot. See [stale lines](../libvpipe-shm/README.md#stale-lines) |

---

## How a pipeline works

A pipeline has two planes:

| Plane | Carried by | Content | Size per frame |
| :--- | :--- | :--- | :--- |
| **Control plane** | Unix pipe (`stdin` → `stdout`) | One JSON object per line (JSONL): frame id, location in shared memory, accumulated detections | ~300 B |
| **Data plane** | Shared memory (a file in `/dev/shm` on Linux, `$TMPDIR` on macOS), managed by [`libvpipe-shm`](../libvpipe-shm/README.md) | Raw RGB pixels in a fixed-size ring buffer of slots | H × W × C bytes |

```mermaid
flowchart LR
    subgraph CP ["Control plane: Unix pipe, JSONL on stdin/stdout"]
        direction LR
        SRC["vpipe-source<br/>(Rust)"] -->|"JSONL ~300 B"| DET["vpipe-detect<br/>(Tinygrad ONNX)"]
        DET -->|"JSONL"| VIEW["vpipe-view<br/>(Rust)"]
        VIEW -->|"JSONL"| SINK["vpipe-sink<br/>(Rust)"]
    end

    subgraph DP ["Data plane: shared memory, zero copy"]
        SHM[("Ring buffer in shared memory<br/>slot 0, slot 1, ..., slot N-1<br/>64 B header (atomic ref_count) + RGB pixels")]
    end

    SRC ==>|"1. writes frame<br/>ref_count = 1"| SHM
    SHM -.->|"2. mmap read"| DET
    SHM -.->|"3. copy to draw"| VIEW
    SINK ==>|"4. releases slot<br/>ref_count = 0"| SHM
```

The lifecycle of one frame:

1. **`vpipe-source`** claims a free slot in the ring buffer (`ref_count` 0 → 1), writes the frame into it, and prints one JSON line describing where the frame lives.
2. **Plugins** read the line, `mmap` the arena once (on the first frame), and get a NumPy/Tinygrad view on the pixels with **no copy and no system call**. They add their results to the JSON and print it again. Pass-through tools such as `vpipe-view` and `vpipe-probe` read the slot without changing the line.
3. **`vpipe-sink`** decrements `ref_count`. When it reaches 0 the slot is free again, and the source can reuse it.

Since slots are never freed and re-allocated, the kernel does no per-frame work (no new inodes, no new page tables). Because the pipe carries plain text, any Unix tool (`jq`, `grep`, `tee`, `pv`, `awk`) can sit in the middle of a 4K video pipeline.

---

## The message format (JSONL)

One line = one frame = one JSON object, ending with `\n`.

```json
{
  "vpipe_version": "1.1",
  "frame_id": 1042,
  "timestamp_ns": 1729248000123456,
  "pts_ns": 34733333333,
  "leaky": "downstream",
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
      "class": "license_plate",
      "score": 0.94,
      "bbox": [812, 640, 948, 676],
      "track_id": 7,
      "attributes": { "text": "AB123CD", "text_score": 0.93 }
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
| `frame_id` | Recommended | Monotonic frame counter per source, an unsigned integer |
| `timestamp_ns` | Recommended | Wall-clock time in nanoseconds at which the source read the frame. For latency: now − `timestamp_ns` is the frame's age |
| `pts_ns` | Optional | The frame's time in the video, in nanoseconds from its first frame: a file's own timestamps, or the times that a camera or a stream gives its frames. Unlike `timestamp_ns`, it doesn't depend on how fast the pipeline reads the input, so a file processed faster than real time keeps its durations. Use it for durations, dwell times and speeds, and to find a frame in a recording (see [`vpipe-view`](#vpipe-view)) |
| `leaky` | Optional | Which frames give way when the pipeline is slower than the source (`vpipe-source --leaky`): `no`, `upstream` or `downstream`. With `downstream`, a stage may skip this frame, and release its slot, when a newer frame of the same arena is already waiting. Stages that never skip frames ignore it. Rewrite it with `jq` to change the mode of one part of a pipeline |
| `vpipe_version` | Recommended | Protocol version. `1.1` added the arena header (`LAYOUT_VERSION` 1): 1.0 and 1.1 stages can't share an arena |
| `memory.type`, `dtype`, `layout`, `color` | Recommended | Describe the pixel buffer. Only `posix_shm` / `uint8` / `HWC` / `RGB` exist today |
| `detections[]` | Optional | Results added by plugins. Each one has a `class` (string), a `score` in [0, 1] and a `bbox` as `[x1, y1, x2, y2]` with `x1 <= x2` and `y1 <= y2`, plus an optional `id` (string, unique in the line), an optional `track_id` (an unsigned integer, the same for one object across the frames of a source, written by a tracker such as [`vpipe-track`](../../plugins/vpipe-track/README.md)), an optional `parent_track_id` (the `track_id` of the object it is part of, such as the car of a plate: [`vpipe-track --attach`](../../plugins/vpipe-track/README.md#attaching-parts-to-their-object)), an optional `world` (`[x, y]`, the object's place on the floor in meters, from the cameras' calibration: [`vpipe-track --calibration`](../../plugins/vpipe-track/README.md#tracking-on-the-floor), whose `track_id` is then the same in every camera) and optional `attributes` (an object), where later stages add their per-object results. Two of its keys have a meaning: `text` (a string), the text read inside the box by an OCR stage such as [`vpipe-ocr`](../../plugins/vpipe-ocr/README.md), and `text_score` (in [0, 1]), its confidence. The other keys are free-form, such as the label that [`vpipe-classify`](../../plugins/vpipe-classify/README.md) writes under the name its `--attribute` gives. A `bbox` is always in **pixels of the frame in shared memory** (`memory.shape`), whatever size a model resized it to: a plugin maps its boxes back (`Letterbox.to_frame`), so the next stages can crop and draw without knowing what another stage did. `vpipe.check_detection` (Python) and `vpipe_cli::protocol::Detection` (Rust) check an entry, with the same rules |
| `errors[]` | Optional | Added by a Python plugin that failed on this frame and passed it on: `{"stage": "MyPlugin", "error": "RuntimeError: ..."}`. See [When a line fails](../../python/vpipe/README.md#when-a-line-fails) |

Stages must **pass through every field they don't know**, so that plugins from different authors can be combined.

The schema grows with the stages that produce its fields: a field is added when the first stage that writes it is, as `track_id` was with `vpipe-track`, and `attributes.text` with `vpipe-ocr`. A new optional field keeps `vpipe_version`, since older stages pass it through. Only a breaking change (a new binary layout, or a field that changes meaning or disappears) bumps it.

Stages that read pixels (Python plugins, `vpipe-view`) check each line before reading its frame: a missing `memory` field, another `vpipe_version`, or a pixel format other than `posix_shm` / `uint8` / `HWC` / `RGB` is an error (`vpipe.ProtocolError` in Python). Python and Rust apply the same rules with the same messages, tested on the shared cases of `tests/fixtures/`. See the [SDK README](../../python/vpipe/README.md#which-lines-are-accepted). Stages that only release slots read `memory.shm_name`, `memory.slot_id` and `frame_id` alone, so that a line no stage could read is still released.

Every tool and plugin prints the protocol and layout it speaks with `--version`: `vpipe-source 0.1.0 (protocol 1.1, layout 1)`, or `vpipe-detect 0.1.0 (vpipe 0.1.0, protocol 1.1)` for a plugin, whose layout is vpipe's. Stages of different releases can share a pipeline as long as these match: [`CHANGELOG.md`](../../CHANGELOG.md) names them for each release. A program reads them, with every option of the tool, in what `--describe` prints: see [Driving vpipe from a program](#driving-vpipe-from-a-program).

---

## Rules every stage must follow

1. **`stdout` is JSONL only.** Logs, progress bars and warnings go to `stderr`.
2. **Never write to the frame.** Plugins enrich the JSON. The pixels are shared and read-only.
3. **Each reference is released exactly once.** Only the sink releases, apart from a stage that drops a line (rule 4). A second release on a free slot is reported as a *double free*. A line whose slot was refilled since holds no reference: never release or retain its slot (see [stale lines](../libvpipe-shm/README.md#stale-lines)).
4. **Never drop a line before the sink** unless your stage releases the slot itself (see [Mixing in standard Unix tools](#mixing-in-standard-unix-tools)). A Python plugin drops a frame by returning `None` from `process_frame`, and the SDK releases the slot for it. A plugin that reads only the JSON (`process_meta`) can't drop a line, since it can't tell whether the slot was released.
5. **Keep unknown fields.** Pass through everything you don't understand.
6. **Models are ONNX**, run through Tinygrad (`OnnxRunner` + `@TinyJit`) so the same plugin works on CUDA, Metal, AMD, OpenCL or CPU.
7. **Stop as soon as the next stage exits**, even while you wait for a line, a free slot or a frame, not only when a write fails. The slots that the next stage held are lost with it, and the source may be waiting for them: then no line comes, no write fails, and the pipeline hangs. The `vpipe-*` tools check every 50 ms that their `stdout` still has a reader (`vpipe_cli::pipe::watch_stdout`), and so does the Python SDK for every plugin, from before it builds its model. Only a reader that is gone counts: a quiet camera or a long compilation never stops a stage.

---

## `vpipe-sink`

The last stage of every pipeline. For each line on `stdin`, it:

1. parses the JSON object,
2. if a `memory` object is present, opens the arena on first use (one `mmap` per `shm_name`, cached), checks that the slot still holds the line's frame (`check_frame(memory.slot_id, frame_id)`), and calls `release_slot(memory.slot_id)`,
3. writes the line **unchanged** to `stdout`.

```mermaid
flowchart TD
    IN["read a line from stdin"] --> EMPTY{"blank?"}
    EMPTY -->|"yes"| IN
    EMPTY -->|"no"| PARSE["parse a JSON object"]
    PARSE --> MEM{"has memory?"}
    MEM -->|"no"| OUT
    MEM -->|"yes"| OPEN["open arena once per shm_name<br/>(cached in a HashMap)"]
    OPEN --> FRAME["check_frame(slot_id, frame_id)<br/>does the slot still hold this frame?"]
    FRAME --> REL["release_slot(slot_id)<br/>ref_count - 1"]
    REL --> OUT["write the line to stdout"]
    OUT --> IN
    PARSE -->|"error"| ERR["stderr: vpipe-sink: line N: reason<br/>drop the line, count it"]
    OPEN -->|"error"| ERR
    FRAME -->|"stale: not released"| ERR
    REL -->|"error"| ERR
    ERR --> IN
    IN -->|"EOF"| EXIT["exit 0, or 1 if any line failed"]
```

```bash
# Save the results
... | vpipe-sink > events.jsonl

# Or keep processing the metadata: the slot is already free, the pixels must no longer be read
... | vpipe-sink | jq -c '.detections[]' | mosquitto_pub -t vpipe/events -l
```

It only reads `memory.shm_name`, `memory.slot_id` and `frame_id`: the arena layout comes from the arena header.

**Errors.** A bad line never stops the sink, because the lines after it still hold slots that must be released. A line is dropped from `stdout`, and reported on `stderr` with its line number, when it isn't a JSON object, when `memory.shm_name` or `memory.slot_id` is missing, when the arena can't be opened, when the slot is out of range, when the slot no longer holds the line's frame, or on a double free. So only lines whose slot was actually released go downstream.

**Stale lines.** When a line's `frame_id` isn't the one in its slot's header, the slot was released and refilled with another frame: a stage released it too early, or saved lines were replayed. The line then holds no reference, so the sink doesn't release the slot, which would take the reference of the frame that refilled it. It reports the line instead: `vpipe-sink: line 12: Slot 2 of /vpipe_cam1 holds frame #57, not #3: the slot was released and refilled`. A line without `frame_id` isn't checked. See [stale lines](../libvpipe-shm/README.md#stale-lines). At the end of input, the sink exits with status 1 if any line failed. Only I/O errors on `stdin` or `stdout` stop it early. When the next stage exits, it stops at once with status 1, even while no line comes (rule 7).

> [!NOTE]
> Since `vpipe-sink` echoes its input, anything placed after it sees the full metadata. It must not read pixels, though, because the slot may already be refilled by the source.

---

## `vpipe-source`

The first stage of every pipeline. It runs **ffmpeg** as a child process to decode the input into raw `rgb24` frames, writes each frame straight into a slot of its arena, and prints the [initial JSON line](#the-message-format-jsonl). It needs `ffmpeg` and `ffprobe` on the `PATH`.

```bash
vpipe-source --video test.mp4                                    # a file, at decoding speed
vpipe-source --video test.mp4 --realtime --loop                  # a file played like a camera, forever
vpipe-source --rtsp rtsp://cam1/stream --pool-size 32 --shm /vpipe_cam1
vpipe-source --device /dev/video0 --width 1280 --height 720 --fps 15  # V4L2 (Linux)
vpipe-source --device 0 --width 1280 --height 720 --fps 15           # AVFoundation camera 0 (macOS)
vpipe-source --lavfi testsrc2=size=640x480:rate=30 --frames 300  # synthetic frames, no file needed
vpipe-source --device /dev/video0 --vf mpdecimate=max=25          # still frames skipped, at most 25 in a row
vpipe-source --device /dev/video0 --vf ''                         # every frame, even of a still scene
```

```mermaid
flowchart TD
    START["vpipe-source"] --> PROBE["ffprobe: frame size<br/>(skipped with --width/--height)"]
    PROBE --> CREATE["ShmArena::create_new<br/>(fails if the name exists)"]
    CREATE --> SPAWN["spawn ffmpeg ... -f rawvideo -pix_fmt rgb24 pipe:1<br/>(the time of each frame on fd 3)"]
    SPAWN --> ACQ["acquire a free slot"]
    ACQ --> READ["read W × H × 3 bytes from ffmpeg<br/>straight into the slot, and its time (pts_ns)"]
    READ --> META["write_frame_meta(slot)"]
    META --> EMIT["print the JSON line"]
    EMIT --> ACQ
    ACQ -->|"pool full, --leaky no"| WAIT["wait for a release"] --> ACQ
    ACQ -->|"pool full, --leaky upstream / downstream"| SKIP["read the frame into a scratch buffer<br/>and discard it"] --> ACQ
    READ -->|"ffmpeg EOF"| CLOSE["close stdout (EOF downstream)"]
    ACQ -->|"downstream exited"| CLOSE
    SIG["SIGINT / SIGTERM / SIGHUP"] -.->|"SIGTERM to ffmpeg"| READ
    CLOSE --> DRAIN["drain: wait for every ref_count to reach 0"]
    DRAIN --> UNLINK["unlink the arena"]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--video PATH` / `--rtsp URL` / `--device DEV` / `--lavfi GRAPH` | — | The input, exactly one. RTSP is pulled over TCP. `--device` is a V4L2 path on Linux (`/dev/video0`) and an AVFoundation camera index or name on macOS (`0`). `--lavfi` takes any ffmpeg filter graph, e.g. `testsrc2=size=640x480:rate=30` |
| `--width W --height H` | input size | Scale frames to W × H. Without them, the size is probed with `ffprobe`. Models don't need it: plugins such as `vpipe-detect` resize on the GPU and report boxes in the frame's pixels, so keep the camera's resolution for the stages that crop or draw. Scale down only when no stage needs the full resolution (a 4K camera, say): the arena and each copy to the GPU shrink with it |
| `--fps F` | input rate | Resample to F frames per second |
| `--vf FILTERS` | `mpdecimate` for `--rtsp` / `--device`, none otherwise | Extra ffmpeg video filters, in ffmpeg's `-vf` syntax. `--vf ''` runs none. See *Filters* below |
| `--frames N` | all | Stop after N frames |
| `--loop` | off | Restart the video file when it ends (`--video` only) |
| `--realtime` | off | Read at the native frame rate (`ffmpeg -re`), like a camera (`--video` and `--lavfi`) |
| `--shm NAME` | `/vpipe_src_<pid>` | Arena name. The source refuses to start if the arena file (`/dev/shm/NAME` on Linux) already exists |
| `--pool-size N` | 16 | Number of slots. RAM used: about N × W × H × 3 bytes |
| `--leaky no\|upstream\|downstream` | `downstream` for `--rtsp` / `--device`, `no` otherwise | Which frames give way when the pipeline is slower than the input, see *Backpressure* below |
| `--drain-timeout S` | 2 | See *Shutdown* below |

**Frames.** `frame_id` counts the frames that ffmpeg outputs from 0, those dropped by `--leaky` included. Frames removed by a `--vf` filter never leave ffmpeg, so they aren't counted. `timestamp_ns` is the wall-clock time at which the frame was read from ffmpeg. Both are also written to the slot header. Frames are read in the coded orientation (`-noautorotate`), the one `ffprobe` reports.

**Time in the video.** `pts_ns` is the frame's presentation time, in nanoseconds from the first frame that ffmpeg outputs: the timestamps of a file, the times that a camera or an RTSP stream gives, or `N / F` after `--fps F`. ffmpeg writes it on a pipe of its own (its `-stats_mux_pre` line, on descriptor 3) before the frame's pixels. Each frame leaves ffmpeg once (`-fps_mode vfr`): a variable frame rate file isn't padded with copies of its frames up to a constant rate, so gaps stay gaps, and `pts_ns` tells how long they last. Frames dropped by `--leaky` keep their place in time, like in `frame_id`. A line has no `pts_ns` when ffmpeg gives no timestamp for its frame.

**Filters.** `--vf` adds ffmpeg video filters to the ones `vpipe-source` builds: ffmpeg runs `-vf fps=F,FILTERS,scale=W:H`. They come after `fps`, which would fill the gaps of a filter that drops frames with copies, and before the scaling, which brings every frame back to the arena's size (`--width` × `--height`, or the probed size) even when a filter changes it (`crop`, `pad`). Each frame that leaves the filters is written once, and keeps its time in `pts_ns`. The main use is ffmpeg's `mpdecimate`, which skips the frames that barely change, so the stages don't run their models again on a still scene:

- It compares each frame with the last frame it **kept**, in blocks of 8 × 8 pixels, by the sum of the absolute differences of their pixels.
- It drops the frame when no block differs by more than `hi` (default 768, 12 levels per pixel on average) and at most a fraction `frac` of the blocks (default 0.33) differ by more than `lo` (default 320, 5 levels per pixel). A single block that changes a lot keeps the frame, so a small object coming in isn't missed, and a slow change (light, a slow object) adds up until a frame goes through.
- `max=N` drops at most N frames in a row, e.g. `mpdecimate=max=25`. A noisy camera (low light) may need higher thresholds, e.g. `mpdecimate=lo=640:hi=1536`.

Live inputs (`--rtsp`, `--device`) get `--vf mpdecimate` by default: a camera filming a still scene sends the same image again and again. Files and `--lavfi` get no filter, since they wait for the pipeline (`--leaky no`) and every frame is meant to be processed. Any `--vf` replaces the default (write `--vf mpdecimate,FILTERS` to keep it), and `--vf ''` turns it off. The source logs the filters it runs on `stderr` at startup.

**Backpressure.** Linux pipes buffer 64 KiB (macOS starts at 16 KiB and grows up to 64 KiB). When a stage is slower than the input, its `stdin` fills up, the `write()` before it blocks, and the pressure travels back to the source, until every slot is busy and `acquire_free_slot()` finds none. `--leaky` decides which frames give way. Its values are those of GStreamer's `queue leaky=`:

| `--leaky` | Frames processed | Default for | Use it when |
| :--- | :--- | :--- | :--- |
| `no` | All, in order: the source waits for a slot to be released. ffmpeg then blocks on its pipe, and the pipeline runs at the speed of its slowest stage | `--video`, `--lavfi` | Every frame matters, and the input can wait: files |
| `upstream` | The oldest first: the frames already waiting are kept, the new ones are dropped while every slot is busy. A frame can wait up to `--pool-size` frames of the slowest stage | — | A live input whose stages keep up on average but stall at times (a slow frame, a busy GPU): the queue absorbs the bursts without losing frames, at the cost of latency meanwhile |
| `downstream` | The freshest: a stage skips a waiting frame when a newer frame of this source is already waiting behind it, and releases its slot. The Python SDK does it for every plugin that reads frames: one that reads only the JSON (`process_meta`) passes every line on | `--rtsp`, `--device` | A live input, where a recent frame matters more than every frame |

Measured with `vpipe-probe` behind a plugin at 10 fps, a camera at 25 fps and `--pool-size 16`: the frames reach the end of the plugin **1314 ms** after their capture with `--leaky upstream`, and **124 ms** with `--leaky downstream`. Both process 10 frames per second, but `upstream` works through the whole pool first.

A camera can't be paused, so when every slot is still busy, a leaky source reads the frame from ffmpeg, discards it, and moves on. Each line carries the mode in its `leaky` field, for the stages. Downstream sees gaps in `frame_id`. The first drop is logged, and the total is printed on exit (`N frame(s), D dropped`).

**Shutdown.** When the input ends, the source closes its `stdout` so the next stages see EOF and finish. It then waits for the pipeline to **drain** (every `ref_count` back to 0) and removes the arena. If downstream exits early, the source notices (a write fails, or the pipe reports that its reader is gone, which it checks every 50 ms, even while it waits for a frame of a still camera), stops ffmpeg and does the same. Slots held by a stage that crashed are never released: the source gives up after `--drain-timeout` seconds without any slot being released, and removes the arena anyway.

**Signals.** The first `SIGINT`, `SIGTERM` or `SIGHUP` stops decoding: the source sends `SIGTERM` to ffmpeg, then closes `stdout`, drains and removes the arena as above, and exits with status 0. A second signal skips the drain. So `kill <pid>` stops one source cleanly, and Ctrl+C on a whole pipeline leaves no arena file behind (when the other stages die too, the source waits at most `--drain-timeout` seconds for their slots).

**Errors.** The source exits with status 1 if the probe fails, the arena can't be created, or ffmpeg fails before the end of the input. An ffmpeg stopped by a signal (exit code 255, e.g. Ctrl+C reaching it too) isn't a failure. The arena is removed on every exit path.

## `vpipe-probe`

A probe you can put anywhere in a pipeline, as many times as you like. It copies every line from `stdin` to `stdout` **byte for byte**, before looking at it, so it never changes or delays a line. Every `--interval` seconds (default 1) it prints a report on `stderr` about the lines that went past it since the last report:

| Field | Measured as |
| :--- | :--- |
| `fps` | Lines per second |
| `latency` | Age of each frame when it reached this point: now − `timestamp_ns` (median and max). `timestamp_ns` is the wall-clock time at which `vpipe-source` wrote the frame, so this only works on the machine that runs the source |
| `dropped` | Gaps in `frame_id`, per arena: frames that never reached this point, dropped by the source (`--leaky`), skipped by a stage before it (`--leaky downstream`), or dropped by a plugin returning `None`. Frames removed by a filter of `vpipe-source --vf` (`mpdecimate`) have no `frame_id`, so they aren't counted |
| `pool` | Busy slots (`ref_count` > 0) of each arena, out of its size. With several arenas, each one is listed by name |

Comparing two probes shows where frames wait. Here is a camera at 25 fps feeding a plugin that manages 10 fps:

```bash
vpipe-source --device /dev/video0 --fps 25 --pool-size 4 \
  | vpipe-probe --name src \
  | my-detector \
  | vpipe-probe --name det \
  | vpipe-sink > /dev/null
```

```text
vpipe-probe[src]: 10.0 fps | latency p50 0.1 ms, max 0.2 ms | 15 dropped | pool 4/4
vpipe-probe[det]: 10.0 fps | latency p50 348 ms, max 349 ms | 15 dropped | pool 4/4
...
vpipe-probe[det]: 1400 line(s) in 140.2 s (10.0 fps), 2100 dropped, latency mean 347 ms, max 401 ms
```

The source can only send a frame when a slot is free, so it runs at the plugin's pace and drops 15 frames out of 25. Each frame then waits about 350 ms in the full pool before the plugin gets to it: the plugin works on old frames.

**Colors.** On a terminal, the lines of each `--name` get their own color, the same in every run, so the reports of several probes are easy to tell apart. Lines written to a file or a pipe, or with `NO_COLOR` set, stay plain text.

It stays quiet until the first line arrives (while a plugin loads its model, say), then reports every interval even when nothing flows, so a stalled pipeline shows up as `0.0 fps | latency -` with a full pool.

It maps each arena once, the first time it reports on it, and only reads its `ref_count` values: it never retains or releases a slot, so it doesn't change the slot accounting of the pipeline.

**Exit.** At the end of `stdin` it prints a summary (lines, average rate since the first line, frames dropped, mean and max latency) and exits with status 0. Lines it can't read (invalid JSON, not an object) are still passed through, since a later stage may have to release their slot: they are only reported on `stderr`. Ctrl+C (`SIGINT`, `SIGTERM`, `SIGHUP`) prints the summary and exits with status 130. When the next stage exits, even while no line comes, it prints the summary and exits with status 1.

## `vpipe-view`

Shows the frames going past it, with their detections drawn, in an `ffplay` window: one per arena, titled `vpipe-view <shm_name>`. Like `vpipe-probe`, it only watches. It passes every line on byte for byte and never retains or releases a slot, so it can go anywhere in a pipeline, as many times as you like:

```bash
vpipe-source --device /dev/video0 | vpipe-detect --onnx yolo26n.onnx | vpipe-view | vpipe-sink > events.jsonl

# Record instead of showing: every frame, at its time in the video, through ffmpeg
... | vpipe-view --out run.mp4 -- -c:v libx264 -pix_fmt yuv420p | vpipe-sink
```

It draws a box per entry of `detections`, with a `class score` label (`class #track_id score` for an object followed by [`vpipe-track`](../../plugins/vpipe-track/README.md)), followed by the values of its `attributes` that are strings, in the order of their keys, in a color that depends on the class only: the text read inside the box by [`vpipe-ocr`](../../plugins/vpipe-ocr/README.md) (`License_Plate #7 0.91 AJ415TR`), or the label of [`vpipe-classify`](../../plugins/vpipe-classify/README.md) (`traffic light #4 1.00 red`). Other values, such as numbers (`text_score`) or lists, aren't shown, and neither are the keys. A tracked object's label ends with the string values of the detections attached to it (`parent_track_id`, see [`vpipe-track --attach`](../../plugins/vpipe-track/README.md#attaching-parts-to-their-object)): `car #3 0.88 AJ415TR`, where the plate is too small to read its own label. It reads detections in the [protocol's format](#the-message-format-jsonl), so it draws those of any plugin. An entry that doesn't follow it (no `score`, say) isn't drawn: the first one is reported on `stderr`, and the total at the end.

**Lines and polygons, for debugging.** `--draw` draws a shape over every frame, in yellow, after the detections: `line:X,Y:X,Y[:LABEL]` (2 points or more), or `poly:X,Y:X,Y:X,Y[:LABEL]` (3 points or more, closed, not filled). Points are relative to the frame, like `0,1` for its bottom-left corner, so a shape fits any resolution; the label is drawn at the first point. Each shape is a single word, with no spaces, so that a script can print the options:

```bash
... | vpipe-view --draw line:0,0.95:1,0.8:count --draw poly:0.1,0.1:0.5,0.1:0.3,0.4:gate | vpipe-sink
```

It is geometry only: `vpipe-view` gives the shapes no meaning, and knows nothing of the file they come from. The [car-counting example](../../examples/car-counting/README.md)'s script prints these options for its own file of lines and zones.

```mermaid
flowchart TD
    IN["read a line from stdin"] --> MEM{"has memory?"}
    MEM -->|"no"| OUT
    MEM -->|"yes"| OPEN["first line of an arena: open it,<br/>start ffplay (or ffmpeg for --out)"]
    OPEN --> COPY["copy the slot's pixels, checking before and after<br/>that the slot holds the line's frame (check_frame),<br/>and parse the detections"]
    COPY --> OUT["write the line to stdout"]
    OUT --> SEND["put the frame in the arena's mailbox<br/>(replaces a frame still waiting)"]
    SEND --> IN
    SEND -.-> THREAD["writer thread: draw the boxes and the --draw shapes,<br/>write rgb24 to ffplay, or to ffmpeg with each frame's time (Matroska)"]
```

**Never slower than the pipeline.** The frame is copied before its line goes on, because once the sink has released the slot the source refills it. A thread per arena then draws and writes it to `ffplay`, through a one-frame mailbox: when the window is behind, the newest frame replaces the one waiting (latest wins), so a slow window never slows the pipeline. At the end, the number of frames skipped this way is printed. `ffplay` gets a frame rate of 1000 with `-sync video -framedrop`, so it shows each frame as soon as it arrives and keeps no backlog.

**Stale lines.** A line whose slot was refilled since (see [stale lines](../libvpipe-shm/README.md#stale-lines)) points at another frame's pixels. `vpipe-view` checks the slot's `frame_id` before and after its copy: a stale frame isn't shown or recorded, and is reported on `stderr`. Its line goes on, for the sink to report it too.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--out OUTPUT` | — | Record to this file or URL with `ffmpeg` instead of showing a window. A recording keeps **every** frame: when the encoder is behind, the pipeline waits for it. One arena only: the lines of other arenas just pass through |
| `--draw SHAPE` | — | Draw a line (`line:X,Y:X,Y[:LABEL]`) or a polygon (`poly:X,Y:X,Y:X,Y[:LABEL]`) over every frame, with points in `[0, 1]`, relative to the frame. Repeat it for several shapes. A bad shape stops `vpipe-view` before it reads a line |
| `--fps F` | 25 | Frame rate of the lines without `pts_ns`, in a recording: each of their frames comes 1/F after the previous one. The frames of `vpipe-source` have a `pts_ns`, and keep their time in the video. The last frame of a recording lasts 1/F |
| `-- OPTIONS…` | — | `ffmpeg` output options, placed before `OUTPUT`: a codec, `-y` to overwrite, … For an MP4 that every player reads, add `-c:v libx264 -pix_fmt yuv420p` |

**A recording keeps the video's timing.** `ffmpeg` gets the frames in a Matroska stream, each with its time: its `pts_ns`, counted from the first frame recorded. It writes them with `-fps_mode vfr -enc_time_base demux`, before the `-- OPTIONS`, so each frame keeps its time: the frames skipped before `vpipe-view` (by `--leaky`, or by `mpdecimate`, on by default for live inputs) leave a frame on screen longer, and the recording lasts as long as the capture. Without these options, ffmpeg would write an MP4 at a constant frame rate guessed from the first frames, and fill the gaps with copies. For a constant frame rate anyway, add `-- -fps_mode cfr -r 25`: ffmpeg then repeats the previous frame to fill each gap.

So a frame is found in the recording at its `pts_ns`. The picture of an event of `pts_ns` 4 200 000 000, say:

```bash
ffmpeg -ss 4.2 -i run.mp4 -frames:v 1 event.jpg
```

The recording starts at the first frame `vpipe-view` gets: the source's first one, whose `pts_ns` is 0, unless a stage before it dropped that frame.

**Exit.** At the end of `stdin` it lets each child finish (`ffplay -autoexit` closes its window after the last frame) and exits with status 0. Closing the window is not an error: the lines keep going through, without a window. It exits with status 1 if `ffplay` or `ffmpeg` can't start or fails (no display, a bad option, ...): the lines go through anyway, since later stages must release their slots. When the next stage exits, even while no line comes, it stops at once with status 1: the window closes, and a recording ends with the frames it got.

## `vpipe-tap`

Sends the frames going past it to the programs that ask for them, over a Unix socket. It is for a program that shows a pipeline at work, such as a page in a browser. Like `vpipe-probe`, it only watches: it passes every line on byte for byte, and never touches a `ref_count`.

```bash
vpipe-source --device /dev/video0 | vpipe-tap --socket /tmp/cam.sock | vpipe-sink > events.jsonl
```

A program connects whenever it likes, says what it wants, and gets each frame with its JSON line. This one, in Python, saves the next frame as a picture 640 pixels wide:

```python
import json, socket, struct

tap = socket.socket(socket.AF_UNIX)
tap.connect("/tmp/cam.sock")
stream = tap.makefile("rwb")

def receive():
    header, payload = struct.unpack("<II", stream.read(8))
    return json.loads(stream.read(header)), stream.read(payload)

print(receive()[0])  # {'type': 'hello', 'interface': 1, 'name': None, 'protocol': '1.1'}
ask = json.dumps({"type": "subscribe", "frames": True, "max_width": 640}).encode()
stream.write(struct.pack("<II", len(ask), 0) + ask)
stream.flush()
frame, pixels = receive()
with open("frame.ppm", "wb") as picture:
    picture.write(b"P6 %d %d 255\n" % (frame["width"], frame["height"]) + pixels)
```

[`interface/README.md`](../../interface/README.md#vpipe-tap-frames-on-demand) defines every message, and [`interface/tap/messages.json`](../../interface/tap/messages.json) has one of each.

```mermaid
flowchart TD
    IN["next line on stdin"] --> WANTED{"a client is due a frame?"}
    WANTED -->|"no"| PASS["write the line to stdout,<br/>without parsing it"]
    PASS --> IN
    WANTED -->|"yes"| COPY["parse the line and copy its pixels, checking before<br/>and after that the slot holds its frame (check_frame)"]
    COPY --> OUT["write the line to stdout"]
    OUT --> GIVE["put the frame in the mailbox<br/>of each client that is ready"]
    GIVE --> IN
    GIVE -.-> THREAD["a thread per client: reduce the frame<br/>to the size asked for, and send it"]
```

**Never slower than the pipeline.** Each client has a mailbox of one frame. While it still receives a frame, it misses the next ones, and the frame it then gets says how many (`skipped`). A client that stops reading holds back neither the pipeline nor the other clients.

**Nothing when nobody watches.** Without a client that wants frames, a line costs a read and a write.

**Smaller pictures.** `max_width` and `max_height` reduce the frame before it is sent, and keep its proportions. Each pixel is the average of those it stands for.

**Stale lines.** A line whose slot was refilled since (see [stale lines](../libvpipe-shm/README.md#stale-lines)) gives no frame. The first line that can't be read is reported on `stderr`. Every line goes on, for the sink to report it.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--socket PATH` | required | Unix socket to listen on. Only your user can connect to it. A socket left by a tap that was killed is replaced. One that another tap listens on, or a file that isn't a socket, is an error |
| `--name NAME` | — | Name sent to each client, to tell the taps of one pipeline apart |

**Exit.** At the end of `stdin` it tells its clients (`end`), waits for them half a second at most, and exits with status 0. When the next stage exits, even while no line comes, it stops at once with status 1. A signal stops it with status 130. The socket file is removed each time, but not after a `SIGKILL`.

## `vpipe-top`

Shows every arena of the [arena directory](../libvpipe-shm/README.md#where-arenas-live) (`/dev/shm` on Linux), like `top` does for processes. It isn't a stage: it runs on its own, next to any number of pipelines, and redraws its view every second until Ctrl+C.

```bash
vpipe-top                 # live, on the terminal's alternate screen
vpipe-top --once          # print once and exit (also when stdout isn't a terminal)
```

```text
vpipe-top  /dev/shm  74.7 MiB of 7.8 GiB used  ░░░░░░░░░░░░░░░░░░░░  1%

/vpipe_cam1  1280×720 · 16 slots · 42.2 MiB · 25.5 fps · newest frame #101, 12 ms old
  slots  ░░░░░█░░░░░░░░░░  1/16 busy
         oldest: slot 5, frame #101, held 12 ms, the newest
    69973  vpipe-source --lavfi testsrc2=size=1280x720:rate=25 --realtime --shm /vpipe_cam1
    69974  vpipe-probe --name det
    69977  vpipe-sink

/vpipe_cam2  640×480 · 8 slots · 7.0 MiB · 10.0 fps · newest frame #44, 17 ms old
  slots  ░░░█░░░░  1/8 busy
         oldest: slot 3, frame #44, held 17 ms, the newest
    69975  vpipe-source --lavfi testsrc2=size=640x480:rate=10 --realtime --shm /vpipe_cam2
    69978  vpipe-sink
```

Each source has its own arena, so each pipeline gets one block. A stage that reads several arenas (one plugin fed by two cameras) is listed in the block of each.

| Shown | Read from |
| :--- | :--- |
| First line | The file system of the arena directory: used and total size |
| Size, slots | The arena's header and file. `W×H` comes from the newest frame's slot header |
| `fps` | How fast the newest `frame_id` grows between two refreshes: the frames the source decodes, dropped ones included. Not shown with `--once`, which reads only once |
| `newest frame` | Its `frame_id`, and its age (now − `timestamp_ns`). An age over a second, in yellow, means the source stopped writing |
| `slots` | One cell per slot (64 per row): free `░`, busy `█` (green: one reference, yellow: more, after a `vpipe-tee`) |
| `oldest` | The busy slot held the longest: the frame it holds, how long ago the source wrote it, and how many frames came after it. Over a second, it's yellow. A slot that a stage leaked (it dropped a line without releasing it) stays there, held longer and further behind at each refresh, while the other slots cycle. Only shown when a slot is busy. A slot the source is filling has no frame yet, and isn't counted |
| Processes | One line per process that maps the arena, with its command line: `/proc/<pid>/maps` on Linux, `lsof` and `ps` on macOS. None means the arena is **stale** (its source was killed with `SIGKILL`), and the `rm` command that removes it is shown |

It maps each arena once and only reads it: like `vpipe-probe`, it never retains or releases a slot. It leaves itself out of the processes, and any other `vpipe-top` too: they map every arena only to read it, so an arena that only they map is still reported stale. It drops its mapping as soon as the arena's file is gone, so the memory is given back. Files that aren't vpipe arenas, or belong to another user, are skipped.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--once` | off | Print the view once and exit. Without a terminal on `stdout`, it always does |
| `--interval S` | 1 | Seconds between two refreshes (at least 0.1) |

Colors are used on a terminal only, and not with `NO_COLOR` set. Lines longer than the terminal are cut.

## `vpipe-tee`

Splits a stream into parallel **branches**, like GNU `tee`: each line goes to `stdout` and to every FILE given, so N FILEs make N + 1 branches. A FILE can be a `>(...)` process substitution (bash, zsh), a FIFO (`mkfifo`) or a regular file. Each copy gets its own reference to the slot, so each branch ends with its own `vpipe-sink`, which releases it.

```bash
# Record every frame on one branch, detect objects on the other
vpipe-source --device /dev/video0 \
  | vpipe-tee >(vpipe-view --out webcam.mkv | vpipe-sink > /dev/null) \
  | vpipe-detect --onnx yolo26n.onnx \
  | vpipe-sink > events.jsonl
```

For each line on `stdin`, it:

```mermaid
flowchart TD
    IN["read a line from stdin"] --> PARSE["parse a JSON object"]
    PARSE --> MEM{"has memory?"}
    MEM -->|"yes"| RET["check_frame(slot_id, frame_id), then<br/>retain_slot(slot_id, number of FILEs)<br/>one reference per branch"]
    MEM -->|"no"| WRITE
    RET --> WRITE["write the line to stdout, then to each FILE<br/>byte for byte, blocking writes"]
    WRITE --> IN
    PARSE -->|"error"| ONE["stderr: vpipe-tee: line N: reason<br/>write the line to stdout only"]
    RET -->|"error"| ONE
    ONE --> IN
    WRITE -->|"a branch exited"| STOP["release the references of the copies<br/>not delivered, exit 1"]
    IN -->|"no line for 50 ms"| CHECK{"a branch exited?"}
    CHECK -->|"no"| IN
    CHECK -->|"yes"| GONE["exit 1"]
    IN -->|"EOF"| EXIT["close every output: EOF in each branch<br/>exit 0, or 1 if any line failed"]
```

The references are added **before** the first copy is written. Otherwise a fast branch could release the only reference while the other copies are still in their pipes, and the source would write a new frame into the slot under them:

```mermaid
sequenceDiagram
    participant S as slot 14
    participant T as vpipe-tee
    participant A as branch 1 (stdout)
    participant B as branch 2 (FILE)
    Note over S: ref_count = 1 (the source's)
    T->>S: retain_slot(14, 1)
    Note over S: ref_count = 2
    T->>A: line
    T->>B: line
    A->>S: release_slot(14), by its vpipe-sink
    Note over S: ref_count = 1
    B->>S: release_slot(14), by its vpipe-sink
    Note over S: ref_count = 0: the source can reuse it
```

**Backpressure.** Writes block and go in order, like GNU `tee`: a branch that stops reading its input holds back the others. With `--leaky no` (files), the whole pipeline runs at the pace of its slowest branch. Python plugins read every line waiting on their `stdin` before each frame, and skip the older ones of a `--leaky downstream` source, so a slow plugin doesn't fill its pipe and hold back the other branches: each branch skips its own frames. `vpipe-tee` itself never skips a frame.

**Starting the branches.** Opening a FIFO for writing waits until its reader opens it, so `vpipe-tee` opens every FILE before it reads the first line: start the branch that reads a FIFO in the background first, or in the same command line. A `>(...)` branch needs no FIFO, but the shell doesn't wait for it: when the command line returns, that branch may still be finishing (closing a recording, say).

**Errors.** A line whose slot can't be retained has a single reference, so it can't be shared: it goes to `stdout` only, as it came in, and is reported on `stderr`. That's a line that isn't a JSON object, a `memory` without `shm_name` or `slot_id`, an arena that can't be opened, a slot out of range or free (released twice before the tee), or a slot that no longer holds the line's frame. That last line holds no reference at all, since the slot was refilled: the tee adds none, which would go to the frame that refilled it, and the sink refuses it too. The sink of the `stdout` branch then releases it, or reports it too. A line without `memory` holds no slot, and is copied to every branch.

**Exit.** At the end of `stdin`, it closes every output, so that each branch sees EOF and finishes, and exits with status 0, or 1 if any line failed. When a branch exits, the pipeline is broken, and the tee exits with status 1. If a write to the branch fails, it first releases the references of the copies of the current line that it couldn't deliver. It also checks its branches every 50 ms while no line comes: the slots that the branch held are lost with it, and the source may be waiting for them, so no line would come to find out. The other branches then see EOF, and the stage before the tee sees it gone, as with any stage that exits.

---

## Building pipelines

### Linear pipeline (SISO)

One source, a chain of plugins, one sink. `ref_count` stays at 1 from start to end.

```bash
vpipe-source --video test.mp4 \
  | vpipe-detect --onnx yolo26n.onnx --classes person \
  | vpipe-reid --onnx resnet50_market1501_aicity156.onnx --on person \
  | vpipe-track \
  | vpipe-sink > events.jsonl
```

### Mixing in standard Unix tools

The control plane is plain JSONL, so standard tools just work:

```bash
# Keep only the frames with a detection (after the sink, see the warning below)
... | vpipe-detect --onnx yolo26n.onnx | vpipe-sink | jq -c 'select(.detections | length > 0)'

# Measure throughput (lines per second = FPS)
... | pv -l -r > /dev/null

# Log every message to a file while the pipeline keeps running
... | tee debug.jsonl | vpipe-sink
```

> [!WARNING]
> A filter that **drops** a line (like `jq select` or `grep`) also drops the only reference to that slot, so the slot is never released. Until a release-aware filter exists, put such filters **after** `vpipe-sink`. Rewriting a line is safe; dropping one isn't. A Python plugin can drop frames safely, by returning `None`.

### Parallel branches (SIMO)

`vpipe-tee` splits a stream into branches that work on the same frames at the same time. Each branch has its own reference to each slot, and ends with its own `vpipe-sink`, which releases it. Use it to record or show a stream while plugins work on it, or to send the results of different plugins to different places.

```mermaid
flowchart LR
    SRC["vpipe-source<br/>acquire: ref = 1"] --> TEE["vpipe-tee<br/>retain: ref = 2"]
    TEE -->|">(…)"| VIEW["vpipe-view --out webcam.mkv"]
    VIEW --> SINK1["vpipe-sink<br/>release: ref − 1"]
    TEE -->|"stdout"| DET["vpipe-detect"]
    DET --> SINK2["vpipe-sink<br/>release: ref − 1"]

    classDef rust fill:#dea584,stroke:#8b4513,color:#000
    class SRC,TEE,VIEW,SINK1,SINK2 rust
```

Orange nodes are the binaries of this crate. The others are plugins (Python/Tinygrad). The slot is free again once both sinks have released it.

```bash
# bash or zsh: the branch is a process substitution
vpipe-source --device /dev/video0 \
  | vpipe-tee >(vpipe-view --out webcam.mkv | vpipe-sink > /dev/null) \
  | vpipe-detect --onnx yolo26n.onnx \
  | vpipe-sink > events.jsonl

# Any shell: the branch reads a FIFO, and starts first
mkfifo /tmp/vp_rec
vpipe-view --out webcam.mkv < /tmp/vp_rec | vpipe-sink > /dev/null &
vpipe-source --device /dev/video0 \
  | vpipe-tee /tmp/vp_rec \
  | vpipe-detect --onnx yolo26n.onnx \
  | vpipe-sink > events.jsonl
```

Each FILE adds a branch: `vpipe-tee >(a | vpipe-sink) >(b | vpipe-sink) | c | vpipe-sink` runs three.

### Several cameras into one model (MISO)

The kernel guarantees that a `write()` of at most `PIPE_BUF` bytes to a pipe is atomic. On Linux, `PIPE_BUF` is 4096 bytes. A JSON line is far smaller, so several sources can share one pipe without their lines ever getting interleaved. Each source owns its own arena.

> [!WARNING]
> On macOS, `PIPE_BUF` is only 512 bytes. Source lines (~300 bytes) fit, so the pattern below works. But lines enriched by plugins (lists of detections) easily exceed 512 bytes: on macOS, never let several stages that emit enriched lines write into one shared pipe, or their lines can interleave.

```bash
( vpipe-source --device /dev/video0 --shm /vpipe_cam &
  vpipe-source --video clip.mp4 --realtime --loop --shm /vpipe_clip ) \
  | vpipe-detect --onnx yolo26n.onnx \
  | vpipe-sink
```

`vpipe-detect` runs one frame of each arena at once, as a batch, when its model was exported with a variable batch (`dynamic=True`), and the frames one at a time otherwise: see [Several sources, one batch](../../plugins/vpipe-detect/README.md#several-sources-one-batch).

### Topology summary

| Topology | Shell pattern | `ref_count` mechanism | Typical use |
| :--- | :--- | :--- | :--- |
| **SISO** (linear) | `src \| detect \| reid \| sink` | Stays at 1 | One stream, chain of models |
| **SIMO** (fan-out) | `... \| vpipe-tee >(a \| vpipe-sink) \| b \| vpipe-sink` | `tee` adds one reference per FILE, the sink of each branch releases one | Record or show a stream while plugins work on it |
| **MISO** (multi-camera) | `(src1 & src2) \| detect` | One arena per source | Batch several cameras onto one GPU |

---

## Monitoring a pipeline

Four tools watch a pipeline without changing it: none of them retains or releases a slot.

| Question | Tool |
| :--- | :--- |
| Which pipelines are running, and how many of their slots are busy? | [`vpipe-top`](#vpipe-top), in another terminal. An arena that no process maps any more was left by a source killed with `SIGKILL`: it shows the `rm` command that removes it |
| How fast do frames go past this point of the pipe, how old are they, and how many were dropped? | [`vpipe-probe --name NAME`](#vpipe-probe), anywhere in the pipe, as many times as you like. Two of them around a plugin show whether frames wait in front of it |
| What does this stage see? | [`vpipe-view`](#vpipe-view), anywhere in the pipe: it draws the detections of the lines going past |
| Can a program of mine show it instead? | [`vpipe-tap`](#vpipe-tap), anywhere in the pipe: a program connects to it, at any time, and gets the frames with their lines |

```bash
vpipe-top --once     # every arena, printed once (vpipe-top alone refreshes it every second)

vpipe-source --device /dev/video0 --fps 25 --pool-size 4 \
  | vpipe-probe --name src | vpipe-detect --onnx yolo26n.onnx | vpipe-probe --name det \
  | vpipe-sink > /dev/null
```

### Shared memory

Each source allocates about `pool_size × W × H × 3` bytes when it starts: 16 slots of 1080p take 95 MiB. On Linux, `/dev/shm` is a `tmpfs` in RAM, limited to half the RAM by default:

```bash
df -h /dev/shm                                   # used / total
sudo mount -o remount,size=16G /dev/shm          # raise the limit until the next reboot
```

On macOS, the arenas are files in `$TMPDIR`. Set `VPIPE_SHM_DIR` to put them somewhere else, a RAM disk on macOS for instance (see [Linux and macOS](../libvpipe-shm/README.md#linux-and-macos)). Every stage of a pipeline must see the same value.

---

## Driving vpipe from a program

`--help` is written for people. A program that builds pipelines and starts them, such as [vpipe-studio](https://github.com/tensorworksio/vpipe-studio), asks a tool what it is with `--describe` instead. Every `vpipe-*` tool takes it, and so does every [plugin](../../python/vpipe/README.md#describing-a-plugin-to-a-program).

```bash
vpipe-probe --describe
```

It prints one JSON object on one line of `stdout`, shown here on several, and exits with status 0:

```json
{"interface": 1, "name": "vpipe-probe", "version": "0.1.0", "protocol": "1.1", "layout": 1,
 "kind": "stage", "reads": "meta",
 "summary": "Pass JSONL lines through unchanged and report the frame rate, latency, dropped frames and pool occupancy on stderr",
 "description": null,
 "options": [
   {"name": "name", "flags": ["--name"], "type": "string", "metavar": "NAME", "required": false,
    "repeatable": false, "help": "Name shown in the reports, to tell the vpipe-probe of one pipeline apart"},
   {"name": "interval", "flags": ["--interval"], "type": "float", "metavar": "INTERVAL", "default": 1.0,
    "required": false, "repeatable": false, "help": "Seconds between two reports"}
 ],
 "groups": [], "positionals": [], "trailing": null}
```

The tool reads no line and maps no arena, and needs none of the arguments it otherwise requires: `vpipe-source --describe` takes no input, `vpipe-tee --describe` no `FILE`. Other options may come with it. They are checked as usual, so a bad one is still a usage error, with status 2.

| Key | What it tells |
| :--- | :--- |
| `kind`, `reads` | Where the tool goes in a pipe. `kind` is `source` (`vpipe-source`), `stage`, `sink` (`vpipe-sink`) or `tool` (`vpipe-top`, outside the pipes). `reads` is `frames` for a stage that reads the pixels, which goes before the sink (`vpipe-view`), `meta` for one that reads only the JSON, and `none` |
| `version`, `protocol`, `layout` | What `--version` prints: the release, the `vpipe_version` it speaks and the arena layout it maps |
| `options` | Every option of `--help`, in its order, but `--help`, `--version` and `--describe`: its `type` (`flag`, `string`, `int`, `float`, `path`, `choice`), its `default`, the bounds of a number (`min`, `max`), the `choices` of a `choice`, whether it is `required` or `repeatable`, and the options it `requires` or `conflicts` with |
| `groups` | Options that go together: exactly one of the four inputs of `vpipe-source` |
| `positionals` | The arguments without a flag: the `FILE`s of `vpipe-tee` |
| `trailing` | What follows `--`: the ffmpeg options of `vpipe-view` |

[`interface/README.md`](../../interface/README.md) is the reference: every key and every type, and what else a program may rely on. It is a contract between vpipe and the programs that drive it, so a change starts in that file.

**It can't drift from the options.** `vpipe_cli::describe` reads the description from the clap command that parses the command line. clap keeps two things to itself. What an option requires is found by asking its parser. The bounds of a number are declared by the tool, next to its options, and checked against its parser every time the tool is described: a bound that isn't the one the tool checks makes `--describe` fail.

**Golden files.** [`interface/describe/`](../../interface/describe) holds what each tool and each official plugin prints, one file each. The tests compare them, so an option can't change without its file, and a program copies them to test its own reader without running vpipe. After a change of options, `uv run invoke golden` rewrites them: review their diff, since it is what the programs will see.

---

## Development

Every binary is a folder in `src/bin/`, `src/bin/vpipe-<name>/main.rs` plus the modules only it uses (`vpipe-source/ffmpeg.rs`), and Cargo picks it up automatically. Code that several binaries share lives in the crate's library, `src/lib.rs`: `protocol` reads the JSONL fields they need: `SlotRef` (the slot to release), `Memory` (the frame, checked like `vpipe.check_line`) and `Detection` (checked like `vpipe.check_detection`), `draw` draws detections on a copy of a frame, `pipe` tells when the reader of a pipe or a FIFO has exited (on macOS, a FIFO only shows it to a write), and `describe` parses the command line of every binary (`describe::parse`, instead of clap's `Args::parse()`), which gives each one [`--describe`](#driving-vpipe-from-a-program).

```bash
cargo build  --release --package vpipe-cli   # → target/release/vpipe-sink, ...
cargo test   --package vpipe-cli
cargo clippy --package vpipe-cli -- -D warnings
```

End-to-end tests live in `tests/`, one file per binary (e.g. `tests/vpipe_sink.rs`, `tests/vpipe_probe.rs`), with shared helpers in `tests/common/` (`ShmGuard`). They run the binary (`env!("CARGO_BIN_EXE_vpipe-<name>")`), pipe JSONL in or out, then check `stdout` and the resulting `ref_count`. The `vpipe-source` tests play the next stage themselves. They compare the streamed pixels with a direct ffmpeg decode of a lossless test video, and they are skipped when `ffmpeg` isn't installed.

Rules for new tools: write only JSONL to `stdout`, send logs to `stderr`, keep unknown JSON fields, and keep `retain` and `release` calls balanced. See [`AGENTS.md`](../../AGENTS.md).
