# `interface/` — The machine interface of vpipe

vpipe's tools talk to people: `--help`, reports on a terminal, a window. This file defines what they give a **program** instead, such as [vpipe-studio](https://github.com/tensorworksio/vpipe-studio), which builds pipelines in a browser, starts them, and shows what they do. A program that drives vpipe relies on this file and on nothing else: it never links a vpipe crate, never maps an arena, and never reads a tool's text output.

It is a contract between two repositories. vpipe implements it, a client consumes it, and neither changes it alone: see [Changing this interface](#changing-this-interface).

| Part | What a program gets | Status |
| :--- | :--- | :--- |
| [`--describe`](#--describe-what-a-stage-is) | What a tool or a plugin is, and every option it takes, as JSON | Available, but `value_optional`, `trailing.requires`, [numbers checked by a function](#option-types) and `path` for `vpipe-track --calibration`: to implement |
| [The cameras](#the-cameras-of-the-machine) | The cameras that `vpipe-source --device` can open, as JSON | To implement |
| [`vpipe-probe --json`](#vpipe-probe---json-measures) | The measures at one point of a pipe, as JSON lines on `stderr` | To implement |
| [`vpipe-tap`](#vpipe-tap-frames-on-demand) | The frames going past one point of a pipe, on demand, over a Unix socket | Available |
| [`vpipe-top --json`](#vpipe-top---json-the-machine) | Every arena of the machine, as JSON | To implement |
| [What already holds](#what-already-holds) | Exit statuses, signals, environment variables, the models folder | Available (0.1.0) |

Nothing here changes the JSONL protocol (`vpipe_version` 1.1) or the arena layout (`LAYOUT_VERSION` 1): every part is a new option or a new tool.

**Finding the tools and the plugins.** They are the executables named `vpipe-*` in the folders of `PATH`, the first one of each name, as a shell finds them. The official plugins and the ones written with [the guide](../plugins/README.md#write-your-first-plugin) install there. One that answers `--describe` with an object of this `interface` can be driven. Any other can't: a tool from before `--describe`, which fails with status 2, or a program that isn't vpipe's. A client closes the `stdin` of the program it asks, and gives up on it after a few seconds.

## Rules for every part

1. **JSON, UTF-8, one object per line** wherever lines are written. A consumer ignores the keys it doesn't know, and a producer never removes or renames a key within one `interface` number.
2. **`interface` is an integer**, `1` here. It is bumped only by a breaking change: a key that disappears or changes meaning, a message that changes shape. New optional keys keep it.
3. **Times** are nanoseconds since the Unix epoch when their key ends with `_ns`, and milliseconds or seconds, as floats, when it ends with `_ms` or `_s`.
4. **`null` means unknown**, never zero: a latency with no `timestamp_ns` to measure it from, a frame rate before two samples.
5. **A machine output is never mixed with text.** With `--json`, every line a tool writes on that stream is a JSON object, errors included.

---

## `--describe`: what a stage is

Every binary of `vpipe-cli` and every plugin started with `VPipePlugin.main()` takes `--describe`. It prints one JSON object on `stdout`, followed by a newline, and exits with status 0. It reads no line, maps no arena and loads no model, so it answers in well under a second.

```bash
vpipe-probe --describe
```

```json
{
  "interface": 1,
  "name": "vpipe-probe",
  "version": "0.1.0",
  "protocol": "1.1",
  "layout": 1,
  "kind": "stage",
  "reads": "meta",
  "summary": "Pass JSONL lines through unchanged and report the frame rate, latency, dropped frames and pool occupancy on stderr",
  "description": null,
  "options": [
    {"name": "name", "flags": ["--name"], "type": "string", "metavar": "NAME", "required": false,
     "repeatable": false, "help": "Name shown in the reports, to tell the vpipe-probe of one pipeline apart"},
    {"name": "interval", "flags": ["--interval"], "type": "float", "metavar": "INTERVAL", "default": 1.0,
     "required": false, "repeatable": false, "help": "Seconds between two reports"},
    {"name": "json", "flags": ["--json"], "type": "flag", "required": false, "repeatable": false,
     "help": "Write the reports as JSON lines"}
  ],
  "groups": [],
  "positionals": [],
  "trailing": null
}
```

### The object

| Key | Type | Content |
| :--- | :--- | :--- |
| `interface` | int | `1` |
| `name` | string | The command, as `--help` and `--version` show it: `vpipe-source`, `vpipe-detect` |
| `version` | string or null | The release of the tool, or of the plugin's package. `null` for a plugin that no installed package holds, such as a script |
| `vpipe` | string | Plugins only: the release of the SDK they run on |
| `protocol` | string | The `vpipe_version` it speaks |
| `layout` | int | The arena layout it maps |
| `kind` | string | `source` (writes lines, reads none), `stage` (reads lines and writes them), `sink` (ends a branch: `vpipe-sink`), or `tool` (not part of a pipe: `vpipe-top`) |
| `reads` | string | `frames` when it reads pixels, so it must come before the sink; `meta` when it reads only the JSON; `none` for a source or a tool |
| `summary` | string | The first paragraph of clap's `about`, or of the plugin class's docstring, on one line |
| `description` | string or null | The paragraphs after it, each on one line, with an empty line between two (`\n\n`). `null` when there is none |
| `options` | array | Every option, in the order of `--help`, without `--help`, `--version` and `--describe`. The headings `--help` puts them under aren't described |
| `groups` | array | Options that go together: see below |
| `positionals` | array | Arguments without a flag, such as `vpipe-tee`'s `FILE`s: the keys of an option, without `flags` |
| `trailing` | object or null | What follows `--`, such as `vpipe-view`'s ffmpeg options: `{"metavar": "FFMPEG_OPTIONS", "help": "...", "requires": ["out"]}`. `requires` names the options it needs, and is absent when it needs none |

### An option

| Key | Type | Content |
| :--- | :--- | :--- |
| `name` | string | Its identifier, stable across releases: the long flag without its dashes (`pool-size`) |
| `flags` | array of strings | How it is typed: `["--conf"]`, `["-V", "--version"]` |
| `type` | string | One of the [types](#option-types) below |
| `type_name` | string | Only with `string`, `int` or `float`, when the tool checks the value with a function or a type of its own: its name (`_attachment`, `Shape`). A hint for a person, never something to parse |
| `metavar` | string | The value's name, as `--help` shows it: `PATH`, `X1,Y1,X2,Y2:CLASS`, or `{pass,drop,raise}` for a choice, which a program reads in `choices` instead. Absent for a flag |
| `value_optional` | bool | Only when `true`: the option may also be typed without a value (`vpipe-track --reid [ATTRIBUTE]`), and `help` tells what it then uses |
| `default` | any JSON value | The value used when the option isn't given, as the tool parsed it: `[0.0, 0.0, 0.0]` for a `per_channel`. Absent when there is none, for a flag, and when it is an empty list or mapping |
| `default_text` | string | Reserved for a default that depends on the run, in words, never with `default`. No tool writes it yet: `help` tells such a default |
| `choices` | array | The values accepted, when they are listed. The help text a tool may have for each value isn't carried |
| `min`, `max` | number | The bounds of a number, both included, when the tool checks them. A bound that is excluded isn't given: `help` tells it. `positive_int` and `fraction` come with theirs |
| `required` | bool | The command fails without it |
| `repeatable` | bool | It may be given several times, and the values add up (`--roi`, `--draw`, `--attach`) |
| `requires` | array of names | Options it needs (`--width` needs `--height`). Absent when it needs none |
| `conflicts` | array of names | Options it can't go with (`--loop` with `--rtsp`), listed on both. Absent when there is none. The options of one [group](#a-group) aren't repeated here |
| `help` | string | The help text of `--help` |

`requires`, `conflicts` and the groups tell what the tool's parser checks. A plugin checks the options that don't go together after it parsed them (`from_args`), so it describes none of that: a program learns it from `help`, or from the usage error (status 2, the message on `stderr`).

`help` may quote the machine, such as the models folder. A program shows it, and never compares it.

### Option types

A consumer that meets a type it doesn't know treats it as `string`.

| `type` | Value on the command line | Comes from |
| :--- | :--- | :--- |
| `flag` | None: present or absent | clap `bool`, argparse `store_true` |
| `string` | Any text | clap `String`, argparse default |
| `int` | An integer | clap integers, argparse `int` |
| `float` | A number | clap `f64`, argparse `float` |
| `path` | A file or a folder | clap `PathBuf`, argparse `Path` |
| `choice` | One of `choices` | clap `ValueEnum`, argparse `choices` |
| `positive_int` | An integer of at least 1 | `vpipe.args.positive_int` |
| `fraction` | A number from 0 to 1 | `vpipe.args.fraction` |
| `name_list` | Comma-separated names | `vpipe.args.name_list` |
| `per_channel` | `R,G,B`, or one number | `vpipe.args.per_channel` |
| `attribute_name` | The name of a detection's attribute | `vpipe.args.attribute_name` |
| `model` | A path, or a file name in the [models folder](#what-already-holds) | `vpipe.model_arg` |

**A number is an `int` or a `float`**, with the bounds the tool checks, even when it checks them with a function of its own, which `type_name` then names: `vpipe-track --max-age` is a `float` with `min` 0 and the `type_name` `_non_negative`. `string` with a `type_name` is for a value with a syntax of its own, such as `CHILD:PARENT[,PARENT...]`, which `metavar` and `help` tell. The tools and the official plugins hold to this. A third-party plugin's function that the SDK can't tell the result of comes out as a `string`.

### A group

`{"id": "input", "options": ["video", "rtsp", "device", "lavfi"], "required": true, "multiple": false}`: exactly one of the four inputs of `vpipe-source`. `required` says that at least one must be given, `multiple` that several may be. `id` is the name the tool gives the group. A plugin's groups have none: their `id` is their options, joined with `|` (`"video|rtsp"`).

### A model's classes

A plugin given a model along with `--describe` adds what it reads in that model, so that a program can offer its classes without parsing ONNX:

```bash
vpipe-detect --describe --onnx yolo26n.onnx
```

```json
{"interface": 1, "name": "vpipe-detect", "...": "...",
 "model": {"onnx": "/home/me/.local/share/vpipe/models/yolo26n.onnx", "classes": ["person", "bicycle", "car"]}}
```

`onnx` is the file the plugin would load: the path given, or the file found in the models folder. `classes` is in the order of the model's class numbers, as `vpipe.class_names` gives them with `--labels` taken into account, and `[]` when the model has no names. A class without a name, among others that have one, is its number as a string (`"3"`).

A model that can't be found or read is a usage error, with status 2, as without `--describe`. Only the metadata is read: the model isn't loaded or compiled, so a file that isn't a model the plugin can run may still be described, and fail when the plugin starts.

### The cameras of the machine

`vpipe-source --list-devices` prints one JSON object on `stdout`, and exits with status 0. Like `--describe`, it needs no input:

```json
{"interface": 1, "devices": [{"device": "/dev/video0", "name": "USB Live camera"}]}
```

`device` is a value of `--device`, and `name` what the system calls the camera. They come from ffmpeg, which opens them. A camera in the list may still fail to open: another program may be using it, and most cameras serve one at a time.

---

## `vpipe-probe --json`: measures

With `--json`, `vpipe-probe` writes on `stderr` the same measures as without it, as one JSON object per line. Nothing else changes: lines go through byte for byte, and its exit statuses stay the same.

```bash
vpipe-source --lavfi testsrc2=size=640x480:rate=30 --realtime --frames 90 \
  | vpipe-probe --name src --json | vpipe-sink > /dev/null
```

```json
{"event":"first_line","probe":"src","t_ns":1795854795109884305,"shm_name":"/vpipe_src_40063"}
{"event":"report","probe":"src","t_ns":1795854796109991002,"interval_s":1.0,"lines":30,"fps":30.0,"latency_ms":{"p50":0.02,"max":0.11},"dropped":0,"total":{"lines":30,"dropped":0},"pools":{"/vpipe_src_40063":{"busy":1,"slots":16}}}
{"event":"summary","probe":"src","t_ns":1795854798110120417,"reason":"eof","lines":90,"seconds":3.0,"fps":30.0,"dropped":0,"latency_ms":{"mean":0.02,"max":0.14}}
```

| `event` | When | Keys besides `event`, `probe` (the `--name`, or `null`) and `t_ns` |
| :--- | :--- | :--- |
| `first_line` | At once, when the first line of an arena arrives: once per source in the pipe | `shm_name`, the arena, or `null` for the first line without `memory`. The first one tells a program that the stage before the probe has started producing: its model is built and warmed up. The others, that the frames of each source reached this point |
| `report` | Every `--interval`, from the first line on, even when nothing flows | `interval_s`, the time this report covers; `lines` and `dropped`, in that time; `fps`; `latency_ms` (`p50`, `max`), or `null` when no line of the interval had a `timestamp_ns`; `total` (`lines`, `dropped`), since the start; `pools`, by arena name (`busy`, `slots`) |
| `summary` | Once, before it exits | `reason`: `eof`, `signal`, or `downstream` when the next stage exited; `lines`, `seconds` and `fps` since the first line; `dropped`; `latency_ms` (`mean`, `max`), or `null` |
| `warning` | A line it can't read, an arena it can't map | `message`, and `line`, its number, when it is about one |

The measures are those of the [CLI README](../crates/vpipe-cli/README.md#vpipe-probe): the text reports and the JSON ones come from the same numbers.

---

## `vpipe-tap`: frames on demand

`vpipe-tap` lets a program see the frames going past it. It is a stage that only watches, like `vpipe-probe`: it passes every line on byte for byte, and never retains or releases a slot. It listens on a Unix socket, and sends a client the frames it asks for.

Put it in the pipe itself, after the stage whose results you want to see, like `vpipe-view`:

```bash
vpipe-source --device /dev/video0 --shm /cam \
  | vpipe-detect --onnx yolo26n.onnx \
  | vpipe-tap --socket /tmp/cam.sock \
  | vpipe-sink
```

Each frame it sends comes with its line, as it is at that point: a program draws the results of the stages before the tap over their own frame, and has nothing to pair. A tap before the sink shows the results of every stage, since stages only add to the line. One after each stage shows what each of them did.

A tap sees the frames that reach it: behind a slow stage, those that the stage processed. To watch a source at its own rate meanwhile, put a tap in a branch of its own: `vpipe-tee >(vpipe-tap --socket /tmp/cam.sock | vpipe-sink > /dev/null)`.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--socket PATH` | required | The Unix socket to listen on. A socket file left by a tap that was killed is replaced; one that still has a listener is an error |
| `--name NAME` | — | Sent to the clients, to tell the taps of one pipeline apart |

### What it guarantees

1. **With no client that wants frames, it reads no pixel and parses no line.** It costs one pipe hop.
2. **It never stops reading its input for a client.** Each client has a mailbox of one frame, filled by the stage and emptied by a thread that writes to the socket. A client that is slow, stalled or gone only misses frames.
3. **A frame it sends is the line's frame.** It checks the slot with `check_frame` before and after it reads the pixels, and sends nothing for a stale line.
4. **It reads the pixels before it passes the line on**, and only for the frames a client is ready for: only those lines are delayed, by the time of one copy.
5. **The socket file is removed on every exit path**, and it stops when the next stage exits, like every stage.

### The socket protocol

A stream socket (`SOCK_STREAM`), with file mode `0600`. Several clients may connect. Every message, in both directions, is:

```text
u32 little-endian   header length H, at most 1 MiB
u32 little-endian   payload length P
H bytes             the header: one JSON object, UTF-8
P bytes             the payload: raw bytes, or none
```

**From the tap, on connection:**

```json
{"type": "hello", "interface": 1, "name": "cam", "protocol": "1.1"}
```

**From the client, at any time, and again to change what it gets:**

```json
{"type": "subscribe", "frames": true, "max_width": 640, "max_height": 360, "max_fps": 15, "shm_name": null}
```

| Key | Default | Content |
| :--- | :--- | :--- |
| `frames` | `false` | Send frames. `false` stops them: the client stays connected and costs nothing |
| `max_width`, `max_height` | `null`: the frame's size | The frame is reduced to fit in this size, keeping its proportions, and never enlarged |
| `max_fps` | `null`: every frame | At most this many frames per second, by the tap's clock |
| `shm_name` | `null`: every arena | Only the frames of this arena, when several sources share the pipe |

**From the tap, for each frame sent:**

```json
{"type": "frame", "shm_name": "/cam", "frame_id": 1042, "pts_ns": 34733333333, "timestamp_ns": 1729248000123456,
 "width": 640, "height": 360, "channels": 3, "format": "rgb24", "skipped": 0, "line": {"vpipe_version": "1.1", "...": "..."}}
```

The payload is `width × height × 3` bytes: RGB, rows from top to bottom, without padding. `width` and `height` are the payload's, and `line.memory.shape` still gives the frame's own size. `line` is the whole JSON line. `skipped` counts the frames this client asked for and didn't get since its previous one, because it was still busy with that one. How the frame is reduced (nearest pixel, average) isn't part of the contract.

**Other messages from the tap:**

| Header | When |
| :--- | :--- |
| `{"type": "error", "message": "..."}` | A request it can't read or accept. The connection stays open, and the previous subscription holds |
| `{"type": "end"}` | The end of its input. It then closes the connection |

A client that sends anything but a `subscribe` gets an `error`. A header over 1 MiB closes the connection.

---

## `vpipe-top --json`: the machine

`vpipe-top --json` prints what `vpipe-top` shows as one JSON object per line on `stdout`: one per refresh, or a single one with `--once`.

```json
{"interface": 1, "t_ns": 1795854795109884305, "shm_dir": "/dev/shm",
 "filesystem": {"used_bytes": 78328627, "total_bytes": 8375590912},
 "arenas": [
   {"shm_name": "/vpipe_cam1", "bytes": 44237184, "slots": 16, "busy": 1,
    "width": 1280, "height": 720, "channels": 3, "fps": 25.5,
    "newest": {"frame_id": 101, "age_ms": 12.0},
    "oldest": {"slot": 5, "frame_id": 101, "held_ms": 12.0, "behind": 0},
    "ref_counts": [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "processes": [{"pid": 69973, "command": "vpipe-source --lavfi testsrc2=size=1280x720:rate=25 --realtime --shm /vpipe_cam1"}],
    "stale": false}
 ]}
```

| Key | Content |
| :--- | :--- |
| `filesystem` | The file system of the arena directory |
| `width`, `height`, `channels`, `newest` | From the newest frame's slot header: `null` while the arena has no frame |
| `fps` | How fast the newest `frame_id` grows between two refreshes: `null` on the first object, so always with `--once` |
| `oldest` | The busy slot held the longest, and how many frames came after it (`behind`): `null` when no slot is busy |
| `ref_counts` | One number per slot |
| `processes` | The processes that map the arena, other than `vpipe-top` itself |
| `stale` | No process maps it: its source was killed, and its file can be removed |

---

## What already holds

A program also relies on what vpipe 0.1.0 already documents. These are part of the contract: changing one is a breaking change.

| What | Where it is defined |
| :--- | :--- |
| The JSONL line, its `memory`, `frame_id`, `pts_ns`, `timestamp_ns`, `detections` and `errors` | [The message format](../crates/vpipe-cli/README.md#the-message-format-jsonl) |
| `stdout` carries only lines, logs go to `stderr` | [Rules every stage must follow](../crates/vpipe-cli/README.md#rules-every-stage-must-follow) |
| Stopping a pipeline: `SIGTERM` to each source, which closes its output, drains and removes its arena; every stage then ends at the end of its input | [`vpipe-source`, *Shutdown* and *Signals*](../crates/vpipe-cli/README.md#vpipe-source) |
| Exit statuses: 0 at the end of the input, 1 when a line failed or the next stage exited, 2 for a usage error, 130 after `SIGINT` in a plugin or `vpipe-probe` | Each tool's section, and [Stopping](../python/vpipe/README.md#stopping) |
| `--shm NAME` names a source's arena, and a source refuses a name whose file exists | [`vpipe-source`](../crates/vpipe-cli/README.md#vpipe-source) |
| The `calibration.json` that `vpipe-track --calibration` reads: `sensors`, each with its `id` (the arena's name, without its `/`), `attributes`, `rois`, and its matrices or its `homography`, from the floor in meters to the image | [Tracking on the floor](../plugins/vpipe-track/README.md#tracking-on-the-floor) |
| `--version` prints `NAME VERSION (protocol P, layout L)`, or `NAME VERSION (vpipe V, protocol P)` for a plugin | [The message format](../crates/vpipe-cli/README.md#the-message-format-jsonl) |
| `VPIPE_SHM_DIR`: where the arenas live. `VPIPE_MODELS`: the models folder, `vpipe/models` in `$XDG_DATA_HOME` (`~/.local/share`) without it | [Shared memory](../crates/vpipe-cli/README.md#shared-memory), [Models](../python/vpipe/README.md#models) |
| `DEV` picks Tinygrad's device, and Tinygrad's own variables, such as `JITBEAM`, reach every plugin unchanged | [Run a model](../plugins/README.md#run-a-model) |
| A plugin builds and warms up its model before it reads its first line | [Run a model](../plugins/README.md#run-a-model) |

### One arena folder per run

A calibration names the arenas after the cameras, so two runs of one pipeline would ask for the same names, and a source that was killed leaves a file that refuses its next start. A program avoids both by giving each run a folder of its own as `VPIPE_SHM_DIR`, the same for every stage. It creates that folder first, in the default one (`/dev/shm` on Linux): no tool does. Once no process of the run is left, it removes the folder, with the arenas that a killed source left in it. `vpipe-top` shows the arenas of a run when it is given the same `VPIPE_SHM_DIR`.

### Compiling a pipeline before it runs

A plugin compiles its model when it starts, in about half a minute. With `JITBEAM` set, Tinygrad first searches the fastest kernels, by timing them on the device, for up to half an hour per model. Both are cached on disk. A program can spend that time before the pipeline is put to work, without its sources: a plugin compiles before it reads a line, and exits at the end of its input.

1. For each stage that takes an option of type `model`, it runs the stage's command alone, with the options and the environment it will run with (`DEV`, `JITBEAM`), and an empty `stdin`:

   ```bash
   JITBEAM=2 vpipe-detect --onnx yolo26n.onnx < /dev/null
   ```

   Status 0 means compiled. Another status is the failure that the pipeline would have had, with the reason on `stderr`.
2. It runs them **one after the other**. Together, they would time their kernels against each other, and keep the wrong ones.
3. It starts the pipeline, with the same environment, models and options. Each plugin finds its kernels in the cache, but still loads its model and prepares it: a pipeline of two or three models takes about a minute and a half. A stage has started when the probe after it writes its first `first_line`.

One thing is left for the first frame: the resize from the frame's size to the model's, a kernel or two.

**Several sources.** `vpipe-detect` runs a model exported with a variable batch on one frame of each source at once, and compiles each batch size when it first comes. With several sources, a program gives it their number with `--batch`, or a size that was never compiled could come up while the pipeline runs.

vpipe adds nothing for this: it is the guarantees above, put to use.

---

## Changing this interface

- **This file is the contract.** vpipe's READMEs explain each tool; when they disagree with this file, this file is right and the README has a bug.
- **Golden files** live next to this file, in `interface/` ([`describe/`](./describe), [`tap/`](./tap), …): the output of `--describe` for every tool and official plugin, probe events, `vpipe-top` objects, and tap messages. vpipe's tests produce or check them, and a client copies them to test its own readers without running vpipe. Those of the plugins are written with `VPIPE_MODELS=/models`, since a help text quotes the models folder: a client checks its readers against them, and never compares them with what a tool prints on its machine.
- **A change starts here.** Whoever needs one edits this file first, in vpipe, with the reason. The implementation and the client follow it, never the other way round. An implementation that can't meet a clause stops and says so, instead of drifting from it.
- **Additions keep `interface`**: a new optional key, a new event, a new message type that a client may ignore. Anything else bumps it, and is noted under `[Unreleased]` in `CHANGELOG.md`.
