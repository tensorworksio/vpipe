# Changelog

What changes in each release of vpipe: the tools, the Python SDK and the official plugins, which share one version.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). While the version is 0.x:
- a **minor** release (0.2.0) may break something: the protocol, the arena layout, the SDK's API or a tool's options;
- a **patch** release (0.1.1) never does.

Each release starts with the protocol (`vpipe_version` in the JSON lines) and the arena layout (`LAYOUT_VERSION`) it speaks. Stages of different releases can share a pipeline when both match: `--version` prints them for every tool and plugin.

## [Unreleased]

### Tools
- `vpipe-tap` sends the frames going past it, each with its JSON line, to the programs that ask for them on a Unix socket: a page that shows a running pipeline, for instance. It never slows the pipeline down, and with nobody watching it reads no pixel. [`INTERFACE.md`](./INTERFACE.md#vpipe-tap-frames-on-demand) defines its messages.
- `--describe`, on every tool: what the tool is and every option it takes, as one JSON object on `stdout`, for the programs that drive vpipe. [`INTERFACE.md`](./INTERFACE.md) defines it, and `tests/fixtures/interface/describe/` holds what each tool prints.

### Python SDK (`vpipe`)
- `--describe`, on every plugin started with `VPipePlugin.main()`, read from its `argparse` parser: the options of `add_arguments`, with the types of `vpipe.args` and `vpipe.model_arg` by their names. With `--onnx` (and `--labels`), it adds the model's class names, read from the file's metadata without loading the model. A plugin can no longer have a `--describe` option of its own.
- `vpipe.LAYOUT_VERSION`: the arena layout of this build.

### Plugins
- `tests/fixtures/interface/describe/` holds what each official plugin prints with `--describe`.

## [0.1.0] - 2026-11-28

Protocol 1.1 · Layout 1

The first release.

### Tools
- `vpipe-source` decodes a webcam, a video file, an RTSP stream or an ffmpeg test pattern into shared memory, and prints one JSON line per frame.
- `vpipe-sink` ends a pipeline: it releases each line's slot, then prints the line unchanged.
- `vpipe-tee` copies each line to several branches, each holding its own reference to the frame.
- `vpipe-probe` reports the frame rate, the latency, the dropped frames and the pool's occupancy.
- `vpipe-view` shows the frames with their detections drawn, in an ffplay window, or records them with ffmpeg.
- `vpipe-top` shows every arena from outside the pipelines: its busy slots, frame rate and processes, and the slot held longest.
- A line whose slot was released and refilled is refused by every stage, which never releases or retains that slot.

### Python SDK (`vpipe`)
- `VPipePlugin`: a plugin reads the frames (`process_frame`, or `process_frames` for batches) or only the JSON (`process_meta`), with zero-copy NumPy views of shared memory.
- The command line: `--on-error`, `--version`, and options declared with `add_arguments` and the types of `vpipe.args`.
- `vpipe.tensor_bridge` builds Tinygrad model inputs on the device, and `vpipe.crop_model.CropModel` runs ONNX models on crops of detections, in batches.
- Models are found by name in the models folder (`vpipe.models`).

### Plugins
- `vpipe-detect`: detections from a YOLO model in ONNX, end-to-end (YOLO26) or with NMS (YOLOv8, YOLO11), with batches across cameras.
- `vpipe-track`: a `track_id` per detection with ByteTrack, or the same id in every camera with a calibration, with each object's place on the floor and Re-ID.
- `vpipe-ocr`: the text inside detections, such as license plates.
- `vpipe-classify`: a label for detections, or for fixed regions of the frame.
- `vpipe-reid`: a Re-ID embedding per detection.

### Examples
- Car counting, ALPR, red light, forklift tracking across three cameras, and people tracking across four.

[Unreleased]: https://github.com/tensorworksio/vpipe/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/tensorworksio/vpipe/releases/tag/v0.1.0
