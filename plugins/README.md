# `plugins/` — Official plugins

Pipeline stages built on the [Python SDK](../python/vpipe/README.md). Each one is a project of its own, built exactly like a plugin of yours (see [Writing a plugin](../python/vpipe/README.md#writing-a-plugin)): a `pyproject.toml` that depends on `vpipe` and declares the command, the package in `src/`, its tests in `tests/`, and a README for the command. Models are ONNX files run by Tinygrad, on the device set by `DEV` (`CUDA`, `METAL`, `AMD`, `CL`, `CPU`, …). When it's unset, Tinygrad picks the best available one: Metal on macOS, a GPU or the CPU on Linux.

| Command | Project | Status | Reads | What it adds |
| :--- | :--- | :--- | :--- | :--- |
| `vpipe-detect` | [`vpipe-detect/`](./vpipe-detect/README.md) | ✅ Available | Frames | `detections[]` from a YOLO model in ONNX: end-to-end, such as YOLO26, or a raw head, through NMS |
| `vpipe-track` | [`vpipe-track/`](./vpipe-track/README.md) | ✅ Available | JSON only | A `track_id` per detection, the same for one object on every frame (ByteTrack) |
| `vpipe-ocr` | [`vpipe-ocr/`](./vpipe-ocr/README.md) | ✅ Available | Frames | The text read inside detections (`attributes.text`), such as license plates |
| `vpipe-count` | [`vpipe-count/`](./vpipe-count/README.md) | ✅ Available | JSON only | `counts`: the tracked objects that crossed the lines, and entered and left the zones, of a TOML file, by class |
| `vpipe-reid` | — | 🚧 Planned | Frames | A Re-ID embedding per detection |

A plugin that reads frames (`process_frame`) goes before `vpipe-sink`, while the slots are held. One that reads only the JSON (`process_meta`) maps no arena, so it goes anywhere, after `vpipe-sink` too. See [Plugins that read only the JSON](../python/vpipe/README.md#plugins-that-read-only-the-json-process_meta).

```text
plugins/
├── vpipe-count/
│   ├── pyproject.toml           # depends on vpipe, declares vpipe-count
│   ├── README.md
│   ├── src/vpipe_count/
│   │   ├── __init__.py          # CountPlugin(VPipePlugin), with process_meta
│   │   ├── __main__.py          # python -m vpipe_count
│   │   ├── counter.py           # the counts of one source
│   │   └── places.py            # the TOML file of lines and zones
│   └── tests/
│       ├── test_count.py
│       └── test_places.py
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
└── vpipe-track/
    ├── pyproject.toml           # depends on vpipe and SciPy, declares vpipe-track
    ├── README.md
    ├── src/vpipe_track/
    │   ├── __init__.py          # TrackPlugin(VPipePlugin), with process_meta
    │   ├── __main__.py          # python -m vpipe_track
    │   └── bytetrack.py         # the tracker, which knows nothing of vpipe
    └── tests/
        ├── test_bytetrack.py
        └── test_track.py
```

Living in vpipe's repository makes two differences with a plugin of yours:

- **vpipe comes from this checkout.** The plugins are members of the uv workspace that the repository's `pyproject.toml` declares, and take `vpipe = { workspace = true }` instead of a Git source. `uv sync --dev` installs them in the development environment, editable: run them with `uv run vpipe-detect ...`, or put `.venv/bin` on your `PATH`.
- **Their tests run with vpipe's.** They import what they share with vpipe's tests from the repository's [`tests/helpers.py`](../tests/helpers.py) (test arena names, Tinygrad devices, tiny ONNX detectors), and `uv run invoke test` runs them. The pipelines that run their commands are in the repository's [`tests/`](../tests), one file per command (`test_vpipe_detect.py`, `test_vpipe_ocr.py`, `test_vpipe_track.py`, `test_vpipe_count.py`).

`./install.sh --plugins` installs each one as you would install yours, with `uv tool install plugins/<name>`: in an environment of its own, with its command linked into `~/.local/bin` (`<prefix>/bin`), next to the `vpipe-*` tools. vpipe and the plugins go into these environments as wheels built from this checkout, not as links to it, so run `./install.sh --plugins` again after a `git pull`: it rebuilds them.

---

## Writing your own

A plugin doesn't need to live in this repository. [Writing a plugin](../python/vpipe/README.md#writing-a-plugin), in the SDK README, builds one as a project of its own, with the same layout as these, and installs its command next to them.
