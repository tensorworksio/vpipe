# `examples/` — Use cases, from start to end

Each example solves one problem with vpipe's generic stages and downloaded models, on a public video. A script runs the pipeline, and the example's README explains each choice, shows what comes out, and says where it falls short. Start with car counting: it's the simplest, and the others build on its ideas.

| Example | What it does | What it shows | Downloads | First start |
| :--- | :--- | :--- | :--- | :--- |
| [Car counting](./car-counting/README.md) | Counts the vehicles that cross a line, in each direction | Tracking, drawing a line with `vpipe-view --draw`, and a script plus `jq` after the sink | A 10 s video | ~30 s |
| [ALPR](./alpr/README.md) | Reads the license plate of each vehicle | Two detectors in a row, attaching each plate to its vehicle, OCR, and keeping the best read over the frames with `jq` | The same video, a plate detector and an OCR model | ~30 s |
| [Red light](./red-light/README.md) | Reports the vehicles that cross a stop line on red, with their plate | Classifying a fixed region of the frame (`vpipe-classify --roi`), and the state of the light in each event | A 27 s video, a light classifier, and ALPR's models | ~30 s |
| [Forklift tracking](./forklift-tracking/README.md) | Gives each forklift and person one id across three overlapping cameras | Several cameras in one pipeline, batches of frames, and tracking on the floor with a calibration | 65 s of 3 cameras, their calibration, a forklift detector | ~30 min the first time, then ~1.5 min |
| [People tracking](./people-tracking/README.md) | Gives each of 24 people one id across four cameras, by place and by look | Re-ID embeddings, and how they help a tracker in a crowd | 120 s of 4 cameras, their calibration, a Re-ID model | Over 30 min the first time, then ~1.5 min |

**First start** is the time before the first frame, on an RTX 2070. Every model compiles when its stage starts. The two tracking examples also search the fastest GPU kernels of their models on their first run (Tinygrad's `JITBEAM=2`), which takes about half an hour, and cache them for the next runs. `JITBEAM=0` turns the search off, at the cost of speed.

## Before you start

Every example needs:

1. **The `vpipe-*` tools and the official plugins**: `./install.sh --plugins`, from the repository's root (see [Install](../README.md#install)). It brings `uv`, which the scripts use to run their Python.
2. **`curl`**, for `get-models.sh`, and the tools that the example's README lists (`jq`, `unzip`, `ffmpeg`).
3. **A detector exported with Ultralytics**: `yolo26n.onnx` (`yolo26n_dynamic.onnx` for forklift tracking), in vpipe's models folder, as in the [Quick start](../README.md#4-detect-objects). Ultralytics' models are AGPL-3.0, and their export needs PyTorch, so no script downloads them: `get-models.sh` checks that the file is there, and prints the command that makes it otherwise.

## How an example is made

```text
car-counting/
├── README.md        # the use case: run it, what you get, how it works, results, models
├── get-models.sh    # downloads the video and the models
├── count.sh         # the pipeline
├── cars.toml        # the example's own settings: where the line is
├── events.py        # reads the stream after vpipe-sink
└── demo.gif         # what it looks like
```

- **`get-models.sh`** puts the models into vpipe's models folder (`~/.local/share/vpipe/models`, or `$VPIPE_MODELS`), where `--onnx NAME` finds them, and the videos next to the script. Each download is pinned to a commit or a version, so the example keeps giving the same results, and files already there are kept.
- **The script** runs the pipeline. Its README lists its options: most pass what follows the input to `vpipe-view`, so `--out FILE` records a video instead of showing a window.
- **What reads the stream after `vpipe-sink`** (counting, rules, alerts, a review video) is a script of the example (`events.py`, `review.py`) or a `jq` recipe, never a plugin: the frames are gone by then, but every field of their lines is still there.
- **Each example stands alone.** One that needs a script of another holds a copy of it: `red-light/events.py` is car counting's, with an option of its own.

To build your own, copy the example closest to your use case, then change its video, its settings and its stages. If it needs a stage that doesn't exist, [write a plugin](../plugins/README.md#write-your-first-plugin).
