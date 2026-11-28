# People tracking — One id per person across four cameras, with how they look

![Four cameras of a warehouse in a column, each box in the color of its person's id, beside the floor in meters with each id's trail; 24 people walk between shelves, cross and walk side by side](demo.gif)

*`REVIEW=review.mp4 ./track.sh`, from 20 s to 100 s at 4× speed: each color is one id, the same in every camera.*

Tracks the people that four overlapping cameras of a warehouse see, **on the floor**, with **how they look**: each person gets one id, the same in every camera, and their place in meters. `vpipe-reid` gives each person's box a Re-ID embedding, and `vpipe-track --reid` compares them, so that two people who cross or walk side by side keep their own ids. The scene comes from NVIDIA's public [PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) dataset (`MTMC_Tracking_2024`, `scene_046`): synthetic videos of 24 people walking between shelves, with each camera's calibration and each person's place and boxes.

```mermaid
flowchart LR
    S0["vpipe-source<br/>Camera_0406"] --> D
    S1["vpipe-source<br/>Camera_0407"] --> D
    S2["vpipe-source<br/>Camera_0408"] --> D
    S3["vpipe-source<br/>Camera_0409"] --> D["vpipe-detect<br/>yolo26n.onnx: people"]
    D --> R["vpipe-reid<br/>NVIDIA's ReIdentificationNet:<br/>attributes.reid, 256 values"]
    R --> TRACK["vpipe-track --calibration --reid<br/>each box on the floor, one tracker<br/>for all cameras, compared by look"]
    TRACK --> VIEW["vpipe-view<br/>labels end with the track_id"]
    VIEW --> SINK["vpipe-sink"]
```

Each source writes to an arena named after its camera in the scene's `calibration.json` (`/Camera_0406`): that's how [`vpipe-track --calibration`](../../plugins/vpipe-track/README.md#tracking-on-the-floor) knows which camera a frame comes from.

## Run it

First, set up what every example needs: see [Before you start](../README.md#before-you-start). This one also needs `ffmpeg`. `get-models.sh` downloads the first 2 minutes of the four cameras and their calibration, and NVIDIA's Re-ID model from NGC, checked against its published digest. The person detector, `yolo26n.onnx`, is exported with Ultralytics: `get-models.sh` prints the command when it is missing.

```bash
./get-models.sh                  # data/: 120 s of 4 cameras, calibration.json
./track.sh                       # a window per camera; stdout prints the lines of vpipe-sink
REVIEW=review.mp4 ./track.sh     # no window: a video to check the ids, see below
REID=0 REVIEW=plain.mp4 ./track.sh   # the same, tracked by place alone, to compare
```

`FPS` (default 5) sets the frame rate each camera is read at.

**The first run takes over half an hour before it gets going.** `track.sh` sets Tinygrad's `JITBEAM=2`: it searches the fastest GPU kernels of each model, mostly of the Re-ID model for each of its batch sizes (1, 2, 4 and 8 people at once), and caches them for the next runs, which start in about a minute and a half. Without it (`JITBEAM=0 ./track.sh`), the Re-ID model takes 13.5 ms per person instead of 2.9.

## What you get

Each person's detection gets `"world": [x, y]`, in meters in the scene's frame, a `track_id` that every camera shares, which `vpipe-view` shows in its label, and its embedding in `attributes.reid`.

### Checking the ids

`REVIEW=FILE ./track.sh` shows no window, and at the end, [`review.py`](./review.py) writes `FILE`, at the original speed: the four cameras in a column, each box in the color of its id, and beside them the floor, a grid with a line every meter, with the cameras (magenta) and the last 5 s of each id. The scene has no map. It draws from the video files, since the lines hold no pixels. It also prints on `stderr` when each camera saw each id.

```text
person #2: /Camera_0409 0.0–99.6 s, /Camera_0406 0.2–26.4 s, /Camera_0408 0.2–93.2 s
person #5: /Camera_0406 0.2–73.4 s, /Camera_0407 0.2–69.8 s, /Camera_0409 11.0–84.6 s, /Camera_0408 20.2–75.6 s
```

An id that no camera has seen for over a second is drawn where it was last seen, hollow, with the time it has been unseen.

## How it works

The stages are generic: the example only chooses their options.

| Stage | Option | Why |
| :--- | :--- | :--- |
| `vpipe-source`, four times | `--shm /Camera_0406` … `--fps 5` | One arena per camera, named after the camera in `calibration.json`, read at 5 frames per second (`FPS`) |
| `vpipe-detect` | `--onnx yolo26n.onnx --classes person` | Boxes the people on each frame |
| `vpipe-reid` | `--onnx resnet50_market1501_aicity156.onnx --on person` | Gives each person's box an embedding of 256 values, `attributes.reid`: the people of a frame run in one batch |
| `vpipe-track` | `--calibration calibration.json --height person=1.8 --sigma person=0.3` | Casts the center of each box on the plane at half a person's height, and tracks the people there, in meters, with one tracker for the four cameras. A person's place on the floor is trusted within 0.3 m |
| `vpipe-track` | `--reid` | Compares the embeddings too: see below. `REID=0` leaves out `vpipe-reid` and this option |
| `vpipe-view` | | One window per camera, each person's `track_id` in their label. With `REVIEW=FILE`, `review.py` writes a video after `vpipe-sink` instead |

**How the look helps.** With `--reid`, each track keeps the average look of its person, from the embeddings of their boxes. A detection costs more to match to a track it looks less like. Two detections closer than 0.8 m on one frame stay two people when they look different (a similarity under 0.7, `--reid-thresh`), and a track that ended is kept for 60 s (`--reid-age`): a person who comes back takes back their id. See [Appearance (Re-ID)](../../plugins/vpipe-track/README.md#appearance-re-id).

**One pipe for four cameras.** `track.sh` starts the four sources in a subshell, which becomes the last one (`exec`). `vpipe-track` keeps its last lines until the end of its input, and a source waits for its slots before it exits: a subshell that kept the pipe open itself would never let the input end.

## Results

The dataset's ground truth gives each person's boxes in each camera, with one id per person across the cameras: each box that `vpipe-track` labels is matched to a person by its overlap in its camera (IoU ≥ 0.5). Over the 2 minutes, at 5 fps, the four cameras see 15,808 boxes of the 24 people; `yolo26n` finds 82% of them.

| | By place alone (`REID=0`) | With Re-ID |
| :--- | :--- | :--- |
| IDF1: the share of boxes that get their person's id, one id per person | 0.44 | 0.49 |
| Id switches: a person's id changes from one box to the next | 632 | 232 |
| Ids given to the 24 people | 48 | 35 |

With perfect ids on these detections, IDF1 would be 0.86: the boxes that `yolo26n` misses can't get an id.

Neither more frames (10 fps: IDF1 0.42 by place, 0.49 with Re-ID) nor tracking each camera on its own with ByteTrack (IDF1 0.29 to 0.49 per camera, which splits each person into several ids) does better here.

On an RTX 2070 (`DEV=CUDA`), the pipeline handles the four cameras at 8 fps each in real time, about 32 frames per second with 5 to 10 people per frame: `yolo26n` frame by frame, and the Re-ID model on each frame's people in one batch.

## Limits

Re-ID removes most switches between neighbors, but a crowd stays hard on the floor:

- **A person hidden behind another.** In one camera, the box of a person half hidden by someone in front lands 0.5 to 1 m off on the floor, or a box covers two people: such a box can start a track of its own, which then takes a neighbor's id for a few frames. Its embedding mixes both people, so the look can't tell either.
- **People close together.** Two detections of a frame closer than 0.8 m on the floor are one object unless they look different (`--reid-thresh`, 0.7): two people dressed alike, side by side, still share an id.
- **The model's training.** NVIDIA's model was trained on people of the AI City Challenge 2023, most of them synthetic like these: on this scene, it finds the right person among the others 94% of the time in another camera at the same moment, and 83 to 89% a minute later. On real cameras, expect less.

## Models and data

`get-models.sh` downloads them from their authors, except the person detector. None is part of vpipe, and each keeps its own license:

| File | What it is | Source | License |
| :--- | :--- | :--- | :--- |
| `yolo26n.onnx` | YOLO26n trained on COCO's 80 classes, end-to-end `(1, 300, 6)`. Exported by you, not downloaded: `get-models.sh` prints the command | [Ultralytics](https://docs.ultralytics.com/models/yolo26/) | AGPL-3.0 |
| `resnet50_market1501_aicity156.onnx` | NVIDIA's ReIdentificationNet: a ResNet50 trained on Market-1501 and on the people of the AI City Challenge 2023, a 256×128 crop in, 256 values out. Checked against the SHA-256 that NGC publishes | [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/reidentificationnet), `deployable_v1.2` | NVIDIA's terms on NGC, which marks it "ready for commercial use" |
| `data/Camera_040{6,7,8,9}.mp4` | The first 120 s of four cameras of `MTMC_Tracking_2024/val/scene_046`, copied without re-encoding | [nvidia/PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) | CC BY 4.0 |
| `data/calibration.json` | The scene's calibration | The same | CC BY 4.0 |

The scene's files are pinned to a commit, so that the example keeps giving the same ids. `VPIPE_MODELS` changes the models folder.
