# Forklift tracking — One id per object across overlapping warehouse cameras

![The three cameras in a column, each box in the color of its id, beside the warehouse's map with the forklift #3 and the person #1; the forklift drives into the dark loading bay, is drawn hollow while no camera detects it, and comes out with its id](demo.gif)

*`REVIEW=review.mp4 ./track.sh`, at 4× speed: the forklift `#3` keeps its id through the loading bay (`unseen`), where no camera detects it.*

Tracks the forklifts and the people that three overlapping cameras of a warehouse see, **on the floor**: each object gets one id, the same in every camera, and its place in meters. The forklift drives out of the room into a dark loading bay, where no camera detects it, turns back and comes out with its id. The scene comes from NVIDIA's public [PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) dataset: synthetic warehouse videos, with each camera's calibration and a map of the floor.

```mermaid
flowchart LR
    S0["vpipe-source<br/>Camera_0000"] --> D1
    S1["vpipe-source<br/>Camera_0001"] --> D1
    S2["vpipe-source<br/>Camera_0002"] --> D1["vpipe-detect<br/>yolo26n.onnx:<br/>people"]
    D1 --> D2["vpipe-detect<br/>forklift_yolov8m.onnx:<br/>forklifts"]
    D2 --> TRACK["vpipe-track --calibration<br/>calibration.json: each box on the floor,<br/>one floor tracker for all cameras"]
    TRACK --> VIEW["vpipe-view<br/>labels end with the track_id"]
    VIEW --> SINK["vpipe-sink"]
```

Each source writes to an arena named after its camera in the scene's `calibration.json` (`/Camera_0000`): that's how [`vpipe-track --calibration`](../../plugins/vpipe-track/README.md#tracking-on-the-floor) knows which camera a frame comes from.

## Run it

It needs the `vpipe-*` tools and the official plugins (`./install.sh --plugins`, see [Install](../../README.md#install)), which bring `uv`, then `curl` and `ffmpeg`. `get-models.sh` downloads the scene and the forklift detector's weights; both detectors are exported to ONNX with Ultralytics, and `get-models.sh` prints the commands for the ones that are missing.

```bash
./get-models.sh                  # data/: 65 s of 3 cameras, calibration.json, map.png
./track.sh                       # a window per camera; stdout prints the lines of vpipe-sink
REVIEW=review.mp4 ./track.sh     # no window: a video to check the ids, see below
```

Each detection of a forklift or a person gets `"world": [x, y]`, in meters in the scene's frame, and a `track_id` that every camera shares, which `vpipe-view` shows in its label. `FPS` (default 5) sets the frame rate each camera is read at.

**The first run takes about 25 minutes before its first frame.** `track.sh` sets Tinygrad's `JITBEAM=2`: it searches the fastest GPU kernels of each model, and caches them for the next runs, which start in about a minute. Without it (`JITBEAM=0 ./track.sh`), the forklift detector runs at about 7 frames per second, a third of what the 3 cameras at 5 fps need.

### Checking the ids

`REVIEW=FILE ./track.sh` shows no window, and at the end, [`review.py`](./review.py) writes `FILE`, at the original speed: the three cameras in a column, top to bottom in their order on the map, each box in the color of its id, and beside them the scene's `map.png`, with the cameras (magenta) and the last 5 s of each id. The floor where no camera detects objects is darker. It draws from the video files, since the lines hold no pixels. It also prints on `stderr` when each camera saw each id.

```text
forklift #3: /Camera_0001 1.4–64.8 s, /Camera_0000 1.6–64.8 s, /Camera_0002 2.4–64.8 s   # the moving forklift
person #1: /Camera_0000 0.2–64.8 s, /Camera_0002 0.2–64.8 s, /Camera_0001 20.6–64.0 s     # the person
```

An id that no camera has seen for over a second is drawn where it was last seen, hollow, with the time it has been unseen: `forklift #3  unseen 6 s`, while the forklift is in the loading bay.

## Results

The dataset's ground truth gives each object's place and its box in each camera: each box that `vpipe-track` labels is matched to an object by its overlap in its camera.

| Object | Ids | Place on the floor |
| :--- | :--- | :--- |
| The moving forklift | `#3` on 510 of its 541 boxes, from 1.6 s to the end: through the loading bay (19.8 to 36.8 s unseen, but for a second at 34 s), and through the corner where it starts (55.6 to 61.2 s unseen, out of every frame). A second id lives 0.4 s at 2 s, before it's joined to `#3`, and the parked forklift's id takes it for one frame. From 53 s, a third id (`#5`) takes 17 of its boxes, in turns with `#3`, and isn't joined to it | 0.68 m from its center, on average |
| The person | `#1` on 663 of their 668 boxes, from 0.2 s to the end, in 3 cameras | 0.17 m |
| The parked forklift | `#2` on 323 of its 325 boxes, seen by `Camera_0002` only, cut by its frame's edge | 1.56 m |
| The parked pallet truck | Not detected | — |

The example's own script, `fuse.py`, tracked on the floor before `vpipe-track` did, with the same settings: on the same detections, it gives the same ids.

On an RTX 2070 (`DEV=CUDA`), the two detectors handle 3 cameras at 5 fps each in real time: about 21 frames per second together. The first run takes about 25 minutes more, while Tinygrad searches the forklift detector's kernels; the next ones start in about a minute.

## How it works

**The cameras.** The scene's `calibration.json` gives each camera its intrinsic and extrinsic matrices, in one world frame in meters, with no lens distortion: `vpipe-track` uses them as they are. The same file places the map: a point `(x, y)` is at pixel `((x + tx) · k, H − (y + ty) · k)` of `map.png`, where `k` is `scaleFactor`, `(tx, ty)` is `translationToGlobalCoordinates`, and `H` is the map's height.

**A detection's place on the floor.** The cameras look down at the room from about 3.2 m, at an angle, so a box shows its object from the side. `vpipe-track` casts the center of the box on the plane at half the height of its class (`--height`: 2 m for a forklift, 1.8 m for a person). On the dataset's own boxes, this lands 0.39 m from the forklift's true center on average, and 0.09 m from a person's. The bottom of the box, cast on the floor, lands 0.73 m away: it is the forklift's nearest edge, not its center.

**Tracking on the floor, not in the images.** One constant-velocity Kalman filter per object, in meters, which every camera's frames update: an object that three cameras see is one track. A detection only matches the tracks of its class, and two detections of a class closer than 0.8 m in one frame are one object. A detection matches a track when it is within 1.5 m of it, or within 3.7 standard deviations of where the track was predicted. The Hungarian algorithm assigns the pairs, by their negative log-likelihood, after the gate. A track gets its id on its 3rd detection. The lines of the three cameras are taken in the order of `pts_ns`, the time in each video.

**How far a detection can be trusted.** Each class has its own standard deviation on the floor (`--sigma`): 0.3 m for a person, and 0.8 m for a forklift, whose box holds its forks or not. Against the ground truth, each camera places the forklift 0.7 to 0.8 m from its center, with no bias, and two cameras place it up to 2.3 m apart. A box cut by its frame's edge has its center pulled into the frame: it counts three times less (`--cut-noise`). It still keeps its track alive, but barely moves it.

**One track per object.** When two cameras place an object apart, the second camera's first detections can start a track of their own, which that camera then keeps feeding. Two tracks of a class that stay within 2.5 standard deviations of each other for 0.5 s (`--join`) become one: the older one is kept.

**Where no camera detects.** A track ends after 2 s in which a camera should have detected it but didn't. Where no camera can, it keeps moving at its last velocity, its uncertainty grows, and it waits up to 30 s for a camera to find it again. A camera should detect a track when all of the floor where the track may be (2 standard deviations around it, plus its class's standard deviation) is in the camera's frame, away from its edges (`--margin`, 5%), and in the `--floor` areas. `track.sh` gives the room and the entrance of the loading bay: deeper in the bay, the forklift is too dark to detect, though a camera sees it. So a track that was last seen cut by an edge, and is uncertain, isn't dropped because no camera finds it where it was predicted.

## Limits

- **Look-alike objects in a blind zone.** A track that comes out of a blind zone takes the detection that best fits it. With one forklift in the bay, that's right. With two alike, nothing in the images tells them apart.
- **The detectors.** The forklift detector was trained on photos of real forklifts: it finds this synthetic forklift in about 3 frames out of 4 in the room, and the parked one in one camera only. No detector here finds the hand pallet truck. The person detector misses a person who is cut by a frame's edge.
- **Synthetic, and short.** 65 s of a rendered scene, with one forklift that moves: the parameters are set on it alone.
- **Joining tracks.** Two objects of one class that stay within 2.5 standard deviations of each other for 0.5 s (0.75 m for people) become one track: two people walking side by side would lose one id.
- **`vpipe-view --out`** records one arena, and exits with status 1 when lines of the other two pass through. `REVIEW=FILE` is the way to record the three cameras.

## What may become generic

This example was made to reproduce a private two-camera project, and to find what vpipe needed for it. Its floor tracking is now `vpipe-track --calibration`: floor coordinates from a calibration in NVIDIA's format, Kalman filters in meters, a standard deviation per class, boxes cut by a frame's edge, tracks joined across cameras, blind zones, and the cameras' lines taken in time order. What's left:

1. **Joining a track that a camera keeps feeding.** From 53 s, two tracks share the moving forklift, each fed by its own cameras, and stay apart for longer than `--join` allows them to merge.
2. **`vpipe-view` with several arenas.** `--out` records one arena, and exits with status 1 when lines of the other two pass through.

## Models and data

`get-models.sh` downloads them from their authors. None is part of vpipe, and each keeps its own license:

| File | What it is | Source | License |
| :--- | :--- | :--- | :--- |
| `yolo26n.onnx` | YOLO26n trained on COCO's 80 classes, end-to-end `(1, 300, 6)`. Exported by you: `get-models.sh` prints the command | [Ultralytics](https://docs.ultralytics.com/models/yolo26/) | AGPL-3.0 |
| `forklift_yolov8m.onnx` | YOLOv8m trained on photos of forklifts, classes `forklift` and `person`, a raw head `(1, 6, 8400)`. Exported by you from `forklift_yolov8m.pt`, which `get-models.sh` downloads | [keremberke/yolov8m-forklift-detection](https://huggingface.co/keremberke/yolov8m-forklift-detection), trained on [forklift-object-detection](https://huggingface.co/datasets/keremberke/forklift-object-detection) | None stated for the weights; the dataset is CC BY 4.0, and Ultralytics is AGPL-3.0 |
| `data/Camera_000{0,1,2}.mp4` | The first 65 s of the three cameras of `MTMC_Tracking_2026/train/Warehouse_018`, 1920×1080 at 30 fps | [nvidia/PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) | CC BY 4.0 |
| `data/calibration.json`, `data/map.png` | The scene's calibration and map | The same | CC BY 4.0 |

The files are pinned to a commit, so that the example keeps giving the same ids. `VPIPE_MODELS` changes the models folder.
