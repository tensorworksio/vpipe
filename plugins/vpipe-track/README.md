# `vpipe-track` — Multi-object tracking with ByteTrack, or on the floor across cameras

Follows each object across frames with [ByteTrack](https://arxiv.org/abs/2110.06864), and gives its detections the same `track_id` on every frame. With a calibration of the cameras, it follows each object **on the floor**, across all the cameras of a pipeline, instead: see [Tracking on the floor](#tracking-on-the-floor). Put it after a detector:

```bash
vpipe-source --video street.mp4 \
  | vpipe-detect --onnx yolo26n.onnx --conf 0.1 \
  | vpipe-track \
  | vpipe-sink | jq -c '[.detections[] | {class, track_id}]'
```

```json
[{"class":"person","track_id":1},{"class":"car","track_id":2},{"class":"car","track_id":null}]
```

It reads the boxes and scores of `detections`, never the pixels, and runs no model: about 1.5 ms per frame for 20 objects, on the CPU. As a plugin that reads only the JSON (`process_meta`), it maps no arena, and a line without `memory`, which belongs to no source, passes on unchanged. A model can't track by itself, since it keeps nothing from one frame to the next: Ultralytics' `model.track()`, for instance, runs its trackers in Python around the model too.

| Field | Content |
| :--- | :--- |
| `track_id` | Added to each detection of a tracked object: an integer, the same on every frame of that object, counting from 1. A detection without a confirmed track has none (a new object on its first frame, a doubtful detection), and loses any `track_id` it came with |
| `world` | With `--calibration` only: the object's place on the floor, `[x, y]` in meters (see [Tracking on the floor](#tracking-on-the-floor)) |
| `parent_track_id` | With `--attach` only: added to a detection that is part of a tracked object, such as a plate in a car, with the object's `track_id`. Any other detection loses the `parent_track_id` it came with |

## Options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--track-thresh S` | 0.5 | Detections scored at least `S` are matched in the first round. Lower ones only extend tracks, in the second |
| `--low-thresh S` | 0.1 | Detections scored at most `S` are ignored |
| `--new-track-thresh S` | 0.6 | Score a detection needs to start a track |
| `--match-thresh C` | 0.8 | Highest cost of a first-round match: `1 − IoU × score` |
| `--track-buffer N` | 30 | Frames a lost object is remembered, to give it back its id when it reappears |
| `--attach CHILD:PARENT[,PARENT...]` | — | Gives each `CHILD` detection the `track_id` of the tracked `PARENT` around it, as its `parent_track_id` (see [Attaching parts to their object](#attaching-parts-to-their-object)). Repeatable |
| `--on-error` | `pass` | See [When a line fails](../../python/vpipe/README.md#when-a-line-fails). A line whose `detections` aren't valid fails, and leaves the tracks as they were |

With `--calibration` (see [Tracking on the floor](#tracking-on-the-floor)), the ByteTrack options and `--track-buffer` don't apply, and these do:

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--calibration FILE` | — | The cameras' `calibration.json`: tracks on the floor, over all the sources, each arena named after its camera |
| `--height CLASS=M[,CLASS=M...]` | required | The classes to track, and their height in meters: a box's center is placed at half of it |
| `--sigma CLASS=M[,CLASS=M...]` | 0.5 for each | How far from the object a camera places it, in meters (a standard deviation) |
| `--floor X1,Y1,X2,Y2` | everywhere | A rectangle of the floor, in meters, where the cameras detect objects. Repeatable |
| `--margin F` | 0.05 | Part of each frame's width and height, along its edges, where objects may be missed |
| `--cut-noise F` | 3 | How many times less a box cut by its frame's edge counts |
| `--join S` | 0.5 | Seconds two close tracks of a class take to become one |
| `--max-age S` | 2 | Seconds a track lasts where a camera should detect it, but doesn't |
| `--blind-age S` | 30 | Seconds a track lasts where no camera detects objects |
| `--accel M` | 1 | How fast the objects change speed, in m/s² (a standard deviation): the larger, the faster the place of a track that isn't detected grows uncertain, and the farther from where it was predicted a camera can find it again |
| `--time FIELD` | `pts_ns` | The time of a frame: `pts_ns` for files that start together, `timestamp_ns` for live cameras |
| `--reid [ATTRIBUTE]` | off | Tracks learn how their objects look, from the detections' Re-ID embeddings in this attribute (`reid`, [`vpipe-reid`](../vpipe-reid/README.md)'s, when no name is given). See [Appearance (Re-ID)](#appearance-re-id) |
| `--reid-weight W` | 10 | With `--reid`: what a match costs per unit of cosine distance between a track's look and a detection's, against the squared standard deviations of their gap on the floor |
| `--reid-thresh S` | 0.7 | With `--reid`: the cosine similarity over which two looks are one object. Under it, close detections or tracks stay apart, and a new track doesn't take an ended one's id |
| `--reid-age S` | 60 | With `--reid`: seconds an ended track can be found again by its look |

The defaults are those of the [reference implementation](https://github.com/ifzhang/ByteTrack) (MIT), which [`bytetrack.py`](./src/vpipe_track/bytetrack.py) ports to NumPy and SciPy.

## How a frame is processed

Each track has a Kalman filter that predicts where its object is now, from its position and speed. The predictions are matched to the detections by IoU (the overlap of the boxes), with an optimal assignment ([SciPy's `linear_sum_assignment`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)), in two rounds:

```mermaid
flowchart TD
    DET["detections of the frame"] --> SPLIT{"score"}
    SPLIT -->|"≥ --track-thresh"| HIGH["confident"]
    SPLIT -->|"between --low-thresh<br/>and --track-thresh"| LOW["doubtful"]
    SPLIT -->|"≤ --low-thresh"| DROP["ignored"]
    TRACKS["every track: predicted to this frame"] --> R1
    HIGH --> R1["round 1: IoU weighted by score"]
    R1 -->|"tracks left that were<br/>matched on the last frame"| R2["round 2: IoU"]
    LOW --> R2
    R2 -->|"still unmatched"| LOST["lost: predicted on,<br/>forgotten after --track-buffer frames"]
    R1 -->|"confident detections left"| NEW["new track when ≥ --new-track-thresh:<br/>its id on its 2nd frame"]
```

The second round is ByteTrack's idea: a doubtful detection that lines up with a track is the same object, blurred or partly hidden, so it keeps the track alive instead of being thrown away. A detection that matches no track only starts one when it is confident.

- **Sources.** Each arena (`memory.shm_name`) has its own tracks, so the same box in two cameras is two objects. Ids are unique across all of them.
- **Skipped frames.** The filters predict one step per frame since the last one, counted with `frame_id`. That count includes the frames that a live source or a busy plugin before it skipped (`--leaky downstream`), so a fast object is still found where it went. `vpipe-track` itself skips none: it reads only the JSON. The still frames that `mpdecimate` removes aren't counted: nothing moved during them. A line without `frame_id` counts as the next frame. When `frame_id` goes back (a source restarted under the same name), the tracks of that arena start over.
- **Classes.** Like the reference, boxes of all classes are matched together: a car that the detector calls a truck on one frame keeps its id. Each detection keeps its own `class`.
- **Doubtful detections need a low `--conf`.** `vpipe-detect` drops detections scored under its `--conf` (0.25 by default). Lower it to 0.1 to give the second round the detections between 0.1 and 0.5: `vpipe-track` keeps them out of new tracks anyway.

## Attaching parts to their object

A plate is part of a car, and a later stage wants to know which one: to report the car with its plate, once per car. `--attach CHILD:PARENT,...` gives each detection of class `CHILD` the `track_id` of the tracked detection of a `PARENT` class that holds the center of its box, as its `parent_track_id`:

```bash
vpipe-source --video street.mp4 \
  | vpipe-detect --onnx yolo26n.onnx --conf 0.1 --classes car,truck,bus,motorcycle \
  | vpipe-detect --onnx alpr_26n.onnx --conf 0.1 \
  | vpipe-track --attach License_Plate:car,truck,bus,motorcycle \
  | vpipe-sink | jq -c '[.detections[] | {class, track_id, parent_track_id}]'
```

```json
[{"class":"car","track_id":3,"parent_track_id":null},{"class":"License_Plate","track_id":8,"parent_track_id":3}]
```

- **The smallest parent.** When several parents hold the child's center (a car seen through a bus's box), the child goes to the smallest one, the closest fit.
- **Only the center.** A plate's box may stick out of its car's box, when the detector cut the car short.
- **On every frame.** Attachments are made anew on each frame, from that frame's boxes: a child keeps no parent from one frame to the next, and has none on a frame where its parent wasn't tracked.
- **A child needn't be tracked.** A plate on its first frame, without a `track_id` yet, already gets its car's.

`--attach` can be repeated, and its parents add up: `--attach License_Plate:car --attach License_Plate:truck` is `--attach License_Plate:car,truck`. `vpipe-view` ends a parent's label with the text read in its children.

## Tracking on the floor

Overlapping cameras of one scene see one object several times, and each camera alone loses it where it can't see. With `--calibration`, `vpipe-track` places each detection **on the floor**, in meters, from the calibration of its camera, and tracks the objects there, over all the cameras at once: an object gets one `track_id`, the same in every camera, and keeps it while it crosses from one camera to another, or where none sees it.

```bash
(
  vpipe-source --video cam0.mp4 --shm /Camera_0000 &
  vpipe-source --video cam1.mp4 --shm /Camera_0001 &
  exec vpipe-source --video cam2.mp4 --shm /Camera_0002
) | vpipe-detect --onnx yolo26n.onnx --classes person \
  | vpipe-track --calibration calibration.json --height person=1.8 \
  | vpipe-sink | jq -c '[.memory.shm_name, [.detections[] | {track_id, world}]]'
```

```json
["/Camera_0001",[{"track_id":1,"world":[2.41,-12.37]}]]
["/Camera_0000",[{"track_id":1,"world":[2.43,-12.35]}]]
```

**The calibration.** `calibration.json` is in the format of NVIDIA Metropolis, that NVIDIA's multi-camera tools and datasets use ([PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces), the AI City Challenge): a list of `sensors`, each a camera with its `id`. Making one is done before vpipe runs, with NVIDIA's tools, OpenCV or by hand. Of each camera, `vpipe-track` reads:

| Key | Content |
| :--- | :--- |
| `intrinsicMatrix`, `extrinsicMatrix` | Its matrices, 3x3 and 3x4 (world to camera), in one world frame in meters, with z up and the floor at z = 0. Lens distortion isn't part of the format: the frames must be undistorted |
| `homography` | Instead of the matrices: from the floor (x, y) to the image, as NVIDIA's calibration tool writes it. It only knows the floor, so the bottom of a box is placed, rather than its center: less precisely, for an object seen from the side |
| `attributes` | `frameWidth` and `frameHeight`: the size of the frames it was calibrated on. Smaller frames (`vpipe-source --width`) are scaled to it |
| `rois` | Optional: the parts of the floor where its detections can be trusted, polygons in meters (`roiCoordinates`) |

**One arena per camera, named after it.** The source of the camera `Camera_0000` writes to the arena `/Camera_0000`: that's how `vpipe-track` knows which camera a frame comes from, with no option to map them. A source without a camera in the file passes on untracked, and says so once.

**Where a detection is.** The cameras of a room look down at an angle, so a box shows its object from the side, and its bottom is the object's nearest edge, not its middle. `vpipe-track` casts the center of the box on the plane at half the height of its class (`--height person=1.8`): the line of sight through a box's center crosses the object near its middle. On the forklift example's synthetic warehouse, this lands 0.09 m from a person's true place on average, and 0.39 m from a forklift's, against 0.73 m for the bottom of its box. Only the classes of `--height` are tracked; the other detections pass on as they are.

**One track per object, for all the cameras.** Each object has a Kalman filter on the floor (position and speed, in meters), which the frames of every camera update, in the order of their times. Each class has its own tracks, and its own standard deviation (`--sigma`): how far from the object a camera places it, 0.3 m for a person, but 0.8 m for a forklift, whose box holds its forks or not. A detection matches a track within 3.7 standard deviations of where the track was predicted, or within 1.5 m; the assignment is optimal, by likelihood. A track gets its `track_id` on its 3rd detection.

- **The order of the frames.** The sources send their frames in any order: one runs ahead of another. A line waits until every source that is sending has a frame waiting too, then the frames go in the order of their times: `pts_ns`, their time in their video, for files that start together, or `timestamp_ns` (`--time timestamp_ns`), when they were read, for live cameras, whose own times start when each one does. A source that sent nothing for 1 s, because it ended or stalled, no longer holds the others back. The lines that wait hold their slots: the sources need a few more slots than the frames they run ahead.
- **Boxes cut by a frame's edge.** The center of a box cut by the edge is pulled into the frame: such a detection counts three times less (`--cut-noise`). It keeps its track alive, but barely moves it.
- **Two cameras that disagree.** When two cameras place an object apart, the second one's first detections can start a track of their own, which that camera then keeps feeding. Two tracks of a class that stay within 2.5 standard deviations of each other for 0.5 s (`--join`) become one: the older one is kept. Two people who walk side by side for that long lose one id, unless their looks tell them apart (`--reid`, see [Appearance (Re-ID)](#appearance-re-id)).
- **Where no camera detects.** A track ends after 2 s (`--max-age`) during which a camera should have detected it, but didn't. A camera should when all of the floor where the track may be (2 standard deviations around it, plus its class's) is in its frame, away from its edges (`--margin`, 5%), on its `rois`, and on the `--floor` rectangles. Elsewhere, the track keeps moving at its last speed, its uncertainty grows (by `--accel`, 1 m/s²: more for objects that brake hard), and it waits up to 30 s (`--blind-age`) for a camera to find it again: a forklift that drives into a dark loading bay comes out with its id. Two objects of a class that both come out of one blind zone can swap their ids: nothing in the boxes tells them apart, but their looks can (`--reid`).

The [forklift example](../../examples/forklift-tracking/README.md) tracks a forklift and a person across three cameras of a public synthetic warehouse, with a video of the cameras beside the floor's map.

### Appearance (Re-ID)

The floor alone can't tell apart two people who walk side by side, cross, or come back after their track ended. With `--reid`, after [`vpipe-reid`](../vpipe-reid/README.md), each track also learns how its object looks, from the Re-ID embeddings of its detections (`attributes.reid`):

```bash
(
  vpipe-source --video cam0.mp4 --shm /Camera_0000 &
  exec vpipe-source --video cam1.mp4 --shm /Camera_0001
) | vpipe-detect --onnx yolo26n.onnx --classes person \
  | vpipe-reid --onnx resnet50_market1501_aicity156.onnx --on person \
  | vpipe-track --calibration calibration.json --height person=1.8 --reid \
  | vpipe-sink
```

- **A track's look.** It is the average of its detections' embeddings, each moving it a tenth of the way, scaled to a length of 1. A box cut by its frame's edge shows part of its object: it is left out.
- **Matching.** A detection costs more to match to a track it looks less like: `--reid-weight` (10) per unit of cosine distance, `1 − similarity`, on top of the squared standard deviations of their gap on the floor. It weighs in, but doesn't forbid a match: a person half hidden by another looks like neither.
- **Two objects side by side.** Two detections of a frame closer than 0.8 m, or two tracks that stay close for `--join` seconds, become one object, unless they look different: a similarity under `--reid-thresh` (0.7).
- **Found again.** A track that ends with an id is kept for `--reid-age` seconds (60): a new track that looks like it, over `--reid-thresh`, takes back its id instead of a new one, wherever it appears.

A detection without an embedding, or with one of another size, is tracked by its place alone. On the [people tracking example](../../examples/people-tracking/README.md)'s 24 people seen by 4 cameras, `--reid` cuts the id switches from 632 to 232 in 2 minutes, and raises the share of boxes that get their person's id (IDF1) from 0.44 to 0.49. A crowd stays hard: a person hidden behind another in one camera gets a box that lands 0.5 to 1 m off, which can still start a track of its own or take a neighbor's id.

## Testing

[`tests/test_bytetrack.py`](./tests/test_bytetrack.py) runs the tracker on synthetic boxes: objects that move, cross, get occluded, blurred (low scores) or seen only every third frame. [`tests/test_track.py`](./tests/test_track.py) runs the plugin on JSON lines: one source or several, `frame_id` gaps, a source that restarts, bad detections, lines without `memory`, children attached to their parent. The port was also checked against [supervision](https://github.com/roboflow/supervision)'s ByteTrack, another port of the reference: on 20 random scenes of 6 moving objects, with missed detections, low scores and false positives, both gave the same tracks to all 24,086 detections. [`tests/test_floor.py`](./tests/test_floor.py) runs the floor mode on two synthetic cameras that look down at a floor: the calibration's cameras, one object that both cameras see, a track that waits where no camera detects, boxes cut by an edge, the order of the sources' frames, a source that stops, and, with `--reid`, people told apart by their embeddings: a detection that goes to the track it looks like, two close people who stay two, and a track found again after it ended. The repository's [`tests/test_vpipe_track.py`](../../tests/test_vpipe_track.py) runs the `vpipe-track` command after `vpipe-detect`, on one source and on two, and checks that each source's object keeps one id of its own, or, with a calibration, that both cameras share it, with `vpipe-reid` before it too.

## Need a variant?

A tracker of another kind, or one that reads other fields, is a plugin of its own that reads only the JSON: start from [Write your first plugin](../README.md#write-your-first-plugin), and override `process_meta` (see [Pick the method to override](../README.md#pick-the-method-to-override)).
