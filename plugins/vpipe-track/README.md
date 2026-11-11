# `vpipe-track` — Multi-object tracking with ByteTrack

Follows each object across frames with [ByteTrack](https://arxiv.org/abs/2110.06864), and gives its detections the same `track_id` on every frame. Put it after a detector:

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

## Options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--track-thresh S` | 0.5 | Detections scored at least `S` are matched in the first round. Lower ones only extend tracks, in the second |
| `--low-thresh S` | 0.1 | Detections scored at most `S` are ignored |
| `--new-track-thresh S` | 0.6 | Score a detection needs to start a track |
| `--match-thresh C` | 0.8 | Highest cost of a first-round match: `1 − IoU × score` |
| `--track-buffer N` | 30 | Frames a lost object is remembered, to give it back its id when it reappears |
| `--on-error` | `pass` | See [When a line fails](../../python/vpipe/README.md#when-a-line-fails). A line whose `detections` aren't valid fails, and leaves the tracks as they were |

The defaults are those of the [reference implementation](https://github.com/ifzhang/ByteTrack) (MIT), which [`bytetrack.py`](./src/vpipe_track/bytetrack.py) ports to NumPy and SciPy.

## Testing

[`tests/test_bytetrack.py`](./tests/test_bytetrack.py) runs the tracker on synthetic boxes: objects that move, cross, get occluded, blurred (low scores) or seen only every third frame. [`tests/test_track.py`](./tests/test_track.py) runs the plugin on JSON lines: one source or several, `frame_id` gaps, a source that restarts, bad detections, lines without `memory`. The port was also checked against [supervision](https://github.com/roboflow/supervision)'s ByteTrack, another port of the reference: on 20 random scenes of 6 moving objects, with missed detections, low scores and false positives, both gave the same tracks to all 24,086 detections. The repository's [`tests/test_vpipe_track.py`](../../tests/test_vpipe_track.py) runs the `vpipe-track` command after `vpipe-detect`, on one source and on two, and checks that each source's object keeps one id of its own.
