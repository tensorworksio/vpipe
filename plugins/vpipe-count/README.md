# `vpipe-count` — Counting objects across lines and in zones

Counts the tracked objects that cross the lines, and enter and leave the zones, of a TOML file, by class. Put it after [`vpipe-track`](../vpipe-track/README.md), usually after `vpipe-sink`. The [car counting example](../../examples/car-counting/README.md) counts the cars of a street with it:

```bash
vpipe-source --video street.mp4 \
  | vpipe-detect --onnx yolo26n.onnx --conf 0.1 \
  | vpipe-track \
  | vpipe-sink \
  | vpipe-count street.toml | jq -c '.counts'
```

```toml
# street.toml
[[line]]
name = "count"
points = [[0, 0.8], [1, 0.8]]

[[zone]]
name = "parking"
points = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.5], [0.1, 0.5]]
```

```json
{"count":{"in":{"car":2},"out":{"car":6,"truck":1}},"parking":{"in":{"car":1},"out":{},"now":{"car":3}}}
```

It reads the boxes of `detections`, their `class` and `track_id`, and `memory.shape`, never the pixels. As a plugin that reads only the JSON (`process_meta`), it maps no arena, so it runs before `vpipe-sink` or after it. A line without `memory`, which belongs to no frame, passes on unchanged.

| Field | Content |
| :--- | :--- |
| `counts` | Added to each frame's line: for each line and zone of its source, by name, the objects counted so far by direction (`in`, `out`) and class. A zone also has `now`: the objects whose anchor is in it on this frame, by class |
| `counted` | Added to a detection on the frame where it is counted: a list of `{"line": NAME, "direction": "in"}` or `{"zone": NAME, "direction": "out"}`. Any other detection loses the `counted` it came with |

## The places file

A TOML file of `[[line]]` and `[[zone]]` tables. Their points are `[x, y]` relative to the frame, in [0, 1]: `[0, 0]` is the top-left corner and `[1, 1]` the bottom-right one, so one file fits a camera at any resolution.

| Key | Line | Zone |
| :--- | :--- | :--- |
| `name` | Required, unique across the lines and zones | Required, unique |
| `points` | 2 different points | 3 points or more: a polygon (a box is 4) |
| `source` | Optional: count only on the frames of this arena (`memory.shm_name`, such as `/vpipe_cam1`) | Optional, the same |

Any other key is an error, so that a typo isn't silently ignored. A file that isn't valid is a usage error of the command, with its line and key.

**A line's `in` side is on its right,** walking from its first point to its second one, on the image. A line drawn from left to right counts the objects that go down across it `in`, and those that go up `out`. Swap its points to swap its sides.

## How a frame is counted

```mermaid
flowchart TD
    DET["detection"] --> CHILD{"parent_track_id?"}
    CHILD -->|"yes: a part of an object"| SKIP["not counted:<br/>its parent is"]
    CHILD -->|no| ANCHOR["anchor: the bottom-center of its box"]
    ANCHOR --> NOW["now: each zone that holds it"]
    ANCHOR --> TRACKED{"track_id?"}
    TRACKED -->|no| NOWONLY["counts in now only"]
    TRACKED -->|yes| SIDE{"side of each line,<br/>inside each zone?"}
    SIDE -->|"changed, and held for<br/>--min-frames frames"| COUNT["in or out, by class:<br/>counts and counted"]
    SIDE -->|"same, or first frame<br/>of the object"| NOTHING["nothing"]
```

- **The anchor of an object is the bottom-center of its box,** where it stands on the ground: a car crosses a line drawn on the road when its wheels do, not when its roof does. The places are scaled to each frame (`memory.shape`).
- **A change counts once it held for `--min-frames` frames of the object in a row (3),** so that a box that jitters on a line or a zone's edge counts nothing. It counts on the frame that confirms it, with the class the object has on that frame.
- **Only across the segment.** An object that goes around one end of a line crosses nothing.
- **The first frame of an object only tells where it is.** An object first seen on a line's `in` side, or inside a zone, has crossed or entered nothing: draw the lines and zones away from the edges where objects come into view, and from where a detector first finds them.
- **Tracked objects only.** A detection without a `track_id` crosses nothing, and counts only in `now`. A part of an object, such as a plate attached to its car by `vpipe-track --attach`, has a `parent_track_id`: its object counts, not the part.
- **`now` needs no tracks to end.** It counts what is in each zone on the frame itself, so an object that the tracker loses inside a zone is gone from it on the next frame. `in − out` would keep it: a tracker can't tell when an object has really left.
- **Each source has its own counts**, with the lines and zones of the file that have no `source`, and those of its arena. A source restarted under the same name keeps its counts.
- **An object unseen for 300 frames is forgotten:** if its `track_id` comes back, its next frame is a first one.

## Recipes

**One line per object counted**, with its track and the totals:

```bash
... | vpipe-sink | vpipe-count street.toml \
    | jq -c --unbuffered '.counts as $totals | .detections[] | select(.counted)
        | {track_id, class, counted, totals: $totals}'
```

**The totals at the end**, from the last line:

```bash
... | vpipe-sink | vpipe-count street.toml | tail -n 1 | jq '.counts'
```

**Published to MQTT**, one message per frame where something was counted:

```bash
... | vpipe-sink | vpipe-count street.toml \
    | jq -c --unbuffered 'select(any(.detections[]; .counted)) | .counts' \
    | mosquitto_pub -l -t vpipe/counts
```

## Options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `FILE` | — | The [places file](#the-places-file) of the lines and zones to count on. Required |
| `--min-frames N` | 3 | The frames in a row an object must be on the other side of a line, or in or out of a zone, for it to count |
| `--on-error` | `pass` | See [When a line fails](../../python/vpipe/README.md#when-a-line-fails). A line whose `memory` or `detections` aren't valid fails, and leaves the counts as they were |

## Testing

[`tests/test_places.py`](./tests/test_places.py) reads places files, valid and not, and checks the geometry: the sides of a line, paths that cross its segment or go around it, points in a concave zone. [`tests/test_count.py`](./tests/test_count.py) runs the plugin on JSON lines: lines crossed both ways or around their ends, a box that jitters on a line, zones entered and left, `now`, children and untracked objects, several sources, forgotten objects, bad lines, and the command's options. The repository's [`tests/test_vpipe_count.py`](../../tests/test_vpipe_count.py) runs `vpipe-count` after `vpipe-detect`, `vpipe-track` and `vpipe-sink`, on a car that a tiny detector moves down the frame, across a line and into a zone.
