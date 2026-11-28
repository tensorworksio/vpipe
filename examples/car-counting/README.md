# Car counting — Counting the vehicles that cross a line

![The avenue toward La Grande Arche: each vehicle boxed with its track id, crossing the yellow counting line](demo.gif)

*`./count.sh paris.mp4`, cropped to the road: each vehicle keeps its track id while it crosses the yellow line, and `events.py` counts it after `vpipe-sink`.*

Counts the vehicles of a video file or a webcam that cross a line, in each direction, with vpipe's generic stages and one pretrained ONNX model. A detector boxes the vehicles and a tracker follows each one across frames: that is the work done on the frames. After `vpipe-sink`, the frames are gone but their lines stay, with every field: [`events.py`](./events.py), a script of this example, turns them into **event lines** (a vehicle crossed the line of [`cars.toml`](./cars.toml)), and `jq` turns the events into **answers** (the counts).

```mermaid
flowchart LR
    SRC["vpipe-source<br/>video or webcam"] --> DET["vpipe-detect<br/>yolo26n.onnx:<br/>vehicle boxes"]
    DET --> TRK["vpipe-track<br/>track_id"]
    TRK --> VIEW["vpipe-view --draw<br/>window or --out"]
    VIEW --> SINK["vpipe-sink"]
    SINK --> EV["events.py cars.toml<br/>event lines"]
    EV --> JQ["jq<br/>one line per vehicle counted,<br/>with the totals"]
```

`events.py` isn't a stage of vpipe: it reads the stream after `vpipe-sink`, where no slot is held, so it can't slow the frames down or hold their memory. It needs only Python 3.11 or later, which `count.sh` gets through `uv`.

## Run it

It needs the `vpipe-*` tools and the official plugins (`./install.sh --plugins`, see [Install](../../README.md#install)), which bring `uv`, then `curl` and `jq`, and the vehicle detector `yolo26n.onnx`, which you export with Ultralytics, as in the [Quick start](../../README.md#4-detect-objects). `get-models.sh` checks that it's there, and says how to make it otherwise.

```bash
./get-models.sh              # paris.mp4 here, and a check of yolo26n.onnx
./count.sh paris.mp4         # a window shows the tracked vehicles and the line, and stdout prints the counted ones
./count.sh paris.mp4 --out cars.mp4 -- -c:v libx264 -pix_fmt yuv420p   # records instead
```

The options after the input go to [`vpipe-view`](../../crates/vpipe-cli/README.md#vpipe-view). The detector compiles for about 30 seconds before the first frame. Then each vehicle prints one line when it crosses the line, with the time in the video (`at_s`), its `track_id`, the direction, and the line's totals so far. On `paris.mp4`:

```json
{"at_s":2.068733333,"track_id":1,"class":"car","line":"count","direction":"in","totals":{"in":{"car":1}}}
{"at_s":2.836166666,"track_id":7,"class":"car","line":"count","direction":"out","totals":{"in":{"car":1},"out":{"car":1}}}
{"at_s":2.869533333,"track_id":6,"class":"car","line":"count","direction":"out","totals":{"in":{"car":1},"out":{"car":2}}}
{"at_s":4.8048,"track_id":10,"class":"car","line":"count","direction":"out","totals":{"in":{"car":1},"out":{"car":3}}}
{"at_s":6.6066,"track_id":14,"class":"car","line":"count","direction":"out","totals":{"in":{"car":1},"out":{"car":4}}}
{"at_s":8.1081,"track_id":15,"class":"car","line":"count","direction":"out","totals":{"in":{"car":1},"out":{"car":5}}}
{"at_s":8.241566666,"track_id":17,"class":"car","line":"count","direction":"out","totals":{"in":{"car":1},"out":{"car":6}}}
{"at_s":8.742066666,"track_id":4,"class":"car","line":"count","direction":"in","totals":{"in":{"car":2},"out":{"car":6}}}
```

The two cars that come toward the camera, in the left lanes, cross it `in`, and the six that drive away, in the right lanes, cross it `out`: 8 cars, each counted once. The last line holds the totals of the whole video:

```bash
./count.sh paris.mp4 | tail -n 1 | jq -c .totals
```

```json
{"in":{"car":2},"out":{"car":6}}
```

A recording made with `--out` keeps the video's timing, so `at_s` finds a crossing in it: `ffmpeg -ss 4.8 -i cars.mp4 -frames:v 1 car10.jpg`. `vpipe-view` shows each vehicle's `track_id` in its label (`car #10 0.92`), and the line, in yellow: `count.sh` asks `events.py --draw-args cars.toml` for the [`--draw`](../../crates/vpipe-cli/README.md#vpipe-view) options of the file's lines and zones. `vpipe-view` draws their geometry, and knows nothing of the file.

## The line

[`cars.toml`](./cars.toml) holds one line, `count`, across the avenue of `paris.mp4`, in coordinates relative to the frame, so it fits any resolution of the video:

```toml
[[line]]
name = "count"
points = [[0, 0.95], [1, 0.8]]
```

It goes from the bottom of the frame's left edge, at 95% of its height, up to 80% of the height on its right edge: low in the frame, where the cars are large and their boxes steady. Drawn from left to right, its `in` side is below it, so a car that comes down the frame, toward the camera, crosses it `in`.

A car crosses it when the bottom-center of its box, where its wheels touch the road, has stayed on the other side for 3 frames (`events.py --min-frames`). A car seen first below the line, such as one that enters the frame there, crosses nothing.

**To count elsewhere,** write a file of your own, with lines and zones, and pass it in `PLACES`. A webcam needs its own, since the line depends on the view:

```bash
PLACES=webcam.toml ./count.sh /dev/video0   # a webcam (0 on macOS)
```

## The places file

A TOML file of `[[line]]` and `[[zone]]` tables. Their points are `[x, y]` relative to the frame, in [0, 1]: `[0, 0]` is the top-left corner and `[1, 1]` the bottom-right one, so one file fits a camera at any resolution.

```toml
[[line]]
name = "entrance"
points = [[0.2, 0.6], [0.8, 0.6]]

[[zone]]
name = "parking"
points = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.5], [0.1, 0.5]]
source = "/vpipe_cam1"    # optional: only on the frames of this arena
```

| Key | Line | Zone |
| :--- | :--- | :--- |
| `name` | Required, unique across the lines and zones | Required, unique |
| `points` | 2 different points | 3 points or more: a polygon (a box is 4) |
| `source` | Optional: only on the frames of this arena (`memory.shm_name`) | Optional, the same |

Any other key is an error, so that a typo isn't silently ignored: `events.py` exits with status 2 and names the table and key. The file is this example's own format: no stage of vpipe reads it.

**A line's `in` side is on its right,** walking from its first point to its second one, on the image. A line drawn from left to right counts the objects that go down across it `in`, and those that go up `out`. Swap its points to swap its sides.

`vpipe-view` draws every line and zone on every arena, `source` or not: it only gets their geometry.

## The event lines

`events.py` passes every line on unchanged, and writes the events of a frame after it, one JSON line each. An event line has no `memory`, so it holds no slot, and `jq` tells it apart by its `event`:

```json
{"event":"line_cross","line":"count","direction":"out","track_id":10,"class":"car","context":{},"source":"/vpipe_src_123958","frame_id":144,"pts_ns":4804800000}
```

| `event` | When | Fields |
| :--- | :--- | :--- |
| `line_cross` | A tracked object crossed a line | `line`, `direction` (`in` or `out`), `track_id`, `class`, `context` |
| `zone_enter`, `zone_exit` | A tracked object entered or left a zone | `zone`, `track_id`, `class`, `context` |
| `zone_now` | What a zone holds changed, by class, tracked or not: `{"car": 2}`, or `{}` once empty | `zone`, `now` |

Every event also has its frame's `source` (the arena), `frame_id` and `pts_ns`. `context` holds the detections of the frame that have string attributes, by class, with their `track_id` if they have one: `{"plate": [{"track_id": 15, "text": "AJ415TR"}]}`. A rule that joins an event with what else is on the frame, such as the state of a traffic light, reads it there, in `jq`.

How an object is followed:

- **Its anchor is the bottom-center of its box,** where it stands on the ground: a car crosses a line drawn on the road when its wheels do, not when its roof does. The places are scaled to each frame (`memory.shape`).
- **A change counts once it held for `--min-frames` frames of the object in a row (3),** so that a box that jitters on a line or a zone's edge counts nothing. The event comes on the frame that confirms it, with the class the object has on that frame.
- **Only across the segment.** An object that goes around one end of a line crosses nothing.
- **The first frame of an object only tells where it is.** An object first seen on a line's `in` side, or inside a zone, has crossed or entered nothing: draw the lines and zones away from the edges where objects come into view.
- **Tracked objects only.** A detection without a `track_id` crosses nothing, and counts only in `zone_now`. A part of an object, such as a plate attached to its car by `vpipe-track --attach`, has a `parent_track_id`: its object counts, not the part.
- **`zone_now` needs no tracks to end.** It counts what is in each zone on the frame itself, so an object that the tracker loses inside a zone is gone from it on the next frame. Entries minus exits would keep it: a tracker can't tell when an object has really left.
- **Each source has its own objects**, with the lines and zones of the file that have no `source`, and those of its arena. An object unseen for `--forget-after` frames of its source (300) is forgotten: if its `track_id` comes back, its next frame is a first one.

A line that isn't valid JSON, or whose `memory` can't be read, goes on unchanged, and is reported on `stderr`; at the end, `events.py` exits with status 1.

## Recipes

The events are JSON lines, so the answers are `jq` filters. With `events.py` in a pipeline ending like `count.sh`'s, `... | vpipe-sink | ./events.py cars.toml | jq ...`:

| Answer | `jq` |
| :--- | :--- |
| One line per crossing, with the totals of its line so far (`count.sh` keeps fewer fields) | `jq -n -c --unbuffered 'foreach (inputs \| select(.event == "line_cross")) as $e ({}; .[$e.line][$e.direction][$e.class] += 1; $e + {totals: .[$e.line]})'` |
| The totals at the end, by line, direction and class | `jq -n -c 'reduce (inputs \| select(.event == "line_cross")) as $e ({}; .[$e.line][$e.direction][$e.class] += 1)'` |
| The trucks only | `jq -c 'select(.event == "line_cross" and .class == "truck")'` |
| What a zone holds, as it changes | `jq -c 'select(.event == "zone_now" and .zone == "parking") \| {frame_id, now}'` |

To publish them to an [MQTT](https://mqtt.org) broker, one message per line, end with `| mosquitto_pub -h localhost -t vpipe/cars -l`, and give `jq` `--unbuffered`, so that each message goes out at once.

## How the stages are set

| Stage | Option | Why |
| :--- | :--- | :--- |
| `vpipe-detect` | `--conf 0.1` | `vpipe-track` uses the low-score boxes to keep following a vehicle that becomes blurred or hidden, as ByteTrack does. A vehicle whose track breaks while it crosses the line isn't counted: its new track starts on the other side |
| `vpipe-detect` | `--classes car,truck,bus,motorcycle` | Keeps only the vehicles of YOLO26n's 80 COCO classes |
| `vpipe-track` | its defaults | Gives each vehicle a `track_id`: `events.py` only follows tracked objects, so each crossing counts once |
| `vpipe-view` | `--draw` from `events.py --draw-args` | Draws the lines and zones of the file over the frames |
| `events.py` | `cars.toml` (`PLACES`) | The counting line. It runs after `vpipe-sink`: it reads only the lines, and holds no frame |
| `jq` | `foreach ... select(.event == "line_cross")` | One line per vehicle counted, with the totals of its line so far |

`jq` comes **after** `vpipe-sink`, since it drops lines: see [Building pipelines](../../crates/vpipe-cli/README.md#building-pipelines).

## Model and sample video

`get-models.sh` downloads the video from its author. Neither is part of vpipe, and both keep their own licenses:

| File | What it is | Source | License |
| :--- | :--- | :--- | :--- |
| `yolo26n.onnx` | YOLO26n trained on COCO's 80 classes, end-to-end `(1, 300, 6)`. Exported by you, not downloaded: `get-models.sh` prints the command | [Ultralytics](https://docs.ultralytics.com/models/yolo26/) | AGPL-3.0 |
| `paris.mp4` | 10 seconds of the avenue toward La Grande Arche, 1080p | [0xnu/european-license-plate-recognition](https://huggingface.co/0xnu/european-license-plate-recognition) | MIT (repository) |

The video is pinned to a commit, so that the example keeps counting the same cars. `VPIPE_MODELS` changes the models folder.
