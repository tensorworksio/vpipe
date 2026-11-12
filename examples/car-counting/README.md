# Car counting — Counting the vehicles that cross a line

Counts the vehicles of a video file or a webcam that cross a line, in each direction, with vpipe's generic stages and one pretrained ONNX model. A detector boxes the vehicles, a tracker follows each one across frames, and `vpipe-count` counts each tracked vehicle once when it crosses the line of [`cars.toml`](./cars.toml).

```mermaid
flowchart LR
    SRC["vpipe-source<br/>video or webcam"] --> DET["vpipe-detect<br/>yolo26n.onnx:<br/>vehicle boxes"]
    DET --> TRK["vpipe-track<br/>track_id"]
    TRK --> VIEW["vpipe-view<br/>window or --out"]
    VIEW --> SINK["vpipe-sink"]
    SINK --> CNT["vpipe-count cars.toml<br/>counts, counted"]
    CNT --> JQ["jq<br/>one line per<br/>vehicle counted"]
```

## Run it

It needs the `vpipe-*` tools and the official plugins (`./install.sh --plugins`, see [Install](../../README.md#install)), `curl` and `jq`, and the vehicle detector `yolo26n.onnx`, which you export with Ultralytics, as in [Run a pipeline](../../README.md#run-a-pipeline). `get-models.sh` checks that it's there, and says how to make it otherwise.

```bash
./get-models.sh              # paris.mp4 here, and a check of yolo26n.onnx
./count.sh paris.mp4         # a window shows the tracked vehicles, and stdout prints the counted ones
./count.sh paris.mp4 --out cars.mp4 -- -c:v libx264 -pix_fmt yuv420p   # records instead
```

The options after the input go to [`vpipe-view`](../../crates/vpipe-cli/README.md#vpipe-view). The detector compiles for about 30 seconds before the first frame. Then each vehicle prints one line when it crosses the line, with the time in the video (`at_s`), its `track_id`, the direction, and the line's totals so far. On `paris.mp4`:

```json
{"at_s":2.068733333,"track_id":1,"class":"car","line":"count","direction":"in","totals":{"in":{"car":1},"out":{}}}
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

A recording made with `--out` keeps the video's timing, so `at_s` finds a crossing in it: `ffmpeg -ss 4.8 -i cars.mp4 -frames:v 1 car10.jpg`. `vpipe-view` shows each vehicle's `track_id` in its label (`car #10 0.92`), but it doesn't draw the line.

## The line

[`cars.toml`](./cars.toml) holds one line, `count`, across the avenue of `paris.mp4`, in coordinates relative to the frame, so it fits any resolution of the video:

```toml
[[line]]
name = "count"
points = [[0, 0.95], [1, 0.8]]
```

It goes from the bottom of the frame's left edge, at 95% of its height, up to 80% of the height on its right edge: low in the frame, where the cars are large and their boxes steady. Drawn from left to right, its `in` side is below it, so a car that comes down the frame, toward the camera, crosses it `in`.

A car crosses it when the bottom-center of its box, where its wheels touch the road, has stayed on the other side for 3 frames (`vpipe-count --min-frames`). A car seen first below the line, such as one that enters the frame there, crosses nothing.

**To count elsewhere,** write a file of your own, with lines and zones, and pass it in `PLACES`. A webcam needs its own, since the line depends on the view:

```bash
PLACES=webcam.toml ./count.sh /dev/video0   # a webcam (0 on macOS)
```

The [`vpipe-count` README](../../plugins/vpipe-count/README.md) describes the file, and how zones count what enters, leaves and is in them now.

## How the stages are set

| Stage | Option | Why |
| :--- | :--- | :--- |
| `vpipe-detect` | `--conf 0.1` | `vpipe-track` uses the low-score boxes to keep following a vehicle that becomes blurred or hidden, as ByteTrack does. A vehicle whose track breaks while it crosses the line isn't counted: its new track starts on the other side |
| `vpipe-detect` | `--classes car,truck,bus,motorcycle` | Keeps only the vehicles of YOLO26n's 80 COCO classes |
| `vpipe-track` | its defaults | Gives each vehicle a `track_id`: `vpipe-count` only counts tracked objects, once per crossing |
| `vpipe-count` | `cars.toml` (`PLACES`) | The counting line. It runs after `vpipe-sink`, since it reads only the JSON |
| `jq` | `.detections[] \| select(.counted)` | One line per vehicle counted, on the frame where it is, with the totals of its line |

`jq` comes **after** `vpipe-sink`, since it drops lines: see [Building pipelines](../../crates/vpipe-cli/README.md#building-pipelines).

## Model and sample video

`get-models.sh` downloads the video from its author. Neither is part of vpipe, and both keep their own licenses:

| File | What it is | Source | License |
| :--- | :--- | :--- | :--- |
| `yolo26n.onnx` | YOLO26n trained on COCO's 80 classes, end-to-end `(1, 300, 6)`. Exported by you, not downloaded: `get-models.sh` prints the command | [Ultralytics](https://docs.ultralytics.com/models/yolo26/) | AGPL-3.0 |
| `paris.mp4` | 10 seconds of the avenue toward La Grande Arche, 1080p | [0xnu/european-license-plate-recognition](https://huggingface.co/0xnu/european-license-plate-recognition) | MIT (repository) |

The video is pinned to a commit, so that the example keeps counting the same cars. `VPIPE_MODELS` changes the models folder.
