# Red light — Reporting the vehicles that cross a stop line on red

Reports the vehicles of a video file or a camera that cross a stop line, with the state of the traffic light when they do, using vpipe's generic stages and two pretrained ONNX models. A detector boxes the vehicles, a classifier reads the traffic light in a **fixed region** of the frame (`vpipe-classify --roi`), and a tracker follows each vehicle across frames: that is the work done on the frames. After `vpipe-sink`, [`events.py`](./events.py) turns the lines into **event lines** (a vehicle crossed the line of [`stop.toml`](./stop.toml)), each with the light's state on that frame, and `jq` keeps the crossings with a `red` flag.

```mermaid
flowchart LR
    SRC["vpipe-source<br/>video or camera"] --> DET["vpipe-detect<br/>yolo26n.onnx:<br/>vehicle boxes"]
    DET --> CLS["vpipe-classify --roi<br/>Autoware's classifier:<br/>the light's state"]
    CLS --> TRK["vpipe-track<br/>track_id"]
    TRK --> VIEW["vpipe-view --draw<br/>window or --out"]
    VIEW --> SINK["vpipe-sink"]
    SINK --> EV["events.py stop.toml<br/>event lines,<br/>with the light in context"]
    EV --> JQ["jq<br/>one line per crossing,<br/>red: true or false"]
```

`events.py` is a copy of the [car counting](../car-counting/README.md) example's: each example stands alone. It isn't a stage of vpipe: it reads the stream after `vpipe-sink`, where no slot is held, and needs only Python 3.11 or later, which `red-light.sh` gets through `uv`.

## Run it

It needs the `vpipe-*` tools and the official plugins (`./install.sh --plugins`, see [Install](../../README.md#install)), which bring `uv`, then `curl`, `unzip` and `jq`, and the vehicle detector `yolo26n.onnx`, which you export with Ultralytics, as in [Run a pipeline](../../README.md#run-a-pipeline). `get-models.sh` checks that it's there, and says how to make it otherwise.

```bash
./get-models.sh                  # the classifier and its labels, hongkong.mp4 here, and a check of yolo26n.onnx
./red-light.sh hongkong.mp4      # a window shows the vehicles, the light and the line, and stdout prints the crossings
./red-light.sh hongkong.mp4 --out red-light.mp4 -- -c:v libx264 -pix_fmt yuv420p   # records instead
```

The options after the input go to [`vpipe-view`](../../crates/vpipe-cli/README.md#vpipe-view). The detector compiles for about 30 seconds before the first frame. Then each vehicle prints one line when it crosses the line, with the time in the video (`at_s`), its `track_id`, the light's state on that frame, and `red`. On `hongkong.mp4`:

```json
{"at_s":6.759579235,"track_id":12,"class":"car","line":"stop","direction":"in","light":"green","red":false}
{"at_s":11.01279763,"track_id":23,"class":"car","line":"stop","direction":"in","light":"red","red":true}
{"at_s":12.797630349,"track_id":25,"class":"car","line":"stop","direction":"in","light":"red","red":true}
{"at_s":14.924239547,"track_id":30,"class":"car","line":"stop","direction":"in","light":"red","red":true}
{"at_s":22.55724756,"track_id":36,"class":"truck","line":"stop","direction":"in","light":"red","red":true}
```

Four vehicles cross on red, and one on green. The car at 11.01 s crosses on the very frame the light turns red: a rule for real fines would give the light's change a grace time. The video is a **demo clip**: shots of a street in Hong Kong, edited together, with a traffic light that the dataset's author drew in the top-right corner of every frame, cycling green, yellow and red. The vehicles don't obey it: they only show how the stages work together. On a real camera, the light and the line are those of the intersection.

The violations only:

```bash
./red-light.sh hongkong.mp4 | jq -c 'select(.red)'
```

`vpipe-view` draws the light's region as a detection (`traffic light #4 1.00`), each vehicle with its `track_id`, and the line, in yellow: `red-light.sh` asks `events.py --draw-args stop.toml` for the [`--draw`](../../crates/vpipe-cli/README.md#vpipe-view) options of its line.

## How the light is read

The camera doesn't move, so the light is at the same place in every frame: instead of detecting it, `red-light.sh` gives its box to [`vpipe-classify --roi`](../../plugins/vpipe-classify/README.md#fixed-regions), which adds it to each frame's `detections` as a `traffic light` with a score of 1, and classifies it:

```json
{"id":"det_10","class":"traffic light","score":1.0,"bbox":[1750.1,30.0,1870.1,300.0],"attributes":{"state":"green","state_score":0.9743},"track_id":4}
```

`events.py` puts the detections of the frame that have string attributes in each event's `context`, so the `jq` of `red-light.sh` reads `.context["traffic light"][0].state`. The light's region is `LIGHT`, `x1,y1,x2,y2` relative to the frame's width and height. `hongkong.mp4`'s light spans 1750..1870 × 30..300 pixels of its 1920×1012 frames:

```bash
LIGHT=0.9115,0.0296,0.9740,0.2964 ./red-light.sh hongkong.mp4    # the default
```

To measure the region of another camera, see [Fixed regions](../../plugins/vpipe-classify/README.md#fixed-regions). Keep it **tight around the light's housing**: Autoware's classifier reads the whole crop, and a light in a region ten times its size reads `unknown`.

The classifier, [Autoware's](https://huggingface.co/AutowareFoundation/traffic_light_classifier) MobileNetV2, gives one of 11 states: `green`, `yellow`, `red`, the red ones with an arrow (`red,right`, `left,red,straight`, …) and `unknown`. `red-light.sh` sets `red` for all the states with `red`. It reads `hongkong.mp4`'s light right on every frame (715 of 715):

| Phase | Frames | Read as |
| :--- | ---: | :--- |
| green | 211 + 132 | `green`, all |
| yellow | 79 + 53 | `yellow`, all |
| red | 105 + 135 | `red`, all |

That light is drawn, so it is clean. On real ones, filmed:

- a light about 10 pixels wide, far from the camera in a 1080p street video, read `red` on 300 of its 302 frames, from a tight region; a 120-pixel region around it read `unknown`,
- a close-up of a light, from red to green, flipped on the frame it changed,
- Autoware's own sample crops are 82 to 85% right, and its errors are mostly `unknown`, not another color.

It was trained on Japanese lights, which are **horizontal**. A vertical light, common in the United States and Europe, can be misread: on a New York light, `green` read as `red,right` on 103 of 120 frames, while yellow and red read right; the same crops turned 90° counter-clockwise read `green` on every frame.

## The line

[`stop.toml`](./stop.toml) holds one line, `stop`, across the road, low in the frame, in coordinates relative to the frame:

```toml
[[line]]
name = "stop"
points = [[0.25, 0.8], [1, 0.8]]
```

Drawn from left to right, its `in` side is below it, so a vehicle that comes toward the camera crosses it `in`. A vehicle crosses it when the bottom-center of its box, where its wheels touch the road, has stayed on the other side for 3 frames. A vehicle seen first below the line, such as one that enters the frame there, crosses nothing: on `hongkong.mp4`, the close shots start with cars already below it.

**For another camera,** write a file of your own, with the stop line where the vehicles must stop, and pass it in `PLACES`, with the light's region in `LIGHT`:

```bash
LIGHT=0.40,0.10,0.43,0.22 PLACES=camera.toml ./red-light.sh /dev/video0   # a camera (0 on macOS)
```

The file's format, its other keys and the event lines are those of the car counting example: see [The places file](../car-counting/README.md#the-places-file) and [The event lines](../car-counting/README.md#the-event-lines).

## Recipes

With `events.py` in a pipeline ending like `red-light.sh`'s, `... | vpipe-sink | ./events.py stop.toml | jq ...`:

| Answer | `jq` |
| :--- | :--- |
| Every crossing, with the light's state | `jq -c 'select(.event == "line_cross") \| {pts_ns, track_id, class, light: .context["traffic light"][0].state}'` |
| The crossings on red only | `jq -c 'select(.event == "line_cross" and (.context["traffic light"][0].state // "" \| split(",") \| index("red")))'` |
| The number of crossings by state, at the end (`{"green":1,"red":4}`) | `jq -n -c 'reduce (inputs \| select(.event == "line_cross")) as $e ({}; .[$e.context["traffic light"][0].state // "none"] += 1)'` |

The light's changes need no `events.py`: they are in the frames' lines, which `vpipe-sink` echoes. One line per change, with `foreach`:

```bash
... | vpipe-sink | jq -n -c 'foreach (inputs | select(.memory)) as $f ({};
    ([$f.detections[]? | select(.class == "traffic light")][0].attributes.state // "none") as $s
    | {changed: ($s != .state), state: $s, pts_ns: $f.pts_ns};
    select(.changed) | {pts_ns, state})'
```

```json
{"pts_ns":0,"state":"green"}
{"pts_ns":8012759655,"state":"yellow"}
{"pts_ns":11012797630,"state":"red"}
{"pts_ns":15000189875,"state":"green"}
{"pts_ns":20012911555,"state":"yellow"}
{"pts_ns":22025595260,"state":"red"}
```

To publish the violations to an [MQTT](https://mqtt.org) broker, one message per line, end `red-light.sh` with `| jq -c --unbuffered 'select(.red)' | mosquitto_pub -h localhost -t vpipe/red-light -l`.

## How the stages are set

| Stage | Option | Why |
| :--- | :--- | :--- |
| `vpipe-detect` | `--conf 0.1` | `vpipe-track` uses the low-score boxes to keep following a vehicle that becomes blurred or hidden, as ByteTrack does |
| `vpipe-detect` | `--classes car,truck,bus,motorcycle` | Keeps only the vehicles of YOLO26n's 80 COCO classes |
| `vpipe-classify` | `--roi "$LIGHT:traffic light"` | Adds the light's region to each frame as a `traffic light`, and classifies it. With `--roi` and no `--on`, the vehicles aren't classified |
| `vpipe-classify` | `--labels lamp_labels.txt` | The names of the 11 states: the model has none in its file |
| `vpipe-classify` | `--mean 123.675,116.28,103.53 --std 58.395,57.12,57.375` | ImageNet's normalization, which the model expects and doesn't do itself |
| `vpipe-classify` | `--attribute state` | The state goes to `attributes.state`, its probability to `attributes.state_score` |
| `vpipe-track` | its defaults | Gives each vehicle a `track_id`: `events.py` only follows tracked objects, so each crossing counts once |
| `vpipe-view` | `--draw` from `events.py --draw-args` | Draws the line over the frames |
| `events.py` | `stop.toml` (`PLACES`) | The stop line. Each event's `context` holds the light's state on its frame |
| `jq` | `select(.event == "line_cross")` | One line per crossing, with `red` |

`vpipe-classify` runs before `vpipe-track`, so the light gets a `track_id` too: it stays in its region, and crosses nothing. `jq` comes **after** `vpipe-sink`, since it drops lines: see [Building pipelines](../../crates/vpipe-cli/README.md#building-pipelines).

## Limits

- **One frame's state.** A crossing takes the state that the classifier read on its frame, with no smoothing over the frames before it: a misread frame gives a wrong `red`. Here, the readings were the same on every frame of a phase.
- **One light per region.** For several lights, give `vpipe-classify` one `--roi` each, with classes of their own (`light left`, `light right`), and read each one's state in `context`.
- **Tracked vehicles only.** A vehicle whose track breaks while it crosses the line isn't reported: its new track starts on the other side.
- **The light's position is fixed.** A camera that moves, or a video edited from several framings, needs the region of each framing. `hongkong.mp4`'s light is drawn at the same place on all of its shots.

## Models and sample video

`get-models.sh` downloads them from their authors. None is part of vpipe, and each keeps its own license:

| File | What it is | Source | License |
| :--- | :--- | :--- | :--- |
| `yolo26n.onnx` | YOLO26n trained on COCO's 80 classes, end-to-end `(1, 300, 6)`. Exported by you, not downloaded: `get-models.sh` prints the command | [Ultralytics](https://docs.ultralytics.com/models/yolo26/) | AGPL-3.0 |
| `traffic_light_classifier_mobilenetv2_batch_1.onnx`, `lamp_labels.txt` | MobileNetV2 that reads a traffic light's state, 11 classes, `(1, 3, 224, 224)` input, and their names | [AutowareFoundation/traffic_light_classifier](https://huggingface.co/AutowareFoundation/traffic_light_classifier), tag v4.0 | Apache-2.0 |
| `hongkong.mp4` | 27 seconds of a street in Hong Kong at night, 1920×1012, with a traffic light drawn in its top-right corner (`traffic_video_modified.mp4`) | [farzadnekouei/license-plate-recognition-for-red-light-violation](https://www.kaggle.com/datasets/farzadnekouei/license-plate-recognition-for-red-light-violation) on Kaggle, from a [Videvo](https://www.videvo.net/video/cars-trucksbus-and-taxis-on-the-highway-in-victoria-city/1619206/) clip | Unknown on Kaggle; the footage is Videvo's, with its watermark |

The classifier is pinned to the commit of its tag, and the video to the dataset's version 1, so that the example keeps reporting the same crossings. Kaggle's API sends a public dataset's file without an account, as a zip, which `get-models.sh` unpacks. `VPIPE_MODELS` changes the models folder.
