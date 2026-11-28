# Red light — Reporting the vehicles that cross a stop line on red

![A street in Hong Kong at night: the vehicles and their plates boxed, the traffic light's state in the top-right corner, and the stop line; car #38 crosses it on red with its plate YB6433](demo.gif)

*`./red-light.sh hongkong.mp4`, from 7.5 s to 13.5 s: car `#38` crosses the stop line on red, plate `YB6433`. Footage: Videvo, through Kaggle.*

Reports the vehicles of a video file or a camera whose license plate crosses a stop line, with the state of the traffic light when it does and the plate's text, using vpipe's generic stages and five pretrained ONNX models. Two detectors box the vehicles and their plates, a classifier reads the traffic light in a **fixed region** of the frame (`vpipe-classify --roi`), a tracker follows each vehicle across frames and attaches its plate to it, and an OCR model reads the plates: that is the work done on the frames. After `vpipe-sink`, [`events.py`](./events.py) turns the lines into **event lines** (a vehicle's plate crossed the line of [`stop.toml`](./stop.toml)), each with the light's state on that frame, and [`crossings.jq`](./crossings.jq) writes each crossing with a `red` flag and the vehicle's plate.

```mermaid
flowchart LR
    SRC["vpipe-source<br/>video or camera"] --> DET["vpipe-detect<br/>yolo26n.onnx:<br/>vehicle boxes"]
    DET --> PLT["vpipe-detect<br/>alpr_26n.onnx:<br/>plate boxes"]
    PLT --> CLS["vpipe-classify --roi<br/>Autoware's classifier:<br/>the light's state"]
    CLS --> TRK["vpipe-track --attach<br/>track_id, and the<br/>parent_track_id of each plate"]
    TRK --> OCR["vpipe-ocr<br/>cct_s_v2_global.onnx:<br/>the plates' text"]
    OCR --> VIEW["vpipe-view --draw<br/>window or --out"]
    VIEW --> SINK["vpipe-sink"]
    SINK --> EV["events.py --anchor-part License_Plate<br/>stop.toml: event lines,<br/>with the light in context"]
    EV --> JQ["jq -f crossings.jq<br/>one line per crossing:<br/>red, and the plate"]
```

`events.py` is a copy of the [car counting](../car-counting/README.md) example's, with an option of its own, `--anchor-part` (see [The line](#the-line)): each example stands alone. It isn't a stage of vpipe: it reads the stream after `vpipe-sink`, where no slot is held, and needs only Python 3.11 or later, which `red-light.sh` gets through `uv`.

## Run it

First, set up what every example needs: see [Before you start](../README.md#before-you-start). This one also needs `unzip` and `jq`.

```bash
./get-models.sh                  # the light classifier, the plate models, hongkong.mp4 here, and a check of yolo26n.onnx
./red-light.sh hongkong.mp4      # a window shows the vehicles, their plates, the light and the line, and stdout prints the crossings
./red-light.sh hongkong.mp4 --out red-light.mp4 -- -c:v libx264 -pix_fmt yuv420p   # records instead
```

The options after the input go to [`vpipe-view`](../../crates/vpipe-cli/README.md#vpipe-view). The models compile for about 30 seconds before the first frame.

## What you get

Each vehicle whose plate crosses the line prints one line, 2 seconds of video later (see [The plate](#the-plate)), with the time of the crossing in the video (`at_s`), its `track_id`, the light's state on that frame, `red`, and its plate. On `hongkong.mp4`:

```json
{"at_s":8.202635476,"track_id":19,"class":"car","line":"stop","direction":"in","light":"yellow","red":false,"plate":"KT4540"}
{"at_s":10.329244673,"track_id":31,"class":"truck","line":"stop","direction":"in","light":"yellow","red":false,"plate":"CC435"}
{"at_s":11.924201572,"track_id":38,"class":"car","line":"stop","direction":"in","light":"red","red":true,"plate":"YB6433"}
{"at_s":16.709072266,"track_id":49,"class":"car","line":"stop","direction":"in","light":"green","red":false,"plate":"SB4212"}
{"at_s":20.05088672,"track_id":56,"class":"car","line":"stop","direction":"in","light":"yellow","red":false,"plate":"YA8262"}
```

One vehicle crosses on red, three on yellow and one on green, each with its plate. The video is a **demo clip**: shots of a street in Hong Kong, edited together, with a traffic light that the dataset's author drew in the top-right corner of every frame, cycling green, yellow and red. The vehicles don't obey it: they only show how the stages work together. On a real camera, the light and the line are those of the intersection.

The violations only, or just their plates:

```bash
./red-light.sh hongkong.mp4 | jq -c 'select(.red)'
./red-light.sh hongkong.mp4 | jq -r 'select(.red) | .plate'    # YB6433
```

On an RTX 2070, the whole pipeline reads `hongkong.mp4` at 28 fps, and at 44 fps without the plates.

`vpipe-view` draws the light's region as a detection, with its state at the end of its label (`traffic light #6 1.00 red`), each vehicle with its `track_id` and, at the end of its label, the text read in its plate (`car #38 0.70 YB6433`), and the line, in yellow: `red-light.sh` asks `events.py --draw-args stop.toml` for the [`--draw`](../../crates/vpipe-cli/README.md#vpipe-view) options of its line.

## How it works

The stages are generic: the example only chooses their options.

| Stage | Option | Why |
| :--- | :--- | :--- |
| `vpipe-detect` (both) | `--conf 0.1` | `vpipe-track` uses the low-score boxes to keep following a vehicle or a plate that becomes blurred or hidden, as ByteTrack does |
| `vpipe-detect` (vehicles) | `--classes car,truck,bus,motorcycle` | Keeps only the vehicles of YOLO26n's 80 COCO classes |
| `vpipe-classify` | `--roi "$LIGHT:traffic light"` | Adds the light's region to each frame as a `traffic light`, and classifies it. With `--roi` and no `--on`, the vehicles aren't classified |
| `vpipe-classify` | `--labels lamp_labels.txt` | The names of the 11 states: the model has none in its file |
| `vpipe-classify` | `--mean 123.675,116.28,103.53 --std 58.395,57.12,57.375` | ImageNet's normalization, which the model expects and doesn't do itself |
| `vpipe-classify` | `--attribute state` | The state goes to `attributes.state`, its probability to `attributes.state_score` |
| `vpipe-track` | `--attach License_Plate:car,truck,bus,motorcycle` | Gives each vehicle a `track_id` (`events.py` only follows tracked objects, so each crossing counts once), and each plate the `track_id` of its vehicle, as its `parent_track_id`: `events.py` skips the plates, and `crossings.jq` gives their text to their vehicle |
| `vpipe-ocr` | `--classes License_Plate --min-width 40` | Reads only the plates, and skips those under 40 pixels wide, which are rarely readable |
| `vpipe-ocr` | `--alphabet 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_ --pad _` | The model's alphabet and padding, from its `cct_s_v2_global_plate_config.yaml` |
| `vpipe-view` | `--draw` from `events.py --draw-args` | Draws the line over the frames |
| `events.py` | `--anchor-part License_Plate` | A vehicle crosses the line when its plate does: see [The line](#the-line) |
| `events.py` | `stop.toml` (`PLACES`) | The stop line. Each event's `context` holds the light's state on its frame |
| `jq` | `-f crossings.jq --argjson wait 2` | One line per vehicle, on its first crossing `in`, 2 seconds of video after it, with `red` and its plate |

`vpipe-classify` runs before `vpipe-track`, so the light gets a `track_id` too: it stays in its region, and crosses nothing. `jq` comes **after** `vpipe-sink`, since it drops lines: see [Building pipelines](../../crates/vpipe-cli/README.md#building-pipelines).

### How the light is read

The camera doesn't move, so the light is at the same place in every frame: instead of detecting it, `red-light.sh` gives its box to [`vpipe-classify --roi`](../../plugins/vpipe-classify/README.md#fixed-regions), which adds it to each frame's `detections` as a `traffic light` with a score of 1, and classifies it:

```json
{"id":"det_10","class":"traffic light","score":1.0,"bbox":[1750.1,30.0,1870.1,300.0],"attributes":{"state":"green","state_score":0.9743},"track_id":6}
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

### The plate

The plates are read as in the [ALPR example](../alpr/README.md): a second detector boxes them (`alpr_26n.onnx`), `vpipe-track --attach` gives each one the `track_id` of the vehicle around it as its `parent_track_id`, and `vpipe-ocr` reads its text. A plate is often read on many frames, and a single frame can misread a character: car 49's plate reads `SB4212` 68 times, but also `SH4212` or `SR4212`.

[`crossings.jq`](./crossings.jq) keeps, for each vehicle, the total score of each text read in its plates, from the frame lines that `events.py` passes on. A vehicle's plate is the text with the highest total. The plate is often read best after the crossing, when the vehicle is closest to the camera, so each crossing is written **2 seconds of video after it** (`--argjson wait 2`), with the plate read best by then, or `null` if none was read. Here, taking the best read at the crossing itself would give car 19 `B449`, instead of `KT4540`. At the end of the input, the crossings still waiting are written at once.

Only the plates that have a `track_id` count: as in the ALPR example, those without one are mostly misread.

### The line

[`stop.toml`](./stop.toml) holds one line, `stop`, across the road, low in the frame, in coordinates relative to the frame:

```toml
[[line]]
name = "stop"
points = [[0.25, 0.8], [1, 0.8]]
```

Drawn from left to right, its `in` side is below it, so a vehicle that comes toward the camera crosses it `in`. A vehicle seen first below the line, such as one that enters the frame there, crosses nothing: on `hongkong.mp4`, the close shots start with cars already below it.

**A vehicle crosses it when its plate does.** The bottom of a vehicle's box is its front bumper's shadow, in front of the car: it crosses the stop line while the car stops just behind it. `red-light.sh` runs `events.py --anchor-part License_Plate`, which places each tracked vehicle at the bottom-center of the plate attached to it (`parent_track_id`), not of its own box, and counts a crossing once that point has stayed on the other side for 3 frames:

- **On a frame where its plate isn't seen, a vehicle stands nowhere:** it neither moves nor crosses. Taking its box instead would jump the point by the plate's height, across the line.
- **Only a plate in the lower half of its vehicle's box counts.** The plate detector also boxes a taxi's roof sign, which `vpipe-track --attach` gives to the taxi: it would make the taxi cross back and forth.
- **A vehicle is reported once, on its first crossing `in`** (`crossings.jq`). A car close to the camera, whose plate has left the frame, holds the plate of the car behind it in its box: here, car 19 crosses back `out` that way, 3 seconds after its crossing.

A vehicle whose plate is never seen near the line isn't reported. A plate sits higher than the road, so the line goes where the plates are when the vehicles reach the stop line: on `hongkong.mp4`, moving it from 80% to 75% of the frame's height changes which vehicles cross, and when.

## Adapt it to your camera

For another camera, write a file of your own, with the stop line where the vehicles must stop, and pass it in `PLACES`, with the light's region in `LIGHT`:

```bash
LIGHT=0.40,0.10,0.43,0.22 PLACES=camera.toml ./red-light.sh /dev/video0   # a camera (0 on macOS)
```

Measure the light's region as [How the light is read](#how-the-light-is-read) says, tight around its housing, and put the stop line where the plates are when the vehicles reach it ([The line](#the-line)).

The file's format, its other keys and the event lines are those of the car counting example: see [The places file](../car-counting/README.md#the-places-file) and [The event lines](../car-counting/README.md#the-event-lines).

## Recipes

With `events.py` in a pipeline ending like `red-light.sh`'s, `... | vpipe-sink | ./events.py --anchor-part License_Plate stop.toml | jq ...`. These read every crossing of the event lines, crossings back `out` included, unlike `crossings.jq`:

| Answer | `jq` |
| :--- | :--- |
| Every crossing, with the light's state | `jq -c 'select(.event == "line_cross") \| {pts_ns, track_id, class, light: .context["traffic light"][0].state}'` |
| The crossings on red only | `jq -c 'select(.event == "line_cross" and (.context["traffic light"][0].state // "" \| split(",") \| index("red")))'` |
| The number of crossings by state, at the end (`{"yellow":3,"red":2,"green":1}`) | `jq -n -c 'reduce (inputs \| select(.event == "line_cross")) as $e ({}; .[$e.context["traffic light"][0].state // "none"] += 1)'` |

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

## Limits

- **One frame's state.** A crossing takes the state that the classifier read on its frame, with no smoothing over the frames before it: a misread frame gives a wrong `red`. Here, the readings were the same on every frame of a phase.
- **One light per region.** For several lights, give `vpipe-classify` one `--roi` each, with classes of their own (`light left`, `light right`), and read each one's state in `context`.
- **A plate needs to be seen.** A vehicle whose plate isn't detected near the line doesn't cross it, and one whose plate is unread in the 2 seconds after its crossing gets `"plate": null`. The OCR model reads plates of 65 countries; read the ALPR example for its limits.
- **Tracked vehicles only.** A vehicle whose track breaks while it crosses the line isn't reported: its new track starts on the other side.
- **The light's position is fixed.** A camera that moves, or a video edited from several framings, needs the region of each framing. `hongkong.mp4`'s light is drawn at the same place on all of its shots.

## Models and data

`get-models.sh` downloads them from their authors. None is part of vpipe, and each keeps its own license:

| File | What it is | Source | License |
| :--- | :--- | :--- | :--- |
| `yolo26n.onnx` | YOLO26n trained on COCO's 80 classes, end-to-end `(1, 300, 6)`. Exported by you, not downloaded: `get-models.sh` prints the command | [Ultralytics](https://docs.ultralytics.com/models/yolo26/) | AGPL-3.0 |
| `traffic_light_classifier_mobilenetv2_batch_1.onnx`, `lamp_labels.txt` | MobileNetV2 that reads a traffic light's state, 11 classes, `(1, 3, 224, 224)` input, and their names | [AutowareFoundation/traffic_light_classifier](https://huggingface.co/AutowareFoundation/traffic_light_classifier), tag v4.0 | Apache-2.0 |
| `alpr_26n.onnx` | YOLO26n trained on license plates, one class `License_Plate` | [ishaqinu/yolo26n-license-plate-detection](https://huggingface.co/ishaqinu/yolo26n-license-plate-detection) | AGPL-3.0 |
| `cct_s_v2_global.onnx` | A plate OCR for 65 countries: a `64×128` RGB crop in, up to 10 characters out | [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), release `arg-plates` | MIT (repository) |
| `hongkong.mp4` | 27 seconds of a street in Hong Kong at night, 1920×1012, with a traffic light drawn in its top-right corner (`traffic_video_modified.mp4`) | [farzadnekouei/license-plate-recognition-for-red-light-violation](https://www.kaggle.com/datasets/farzadnekouei/license-plate-recognition-for-red-light-violation) on Kaggle, from a [Videvo](https://www.videvo.net/video/cars-trucksbus-and-taxis-on-the-highway-in-victoria-city/1619206/) clip | Unknown on Kaggle; the footage is Videvo's, with its watermark |

The classifier and the plate detector are pinned to a commit, and the video to the dataset's version 1, so that the example keeps reporting the same crossings. Kaggle's API sends a public dataset's file without an account, as a zip, which `get-models.sh` unpacks. `VPIPE_MODELS` changes the models folder.
