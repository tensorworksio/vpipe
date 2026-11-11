# `vpipe-events` — Events of tracked objects

Turns the frame lines of tracked objects into **event lines**: one when an object appears, one when one of its attributes gets a value or changes it, and one when it's gone. Put it after `vpipe-sink`, with [`vpipe-track`](../vpipe-track/README.md) before the sink:

```bash
vpipe-source --video street.mp4 \
  | vpipe-detect --onnx yolo26n.onnx --conf 0.1 --classes car,truck,bus,motorcycle \
  | vpipe-detect --onnx alpr_26n.onnx --conf 0.1 \
  | vpipe-track --attach License_Plate:car,truck,bus,motorcycle \
  | vpipe-ocr --onnx cct_s_v2_global.onnx --classes License_Plate --min-width 40 \
      --alphabet 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_ --pad _ \
  | vpipe-sink \
  | vpipe-events \
  | jq -c 'select(.event == "track_end" and .attributes.License_Plate.text)
      | {track_id, class, plate: .attributes.License_Plate.text, seconds: (.duration_ns / 1e9)}'
```

```json
{"track_id":1,"class":"car","plate":"DW111SN","seconds":2.268933333}
{"track_id":10,"class":"car","plate":"DG706NT","seconds":1.868533334}
{"track_id":6,"class":"car","plate":"CN582QM","seconds":6.239566666}
```

One line per car, with the plate read on it: the plate detections are attached to their car by `vpipe-track --attach`, and vote for it. It reads only the JSON, never a frame, so it holds no slot: it goes after `vpipe-sink`, like `jq`. **It writes only event lines:** the frame lines stop there.

## Events

These are the lines of one car of [`examples/alpr`](../../examples/alpr/README.md), on the first 300 frames of `paris.mp4`:

```json
{"event":"track_start","source":"/vpipe_cam1","frame_id":87,"timestamp_ns":1794409414751985405,"pts_ns":2902900000,"track_id":14,"class":"car","score":0.7722,"bbox":[1578.5,762.8,1920.0,1072.0],"attributes":{}}
{"event":"track_update","source":"/vpipe_cam1","frame_id":103,"timestamp_ns":1794409415258728366,"pts_ns":3436766666,"track_id":14,"class":"car","score":0.9134,"bbox":[1363.8,731.8,1865.6,1072.2],"attributes":{"License_Plate":{"text":"AJ15TR","text_score":1.0,"text_votes":3}},"attribute":"License_Plate.text","value":"AJ15TR"}
{"event":"track_update","source":"/vpipe_cam1","frame_id":108,"timestamp_ns":1794409415404357142,"pts_ns":3603600000,"track_id":14,"class":"car","score":0.9215,"bbox":[1324.8,724.9,1765.1,1068.0],"attributes":{"License_Plate":{"text":"AJ415TR","text_score":0.3924,"text_votes":3}},"attribute":"License_Plate.text","value":"AJ415TR"}
{"event":"track_end","source":"/vpipe_cam1","frame_id":299,"timestamp_ns":1794409421763500605,"pts_ns":9976633333,"track_id":14,"class":"car","score":0.7497,"bbox":[1027.0,715.8,1105.6,784.0],"attributes":{"License_Plate":{"text":"AJ415TR","text_score":0.6944,"text_votes":63}},"start_frame_id":87,"start_timestamp_ns":1794409414751985405,"start_pts_ns":2902900000,"duration_ns":7073733333,"frames":210}
```

| `event` | When | Its own fields |
| :--- | :--- | :--- |
| `track_start` | On the first frame of a `track_id`: when `vpipe-track` confirms an object | — |
| `track_update` | When a voted attribute gets a value, or another value takes the lead (see [Votes](#votes)) | `attribute`: its name, `License_Plate.text` for a child's. `value`: its new value |
| `track_end` | Once the object wasn't seen for more than `--end-after` frames, at the end of the input, or when its source starts over | `start_frame_id`, `start_timestamp_ns`, `start_pts_ns` (when the frames have a `pts_ns`): its first frame. `duration_ns`: from its first frame to its last, in the video (`pts_ns`) when the frames have a time in the video, on the source's clock (`timestamp_ns`) otherwise. `frames`: the frames that saw it |

Each event follows the protocol's [event lines](../../crates/vpipe-cli/README.md#event-lines) (`vpipe.check_event`), and carries the object's state:

- `source`, `frame_id`, `timestamp_ns` and `pts_ns`: the frame of the event. A `track_end` is at the **last frame that saw the object**, so it comes after the events of later frames.
- `class`: the class the object was given with the most confidence (the sum of its scores), since a detector may call a car a truck on one frame. `score` and `bbox` are those of its last detection.
- `attributes`: its voted attributes, each with `<name>_score`, the share of the vote's weight that its value got, and `<name>_votes`, its number of reads. The attributes of its children are under the child's class.

`track_update` is the first value of an attribute, for a rule that must act at once (an alert on a plate). It can be wrong, and corrected by a later `track_update`: a far, small plate is misread more often, and the right read comes as the car gets closer (`AJ15TR`, then `AJ415TR`, above). **`track_end` holds the vote of the whole track**: select it for one line per object.

```mermaid
stateDiagram-v2
    [*] --> tracked: track_start, on a new track_id
    tracked --> tracked: track_update, when a value is voted or changes
    tracked --> lost: missing from a frame
    lost --> tracked: seen again
    lost --> [*]: track_end, after more than --end-after frames
    tracked --> [*]: track_end, at the end of the input or a restart
```

## Votes

A detection's string attributes are votes for its track: `text` from [`vpipe-ocr`](../vpipe-ocr/README.md), `state` from a classifier, … Each read weighs its `<name>_score` (`text_score`), or the detection's `score` when the attribute has none. A value becomes the track's once it has the highest total weight, and was read at least `--min-votes` times (3). A read of high confidence outweighs several doubtful ones, and a single read isn't enough.

Other attributes (numbers, lists, objects, empty strings) aren't voted on.

## Children

A detection with a `parent_track_id` (written by [`vpipe-track --attach`](../vpipe-track/README.md#attaching-parts-to-their-object)) is part of another object, like a plate of its car. It has **no events of its own**: its attributes are votes for its parent, under its class (`attributes.License_Plate.text`).

- **Only tracked children vote.** `vpipe-track` attaches untracked detections too, which `vpipe-view` shows, but these are the doubtful ones: on `examples/alpr/paris.mp4`, voting only tracked plates gives the right plate to each of the six cars whose plate can be read.
- **A child keeps its last parent**, on a frame where it has none: its parent wasn't tracked on that frame.
- **An object that gets a parent stops being an object of its own:** a plate tracked before its car ends (`track_end`), and gives its reads to its car.
- **One level.** The children of a child give their votes to nobody.

## Sources and frames

- **Each source has its own tracks**, by `memory.shm_name`. A frame of one source doesn't age the tracks of another: their tracks end on their own frames, or at the end of the input.
- **Frames are counted with `frame_id`,** which includes the frames a live source skipped (`--leaky downstream`), like `vpipe-track` counts them: match `--end-after` to its `--track-buffer` (30). A line without `frame_id` is the next frame; one without `timestamp_ns` gets the time it was read.
- **A source that starts over** (its `frame_id` goes back, under the same arena name) ends all its tracks first.
- **Event lines that come in go out as they are.**
- **A line that isn't valid is dropped**, and reported on `stderr`: `--on-error drop` is the default here, since the frame lines don't go on. The tracks stay as they were.

## Options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--end-after N` | 30 | A track ends once its object wasn't seen for more than `N` frames. Match `vpipe-track --track-buffer`, the frames after which a lost object gets a new `track_id` |
| `--min-votes N` | 3 | The reads a value needs to become an attribute of its track |
| `--on-error` | `drop` | See [When a line fails](../../python/vpipe/README.md#when-a-line-fails) |

## Testing

[`tests/test_tracks.py`](./tests/test_tracks.py) runs the tracks of one source on checked detections: starts and ends, votes and their weights, children voting for their parent. [`tests/test_events.py`](./tests/test_events.py) runs the plugin on JSON lines: several sources, a source that starts over, bad lines, and the command itself, with the tracks it ends at the end of its input.
