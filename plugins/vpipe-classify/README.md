# `vpipe-classify` — Image classification of detections

Gives the boxes of a detector a label, such as the state of a traffic light or the color of a car, with an ONNX image classifier, and adds it to each detection's `attributes`. For a camera that doesn't move, it can classify [fixed regions](#fixed-regions) of the frame instead, with no detector:

```bash
vpipe-source --video street.mp4 \
  | vpipe-detect --onnx yolo26n.onnx --classes "traffic light" \
  | vpipe-classify --onnx traffic_light_classifier_mobilenetv2_batch_4.onnx --labels lamp_labels.txt \
      --on "traffic light" --attribute state \
      --mean 123.675,116.28,103.53 --std 58.395,57.12,57.375 \
  | vpipe-sink | jq -c '[.detections[] | .attributes | {state, state_score}]'
```

```json
[{"state":"red","state_score":0.9998},{"state":"red","state_score":0.9971}]
```

| Field | Content |
| :--- | :--- |
| `attributes.<attribute>` | The class the model finds most likely for the box: its name (`red`), or its number when the model has no names. `<attribute>` is `--attribute`, `label` by default |
| `attributes.<attribute>_score` | Its probability, in `[0, 1]`, rounded to 4 decimals |

Other attributes of the detection are kept. These keys are free-form for the protocol: the next stages, `jq` or a script after `vpipe-sink`, read them by the name given with `--attribute`. A single frame can be misread: put a tracker after it, so that the labels of one object can be compared across frames.

## Options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--onnx PATH` | required | The model: a path, or a file name in the models folder (`~/.local/share/vpipe/models`, or `$VPIPE_MODELS`) |
| `--labels FILE` | the model's | Class names, one per line, in the order of the model's classes: a path, or a file name in the models folder. For a model that has none in its file, or to rename its classes. Their number must be the model's |
| `--on A,B` | all, without `--roi` | Classes of the detections to classify (`traffic light`). With `--roi` and no `--on`, only the regions are classified |
| `--roi X1,Y1,X2,Y2:CLASS` | none | A fixed region of the frame, added as a detection of `CLASS` (score 1) on every frame, then classified. Its corners are relative to the frame's width and height, in `[0, 1]`, like the points of [`vpipe-view --draw`](../../crates/vpipe-cli/README.md#vpipe-view). The class may contain spaces, but not `:`. Repeatable. See [Fixed regions](#fixed-regions) |
| `--attribute NAME` | `label` | The attribute that receives the class, next to `NAME_score` |
| `--mean R,G,B` | `0` | Subtracted from the pixels, in `[0, 255]`, of a float input. One value applies to the three channels |
| `--std R,G,B` | `255` | Then divides them. With the defaults, the model gets pixels in `[0, 1]` |
| `--batch N` | 4 | Most crops classified at once, for a model without a fixed batch size. Batches of 1, 2, 4, … up to N are compiled when the plugin starts, and each frame's crops go to the smallest one they fit in |
| `--on-error` | `pass` | See [When a line fails](../../python/vpipe/README.md#when-a-line-fails) |

## Models

`vpipe-classify` runs models with:

- one RGB image input of a fixed size, `(N, H, W, 3)` or `(N, 3, H, W)`. A **uint8** input is given the pixels as they are, and the model normalizes them itself. A **float** input is given `(pixel - mean) / std`, per channel: pixels in `[0, 1]` by default, as Ultralytics' classifiers (`yolo11n-cls`, …) take them, or ImageNet's normalization (`--mean 123.675,116.28,103.53 --std 58.395,57.12,57.375`) for most models trained with PyTorch tools (torchvision, mmpretrain, timm). The batch size `N` can be fixed, in which case each batch is padded with black crops up to it, or left free,
- an output of rank 2, `(N, C)`: the score of each of the C classes. The first such output is used. Probabilities are used as they are, and logits go through a softmax,
- their class names in the file's metadata (`names`), as Ultralytics writes them, or in a labels file given with `--labels`.

Each box is stretched to the model's input size, without keeping its aspect ratio, as most classifiers of small objects are trained. The box should be tight around the object: a classifier reads what fills the crop.

**Traffic lights: [Autoware's classifier](https://huggingface.co/AutowareFoundation/traffic_light_classifier).** A MobileNetV2 (Apache-2.0) that reads the state of a car traffic light in a `224×224` crop: `green`, `yellow`, `red`, a red light with arrows (`left,red`, `red,right`, …), or `unknown`. It was trained on Japanese traffic lights, and reads European and American ones too, if their box is tight. It is published for fixed batches of 1, 4 and 6, with its class names in `lamp_labels.txt`, and takes ImageNet's normalization:

```bash
cd ~/.local/share/vpipe/models
model=https://huggingface.co/AutowareFoundation/traffic_light_classifier/resolve/v4.0
curl -LO "$model/traffic_light_classifier_mobilenetv2_batch_4.onnx"
curl -LO "$model/lamp_labels.txt"
```

What it read, measured on two videos with `vpipe-detect --onnx yolo26n.onnx` in front:

| Video | Result |
| :--- | :--- |
| American traffic lights, close (1080p, a red light that turns green after 12 s) | `red` on every box until the change, then `green` within a second. The signal head next to the lights reads `unknown` |
| A Paris avenue (1080p), a red light 10×18 pixels far away, from a fixed [`--roi`](#fixed-regions) | `red` on 302 frames of 302. A region of 120×120 pixels around it reads `unknown` |
| Autoware's sample crops (1,045 Japanese traffic lights) | 82 to 85 % right. Almost every miss is `unknown`, about 1 % a wrong color |

A traffic light far from the camera, 10 pixels wide, is barely seen by a COCO detector such as `yolo26n` (a score of 0.03 to 0.05 on the Paris avenue). The classifier still reads it from a tight box: give it as a fixed region.

## Fixed regions

A camera that doesn't move sees its traffic lights, parking spaces or doors at the same place in every frame. Instead of detecting them, give their boxes with `--roi`: each one is added to the line's `detections` on every frame, as a detection of its class with a score of 1, and classified. The next stages see it like any other detection: `vpipe-track` gives it a `track_id`, and `vpipe-view` draws it.

```bash
vpipe-source --rtsp rtsp://camera/stream \
  | vpipe-classify --onnx traffic_light_classifier_mobilenetv2_batch_4.onnx --labels lamp_labels.txt \
      --roi "0.5063,0.6213,0.5109,0.6380:traffic light" --attribute state \
      --mean 123.675,116.28,103.53 --std 58.395,57.12,57.375 \
  | vpipe-sink | jq -c '.detections[] | select(.class == "traffic light") | .attributes.state'
```

The corners are relative to the frame, so the same region works at any resolution. To measure one, save a frame of the camera and read the pixels of the object's corners in an image viewer, then divide them by the frame's width and height:

```bash
ffmpeg -i rtsp://camera/stream -frames:v 1 frame.png   # 1920x1080
# the light spans x 972..981, y 671..689: 972/1920, 671/1080, 981/1920, 689/1080
```

Check the region by drawing it with `vpipe-view --draw poly:0.5063,0.6213:0.5109,0.6213:0.5109,0.6380:0.5063,0.6380`. Keep it **tight around the object**: the classifier reads the whole crop, and a light in the middle of its surroundings reads `unknown`. With `--on`, the regions and the detections of those classes are classified together.

## How a frame is processed

```mermaid
flowchart LR
    SHM[("Frame in shared memory")] -->|"crop_batch, on the host:<br/>the boxes of --on and --roi,<br/>stretched to 224×224"| GPU
    subgraph GPU ["On the device"]
        NORM["(pixel - mean) / std"] --> MODEL["model (TinyJit, one per batch size):<br/>(N, C) scores"]
    end
    GPU -->|"N × C floats"| HOST
    subgraph HOST ["On the host (NumPy)"]
        BEST["softmax if needed,<br/>best class per box"]
    end
    HOST --> JSON["attributes.label, label_score"]
```

The crops are made on the host, from the frame in shared memory, with [`crop_batch`](../../python/vpipe/README.md#from-frames-to-tinygrad-tensors-vpipetensor_bridge): only they are copied to the device, as uint8, not the whole frame, and they always have the model's shape, so the model is compiled once per batch size. The copy is the first step of the model's `TinyJit` function, which replays it with the normalization and the kernels.

## Speed

On an RTX 2070 (CUDA), `vpipe-detect` (`yolo26n`) and `vpipe-classify` (Autoware's classifier, batches of 4) read a 1080p video at 47 fps, three traffic lights per frame. The warm-up, before the first frame, takes 5 s.

## Testing

[`tests/test_classify.py`](./tests/test_classify.py) builds a tiny image classifier with the `onnx` package (`tiny_classifier_onnx` in the repository's [`tests/helpers.py`](../../tests/helpers.py)): it scores each color channel of its input, so a red crop is `red` and a blue one `blue`, which checks that each box's own pixels reach the model, in every batch size, layout and input type, and that `--mean` and `--std` are applied. The repository's [`tests/test_vpipe_classify.py`](../../tests/test_vpipe_classify.py) runs the `vpipe-classify` command after `vpipe-detect`, between `vpipe-source` and `vpipe-sink`.
