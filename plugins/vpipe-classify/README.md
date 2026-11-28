# `vpipe-classify` — Image classification of detections

Gives the boxes of a detector a label, such as the kind of a vehicle or the state of a traffic light, with an ONNX image classifier, and adds it to each detection's `attributes`. For a camera that doesn't move, it can classify [fixed regions](#fixed-regions) of the frame instead, with no detector:

```bash
vpipe-source --video street.mp4 \
  | vpipe-detect --onnx yolo26n.onnx --classes car,truck,bus \
  | vpipe-classify --onnx yolo26n-cls.onnx --on car,truck,bus --attribute kind \
  | vpipe-sink | jq -c '[.detections[] | {class, kind: .attributes.kind, score: .attributes.kind_score}]'
```

```json
[{"class":"car","kind":"minivan","score":0.8366},{"class":"car","kind":"jeep","score":0.4825}]
```

| Field | Content |
| :--- | :--- |
| `attributes.<attribute>` | The class the model finds most likely for the box: its name (`minivan`), or its number when the model has no names. `<attribute>` is `--attribute`, `label` by default |
| `attributes.<attribute>_score` | Its probability, in `[0, 1]`, rounded to 4 decimals |

Other attributes of the detection are kept. These keys are free-form for the protocol: the next stages, `jq` or a script after `vpipe-sink`, read them by the name given with `--attribute`. [`vpipe-view`](../../crates/vpipe-cli/README.md#vpipe-view) shows the label at the end of the box's (`car #3 0.91 minivan`). A single frame can be misread: put a tracker after it, so that the labels of one object can be compared across frames.

## Options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--onnx PATH` | required | The model: a path, or a file name in the models folder (`~/.local/share/vpipe/models`, or `$VPIPE_MODELS`) |
| `--labels FILE` | the model's | Class names, one per line, in the order of the model's classes: a path, or a file name in the models folder. For a model that has none in its file, or to rename its classes. Their number must be the model's |
| `--on A,B` | all, without `--roi` | Classes of the detections to classify (`car,truck`). With `--roi` and no `--on`, only the regions are classified |
| `--roi X1,Y1,X2,Y2:CLASS` | none | A fixed region of the frame, added as a detection of `CLASS` (score 1) on every frame, then classified. Its corners are relative to the frame's width and height, in `[0, 1]`, like the points of [`vpipe-view --draw`](../../crates/vpipe-cli/README.md#vpipe-view). The class may contain spaces, but not `:`. Repeatable. See [Fixed regions](#fixed-regions) |
| `--attribute NAME` | `label` | The attribute that receives the class, next to `NAME_score` |
| `--mean R,G,B` | `0` | Subtracted from the pixels, in `[0, 255]`, of a float input. One value applies to the three channels |
| `--std R,G,B` | `255` | Then divides them. With the defaults, the model gets pixels in `[0, 1]` |
| `--batch N` | 4 | Most crops classified at once, for a model without a fixed batch size. Batches of 1, 2, 4, … up to N are compiled when the plugin starts, and each frame's crops go to the smallest one they fit in |
| `--on-error` | `pass` | See [When a line fails](../../python/vpipe/README.md#when-a-line-fails) |

## Models

`vpipe-classify` runs models with:

- one RGB image input of a fixed size, `(N, H, W, 3)` or `(N, 3, H, W)`. A **uint8** input is given the pixels as they are, and the model normalizes them itself. A **float** input is given `(pixel - mean) / std`, per channel: pixels in `[0, 1]` by default, as Ultralytics' classifiers take them, or ImageNet's normalization (`--mean 123.675,116.28,103.53 --std 58.395,57.12,57.375`) for most models trained with other PyTorch tools (torchvision, mmpretrain, timm). The batch size `N` can be fixed, in which case each batch is padded with black crops up to it, or left free,
- an output of rank 2, `(N, C)`: the score of each of the C classes. The first such output is used. Probabilities are used as they are, and logits go through a softmax,
- their class names in the file's metadata (`names`), as Ultralytics writes them, or in a labels file given with `--labels`.

Each box is stretched to the model's input size, without keeping its aspect ratio. The box should be tight around the object: a classifier reads what fills the crop.

**Getting a model: YOLO26 classifiers.** vpipe downloads no model itself. Export one with [Ultralytics](https://docs.ultralytics.com/tasks/classify/) into the models folder, with a fixed batch of 4 (Ultralytics' default, 1, runs the model once per box):

```bash
cd ~/.local/share/vpipe/models
uvx --from ultralytics yolo export model=yolo26n-cls.pt format=onnx batch=4
# downloads yolo26n-cls.pt, writes yolo26n-cls.onnx (224x224 input, 1000 classes) next to it
```

`yolo26n-cls` knows the 1,000 classes of ImageNet, with their names in its file: a dozen of them are vehicles (`minivan`, `jeep`, `sports_car`, `cab`, `pickup`, `moving_van`, …), the others are animals and objects. On the cars of a 1080p street video, the closest ones get a plausible kind (`minivan` with a score of 0.84), but a crop of a few dozen pixels often gets an unrelated object (`cassette_player`): keep the labels with a high score, or the boxes large enough. For classes of your own (a vehicle's color, a parking space free or taken), train a classifier on your crops with Ultralytics (`yolo classify train data=crops/ model=yolo26n-cls.pt`) and export it the same way: its class names come with it.

Models from other tools work too, with `--labels` for their class names and `--mean` and `--std` for their normalization, such as [Autoware's traffic light classifier](https://huggingface.co/AutowareFoundation/traffic_light_classifier), a MobileNetV2 that reads the state of a traffic light (`--labels lamp_labels.txt --mean 123.675,116.28,103.53 --std 58.395,57.12,57.375`): the [red light example](../../examples/red-light/README.md) runs it on a fixed region.

## Fixed regions

A camera that doesn't move sees its parking spaces, doors or traffic lights at the same place in every frame. Instead of detecting them, give their boxes with `--roi`: each one is added to the line's `detections` on every frame, as a detection of its class with a score of 1, and classified. The next stages see it like any other detection: `vpipe-track` gives it a `track_id`, and `vpipe-view` draws it. It also reads objects too small for a detector: a traffic light 10 pixels wide, far from the camera, is barely seen by `yolo26n` (a score of 0.03 to 0.05), but a classifier reads it from a tight region, as the [red light example](../../examples/red-light/README.md) does.

```bash
vpipe-source --rtsp rtsp://camera/stream \
  | vpipe-classify --onnx parking.onnx --attribute state \
      --roi "0.10,0.62,0.18,0.80:space 1" --roi "0.19,0.62,0.27,0.80:space 2" \
  | vpipe-sink | jq -c '[.detections[] | {space: .class, state: .attributes.state}]'
```

The corners are relative to the frame, so the same region works at any resolution. To measure one, save a frame of the camera and read the pixels of the object's corners in an image viewer, then divide them by the frame's width and height:

```bash
ffmpeg -i rtsp://camera/stream -frames:v 1 frame.png   # 1920x1080
# the object spans x 192..346, y 670..864: 192/1920, 670/1080, 346/1920, 864/1080
```

Check the region by drawing it with `vpipe-view --draw poly:0.10,0.62:0.18,0.62:0.18,0.80:0.10,0.80`. Keep it **tight around the object**: the classifier reads the whole crop, and an object in the middle of its surroundings is misread (a traffic light in a region ten times its size reads `unknown`). With `--on`, the regions and the detections of those classes are classified together.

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

The crops are made on the host, from the frame in shared memory, with [`crop_batch`](../../python/vpipe/README.md#from-frames-to-tinygrad-tensors-vpipetensor_bridge): only they are copied to the device, as uint8, not the whole frame, and they always have the model's shape, so the model is compiled once per batch size. The copy is the first step of the model's `TinyJit` function, which replays it with the normalization and the kernels. These steps are the SDK's [`CropModel`](../../python/vpipe/README.md#models-on-crops-vpipecrop_model): this plugin adds the class names and the best class.

## Speed

On an RTX 2070 (CUDA), `vpipe-detect` (`yolo26n`) and `vpipe-classify` (`yolo26n-cls`, exported with `batch=4`) read a 1080p street video at 27 fps, with 9 cars per frame. Exported with a batch of 1, the classifier runs once per car: 16 fps. The warm-up, before the first frame, takes 8 s.

## Testing

[`tests/test_classify.py`](./tests/test_classify.py) builds a tiny image classifier with the `onnx` package (`tiny_classifier_onnx` in the repository's [`tests/helpers.py`](../../tests/helpers.py)): it scores each color channel of its input, so a red crop is `red` and a blue one `blue`, which checks that each box's own pixels reach the model, in every batch size, layout and input type, and that `--mean` and `--std` are applied. The repository's [`tests/test_vpipe_classify.py`](../../tests/test_vpipe_classify.py) runs the `vpipe-classify` command after `vpipe-detect`, between `vpipe-source` and `vpipe-sink`.

## Need a variant?

A classifier that needs another pre-processing, or that writes more than one label, is a plugin of its own: start from [Write your first plugin](../README.md#write-your-first-plugin), then [Run a model](../README.md#run-a-model). This plugin's [`__init__.py`](./src/vpipe_classify/__init__.py) shows how to run a model on the crops of the detections.
