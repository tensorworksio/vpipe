# `vpipe-reid` — Re-ID embeddings of detections

Gives the boxes of a detector a **Re-ID embedding**: a vector that describes how the object looks, from an ONNX re-identification model. Two boxes of one person, in two cameras or a minute apart, get embeddings that point the same way, and two people dressed differently get embeddings that don't. [`vpipe-track --reid`](../vpipe-track/README.md#appearance-re-id) uses them to keep each person's id where their place on the floor alone can't tell them apart.

```bash
vpipe-source --video cam0.mp4 \
  | vpipe-detect --onnx yolo26n.onnx --classes person \
  | vpipe-reid --onnx resnet50_market1501_aicity156.onnx --on person \
  | vpipe-sink | jq -c '[.detections[] | .attributes.reid | length]'
```

```json
[256,256,256]
```

| Field | Content |
| :--- | :--- |
| `attributes.<attribute>` | The box's embedding: the model's D values (256 for NVIDIA's model), scaled to a length of 1 and rounded to 4 decimals, about 2 KB of JSON per box. `<attribute>` is `--attribute`, `reid` by default |

Other attributes of the detection are kept. Since each embedding has a length of 1, the **cosine similarity** of two boxes is the dot product of their embeddings, from -1 to 1: on the [people tracking example](../../examples/people-tracking/README.md)'s warehouse, two boxes of one person score 0.6 to 0.7 on average, and two of different people 0.25. A script after `vpipe-sink` compares them the same way:

```python
similarity = sum(a * b for a, b in zip(first["attributes"]["reid"], second["attributes"]["reid"]))
```

A single box can look like no one: a person half hidden by another, or cut by the frame's edge, gets an embedding of both, or of a part. Compare the embeddings of a tracked object over several frames, as `vpipe-track --reid` does, rather than one box.

## Options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--onnx PATH` | required | The model: a path, or a file name in the models folder (`~/.local/share/vpipe/models`, or `$VPIPE_MODELS`) |
| `--on A,B` | all | Classes of the detections to describe (`person`) |
| `--attribute NAME` | `reid` | The attribute that receives the embedding |
| `--mean R,G,B` | ImageNet's, `123.675,116.28,103.53` | Subtracted from the pixels, in `[0, 255]`, of a float input. One value applies to the three channels |
| `--std R,G,B` | ImageNet's, `58.395,57.12,57.375` | Then divides them |
| `--batch N` | 8 | Most crops run at once, for a model without a fixed batch size. Batches of 1, 2, 4, … up to N are compiled when the plugin starts, and each frame's crops go to the smallest one they fit in |
| `--on-error` | `pass` | See [When a line fails](../../python/vpipe/README.md#when-a-line-fails) |

## Models

`vpipe-reid` runs models with:

- one RGB image input of a fixed size, `(N, H, W, 3)` or `(N, 3, H, W)`, usually 256×128 for people. A **uint8** input is given the pixels as they are, and the model normalizes them itself. A **float** input is given `(pixel - mean) / std`, per channel, with ImageNet's values by default, as most Re-ID models are trained (torchreid, fast-reid, NVIDIA's TAO). The batch size `N` can be fixed, in which case each batch is padded with black crops up to it, or left free,
- an output of rank 2, `(N, D)`: an embedding of D values per image. The first such output is used, and scaled to a length of 1 on the device, whatever the model's own scale.

Each box is stretched to the model's input size, without keeping its aspect ratio, as the models are trained.

**NVIDIA's ReIdentificationNet**, which the [people tracking example](../../examples/people-tracking/README.md) downloads, is a ResNet50 trained on [Market-1501](https://zheng-lab.cecs.anu.edu.au/Project/project_reid.html) and on 156 people of the AI City Challenge 2023, 148 of them synthetic, made for NVIDIA's multi-camera tracking. NGC publishes it [as ONNX](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/reidentificationnet) (`deployable_v1.2`, "ready for commercial use"), with a free batch size, a 256×128 float input normalized with ImageNet's mean (its scale, 1/57.6, is within 1% of ImageNet's standard deviations: the defaults fit), and 256 values per embedding. vpipe downloads no model itself: the example's `get-models.sh` fetches it from NGC.

On the example's synthetic warehouse, it finds the right person among the others 94% of the time in another camera at the same moment, and 83 to 89% a minute later. [OSNet](https://huggingface.co/qualcomm/OSNet) (MIT, Market-1501 only, a fixed batch of 1) gets 59% and 25% there: trained on street-level photos of real people, it tells apart few of these people seen from above. Choose a model trained on views like your cameras'.

## How a frame is processed

```mermaid
flowchart LR
    SHM[("Frame in shared memory")] -->|"crop_batch, on the host:<br/>the boxes of --on,<br/>stretched to 256×128"| GPU
    subgraph GPU ["On the device"]
        NORM["(pixel - mean) / std"] --> MODEL["model (TinyJit, one per batch size):<br/>(N, D) embeddings"] --> UNIT["scaled to a length of 1"]
    end
    GPU -->|"N × D floats"| JSON["attributes.reid"]
```

The crops are made on the host, from the frame in shared memory, with [`crop_batch`](../../python/vpipe/README.md#from-frames-to-tinygrad-tensors-vpipetensor_bridge): only they are copied to the device, as uint8, not the whole frame, and they always have the model's shape, so the model is compiled once per batch size. These steps are the SDK's [`CropModel`](../../python/vpipe/README.md#models-on-crops-vpipecrop_model): this plugin adds the scaling of each embedding, on the device.

## Speed

On an RTX 2070 (CUDA), NVIDIA's ResNet50 takes 2.9 ms per person in a batch of 8, and 7.5 ms alone, once Tinygrad has searched its kernels (`JITBEAM=2`): the first start searches them for each batch size, about half an hour in all, and caches them. Without the search, it takes 13.5 ms per person in a batch of 8.

## Testing

[`tests/test_reid.py`](./tests/test_reid.py) runs the tiny image classifier of `vpipe-classify`'s tests (`tiny_classifier_onnx` in the repository's [`tests/helpers.py`](../../tests/helpers.py)) as a Re-ID model: its output, the mean of each color channel, points to the color of the crop, which checks that each box's own pixels reach the model, in every batch size, layout and input type, and that the embeddings have a length of 1. The repository's [`tests/test_vpipe_reid.py`](../../tests/test_vpipe_reid.py) runs the `vpipe-reid` command after `vpipe-detect`, between `vpipe-source` and `vpipe-sink`.

## Need a variant?

An embedding model with another input or output is a plugin of its own: start from [Write your first plugin](../README.md#write-your-first-plugin), then [Run a model](../README.md#run-a-model), whose sketch is a Re-ID plugin.
