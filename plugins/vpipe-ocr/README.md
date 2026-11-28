# `vpipe-ocr` — Text recognition inside detections

Reads the text inside the boxes of a detector, such as license plates, with an ONNX text recognition model, and adds it to each detection's `attributes`:

```bash
vpipe-source --video street.mp4 \
  | vpipe-detect --onnx alpr_26n.onnx --conf 0.1 \
  | vpipe-track \
  | vpipe-ocr --onnx cct_s_v2_global.onnx --alphabet 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_ --min-width 40 \
  | vpipe-sink | jq -c '[.detections[] | {track_id, text: .attributes.text}]'
```

```json
[{"track_id":5,"text":"AJ415TR"},{"track_id":9,"text":"DX279BR"}]
```

| Field | Content |
| :--- | :--- |
| `attributes.text` | The text read inside the box. A detection where nothing was read (only padding) gets no `text` |
| `attributes.text_score` | The mean probability of the characters of `text`, in `[0, 1]`, rounded to 4 decimals |

Other attributes of the detection are kept. A single frame can misread a character (`AJ413TM` for `AJ415TR`, on a plate 60 pixels wide): put a tracker in front, so that the reads of one object can be compared across frames.

## Options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--onnx PATH` | required | The model: a path, or a file name in the models folder (`~/.local/share/vpipe/models`, or `$VPIPE_MODELS`) |
| `--alphabet CHARS` | required | The characters the model scores, in its order, padding or blank included. Its length must be the model's number of characters per position |
| `--classes A,B` | all | Classes of the detections to read (`License_Plate`) |
| `--pad C` | `_` | The character to drop: the padding of a fixed-slot model, or the blank of a CTC model. `''` drops none. It must be in `--alphabet` |
| `--ctc` | off | A CTC model: a character repeated on the next positions is read once, before the blanks are dropped |
| `--min-width PX` | 0 | Skips the boxes narrower than this, in frame pixels. Plates under 40 pixels are rarely readable |
| `--batch N` | 4 | Most crops read at once. Batches of 1, 2, 4, … up to N are compiled when the plugin starts, and each frame's crops go to the smallest one they fit in |
| `--on-error` | `pass` | See [When a line fails](../../python/vpipe/README.md#when-a-line-fails) |

## Models

`vpipe-ocr` runs models with:

- one image input of a fixed size, `(N, H, W, C)` or `(N, C, H, W)`, with C = 3 (RGB) or 1 (gray, converted with the BT.601 weights). A **uint8** input is given the pixels as they are, and the model normalizes them itself. A **float** input is given pixels in `[0, 1]`. The batch size `N` can be fixed, or left free, in which case batches of several sizes are compiled,
- an output of rank 3, `(N, T, C)`: the score of each of the C characters of the alphabet at each of T positions. The first such output is used, and the others are ignored (fast-plate-ocr's `region`, for instance). Probabilities are used as they are, and logits go through a softmax.

Each position reads its most likely character. A fixed-slot model pads the text up to T characters with `--pad`. A CTC model writes the blank (`--pad`) between characters, and repeats a character over several positions, which `--ctc` reads once.

**License plates: [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr).** Its models (MIT repository) read the plates of 65 countries and are published as ONNX files with their alphabet, in the `arg-plates` release. `cct_s_v2_global` takes a `64×128` RGB uint8 plate, stretched, and reads up to 10 characters:

```bash
cd ~/.local/share/vpipe/models
curl -LO https://github.com/ankandrew/fast-plate-ocr/releases/download/arg-plates/cct_s_v2_global.onnx
curl -LO https://github.com/ankandrew/fast-plate-ocr/releases/download/arg-plates/cct_s_v2_global_plate_config.yaml
grep -E '^(alphabet|pad_char)' cct_s_v2_global_plate_config.yaml   # what --alphabet and --pad take
```

Models that normalize their input differently, such as PaddleOCR's (`[-1, 1]`), or that decode with an attention decoder (TrOCR), need their own plugin: see [Write your first plugin](../README.md#write-your-first-plugin).

## How a frame is processed

```mermaid
flowchart LR
    SHM[("Frame in shared memory")] -->|"crop_batch, on the host:<br/>the boxes of --classes,<br/>stretched to 64×128"| GPU
    subgraph GPU ["On the device"]
        MODEL["model (TinyJit, one per batch size):<br/>(N, 10, 37) probabilities"]
    end
    GPU -->|"N × 1.5 KB"| HOST
    subgraph HOST ["On the host (NumPy)"]
        DEC["most likely character per position,<br/>--ctc, drop --pad"]
    end
    HOST --> JSON["attributes.text, text_score"]
```

The crops are made on the host, from the frame in shared memory, with [`crop_batch`](../../python/vpipe/README.md#from-frames-to-tinygrad-tensors-vpipetensor_bridge): only the plates are copied to the device (24 KB each), not the whole frame, and they always have the model's shape, so the model is compiled once per batch size. The copy is the first step of the model's `TinyJit` function, which replays it with the kernels. These steps are the SDK's [`CropModel`](../../python/vpipe/README.md#models-on-crops-vpipecrop_model): this plugin adds the alphabet's check and the decoding of the text.

## Speed

Measured with `cct_s_v2_global` on an RTX 2070 (CUDA):

| Step | Time |
| :--- | :--- |
| Crops, on the host | ~0.3 ms per plate |
| One plate (batch of 1): crop, copy, model and readback | ~5 ms |
| Four plates (batch of 4) | ~13 ms |
| Warm-up, before the first frame (batches of 1, 2 and 4) | ~14 s |
| `vpipe-detect` (plates) + `vpipe-track` + `vpipe-ocr` on a 1080p street video | 45 fps |

With `JITBEAM=2`, Tinygrad searches faster kernels, once, and caches them: one plate then takes ~2 ms and four ~5 ms, after a 25-minute first start. See the [ALPR example](../../examples/alpr/README.md#speed).

## Testing

[`tests/test_ocr.py`](./tests/test_ocr.py) builds a tiny text recognition model with the `onnx` package (`tiny_ocr_onnx` in the repository's [`tests/helpers.py`](../../tests/helpers.py)): it reads `BC` in bright crops and `AC` in dark ones, which checks that each box's own pixels reach the model, in every batch size and input layout. The repository's [`tests/test_vpipe_ocr.py`](../../tests/test_vpipe_ocr.py) runs the `vpipe-ocr` command after `vpipe-detect`, between `vpipe-source` and `vpipe-sink`.

## Need a variant?

A text model with another input or output, or another way to decode its characters, is a plugin of its own: start from [Write your first plugin](../README.md#write-your-first-plugin), then [Run a model](../README.md#run-a-model). This plugin's [`__init__.py`](./src/vpipe_ocr/__init__.py) shows how to run a model on the crops of the detections.
