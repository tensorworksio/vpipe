# `vpipe-cli` — Unix Orchestration Tools (SISO & MIMO)

This crate holds the native binaries that do the **plumbing** of a pipeline: they bring frames into shared memory, route JSONL lines between parallel branches, and give slots back to the pool. They run no inference, start in milliseconds, and only touch `/dev/shm` through [`libvpipe-shm`](../libvpipe-shm/README.md).

| Binary | Status | Role | `ref_count` effect |
| :--- | :--- | :--- | :--- |
| [`vpipe-sink`](#vpipe-sink) | ✅ Available | End of the pipeline: releases the slot, passes the line through | −1 |
| [`vpipe-source`](#vpipe-source-planned) | 🚧 Planned | Decodes a video, an RTSP stream or a webcam into the ring buffer | 0 → 1 |
| [`vpipe-tee`](#vpipe-tee-planned) | 🚧 Planned | Copies each line to N outputs | +(N − 1) |
| [`vpipe-join`](#vpipe-join-planned) | 🚧 Planned | Merges the N copies of a frame back into one line | −(N − 1) |

---

## Where each tool acts

```mermaid
flowchart LR
    SRC["vpipe-source<br/>acquire: ref = 1"] --> DET["vpipe-detect"]
    DET --> TEE["vpipe-tee A B<br/>retain: ref = 2"]
    TEE -->|"FIFO A"| REID["vpipe-reid"]
    TEE -->|"FIFO B"| OCR["vpipe-ocr"]
    REID --> JOIN["vpipe-join<br/>merge by frame_id<br/>release: ref = 1"]
    OCR --> JOIN
    JOIN --> SINK["vpipe-sink<br/>release: ref = 0"]

    classDef rust fill:#dea584,stroke:#8b4513,color:#000
    class SRC,TEE,JOIN,SINK rust
```

Orange nodes are the binaries of this crate. The others are plugins (Python/Tinygrad).

---

## `vpipe-sink`

The last stage of every pipeline. For each line on `stdin`, it:

1. parses the JSON object,
2. if a `memory` object is present, opens the arena on first use (one `mmap` per `shm_name`, cached) and calls `release_slot(memory.slot_id)`,
3. writes the line **unchanged** to `stdout`.

```mermaid
flowchart TD
    IN["read a line from stdin"] --> EMPTY{"blank?"}
    EMPTY -->|"yes"| IN
    EMPTY -->|"no"| PARSE["parse a JSON object"]
    PARSE --> MEM{"has memory?"}
    MEM -->|"no"| OUT
    MEM -->|"yes"| OPEN["open arena once per shm_name<br/>(cached in a HashMap)"]
    OPEN --> REL["release_slot(slot_id)<br/>ref_count - 1"]
    REL --> OUT["write the line to stdout"]
    OUT --> IN
    PARSE -->|"error"| ERR["stderr: vpipe-sink: line N: reason<br/>drop the line, count it"]
    OPEN -->|"error"| ERR
    REL -->|"error"| ERR
    ERR --> IN
    IN -->|"EOF"| EXIT["exit 0, or 1 if any line failed"]
```

```bash
# Save the results
... | vpipe-sink > events.jsonl

# Or keep processing the metadata: the slot is already free, the pixels must no longer be read
... | vpipe-sink | jq -c '.detections[]' | mosquitto_pub -t vpipe/events -l
```

It only reads `memory.shm_name` and `memory.slot_id`: the arena layout comes from the arena header.

**Errors.** A bad line never stops the sink, because the lines after it still hold slots that must be released. A line is dropped from `stdout`, and reported on `stderr` with its line number, when it isn't a JSON object, when `memory.shm_name` or `memory.slot_id` is missing, when the arena can't be opened, when the slot is out of range, or on a double free. So only lines whose slot was actually released go downstream. At the end of input, the sink exits with status 1 if any line failed. Only I/O errors on `stdin` or `stdout` stop it early.

> [!NOTE]
> Since `vpipe-sink` echoes its input, anything placed after it sees the full metadata. It must not read pixels, though, because the slot may already be refilled by the source.

---

## `vpipe-source` *(planned)*

Opens a video source, creates the arena (`ShmArena::create`), then for each decoded frame: acquires a free slot, writes the RGB pixels, fills the header (`write_frame_meta`) and prints the [initial JSON line](../../README.md#the-message-format-jsonl). On exit, it waits until every slot is free again (`ref_count` 0), then removes the arena (`unlink`).

```bash
vpipe-source --video test.mp4
vpipe-source --rtsp rtsp://cam1 --pool-size 32 --shm /vpipe_cam1
```

When every slot is busy (downstream is too slow), two modes are planned: **blocking** (wait, no frame lost, for files) and **drop frame** (skip it, for live cameras).

## `vpipe-tee` *(planned)*

Before writing a line to its N outputs (files or FIFOs), it calls `retain_slot(slot_id, N - 1)`, so each branch owns one reference.

```bash
mkfifo /tmp/vp_a /tmp/vp_b
... | vpipe-detect --onnx yolov8n.onnx | vpipe-tee /tmp/vp_a /tmp/vp_b
```

## `vpipe-join` *(planned)*

Reads N inputs and buffers lines in a hash map keyed by `(shm_name, frame_id)`. When all N copies of a frame have arrived, it merges their `detections` (and other added fields) into one object, calls `release_slot` N − 1 times, and writes the merged line to `stdout`. The last reference stays with the merged line for `vpipe-sink` to release.

```bash
vpipe-join /tmp/vp_a_out /tmp/vp_b_out | vpipe-sink > events.jsonl
```

---

## Development

Every binary is a file in `src/bin/`, and Cargo picks it up automatically.

```bash
cargo build  --release --package vpipe-cli   # → target/release/vpipe-sink, ...
cargo test   --package vpipe-cli
cargo clippy --package vpipe-cli -- -D warnings
```

End-to-end tests live in `tests/`, one file per binary (e.g. `tests/vpipe_sink.rs`). They create an arena, pipe JSONL into the binary (`env!("CARGO_BIN_EXE_vpipe-<name>")`), then check `stdout` and the resulting `ref_count`.

Rules for new tools: write only JSONL to `stdout`, send logs to `stderr`, keep unknown JSON fields, and keep `retain` and `release` calls balanced. See [`AGENTS.md`](../../AGENTS.md).
