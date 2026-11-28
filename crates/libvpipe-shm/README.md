# `libvpipe-shm` — Zero-Copy Ring Buffer in Shared Memory

This crate owns the **data plane** of VPipe. It allocates a fixed pool of frame slots in shared memory (a file in `/dev/shm` on Linux, `$TMPDIR` on macOS) and coordinates the processes of a pipeline without locks, using an atomic reference counter (`AtomicU32`) in each slot header.

It is the **single source of truth** for the binary layout. The Rust CLI tools use it directly, and Python uses the same compiled code through [`vpipe-py`](../vpipe-py/README.md). No other component reimplements the header or the atomics.

---

## Where it sits

```mermaid
flowchart TB
    SHM["libvpipe-shm<br/>(ShmArena, SlotHeader)"]
    CLI["vpipe-cli<br/>vpipe-source, vpipe-tee, vpipe-sink, ..."]
    PY["vpipe-py<br/>(vpipe._core.PyShmArena)"]
    SDK["python/vpipe<br/>(VPipePlugin)"]
    DEV[("shm_dir()/&lt;name&gt;")]

    CLI -->|"Rust dependency"| SHM
    PY -->|"Rust dependency"| SHM
    SDK -->|"import"| PY
    SHM -->|"mmap"| DEV
```

---

## Memory layout of an arena

An arena is one file, `shm_path(name)` (see [Where arenas live](#where-arenas-live)), of size `64 + num_slots × slot_stride`. It starts with a 64-byte `ArenaHeader` that describes the layout, followed by the slots. Each slot is a 64-byte header followed by the raw pixels, then padding up to the next multiple of 64 bytes, so every header starts on a cache line.

```text
slot_stride = round_up(64 + frame_bytes, 64)      frame_bytes = H × W × C

offset 0     64                           64 + slot_stride            64 + 2 × slot_stride
│            │                            │                           │
▼            ▼                            ▼                           ▼
┌───────────┬────────┬──────────────────┬────────┬──────────────────┬────────┬────── ─ ─
│  arena    │ header │ pixels (slot 0)  │ header │ pixels (slot 1)  │ header │  ...
│  header   │  64 B  │  frame_bytes     │  64 B  │  frame_bytes     │  64 B  │
│   64 B    │        │                  │        │                  │        │
└───────────┴────────┴──────────────────┴────────┴──────────────────┴────────┴────── ─ ─
```

```mermaid
flowchart LR
    subgraph ARENA ["shm_dir()/vpipe_cam1 (64 + num_slots × slot_stride bytes)"]
        direction LR
        AH["ArenaHeader<br/>64 B<br/>magic, layout_version,<br/>num_slots, frame_bytes"]
        subgraph S0 ["Slot 0"]
            direction TB
            H0["SlotHeader<br/>64 B"] --- P0["Pixels<br/>H × W × C bytes"]
        end
        subgraph S1 ["Slot 1"]
            direction TB
            H1["SlotHeader<br/>64 B"] --- P1["Pixels<br/>H × W × C bytes"]
        end
        subgraph SN ["Slot N-1"]
            direction TB
            HN["SlotHeader<br/>64 B"] --- PN["Pixels<br/>H × W × C bytes"]
        end
        AH ~~~ S0 ~~~ S1 ~~~ SN
    end
```

### `ArenaHeader` (64 bytes, `#[repr(C, align(64))]`)

Written once by `create()` and never modified afterwards. `open(name)` reads the layout from it, so no stage has to trust `num_slots` or `shape` from a JSON line to compute offsets.

| Offset | Size | Field | Type | Meaning |
| ---: | ---: | :--- | :--- | :--- |
| 0 | 8 | `magic` | `[u8; 8]` | `b"VPIPESHM"`: identifies a vpipe arena |
| 8 | 4 | `layout_version` | `u32` | `LAYOUT_VERSION` of the build that created the arena (currently 1) |
| 12 | 4 | `_reserved` | `u32` | Always 0 |
| 16 | 8 | `num_slots` | `u64` | Number of slots |
| 24 | 8 | `frame_bytes` | `u64` | Pixel bytes per slot (H × W × C) |
| 32 | 8 | `slot_stride` | `u64` | Bytes from one slot to the next |
| 40 | 24 | `_padding` | `[u8; 24]` | Pads the header to 64 bytes |

`open()` refuses the file, with an error that says why, when:
- it is smaller than 64 bytes or the magic doesn't match (not a vpipe arena),
- `layout_version` differs from the build's `LAYOUT_VERSION` (stages built from different versions: rebuild them all),
- `slot_stride` doesn't match `frame_bytes`, or the file size isn't `64 + num_slots × slot_stride` (corrupted or truncated arena).

### `SlotHeader` (64 bytes, `#[repr(C, align(64))]`)

The header is exactly one CPU cache line, so the atomic counter of one slot never shares a cache line with another slot's header (no *false sharing* between pipeline processes).

| Offset | Size | Field | Type | Meaning |
| ---: | ---: | :--- | :--- | :--- |
| 0 | 4 | `ref_count` | `AtomicU32` | 0 = free, > 0 = number of pipeline branches still holding the frame |
| 4 | 4 | `width` | `AtomicU32` | Frame width in pixels |
| 8 | 4 | `height` | `AtomicU32` | Frame height in pixels |
| 12 | 4 | `channels` | `AtomicU32` | Channels per pixel (3 for RGB) |
| 16 | 8 | `frame_id` | `AtomicU64` | Frame counter. `NO_FRAME` (`u64::MAX`) while the source writes new pixels |
| 24 | 8 | `timestamp_ns` | `AtomicU64` | Capture time in nanoseconds. 0 while the source writes new pixels |
| 32 | 32 | `_padding` | `[u8; 32]` | Pads the header to 64 bytes |

Every field is atomic because several processes share the header. `width` to `timestamp_ns` are written once per frame by the source (`write_frame_meta`), before it emits the JSON line, and read with `frame_meta`. Until then, from `acquire_free_slot` on, the header holds no frame: `frame_id` is `NO_FRAME` and `timestamp_ns` is 0.

The payload is raw `uint8` pixels in `HWC` order (RGB), read-only for every downstream stage.

The whole file is allocated when the arena is created (`posix_fallocate` on Linux, `fcntl(F_PREALLOCATE)` on macOS), so the arena uses its full size from the start (`df /dev/shm` shows it on Linux). If there isn't enough room, `create` fails with an error. Without the allocation, the first write to a missing page would kill the writer with `SIGBUS` instead.

### Where arenas live

`shm_dir()` is the only place that decides where the arena files are:

| Condition | `shm_dir()` |
| :--- | :--- |
| `$VPIPE_SHM_DIR` is set and not empty | `$VPIPE_SHM_DIR` |
| Linux | `/dev/shm` (`tmpfs`, in RAM) |
| macOS (no `/dev/shm`) | `$TMPDIR`, the per-user temporary directory |

`shm_path(name)` is `shm_dir()` joined with `name`. Every stage of a pipeline must see the same directory. Both functions are exported to Python as `vpipe.shm_dir()` and `vpipe.shm_path()`, so tests and tools never hard-code a path. The OS-specific code is selected at compile time with `#[cfg(target_os = ...)]`, and other systems fail to compile with a clear error.

Common resolutions (640×480×3, 1280×720×3, 1920×1080×3) are already multiples of 64, so they need no padding. Other sizes get up to 63 padding bytes after the pixels. This keeps the atomics of every slot aligned, which they must be. `slot_stride(frame_bytes)` is the only place that computes the stride.

### Linux and macOS

An arena is a plain file that every stage maps with `mmap(MAP_SHARED)`, on both systems. Only its directory and a few system details differ:

| | Linux | macOS |
| :--- | :--- | :--- |
| Arena directory (`shm_dir()`) | `/dev/shm` (`tmpfs`, in RAM) | `$TMPDIR` (per user, on disk) |
| Pre-allocation | `posix_fallocate` | `fcntl(F_PREALLOCATE)` |
| `vpipe-source --device` | V4L2 path, e.g. `/dev/video0` | AVFoundation camera index or name, e.g. `0` |
| `PIPE_BUF` (atomic pipe write) | 4096 bytes | **512 bytes**, see [several cameras into one model](../vpipe-cli/README.md#several-cameras-into-one-model-miso) |
| `vpipe-top` finds processes with | `/proc/<pid>/maps` | `lsof` |
| Tinygrad default device | CUDA, AMD, OpenCL or CPU | Metal |

On macOS the frames still live in RAM (the page cache), but the system writes modified pages back to the disk from time to time. That's fine for development. For throughput measurements, put the arenas on a RAM disk:

```bash
# 2 GiB RAM disk (4194304 sectors of 512 bytes), mounted on /Volumes/vpipe
diskutil erasevolume HFS+ vpipe $(hdiutil attach -nomount ram://4194304)
export VPIPE_SHM_DIR=/Volumes/vpipe
# Remove it with: hdiutil detach /Volumes/vpipe
```

---

## `ref_count` lifecycle

```mermaid
stateDiagram-v2
    [*] --> Free : arena created (ref_count = 0)
    Free --> InUse : acquire_free_slot() by the source<br/>CAS 0 → 1
    InUse --> Branched : retain_slot(N-1) by vpipe-tee<br/>fetch_add(N-1)
    Branched --> InUse : a branch is done<br/>release_slot() by its sink
    InUse --> Free : release_slot() by vpipe-sink<br/>fetch_sub(1), counter reaches 0
    Free --> Free : release_slot() on a free slot<br/>error "double free"<br/>retain_slot() on a free slot, error
```

A frame split into two branches goes 0 → 1 (source) → 2 (tee) → 1 (the sink of one branch) → 0 (the sink of the other).

### Stale lines

A line names its slot (`memory.slot_id`) and its frame (`frame_id`). The slot header holds the `frame_id` of the frame in the slot. When the two differ, the slot was free at some point, and the source refilled it. So every reference to the line's frame was already released, and the line holds none. That happens when a stage releases a slot too early (a bug), or when saved lines are replayed.

`check_frame(slot_id, frame_id)` finds such a line, with a `StaleFrame` error. The stages call it before they read the pixels, and again after, so that a refill that overlapped the read is seen too. They never release or retain the slot of a stale line: that would take a reference away from the new frame.

A refill can't go unseen, because the source clears `frame_id` (to `NO_FRAME`) before it writes any pixel. A `Release` fence in `acquire_free_slot` and an `Acquire` fence in `check_frame` order the two: if a stage read new pixels, its second check sees the cleared `frame_id`, or the new one. This is the pattern of a sequence lock.

---

## API

```rust
use libvpipe_shm::{FrameMeta, ShmArena};

// Producer side (vpipe-source): create and pre-allocate the arena
let arena = ShmArena::create("/vpipe_cam1", 32, 1920 * 1080 * 3)?;
let slot = arena.acquire_free_slot(0).expect("every slot is busy");
let pixels: *mut u8 = arena.payload_ptr(slot)?;  // write the frame here
arena.write_frame_meta(slot, &FrameMeta { width: 1920, height: 1080, channels: 3, frame_id, timestamp_ns })?;
// ... on exit, once every slot is free again: arena.unlink()?

// Consumer side (plugins, sink): open the existing arena once, the layout comes from its header
let arena = ShmArena::open("/vpipe_cam1")?;
arena.check_frame(slot, frame_id)?;             // the line's frame_id: is it still there?
let remaining = arena.release_slot(slot)?;      // Ok(0) means the slot is free again
```

| Method | Used by | Description |
| :--- | :--- | :--- |
| `ShmArena::create(name, num_slots, frame_bytes)` | tests, scripts | Creates (or truncates) `shm_path(name)`, allocates it, maps it read/write and writes the `ArenaHeader`. Fails for 0 slots |
| `ShmArena::create_new(name, num_slots, frame_bytes)` | source | Same, but fails if `shm_path(name)` already exists, so a running pipeline's arena is never overwritten |
| `ShmArena::open(name)` | plugins, sink | Maps an existing arena and validates its `ArenaHeader`. Called **once** per process, on the first frame |
| `shm_name()`, `num_slots()`, `frame_bytes()`, `slot_stride()` | all | Layout of the arena (read-only) |
| `header(slot_id) -> Result<&SlotHeader>` | all | Reference to the slot header |
| `payload_ptr(slot_id) -> Result<*mut u8>` | all | Raw pointer to the slot pixels |
| `unsafe payload_mut(slot_id) -> Result<&mut [u8]>` | source | The slot pixels as a mutable slice, to decode a frame straight into it. The caller must own the slot exclusively (acquired, not yet published) |
| `acquire_free_slot(start_hint) -> Option<usize>` | source | Scans from `start_hint` for a slot with `ref_count == 0` and claims it with a compare-and-swap (0 → 1), then clears its `frame_id` (`NO_FRAME`) and `timestamp_ns`. Returns `None` when every slot is busy (backpressure) |
| `write_frame_meta(slot_id, &FrameMeta) -> Result<()>` | source | Fills `width`, `height`, `channels`, `frame_id`, `timestamp_ns` of an acquired slot. Fails if the slot is free or if W × H × C ≠ `frame_bytes` |
| `frame_meta(slot_id) -> Result<FrameMeta>` | all | Reads those fields back |
| `check_frame(slot_id, frame_id) -> Result<()>` | stages that read pixels, sink, `vpipe-tee` | Fails with `StaleFrame` when the slot no longer holds frame `frame_id` (see [stale lines](#stale-lines)). Call it before and after reading the pixels |
| `ref_count(slot_id) -> Result<u32>` | all | Current number of references (0 = free) |
| `unlink() -> Result<()>` | source | Removes `shm_path(name)`. Existing mappings stay valid, later `open()` calls fail |
| `retain_slot(slot_id, extra_refs) -> Result<()>` | `vpipe-tee` | Adds `extra_refs` readers before fanning out. Errors on a free slot (the caller must hold a reference, or the source may be refilling it) and on an overflow |
| `release_slot(slot_id) -> Result<u32>` | sink, stages that drop a line | Decrements `ref_count` and returns the new value. Errors on a double free |
| `shm_dir()`, `shm_path(name)` *(free functions)* | all | Directory of the arena files, and the file of one arena |

Every method that takes a `slot_id` checks it against `num_slots` first, because slot ids come from JSON lines written by other processes. An unknown slot returns a `SlotOutOfRange` error (test for it with `err.is::<SlotOutOfRange>()`) instead of a pointer outside the arena.

All atomic operations use `AcqRel` ordering, so the pixel writes made before an acquire are visible to every process that later sees the counter.

> [!NOTE]
> `name` may start with `/` (POSIX style). It is stripped, so `"/vpipe_cam1"` and `"vpipe_cam1"` both map to `shm_dir()/vpipe_cam1`. The file isn't removed when the arena is dropped: the source calls `unlink()` on exit.

> [!IMPORTANT]
> Unlink only after the pipeline has **drained**, that is when `ref_count` is 0 for every slot. A stage that hasn't mapped the arena yet (the sink, for the first frames) can no longer `open()` it once the file is gone, so it would drop those lines.

---

## Development

```bash
cargo test   --package libvpipe-shm                  # this crate only, while you work
cargo clippy --package libvpipe-shm -- -D warnings
uv run invoke check                                 # every check, before a commit
```

The unit tests (`#[cfg(test)]` module in `src/lib.rs`) cover the 64-byte header layout, slot offsets, cross-mapping visibility, acquire wrap-around and backpressure, retain/release balance, double-free detection and concurrent acquires. Each test arena file is removed by a `Drop` guard.

After any change to the public API, rebuild the Python module (`uv run invoke build`) and update [`vpipe-py`](../vpipe-py/README.md) and `python/vpipe/_core.pyi`. See [`AGENTS.md`](../../AGENTS.md).
