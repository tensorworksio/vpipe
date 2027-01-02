# `vpipe-py` — Zero-Copy Rust → Python Bridge (`vpipe._core`)

This crate uses [PyO3](https://pyo3.rs/) to compile [`libvpipe-shm`](../libvpipe-shm/README.md) into a native Python extension module, **`vpipe._core`**. It exposes the arena operations and the raw virtual address of each slot, so NumPy and Tinygrad can build an array or a tensor directly on the shared memory, without copying a single byte.

---

## How `from ._core import PyShmArena` works

`vpipe._core` isn't a `.py` file. It is the compiled Rust crate, loaded by Python as a native module:

```mermaid
flowchart LR
    RS["crates/vpipe-py/src/lib.rs<br/>#[pymodule] fn _core"] -->|"uv run invoke build"| SO["_core.abi3.so<br/>(cdylib)"]
    SO -->|"installed into"| PKG["python/vpipe/"]
    PKG -->|"from ._core import PyShmArena"| PYCODE["vpipe/__init__.py<br/>vpipe/plugin.py"]
    PYI["python/vpipe/_core.pyi<br/>(type stub)"] -.->|"types for ty / IDE"| PYCODE
```

The wiring comes from three settings:

| Where | Setting | Effect |
| :--- | :--- | :--- |
| `crates/vpipe-py/Cargo.toml` | `[lib] name = "_core"`, `crate-type = ["cdylib"]` | Builds a C-ABI shared library named `_core` |
| `pyproject.toml` | `[tool.maturin] module-name = "vpipe._core"`, `python-source = "python"` | Maturin places the `.so` inside the `vpipe` package |
| `lib.rs` | `#[pymodule] fn _core(...)` | The init function Python calls on `import` |
| `crates/vpipe-py/Cargo.toml` | PyO3's `abi3-py312` feature | Builds for Python's stable ABI: one module, and one wheel per platform, for Python 3.12 and every later version. The buffer protocol that NumPy reads the slots through is part of it since Python 3.11 |

`uv run invoke build` removes the modules of older builds first (`_core.cpython-314-*.so`): Python would load one of those before `_core.abi3.so`.

Because the `.so` can't be introspected by type checkers, **`python/vpipe/_core.pyi`** describes its interface for `ty`, Pylance and autocompletion. Keep it in sync with `lib.rs`.

---

## Zero-copy access flow

```mermaid
sequenceDiagram
    participant Plugin as Python plugin (VPipePlugin)
    participant Core as vpipe._core (PyShmArena)
    participant Kernel as Arena file (shm_dir)
    participant NP as NumPy / Tinygrad

    Note over Plugin,Kernel: First frame only (lazy initialization)
    Plugin->>Core: PyShmArena.open("/vpipe_cam1")
    Core->>Kernel: open shm_path("/vpipe_cam1") + mmap()
    Kernel-->>Core: base pointer (MmapMut)
    Core->>Core: validate ArenaHeader (magic, version, size)

    Note over Plugin,NP: Every frame (no system call, no copy)
    Plugin->>Core: arena.slot_buffer(slot_id)
    Core-->>Plugin: PySlotBuffer (read-only, holds the arena)
    Plugin->>NP: np.frombuffer(buf).reshape(h, w, c)
    NP->>Kernel: reads the pixels in place
```

---

## Python API

```python
from vpipe import PyShmArena

arena = PyShmArena.open("/vpipe_cam1")  # layout read from the arena header
arena.num_slots, arena.frame_bytes      # 32, 6220800
frame = np.frombuffer(arena.slot_buffer(14), np.uint8)  # read-only, zero-copy view of slot 14
addr = arena.slot_ptr_addr(14)          # int: raw address of slot 14's pixels
remaining = arena.release_slot(14)  # 0 → the slot is free again
```

| Method | Returns | Maps to |
| :--- | :--- | :--- |
| `PyShmArena.create(name, num_slots, frame_bytes)` *(static)* | `PyShmArena` | `ShmArena::create` |
| `PyShmArena.open(name)` *(static)* | `PyShmArena` | `ShmArena::open` |
| `shm_name`, `num_slots`, `frame_bytes` *(read-only properties)* | `str`, `int`, `int` | `ShmArena::shm_name` / `num_slots` / `frame_bytes` |
| `acquire_free_slot(start_hint)` | `int \| None` | `ShmArena::acquire_free_slot` |
| `slot_buffer(slot_id)` | `PySlotBuffer` | `ShmArena::payload_ptr` wrapped in a read-only buffer of `frame_bytes` bytes |
| `slot_ptr_addr(slot_id)` | `int` | `ShmArena::payload_ptr` as an address (for writers and `Tensor.from_blob`) |
| `write_frame_meta(slot_id, width, height, channels, frame_id, timestamp_ns)` | `None` | `ShmArena::write_frame_meta` |
| `frame_meta(slot_id)` | `PyFrameMeta` (read-only `width`, `height`, `channels`, `frame_id`, `timestamp_ns`) | `ShmArena::frame_meta` |
| `check_frame(slot_id, frame_id)` | `None`, or raises `StaleFrameError` | `ShmArena::check_frame`: does the slot still hold frame `frame_id`? |
| `ref_count(slot_id)` | `int` | `ShmArena::ref_count` |
| `unlink()` | `None` | `ShmArena::unlink` |
| `retain_slot(slot_id, extra_refs)` | `None` | `ShmArena::retain_slot` |
| `release_slot(slot_id)` | `int` | `ShmArena::release_slot` |
| `vpipe.shm_dir()` *(function)* | `pathlib.Path` | `libvpipe_shm::shm_dir` |
| `vpipe.shm_path(name)` *(function)* | `pathlib.Path` | `libvpipe_shm::shm_path` |
| `vpipe.VPIPE_VERSION` *(constant)* | `str` | `libvpipe_shm::VPIPE_VERSION`, the protocol version of this build (`vpipe_version` field) |
| `vpipe.LAYOUT_VERSION` *(constant)* | `int` | `libvpipe_shm::LAYOUT_VERSION`, the arena layout of this build |
| `vpipe.NO_FRAME` *(constant)* | `int` | `libvpipe_shm::NO_FRAME`, the `frame_id` of a slot being refilled |

A `slot_id` outside the arena raises `IndexError`, and a negative one raises `OverflowError`. A slot that no longer holds the line's frame raises `vpipe.StaleFrameError`, a subclass of `RuntimeError` (see [stale lines](../libvpipe-shm/README.md#stale-lines)). Other Rust errors (missing arena, double free, …) are raised as `RuntimeError`.

`PySlotBuffer` implements the buffer protocol (`memoryview`, `np.frombuffer`, `bytes`) and exports the slot **read-only**. Every view built on it holds a reference to the buffer, which holds one to its `PyShmArena`, so the arena can't be unmapped while a view exists. Readers (plugins) should always go through `slot_buffer`.

> [!CAUTION]
> `slot_ptr_addr` hands out a raw, writable pointer with none of these guarantees. The memory stays valid only while the `PyShmArena` object is alive. Use it only to write frames (sources) or when an API needs an address (`Tensor.from_blob`), and keep a reference to the arena for as long as the pointer is used.

---

## Changing the binding

1. Edit `src/lib.rs`.
2. Update `python/vpipe/_core.pyi` so it matches the new signatures.
3. Rebuild and check:

```bash
uv run invoke build typecheck    # maturin develop --release, cargo build, then ty
```
