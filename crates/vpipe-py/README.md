# `vpipe-py` — Zero-Copy Rust → Python Bridge (`vpipe._core`)

This crate uses [PyO3](https://pyo3.rs/) to compile [`libvpipe-shm`](../libvpipe-shm/README.md) into a native Python extension module, **`vpipe._core`**. It exposes the arena operations and the raw virtual address of each slot, so NumPy and Tinygrad can build an array or a tensor directly on the shared memory, without copying a single byte.

---

## How `from ._core import PyShmArena` works

`vpipe._core` isn't a `.py` file. It is the compiled Rust crate, loaded by Python as a native module:

```mermaid
flowchart LR
    RS["crates/vpipe-py/src/lib.rs<br/>#[pymodule] fn _core"] -->|"uv run maturin develop"| SO["_core.cpython-3XX-*.so<br/>(cdylib)"]
    SO -->|"installed into"| PKG["python/vpipe/"]
    PKG -->|"from ._core import PyShmArena"| PYCODE["vpipe/__init__.py<br/>vpipe/plugin.py"]
    PYI["python/vpipe/_core.pyi<br/>(type stub)"] -.->|"types for mypy / IDE"| PYCODE
```

The wiring comes from three settings:

| Where | Setting | Effect |
| :--- | :--- | :--- |
| `crates/vpipe-py/Cargo.toml` | `[lib] name = "_core"`, `crate-type = ["cdylib"]` | Builds a C-ABI shared library named `_core` |
| `pyproject.toml` | `[tool.maturin] module-name = "vpipe._core"`, `python-source = "python"` | Maturin places the `.so` inside the `vpipe` package |
| `lib.rs` | `#[pymodule] fn _core(...)` | The init function Python calls on `import` |

Because the `.so` can't be introspected by type checkers, **`python/vpipe/_core.pyi`** describes its interface for `mypy`, Pylance and autocompletion. Keep it in sync with `lib.rs`.

---

## Zero-copy access flow

```mermaid
sequenceDiagram
    participant Plugin as Python plugin (VPipePlugin)
    participant Core as vpipe._core (PyShmArena)
    participant Kernel as Linux /dev/shm (RAM)
    participant NP as NumPy / Tinygrad

    Note over Plugin,Kernel: First frame only (lazy initialization)
    Plugin->>Core: PyShmArena.open("/vpipe_cam1")
    Core->>Kernel: open /dev/shm/vpipe_cam1 + mmap()
    Kernel-->>Core: base pointer (MmapMut)
    Core->>Core: validate ArenaHeader (magic, version, size)

    Note over Plugin,NP: Every frame (no system call, no copy)
    Plugin->>Core: arena.slot_ptr_addr(slot_id)
    Core-->>Plugin: memory address (int)
    Plugin->>NP: ctypes.from_address(addr) → np.ndarray (or Tensor.from_blob)
    NP->>Kernel: reads the pixels in place
```

---

## Python API

```python
from vpipe import PyShmArena

arena = PyShmArena.open("/vpipe_cam1")  # layout read from the arena header
arena.num_slots, arena.frame_bytes      # 32, 6220800
addr = arena.slot_ptr_addr(14)          # int: raw address of slot 14's pixels
remaining = arena.release_slot(14)  # 0 → the slot is free again
```

| Method | Returns | Maps to |
| :--- | :--- | :--- |
| `PyShmArena.create(name, num_slots, frame_bytes)` *(static)* | `PyShmArena` | `ShmArena::create` |
| `PyShmArena.open(name)` *(static)* | `PyShmArena` | `ShmArena::open` |
| `shm_name`, `num_slots`, `frame_bytes` *(read-only properties)* | `str`, `int`, `int` | `ShmArena::shm_name` / `num_slots` / `frame_bytes` |
| `acquire_free_slot(start_hint)` | `int \| None` | `ShmArena::acquire_free_slot` |
| `slot_ptr_addr(slot_id)` | `int` | `ShmArena::payload_ptr` as an address |
| `retain_slot(slot_id, extra_refs)` | `None` | `ShmArena::retain_slot` |
| `release_slot(slot_id)` | `int` | `ShmArena::release_slot` |

A `slot_id` outside the arena raises `IndexError`, and a negative one raises `OverflowError`. Other Rust errors (missing arena, double free, …) are raised as `RuntimeError`.

> [!CAUTION]
> `slot_ptr_addr` hands out a raw pointer. The memory stays valid only while the `PyShmArena` object is alive. Keep a reference to the arena for as long as any view on it exists. `VPipePlugin` does this by caching arenas for the lifetime of the process.

---

## Changing the binding

1. Edit `src/lib.rs`.
2. Update `python/vpipe/_core.pyi` so it matches the new signatures.
3. Rebuild and check:

```bash
uv run maturin develop --release
uv run mypy python/
```
