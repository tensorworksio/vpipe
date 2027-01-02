# AGENTS.md — Development Guide & Conventions for `vpipe`

This file defines the architecture rules, tooling, formatting, typing and testing requirements for **every AI agent and human contributor** working on the `vpipe` monorepo. Read it before making any change.

---

## 1. Project map

| Path | Language | What it is | Docs |
| :--- | :--- | :--- | :--- |
| `crates/libvpipe-shm/` | Rust | Ring buffer in shared memory (`shm_dir()`), `SlotHeader`, atomic `ref_count` | [README](./crates/libvpipe-shm/README.md) |
| `crates/vpipe-py/` | Rust (PyO3) | Native Python module `vpipe._core` | [README](./crates/vpipe-py/README.md) |
| `crates/vpipe-cli/` | Rust | CLI binaries, one folder each (`src/bin/vpipe-<name>/main.rs`): `vpipe-source`, `vpipe-probe`, `vpipe-view`, `vpipe-sink`, `vpipe-top`, `vpipe-tee`, `vpipe-tap` | [README](./crates/vpipe-cli/README.md) |
| `python/vpipe/` | Python | Plugin SDK (`VPipePlugin`, with `process_frame` or `process_meta`; `tensor_bridge`; `crop_model` for models on crops; `args` for option types; `describe` for `--describe`), type stub `_core.pyi` | [SDK reference](./python/vpipe/README.md) |
| `plugins/` | Python | Official plugins (`vpipe-detect`, `vpipe-track`, `vpipe-ocr`, `vpipe-classify`, `vpipe-reid`), each a project of its own like a user's plugin (`pyproject.toml`, `src/<package>/`, `tests/`, README), and a member of the uv workspace of the root `pyproject.toml` | [README](./plugins/README.md), with the guide to writing a plugin |
| `examples/` | Bash, Python | Pipelines of the generic stages for one use case, each in a folder (`car-counting/`, `alpr/`, `red-light/`, `forklift-tracking/`, `people-tracking/`), listed in `examples/README.md`, with its scripts (`get-models.sh` downloads its models into the models folder) and a README. What reads the stream after `vpipe-sink` lives here too (§2.6): `jq` recipes, or a Python script that needs nothing but the standard library (`car-counting/events.py`, with PEP 723 metadata so `uv run --script` finds a Python for it), formatted and type-checked like the rest, each example on its own. Each example stands alone: one that needs another's script holds a copy of it (`red-light/events.py`). Examples are outside the codebase: they get no tests. Media and models are downloaded, never committed, except `demo.gif`: the output of the example, at most about 20 s and 6 MB, shown at the top of its README. Scripts must run on macOS's bash 3.2 | [Index](./examples/README.md), then one README per example: they share one structure (run it, what you get, how it works, results and limits, models and data) |
| `tests/` | Python | `pytest` tests, one file per theme, in plain folders (no `__init__.py`): `unit/` needs no binary, and the files directly in `tests/` run whole pipelines, one per stage (`test_vpipe_<stage>.py`). `conftest.py` holds their fixtures (arenas, the pipeline runner) and marks the tests directly in `tests/` `integration`; `helpers.py` holds what the plugins' tests need too (test arena names, Tinygrad devices, tiny ONNX detectors, the checks of the golden files). `fixtures/` holds protocol cases that the Rust tests read too | — |
| `pytest.ini` | — | The pytest config: the test folders (`tests/`, `plugins/`), the path that makes `helpers` importable, and the `integration` marker | — |
| `install.sh` | Bash | Installs the requirements (after asking) and the `vpipe-*` tools into `<prefix>/bin`; `--plugins` the official plugins, `--dev` sets up a development environment, `--check` only reports. Must run on macOS's bash 3.2 | [README](./README.md#install) |
| `.github/workflows/` | YAML | CI (`ci.yml`): `uv run invoke check` on Linux and macOS, `install.sh` from a bare runner, and the Rust minimum, only for `master` (§9) | — |
| `.github/copilot-instructions.md` | — | Points GitHub Copilot to this file: the rules live here only | — |
| `tasks/` | Python | invoke tasks: `dev.py` (format, lint, type-check, build, test), `release.py` (one version for the repository: `bump`, `release-check`), `package.py` (the packages of vpipe and its plugins: `wheels`) | [§4](#4-task-runner-tasks) |
| `interface/` | — | The machine interface: what the tools give a program that drives vpipe, such as `--describe` and `vpipe-tap`. A contract with those programs: a change starts in `interface/README.md`, and the code follows it. `describe/` and `tap/` hold its golden files | [Contract](./interface/README.md) |
| `CHANGELOG.md` | — | What each release changes, starting with the protocol and layout it speaks. One version for the whole repository: `uv run invoke bump` writes it, `release-check` checks it ([§4](#4-task-runner-tasks)) | — |
| `Cargo.toml` | — | Rust workspace and shared dependency versions | — |
| `pyproject.toml` | — | Python package `vpipe` (maturin backend), the uv workspace of the plugins, and the ruff and ty configs | — |
| `.pre-commit-config.yaml` | YAML | The Git hooks: ruff and rustfmt before each commit, the build, ty and the unit tests before each push (§5) | — |
| `.python-version` | — | Python version used by `uv` for the dev environment (3.14) | — |

---

## 2. Architecture rules (non-negotiable)

### 2.1 Control plane vs data plane

| Plane | Channel | Rule |
| :--- | :--- | :--- |
| **Control** | `stdin` / `stdout` | **JSONL only**: exactly one valid JSON object per line, ending with `\n`. Nothing else ever goes to `stdout`. All logs, warnings and progress output go to `stderr`. After `vpipe-sink`, the stream is read by post-sink consumers (`jq`, the examples' scripts), which are not stages (§2.6). |
| **Data** | Shared memory: `/dev/shm` on Linux, `$TMPDIR` on macOS (`shm_dir()`) | Frames live in the ring buffer managed by `libvpipe-shm`: 64-byte slot headers with an atomic `ref_count` (`AtomicU32`), followed by raw pixels. |

### 2.2 Zero copy

- Plugins read shared memory **read-only**, through a direct pointer (`mmap` → NumPy view / Tinygrad `Tensor.from_blob`).
- Plugins **only enrich the JSON**. They never modify pixels and never copy whole frames onto the pipe.
- An arena is mapped **once per process** (on its first frame) and cached. Never map or open it again for each frame.

### 2.3 Slot ownership

- Each reference is released **exactly once**. `retain_slot` and `release_slot` calls must balance across the whole pipeline.
- Only the source acquires, only `vpipe-tee` retains, and only `vpipe-sink` releases.
- A stage that drops a line before the sink must release that line's slot itself.
- A line whose `frame_id` differs from its slot header's holds no reference: the slot was refilled. Stages check it with `check_frame` before reading, releasing or retaining, and never release or retain that slot.

### 2.4 Single source of truth

- The binary layout (`SlotHeader`, slot stride) and the atomics exist **only** in `crates/libvpipe-shm`. Python and CLI code call it. They never reimplement offsets or atomic operations.
- Where arenas live is decided **only** by `shm_dir()` / `shm_path()` in `crates/libvpipe-shm` (exported as `vpipe.shm_dir()` / `vpipe.shm_path()`). Never hard-code `/dev/shm`.
- Stages must keep every JSON field they don't recognize.
- A format becomes a protocol only when two in-repo components must agree on it. A format local to an example (a TOML of lines and zones) is read by the example's own script, which bridges it to the stages' flags. CLI flags carry numbers (points, sizes), not domain concepts.

### 2.5 Deep learning

- Every model is a standard **ONNX** file.
- Inference runs through **Tinygrad** (`tinygrad.nn.onnx.OnnxRunner` + `@TinyJit`), so plugins stay portable across CUDA, Metal, AMD, OpenCL and CPU.

### 2.6 Scope: the frame lifecycle

- An official stage (a binary of `vpipe-cli`, a plugin of `plugins/`) works **during the frame lifecycle**: between `vpipe-source` and `vpipe-sink`, while the slots live. It reads the pixels (`process_frame`), or the JSON of the frames being processed (`process_meta`, like `vpipe-track`).
- What consumes the finished stream after `vpipe-sink` (counting, rules, alerts, MQTT) is out of scope: at most an **example** in `examples/`, as `jq` recipes or a small script. The sink echoes every field, so nothing but the pixels is lost after it.
- **Plugin or example?** A task that happens during the frame lifecycle, before `vpipe-sink`, is a **plugin** (or a binary). A task that processes the JSONL after `vpipe-sink` is an **example**: scripts and `jq` recipes in `examples/<use-case>/`, never a plugin or a member of the uv workspace.

---

## 3. Dependency management

Never run `pip install` by hand. Python dependencies go through **`uv`**, Rust dependencies through **`cargo`**.

| Task | Command |
| :--- | :--- |
| Add a runtime Python dependency | `uv add <package>` (to the SDK), `uv add --package vpipe-<name> <package>` (to an official plugin) |
| Add a dev-only Python dependency (pytest, linters, …) | `uv add --dev <package>` |
| Add a Rust dependency to one crate | `cargo add <crate> --package <libvpipe-shm \| vpipe-cli \| vpipe-py>` |
| Sync the environment after a pull | `uv sync --dev` |

When a change adds or raises a requirement outside `uv.lock` and `Cargo.lock` (a system tool, the Rust or Python minimum), update `install.sh` (`RUST_MIN`, its requirement list), the requirements table of the root `README.md`, and `rust-version` / `requires-python` in the same change.

When several crates need the same Rust dependency, declare its version once in `[workspace.dependencies]` of the root `Cargo.toml` and reference it with `<crate>.workspace = true`.

---

## 4. Task runner (`tasks/`)

Every routine command is wrapped in an [invoke](https://www.pyinvoke.org/) task. **Use the tasks instead of typing the raw commands**, so everyone runs exactly the same checks.

```bash
uv sync --dev                  # once: virtual env + dev tools (invoke included)
uv run invoke --list           # list the tasks
uv run invoke                  # default task: fmt, lint, typecheck, build, test, integration
```

| Task | What it runs | Modifies files? |
| :--- | :--- | :---: |
| `uv run invoke fmt` | `ruff check --select I --fix` (imports) + `ruff format` on Python, `cargo fmt --all` on Rust | ✅ |
| `uv run invoke fmt --check` | The same, in check mode (prints a diff, fails if anything would change) | — |
| `uv run invoke lint` | `ruff check` on Python, `cargo clippy --workspace --all-targets -- -D warnings`, then `shellcheck` on `install.sh` and `examples/**/*.sh` | — |
| `uv run invoke typecheck` | `ty check` on `python`, `tests`, `tasks`, `plugins` and `examples` (`[tool.ty.src]`) | — |
| `uv run invoke build [--debug]` | `maturin develop --release` (→ `vpipe._core`) + `cargo build --workspace --release` | build outputs |
| `uv run invoke test` | `cargo test --workspace` + `pytest -m "not integration"` | — |
| `uv run invoke integration` | `build`, then `pytest -m integration`: whole pipelines with the release binaries (needs `ffmpeg`) | build outputs |
| `uv run invoke check [--no-integration]` | `fmt --check`, `lint`, `typecheck`, `build`, `test`, integration tests (but with `--no-integration`). Use it before every commit. CI runs it on Linux and macOS (`.github/workflows/ci.yml`), with a test of `install.sh`, only for `master` (§9) | — |
| `uv run invoke wheels` | Builds every package (`vpipe`, for this platform, and each plugin) into `target/wheels`, fails if one holds a file Git doesn't track, then installs them all in a new environment and runs each command | build outputs |
| `uv run invoke golden` | `build`, then rewrites the golden files of `interface/README.md` (`interface/describe/`) from what each tool and official plugin prints with `--describe`. Run it after a change of options, and review the diff: programs read it | ✅ |
| `uv run invoke bump X.Y.Z` | Writes the version in every project (the Cargo workspace, `vpipe`, each plugin and its `vpipe>=X.Y.Z,<X.Y+1` requirement), then refreshes `Cargo.lock` and `uv.lock`. `X.Y.ZrcN` for a pre-release | ✅ |
| `uv run invoke release-check [--tag vX.Y.Z]` | Fails unless every project has the same version, the lock files match, and `CHANGELOG.md` has a dated section for it that starts with the code's protocol and layout | — |

When you add a new routine command (a new linter, a benchmark, …), add it as a task rather than documenting a raw command. Put it in the module of `tasks/` it belongs to (or a new module, listed in `tasks/__init__.py`): every task is registered at the top level, so it runs as `uv run invoke <name>`.

### Build notes

**Rebuild `vpipe._core` (`uv run invoke build`) after any change in `crates/libvpipe-shm` or `crates/vpipe-py`.** Otherwise Python keeps running the old binary.

---

## 5. Formatting, linting & typing (required before every commit)

Run `uv run invoke fmt`, then `uv run invoke check`. Install the Git hooks once, with `uv run pre-commit install` (`.pre-commit-config.yaml`). Before each commit, `ruff check --fix`, `ruff format` and `cargo fmt` fix the files staged: when they change one, the commit stops, so stage their changes and commit again. Before each push, three hooks run `uv run invoke build`, `typecheck` and `test`: they build, type-check and run the unit tests, Rust and Python, and stop the push when one fails.

### Python

- `ruff format` formats the code in black's style, with a 110-character line length, and `ruff check` sorts the imports like isort's black profile (`I`). The Python blocks of the READMEs aren't formatted.
- `ruff check` also runs its default rules, and requires complete type annotations on every function and method (`ANN`, `tests/` and `tasks/` included). Silence a rule on one line with `# noqa: <code>` and a comment explaining why.
- `ty` checks the types, with the rules that mypy's strict mode had turned on (`[tool.ty.rules]`), and warnings fail too. A `# ty: ignore[<rule>]` comment that has nothing to ignore is an error.
- If you change the PyO3 interface (`crates/vpipe-py/src/lib.rs`), you **must** update `python/vpipe/_core.pyi` in the same change.

### Platforms

- vpipe supports **Linux and macOS**. Keep OS-specific code minimal and select it at compile time with `#[cfg(target_os = "...")]` (or `cfg!(...)` when both branches compile everywhere), never at run time.
- Clippy only sees the host OS. After touching `cfg`'d code, also lint the other OS, e.g. from macOS: `rustup target add aarch64-unknown-linux-gnu`, then `cargo clippy --workspace --exclude vpipe-py --all-targets --target aarch64-unknown-linux-gnu -- -D warnings`.

### Rust

- Code is formatted with `rustfmt` defaults.
- Clippy warnings are errors. Silence a lint with `#[allow(...)]` only for a confirmed false positive, with a comment explaining why.

---

## 6. Tests

Every new feature, in Rust or Python, needs a unit test.

Run the unit tests with `uv run invoke test` and the integration tests with `uv run invoke integration` (`check` runs both).

| Scope | Runner | Where |
| :--- | :--- | :--- |
| Rust (ring buffer, atomics, CLI) | `cargo test --workspace` | `#[cfg(test)]` modules, or `tests/` inside each crate |
| Python (binding, SDK) | `pytest -m "not integration"` | `tests/unit/test_<theme>.py`: `test_core.py` (the binding), `test_frames.py`, `test_run.py`, `test_errors.py`, `test_leaky.py`, `test_process_meta.py`, … |
| Official plugins | `pytest -m "not integration"` | `plugins/<name>/tests/`, in the plugin's project (`test_detect.py`, `test_track.py`, `test_bytetrack.py`, `test_floor.py`, `test_ocr.py`, `test_classify.py`, `test_reid.py`) |
| Whole pipelines (binaries + plugins) | `pytest -m integration` | `tests/test_vpipe_<stage>.py`, one file per stage (`test_vpipe_source.py`, `test_vpipe_tee.py`, `test_vpipe_detect.py`, …), and `test_plugin.py` for the SDK |

Keep each file to one theme: a test goes in the file of the stage or module it is about, and a new stage or module gets a file of its own. Plain `pytest` runs everything, from any folder. Shared code goes in `tests/conftest.py` (fixtures, and code that the tests of `tests/` import with `from conftest import ...`), or in `tests/helpers.py` when the plugins' tests need it too (`from helpers import ...`: `pytest.ini` and ty's `extra-paths` put `tests/` on the path, for pytest and ty), never in a test module. Test file names are unique across the repository, since the folders aren't packages.

- Name test arenas `/vpipe_test_*` and **always remove their files**, even when a test fails: use the `shm_name` / `arena` fixtures of `tests/conftest.py` (`helpers.temp_shm_name()` in a plugin's tests) in Python and a `Drop` guard (`ShmGuard`) in Rust.
- Test `VPipePlugin.run()` in a subprocess: it redirects file descriptor 1, which would break `pytest`'s own output capture.
- Use small frames (e.g. 64×64×3) and few slots to keep tests fast.
- For CLI binaries, prefer end-to-end tests that pipe JSONL into the binary and check `stdout` and the resulting `ref_count`.
- Tests that need `ffmpeg` skip themselves when it isn't installed.
- When a feature spans several stages (a new binary, a new plugin), add a scenario directly in `tests/`, in the file of that stage: `conftest.py` marks it `integration`. It generates its input on the fly with ffmpeg (`--lavfi`, or a small file encoded in `tmp_path`): never commit test media. It runs the release binaries from `target/release` (override with `VPIPE_BIN_DIR`), which `uv run invoke integration` rebuilds first.

---

## 7. Recipes for common changes

### Adding a CLI binary

1. Create `crates/vpipe-cli/src/bin/vpipe-<name>/main.rs`: one folder per binary, with the modules only it uses next to `main.rs` (like `vpipe-source/ffmpeg.rs`). Cargo detects it automatically. Code shared by several binaries goes in the crate's library (`src/lib.rs`).
2. Read JSONL from `stdin`, write JSONL to `stdout`, log with `eprintln!`. Call `vpipe_cli::pipe::watch_stdout` first, so it stops as soon as the next stage exits, even while it waits for a line (rule 7 of [the CLI README](./crates/vpipe-cli/README.md#rules-every-stage-must-follow)).
3. Cache arenas in a `HashMap<String, ShmArena>` keyed by `shm_name`, like `vpipe-sink` does.
4. Parse the command line with `vpipe_cli::describe::parse` instead of clap's `Args::parse()`, with the binary's place in a pipe (`Role`) and the bounds its numbers check (`Bound`): it adds `--describe` (`interface/README.md`). Add the binary to `crates/vpipe-cli/tests/describe.rs`, and write its golden file with `uv run invoke golden`. Run that task again whenever an option of a binary changes.
5. Document it in `crates/vpipe-cli/README.md` and in the tools table of the root `README.md`.

### Changing `SlotHeader`, `ArenaHeader` or the JSONL schema

1. Both headers must stay exactly **64 bytes**. Adjust `_padding` to compensate, and bump `LAYOUT_VERSION` in `crates/libvpipe-shm` on any binary layout change.
2. Update the layout table and the diagrams in `crates/libvpipe-shm/README.md`, and the message format in `crates/vpipe-cli/README.md`.
3. On a breaking change (any binary layout change, or a JSONL field that changes meaning or disappears), bump `vpipe_version` in the protocol (and the next release is a minor one: note it under `[Unreleased]` in `CHANGELOG.md`), then rebuild both Python and the CLI (`uv run invoke build`). Mixing old and new layouts corrupts memory. A new **optional** JSONL field keeps the version, since stages pass unknown fields through: add it when the first stage that writes it lands.
4. A field read by both languages is checked by both: `python/vpipe/protocol.py` and `crates/vpipe-cli/src/protocol.rs` (`check_line` / `Memory::from_line`, `check_detection` / `Detection::from_value`). Give them the same error messages, and add cases to `tests/fixtures/`, which both test suites read.

### Changing the Python binding

1. Edit `crates/vpipe-py/src/lib.rs`.
2. Update `python/vpipe/_core.pyi`.
3. Run `uv run invoke build typecheck`.

### Adding a Python plugin

Users write their plugins as projects of their own, following [Write your first plugin](./plugins/README.md#write-your-first-plugin), with no fork of vpipe. An official plugin is built the same way, so that the guide and the plugins stay aligned. It must work during the frame lifecycle (§2.6): a task that only reads the JSONL after `vpipe-sink` is an example instead.

1. Create the project `plugins/vpipe-<name>/` with the guide's layout: `pyproject.toml` (the command in `[project.scripts]`, and `vpipe = { workspace = true }` in `[tool.uv.sources]` instead of Git), `README.md` for the command, `LICENSE` (a copy of the root one, with the same `license`, `authors`, `classifiers` and `[project.urls]` as the other plugins: `tests/unit/test_packaging.py` checks them), `src/vpipe_<name>/` (the plugin class in `__init__.py`, `__main__.py` to run it, the modules only it uses) and `tests/`. Add it to the `dev` group and the `[tool.uv.sources]` of the root `pyproject.toml`, so `uv sync --dev` installs it, and to the tables of `plugins/README.md` and of the root `README.md`. `./install.sh --plugins` finds it by itself.
2. Subclass `vpipe.VPipePlugin` and override `process_frame(frame, meta) -> meta` for a plugin that reads the pixels, or `process_meta(meta) -> meta` for one that reads only the JSON during the frame lifecycle (a tracker): never both. A `process_meta` plugin maps no arena. It can't drop a line, since it can't tell whether the sink released its slot.
3. Never write to `frame`. Add results to `meta` (`detections`, `attributes`). In `process_frame`, return `None` to drop a frame: the SDK releases its slot. Never call `release_slot` from a plugin. Write lines of the plugin's own with `emit(meta)`, and act at the end of the input in `finish()`.
4. Load the ONNX model once, in `__init__`, not on every frame. A model that reads crops subclasses `vpipe.crop_model.CropModel`, which does the rest of this step; warm it up inside `vpipe.tensor_bridge.warming_up()`. Build model inputs with `vpipe.tensor_bridge` (`frame_tensor`, `crop_batch`, then `letterbox` or `to_nchw`): `Tensor(frame)` fails on GPUs because frames are read-only. Run the model in a `TinyJit` function that takes the host tensor and moves it to the device itself (`.to(Device.DEFAULT)`): a tensor realized outside of a JIT costs milliseconds once a model is loaded.
5. Add its options with `add_arguments` / `from_args`, with the types of `vpipe.args` where they fit, and `vpipe.args.UsageError` for options that don't go together (the model is `--onnx PATH` with `type=vpipe.model_arg`, so a bare file name is found in the models folder; the device comes from Tinygrad's `DEV` variable, not a flag), and give the class a docstring: `--help` shows it.
6. Add its pipeline test directly in `tests/`, as `test_vpipe_<name>.py`.
7. The SDK gives it `--describe` (`interface/README.md`), read from its parser. Write its golden file with `uv run invoke golden`, and check it in the plugin's tests with `helpers.check_golden("vpipe-<name>")`. Run that task again whenever an option of a plugin changes.

---

## 8. Conventions

- **Language**: code, comments, docs, commit messages and error messages are written in **English**.
- **Docs**: every important directory has a `README.md` with a description and Mermaid diagrams. Update them whenever behavior changes.
- **READMEs teach before they document**: each one opens with what it is and who it's for, in a few sentences, then a command that runs and what it prints, then how it works, then the reference (every option, every field). Short sentences, one idea per paragraph, a term defined where it first appears. Examples read a webcam or a video file. Measurements go in a section of their own ("Speed", "Results").
- **Root `README.md`**: a getting-started guide, kept short: what vpipe does and how it works in one minute, how to install it, a quick start (a test pattern, the JSON lines, a first detection, using the results), the tools, the examples, how to run the tests, and links to the other READMEs. How something works is explained in the README of the directory where it happens (the pipeline, the protocol and monitoring in `crates/vpipe-cli/`, plugins in `plugins/<name>/`, the SDK in `python/vpipe/`, shared memory in `crates/libvpipe-shm/`).
- **Logs**: `stderr` only, everywhere (`eprintln!` in Rust, `print(..., file=sys.stderr)` or `logging` in Python).
- **Files not to commit**: build outputs (`target/`, `*.so`, wheels), `.venv/`, models (`*.onnx`, `*.pt`, `*.safetensors`), test media and arena dumps. They are already listed in `.gitignore`.

---

## 9. Git workflow

- **Two long-lived branches.** `develop` gathers the work as it's merged. `master` gets `develop` now and then, through a pull request, once the work makes a coherent step: CI runs only for `master` (§4), on that pull request and on its pushes.
- **Never commit to `master` or `develop` directly.** Each piece of work gets its own branch, created from an up-to-date `develop`:
  - `features/<name>` for new features (e.g. `features/vpipe-source`),
  - `bugfix/<name>` for fixes and hardening (e.g. `bugfix/core-hardening`).
  - `<name>` is short kebab-case.
- **Split the work into sub-phases and make one commit per sub-phase.** Each commit is self-contained: code, tests, `_core.pyi` and README updates for that sub-phase only, and `uv run invoke check` passes on it. Don't mix unrelated changes in a commit.
- **Commit messages**: a subject of at most 72 characters, `<scope>: <imperative summary>`, where the scope is the crate, package or area touched (`libvpipe-shm`, `vpipe-py`, `vpipe-sink`, `sdk`, `docs`, `agents`, …). When the work follows a numbered plan, start the subject with the sub-phase number (`0.1 libvpipe-shm: bounds-check slot_id`). The body explains *why*, and any protocol or API break.
- The branch is merged into `develop` after review: `uv run invoke check` on it is the only check, since CI doesn't run there. Don't push or open a pull request unless asked.
- **How each branch is merged:**

  | Into | From | How | Why |
  | :--- | :--- | :--- | :--- |
  | `develop` | a `features/` or `bugfix/` branch | **Rebase** ("Rebase and merge"), then delete the branch | `develop` stays linear, one commit per sub-phase. GitHub rewrites the commits, which is fine for a branch that goes away |
  | `master` | `develop` only | **Merge commit** ("Create a merge commit"), through a pull request whose CI passed | `develop`'s commits reach `master` unchanged, so the two branches never diverge. Rebase or squash would copy them under new hashes, and the next pull request would show them again |

  Nothing reaches `master` but such a pull request: no direct push, no other branch. No GitHub rule enforces it while the repository is private, so keep to it.

---

## 10. Definition of done

- [ ] The work is on a `features/<name>` or `bugfix/<name>` branch, one commit per sub-phase
- [ ] `uv run invoke fmt` has been run
- [ ] `uv run invoke check` passes (formatting, ruff, clippy, ty, build, tests)
- [ ] No `vpipe_test_*` file is left in `shm_dir()` (`/dev/shm` on Linux, `$TMPDIR` on macOS): `vpipe-top --once` lists them
- [ ] `_core.pyi` matches `crates/vpipe-py/src/lib.rs`
- [ ] The relevant `README.md` files are updated

---

## 11. Code navigation (graphify)

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
