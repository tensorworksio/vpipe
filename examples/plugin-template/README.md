# `vpipe-plugin-brightness` — a plugin template

A vpipe plugin in a project of its own: copy this directory anywhere (it doesn't need to stay in the vpipe repository), rename it, and replace the plugin with yours. It adds the mean brightness of each frame to its line, and drops the frames darker than `--min`.

```text
vpipe-plugin-brightness/
├── pyproject.toml                    # depends on vpipe, declares the vpipe-brightness command
├── src/vpipe_plugin_brightness/
│   └── __init__.py                   # BrightnessPlugin(VPipePlugin)
└── tests/
    └── test_brightness.py            # process_frame on a NumPy frame, no pipeline needed
```

```mermaid
flowchart LR
    SRC["vpipe-source"] -->|"JSONL"| PLUGIN["vpipe-brightness<br/>(your process_frame)"]
    PLUGIN -->|"JSONL + brightness"| SINK["vpipe-sink"]
    SHM[("shared memory")] -.->|"read-only frame"| PLUGIN
```

## Start a plugin

```bash
cp -r examples/plugin-template ~/code/vpipe-plugin-mine && cd ~/code/vpipe-plugin-mine
```

Then rename three things: the project `name` in `pyproject.toml`, the package directory `src/vpipe_plugin_brightness`, and the command in `[project.scripts]` (`vpipe-<name> = "<package>:<Class>.main"`). See [Writing a plugin](../../python/vpipe/README.md#writing-a-plugin) for the `process_frame` contract and the command-line options.

## Where vpipe comes from

`vpipe` isn't on PyPI yet, so `[tool.uv.sources]` in `pyproject.toml` tells `uv` where to get it:

| Source | Line in `[tool.uv.sources]` | Notes |
| :--- | :--- | :--- |
| Git (default) | `vpipe = { git = "https://github.com/tensorworksio/vpipe" }` | Pin a release with `tag = "..."` or `rev = "..."`. The repository is private for now: `git` must be able to clone it (an SSH key or a credential helper) |
| A local checkout | `vpipe = { path = "../vpipe" }` | `uv` caches the build until vpipe's `pyproject.toml` changes: after a `git pull` there, rebuild it with `uv sync --reinstall-package vpipe` |

Either way, `uv` builds vpipe from source, which needs Rust: run vpipe's `./install.sh` first, which also installs `vpipe-source` and `vpipe-sink`.

## Develop and test

```bash
uv run pytest                       # the tests, in .venv (created on the first run)
uv run vpipe-brightness --help      # the command, from .venv
vpipe-source --video clip.mp4 | uv run vpipe-brightness --min 20 | vpipe-sink
```

## Install the command

```bash
uv tool install .                   # vpipe-brightness goes into ~/.local/bin, in its own environment
uv tool install --reinstall .       # after a change
uv tool uninstall vpipe-plugin-brightness
```

Then it goes anywhere in a pipeline, like the official plugins:

```bash
vpipe-source --rtsp rtsp://cam1/stream | vpipe-detect --onnx yolo26n.onnx | vpipe-brightness | vpipe-sink
```

vpipe's integration tests ([`tests/integration/test_plugin_template.py`](../../tests/integration/test_plugin_template.py)) follow these steps on a copy of this directory, so the template keeps working.
