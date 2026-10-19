"""Development tasks for vpipe (run with `uv run invoke <task>`, list with `uv run invoke --list`).

Each module groups related tasks. They are all registered at the top level, so
`uv run invoke fmt` and `uv run invoke shm-status` need no module prefix. A new
task only has to be defined in one of these modules.
"""

from invoke.collection import Collection

from . import dev, shm

ns = Collection()
for module in (dev, shm):
    for module_task in Collection.from_module(module).tasks.values():
        ns.add_task(module_task)

# No task reads the keyboard, so don't forward our stdin to the commands. On Python
# 3.14, invoke (3.0.3) crashes with "SystemError: buffer overflow" as soon as a key
# is pressed during a command: it reads FIONREAD (an int) into a 2-byte buffer.
ns.configure({"run": {"in_stream": False}})
