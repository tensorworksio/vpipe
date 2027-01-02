import argparse
import io
import os
import select
import stat
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Sequence
from importlib import metadata
from typing import Any, BinaryIO, Literal, NamedTuple, NoReturn, Self, get_args

import numpy as np
import numpy.typing as npt
import orjson

from ._core import LAYOUT_VERSION, VPIPE_VERSION, PyShmArena, StaleFrameError
from .args import UsageError
from .describe import describe, describe_model
from .protocol import ProtocolError, check_line

Frame = npt.NDArray[np.uint8]
Meta = dict[str, Any]
OnError = Literal["pass", "drop", "raise"]

# The pipe, once _protect_stdout() has moved it off fd 1
_pipe_fd: int | None = None
# How often the next stage is checked for, in seconds
_WATCH_EVERY = 0.05
# Taken by the first thread to find the next stage gone: the watch, or a failed write
_exiting = threading.Lock()
# Held by the watch while it checks the pipe, and by _close_pipe() to stop it: once
# closed, the pipe's descriptor fails os.fstat, or may be reused by another file
_watch_lock = threading.Lock()
_watch_stopped = False


def _protect_stdout(name: str) -> int:
    """Protects the JSONL pipe: moves it to a private descriptor, and points fd 1
    at stderr, so that every print() and every library's output goes to stderr.
    Then watches the pipe, to stop the plugin `name` once the next stage is gone.

    Returns the pipe's descriptor. Calling it again returns the same one.
    """
    global _pipe_fd
    if _pipe_fd is None:
        sys.stdout.flush()
        _pipe_fd = os.dup(1)
        os.dup2(2, 1)
        # Python buffered stdout for a pipe: flush each line, like stderr, so that
        # what's printed shows up in order with the logs
        if isinstance(sys.stdout, io.TextIOWrapper):
            sys.stdout.reconfigure(line_buffering=True)
        threading.Thread(target=_watch_stdout, args=(_pipe_fd, name), name="vpipe-watch", daemon=True).start()
    return _pipe_fd


def _reader_closed(fd: int) -> bool:
    """True when `fd` is the write end of a pipe or a FIFO whose read end is closed.
    Always false for other files (a terminal, a regular file). The checks of
    `reader_closed` in crates/vpipe-cli/src/pipe.rs."""
    # A pipe whose reader exited reports POLLERR (Linux) or POLLHUP (macOS). macOS
    # only reports it when POLLOUT is requested, and never for a FIFO
    poll = select.poll()
    poll.register(fd, select.POLLOUT)
    if any(events & (select.POLLERR | select.POLLHUP) for _, events in poll.poll(0)):
        return True
    if sys.platform != "darwin" or not stat.S_ISFIFO(os.fstat(fd).st_mode):
        return False
    # On macOS, a write of no bytes to a FIFO fails with EPIPE once its reader exited
    # (Python ignores SIGPIPE). Linux returns 0 without looking at the reader
    try:
        os.write(fd, b"")
    except BrokenPipeError:
        return True
    return False


def _watch_stdout(fd: int, name: str) -> None:
    """Stops the plugin once the next stage is gone, even while it builds its model
    or waits for a line, rather than at its next write: the slots that the next stage
    held are lost with it, and the source may be waiting for them, so no line would
    come to write. Checks every 50 ms, and never stops a plugin whose stdout isn't a
    pipe or a FIFO. Ends without a word once `_close_pipe()` has stopped it."""
    while True:
        with _watch_lock:
            if _watch_stopped:
                return
            if _reader_closed(fd):
                break
        time.sleep(_WATCH_EVERY)
    _exit_for_closed_stdout(name)


def _close_pipe(pipe_out: BinaryIO) -> None:
    """Stops the watch, then closes the pipe: the next stage gets its EOF."""
    global _watch_stopped
    with _watch_lock:
        _watch_stopped = True
    pipe_out.close()


def _exit_for_closed_stdout(name: str) -> NoReturn:
    """The next stage is gone: says so, then exits with status 1 at once, like a
    Unix filter killed by SIGPIPE, since its lines and what `finish()` would emit
    have nowhere to go. The watch and a failed write can find out at the same time:
    only the first one reports, and the other waits for it to exit."""
    if not _exiting.acquire(blocking=False):
        while True:
            time.sleep(1)
    print(
        f"{name}: stdout closed by the next stage, stopping",
        file=sys.stderr,
        flush=True,
    )
    os._exit(1)


class _Version(argparse.Action):
    """`--version`, which looks the versions up only when it's given: finding the
    plugin's package can take a while."""

    def __init__(self, plugin: "type[VPipePlugin]", **kwargs: Any) -> None:
        super().__init__(nargs=0, **kwargs)
        self.plugin = plugin

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> NoReturn:
        print(f"{parser.prog} {self.plugin.version()}")
        parser.exit()


class _Describe(argparse.Action):
    """`--describe`, which keeps what the plugin is and the options it takes, read
    from the parser as `add_arguments` left it, for `VPipePlugin._parse` to print.
    From then on nothing is required: a program describes a plugin without the
    model it needs. The other options are still read and checked."""

    def __init__(self, plugin: "type[VPipePlugin]", **kwargs: Any) -> None:
        super().__init__(nargs=0, **kwargs)
        self.plugin = plugin

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        if getattr(namespace, self.dest) is not None:
            return  # given twice
        setattr(namespace, self.dest, describe(parser, self.plugin._about(), self.plugin.__doc__))
        # argparse looks for what is missing once it has read the whole command line
        for action in parser._actions:
            action.required = False
        for group in parser._mutually_exclusive_groups:
            group.required = False


class VPipePlugin:
    """A stage of a pipeline: it reads JSON lines on stdin and writes them on stdout.

    Override one of two methods:
    - `process_frame(frame, meta)` to read the pixels. The SDK maps each arena
      once, gives a read-only view of each frame, skips the older frames of a leaky
      downstream source, and releases the slots of the lines it drops. It refuses a
      line whose slot was released and refilled (`StaleFrameError`), before and
      after `process_frame`. The plugin goes before vpipe-sink, while the slots are
      held.
    - `process_meta(meta)` to read only the JSON of the frames being processed,
      before vpipe-sink (a tracker). The SDK maps nothing and releases nothing, and
      the plugin takes any line, with or without `memory`. It can't drop a line:
      its slot would never be released. It can hold lines and pass them on
      later, by returning a list of lines. What reads the finished stream after
      vpipe-sink (counting, alerts) is a script or jq, not a plugin.

    A plugin that reads the pixels can override `process_frames(frames, metas)`
    instead of `process_frame`, to process one frame of each source at once (a
    model's batch): see its docstring. `sources` is the number of sources seen.

    `emit(meta)` writes a line of the plugin's own at any time, from any thread,
    and `finish()` runs at the end of the input.
    """

    # What to do with a line that fails: invalid JSON, a ProtocolError, or an
    # exception raised by process_frame or process_meta.
    #   "pass":  pass the line on as it came in, with the error added to its
    #            `errors` list (default: the sink still releases the slot)
    #   "drop":  drop the line and release its slot (process_frame only)
    #   "raise": stop the plugin with the traceback (exit status 1)
    on_error: OnError = "pass"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        reads_frames = cls.process_frame is not VPipePlugin.process_frame
        if (reads_frames or _batches(cls)) and _reads_meta(cls):
            method = "process_frames" if _batches(cls) else "process_frame"
            raise TypeError(
                f"{cls.__name__} overrides both {method} and process_meta: "
                f"override {method} to read the frames, or process_meta to read "
                "only the JSON"
            )
        if _reads_meta(cls) and cls.on_error == "drop":
            raise TypeError(f"{cls.__name__}: {_NO_DROP}")

    def __init__(self) -> None:
        self._arenas: dict[str, PyShmArena] = {}
        # The arenas of the lines read so far: one per source
        self._sources: set[str] = set()
        self._failed_lines = 0
        self._skipped_lines = 0
        # The pipe while run() runs, for emit(), and whether a write found it closed
        self._out: BinaryIO | None = None
        self._out_lock = threading.Lock()
        self._broken = False

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """Override to add the plugin's own command-line options.

        Read them back in `from_args`. By convention, a model plugin takes its model
        as `--onnx PATH`.
        """

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Self:
        """Override to build the plugin from its parsed options. Calls `cls()`.

        Raise `vpipe.args.UsageError` for options that don't go together: the SDK
        prints the message and the usage, and exits with status 2.
        """
        return cls()

    @classmethod
    def from_argv(cls, argv: Sequence[str] | None = None) -> Self:
        """Builds the plugin from a command line (`sys.argv[1:]` by default).

        Every plugin gets `--on-error`, `--version` and `--describe`, plus the
        options of `add_arguments`. The class docstring is the description shown by
        `--help`.
        """
        return cls._build(*cls._parse(argv))

    @classmethod
    def _parser(cls) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description=cls.__doc__)
        if _reads_meta(cls):
            # Dropping would leave the slot held, before vpipe-sink
            choices: tuple[str, ...] = ("pass", "raise")
            what = "pass it on with an error, or stop"
        else:
            choices = get_args(OnError)
            what = "pass it on with an error, drop it, or stop"
        parser.add_argument(
            "--on-error",
            choices=choices,
            default=cls.on_error,
            help=f"what to do with a line that fails: {what} (default: %(default)s)",
        )
        parser.add_argument("-V", "--version", action=_Version, plugin=cls, help="print the version")
        describe = parser.add_argument(
            "--describe",
            action=_Describe,
            plugin=cls,
            help="print what this plugin is and the options it takes, as JSON, and exit",
        )
        cls.add_arguments(parser)
        if "--onnx" in parser._option_string_actions:
            describe.help = f"{describe.help}; with --onnx, the classes of the model too"
        return parser

    @classmethod
    def _parse(cls, argv: Sequence[str] | None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
        """Parses a command line. With `--describe`, prints the plugin's description
        on stdout instead, as one JSON object on a line, and exits with status 0."""
        parser = cls._parser()
        args = parser.parse_args(argv)
        description: dict[str, Any] | None = args.describe
        if description is None:
            return parser, args
        # By convention, the model is --onnx, and its class names --labels
        onnx: str | None = getattr(args, "onnx", None)
        if onnx is not None:
            try:
                description["model"] = describe_model(onnx, getattr(args, "labels", None))
            # Whatever a file that isn't a model fails with, it is a bad option
            except Exception as error:  # noqa: BLE001
                parser.error(f"can't read the model {onnx}: {error}")  # exits with status 2
        # As UTF-8 whatever the locale: a help text may hold any character
        sys.stdout.flush()
        sys.stdout.buffer.write(orjson.dumps(description) + b"\n")
        sys.stdout.buffer.flush()
        parser.exit()

    @classmethod
    def _about(cls) -> dict[str, Any]:
        """What `--describe` says of the plugin besides its options: its release,
        vpipe's, the protocol and the arena layout it speaks, and what it reads."""
        return {
            "version": cls._package_release(),
            "vpipe": metadata.version("vpipe"),
            "protocol": VPIPE_VERSION,
            "layout": LAYOUT_VERSION,
            "kind": "stage",
            "reads": "meta" if _reads_meta(cls) else "frames",
        }

    @classmethod
    def _package_release(cls) -> str | None:
        """The release of the package that holds the plugin: the one named after
        its top-level module (`vpipe_detect` is `vpipe-detect`), or else the one
        that installed it. None for a plugin that no package holds, such as a
        script."""
        module = cls.__module__.partition(".")[0]
        if module == "__main__":
            return None
        names = [module, *metadata.packages_distributions().get(module, [])]
        for name in names:
            try:
                return metadata.version(name)
            except metadata.PackageNotFoundError:
                pass
        return None

    @classmethod
    def version(cls) -> str:
        """What `--version` prints after the command's name: the release of the
        package that holds the plugin (see `_package_release`), then vpipe's and the
        protocol it speaks. A plugin that no package holds, such as a script,
        prints vpipe's alone.
        """
        sdk = f"vpipe {metadata.version('vpipe')}, protocol {VPIPE_VERSION}"
        release = cls._package_release()
        return f"({sdk})" if release is None else f"{release} ({sdk})"

    @classmethod
    def _build(cls, parser: argparse.ArgumentParser, args: argparse.Namespace) -> Self:
        try:
            plugin = cls.from_args(args)
        except UsageError as error:
            parser.error(str(error))  # exits with status 2
        plugin.on_error = args.on_error
        return plugin

    @classmethod
    def main(cls, argv: Sequence[str] | None = None) -> None:
        """Parses the command line, then runs the plugin.

        The entry point of a plugin: call `MyPlugin.main()` at the end of a script,
        or point a console script at it (`vpipe-my = "my_module:MyPlugin.main"`).
        """
        # --help, --describe and usage errors still print to stdout. From here on,
        # stdout is protected, so that what the plugin prints while it builds (a
        # library loading or compiling a model, say) can't reach the pipe
        parser, args = cls._parse(argv)
        _protect_stdout(cls.__name__)
        try:
            plugin = cls._build(parser, args)
        except KeyboardInterrupt:
            sys.exit(130)
        plugin.run()

    def _arena(self, shm_name: str) -> PyShmArena:
        # Opens and mmaps the arena only once, on the first frame
        if shm_name not in self._arenas:
            self._arenas[shm_name] = PyShmArena.open(shm_name)
        return self._arenas[shm_name]

    def _get_zero_copy_array(self, meta: Meta) -> Frame:
        mem_info = meta["memory"]
        shm_name = mem_info["shm_name"]
        h, w, c = mem_info["shape"]
        frame_bytes = h * w * c

        arena = self._arena(shm_name)
        if frame_bytes != arena.frame_bytes:
            raise ValueError(
                f"shape {[h, w, c]} needs {frame_bytes} bytes, "
                f"but the slots of {shm_name} hold {arena.frame_bytes}"
            )
        self._check_frame(_slot_of(meta))
        # Read-only view straight on the slot (zero copy). The buffer keeps the arena
        # mapped for as long as the view exists, and NumPy refuses writes to it.
        buf = arena.slot_buffer(mem_info["slot_id"])
        frame: Frame = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, c)
        return frame

    def _check_frame(self, slot: "_Slot") -> None:
        """Raises StaleFrameError unless the slot still holds the line's frame. A
        line without `frame_id` isn't checked."""
        if slot.frame_id is not None:
            self._arena(slot.shm_name).check_frame(slot.slot_id, slot.frame_id)

    def process_frame(self, frame: Frame, meta: Meta) -> Meta | None:
        """Override in your plugins that read the pixels (e.g. YOLO, Re-ID, OCR).

        Returns the enriched `meta`, or None to drop the frame: the SDK then
        releases its slot, since no later stage will see the line.
        """
        return meta

    def process_frames(self, frames: list[Frame], metas: list[Meta]) -> list[Meta | None]:
        """Override instead of `process_frame` to process several frames at once,
        such as a model's batch.

        The SDK passes the lines that are already waiting, in their order, at most
        one per source (arena), and never waits for more: when the plugin keeps
        up, a batch holds one frame. `sources`, the number of sources seen so far,
        is the most a batch holds. Returns one entry per frame, like
        `process_frame`: the enriched meta, or None to drop it. If it raises, every
        line of the batch fails (see `on_error`). The default calls
        `process_frame` on each frame.
        """
        return [self.process_frame(frame, meta) for frame, meta in zip(frames, metas)]

    @property
    def sources(self) -> int:
        """The number of sources (arenas) of the lines read so far."""
        return len(self._sources)

    def process_meta(self, meta: Meta) -> Meta | list[Meta]:
        """Override instead of `process_frame` in your plugins that read only the
        JSON of the frames being processed, before vpipe-sink (a tracker).

        `meta` is any JSON object, with or without `memory`. Returns it, enriched:
        the line can't be dropped, since the SDK doesn't know whether vpipe-sink
        released its slot yet. Filter after vpipe-sink with jq instead.

        A plugin that needs the next lines before it can finish this one (one
        frame of every source, in the order of their times) returns the list of
        the lines to pass on now instead: [] holds `meta`, and a later call
        returns it, in a list of its own. Every line it holds must be passed on
        in the end, by `finish()` at the latest, with `emit`: before vpipe-sink, a
        held line also holds its slot, which its source waits for.
        """
        return meta

    def emit(self, meta: Meta) -> None:
        """Writes a line of the plugin's own, now: an alert, a summary. Safe to
        call from any thread while `run()` runs (a worker that answers later, say):
        each line is written whole. Called from `process_*`, the line comes before
        the one being processed.
        """
        data = orjson.dumps(meta) + b"\n"
        with self._out_lock:
            if self._out is None:
                raise RuntimeError("emit() can only write while run() runs")
            self._write(data)

    def finish(self) -> None:
        """Override to act at the end of the input, after the last line: `emit` a
        summary, wait for a worker. The default does nothing."""

    def _log(self, message: str) -> None:
        print(f"{type(self).__name__}: {message}", file=sys.stderr)

    def run(self) -> None:
        """Processes the JSONL lines of stdin until EOF, then calls `finish()`.

        Exits with status 1 if any line or `finish()` failed (see `on_error`).
        Ctrl+C exits with status 130, without a traceback. When the next stage
        exits, the plugin stops at once with status 1, even while it waits for a
        line: see `_watch_stdout`.
        """
        if _reads_meta(type(self)) and self.on_error == "drop":
            raise ValueError(f"{type(self).__name__}: {_NO_DROP}")
        real_stdout_fd = _protect_stdout(type(self).__name__)
        pipe_out = os.fdopen(real_stdout_fd, "wb")

        try:
            self._process_lines(pipe_out)
            _close_pipe(pipe_out)
            if self._skipped_lines:
                self._log(f"{self._skipped_lines} frame(s) skipped for newer ones (leaky downstream)")
            if self._failed_lines:
                self._log(f"{self._failed_lines} line(s) failed")
                sys.exit(1)
        except KeyboardInterrupt:
            sys.exit(130)
        except BrokenPipeError:
            _exit_for_closed_stdout(type(self).__name__)

    def _process_lines(self, pipe_out: BinaryIO) -> None:
        with self._out_lock:
            self._out = pipe_out
        try:
            self._read_lines()
            self._finish()
        finally:
            with self._out_lock:
                self._out = None

    def _read_lines(self) -> None:
        reads_frames = not _reads_meta(type(self))
        batches = _batches(type(self))
        reader = _LineReader(sys.stdin.fileno())
        waiting: deque[_Waiting] = deque()
        line_no = 0
        while True:
            # Blocks only when no line waits: the lines that arrived while the
            # previous frame was processed are all read before the next one starts
            for raw_line in reader.waiting() if waiting else reader.wait():
                line_no += 1
                if raw_line.strip():
                    arena, leaky = _arena_of(raw_line)
                    if arena is not None:
                        self._sources.add(arena)
                    waiting.append(_Waiting(line_no, raw_line, arena, leaky))
            if not waiting:
                if reader.ended:
                    return
                continue
            if reads_frames:
                # Without the frames, an older line costs nothing to pass on
                self._skip_older(waiting)

            if batches:
                for meta in self._process_batch(_one_per_arena(waiting)):
                    if meta is not None:
                        self._write_line(orjson.dumps(meta) + b"\n")
                continue
            line = waiting.popleft()
            for updated_meta in self._process_line(line.line_no, line.raw):
                self._write_line(orjson.dumps(updated_meta) + b"\n")

    def _write_line(self, data: bytes) -> None:
        if self._broken:
            # emit() found the next stage gone, in another thread
            raise BrokenPipeError
        with self._out_lock:
            self._write(data)

    def _write(self, data: bytes) -> None:
        # Called with _out_lock held. A buffered write sends the whole line, even a
        # long one, then the flush passes it on at once
        assert self._out is not None
        try:
            self._out.write(data)
            self._out.flush()
        except BrokenPipeError:
            self._broken = True
            raise

    def _finish(self) -> None:
        try:
            self.finish()
        except BrokenPipeError:
            raise
        except Exception as error:
            if self.on_error == "raise":
                raise
            self._failed_lines += 1
            self._log("finish failed")
            traceback.print_exception(error, file=sys.stderr)

    def _skip_older(self, waiting: "deque[_Waiting]") -> None:
        """Leaky downstream: skips the waiting frames of an arena that has a newer
        frame waiting too, and releases their slots, so the plugin works on the
        freshest frame. The lines of other arenas, or other modes, stay in order."""
        newest = {line.leaky_arena: line.line_no for line in waiting if line.leaky_arena}
        if len(newest) == sum(line.leaky_arena is not None for line in waiting):
            return  # at most one leaky line per arena: nothing to skip
        kept: list[_Waiting] = []
        for line in waiting:
            if line.leaky_arena is None or newest[line.leaky_arena] == line.line_no:
                kept.append(line)
            else:
                self._skipped_lines += 1
                self._release(line.line_no, orjson.loads(line.raw))
        waiting.clear()
        waiting.extend(kept)

    def _process_line(self, line_no: int, raw_line: bytes) -> list[Meta]:
        """Returns the lines to pass on: none when the line is dropped, or held
        by process_meta."""
        try:
            meta = orjson.loads(raw_line)
            if not isinstance(meta, dict):
                raise ProtocolError("not a JSON object")
            if _reads_meta(type(self)):
                return _checked_metas(self.process_meta(meta))
            check_line(meta)
            slot = _slot_of(meta)
            frame_view = self._get_zero_copy_array(meta)

            # Runs the plugin logic (read-only access to frame_view)
            updated_meta = self.process_frame(frame_view, meta)
            if updated_meta is not None:
                # The frame may have been refilled while the plugin read it
                self._check_frame(slot)
        except BrokenPipeError:
            # emit() found the next stage gone
            raise
        except Exception as error:
            if self.on_error == "raise":
                raise
            failed = self._on_failure(line_no, raw_line, error)
            return [] if failed is None else [failed]

        if updated_meta is None:
            self._release(line_no, meta)
            return []
        return [updated_meta]

    def _process_batch(self, lines: list["_Waiting"]) -> list[Meta | None]:
        """The lines to pass on, in order, with None for the dropped ones: the
        lines that fail alone (bad JSON, a ProtocolError) are handled each on its
        own, and the others go through process_frames together."""
        results: list[Meta | None] = [None] * len(lines)
        ready: list[tuple[int, Frame, Meta]] = []
        slots: list[_Slot] = []
        for index, line in enumerate(lines):
            try:
                meta = orjson.loads(line.raw)
                if not isinstance(meta, dict):
                    raise ProtocolError("not a JSON object")
                check_line(meta)
                ready.append((index, self._get_zero_copy_array(meta), meta))
                slots.append(_slot_of(meta))
            except Exception as error:
                if self.on_error == "raise":
                    raise
                results[index] = self._on_failure(line.line_no, line.raw, error)
        if not ready:
            return results
        try:
            updated = self.process_frames([frame for _, frame, _ in ready], [meta for _, _, meta in ready])
            if len(updated) != len(ready):
                raise TypeError(f"process_frames returned {len(updated)} entries for {len(ready)} frames")
        except BrokenPipeError:
            raise
        except Exception as error:
            if self.on_error == "raise":
                raise
            for index, _, _ in ready:
                line = lines[index]
                results[index] = self._on_failure(line.line_no, line.raw, error)
            return results
        for (index, _, meta), slot, updated_meta in zip(ready, slots, updated):
            line = lines[index]
            if updated_meta is None:
                self._release(line.line_no, meta)
                continue
            try:
                # The frame may have been refilled while the plugin read it
                self._check_frame(slot)
            except StaleFrameError as error:
                if self.on_error == "raise":
                    raise
                updated_meta = self._on_failure(line.line_no, line.raw, error)
            results[index] = updated_meta
        return results

    def _on_failure(self, line_no: int, raw_line: bytes, error: Exception) -> Meta | None:
        self._failed_lines += 1
        message = f"{type(error).__name__}: {error}"
        if isinstance(error, (orjson.JSONDecodeError, ProtocolError, StaleFrameError)):
            # A bad input line: the traceback would only point at the SDK
            self._log(f"line {line_no}: {message}")
        else:
            if _reads_meta(type(self)):
                method = "process_meta"
            elif _batches(type(self)):
                method = "process_frames"
            else:
                method = "process_frame"
            self._log(f"line {line_no}: {method} failed")
            traceback.print_exception(error, file=sys.stderr)

        try:
            # The line as it came in: the plugin may have changed meta before
            # failing
            meta = orjson.loads(raw_line)
        except orjson.JSONDecodeError:
            meta = None
        if not isinstance(meta, dict):
            self._log(f"line {line_no}: dropped, it can't be passed on")
            return None

        if self.on_error == "drop":
            # A stale line holds no reference to its slot: nothing to release
            if not isinstance(error, StaleFrameError):
                self._release(line_no, meta)
            return None
        errors = meta.setdefault("errors", [])
        if not isinstance(errors, list):
            errors = meta["errors"] = [errors]
        errors.append({"stage": type(self).__name__, "error": message})
        return meta

    def _release(self, line_no: int, meta: Meta) -> None:
        """Releases the slot of a dropped line, which no later stage will see,
        unless the slot no longer holds the line's frame: the line then holds no
        reference, and releasing would take one from the frame that refilled it."""
        try:
            slot = _slot_of(meta)
            self._check_frame(slot)
            self._arena(slot.shm_name).release_slot(slot.slot_id)
        except StaleFrameError as error:
            self._failed_lines += 1
            self._log(f"line {line_no}: {error}; its slot isn't released")
        # Whatever failed, the line was handled: log it and go on
        except Exception as error:  # noqa: BLE001
            self._log(f"line {line_no}: could not release the slot: {error}")


_NO_DROP = (
    "a plugin that overrides process_meta can't drop lines, so on_error can't be "
    '"drop": before vpipe-sink, their slots would never be released'
)


def _reads_meta(cls: type[VPipePlugin]) -> bool:
    """Whether a plugin reads only the JSON: it overrides process_meta."""
    return cls.process_meta is not VPipePlugin.process_meta


def _batches(cls: type[VPipePlugin]) -> bool:
    """Whether a plugin processes several frames at once: it overrides
    process_frames."""
    return cls.process_frames is not VPipePlugin.process_frames


def _checked_metas(meta: object) -> list[Meta]:
    """What process_meta returned, as the lines to pass on: the line, or a list
    of lines."""
    if isinstance(meta, dict):
        return [meta]
    if isinstance(meta, list) and all(isinstance(line, dict) for line in meta):
        return meta
    raise TypeError(
        "process_meta must return the line, a dict, or a list of lines to pass "
        f"on, not {type(meta).__name__}: a plugin that reads only the JSON can't "
        "drop a line"
    )


class _Slot(NamedTuple):
    """The slot of a line, and the frame it must hold."""

    shm_name: str
    slot_id: int
    frame_id: int | None


def _slot_of(meta: Meta) -> _Slot:
    """The slot of a line. Read before the plugin gets the line, which it may
    change."""
    memory = meta["memory"]
    return _Slot(memory["shm_name"], memory["slot_id"], meta.get("frame_id"))


class _Waiting(NamedTuple):
    """A line read from stdin that the plugin hasn't processed yet."""

    line_no: int
    raw: bytes
    # Its arena, when it has one: the source it comes from
    arena: str | None
    # Its arena, when its source is leaky downstream: the line may then be
    # skipped for a newer one of the same arena
    leaky_arena: str | None


def _arena_of(raw_line: bytes) -> tuple[str | None, str | None]:
    """The arena of a line (or None), and that arena again when its source is
    leaky downstream (or None)."""
    try:
        meta = orjson.loads(raw_line)
    except orjson.JSONDecodeError:
        return None, None
    if not isinstance(meta, dict):
        return None, None
    memory = meta.get("memory")
    if not isinstance(memory, dict):
        return None, None
    shm_name = memory.get("shm_name")
    slot_id = memory.get("slot_id")
    if not (isinstance(shm_name, str) and isinstance(slot_id, int)):
        return None, None
    return shm_name, shm_name if meta.get("leaky") == "downstream" else None


def _one_per_arena(waiting: "deque[_Waiting]") -> list[_Waiting]:
    """Takes the first waiting line of each arena: at most one frame per source,
    in the order they came. The lines of a source stay in order, but a line may
    pass one of another source that waits behind another line of its own. A line
    without an arena at the front goes alone, so that it fails on its own."""
    if waiting[0].arena is None:
        return [waiting.popleft()]
    batch: list[_Waiting] = []
    kept: list[_Waiting] = []
    arenas: set[str] = set()
    for line in waiting:
        if line.arena is not None and line.arena not in arenas:
            arenas.add(line.arena)
            batch.append(line)
        else:
            kept.append(line)
    waiting.clear()
    waiting.extend(kept)
    return batch


class _LineReader:
    """Reads lines from a file descriptor, and tells which ones are waiting: those
    already written by the previous stage, read without blocking."""

    def __init__(self, fd: int) -> None:
        self._fd = fd
        self._buffer = bytearray()
        self._eof = False

    @property
    def ended(self) -> bool:
        """True once the input is closed and every line was returned."""
        return self._eof and not self._buffer

    def waiting(self) -> list[bytes]:
        """The complete lines that can be read now, without blocking."""
        if not self._eof and select.select([self._fd], [], [], 0)[0]:
            self._read()
        return self._lines()

    def wait(self) -> list[bytes]:
        """Blocks until at least one line can be read. Returns [] at the end of the
        input, after a last line without a newline, if any."""
        while not (lines := self.waiting()):
            if self._eof:
                rest = bytes(self._buffer)
                self._buffer.clear()
                return [rest] if rest else []
            self._read()
        return lines

    def _read(self) -> None:
        data = os.read(self._fd, 1 << 16)
        if data:
            self._buffer += data
        else:
            self._eof = True

    def _lines(self) -> list[bytes]:
        end = self._buffer.rfind(b"\n")
        if end < 0:
            return []
        lines = bytes(self._buffer[:end]).split(b"\n")
        del self._buffer[: end + 1]
        return lines
