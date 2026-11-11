import argparse
import io
import os
import select
import sys
import threading
import traceback
from collections import deque
from collections.abc import Iterable, Sequence
from typing import Any, BinaryIO, Literal, NamedTuple, TypeVar, get_args

import numpy as np
import numpy.typing as npt
import orjson

from ._core import PyShmArena
from .protocol import ProtocolError, check_line

Frame = npt.NDArray[np.uint8]
Meta = dict[str, Any]
OnError = Literal["pass", "drop", "raise"]
P = TypeVar("P", bound="_Stage")

# The pipe, once _protect_stdout() has moved it off fd 1
_pipe_fd: int | None = None


def _protect_stdout() -> int:
    """Protects the JSONL pipe: moves it to a private descriptor, and points fd 1
    at stderr, so that every print() and every library's output goes to stderr.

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
    return _pipe_fd


class _Stage:
    """What the stages of the SDK share: their command line, the protection of
    stdout, the failed lines, and how run() stops. The subclasses process the lines
    (`_process_lines`)."""

    # What to do with a line that fails: invalid JSON, a ProtocolError, or an
    # exception raised by the plugin's method.
    #   "pass":  pass the line on as it came in, with the error added to its
    #            `errors` list (default: the sink still releases the slot)
    #   "drop":  drop the line (VPipePlugin releases its slot)
    #   "raise": stop the plugin with the traceback (exit status 1)
    on_error: OnError = "pass"
    # The method of the plugin that processes a line, for the logs
    _method = "process_frame"

    def __init__(self) -> None:
        self._failed_lines = 0

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """Override to add the plugin's own command-line options.

        Read them back in `from_args`. By convention, a model plugin takes its model
        as `--onnx PATH`.
        """

    @classmethod
    def from_args(cls: type[P], args: argparse.Namespace) -> P:
        """Override to build the plugin from its parsed options. Calls `cls()`."""
        return cls()

    @classmethod
    def from_argv(cls: type[P], argv: Sequence[str] | None = None) -> P:
        """Builds the plugin from a command line (`sys.argv[1:]` by default).

        Every plugin gets `--on-error`, plus the options of `add_arguments`. The
        class docstring is the description shown by `--help`.
        """
        return cls._build(cls._parse_args(argv))

    @classmethod
    def _parse_args(cls, argv: Sequence[str] | None) -> argparse.Namespace:
        parser = argparse.ArgumentParser(description=cls.__doc__)
        parser.add_argument(
            "--on-error",
            choices=get_args(OnError),
            default=cls.on_error,
            help="what to do with a line that fails: pass it on with an error, "
            "drop it, or stop (default: %(default)s)",
        )
        cls.add_arguments(parser)
        return parser.parse_args(argv)

    @classmethod
    def _build(cls: type[P], args: argparse.Namespace) -> P:
        plugin = cls.from_args(args)
        plugin.on_error = args.on_error
        return plugin

    @classmethod
    def main(cls, argv: Sequence[str] | None = None) -> None:
        """Parses the command line, then runs the plugin.

        The entry point of a plugin: call `MyPlugin.main()` at the end of a script,
        or point a console script at it (`vpipe-my = "my_module:MyPlugin.main"`).
        """
        # --help and usage errors still print to stdout. From here on, stdout is
        # protected, so that what the plugin prints while it builds (a library
        # loading or compiling a model, say) can't reach the pipe
        args = cls._parse_args(argv)
        _protect_stdout()
        try:
            plugin = cls._build(args)
        except KeyboardInterrupt:
            sys.exit(130)
        plugin.run()

    def _log(self, message: str) -> None:
        print(f"{type(self).__name__}: {message}", file=sys.stderr)

    def run(self) -> None:
        """Processes the JSONL lines of stdin until EOF.

        Exits with status 1 if any line failed (see `on_error`). Ctrl+C exits with
        status 130, and a closed stdout (the next stage exited) with status 1, both
        without a traceback.
        """
        real_stdout_fd = _protect_stdout()
        pipe_out = os.fdopen(real_stdout_fd, "wb")

        try:
            self._process_lines(pipe_out)
            pipe_out.close()
            self._report()
            if self._failed_lines:
                self._log(f"{self._failed_lines} line(s) failed")
                sys.exit(1)
        except KeyboardInterrupt:
            sys.exit(130)
        except BrokenPipeError:
            self._log("stdout closed by the next stage, stopping")
            # The writer flushes what's left of its buffer at exit: send it to
            # /dev/null instead of the broken pipe, which would raise again
            os.dup2(os.open(os.devnull, os.O_WRONLY), real_stdout_fd)
            sys.exit(1)

    def _process_lines(self, pipe_out: BinaryIO) -> None:
        raise NotImplementedError

    def _report(self) -> None:
        """Logs what the stage did besides passing lines on, at the end."""

    def _on_failure(
        self, line_no: int, raw_line: bytes, error: Exception
    ) -> Meta | None:
        self._failed_lines += 1
        message = f"{type(error).__name__}: {error}"
        if isinstance(error, (orjson.JSONDecodeError, ProtocolError)):
            # A bad input line: the traceback would only point at the SDK
            self._log(f"line {line_no}: {message}")
        else:
            self._log(f"line {line_no}: {self._method} failed")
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
            self._dropped(line_no, meta)
            return None
        errors = meta.setdefault("errors", [])
        if not isinstance(errors, list):
            errors = meta["errors"] = [errors]
        errors.append({"stage": type(self).__name__, "error": message})
        return meta

    def _dropped(self, line_no: int, meta: Meta) -> None:
        """Called for each line that fails and is dropped (on_error "drop")."""


class VPipePlugin(_Stage):
    """A stage that reads the frame of each line: override `process_frame`.

    The SDK maps each arena once, gives `process_frame` a read-only view of the
    frame, skips the stale frames of a leaky downstream source, and releases the
    slots of the lines it drops.
    """

    def __init__(self) -> None:
        super().__init__()
        self._arenas: dict[str, PyShmArena] = {}
        self._skipped_lines = 0

    def _arena(self, shm_name: str) -> PyShmArena:
        # Opens and mmaps the arena only once, on the first frame
        if shm_name not in self._arenas:
            self._arenas[shm_name] = PyShmArena.open(shm_name)
        return self._arenas[shm_name]

    def _get_zero_copy_array(self, mem_info: dict[str, Any]) -> Frame:
        shm_name = mem_info["shm_name"]
        h, w, c = mem_info["shape"]
        frame_bytes = h * w * c

        arena = self._arena(shm_name)
        if frame_bytes != arena.frame_bytes:
            raise ValueError(
                f"shape {[h, w, c]} needs {frame_bytes} bytes, "
                f"but the slots of {shm_name} hold {arena.frame_bytes}"
            )
        # Read-only view straight on the slot (zero copy). The buffer keeps the arena
        # mapped for as long as the view exists, and NumPy refuses writes to it.
        buf = arena.slot_buffer(mem_info["slot_id"])
        frame: Frame = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, c)
        return frame

    def process_frame(self, frame: Frame, meta: Meta) -> Meta | None:
        """Override in your plugins (e.g. YOLO, Re-ID, OCR).

        Returns the enriched `meta`, or None to drop the frame: the SDK then
        releases its slot, since no later stage will see the line.
        """
        return meta

    def _report(self) -> None:
        if self._skipped_lines:
            self._log(
                f"{self._skipped_lines} frame(s) skipped for newer ones "
                "(leaky downstream)"
            )

    def _process_lines(self, pipe_out: BinaryIO) -> None:
        reader = _LineReader(sys.stdin.fileno())
        waiting: deque[_Waiting] = deque()
        line_no = 0
        while True:
            # Blocks only when no line waits: the lines that arrived while the
            # previous frame was processed are all read before the next one starts
            for raw_line in reader.waiting() if waiting else reader.wait():
                line_no += 1
                if raw_line.strip():
                    waiting.append(_Waiting(line_no, raw_line, _leaky_arena(raw_line)))
            if not waiting:
                if reader.ended:
                    return
                continue
            self._skip_stale(waiting)

            line = waiting.popleft()
            updated_meta = self._process_line(line.line_no, line.raw)
            if updated_meta is None:
                continue
            # A buffered write sends the whole line, even a long one, then the flush
            # passes it on at once
            pipe_out.write(orjson.dumps(updated_meta) + b"\n")
            pipe_out.flush()

    def _skip_stale(self, waiting: "deque[_Waiting]") -> None:
        """Leaky downstream: skips the waiting frames of an arena that has a newer
        frame waiting too, and releases their slots, so the plugin works on the
        freshest frame. The lines of other arenas, or other modes, stay in order."""
        newest = {
            line.leaky_arena: line.line_no for line in waiting if line.leaky_arena
        }
        if len(newest) == sum(line.leaky_arena is not None for line in waiting):
            return  # at most one leaky line per arena: nothing to skip
        kept: list[_Waiting] = []
        for line in waiting:
            if line.leaky_arena is None or newest[line.leaky_arena] == line.line_no:
                kept.append(line)
            else:
                self._skipped_lines += 1
                self._release(line.line_no, orjson.loads(line.raw)["memory"])
        waiting.clear()
        waiting.extend(kept)

    def _process_line(self, line_no: int, raw_line: bytes) -> Meta | None:
        """Returns the line to pass on, or None when it is dropped."""
        try:
            meta = orjson.loads(raw_line)
            if not isinstance(meta, dict):
                raise ProtocolError("not a JSON object")
            check_line(meta)
            frame_view = self._get_zero_copy_array(meta["memory"])

            # Runs the plugin logic (read-only access to frame_view)
            updated_meta = self.process_frame(frame_view, meta)
        except Exception as error:
            if self.on_error == "raise":
                raise
            return self._on_failure(line_no, raw_line, error)

        if updated_meta is None:
            self._release(line_no, meta["memory"])
        return updated_meta

    def _dropped(self, line_no: int, meta: Meta) -> None:
        self._release(line_no, meta.get("memory"))

    def _release(self, line_no: int, memory: Any) -> None:
        """Releases the slot of a dropped line, which no later stage will see."""
        try:
            self._arena(memory["shm_name"]).release_slot(memory["slot_id"])
        except Exception as error:
            self._log(f"line {line_no}: could not release the slot: {error}")


class MetaPlugin(_Stage):
    """A stage that reads and writes JSON lines, and never maps a frame.

    Override `process_line(meta)`, which returns the lines to write for each line
    read: none, the line itself, or several. `finish()` returns the lines to write
    at the end of the input, and `emit(meta)` writes one at any time, from any
    thread. Its options, errors and exits are those of VPipePlugin.

    It holds no slot and releases none: a stage that doesn't pass every line on
    goes after vpipe-sink, where every slot is already released.
    """

    _method = "process_line"

    def __init__(self) -> None:
        super().__init__()
        self._out: BinaryIO | None = None
        self._out_lock = threading.Lock()
        self._broken = False

    def process_line(self, meta: Meta) -> Iterable[Meta]:
        """Override in your plugins: the lines to write for this one, in order.

        `meta` is the parsed line, a JSON object. The default writes it as is.
        """
        return [meta]

    def finish(self) -> Iterable[Meta]:
        """Override to write lines at the end of the input, after the last one
        read (a summary, the events still open, ...). The default writes none."""
        return []

    def emit(self, meta: Meta) -> None:
        """Writes a line now. Safe to call from any thread while `run()` runs (a
        worker that answers later, say): each line is written whole."""
        data = orjson.dumps(meta) + b"\n"
        with self._out_lock:
            if self._out is None:
                raise RuntimeError("emit() can only write while run() runs")
            self._write(data)

    def _write(self, data: bytes) -> None:
        # Called with _out_lock held
        assert self._out is not None
        try:
            self._out.write(data)
            self._out.flush()
        except BrokenPipeError:
            self._broken = True
            raise

    def _write_lines(self, data: bytes) -> None:
        if self._broken:
            # A thread found the next stage gone
            raise BrokenPipeError
        if data:
            with self._out_lock:
                self._write(data)

    def _process_lines(self, pipe_out: BinaryIO) -> None:
        with self._out_lock:
            self._out = pipe_out
        try:
            reader = _LineReader(sys.stdin.fileno())
            line_no = 0
            while lines := reader.wait():
                for raw_line in lines:
                    line_no += 1
                    if raw_line.strip():
                        self._write_lines(self._process_line(line_no, raw_line))
            self._write_lines(self._finish())
        finally:
            with self._out_lock:
                self._out = None

    def _process_line(self, line_no: int, raw_line: bytes) -> bytes:
        """The lines to write for one line read, as bytes."""
        try:
            meta = orjson.loads(raw_line)
            if not isinstance(meta, dict):
                raise ProtocolError("not a JSON object")
            return _dumps(self.process_line(meta))
        except BrokenPipeError:
            raise
        except Exception as error:
            if self.on_error == "raise":
                raise
            failed = self._on_failure(line_no, raw_line, error)
            return b"" if failed is None else _dumps([failed])

    def _finish(self) -> bytes:
        try:
            return _dumps(self.finish())
        except BrokenPipeError:
            raise
        except Exception as error:
            if self.on_error == "raise":
                raise
            self._failed_lines += 1
            self._log("finish failed")
            traceback.print_exception(error, file=sys.stderr)
            return b""


def _dumps(lines: Iterable[Meta]) -> bytes:
    """JSON lines, ready to be written in one go."""
    return b"".join(orjson.dumps(line) + b"\n" for line in lines)


class _Waiting(NamedTuple):
    """A line read from stdin that the plugin hasn't processed yet."""

    line_no: int
    raw: bytes
    # Its arena, when its source is leaky downstream: the line may then be
    # skipped for a newer one of the same arena
    leaky_arena: str | None


def _leaky_arena(raw_line: bytes) -> str | None:
    """The arena of a line whose source is leaky downstream, or None."""
    try:
        meta = orjson.loads(raw_line)
    except orjson.JSONDecodeError:
        return None
    if not isinstance(meta, dict) or meta.get("leaky") != "downstream":
        return None
    memory = meta.get("memory")
    if not isinstance(memory, dict):
        return None
    shm_name = memory.get("shm_name")
    slot_id = memory.get("slot_id")
    if isinstance(shm_name, str) and isinstance(slot_id, int):
        return shm_name
    return None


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
