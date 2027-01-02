"""--describe: what a plugin is and every option it takes, as the JSON object of
interface/README.md, read from its argparse parser."""

import argparse
import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest

from vpipe import LAYOUT_VERSION, VPIPE_VERSION, Frame, Meta, VPipePlugin, model_arg
from vpipe.args import attribute_name, fraction, name_list, per_channel, positive_int

from helpers import help_options, tiny_detector_onnx


def _percent(text: str) -> float:
    return float(text) / 100


class EveryOption(VPipePlugin):
    """Has one option of each kind, to describe them all,
    on two lines.

    Its description has two paragraphs, of which this one
    is the first.

    And this one the second.
    """

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--onnx", required=True, type=model_arg, help="the model")
        parser.add_argument("--labels", type=model_arg, help="its class names")
        parser.add_argument("--name", help="any text")
        parser.add_argument("-c", "--count", type=int, default=3, help="how many (default: %(default)s)")
        parser.add_argument("--ratio", type=float, default=0.5)
        parser.add_argument("--file", type=Path, metavar="PATH", help="a file")
        parser.add_argument("--mode", choices=["fast", "slow"], default="fast", help="one of %(choices)s")
        parser.add_argument("--verbose", action="store_true", help="say more")
        parser.add_argument("--batch", type=positive_int, default=4)
        parser.add_argument("--conf", type=fraction, default=0.25)
        parser.add_argument("--classes", type=name_list)
        parser.add_argument("--mean", type=per_channel, default=(0.0, 0.5, 1.0))
        parser.add_argument("--attribute", type=attribute_name, default="label")
        parser.add_argument("--share", type=_percent, default=0.1, help="a share, in %%")
        parser.add_argument("--roi", action="append", default=[], metavar="X1,Y1,X2,Y2", help="repeatable")
        parser.add_argument("--hidden", help=argparse.SUPPRESS)
        group = parser.add_argument_group("a group", "its options come last in --help")
        group.add_argument("--reid", nargs="?", const="reid", metavar="ATTRIBUTE")
        parser.add_argument("--last", help="added last, but shown before the group")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "EveryOption":
        raise AssertionError("--describe must not build the plugin")


def _describe(plugin: type[VPipePlugin], capsys: pytest.CaptureFixture[str], *args: str) -> dict[str, Any]:
    """What `--describe` (and `args`) prints: one JSON object on one line."""
    with pytest.raises(SystemExit) as exit_info:
        plugin.from_argv(["--describe", *args])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert out.endswith("\n") and out.count("\n") == 1
    description = json.loads(out)
    assert isinstance(description, dict)
    return description


def _refused(plugin: type[VPipePlugin], capsys: pytest.CaptureFixture[str], *args: str) -> str:
    """The usage error of `--describe` with `args`: nothing on stdout, and status 2."""
    with pytest.raises(SystemExit) as exit_info:
        plugin.from_argv(["--describe", *args])
    assert exit_info.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    return captured.err


def _option(description: dict[str, Any], name: str) -> dict[str, Any]:
    (option,) = (option for option in description["options"] if option["name"] == name)
    assert isinstance(option, dict)
    return option


def test_a_plugin_is_described_without_its_required_options(capsys: pytest.CaptureFixture[str]) -> None:
    description = _describe(EveryOption, capsys)

    assert list(description) == [
        "interface",
        "name",
        "version",
        "vpipe",
        "protocol",
        "layout",
        "kind",
        "reads",
        "summary",
        "description",
        "options",
        "groups",
        "positionals",
        "trailing",
    ]
    assert description["interface"] == 1
    # This module isn't a package's: its plugins have no release of their own
    assert description["version"] is None
    assert description["vpipe"] == metadata.version("vpipe")
    assert description["protocol"] == VPIPE_VERSION
    assert description["layout"] == LAYOUT_VERSION
    assert description["kind"] == "stage"
    assert (description["groups"], description["positionals"], description["trailing"]) == ([], [], None)


def test_the_docstring_gives_the_summary_and_the_description(capsys: pytest.CaptureFixture[str]) -> None:
    description = _describe(EveryOption, capsys)
    # Each paragraph on one line, whatever the width it was written for
    assert description["summary"] == "Has one option of each kind, to describe them all, on two lines."
    assert description["description"] == (
        "Its description has two paragraphs, of which this one is the first.\n\nAnd this one the second."
    )

    class OneLine(VPipePlugin):
        """Does one thing."""

    class Silent(VPipePlugin):
        pass

    one_line = _describe(OneLine, capsys)
    assert (one_line["summary"], one_line["description"]) == ("Does one thing.", None)
    silent = _describe(Silent, capsys)
    assert (silent["summary"], silent["description"]) == ("", None)


def test_a_plugin_reads_the_frames_or_only_the_json(capsys: pytest.CaptureFixture[str]) -> None:
    class Pixels(VPipePlugin):
        def process_frame(self, frame: Frame, meta: Meta) -> Meta | None:
            return meta

    class Batches(VPipePlugin):
        def process_frames(self, frames: list[Frame], metas: list[Meta]) -> list[Meta | None]:
            return list(metas)

    class Json(VPipePlugin):
        def process_meta(self, meta: Meta) -> Meta | list[Meta]:
            return meta

    assert _describe(Pixels, capsys)["reads"] == "frames"
    assert _describe(Batches, capsys)["reads"] == "frames"
    assert _describe(Json, capsys)["reads"] == "meta"
    # A plugin that overrides nothing still gets the frames mapped
    assert _describe(VPipePlugin, capsys)["reads"] == "frames"
    # A plugin that can't drop a line doesn't offer to
    assert _option(_describe(Json, capsys), "on-error")["choices"] == ["pass", "raise"]


def test_the_options_come_in_the_order_of_help(capsys: pytest.CaptureFixture[str]) -> None:
    names = [option["name"] for option in _describe(EveryOption, capsys)["options"]]
    with pytest.raises(SystemExit):
        EveryOption.from_argv(["--help"])
    in_help = help_options(capsys.readouterr().out)

    # --help lists --describe, which describes neither itself, --help nor --version
    assert in_help[:4] == ["help", "on-error", "version", "describe"]
    assert names == [option for option in in_help if option not in ("help", "version", "describe")]
    # A hidden option isn't described, and the options of a group come last
    assert "hidden" not in names
    assert names[-2:] == ["last", "reid"]


def test_each_type_of_option_has_its_name(capsys: pytest.CaptureFixture[str]) -> None:
    description = _describe(EveryOption, capsys)
    types = {option["name"]: option["type"] for option in description["options"]}
    assert types == {
        "on-error": "choice",
        "onnx": "model",
        "labels": "model",
        "name": "string",
        "count": "int",
        "ratio": "float",
        "file": "path",
        "mode": "choice",
        "verbose": "flag",
        "batch": "positive_int",
        "conf": "fraction",
        "classes": "name_list",
        "mean": "per_channel",
        "attribute": "attribute_name",
        "share": "string",
        "roi": "string",
        "last": "string",
        "reid": "string",
    }
    # A function of the plugin's own is named, as a hint
    assert _option(description, "share")["type_name"] == "_percent"
    assert all("type_name" not in option for option in description["options"] if option["name"] != "share")


def test_an_option_is_described_as_help_shows_it(capsys: pytest.CaptureFixture[str]) -> None:
    description = _describe(EveryOption, capsys)
    assert _option(description, "count") == {
        "name": "count",
        "flags": ["-c", "--count"],
        "type": "int",
        "metavar": "COUNT",
        "default": 3,
        "required": False,
        "repeatable": False,
        "help": "how many (default: 3)",
    }
    assert _option(description, "onnx") == {
        "name": "onnx",
        "flags": ["--onnx"],
        "type": "model",
        "metavar": "ONNX",
        "required": True,
        "repeatable": False,
        "help": "the model",
    }
    assert _option(description, "mode") == {
        "name": "mode",
        "flags": ["--mode"],
        "type": "choice",
        "metavar": "{fast,slow}",
        "default": "fast",
        "choices": ["fast", "slow"],
        "required": False,
        "repeatable": False,
        "help": "one of fast, slow",
    }
    # No value, so no name for it, and no default
    assert _option(description, "verbose") == {
        "name": "verbose",
        "flags": ["--verbose"],
        "type": "flag",
        "required": False,
        "repeatable": False,
        "help": "say more",
    }
    assert _option(description, "file")["metavar"] == "PATH"
    assert _option(description, "share")["help"] == "a share, in %"
    assert _option(description, "ratio")["help"] == ""


def test_the_types_of_vpipe_args_come_with_the_bounds_they_check(capsys: pytest.CaptureFixture[str]) -> None:
    description = _describe(EveryOption, capsys)
    batch = _option(description, "batch")
    assert (batch["default"], batch["min"], "max" in batch) == (4, 1, False)
    conf = _option(description, "conf")
    assert (conf["default"], conf["min"], conf["max"]) == (0.25, 0, 1)
    assert "min" not in _option(description, "count")


def test_a_default_is_a_json_value_and_an_empty_one_is_none(capsys: pytest.CaptureFixture[str]) -> None:
    description = _describe(EveryOption, capsys)
    assert _option(description, "mean")["default"] == [0.0, 0.5, 1.0]
    assert _option(description, "attribute")["default"] == "label"
    assert "default" not in _option(description, "classes")
    roi = _option(description, "roi")
    assert (roi["repeatable"], roi["metavar"], "default" in roi) == (True, "X1,Y1,X2,Y2", False)


def test_positionals_and_exclusive_options_are_described(capsys: pytest.CaptureFixture[str]) -> None:
    class Copy(VPipePlugin):
        @classmethod
        def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
            parser.add_argument("files", nargs="+", type=Path, metavar="FILE", help="where to copy")
            inputs = parser.add_mutually_exclusive_group(required=True)
            inputs.add_argument("--video", type=Path)
            inputs.add_argument("--rtsp")

    description = _describe(Copy, capsys)
    assert description["positionals"] == [
        {
            "name": "files",
            "type": "path",
            "metavar": "FILE",
            "required": True,
            "repeatable": True,
            "help": "where to copy",
        }
    ]
    assert description["groups"] == [
        {"id": "video|rtsp", "options": ["video", "rtsp"], "required": True, "multiple": False}
    ]
    assert [option["name"] for option in description["options"]] == ["on-error", "video", "rtsp"]


def test_the_other_options_are_still_checked(capsys: pytest.CaptureFixture[str]) -> None:
    _describe(EveryOption, capsys, "--conf", "0.5", "--name", "x")
    assert "1.5 is not between 0 and 1" in _refused(EveryOption, capsys, "--conf", "1.5")
    assert "unrecognized arguments: --frobnicate" in _refused(EveryOption, capsys, "--frobnicate")


# --- A model's classes ----------------------------------------------------------


def test_a_model_given_with_describe_adds_its_classes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    onnx = tiny_detector_onnx(tmp_path / "tiny.onnx")
    # In any order, and without building the plugin, which from_args refuses to do
    description = _describe(EveryOption, capsys, "--onnx", onnx)
    assert description["model"] == {"onnx": onnx, "classes": ["person", "car"]}
    assert list(description)[-1] == "model"

    with pytest.raises(SystemExit):
        EveryOption.from_argv(["--onnx", onnx, "--describe"])
    assert json.loads(capsys.readouterr().out) == description
    # The options themselves are those described without a model
    del description["model"]
    assert description == _describe(EveryOption, capsys)


def test_the_labels_file_names_the_classes_instead(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    onnx = tiny_detector_onnx(tmp_path / "tiny.onnx")
    labels = tmp_path / "labels.txt"
    labels.write_text("pedestrian\nvehicle\nbike\n")

    description = _describe(EveryOption, capsys, "--onnx", onnx, "--labels", str(labels))
    assert description["model"]["classes"] == ["pedestrian", "vehicle", "bike"]


def test_a_model_without_names_has_no_classes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    onnx = tiny_detector_onnx(tmp_path / "tiny.onnx", names=None)
    assert _describe(EveryOption, capsys, "--onnx", onnx)["model"] == {"onnx": onnx, "classes": []}


def test_a_class_without_a_name_is_known_by_its_number(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    onnx = tiny_detector_onnx(tmp_path / "tiny.onnx", names="{0: 'person', 2: 'car'}")
    # Each class at the place of its number
    assert _describe(EveryOption, capsys, "--onnx", onnx)["model"]["classes"] == ["person", "1", "car"]


def test_a_model_is_found_by_name_in_the_models_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VPIPE_MODELS", str(tmp_path))
    onnx = tiny_detector_onnx(tmp_path / "tiny.onnx")
    monkeypatch.chdir(tmp_path.parent)

    assert _describe(EveryOption, capsys, "--onnx", "tiny.onnx")["model"]["onnx"] == onnx


def test_a_model_that_is_missing_or_unreadable_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VPIPE_MODELS", str(tmp_path / "models"))
    missing = _refused(EveryOption, capsys, "--onnx", str(tmp_path / "missing.onnx"))
    assert "error: argument --onnx: model" in missing

    garbage = tmp_path / "garbage.onnx"
    garbage.write_bytes(b"this is not an ONNX model" * 8)
    assert f"error: can't read the model {garbage}" in _refused(EveryOption, capsys, "--onnx", str(garbage))

    onnx = tiny_detector_onnx(tmp_path / "tiny.onnx")
    empty = tmp_path / "labels.txt"
    empty.write_text("")
    assert "no class names" in _refused(EveryOption, capsys, "--onnx", onnx, "--labels", str(empty))


def test_describe_reads_the_metadata_without_loading_the_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tinygrad.nn import onnx as tinygrad_onnx

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("--describe must not load the model")

    monkeypatch.setattr(tinygrad_onnx.OnnxRunner, "__init__", refuse)
    onnx = tiny_detector_onnx(tmp_path / "tiny.onnx")
    assert _describe(EveryOption, capsys, "--onnx", onnx)["model"]["classes"] == ["person", "car"]


# --- As a command ---------------------------------------------------------------

SCRIPT = """
import sys
from vpipe import VPipePlugin

class Loud(VPipePlugin):
    '''Prints while it is built.'''

    def __init__(self):
        super().__init__()
        print("built")

    @classmethod
    def add_arguments(cls, parser):
        # Written in ASCII: the script itself goes through the ASCII locale below
        parser.add_argument("--unit", default="m/s\\u00b2", help="a unit (default: %(default)s)")

sys.argv[0] = "vpipe-loud"
Loud.main()
"""


def test_main_prints_the_description_alone_on_stdout_and_exits() -> None:
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT, "--describe"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        timeout=60,
        # An ASCII locale: the description is UTF-8 all the same
        env={"LC_ALL": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"},
    )
    assert result.returncode == 0, result.stderr.decode()
    assert result.stderr == b""
    assert result.stdout.endswith(b"\n") and result.stdout.count(b"\n") == 1
    description = json.loads(result.stdout.decode("utf-8"))
    assert description["name"] == "vpipe-loud"
    assert description["summary"] == "Prints while it is built."
    # A script has no release of its own
    assert description["version"] is None
    unit = description["options"][-1]
    assert (unit["default"], unit["help"]) == ("m/s²", "a unit (default: m/s²)")
