"""A plugin's command line: its own options, --on-error, --help and --version."""

import argparse
from importlib import metadata

import pytest

import vpipe
from vpipe import VPIPE_VERSION, VPipePlugin
from vpipe.args import UsageError
from vpipe_detect import DetectPlugin


class ThresholdPlugin(VPipePlugin):
    """Keeps the frames brighter than a threshold."""

    def __init__(self, threshold: float) -> None:
        super().__init__()
        self.threshold = threshold

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--threshold", type=float, default=128.0)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ThresholdPlugin":
        return cls(args.threshold)


def test_from_argv_builds_the_plugin_from_its_options() -> None:
    plugin = ThresholdPlugin.from_argv(["--threshold", "42", "--on-error", "drop"])

    assert isinstance(plugin, ThresholdPlugin)
    assert plugin.threshold == 42.0
    assert plugin.on_error == "drop"
    # The class default is untouched
    assert ThresholdPlugin.on_error == "pass"


def test_from_argv_defaults() -> None:
    plugin = ThresholdPlugin.from_argv([])
    assert (plugin.threshold, plugin.on_error) == (128.0, "pass")

    class Strict(VPipePlugin):
        on_error = "raise"

    assert Strict.from_argv([]).on_error == "raise"


def test_help_shows_the_class_docstring_and_every_option(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        ThresholdPlugin.from_argv(["--help"])

    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "Keeps the frames brighter than a threshold." in out
    assert "--threshold" in out
    assert "--on-error {pass,drop,raise}" in out


def test_a_bad_option_exits_with_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        ThresholdPlugin.from_argv(["--on-error", "ignore"])

    assert exit_info.value.code == 2
    assert "invalid choice: 'ignore'" in capsys.readouterr().err


class RangePlugin(VPipePlugin):
    """Keeps the frames whose brightness is in a range."""

    def __init__(self, low: float, high: float) -> None:
        super().__init__()
        self.low, self.high = low, high

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--low", type=float, default=0.0)
        parser.add_argument("--high", type=float, default=255.0)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "RangePlugin":
        if args.low > args.high:
            raise UsageError("--low must not be over --high")
        return cls(args.low, args.high)


def test_options_that_don_t_go_together_are_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert RangePlugin.from_argv(["--low", "10", "--high", "20"]).low == 10.0

    with pytest.raises(SystemExit) as exit_info:
        RangePlugin.from_argv(["--low", "30", "--high", "20"])

    # As for a bad value: the usage, then the message, and status 2
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("usage: ")
    assert "error: --low must not be over --high" in err


SDK = f"vpipe {metadata.version('vpipe')}, protocol {VPIPE_VERSION}"


def test_vpipe_has_the_version_of_its_package() -> None:
    assert vpipe.__version__ == metadata.version("vpipe")


def test_version_prints_the_plugin_s_package_then_vpipe_s(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        DetectPlugin.from_argv(["--version"])

    assert exit_info.value.code == 0
    # After the command's name, which argparse takes from sys.argv[0]
    out = capsys.readouterr().out
    assert out.endswith(f" {metadata.version('vpipe-detect')} ({SDK})\n")


def test_version_comes_before_the_required_options(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # vpipe-detect needs --onnx, but not to print its version
    with pytest.raises(SystemExit) as exit_info:
        DetectPlugin.from_argv(["-V"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out.endswith(f" {DetectPlugin.version()}\n")


def test_a_plugin_that_no_package_holds_prints_vpipe_s_version() -> None:
    # This module isn't a package's
    assert ThresholdPlugin.version() == f"({SDK})"
