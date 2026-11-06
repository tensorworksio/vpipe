"""A plugin's command line: its own options, --on-error and --help."""

import argparse

import pytest

from vpipe import VPipePlugin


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
