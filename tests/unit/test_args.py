"""vpipe.args: the argparse types of plugin options."""

import argparse
from collections.abc import Callable
from typing import Any

import pytest

from vpipe.args import attribute_name, fraction, name_list, per_channel, positive_int


def test_positive_int() -> None:
    assert positive_int("1") == 1
    assert positive_int("16") == 16
    for text in ("0", "-3"):
        with pytest.raises(argparse.ArgumentTypeError, match="not a positive integer"):
            positive_int(text)


def test_fraction_includes_both_ends() -> None:
    assert [fraction(t) for t in ("0", "0.25", "1")] == [0.0, 0.25, 1.0]
    for text in ("-0.1", "1.5"):
        with pytest.raises(argparse.ArgumentTypeError, match="not between 0 and 1"):
            fraction(text)


def test_name_list_drops_blanks_and_empty_names() -> None:
    assert name_list("car") == ["car"]
    assert name_list(" car, truck,,bus ,") == ["car", "truck", "bus"]
    # Names may hold spaces, as COCO's do
    assert name_list("traffic light,stop sign") == ["traffic light", "stop sign"]
    assert name_list("") == []


def test_per_channel_takes_three_values_or_one() -> None:
    assert per_channel("123.675,116.28,103.53") == (123.675, 116.28, 103.53)
    assert per_channel("255") == (255.0, 255.0, 255.0)
    for text in ("1,2", "1,2,3,4", "a,b,c", ""):
        with pytest.raises(argparse.ArgumentTypeError, match="not R,G,B or one number"):
            per_channel(text)


def test_attribute_name_is_not_empty() -> None:
    assert attribute_name("kind") == "kind"
    with pytest.raises(argparse.ArgumentTypeError, match="the attribute name is empty"):
        attribute_name("")


@pytest.mark.parametrize(
    ("kind", "value", "error"),
    [
        (positive_int, "0", "argument --x: 0 is not a positive integer"),
        (fraction, "2", "argument --x: 2 is not between 0 and 1"),
        (per_channel, "1,2", "argument --x: '1,2' is not R,G,B or one number"),
        # A value that isn't a number at all: argparse names the type
        (positive_int, "two", "argument --x: invalid positive_int value: 'two'"),
    ],
)
def test_a_refused_value_is_a_usage_error(
    kind: Callable[[str], Any],
    value: str,
    error: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = argparse.ArgumentParser(prog="vpipe-test")
    parser.add_argument("--x", type=kind)
    with pytest.raises(SystemExit) as exit_info:
        parser.parse_args(["--x", value])

    assert exit_info.value.code == 2
    assert error in capsys.readouterr().err
