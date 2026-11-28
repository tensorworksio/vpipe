"""argparse types for the options of plugins, so that every plugin reads and checks
its options the same way, with the same error messages.

Give one as the `type` of an option in `add_arguments`:

    parser.add_argument("--batch", type=positive_int, default=4)
    parser.add_argument("--on", type=name_list, help="comma-separated classes")

A value it refuses is a usage error: argparse prints the option, the message and
the usage, and exits with status 2. A model is `type=vpipe.model_arg`.

Options that are wrong together (one that needs another) are checked in
`from_args`, which raises `UsageError`: the SDK reports it the same way.
"""

import argparse


class UsageError(Exception):
    """Options that don't go together, raised by a plugin's `from_args` (or its
    `__init__`, while the SDK builds it from the command line): the SDK prints the
    message and the usage, and exits with status 2, as argparse does for a bad
    value."""


def positive_int(text: str) -> int:
    """An integer of at least 1: a batch size, a number of frames, ..."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def fraction(text: str) -> float:
    """A number between 0 and 1, both included: a score, an overlap, ..."""
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")
    return value


def name_list(text: str) -> list[str]:
    """Comma-separated names, such as classes: `car, truck,,bus` gives
    `["car", "truck", "bus"]`. The blanks around each name, and empty names, are
    dropped."""
    return [name.strip() for name in text.split(",") if name.strip()]


def per_channel(text: str) -> tuple[float, float, float]:
    """`R,G,B`, or one number for the three channels: a mean or a standard
    deviation of the pixels."""
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        values = []
    if len(values) == 1:
        values *= 3
    if len(values) != 3:
        raise argparse.ArgumentTypeError(f"{text!r} is not R,G,B or one number")
    return values[0], values[1], values[2]


def attribute_name(text: str) -> str:
    """The name of a detection's attribute: any text but an empty one."""
    if not text:
        raise argparse.ArgumentTypeError("the attribute name is empty")
    return text
