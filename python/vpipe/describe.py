"""`--describe`: what a plugin is and every option it takes, as one JSON object, for
the programs that drive vpipe (see interface/README.md, the contract this module follows).

The object is read from the argparse parser that parses the plugin's command line,
so it follows the options of `add_arguments` by itself. `VPipePlugin` adds the
option to every plugin: nothing here is for a plugin to call.
"""

import argparse
import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import orjson

from . import args as arg_types
from .models import class_names, model_arg, onnx_metadata

# The version of the machine interface: bumped only by a breaking change
INTERFACE = 1

# The options that are no part of a description
_HIDDEN = {"--help", "--version", "--describe"}

# What an argparse `type` is called in the interface, with the bounds it checks. Any
# other function is a "string", with the function's name as its `type_name`
_TYPES: list[tuple[Callable[..., object] | None, dict[str, Any]]] = [
    (None, {"type": "string"}),
    (str, {"type": "string"}),
    (int, {"type": "int"}),
    (float, {"type": "float"}),
    (Path, {"type": "path"}),
    (arg_types.positive_int, {"type": "positive_int", "min": 1}),
    (arg_types.fraction, {"type": "fraction", "min": 0, "max": 1}),
    (arg_types.name_list, {"type": "name_list"}),
    (arg_types.per_channel, {"type": "per_channel"}),
    (arg_types.attribute_name, {"type": "attribute_name"}),
    (model_arg, {"type": "model"}),
]

# The actions of an option that may be given several times, its values adding up
_REPEATABLE = (
    argparse._AppendAction,
    argparse._AppendConstAction,
    argparse._ExtendAction,
    argparse._CountAction,
)


def describe(parser: argparse.ArgumentParser, about: dict[str, Any], doc: str | None) -> dict[str, Any]:
    """The description of the plugin that `parser` is the command line of: its name,
    then `about` (its versions, its `kind` and what it `reads`), its docstring `doc`
    as a summary and a description, and its options."""
    summary, description = _summary(doc)
    # In the order of --help: group after group
    arguments = [
        action
        for group in parser._action_groups
        for action in group._group_actions
        if action.help is not argparse.SUPPRESS and not _HIDDEN.intersection(action.option_strings)
    ]
    return {
        "interface": INTERFACE,
        "name": parser.prog,
        **about,
        "summary": summary,
        "description": description,
        "options": [_argument(parser, action) for action in arguments if action.option_strings],
        "groups": [
            {
                "id": "|".join(_name(action) for action in group._group_actions),
                "options": [_name(action) for action in group._group_actions],
                "required": group.required,
                "multiple": False,
            }
            for group in parser._mutually_exclusive_groups
        ],
        "positionals": [_argument(parser, action) for action in arguments if not action.option_strings],
        # argparse has no place for what follows `--`
        "trailing": None,
    }


def describe_model(onnx: str, labels: str | None) -> dict[str, Any]:
    """What a program reads in a model: its file, and its class names in the order of
    their numbers, those of the `labels` file when there is one. Only the metadata
    of the model is read. Raises an exception for a file that can't be read."""
    # class_names takes a file it can't read for a model without names
    onnx_metadata(onnx)
    names = class_names(onnx, labels)
    # A class without a name is known by its number
    classes = [names.get(number, str(number)) for number in range(max(names, default=-1) + 1)]
    return {"onnx": onnx, "classes": classes}


def _summary(doc: str | None) -> tuple[str, str | None]:
    """The first paragraph of a docstring, and the rest of it, if any: each paragraph
    on one line, since the width they were written for isn't the reader's."""
    paragraphs = [" ".join(paragraph.split()) for paragraph in inspect.cleandoc(doc or "").split("\n\n")]
    paragraphs = [paragraph for paragraph in paragraphs if paragraph]
    return (paragraphs[0] if paragraphs else ""), "\n\n".join(paragraphs[1:]) or None


def _name(action: argparse.Action) -> str:
    """The identifier of an argument: its first long flag without the dashes, or
    its name in the parsed options when it has none."""
    for flag in action.option_strings:
        if flag.startswith("--"):
            return flag[2:]
    return action.dest


def _metavar(action: argparse.Action) -> str:
    """The name of the value, as --help shows it."""
    if isinstance(action.metavar, tuple):
        return " ".join(action.metavar)
    if action.metavar is not None:
        return action.metavar
    if action.choices is not None:
        return "{" + ",".join(map(str, action.choices)) + "}"
    return action.dest.upper() if action.option_strings else action.dest


def _help(parser: argparse.ArgumentParser, action: argparse.Action) -> str:
    """The help text, with its `%(default)s` and the like filled in as --help does."""
    if not action.help:
        return ""
    if "%" not in action.help:
        return action.help
    values: dict[str, Any] = {**vars(action), "prog": parser.prog}
    for key, value in list(values.items()):
        if value is argparse.SUPPRESS:
            del values[key]
        elif hasattr(value, "__name__"):
            values[key] = value.__name__
    if values.get("choices") is not None:
        values["choices"] = ", ".join(map(str, values["choices"]))
    return action.help % values


def _argument(parser: argparse.ArgumentParser, action: argparse.Action) -> dict[str, Any]:
    """An option, or a positional argument (without `flags`), with its keys in the
    order of interface/README.md."""
    described: dict[str, Any] = {"name": _name(action)}
    if action.option_strings:
        described["flags"] = list(action.option_strings)

    takes_value = action.nargs != 0
    known = next((known for kind, known in _TYPES if kind is action.type), None)
    bounds: dict[str, Any] = {}
    if not takes_value:
        described["type"] = "flag"
    elif action.choices is not None:
        described["type"] = "choice"
    elif known is not None:
        bounds = {key: value for key, value in known.items() if key != "type"}
        described["type"] = known["type"]
    else:
        described["type"] = "string"
        described["type_name"] = getattr(action.type, "__name__", type(action.type).__name__)

    if takes_value:
        described["metavar"] = _metavar(action)
        if action.default is not None and action.default is not argparse.SUPPRESS:
            # As JSON: a tuple is a list, and a value of another kind its text
            default = orjson.loads(orjson.dumps(action.default, default=str))
            # A list or a mapping with nothing in it is no value
            if default not in ([], {}):
                described["default"] = default
    if action.choices is not None:
        described["choices"] = orjson.loads(orjson.dumps(list(action.choices), default=str))
    described.update(bounds)
    described["required"] = action.required
    described["repeatable"] = isinstance(action, _REPEATABLE) or (
        not action.option_strings and action.nargs in ("*", "+")
    )
    described["help"] = _help(parser, action)
    return described
