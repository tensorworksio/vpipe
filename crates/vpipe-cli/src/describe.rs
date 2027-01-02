//! `--describe`: what a tool is and every option it takes, as one JSON object, for the
//! programs that drive vpipe (see `interface/README.md`, the contract this module implements).
//!
//! The description is read from clap's `Command`, the one that parses the command
//! line, so it can't drift from the real options. clap keeps two things to itself:
//! what an option requires, which is found by asking its parser (`requires`), and the
//! bounds of a number, which each tool declares (`Bound`) and which are checked
//! against its parser every time the tool is described.

use crate::draw::Shape;
use clap::builder::StringValueParser;
use clap::error::{ContextKind, ContextValue, ErrorKind};
use clap::{Arg, ArgAction, Command, Parser};
use serde::Serialize;
use serde_json::Value;
use std::any::TypeId;
use std::ffi::OsString;
use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

/// The version of the machine interface: bumped only by a breaking change
pub const INTERFACE: u32 = 1;

/// The id of `--describe`, and its name
const DESCRIBE: &str = "describe";

/// Where a tool goes in a pipeline: its `kind`, and what it `reads`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Writes lines and reads none
    Source,
    /// Reads lines and writes them, and reads only their JSON
    MetaStage,
    /// Reads lines and writes them, and reads their pixels: it goes before the sink
    FrameStage,
    /// Ends a branch
    Sink,
    /// Not part of a pipe
    Tool,
}

impl Role {
    fn kind(self) -> &'static str {
        match self {
            Role::Source => "source",
            Role::MetaStage | Role::FrameStage => "stage",
            Role::Sink => "sink",
            Role::Tool => "tool",
        }
    }

    fn reads(self) -> &'static str {
        match self {
            Role::Source | Role::Tool => "none",
            Role::MetaStage | Role::Sink => "meta",
            Role::FrameStage => "frames",
        }
    }
}

/// A bound, included, that a tool checks on the number of an option, given by the
/// option's name (`pool-size`). clap doesn't tell the bounds of its parsers, and
/// can't know those of a function: `describe` checks each one against the parser,
/// and panics on a bound that isn't the one the tool checks.
#[derive(Clone, Copy, Debug)]
pub enum Bound {
    Min(&'static str, f64),
    Max(&'static str, f64),
}

/// What `--describe` prints: the object of `interface/README.md`
#[derive(Serialize, Debug)]
pub struct Description {
    interface: u32,
    name: String,
    version: &'static str,
    protocol: &'static str,
    layout: u32,
    kind: &'static str,
    reads: &'static str,
    summary: String,
    description: Option<String>,
    options: Vec<Argument>,
    groups: Vec<Group>,
    positionals: Vec<Argument>,
    trailing: Option<Trailing>,
}

/// An option, or a positional argument (without `flags`)
#[derive(Serialize, Debug)]
struct Argument {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    flags: Option<Vec<String>>,
    #[serde(rename = "type")]
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    type_name: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metavar: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    default: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    choices: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    min: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max: Option<Value>,
    required: bool,
    repeatable: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    requires: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    conflicts: Vec<String>,
    help: String,
}

/// Options that go together
#[derive(Serialize, Debug)]
struct Group {
    id: String,
    options: Vec<String>,
    required: bool,
    multiple: bool,
}

/// What follows `--`
#[derive(Serialize, Debug)]
struct Trailing {
    metavar: String,
    help: String,
}

/// Parses the command line like `A::parse()`, with one more option, `--describe`,
/// which prints the description of the tool on stdout and exits with status 0. It
/// works without the arguments that the tool requires.
pub fn parse<A: Parser>(role: Role, bounds: &[Bound]) -> A {
    let command = with_describe(A::command());
    let args: Vec<OsString> = std::env::args_os().collect();
    // Without what the tool requires, --describe is all it needs. Anything else,
    // --help and the errors included, is left to the real command below
    let described = relaxed(&command)
        .try_get_matches_from(&args)
        .is_ok_and(|matches| matches.get_flag(DESCRIBE));
    if described {
        let line = serde_json::to_string(&describe(&command, role, bounds))
            .expect("a description is plain JSON");
        let mut stdout = std::io::stdout().lock();
        let written = writeln!(stdout, "{line}").and_then(|()| stdout.flush());
        std::process::exit(if written.is_ok() { 0 } else { 1 });
    }
    let matches = command.get_matches_from(args);
    A::from_arg_matches(&matches).unwrap_or_else(|error| error.exit())
}

/// `command`, with `--describe` after its own options
fn with_describe(command: Command) -> Command {
    command.arg(
        Arg::new(DESCRIBE)
            .long(DESCRIBE)
            .action(ArgAction::SetTrue)
            .help("Print what this tool is and the options it takes, as JSON, and exit"),
    )
}

/// `command` with nothing required: no argument, and no group
fn relaxed(command: &Command) -> Command {
    let groups: Vec<String> = command
        .get_groups()
        .map(|group| group.get_id().to_string())
        .collect();
    let command = command.clone().mut_args(|arg| arg.required(false));
    groups.iter().fold(command, |command, id| {
        command.mut_group(id, |group| group.required(false))
    })
}

/// The description of `command`, which holds `--describe` (see `with_describe`)
pub fn describe(command: &Command, role: Role, bounds: &[Bound]) -> Description {
    let mut command = command.clone();
    // Adds --help and --version, and numbers the arguments in the order of --help
    command.build();
    let relaxed = relaxed(&command);

    let mut arguments: Vec<&Arg> = command
        .get_arguments()
        .filter(|arg| !["help", "version", DESCRIBE].contains(&arg.get_id().as_str()))
        .collect();
    arguments.sort_by_key(|arg| arg.get_display_order());
    let options: Vec<&Arg> = arguments
        .iter()
        .copied()
        .filter(|arg| !arg.is_positional())
        .collect();
    let names: Vec<String> = options.iter().map(|arg| name(arg)).collect();

    // A conflict holds both ways, whichever option declares it
    let declared: Vec<Vec<String>> = options
        .iter()
        .map(|arg| {
            let conflicts = command.get_arg_conflicts_with(arg);
            conflicts.into_iter().map(name).collect()
        })
        .collect();
    let conflicts = |index: usize| -> Vec<String> {
        let mut conflicts = declared[index].clone();
        for (other, theirs) in declared.iter().enumerate() {
            if theirs.contains(&names[index]) && !conflicts.contains(&names[other]) {
                conflicts.push(names[other].clone());
            }
        }
        conflicts
    };

    for bound in bounds {
        let (Bound::Min(option, _) | Bound::Max(option, _)) = bound;
        assert!(
            names.iter().any(|name| name == option),
            "{}: a bound is declared for --{option}, which isn't an option",
            command.get_name()
        );
    }

    let described: Vec<Argument> = options
        .iter()
        .enumerate()
        .map(|(index, arg)| {
            let mut argument = argument(arg);
            argument.flags = Some(flags(arg));
            argument.requires = requires(&relaxed, arg, &names);
            argument.conflicts = conflicts(index);
            for bound in bounds {
                apply_bound(&relaxed, arg, &mut argument, bound);
            }
            argument
        })
        .collect();

    let groups = command
        .get_groups()
        .filter_map(|group| {
            // `is_multiple` takes a `&mut`, for no reason
            let multiple = group.clone().is_multiple();
            // The group that clap derives for every struct of arguments says nothing
            (group.is_required_set() || !multiple).then(|| Group {
                id: group.get_id().to_string(),
                options: arguments
                    .iter()
                    .filter(|arg| group.get_args().any(|id| id == arg.get_id()))
                    .map(|arg| name(arg))
                    .collect(),
                required: group.is_required_set(),
                multiple,
            })
        })
        .collect();

    Description {
        interface: INTERFACE,
        name: command.get_name().to_string(),
        version: env!("CARGO_PKG_VERSION"),
        protocol: libvpipe_shm::VPIPE_VERSION,
        layout: libvpipe_shm::LAYOUT_VERSION,
        kind: role.kind(),
        reads: role.reads(),
        summary: command
            .get_about()
            .map(ToString::to_string)
            .unwrap_or_default(),
        description: command.get_long_about().map(ToString::to_string),
        options: described,
        groups,
        positionals: arguments
            .iter()
            .filter(|arg| arg.is_positional() && !arg.is_last_set())
            .map(|arg| argument(arg))
            .collect(),
        trailing: arguments
            .iter()
            .find(|arg| arg.is_last_set())
            .map(|arg| Trailing {
                metavar: metavar(arg),
                help: help(arg),
            }),
    }
}

/// The identifier of an argument: its long flag, or its id when it has none
fn name(arg: &Arg) -> String {
    arg.get_long()
        .map_or_else(|| arg.get_id().to_string(), str::to_string)
}

/// How an option is typed: its short flag, then its long ones
fn flags(arg: &Arg) -> Vec<String> {
    let short = arg.get_short_and_visible_aliases().unwrap_or_default();
    let long = arg.get_long_and_visible_aliases().unwrap_or_default();
    short
        .iter()
        .map(|flag| format!("-{flag}"))
        .chain(long.iter().map(|flag| format!("--{flag}")))
        .collect()
}

/// The name of the value in `--help`
fn metavar(arg: &Arg) -> String {
    match arg.get_value_names() {
        Some(names) => names
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" "),
        None => arg.get_id().as_str().to_uppercase(),
    }
}

/// The help text: the long one when there are two
fn help(arg: &Arg) -> String {
    arg.get_long_help()
        .or(arg.get_help())
        .map(ToString::to_string)
        .unwrap_or_default()
}

/// The type of the values of `arg`, and the name of its own type when it has one
fn value_type(arg: &Arg) -> (&'static str, Option<&'static str>) {
    if !arg.get_action().takes_values() {
        return ("flag", None);
    }
    if !arg.get_possible_values().is_empty() {
        return ("choice", None);
    }
    let parsed = arg.get_value_parser().type_id();
    let is = |types: &[TypeId]| types.iter().any(|id| parsed == *id);
    if is(&[
        TypeId::of::<u8>(),
        TypeId::of::<u16>(),
        TypeId::of::<u32>(),
        TypeId::of::<u64>(),
        TypeId::of::<usize>(),
        TypeId::of::<i8>(),
        TypeId::of::<i16>(),
        TypeId::of::<i32>(),
        TypeId::of::<i64>(),
        TypeId::of::<isize>(),
    ]) {
        ("int", None)
    // A duration is typed as a number of seconds, in every tool
    } else if is(&[
        TypeId::of::<f32>(),
        TypeId::of::<f64>(),
        TypeId::of::<Duration>(),
    ]) {
        ("float", None)
    } else if is(&[TypeId::of::<PathBuf>()]) {
        ("path", None)
    } else if is(&[TypeId::of::<Shape>()]) {
        ("string", Some("Shape"))
    } else {
        ("string", None)
    }
}

/// A value of the command line as JSON: a number for a number
fn typed(kind: &str, text: &str) -> Value {
    let number = match kind {
        "int" => text.parse::<i64>().ok().map(Value::from),
        "float" => text.parse::<f64>().ok().map(Value::from),
        _ => None,
    };
    number.unwrap_or_else(|| Value::from(text))
}

/// What clap tells about an argument: everything but `flags`, `requires`,
/// `conflicts` and the bounds
fn argument(arg: &Arg) -> Argument {
    let (kind, type_name) = value_type(arg);
    let takes_values = kind != "flag";
    let mut defaults: Vec<Value> = arg
        .get_default_values()
        .iter()
        .map(|value| typed(kind, &value.to_string_lossy()))
        .collect();
    let default = match defaults.len() {
        // clap gives every flag a default of its own, false
        _ if !takes_values => None,
        0 => None,
        1 => defaults.pop(),
        _ => Some(Value::from(defaults)),
    };
    Argument {
        name: name(arg),
        flags: None,
        kind,
        type_name,
        metavar: takes_values.then(|| metavar(arg)),
        default,
        choices: (kind == "choice").then(|| {
            arg.get_possible_values()
                .iter()
                .map(|value| value.get_name().to_string())
                .collect()
        }),
        min: None,
        max: None,
        required: arg.is_required_set(),
        repeatable: matches!(arg.get_action(), ArgAction::Append | ArgAction::Count),
        requires: Vec::new(),
        conflicts: Vec::new(),
        help: help(arg),
    }
}

/// The command line that gives the option `arg`, with `value` when it takes one
fn given(command: &Command, arg: &Arg, value: &str) -> Vec<String> {
    let mut line = vec![command.get_name().to_string()];
    if let Some(long) = arg.get_long() {
        line.push(format!("--{long}"));
    } else if let Some(short) = arg.get_short() {
        line.push(format!("-{short}"));
    }
    if arg.get_action().takes_values() {
        line.push(value.into());
    }
    line
}

/// The options that `arg` needs, by their names. clap has no getter for them, so its
/// parser is asked: `relaxed`, where nothing else is required, is given `arg` alone,
/// and names in its error the arguments that are then missing.
fn requires(relaxed: &Command, arg: &Arg, names: &[String]) -> Vec<String> {
    // Any text is a value: only what is missing may fail
    let any_value = relaxed.clone().mut_args(|arg| {
        if arg.get_action().takes_values() {
            arg.value_parser(StringValueParser::new())
        } else {
            arg
        }
    });
    let Err(error) = any_value.try_get_matches_from(given(relaxed, arg, "0")) else {
        return Vec::new();
    };
    if error.kind() != ErrorKind::MissingRequiredArgument {
        return Vec::new();
    }
    let Some(ContextValue::Strings(missing)) = error.get(ContextKind::InvalidArg) else {
        return Vec::new();
    };
    // Each one is named as in the usage: `--height <HEIGHT>`
    missing
        .iter()
        .filter_map(|usage| usage.strip_prefix("--"))
        .map(|usage| usage.split([' ', '=']).next().unwrap_or(usage))
        .filter(|name| names.iter().any(|known| known == name))
        .map(str::to_string)
        .collect()
}

/// Writes `bound` in `argument` when it is one of `arg`, after checking that the
/// parser of `arg` takes the bound and refuses the number next to it.
fn apply_bound(relaxed: &Command, arg: &Arg, argument: &mut Argument, bound: &Bound) {
    let (option, value, outside) = match *bound {
        Bound::Min(option, min) if argument.kind == "int" => (option, min, min - 1.0),
        Bound::Min(option, min) => (option, min, min.next_down()),
        Bound::Max(option, max) if argument.kind == "int" => (option, max, max + 1.0),
        Bound::Max(option, max) => (option, max, max.next_up()),
    };
    if option != argument.name {
        return;
    }
    let takes = |number: f64| {
        let text = if argument.kind == "int" {
            format!("{number:.0}")
        } else {
            number.to_string()
        };
        relaxed
            .clone()
            .try_get_matches_from(given(relaxed, arg, &text))
            .is_ok()
    };
    assert!(
        takes(value) && !takes(outside),
        "{}: --{option} doesn't check the bound {value} that is declared for it",
        relaxed.get_name()
    );
    let json = typed(argument.kind, &value.to_string());
    match bound {
        Bound::Min(..) => argument.min = Some(json),
        Bound::Max(..) => argument.max = Some(json),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use serde_json::json;

    #[derive(clap::ValueEnum, Clone, Copy, Debug)]
    enum Mode {
        Fast,
        Slow,
    }

    fn at_least_half(text: &str) -> Result<Duration, String> {
        let seconds: f64 = text.parse().map_err(|e| format!("{e}"))?;
        if seconds < 0.5 {
            return Err("must be at least 0.5".into());
        }
        Ok(Duration::from_secs_f64(seconds))
    }

    /// A tool with one option of each kind
    #[derive(Parser, Debug)]
    #[command(name = "vpipe-test", version = "1", about = "Test the description")]
    struct Tool {
        #[command(flatten)]
        input: Input,

        /// Its width (needs --height)
        #[arg(long, requires = "height")]
        width: Option<u32>,

        /// Its height
        #[arg(long)]
        height: Option<u32>,

        /// How many
        #[arg(short = 'n', long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(1..=64))]
        pool_size: u32,

        /// Seconds to wait
        #[arg(long, default_value = "1", value_parser = at_least_half)]
        wait: Duration,

        /// Start over
        #[arg(long = "loop", conflicts_with = "url")]
        loop_input: bool,

        /// How fast
        #[arg(long, value_enum)]
        mode: Option<Mode>,

        /// A shape to draw
        #[arg(long, value_name = "SHAPE")]
        draw: Vec<Shape>,

        /// Where the copies go
        #[arg(required = true, value_name = "FILE")]
        files: Vec<PathBuf>,

        /// What the encoder gets
        #[arg(last = true, requires = "mode", value_name = "ENCODER_OPTIONS")]
        encoder_options: Vec<String>,
    }

    #[derive(clap::Args, Debug)]
    #[group(id = "input", required = true, multiple = false)]
    struct Input {
        /// A file
        #[arg(long)]
        file: Option<PathBuf>,

        /// A URL
        #[arg(long)]
        url: Option<String>,
    }

    const BOUNDS: [Bound; 3] = [
        Bound::Min("pool-size", 1.0),
        Bound::Max("pool-size", 64.0),
        Bound::Min("wait", 0.5),
    ];

    fn described(bounds: &[Bound]) -> Value {
        let command = with_describe(Tool::command());
        serde_json::to_value(describe(&command, Role::FrameStage, bounds)).unwrap()
    }

    fn option<'a>(description: &'a Value, name: &str) -> &'a Value {
        description["options"]
            .as_array()
            .unwrap()
            .iter()
            .find(|option| option["name"] == name)
            .unwrap_or_else(|| panic!("no option {name}"))
    }

    #[test]
    fn a_tool_is_described_with_its_release_and_its_place_in_a_pipe() {
        let description = described(&BOUNDS);
        assert_eq!(description["interface"], 1);
        assert_eq!(description["name"], "vpipe-test");
        assert_eq!(description["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(description["protocol"], libvpipe_shm::VPIPE_VERSION);
        assert_eq!(description["layout"], libvpipe_shm::LAYOUT_VERSION);
        assert_eq!(description["kind"], "stage");
        assert_eq!(description["reads"], "frames");
        assert_eq!(description["summary"], "Test the description");
        assert_eq!(description["description"], Value::Null);
    }

    #[test]
    fn each_role_has_its_kind_and_what_it_reads() {
        let roles = [
            (Role::Source, "source", "none"),
            (Role::MetaStage, "stage", "meta"),
            (Role::FrameStage, "stage", "frames"),
            (Role::Sink, "sink", "meta"),
            (Role::Tool, "tool", "none"),
        ];
        for (role, kind, reads) in roles {
            assert_eq!((role.kind(), role.reads()), (kind, reads));
        }
    }

    #[test]
    fn the_options_come_in_the_order_of_help_without_help_version_and_describe() {
        let description = described(&BOUNDS);
        let names: Vec<&str> = description["options"]
            .as_array()
            .unwrap()
            .iter()
            .map(|option| option["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "file",
                "url",
                "width",
                "height",
                "pool-size",
                "wait",
                "loop",
                "mode",
                "draw"
            ]
        );
    }

    #[test]
    fn an_option_is_described_with_its_type_default_and_bounds() {
        let description = described(&BOUNDS);
        assert_eq!(
            *option(&description, "pool-size"),
            json!({
                "name": "pool-size", "flags": ["-n", "--pool-size"], "type": "int",
                "metavar": "POOL_SIZE", "default": 16, "min": 1, "max": 64,
                "required": false, "repeatable": false, "help": "How many",
            })
        );
        // A duration is a number of seconds
        assert_eq!(
            *option(&description, "wait"),
            json!({
                "name": "wait", "flags": ["--wait"], "type": "float", "metavar": "WAIT",
                "default": 1.0, "min": 0.5, "required": false, "repeatable": false,
                "help": "Seconds to wait",
            })
        );
        assert_eq!(
            *option(&description, "file"),
            json!({
                "name": "file", "flags": ["--file"], "type": "path", "metavar": "FILE",
                "required": false, "repeatable": false, "help": "A file",
            })
        );
        assert_eq!(option(&description, "url")["type"], "string");
    }

    #[test]
    fn a_flag_has_no_value() {
        let description = described(&BOUNDS);
        // Named after its flag, not its field
        assert_eq!(
            *option(&description, "loop"),
            json!({
                "name": "loop", "flags": ["--loop"], "type": "flag", "required": false,
                "repeatable": false, "conflicts": ["url"], "help": "Start over",
            })
        );
    }

    #[test]
    fn a_choice_lists_its_values() {
        let mode = option(&described(&BOUNDS), "mode").clone();
        assert_eq!(mode["type"], "choice");
        assert_eq!(mode["choices"], json!(["fast", "slow"]));
        assert_eq!(mode["metavar"], "MODE");
    }

    #[test]
    fn a_repeatable_option_of_a_type_of_its_own_is_a_string_with_its_name() {
        let draw = option(&described(&BOUNDS), "draw").clone();
        assert_eq!(draw["type"], "string");
        assert_eq!(draw["type_name"], "Shape");
        assert_eq!(draw["metavar"], "SHAPE");
        assert_eq!(draw["repeatable"], true);
        assert_eq!(draw.get("default"), None);
    }

    #[test]
    fn requires_are_found_and_conflicts_hold_both_ways() {
        let description = described(&BOUNDS);
        assert_eq!(option(&description, "width")["requires"], json!(["height"]));
        assert_eq!(option(&description, "height").get("requires"), None);
        assert_eq!(option(&description, "loop")["conflicts"], json!(["url"]));
        assert_eq!(option(&description, "url")["conflicts"], json!(["loop"]));
        assert_eq!(option(&description, "file").get("conflicts"), None);
    }

    #[test]
    fn a_group_tells_which_options_go_together() {
        // The group that clap derives for `Tool` itself isn't one
        assert_eq!(
            described(&BOUNDS)["groups"],
            json!([{"id": "input", "options": ["file", "url"], "required": true, "multiple": false}])
        );
    }

    #[test]
    fn positionals_and_what_follows_the_dashes_are_apart() {
        let description = described(&BOUNDS);
        assert_eq!(
            description["positionals"],
            json!([{
                "name": "files", "type": "path", "metavar": "FILE", "required": true,
                "repeatable": true, "help": "Where the copies go",
            }])
        );
        assert_eq!(
            description["trailing"],
            json!({"metavar": "ENCODER_OPTIONS", "help": "What the encoder gets"})
        );
    }

    #[test]
    #[should_panic(expected = "--pool-size doesn't check the bound 2")]
    fn a_bound_that_the_parser_does_not_check_is_refused() {
        described(&[Bound::Min("pool-size", 2.0)]);
    }

    #[test]
    #[should_panic(expected = "--wait doesn't check the bound 0.25")]
    fn a_bound_under_the_one_of_a_function_is_refused() {
        described(&[Bound::Min("wait", 0.25)]);
    }

    #[test]
    #[should_panic(expected = "a bound is declared for --pool, which isn't an option")]
    fn a_bound_of_an_unknown_option_is_refused() {
        described(&[Bound::Max("pool", 2.0)]);
    }

    #[test]
    fn describe_needs_none_of_the_required_arguments() {
        let command = with_describe(Tool::command());
        let alone = ["vpipe-test", "--describe"];
        assert_eq!(
            command
                .clone()
                .try_get_matches_from(alone)
                .unwrap_err()
                .kind(),
            ErrorKind::MissingRequiredArgument
        );
        let matches = relaxed(&command).try_get_matches_from(alone).unwrap();
        assert!(matches.get_flag(DESCRIBE));
        // What an option needs is still checked
        assert!(relaxed(&command)
            .try_get_matches_from(["vpipe-test", "--describe", "--width", "4"])
            .is_err());
    }
}
