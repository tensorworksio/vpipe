//! `--describe` of every binary: the JSON object of INTERFACE.md, which the golden
//! files of `tests/fixtures/interface/describe/` keep, for the programs that read it.

use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::{Command, Output};

const BINARIES: [(&str, &str); 7] = [
    ("vpipe-probe", env!("CARGO_BIN_EXE_vpipe-probe")),
    ("vpipe-sink", env!("CARGO_BIN_EXE_vpipe-sink")),
    ("vpipe-source", env!("CARGO_BIN_EXE_vpipe-source")),
    ("vpipe-tap", env!("CARGO_BIN_EXE_vpipe-tap")),
    ("vpipe-tee", env!("CARGO_BIN_EXE_vpipe-tee")),
    ("vpipe-top", env!("CARGO_BIN_EXE_vpipe-top")),
    ("vpipe-view", env!("CARGO_BIN_EXE_vpipe-view")),
];

fn path_of(name: &str) -> &'static str {
    let (_, path) = BINARIES.iter().find(|(binary, _)| *binary == name).unwrap();
    path
}

/// Runs a binary with no input: `output` gives it an empty stdin
fn run(name: &str, args: &[&str]) -> Output {
    Command::new(path_of(name)).args(args).output().unwrap()
}

/// What `name --describe` prints: one JSON object on one line, and nothing else
fn described(name: &str) -> Value {
    let output = run(name, &["--describe"]);
    assert_eq!(output.status.code(), Some(0), "{name}");
    assert!(output.stderr.is_empty(), "{name}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let line = stdout.strip_suffix('\n').expect("a newline at the end");
    assert!(!line.contains('\n'), "{name}: more than one line");
    let description: Value = serde_json::from_str(line).unwrap();
    assert!(description.is_object(), "{name}");
    description
}

fn names(arguments: &Value) -> Vec<String> {
    let arguments = arguments.as_array().unwrap();
    let name = |argument: &Value| argument["name"].as_str().unwrap().to_string();
    arguments.iter().map(name).collect()
}

fn option<'a>(description: &'a Value, name: &str) -> &'a Value {
    let options = description["options"].as_array().unwrap();
    let found = options.iter().find(|option| option["name"] == name);
    found.unwrap_or_else(|| panic!("no option {name}"))
}

/// The long flags of `--help`, in its order. clap starts the line of an option with
/// its short flag after 2 spaces, or its long one after 6; its help text is further in
fn help_flags(name: &str) -> Vec<String> {
    let output = run(name, &["--help"]);
    assert!(output.status.success(), "{name}");
    let help = String::from_utf8(output.stdout).unwrap();
    help.lines()
        .filter(|line| line.starts_with("  -") || line.starts_with("      --"))
        .filter_map(|line| line.split_whitespace().find(|word| word.starts_with("--")))
        .map(|flag| flag.trim_start_matches("--").to_string())
        .collect()
}

/// Checks the description of `name` against its golden file. The file is rewritten by
/// `uv run invoke golden`, which a change of options calls for: its diff is the change
/// that the programs driving vpipe will see.
fn check_golden(name: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/interface/describe")
        .join(format!("{name}.json"));
    let golden = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}: run `uv run invoke golden`", path.display()));
    let golden: Value = serde_json::from_str(&golden).unwrap();
    assert_eq!(
        described(name),
        golden,
        "{name} --describe no longer prints {}: if its options changed on purpose, \
         run `uv run invoke golden` and review the diff",
        path.display()
    );
}

#[test]
fn vpipe_probe_prints_its_golden_file() {
    check_golden("vpipe-probe");
}

#[test]
fn vpipe_sink_prints_its_golden_file() {
    check_golden("vpipe-sink");
}

#[test]
fn vpipe_source_prints_its_golden_file() {
    check_golden("vpipe-source");
}

#[test]
fn vpipe_tap_prints_its_golden_file() {
    check_golden("vpipe-tap");
}

#[test]
fn vpipe_tee_prints_its_golden_file() {
    check_golden("vpipe-tee");
}

#[test]
fn vpipe_top_prints_its_golden_file() {
    check_golden("vpipe-top");
}

#[test]
fn vpipe_view_prints_its_golden_file() {
    check_golden("vpipe-view");
}

#[test]
fn every_binary_tells_what_it_is() {
    let roles = [
        ("vpipe-probe", "stage", "meta"),
        ("vpipe-sink", "sink", "meta"),
        ("vpipe-source", "source", "none"),
        ("vpipe-tee", "stage", "meta"),
        ("vpipe-top", "tool", "none"),
        ("vpipe-view", "stage", "frames"),
    ];
    for (name, kind, reads) in roles {
        let description = described(name);
        assert_eq!(description["interface"], 1, "{name}");
        assert_eq!(description["name"], name);
        assert_eq!(description["version"], env!("CARGO_PKG_VERSION"), "{name}");
        assert_eq!(
            description["protocol"],
            libvpipe_shm::VPIPE_VERSION,
            "{name}"
        );
        assert_eq!(
            description["layout"],
            libvpipe_shm::LAYOUT_VERSION,
            "{name}"
        );
        assert_eq!(description["kind"], kind, "{name}");
        assert_eq!(description["reads"], reads, "{name}");
        assert!(
            !description["summary"].as_str().unwrap().is_empty(),
            "{name}"
        );
    }
}

#[test]
fn every_option_of_help_is_described_in_its_order() {
    for (name, _) in BINARIES {
        let mut expected = names(&described(name)["options"]);
        // --help lists them too, after the tool's own options
        expected.extend(["describe", "help", "version"].map(String::from));
        assert_eq!(help_flags(name), expected, "{name}");
    }
}

#[test]
fn describe_goes_with_other_options_and_still_checks_them() {
    let with_others = run("vpipe-probe", &["--name", "det", "--describe"]);
    assert_eq!(with_others.status.code(), Some(0));
    assert_eq!(
        with_others.stdout,
        run("vpipe-probe", &["--describe"]).stdout
    );

    let refused = [
        ("vpipe-probe", ["--describe", "--interval", "0"]),
        ("vpipe-probe", ["--describe", "--frobnicate", ""]),
        ("vpipe-source", ["--describe", "--width", "64"]),
    ];
    for (name, args) in refused {
        let output = run(name, &args);
        assert_eq!(output.status.code(), Some(2), "{name} {args:?}");
        assert!(output.stdout.is_empty(), "{name} {args:?}");
    }
}

#[test]
fn vpipe_source_describes_its_inputs_and_what_its_options_need() {
    let description = described("vpipe-source");
    assert_eq!(
        description["groups"],
        json!([{
            "id": "input",
            "options": ["video", "rtsp", "device", "lavfi"],
            "required": true,
            "multiple": false,
        }])
    );
    // No input is required alone: the group is
    assert_eq!(option(&description, "video")["required"], false);
    assert_eq!(option(&description, "video")["type"], "path");
    assert_eq!(option(&description, "width")["requires"], json!(["height"]));
    assert_eq!(option(&description, "height")["requires"], json!(["width"]));
    assert_eq!(
        option(&description, "loop")["conflicts"],
        json!(["rtsp", "device", "lavfi"])
    );
    assert_eq!(
        option(&description, "rtsp")["conflicts"],
        json!(["loop", "realtime"])
    );
    let pool_size = option(&description, "pool-size");
    assert_eq!(pool_size["type"], "int");
    assert_eq!(pool_size["default"], 16);
    assert_eq!(pool_size["min"], 1);
    let leaky = option(&description, "leaky");
    assert_eq!(leaky["type"], "choice");
    assert_eq!(leaky["choices"], json!(["no", "upstream", "downstream"]));
    assert_eq!(leaky.get("default"), None);
}

#[test]
fn vpipe_source_describes_itself_without_an_arena() {
    // An arena directory of its own: --describe must leave it empty
    let dir = std::env::temp_dir().join(format!("vpipe_test_describe_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let output = Command::new(path_of("vpipe-source"))
        .args(["--describe", "--lavfi", "testsrc2=size=64x48:rate=25"])
        .env("VPIPE_SHM_DIR", &dir)
        .output()
        .unwrap();
    let left = std::fs::read_dir(&dir).unwrap().count();
    std::fs::remove_dir_all(&dir).unwrap();

    assert_eq!(output.status.code(), Some(0));
    assert_eq!(left, 0);
}

#[test]
fn vpipe_tee_describes_its_files_and_vpipe_view_what_follows_the_dashes() {
    let tee = described("vpipe-tee");
    assert_eq!(names(&tee["positionals"]), ["files"]);
    let files = &tee["positionals"][0];
    assert_eq!(files["metavar"], "FILE");
    assert_eq!(files["type"], "path");
    assert_eq!(files["required"], true);
    assert_eq!(files["repeatable"], true);
    assert_eq!(files.get("flags"), None);
    assert_eq!(tee["trailing"], Value::Null);

    let view = described("vpipe-view");
    assert_eq!(view["positionals"], json!([]));
    assert_eq!(view["trailing"]["metavar"], "FFMPEG_OPTIONS");
    assert!(view["trailing"]["help"]
        .as_str()
        .unwrap()
        .starts_with("Options of ffmpeg's output"));
    let draw = option(&view, "draw");
    assert_eq!(draw["repeatable"], true);
    assert_eq!(draw["type"], "string");
    assert_eq!(draw["type_name"], "Shape");
    assert_eq!(option(&view, "fps")["requires"], json!(["out"]));
}

#[test]
fn the_intervals_are_numbers_of_seconds() {
    let probe = described("vpipe-probe");
    assert_eq!(
        *option(&probe, "interval"),
        json!({
            "name": "interval", "flags": ["--interval"], "type": "float",
            "metavar": "INTERVAL", "default": 1.0, "required": false,
            "repeatable": false, "help": "Seconds between two reports",
        })
    );
    // vpipe-probe takes any interval over 0, which no bound says: vpipe-top's has one
    assert_eq!(option(&described("vpipe-top"), "interval")["min"], 0.1);
}
