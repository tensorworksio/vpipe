//! `--version` of every binary: the release, and the protocol and layout it speaks.

use std::process::Command;

const BINARIES: [(&str, &str); 7] = [
    ("vpipe-probe", env!("CARGO_BIN_EXE_vpipe-probe")),
    ("vpipe-sink", env!("CARGO_BIN_EXE_vpipe-sink")),
    ("vpipe-source", env!("CARGO_BIN_EXE_vpipe-source")),
    ("vpipe-tap", env!("CARGO_BIN_EXE_vpipe-tap")),
    ("vpipe-tee", env!("CARGO_BIN_EXE_vpipe-tee")),
    ("vpipe-top", env!("CARGO_BIN_EXE_vpipe-top")),
    ("vpipe-view", env!("CARGO_BIN_EXE_vpipe-view")),
];

#[test]
fn every_binary_prints_its_release_protocol_and_layout() {
    for (name, path) in BINARIES {
        let output = Command::new(path).arg("--version").output().unwrap();
        assert!(output.status.success(), "{name}");
        assert_eq!(
            String::from_utf8(output.stdout).unwrap(),
            format!(
                "{name} {} (protocol {}, layout {})\n",
                env!("CARGO_PKG_VERSION"),
                libvpipe_shm::VPIPE_VERSION,
                libvpipe_shm::LAYOUT_VERSION
            )
        );
    }
}

#[test]
fn vpipe_sink_refuses_an_unknown_option() {
    // It ignored its arguments before it had --version and --help
    let output = Command::new(env!("CARGO_BIN_EXE_vpipe-sink"))
        .arg("--frobnicate")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
}
