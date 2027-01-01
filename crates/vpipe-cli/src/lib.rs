//! Code shared by the `vpipe-*` binaries of `src/bin/`.

pub mod describe;
pub mod draw;
pub mod pipe;
pub mod protocol;

use std::sync::OnceLock;

/// What `--version` prints after the binary's name: the release, then the protocol
/// (`vpipe_version`) and the arena layout it speaks. Stages can share a pipeline
/// when both match, whatever their release
pub fn long_version() -> &'static str {
    static VERSION: OnceLock<String> = OnceLock::new();
    VERSION.get_or_init(|| {
        format!(
            "{} (protocol {}, layout {})",
            env!("CARGO_PKG_VERSION"),
            libvpipe_shm::VPIPE_VERSION,
            libvpipe_shm::LAYOUT_VERSION
        )
    })
}
