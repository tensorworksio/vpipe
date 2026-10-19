//! Helpers shared by the end-to-end tests of the CLI binaries.

/// A unique `/vpipe_test_*` arena name, whose file is removed when dropped, even if
/// the test panics
pub struct ShmGuard(pub String);

impl ShmGuard {
    pub fn new(test: &str) -> Self {
        Self(format!("/vpipe_test_{}_{}", test, std::process::id()))
    }

    pub fn path(&self) -> std::path::PathBuf {
        libvpipe_shm::shm_path(&self.0)
    }
}

impl Drop for ShmGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.path());
    }
}
