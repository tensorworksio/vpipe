//! Helpers shared by the end-to-end tests of the CLI binaries.

/// A unique `/vpipe_test_*` arena name, removed from /dev/shm when dropped, even if
/// the test panics
pub struct ShmGuard(pub String);

impl ShmGuard {
    pub fn new(test: &str) -> Self {
        Self(format!("/vpipe_test_{}_{}", test, std::process::id()))
    }

    pub fn path(&self) -> std::path::PathBuf {
        format!("/dev/shm/{}", self.0.trim_start_matches('/')).into()
    }
}

impl Drop for ShmGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.path());
    }
}
