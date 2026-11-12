//! Helpers shared by the end-to-end tests of the CLI binaries.

use std::io::Read;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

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

/// Waits for `child` to exit, for at most `timeout`: a stage that hangs fails its test,
/// killed, instead of blocking it
// Each test binary compiles this module, and some don't call every helper
#[allow(dead_code)]
pub fn wait_at_most(child: &mut Child, timeout: Duration) -> ExitStatus {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("still running after {timeout:?}");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Runs `binary` as a stage whose next stage exits while no line comes: its stdin
/// stays open without a line, and its stdout is closed at once. Returns its exit
/// status and stderr, within 10 seconds.
#[allow(dead_code)] // see wait_at_most
pub fn run_with_closed_stdout(binary: &str) -> (ExitStatus, String) {
    let mut child = Command::new(binary)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("failed to start {binary}: {e}"));
    let _stdin = child.stdin.take();
    drop(child.stdout.take());
    // A child that another test spawns can hold a copy of the pipe until its exec: the
    // stage then finds out a little later
    let status = wait_at_most(&mut child, Duration::from_secs(10));
    let mut stderr = String::new();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .unwrap();
    (status, stderr)
}
