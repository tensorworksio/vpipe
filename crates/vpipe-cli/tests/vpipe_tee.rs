//! End-to-end tests: pipe JSONL into the `vpipe-tee` binary and check what each
//! branch got, and the resulting ref_count.

mod common;

use common::{acquire, write_frame_id, ShmGuard};
use libvpipe_shm::ShmArena;
use serde_json::json;
use std::ffi::CString;
use std::fs::File;
use std::io::Write;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

const SHAPE: [usize; 3] = [64, 64, 3];
const FRAME_BYTES: usize = SHAPE[0] * SHAPE[1] * SHAPE[2];
const NUM_SLOTS: usize = 4;

/// A directory removed when dropped. Its name must not be an arena's: on macOS the
/// arenas live in the temporary directory too.
struct TempDir(PathBuf);

impl TempDir {
    fn new(test: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("vpipe_tee_dir_{}_{}", test, std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn fifo(&self, name: &str) -> PathBuf {
        let path = self.file(name);
        let c_path = CString::new(path.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn frame_line(shm_name: &str, slot_id: usize) -> String {
    let line = json!({
        "vpipe_version": "1.1",
        "frame_id": slot_id,
        "memory": {"shm_name": shm_name, "slot_id": slot_id, "shape": SHAPE},
        "detections": [{"class": "person", "score": 0.9, "bbox": [1, 2, 3, 4]}],
        "custom_field": {"kept": true},
    });
    format!("{line}\n")
}

fn spawn_tee(files: &[&Path]) -> Child {
    Command::new(env!("CARGO_BIN_EXE_vpipe-tee"))
        .args(files)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to start vpipe-tee")
}

fn run_tee(files: &[&Path], input: &str) -> Output {
    let mut child = spawn_tee(files);
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn copies_each_line_to_every_branch_with_a_reference_each() {
    let guard = ShmGuard::new("tee_copies");
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
    let dir = TempDir::new("copies");
    let (a, b) = (dir.file("a.jsonl"), dir.file("b.jsonl"));

    let slots: Vec<usize> = (0..2).map(|_| acquire(&arena)).collect();
    let mut input: String = slots.iter().map(|&s| frame_line(&guard.0, s)).collect();
    // A line without memory holds no slot: it is copied all the same
    input.push_str("{\"event\": \"no frame\"}\n");

    let output = run_tee(&[&a, &b], &input);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    // Every branch gets the lines byte for byte
    assert_eq!(String::from_utf8(output.stdout).unwrap(), input);
    assert_eq!(std::fs::read_to_string(&a).unwrap(), input);
    assert_eq!(std::fs::read_to_string(&b).unwrap(), input);
    for slot_id in slots {
        assert_eq!(arena.ref_count(slot_id).unwrap(), 3);
    }
}

#[test]
fn a_line_without_a_reference_to_share_goes_to_stdout_only() {
    let guard = ShmGuard::new("tee_bad_lines");
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
    let dir = TempDir::new("bad_lines");
    let file = dir.file("branch.jsonl");

    let good = acquire(&arena);
    // Released too early, and refilled with frame 9
    let refilled = acquire(&arena);
    arena.release_slot(refilled).unwrap();
    assert_eq!(arena.acquire_free_slot(refilled), Some(refilled));
    write_frame_id(&arena, refilled, 9);
    let free = refilled + 1; // never acquired
    let free_line = json!({"memory": {"shm_name": guard.0, "slot_id": free, "shape": SHAPE}});
    let bad_lines = [
        "not json\n".to_string(),
        "[1, 2]\n".to_string(),
        frame_line("/vpipe_test_tee_missing_arena", 0),
        frame_line(&guard.0, NUM_SLOTS),
        format!("{free_line}\n"),
        frame_line(&guard.0, refilled),
    ];
    let input = bad_lines.concat() + &frame_line(&guard.0, good);

    let output = run_tee(&[&file], &input);

    assert!(!output.status.success());
    let err = stderr(&output);
    for (line, reason) in [
        (1, "invalid JSON"),
        (2, "not a JSON object"),
        (3, "vpipe_test_tee_missing_arena"),
        (4, "out of range"),
        (5, "Retain of free slot"),
        (6, "holds frame #9, not #1"),
    ] {
        assert!(
            err.contains(&format!("line {line}: ")) && err.contains(reason),
            "line {line} ({reason}) not reported: {err}"
        );
    }
    assert!(err.contains("6 line(s) failed"), "stderr: {err}");
    // Each bad line keeps its single copy, on stdout, for the sink to report
    assert_eq!(String::from_utf8(output.stdout).unwrap(), input);
    assert_eq!(
        std::fs::read_to_string(&file).unwrap(),
        frame_line(&guard.0, good)
    );
    assert_eq!(arena.ref_count(good).unwrap(), 2);
    // Frame 9 got no reference from the stale line
    assert_eq!(arena.ref_count(refilled).unwrap(), 1);
    assert_eq!(arena.ref_count(free).unwrap(), 0);
}

#[test]
fn a_closed_stdout_releases_every_copy() {
    let guard = ShmGuard::new("tee_closed_stdout");
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
    let dir = TempDir::new("closed_stdout");
    let file = dir.file("branch.jsonl");
    let slot_id = acquire(&arena);

    let mut child = spawn_tee(&[&file]);
    // The stdout branch exits before the first line
    drop(child.stdout.take());
    let mut stdin = child.stdin.take().unwrap();
    stdin
        .write_all(frame_line(&guard.0, slot_id).as_bytes())
        .unwrap();
    drop(stdin);
    let output = child.wait_with_output().unwrap();

    assert!(!output.status.success());
    assert!(stderr(&output).contains("stdout closed by its branch"));
    // No branch got the line: the tee released its references and the source's
    assert_eq!(arena.ref_count(slot_id).unwrap(), 0);
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "");
}

#[test]
fn a_closed_fifo_releases_its_copy_only() {
    let guard = ShmGuard::new("tee_closed_fifo");
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
    let dir = TempDir::new("closed_fifo");
    let fifo = dir.fifo("branch");
    let slot_id = acquire(&arena);

    let mut child = spawn_tee(&[&fifo]);
    // The FIFO's branch opens it, so that the tee can start, then exits
    drop(File::open(&fifo).unwrap());
    child
        .stdin
        .take()
        .unwrap()
        .write_all(frame_line(&guard.0, slot_id).as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();

    assert!(!output.status.success());
    assert!(stderr(&output).contains("closed by its branch"));
    // The stdout branch got its copy and keeps its reference
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        frame_line(&guard.0, slot_id)
    );
    assert_eq!(arena.ref_count(slot_id).unwrap(), 1);
}

#[test]
fn a_branch_that_exits_while_no_line_comes_stops_the_tee() {
    let dir = TempDir::new("idle_branch");
    let fifo = dir.fifo("branch");

    let mut child = spawn_tee(&[&fifo]);
    drop(File::open(&fifo).unwrap());
    // stdin stays open: the source of a real pipeline would be waiting for the
    // slots the branch held
    let deadline = Instant::now() + Duration::from_secs(5);
    while child.try_wait().unwrap().is_none() {
        assert!(
            Instant::now() < deadline,
            "vpipe-tee kept waiting for a line"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().unwrap();

    assert!(!output.status.success());
    assert!(stderr(&output).contains("closed by its branch"));
}

#[test]
fn needs_at_least_one_file() {
    let output = run_tee(&[], "");
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("FILE"));
}
