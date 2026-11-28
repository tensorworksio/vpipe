//! End-to-end tests: pipe JSONL into the `vpipe-sink` binary and check stdout and ref_count.

mod common;

use common::{acquire, write_frame_id, ShmGuard};
use libvpipe_shm::ShmArena;
use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Output, Stdio};

const SHAPE: [usize; 3] = [64, 64, 3];
const FRAME_BYTES: usize = SHAPE[0] * SHAPE[1] * SHAPE[2];
const NUM_SLOTS: usize = 4;

fn stdout_lines(output: &Output) -> Vec<Value> {
    String::from_utf8(output.stdout.clone())
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn frame_line(shm_name: &str, slot_id: usize) -> Value {
    json!({
        "vpipe_version": "1.1",
        "frame_id": slot_id,
        "memory": {
            "shm_name": shm_name,
            "slot_id": slot_id,
            "shape": SHAPE,
        },
        "detections": [{"label": "person", "confidence": 0.9}],
        "custom_field": {"kept": true},
    })
}

fn run_sink(input: impl AsRef<[u8]>) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_vpipe-sink"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to start vpipe-sink");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_ref())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn releases_every_slot_and_echoes_lines() {
    let guard = ShmGuard::new("sink_release");
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

    let lines: Vec<Value> = (0..NUM_SLOTS)
        .map(|_| {
            let slot_id = acquire(&arena);
            frame_line(&guard.0, slot_id)
        })
        .collect();
    let input: String = lines.iter().map(|l| format!("{l}\n")).collect();

    let output = run_sink(input);
    assert!(output.status.success(), "{:?}", output);

    assert_eq!(stdout_lines(&output), lines);

    for slot_id in 0..NUM_SLOTS {
        assert_eq!(arena.ref_count(slot_id).unwrap(), 0);
    }
}

#[test]
fn releases_only_one_reference_per_line() {
    let guard = ShmGuard::new("sink_one_ref");
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

    // Simulates a vpipe-tee fan-out to two branches: the sink sees one of them
    let slot_id = acquire(&arena);
    arena.retain_slot(slot_id, 1).unwrap();

    let output = run_sink(format!("{}\n", frame_line(&guard.0, slot_id)));
    assert!(output.status.success(), "{:?}", output);
    assert_eq!(arena.ref_count(slot_id).unwrap(), 1);
}

#[test]
fn skips_blank_lines_and_passes_lines_without_memory() {
    let line = json!({"vpipe_version": "1.1", "event": "eos"});
    let output = run_sink(format!("\n   \n{line}\n\n"));

    assert!(output.status.success(), "{:?}", output);
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        format!("{line}\n")
    );
}

/// Runs the sink on `bad` between two valid frame lines and checks that the bad line
/// is reported and dropped, and that the valid lines around it are still processed
fn assert_bad_line_is_skipped(test: &str, bad: impl FnOnce(&str) -> Vec<u8>, error: &str) {
    let guard = ShmGuard::new(test);
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
    let before = frame_line(&guard.0, acquire(&arena));
    let after = frame_line(&guard.0, acquire(&arena));

    let mut input = format!("{before}\n").into_bytes();
    input.extend(bad(&guard.0));
    input.extend(format!("\n{after}\n").into_bytes());
    let output = run_sink(input);

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("line 2: "), "{stderr}");
    assert!(stderr.contains(error), "{stderr}");
    assert!(stderr.contains("1 line(s) failed"), "{stderr}");
    assert_eq!(stdout_lines(&output), vec![before, after]);
    for slot_id in 0..2 {
        assert_eq!(arena.ref_count(slot_id).unwrap(), 0);
    }
}

#[test]
fn skips_invalid_json() {
    assert_bad_line_is_skipped("sink_bad_json", |_| b"{not json".to_vec(), "invalid JSON");
}

#[test]
fn skips_invalid_utf8() {
    assert_bad_line_is_skipped("sink_bad_utf8", |_| vec![0xff, 0xfe], "invalid JSON");
}

#[test]
fn skips_lines_that_are_not_objects() {
    assert_bad_line_is_skipped(
        "sink_not_object",
        |_| b"[1, 2]".to_vec(),
        "not a JSON object",
    );
}

#[test]
fn skips_lines_without_slot_id() {
    assert_bad_line_is_skipped(
        "sink_no_slot_id",
        |name| {
            json!({"memory": {"shm_name": name}})
                .to_string()
                .into_bytes()
        },
        "memory.slot_id is missing",
    );
}

#[test]
fn skips_lines_without_shm_name() {
    assert_bad_line_is_skipped(
        "sink_no_shm_name",
        |_| json!({"memory": {"slot_id": 0}}).to_string().into_bytes(),
        "memory.shm_name is missing",
    );
}

#[test]
fn skips_lines_with_an_unknown_arena() {
    assert_bad_line_is_skipped(
        "sink_unknown_arena",
        |name| {
            frame_line(&format!("{name}_missing"), 0)
                .to_string()
                .into_bytes()
        },
        "Failed to open",
    );
}

#[test]
fn skips_out_of_range_slots() {
    assert_bad_line_is_skipped(
        "sink_out_of_range",
        |name| frame_line(name, NUM_SLOTS).to_string().into_bytes(),
        "out of range",
    );
}

#[test]
fn never_releases_a_slot_refilled_since_the_line() {
    let guard = ShmGuard::new("sink_stale");
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
    let before = frame_line(&guard.0, acquire(&arena));
    // The slot of frame 1 was released too early, then refilled with frame 9
    let stale = frame_line(&guard.0, acquire(&arena));
    arena.release_slot(1).unwrap();
    assert_eq!(arena.acquire_free_slot(1), Some(1));
    write_frame_id(&arena, 1, 9);
    let after = frame_line(&guard.0, acquire(&arena));

    let output = run_sink(format!("{before}\n{stale}\n{after}\n"));

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    let error = format!(
        "line 2: Slot 1 of {} holds frame #9, not #1: the slot was released and refilled",
        guard.0
    );
    assert!(stderr.contains(&error), "{stderr}");
    assert!(stderr.contains("1 line(s) failed"), "{stderr}");
    assert_eq!(stdout_lines(&output), vec![before, after]);
    // Frame 9 keeps its reference
    assert_eq!(arena.ref_count(1).unwrap(), 1);
    assert_eq!(arena.ref_count(0).unwrap(), 0);
    assert_eq!(arena.ref_count(2).unwrap(), 0);

    // While the source writes new pixels, the line is refused too
    arena.release_slot(1).unwrap();
    assert_eq!(arena.acquire_free_slot(1), Some(1));
    let output = run_sink(format!("{stale}\n"));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("is being refilled"), "{stderr}");
    assert_eq!(arena.ref_count(1).unwrap(), 1);
}

#[test]
fn releases_a_line_without_frame_id_unchecked() {
    let guard = ShmGuard::new("sink_no_frame_id");
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
    let slot_id = acquire(&arena);
    let line = json!({"memory": {"shm_name": guard.0, "slot_id": slot_id}});

    let output = run_sink(format!("{line}\n"));
    assert!(output.status.success(), "{:?}", output);
    assert_eq!(arena.ref_count(slot_id).unwrap(), 0);
}

#[test]
fn reports_a_double_free_and_keeps_going() {
    let guard = ShmGuard::new("sink_double_free");
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

    let first = frame_line(&guard.0, acquire(&arena));
    let second = frame_line(&guard.0, acquire(&arena));
    let output = run_sink(format!("{first}\n{first}\n{second}\n"));

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("line 2: Double free"), "{stderr}");
    assert_eq!(stdout_lines(&output), vec![first, second]);
    assert_eq!(arena.ref_count(0).unwrap(), 0);
    assert_eq!(arena.ref_count(1).unwrap(), 0);
}

#[test]
fn stops_when_the_next_stage_exits_while_no_line_comes() {
    let (status, stderr) = common::run_with_closed_stdout(env!("CARGO_BIN_EXE_vpipe-sink"));
    assert_eq!(status.code(), Some(1));
    assert_eq!(
        stderr,
        "vpipe-sink: stdout closed by the next stage, stopping\n"
    );
}
