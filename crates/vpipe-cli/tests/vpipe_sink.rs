//! End-to-end tests: pipe JSONL into the `vpipe-sink` binary and check stdout and ref_count.

use libvpipe_shm::ShmArena;
use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::Ordering;

const SHAPE: [usize; 3] = [64, 64, 3];
const FRAME_BYTES: usize = SHAPE[0] * SHAPE[1] * SHAPE[2];
const NUM_SLOTS: usize = 4;

/// Removes the test arena from /dev/shm when dropped, even if the test panics
struct ShmGuard(String);

impl ShmGuard {
    fn new(test: &str) -> Self {
        Self(format!("/vpipe_test_{}_{}", test, std::process::id()))
    }
}

impl Drop for ShmGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(format!("/dev/shm/{}", self.0.trim_start_matches('/')));
    }
}

fn ref_count(arena: &ShmArena, slot_id: usize) -> u32 {
    arena
        .header(slot_id)
        .unwrap()
        .ref_count
        .load(Ordering::Acquire)
}

fn frame_line(shm_name: &str, slot_id: usize) -> Value {
    json!({
        "vpipe_version": "1.0",
        "frame_id": slot_id,
        "memory": {
            "shm_name": shm_name,
            "slot_id": slot_id,
            "num_slots": NUM_SLOTS,
            "shape": SHAPE,
        },
        "detections": [{"label": "person", "confidence": 0.9}],
        "custom_field": {"kept": true},
    })
}

fn run_sink(input: &str) -> Output {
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
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn releases_every_slot_and_echoes_lines() {
    let guard = ShmGuard::new("sink_release");
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

    let lines: Vec<Value> = (0..NUM_SLOTS)
        .map(|_| {
            let slot_id = arena.acquire_free_slot(0).unwrap();
            frame_line(&guard.0, slot_id)
        })
        .collect();
    let input: String = lines.iter().map(|l| format!("{l}\n")).collect();

    let output = run_sink(&input);
    assert!(output.status.success(), "{:?}", output);

    let echoed: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(echoed, lines);

    for slot_id in 0..NUM_SLOTS {
        assert_eq!(ref_count(&arena, slot_id), 0);
    }
}

#[test]
fn releases_only_one_reference_per_line() {
    let guard = ShmGuard::new("sink_one_ref");
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

    // Simulates a vpipe-tee fan-out to two branches: the sink sees one of them
    let slot_id = arena.acquire_free_slot(0).unwrap();
    arena.retain_slot(slot_id, 1).unwrap();

    let output = run_sink(&format!("{}\n", frame_line(&guard.0, slot_id)));
    assert!(output.status.success(), "{:?}", output);
    assert_eq!(ref_count(&arena, slot_id), 1);
}

#[test]
fn skips_blank_lines_and_passes_lines_without_memory() {
    let line = json!({"vpipe_version": "1.0", "event": "eos"});
    let output = run_sink(&format!("\n   \n{line}\n\n"));

    assert!(output.status.success(), "{:?}", output);
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        format!("{line}\n")
    );
}

#[test]
fn out_of_range_slot_fails() {
    let guard = ShmGuard::new("sink_out_of_range");
    let _arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

    let output = run_sink(&format!("{}\n", frame_line(&guard.0, NUM_SLOTS)));
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("out of range"));
}

#[test]
fn double_free_fails() {
    let guard = ShmGuard::new("sink_double_free");
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

    let slot_id = arena.acquire_free_slot(0).unwrap();
    let line = frame_line(&guard.0, slot_id);
    let output = run_sink(&format!("{line}\n{line}\n"));

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("Double free"));
    assert_eq!(ref_count(&arena, slot_id), 0);
}
