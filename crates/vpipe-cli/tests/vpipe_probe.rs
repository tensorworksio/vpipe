//! End-to-end tests: pipe JSONL into the `vpipe-probe` binary and check that the
//! lines come out unchanged, the slots are untouched, and what it reports on stderr.

mod common;

use common::ShmGuard;
use libvpipe_shm::ShmArena;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const FRAME_BYTES: usize = 64 * 64 * 3;
const NUM_SLOTS: usize = 4;

fn frame_line(shm_name: &str, frame_id: u64, slot_id: usize, timestamp_ns: u64) -> Value {
    json!({
        "vpipe_version": "1.1",
        "frame_id": frame_id,
        "timestamp_ns": timestamp_ns,
        "memory": {"shm_name": shm_name, "slot_id": slot_id, "shape": [64, 64, 3]},
        "custom_field": {"kept": true},
    })
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

fn spawn_probe(args: &[&str]) -> Child {
    Command::new(env!("CARGO_BIN_EXE_vpipe-probe"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to start vpipe-probe")
}

fn run_probe(args: &[&str], input: impl AsRef<[u8]>) -> Output {
    let mut child = spawn_probe(args);
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_ref())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn passes_every_line_through_unchanged() {
    let guard = ShmGuard::new("probe_pass_through");
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();
    let slot_id = arena.acquire_free_slot(0).unwrap();

    // Spacing and key order are kept: the line isn't re-serialized. Lines it can't
    // read still go through, since they may hold a slot that a later stage releases.
    let frame = format!(
        "{{ \"frame_id\": 0,  \"memory\": {{\"shm_name\": \"{}\", \"slot_id\": {}}} }}",
        guard.0, slot_id
    );
    let input = format!("{frame}\n\n{{not json\n[1, 2]\n{{\"event\": \"eos\"}}");
    let output = run_probe(&[], &input);

    assert!(output.status.success(), "{:?}", output);
    assert_eq!(String::from_utf8(output.stdout).unwrap(), input + "\n");
    assert_eq!(
        arena.ref_count(slot_id).unwrap(),
        1,
        "the slot is untouched"
    );
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("vpipe-probe: line 3: invalid JSON"),
        "{stderr}"
    );
    assert!(
        stderr.contains("vpipe-probe: line 4: not a JSON object"),
        "{stderr}"
    );
    let summary = stderr.lines().last().unwrap();
    assert!(
        summary.starts_with("vpipe-probe: 2 line(s) in "),
        "{stderr}"
    );
    assert!(summary.ends_with(" fps), 0 dropped"), "{stderr}");
}

#[test]
fn summary_counts_frame_id_gaps_as_dropped() {
    let lines: String = [0, 1, 4, 5, 9]
        .into_iter()
        .map(|id| format!("{}\n", frame_line("/vpipe_test_probe_gaps", id, 0, 0)))
        .collect();
    let output = run_probe(&["--name", "src"], lines);

    assert!(output.status.success(), "{:?}", output);
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("vpipe-probe[src]: 5 line(s)"), "{stderr}");
    assert!(stderr.contains(", 5 dropped, latency mean "), "{stderr}");
}

#[test]
fn reports_latency_and_pool_occupancy_while_lines_flow() {
    let guard = ShmGuard::new("probe_report");
    let arena = ShmArena::create(&guard.0, NUM_SLOTS, FRAME_BYTES).unwrap();

    let mut child = spawn_probe(&["--name", "det", "--interval", "0.1"]);
    let mut stdin = child.stdin.take().unwrap();
    // Three frames captured 2 s ago, whose slots are still held downstream
    let captured = now_ns() - 2_000_000_000;
    for frame_id in 0..3 {
        let slot_id = arena.acquire_free_slot(0).unwrap();
        writeln!(
            stdin,
            "{}",
            frame_line(&guard.0, frame_id, slot_id, captured)
        )
        .unwrap();
    }
    stdin.flush().unwrap();
    // Once the lines came out, they have been counted. The first launch of a freshly
    // built binary can take a few hundred ms on macOS, which ages the lines as much.
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    for _ in 0..3 {
        stdout.read_line(&mut String::new()).unwrap();
    }
    // The reports round to the ms
    let max_latency_ms = (now_ns() - captured) / 1_000_000 + 1;
    thread::sleep(Duration::from_millis(350));
    drop(stdin);
    let output = child.wait_with_output().unwrap();

    assert!(output.status.success(), "{:?}", output);
    let stderr = String::from_utf8(output.stderr).unwrap();
    let reports: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("vpipe-probe[det]: ") && l.contains(" fps | "))
        .collect();
    assert!(reports.len() >= 2, "{stderr}");
    // The first report sees the 3 lines, about 2 s old
    let p50 = latency_ms(reports[0], "| latency p50 ");
    assert!((2_000..=max_latency_ms).contains(&p50), "{stderr}");
    assert!(reports[0].ends_with("| 0 dropped | pool 3/4"), "{stderr}");
    // The next ones see a stall
    assert!(
        reports[1].contains("0.0 fps | latency - | 0 dropped | pool 3/4"),
        "{stderr}"
    );
    let summary = stderr.lines().last().unwrap();
    assert!(
        summary.starts_with("vpipe-probe[det]: 3 line(s) in 0."),
        "{stderr}"
    );
    assert!(
        summary.contains(" fps), 0 dropped, latency mean "),
        "{stderr}"
    );
    let mean = latency_ms(summary, "latency mean ");
    assert!((2_000..=max_latency_ms).contains(&mean), "{stderr}");
}

/// The latency in ms that follows `label` in a report or the summary
fn latency_ms(text: &str, label: &str) -> u64 {
    let (_, rest) = text.split_once(label).expect("no such latency");
    let (value, _) = rest.split_once(" ms").expect("latency without a unit");
    value.parse().expect("latency is not a whole number of ms")
}

#[test]
fn stays_quiet_until_the_first_line() {
    let mut child = spawn_probe(&["--interval", "0.05"]);
    thread::sleep(Duration::from_millis(250));
    drop(child.stdin.take());
    let output = child.wait_with_output().unwrap();

    assert!(output.status.success(), "{:?}", output);
    assert_eq!(
        String::from_utf8(output.stderr).unwrap(),
        "vpipe-probe: 0 line(s), 0 dropped\n"
    );
}

#[test]
fn stops_when_the_next_stage_exits() {
    let mut child = spawn_probe(&[]);
    drop(child.stdout.take());
    // Lines until vpipe-probe is gone. Its first write can still find a reader: a
    // child that another test spawns holds a copy of every pipe between its fork
    // and its exec
    let mut stdin = child.stdin.take().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut frame_id = 0;
    while writeln!(stdin, "{}", json!({"frame_id": frame_id})).is_ok() && Instant::now() < deadline
    {
        frame_id += 1;
        thread::sleep(Duration::from_millis(10));
    }
    drop(stdin);
    let output = child.wait_with_output().unwrap();

    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("vpipe-probe: stdout closed by the next stage, stopping"),
        "{stderr}"
    );
    // The summary still comes, after the message
    assert!(stderr.ends_with(", 0 dropped\n"), "{stderr}");
}

#[test]
fn stops_when_the_next_stage_exits_while_no_line_comes() {
    let (status, stderr) = common::run_with_closed_stdout(env!("CARGO_BIN_EXE_vpipe-probe"));
    assert_eq!(status.code(), Some(1));
    assert_eq!(
        stderr,
        "vpipe-probe: stdout closed by the next stage, stopping\n\
         vpipe-probe: 0 line(s), 0 dropped\n"
    );
}

#[test]
fn prints_the_summary_on_ctrl_c() {
    let mut child = spawn_probe(&["--name", "live"]);
    let mut stdin = child.stdin.take().unwrap();
    // A blank line, which is never counted, after the line
    writeln!(stdin, "{}\n", json!({"frame_id": 7})).unwrap();
    stdin.flush().unwrap();
    // Each line is forwarded before it is counted, and counted before the next one is
    // read: once the blank line came out, the summary counts exactly one line
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    stdout.read_line(&mut line).unwrap();
    assert_eq!(line, "{\"frame_id\":7}\n");
    line.clear();
    stdout.read_line(&mut line).unwrap();
    assert_eq!(line, "\n");

    unsafe { libc::kill(child.id() as i32, libc::SIGINT) };
    let output = child.wait_with_output().unwrap();

    assert_eq!(output.status.code(), Some(130));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.starts_with("vpipe-probe[live]: 1 line(s) in "),
        "{stderr}"
    );
    assert!(stderr.ends_with(" fps), 0 dropped\n"), "{stderr}");
    drop(stdin);
}
