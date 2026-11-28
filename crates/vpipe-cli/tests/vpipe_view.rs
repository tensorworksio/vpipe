//! End-to-end tests: pipe JSONL into `vpipe-view` and check stdout, stderr, the
//! slots, and the frames its child gets. Fake `ffplay` scripts, put first on the
//! `PATH`, stand in for a window. The tests that need ffmpeg or ffplay skip themselves
//! when it isn't installed.

mod common;

use common::{write_frame_id, ShmGuard};
use libvpipe_shm::ShmArena;
use serde_json::{json, Value};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use vpipe_cli::draw::{class_color, SHAPE_COLOR};

/// [height, width, channels]
const SMALL: [usize; 3] = [48, 64, 3];
/// Larger than a pipe's buffer (64 KiB on Linux, 16 KiB on macOS): writing one frame
/// to a child that doesn't read blocks, or fails once the child is gone
const LARGE: [usize; 3] = [256, 256, 3];

fn available(program: &str) -> bool {
    Command::new(program)
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

macro_rules! require {
    ($program:literal) => {
        if !available($program) {
            eprintln!("{} not found, skipping", $program);
            return;
        }
    };
}

/// A directory removed when dropped. Its name must not be an arena's: on macOS the
/// arenas live in the temporary directory too.
struct TempDir(PathBuf);

impl TempDir {
    fn new(test: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("vpipe_view_dir_{}_{}", test, std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    /// An `ffplay` in this directory that runs `script`, with `$DIR` set to it
    fn fake_ffplay(&self, script: &str) {
        let path = self.0.join("ffplay");
        let dir = self.0.display();
        std::fs::write(&path, format!("#!/bin/sh\nDIR='{dir}'\n{script}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// `PATH`, with this directory first
    fn path_env(&self) -> String {
        format!("{}:{}", self.0.display(), std::env::var("PATH").unwrap())
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// An arena whose slots are all acquired, slot `i` filled with the gray level `10 * i`
/// and holding frame `i`
fn arena(shm: &ShmGuard, num_slots: usize, shape: [usize; 3]) -> ShmArena {
    let arena = ShmArena::create(&shm.0, num_slots, shape.iter().product()).unwrap();
    for i in 0..num_slots {
        let slot = arena.acquire_free_slot(0).unwrap();
        // SAFETY: the slot was just acquired, and nothing else views it
        unsafe { arena.payload_mut(slot).unwrap() }.fill(10 * i as u8);
        write_frame_id(&arena, slot, slot as u64);
    }
    arena
}

/// A frame line for `slot_id`, with a "person" box over pixels 8..=23 x 4..=19
fn frame_line(shm: &ShmGuard, slot_id: usize, shape: [usize; 3]) -> Value {
    json!({
        "vpipe_version": "1.1",
        "frame_id": slot_id,
        "memory": {"shm_name": shm.0, "slot_id": slot_id, "shape": shape},
        "detections": [{"class": "person", "score": 0.9, "bbox": [8, 4, 24, 20]}],
        "custom_field": {"kept": true},
    })
}

fn lines_of(lines: &[Value]) -> String {
    lines.iter().map(|l| format!("{l}\n")).collect()
}

fn run_view(args: &[&str], path: &str, input: impl AsRef<[u8]>) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_vpipe-view"))
        .args(args)
        .env("PATH", path)
        .env("SDL_VIDEODRIVER", "dummy")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to start vpipe-view");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_ref())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn pixel(frame: &[u8], width: usize, (x, y): (usize, usize)) -> [u8; 3] {
    let i = (y * width + x) * 3;
    [frame[i], frame[i + 1], frame[i + 2]]
}

/// Frames written to `path` by a child: each one has its gray level and its box
fn check_frames(path: &Path, gray_levels: &[u8]) {
    let [height, width, _] = SMALL;
    let frame_bytes = SMALL.iter().product();
    let frames = std::fs::read(path).unwrap();
    assert_eq!(frames.len(), gray_levels.len() * frame_bytes);
    for (frame, &gray) in frames.chunks(frame_bytes).zip(gray_levels) {
        for corner in [(8, 4), (23, 4), (8, 19), (23, 19)] {
            assert_eq!(pixel(frame, width, corner), class_color("person"));
        }
        // (16, 17) is inside the box, under its label
        for outside in [(16, 17), (24, 20), (0, height - 1)] {
            assert_eq!(pixel(frame, width, outside), [gray; 3], "{outside:?}");
        }
    }
}

#[test]
fn lines_pass_through_unchanged_and_slots_are_kept() {
    let (shm, dir) = (ShmGuard::new("view_pass"), TempDir::new("pass"));
    let arena = arena(&shm, 3, SMALL);
    dir.fake_ffplay("cat > /dev/null");

    let mut input = lines_of(
        &(0..3)
            .map(|i| frame_line(&shm, i, SMALL))
            .collect::<Vec<_>>(),
    );
    // Lines without a frame, or that can't be read, go through too
    input += "{\"event\":\"eos\"}\nnot json\n\n";
    let output = run_view(&[], &dir.path_env(), &input);

    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(String::from_utf8_lossy(&output.stdout), input);
    assert!(stderr(&output).contains("line 5: invalid JSON"));
    for slot in 0..3 {
        assert_eq!(
            arena.ref_count(slot).unwrap(),
            1,
            "the sink releases, not the view"
        );
    }
}

#[test]
fn the_window_gets_the_newest_frame_with_its_detections_drawn() {
    let (shm, dir) = (ShmGuard::new("view_show"), TempDir::new("show"));
    let _arena = arena(&shm, 4, SMALL);
    dir.fake_ffplay(r#"echo "$@" > "$DIR/args"; cat > "$DIR/frames""#);

    let lines: Vec<Value> = (0..4).map(|i| frame_line(&shm, i, SMALL)).collect();
    let output = run_view(&[], &dir.path_env(), lines_of(&lines));
    assert!(output.status.success(), "{}", stderr(&output));

    let args = std::fs::read_to_string(dir.0.join("args")).unwrap();
    assert!(args.contains("-video_size 64x48"), "{args}");
    assert!(
        args.contains(&format!("-window_title vpipe-view {}", shm.0)),
        "{args}"
    );
    // Frames may be skipped when the window is behind, but never the last one
    let frames = std::fs::read(dir.0.join("frames")).unwrap();
    let frame_bytes: usize = SMALL.iter().product();
    let last = frames.len() / frame_bytes - 1;
    std::fs::write(dir.0.join("last"), &frames[last * frame_bytes..]).unwrap();
    check_frames(&dir.0.join("last"), &[30]);
}

#[test]
fn shapes_are_drawn_over_every_frame() {
    let (shm, dir) = (ShmGuard::new("view_draw"), TempDir::new("draw"));
    let _arena = arena(&shm, 2, SMALL);
    dir.fake_ffplay(r#"cat > "$DIR/frames""#);

    let lines: Vec<Value> = (0..2).map(|i| frame_line(&shm, i, SMALL)).collect();
    let input = lines_of(&lines);
    let output = run_view(
        &[
            "--draw",
            "line:0,1:1,1",
            "--draw",
            "poly:0.8,0:1,0:1,0.2:zone",
        ],
        &dir.path_env(),
        &input,
    );
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(String::from_utf8_lossy(&output.stdout), input);

    let [height, width, _] = SMALL;
    let frame_bytes: usize = SMALL.iter().product();
    let frames = std::fs::read(dir.0.join("frames")).unwrap();
    assert!(!frames.is_empty());
    for frame in frames.chunks(frame_bytes) {
        // The line along the bottom row, under the detection's box
        assert_eq!(pixel(frame, width, (0, height - 1)), SHAPE_COLOR);
        assert_eq!(pixel(frame, width, (width / 2, height - 1)), SHAPE_COLOR);
        // The polygon's right side, and the detection's box still drawn
        assert_eq!(pixel(frame, width, (width - 1, 5)), SHAPE_COLOR);
        assert_eq!(pixel(frame, width, (8, 19)), class_color("person"));
    }
}

#[test]
fn a_bad_shape_is_refused_before_any_line() {
    let output = run_view(
        &["--draw", "line:0,0:2,1"],
        &std::env::var("PATH").unwrap(),
        "",
    );
    assert_eq!(output.status.code(), Some(2));
    assert!(
        stderr(&output).contains("must be a point X,Y with X and Y in [0, 1]"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn a_recording_keeps_every_frame() {
    require!("ffmpeg");
    let (shm, dir) = (ShmGuard::new("view_record"), TempDir::new("record"));
    let _arena = arena(&shm, 4, SMALL);
    let out = dir.0.join("frames.rgb");

    let lines: Vec<Value> = (0..4).map(|i| frame_line(&shm, i, SMALL)).collect();
    let output = run_view(
        &["--out", out.to_str().unwrap(), "--", "-f", "rawvideo"],
        &std::env::var("PATH").unwrap(),
        lines_of(&lines),
    );

    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(stderr(&output), "");
    check_frames(&out, &[0, 10, 20, 30]);
}

#[test]
fn a_frame_whose_slot_was_refilled_is_not_shown() {
    require!("ffmpeg");
    let (shm, dir) = (ShmGuard::new("view_stale"), TempDir::new("stale"));
    let arena = arena(&shm, 4, SMALL);
    // The slot of frame 2 was released too early, then refilled with frame 9
    arena.release_slot(2).unwrap();
    assert_eq!(arena.acquire_free_slot(2), Some(2));
    write_frame_id(&arena, 2, 9);
    let out = dir.0.join("frames.rgb");

    let input = lines_of(
        &(0..4)
            .map(|i| frame_line(&shm, i, SMALL))
            .collect::<Vec<_>>(),
    );
    let output = run_view(
        &["--out", out.to_str().unwrap(), "--", "-f", "rawvideo"],
        &std::env::var("PATH").unwrap(),
        &input,
    );

    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(
        stderr(&output),
        format!(
            "vpipe-view: line 3: Slot 2 of {} holds frame #9, not #2: the slot was released and refilled\n",
            shm.0
        )
    );
    // The line still goes on, for the sink to report it
    assert_eq!(String::from_utf8_lossy(&output.stdout), input);
    check_frames(&out, &[0, 10, 30]);
    assert_eq!(arena.ref_count(2).unwrap(), 1);
}

/// The times of the frames of a video, in milliseconds
fn frame_times_ms(path: &Path) -> Vec<u64> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "frame=pts_time",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .unwrap();
    assert!(output.status.success());
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|t| (t.trim_end_matches(',').parse::<f64>().unwrap() * 1000.0).round() as u64)
        .collect()
}

#[test]
fn a_recording_keeps_the_time_of_each_frame() {
    require!("ffmpeg");
    let (shm, dir) = (ShmGuard::new("view_times"), TempDir::new("times"));
    let _arena = arena(&shm, 4, SMALL);
    let out = dir.0.join("times.mkv");

    // Frames skipped before the view (mpdecimate, --leaky) leave gaps in pts_ns
    let lines: Vec<Value> = [0u64, 40, 1000, 1040]
        .into_iter()
        .enumerate()
        .map(|(slot, ms)| {
            let mut line = frame_line(&shm, slot, SMALL);
            line["pts_ns"] = json!(ms * 1_000_000 + 2_000_000_000);
            line
        })
        .collect();
    let output = run_view(
        &["--out", out.to_str().unwrap(), "--", "-c:v", "ffv1"],
        &std::env::var("PATH").unwrap(),
        lines_of(&lines),
    );

    assert!(output.status.success(), "{}", stderr(&output));
    // From the first frame, gaps included
    assert_eq!(frame_times_ms(&out), [0, 40, 1000, 1040]);
    let decoded = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&out)
        // Each frame once: raw video would fill the gaps with copies
        .args(["-fps_mode", "passthrough"])
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .output()
        .unwrap();
    std::fs::write(dir.0.join("frames.rgb"), decoded.stdout).unwrap();
    check_frames(&dir.0.join("frames.rgb"), &[0, 10, 20, 30]);
}

#[test]
fn a_recording_takes_one_arena() {
    require!("ffmpeg");
    let (shm_a, shm_b) = (ShmGuard::new("view_one_a"), ShmGuard::new("view_one_b"));
    let dir = TempDir::new("one");
    let (_a, _b) = (arena(&shm_a, 1, SMALL), arena(&shm_b, 1, SMALL));
    let out = dir.0.join("frames.rgb");

    let lines = [frame_line(&shm_a, 0, SMALL), frame_line(&shm_b, 0, SMALL)];
    let output = run_view(
        &["--out", out.to_str().unwrap(), "--", "-f", "rawvideo"],
        &std::env::var("PATH").unwrap(),
        lines_of(&lines),
    );

    assert_eq!(output.status.code(), Some(1));
    assert_eq!(String::from_utf8_lossy(&output.stdout), lines_of(&lines));
    assert!(stderr(&output).contains("--out records one arena only"));
    check_frames(&out, &[0]);
}

#[test]
fn a_closed_window_lets_the_lines_through() {
    let (shm, dir) = (ShmGuard::new("view_closed"), TempDir::new("closed"));
    let _arena = arena(&shm, 4, LARGE);
    // Like a window closed right away: ffplay exits with status 0
    dir.fake_ffplay("exit 0");

    let lines: Vec<Value> = (0..4).map(|i| frame_line(&shm, i, LARGE)).collect();
    let output = run_view(&[], &dir.path_env(), lines_of(&lines));

    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(String::from_utf8_lossy(&output.stdout), lines_of(&lines));
    assert!(stderr(&output).contains("closed, the lines only pass through now"));
}

#[test]
fn a_failing_window_is_reported_and_the_lines_go_through() {
    let (shm, dir) = (ShmGuard::new("view_fail"), TempDir::new("fail"));
    let _arena = arena(&shm, 4, LARGE);
    dir.fake_ffplay("exit 3");

    let lines: Vec<Value> = (0..4).map(|i| frame_line(&shm, i, LARGE)).collect();
    let output = run_view(&[], &dir.path_env(), lines_of(&lines));

    assert_eq!(output.status.code(), Some(1));
    assert_eq!(String::from_utf8_lossy(&output.stdout), lines_of(&lines));
    assert!(
        stderr(&output).contains("exit status: 3"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn without_ffplay_the_lines_still_go_through() {
    let (shm, dir) = (ShmGuard::new("view_no_ffplay"), TempDir::new("no_ffplay"));
    let _arena = arena(&shm, 2, SMALL);

    let lines: Vec<Value> = (0..2).map(|i| frame_line(&shm, i, SMALL)).collect();
    let output = run_view(&[], dir.0.to_str().unwrap(), lines_of(&lines));

    assert_eq!(output.status.code(), Some(1));
    assert_eq!(String::from_utf8_lossy(&output.stdout), lines_of(&lines));
    assert!(stderr(&output).contains("failed to start ffplay"));
}

#[test]
fn a_slow_window_skips_frames_but_never_slows_the_lines() {
    let (shm, dir) = (ShmGuard::new("view_slow"), TempDir::new("slow"));
    let _arena = arena(&shm, 10, LARGE);
    // Busy for a second before it reads: the frames pile up behind the first one
    dir.fake_ffplay(r#"sleep 1; cat > "$DIR/frames""#);

    let lines: Vec<Value> = (0..10).map(|i| frame_line(&shm, i, LARGE)).collect();
    let output = run_view(&[], &dir.path_env(), lines_of(&lines));

    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(String::from_utf8_lossy(&output.stdout), lines_of(&lines));
    // The writer thread takes the first frame, unless the next one replaces it in
    // the mailbox before the thread starts (a loaded machine): 8 or 9 are skipped
    let log = stderr(&output);
    let skipped: usize = log
        .split_once(" frame(s) skipped, the window was behind")
        .and_then(|(before, _)| before.rsplit(' ').next()?.parse().ok())
        .unwrap_or_else(|| panic!("no skipped frames: {log}"));
    assert!((8..=9).contains(&skipped), "{log}");
    // The window gets the others, and the last frame always
    let frames = std::fs::read(dir.0.join("frames")).unwrap();
    let frame_bytes: usize = LARGE.iter().product();
    assert_eq!(frames.len(), (10 - skipped) * frame_bytes, "{log}");
    // Slot 9 is gray 90, away from its box
    let [height, width, _] = LARGE;
    let last = &frames[frames.len() - frame_bytes..];
    assert_eq!(pixel(last, width, (width - 1, height - 1)), [90; 3]);
}

#[test]
fn bad_frames_and_detections_are_reported_once() {
    let (shm, dir) = (ShmGuard::new("view_bad"), TempDir::new("bad"));
    let _arena = arena(&shm, 4, SMALL);
    dir.fake_ffplay("cat > /dev/null");

    let mut lines: Vec<Value> = (0..4).map(|i| frame_line(&shm, i, SMALL)).collect();
    lines[1]["memory"]["shape"] = json!([64, 48, 3]);
    lines[2]["detections"] = json!([{"class": "person"}, {"class": 3}]);
    lines[3]["detections"] = json!({"class": "person"});
    // Checked like Python plugins do: a frame of another format isn't read
    let mut other_format = frame_line(&shm, 0, SMALL);
    other_format["memory"]["dtype"] = json!("float32");
    lines.push(other_format);
    let output = run_view(&[], &dir.path_env(), lines_of(&lines));

    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(String::from_utf8_lossy(&output.stdout), lines_of(&lines));
    let stderr = stderr(&output);
    assert!(
        stderr.contains("line 2: memory.shape [64, 48, 3] differs"),
        "{stderr}"
    );
    assert!(
        stderr.contains("line 3: detections[0]: score is missing"),
        "{stderr}"
    );
    assert!(!stderr.contains("line 4:"), "{stderr}");
    assert!(
        stderr.contains(r#"line 5: memory.dtype "float32" is not supported"#),
        "{stderr}"
    );
    assert!(
        stderr.contains("3 invalid detection(s) not drawn"),
        "{stderr}"
    );
}

#[test]
fn ffplay_shows_the_frames() {
    require!("ffplay");
    let shm = ShmGuard::new("view_ffplay");
    let _arena = arena(&shm, 4, SMALL);

    // SDL's dummy video driver: no window opens
    let lines: Vec<Value> = (0..4).map(|i| frame_line(&shm, i, SMALL)).collect();
    let output = run_view(&[], &std::env::var("PATH").unwrap(), lines_of(&lines));

    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(String::from_utf8_lossy(&output.stdout), lines_of(&lines));
}

#[test]
fn stops_when_the_next_stage_exits_while_no_line_comes() {
    let (status, stderr) = common::run_with_closed_stdout(env!("CARGO_BIN_EXE_vpipe-view"));
    assert_eq!(status.code(), Some(1));
    assert_eq!(
        stderr,
        "vpipe-view: stdout closed by the next stage, stopping\n"
    );
}
