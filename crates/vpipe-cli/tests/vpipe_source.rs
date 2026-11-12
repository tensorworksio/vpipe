//! End-to-end tests: run `vpipe-source` on synthetic (lavfi) and generated video inputs,
//! act as the downstream stage (read the lines, check the pixels, release the slots),
//! and check that the arena is removed at the end. Skipped when ffmpeg isn't installed.

mod common;

use common::{wait_at_most, ShmGuard};
use libvpipe_shm::ShmArena;
use serde_json::Value;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::time::Duration;

const TESTSRC: &str = "testsrc2=size=64x48:rate=25";

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

macro_rules! require_ffmpeg {
    () => {
        if !ffmpeg_available() {
            eprintln!("ffmpeg not found, skipping");
            return;
        }
    };
}

fn spawn_source(shm: &ShmGuard, args: &[&str]) -> Child {
    Command::new(env!("CARGO_BIN_EXE_vpipe-source"))
        .args(["--shm", &shm.0])
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to start vpipe-source")
}

fn stderr_of(child: &mut Child) -> String {
    let mut stderr = String::new();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .unwrap();
    stderr
}

/// A frame as seen by a downstream stage
struct Frame {
    line: Value,
    slot_id: usize,
    pixels: Vec<u8>,
}

/// Plays the role of the next stage: reads the source's lines and maps its arena
struct Downstream {
    lines: std::io::Lines<BufReader<ChildStdout>>,
    arena: Option<ShmArena>,
}

impl Downstream {
    fn new(source: &mut Child) -> Self {
        let stdout = source.stdout.take().unwrap();
        Self {
            lines: BufReader::new(stdout).lines(),
            arena: None,
        }
    }

    fn arena(&self) -> &ShmArena {
        self.arena.as_ref().unwrap()
    }

    /// Reads the next line and copies its frame out of the slot (without releasing it)
    fn next(&mut self) -> Option<Frame> {
        let line: Value = serde_json::from_str(&self.lines.next()?.unwrap()).unwrap();
        let mem = &line["memory"];
        if self.arena.is_none() {
            self.arena = Some(ShmArena::open(mem["shm_name"].as_str().unwrap()).unwrap());
        }
        let arena = self.arena();
        let slot_id = mem["slot_id"].as_u64().unwrap() as usize;
        let ptr = arena.payload_ptr(slot_id).unwrap();
        let pixels = unsafe { std::slice::from_raw_parts(ptr, arena.frame_bytes()) }.to_vec();
        Some(Frame {
            line,
            slot_id,
            pixels,
        })
    }

    fn release(&self, frame: &Frame) {
        self.arena().release_slot(frame.slot_id).unwrap();
    }

    /// Reads, checks and releases every frame, like a sink
    fn consume_all(&mut self) -> Vec<Frame> {
        let mut frames = Vec::new();
        while let Some(frame) = self.next() {
            self.release(&frame);
            frames.push(frame);
        }
        frames
    }
}

/// A file in the temp dir, removed when dropped
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Encodes `frames` frames of `testsrc2` at `size` into a lossless (FFV1) video file
fn make_video(name: &str, size: &str, frames: u32) -> TempFile {
    let path = std::env::temp_dir().join(format!("vpipe_test_{}_{}.mkv", name, std::process::id()));
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
        ])
        .arg(format!("testsrc2=size={}:rate=25", size))
        .args(["-frames:v", &frames.to_string(), "-c:v", "ffv1"])
        .arg(&path)
        .status()
        .unwrap();
    assert!(status.success());
    TempFile(path)
}

/// Decodes a video directly with ffmpeg: the reference for pixel comparisons
fn decode_directly(path: &Path) -> Vec<u8> {
    let output = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .output()
        .unwrap();
    assert!(output.status.success());
    output.stdout
}

#[test]
fn streams_frames_and_removes_the_arena() {
    require_ffmpeg!();
    let shm = ShmGuard::new("source_stream");
    let mut source = spawn_source(
        &shm,
        &["--lavfi", TESTSRC, "--frames", "20", "--pool-size", "4"],
    );
    let mut downstream = Downstream::new(&mut source);

    let mut count = 0;
    while let Some(frame) = downstream.next() {
        let line = &frame.line;
        assert_eq!(line["vpipe_version"], "1.1");
        assert_eq!(line["frame_id"], count);
        let mem = &line["memory"];
        assert_eq!(mem["type"], "posix_shm");
        assert_eq!(mem["shm_name"], shm.0.as_str());
        assert_eq!(mem["num_slots"], 4);
        assert_eq!(mem["shape"], serde_json::json!([48, 64, 3]));
        assert_eq!(
            (mem["dtype"].clone(), mem["layout"].clone()),
            ("uint8".into(), "HWC".into())
        );

        // The slot header describes the same frame as the JSON line
        let meta = downstream.arena().frame_meta(frame.slot_id).unwrap();
        assert_eq!((meta.width, meta.height, meta.channels), (64, 48, 3));
        assert_eq!(meta.frame_id, count);
        assert_eq!(line["timestamp_ns"], meta.timestamp_ns);
        // The frame's time in the video: 25 fps
        assert_eq!(line["pts_ns"], count * 40_000_000);
        assert_eq!(downstream.arena().ref_count(frame.slot_id).unwrap(), 1);

        downstream.release(&frame);
        count += 1;
    }
    assert_eq!(count, 20);

    let stderr = stderr_of(&mut source);
    assert!(source.wait().unwrap().success(), "{stderr}");
    assert!(stderr.contains("20 frame(s), 0 dropped"), "{stderr}");
    assert!(!shm.path().exists(), "the arena must be removed");
}

#[test]
fn frames_match_a_direct_ffmpeg_decode() {
    require_ffmpeg!();
    let video = make_video("source_pixels", "96x64", 10);
    let expected = decode_directly(&video.0);
    let shm = ShmGuard::new("source_pixels");

    // No --width/--height: the size is probed with ffprobe
    let mut source = spawn_source(
        &shm,
        &["--video", video.0.to_str().unwrap(), "--pool-size", "3"],
    );
    let frames = Downstream::new(&mut source).consume_all();
    assert!(source.wait().unwrap().success());

    assert_eq!(frames.len(), 10);
    assert_eq!(
        frames[0].line["memory"]["shape"],
        serde_json::json!([64, 96, 3])
    );
    let streamed: Vec<u8> = frames
        .iter()
        .flat_map(|f| f.pixels.iter().copied())
        .collect();
    assert!(
        streamed == expected,
        "pixels differ from a direct ffmpeg decode"
    );
}

#[test]
fn scales_to_the_requested_size() {
    require_ffmpeg!();
    let shm = ShmGuard::new("source_scale");
    let mut source = spawn_source(
        &shm,
        &[
            "--lavfi", TESTSRC, "--frames", "3", "--width", "32", "--height", "16",
        ],
    );
    let mut downstream = Downstream::new(&mut source);
    let frame = downstream.next().unwrap();

    assert_eq!(
        frame.line["memory"]["shape"],
        serde_json::json!([16, 32, 3])
    );
    assert_eq!(frame.pixels.len(), 16 * 32 * 3);
    let meta = downstream.arena().frame_meta(frame.slot_id).unwrap();
    assert_eq!((meta.width, meta.height), (32, 16));
    downstream.release(&frame);
    downstream.consume_all();
    assert!(source.wait().unwrap().success());
}

/// 5 different images, each repeated 10 times: what a still camera looks like
const STILL: &str = "testsrc2=size=64x48:rate=1:duration=5,fps=10";

#[test]
fn vf_mpdecimate_skips_repeated_frames() {
    require_ffmpeg!();
    let shm = ShmGuard::new("source_vf_dedup");
    let mut source = spawn_source(&shm, &["--lavfi", STILL]);
    assert_eq!(Downstream::new(&mut source).consume_all().len(), 50);
    assert!(source.wait().unwrap().success());

    let mut source = spawn_source(&shm, &["--lavfi", STILL, "--vf", "mpdecimate"]);
    let frames = Downstream::new(&mut source).consume_all();
    let stderr = stderr_of(&mut source);
    assert!(source.wait().unwrap().success(), "{stderr}");
    assert!(
        stderr.contains("ffmpeg filters (--vf): mpdecimate"),
        "{stderr}"
    );

    // One frame per image: ffmpeg doesn't fill the gaps with copies (-fps_mode vfr),
    // and frame_id has no gaps since the source never sees the skipped frames
    assert_eq!(frames.len(), 5);
    for (i, frame) in frames.iter().enumerate() {
        assert_eq!(frame.line["frame_id"], i);
    }
    for pair in frames.windows(2) {
        assert!(pair[0].pixels != pair[1].pixels);
    }
    // Their times keep the gaps: one image per second
    for (i, frame) in frames.iter().enumerate() {
        assert_eq!(frame.line["pts_ns"], i as u64 * 1_000_000_000);
    }
    assert!(stderr.contains("5 frame(s), 0 dropped"), "{stderr}");
    assert!(!shm.path().exists());
}

#[test]
fn vf_that_resizes_is_scaled_back_to_the_arena_size() {
    require_ffmpeg!();
    let shm = ShmGuard::new("source_vf_crop");
    // The arena is sized for the probed 64x48 frames: the 32x16 crops are scaled back
    // up, so each read still gets a whole frame
    let mut source = spawn_source(
        &shm,
        &[
            "--lavfi",
            TESTSRC,
            "--frames",
            "3",
            "--vf",
            "crop=32:16:0:0",
        ],
    );
    let frames = Downstream::new(&mut source).consume_all();
    let stderr = stderr_of(&mut source);
    assert!(source.wait().unwrap().success(), "{stderr}");
    assert_eq!(frames.len(), 3, "{stderr}");
    assert_eq!(
        frames[0].line["memory"]["shape"],
        serde_json::json!([48, 64, 3])
    );
}

#[test]
fn fails_cleanly_on_a_bad_filter() {
    require_ffmpeg!();
    let shm = ShmGuard::new("source_vf_bad");
    let mut source = spawn_source(&shm, &["--lavfi", TESTSRC, "--vf", "nosuchfilter"]);
    let stderr = stderr_of(&mut source);
    assert!(!source.wait().unwrap().success());
    assert!(stderr.contains("ffmpeg failed"), "{stderr}");
    assert!(!shm.path().exists());
}

#[test]
fn blocks_when_the_pool_is_full_without_dropping_frames() {
    require_ffmpeg!();
    let shm = ShmGuard::new("source_block");
    let mut source = spawn_source(
        &shm,
        &["--lavfi", TESTSRC, "--frames", "30", "--pool-size", "2"],
    );
    let mut downstream = Downstream::new(&mut source);

    let mut ids = Vec::new();
    while let Some(frame) = downstream.next() {
        std::thread::sleep(Duration::from_millis(5)); // a slow stage
        ids.push(frame.line["frame_id"].as_u64().unwrap());
        // Not leaky by default for --lavfi, like a file
        assert_eq!(frame.line["leaky"], "no");
        downstream.release(&frame);
    }
    assert!(source.wait().unwrap().success());
    assert_eq!(ids, (0..30).collect::<Vec<_>>());
}

#[test]
fn drops_new_frames_when_the_pool_is_full_upstream() {
    drops_new_frames_when_the_pool_is_full("upstream");
}

#[test]
fn drops_new_frames_when_the_pool_is_full_downstream() {
    // The stages skip old frames themselves: the source can only drop new ones
    drops_new_frames_when_the_pool_is_full("downstream");
}

fn drops_new_frames_when_the_pool_is_full(leaky: &str) {
    require_ffmpeg!();
    let shm = ShmGuard::new(&format!("source_leaky_{leaky}"));
    let mut source = spawn_source(
        &shm,
        &[
            "--lavfi",
            TESTSRC,
            "--frames",
            "60",
            "--pool-size",
            "2",
            "--leaky",
            leaky,
        ],
    );
    let mut downstream = Downstream::new(&mut source);

    let mut ids = Vec::new();
    while let Some(frame) = downstream.next() {
        std::thread::sleep(Duration::from_millis(20)); // much slower than ffmpeg
        let id = frame.line["frame_id"].as_u64().unwrap();
        ids.push(id);
        assert_eq!(frame.line["leaky"], leaky);
        // The frames dropped before it still count in its time
        assert_eq!(frame.line["pts_ns"], id * 40_000_000, "frame {id}");
        downstream.release(&frame);
    }
    let stderr = stderr_of(&mut source);
    assert!(source.wait().unwrap().success(), "{stderr}");

    // Some frames were skipped: ids keep counting decoded frames, with gaps
    assert!(ids.len() < 60, "{ids:?}");
    assert!(ids.windows(2).all(|w| w[0] < w[1]), "{ids:?}");
    assert!(ids.iter().all(|&id| id < 60), "{ids:?}");
    let dropped = 60 - ids.len();
    assert!(
        stderr.contains(&format!("{} frame(s), {} dropped", ids.len(), dropped)),
        "{stderr}"
    );
    assert!(!shm.path().exists());
}

#[test]
fn stops_and_cleans_up_when_downstream_exits() {
    require_ffmpeg!();
    let shm = ShmGuard::new("source_downstream_exit");
    let mut source = spawn_source(
        &shm,
        &[
            "--lavfi",
            TESTSRC,
            "--pool-size",
            "4",
            "--drain-timeout",
            "0.2",
        ],
    );
    let mut downstream = Downstream::new(&mut source);
    for _ in 0..3 {
        downstream.next().unwrap(); // read, never released: a stage that crashed
    }
    drop(downstream);

    let stderr = stderr_of(&mut source);
    assert!(source.wait().unwrap().success(), "{stderr}");
    assert!(stderr.contains("downstream exited"), "{stderr}");
    assert!(stderr.contains("still held"), "{stderr}");
    assert!(!shm.path().exists(), "the arena must be removed");
}

#[test]
fn stops_when_downstream_exits_while_no_frame_comes() {
    require_ffmpeg!();
    let shm = ShmGuard::new("source_downstream_exit_still");
    // A still camera: ffmpeg decodes 25 frames a second, but the image changes every
    // 5 s, and mpdecimate drops its copies
    let still = "testsrc2=size=64x48:rate=0.2,fps=25";
    let mut source = spawn_source(
        &shm,
        &["--lavfi", still, "--realtime", "--vf", "mpdecimate"],
    );
    let mut downstream = Downstream::new(&mut source);
    let frame = downstream.next().unwrap();
    downstream.release(&frame);
    drop(downstream);

    // Long before the next image, which a write would need to find out
    let status = wait_at_most(&mut source, Duration::from_secs(3));
    let stderr = stderr_of(&mut source);
    assert!(status.success(), "{stderr}");
    assert_eq!(stderr.matches("downstream exited").count(), 1, "{stderr}");
    assert!(!shm.path().exists(), "the arena must be removed");
}

fn send_signal(child: &Child, signal: i32) {
    assert_eq!(unsafe { libc::kill(child.id() as i32, signal) }, 0);
}

#[test]
fn ctrl_c_on_the_process_group_stops_ffmpeg_gracefully() {
    use std::os::unix::process::CommandExt;
    require_ffmpeg!();
    let shm = ShmGuard::new("source_group_sigint");
    let mut source = Command::new(env!("CARGO_BIN_EXE_vpipe-source"))
        .args(["--shm", &shm.0, "--lavfi", TESTSRC, "--realtime"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0) // like a shell job: Ctrl+C signals the whole group
        .spawn()
        .unwrap();
    let mut downstream = Downstream::new(&mut source);
    let frame = downstream.next().unwrap();
    downstream.release(&frame);

    assert_eq!(unsafe { libc::killpg(source.id() as i32, libc::SIGINT) }, 0);
    downstream.consume_all();
    let stderr = stderr_of(&mut source);
    assert!(source.wait().unwrap().success(), "{stderr}");
    // ffmpeg got one signal (from us), not two: no "Immediate exit requested" errors
    assert!(!stderr.contains("Immediate exit"), "{stderr}");
    assert!(!shm.path().exists());
}

#[test]
fn a_signal_stops_the_source_cleanly() {
    require_ffmpeg!();
    for (test, signal) in [
        ("source_sigterm", libc::SIGTERM),
        ("source_sigint", libc::SIGINT),
    ] {
        let shm = ShmGuard::new(test);
        // An endless, camera-paced input: only the signal stops it
        let mut source = spawn_source(&shm, &["--lavfi", TESTSRC, "--realtime"]);
        let mut downstream = Downstream::new(&mut source);
        for _ in 0..3 {
            let frame = downstream.next().unwrap();
            downstream.release(&frame);
        }

        send_signal(&source, signal);
        let rest = downstream.consume_all(); // stdout reaches EOF
        let stderr = stderr_of(&mut source);
        assert!(source.wait().unwrap().success(), "{stderr}");
        assert!(stderr.contains("vpipe-source: stopping"), "{stderr}");
        assert!(
            stderr.contains(&format!("{} frame(s)", 3 + rest.len())),
            "{stderr}"
        );
        assert!(!stderr.contains("ffmpeg failed"), "{stderr}");
        assert!(!shm.path().exists(), "the arena must be removed");
    }
}

#[test]
fn a_second_signal_skips_the_drain() {
    require_ffmpeg!();
    let shm = ShmGuard::new("source_second_signal");
    let mut source = spawn_source(
        &shm,
        &["--lavfi", TESTSRC, "--realtime", "--drain-timeout", "60"],
    );
    let mut downstream = Downstream::new(&mut source);
    let held = downstream.next().unwrap(); // never released: the drain would wait 60 s

    send_signal(&source, libc::SIGTERM);
    downstream.consume_all(); // EOF: the source is now draining
    let start = std::time::Instant::now();
    send_signal(&source, libc::SIGTERM);

    let stderr = stderr_of(&mut source);
    assert!(source.wait().unwrap().success(), "{stderr}");
    assert!(start.elapsed() < Duration::from_secs(10));
    assert!(stderr.contains("skipping the drain"), "{stderr}");
    assert!(stderr.contains("still held"), "{stderr}");
    assert!(!shm.path().exists(), "the arena must be removed");
    drop(held);
}

#[test]
fn refuses_to_overwrite_an_existing_arena() {
    require_ffmpeg!();
    let shm = ShmGuard::new("source_existing");
    let running = ShmArena::create(&shm.0, 2, 16).unwrap();
    let slot_id = running.acquire_free_slot(0).unwrap();

    let mut source = spawn_source(&shm, &["--lavfi", TESTSRC, "--frames", "1"]);
    let stderr = stderr_of(&mut source);
    assert!(!source.wait().unwrap().success());
    assert!(stderr.contains("File exists"), "{stderr}");

    // The running pipeline's arena is untouched
    assert!(shm.path().exists());
    assert_eq!(running.ref_count(slot_id).unwrap(), 1);
}

#[test]
fn fails_cleanly_on_a_missing_file() {
    require_ffmpeg!();
    let shm = ShmGuard::new("source_missing");

    // The probe fails before any arena is created
    let mut source = spawn_source(&shm, &["--video", "/nonexistent/video.mp4"]);
    let stderr = stderr_of(&mut source);
    assert!(!source.wait().unwrap().success());
    assert!(stderr.contains("ffprobe failed"), "{stderr}");
    assert!(!shm.path().exists());

    // With an explicit size there is no probe: ffmpeg itself fails, the arena is removed
    let mut source = spawn_source(
        &shm,
        &[
            "--video",
            "/nonexistent/video.mp4",
            "--width",
            "8",
            "--height",
            "8",
        ],
    );
    let stderr = stderr_of(&mut source);
    assert!(!source.wait().unwrap().success());
    assert!(stderr.contains("ffmpeg failed"), "{stderr}");
    assert!(!shm.path().exists());
}
