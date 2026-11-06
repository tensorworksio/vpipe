//! vpipe-source: decodes a video (file, RTSP, webcam, lavfi) with ffmpeg into the
//! shared-memory ring buffer, and prints one JSON line per frame.

mod ffmpeg;

use anyhow::{Context, Result};
use clap::Parser;
use ffmpeg::{DecodeOptions, Input};
use libvpipe_shm::{FrameMeta, ShmArena, VPIPE_VERSION};
use serde::Serialize;
use std::fs::File;
use std::io::{self, ErrorKind, LineWriter, Read, Write};
use std::os::fd::FromRawFd;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::PathBuf;
use std::process::{Child, Command, ExitCode, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const CHANNELS: u32 = 3;

/// Filters of live inputs without --vf: a camera filming a still scene sends the same
/// image again and again, and the stages would run their models on every copy
const LIVE_VF: &str = "mpdecimate";

/// Exit code of ffmpeg when it stops on SIGINT / SIGTERM
const FFMPEG_SIGNALED: i32 = 255;

/// Set by the first SIGINT / SIGTERM / SIGHUP: stop decoding, then drain and clean up
static STOP: AtomicBool = AtomicBool::new(false);
/// Set by a second signal: skip the drain
static ABORT: AtomicBool = AtomicBool::new(false);
/// PID of the running ffmpeg (0 when there is none), for the signal handler
static FFMPEG_PID: AtomicI32 = AtomicI32::new(0);

fn stopping() -> bool {
    STOP.load(Ordering::SeqCst)
}

fn on_signal() {
    if STOP.swap(true, Ordering::SeqCst) {
        ABORT.store(true, Ordering::SeqCst);
        eprintln!("vpipe-source: second signal, skipping the drain");
        return;
    }
    eprintln!("vpipe-source: stopping");
    // Unblocks the frame read: ffmpeg exits, the pipe reaches EOF
    let pid = FFMPEG_PID.load(Ordering::SeqCst);
    if pid > 0 {
        unsafe { libc::kill(pid, libc::SIGTERM) };
    }
}

/// ffmpeg was stopped by a signal (ours, or the terminal's Ctrl+C) rather than failing
fn interrupted(status: ExitStatus) -> bool {
    status.signal().is_some() || status.code() == Some(FFMPEG_SIGNALED)
}

#[derive(Parser, Debug)]
#[command(
    name = "vpipe-source",
    version,
    about = "Decode a video into shared memory and print one JSON line per frame"
)]
struct Args {
    #[command(flatten)]
    input: InputArgs,

    /// Scale frames to this width (needs --height). Default: the input's size
    #[arg(long, requires = "height")]
    width: Option<u32>,

    /// Scale frames to this height (needs --width)
    #[arg(long, requires = "width")]
    height: Option<u32>,

    /// Resample to this frame rate
    #[arg(long)]
    fps: Option<f64>,

    /// Extra ffmpeg video filters (ffmpeg's -vf syntax), run after --fps and before
    /// scaling, e.g. mpdecimate to skip the frames that barely change. Frames still
    /// come out at --width x --height, or the input's size. Default: mpdecimate for
    /// --rtsp and --device, none otherwise; --vf '' turns it off
    #[arg(long, value_name = "FILTERS")]
    vf: Option<String>,

    /// Stop after this many frames
    #[arg(long)]
    frames: Option<u64>,

    /// Restart the video file when it ends
    // `requires = "video"` is ignored for an arg of a required group: list the others
    #[arg(long = "loop", conflicts_with_all = ["rtsp", "device", "lavfi"])]
    loop_input: bool,

    /// Read the input at its native frame rate, like a camera
    #[arg(long, conflicts_with_all = ["rtsp", "device"])]
    realtime: bool,

    /// Arena name (a file in /dev/shm on Linux, $TMPDIR on macOS). Default: /vpipe_src_<pid>
    #[arg(long)]
    shm: Option<String>,

    /// Number of frame slots in the arena
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(1..))]
    pool_size: u32,

    /// On exit, give up waiting for the pipeline to release its slots after this many
    /// seconds without progress, then remove the arena anyway
    #[arg(long, default_value_t = 2.0)]
    drain_timeout: f64,

    /// Which frames give way when the pipeline is slower than the input, named like
    /// GStreamer's queue: none, the source waits (no); the new ones (upstream); or
    /// the old ones, so the stages work on the freshest frame (downstream). Default:
    /// downstream for --rtsp and --device, no otherwise
    #[arg(long, value_enum)]
    leaky: Option<Leaky>,
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum Leaky {
    /// Wait for a free slot: every frame is processed, in order (files)
    No,
    /// Drop the new frames while every slot is busy: the frames already waiting are
    /// processed first (oldest first)
    Upstream,
    /// Let the stages skip a waiting frame when a newer one of this source waits too,
    /// so they work on the freshest frame (live cameras). The source drops the new
    /// frames, like upstream, when every slot is still busy
    Downstream,
}

impl Leaky {
    fn resolve(arg: Option<Leaky>, input: &Input) -> Leaky {
        arg.unwrap_or(if input.is_live() {
            Leaky::Downstream
        } else {
            Leaky::No
        })
    }

    /// Its name, as written in the `leaky` field of each line
    fn as_str(self) -> &'static str {
        match self {
            Leaky::No => "no",
            Leaky::Upstream => "upstream",
            Leaky::Downstream => "downstream",
        }
    }
}

#[derive(clap::Args, Debug)]
#[group(required = true, multiple = false)]
struct InputArgs {
    /// Video file
    #[arg(long)]
    video: Option<PathBuf>,

    /// RTSP stream URL
    #[arg(long)]
    rtsp: Option<String>,

    /// Capture device: /dev/video0 (V4L2) on Linux, a camera index or name such as 0
    /// (AVFoundation) on macOS
    #[arg(long)]
    device: Option<PathBuf>,

    /// ffmpeg lavfi graph (synthetic frames), e.g. testsrc2=size=640x480:rate=30
    #[arg(long)]
    lavfi: Option<String>,
}

/// The ffmpeg filters to run: those of --vf, `LIVE_VF` for a live input without it.
/// `--vf ''` means none
fn resolve_vf(arg: Option<String>, input: &Input) -> Option<String> {
    match arg {
        Some(vf) if vf.trim().is_empty() => None,
        Some(vf) => Some(vf),
        // Files and lavfi wait for the pipeline (--leaky no): every frame is processed
        None if input.is_live() => Some(LIVE_VF.into()),
        None => None,
    }
}

impl InputArgs {
    fn into_input(self) -> Input {
        match self {
            InputArgs { video: Some(p), .. } => Input::Video(p),
            InputArgs { rtsp: Some(u), .. } => Input::Rtsp(u),
            InputArgs {
                device: Some(p), ..
            } => Input::Device(p),
            InputArgs { lavfi: Some(g), .. } => Input::Lavfi(g),
            _ => unreachable!("clap requires exactly one input"),
        }
    }
}

/// One JSON line (see the message format in crates/vpipe-cli/README.md)
#[derive(Serialize)]
struct Line<'a> {
    vpipe_version: &'static str,
    frame_id: u64,
    timestamp_ns: u64,
    leaky: &'static str,
    memory: Memory<'a>,
}

#[derive(Serialize)]
struct Memory<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    shm_name: &'a str,
    num_slots: usize,
    slot_id: usize,
    shape: [u32; 3],
    dtype: &'static str,
    layout: &'static str,
    color: &'static str,
}

/// Removes the arena when dropped, so it's unlinked on every exit path (panics too)
struct Unlink<'a>(&'a ShmArena);

impl Drop for Unlink<'_> {
    fn drop(&mut self) {
        if let Err(e) = self.0.unlink() {
            eprintln!("vpipe-source: {:#}", e);
        }
    }
}

#[derive(Debug, Default)]
struct Stats {
    frames: u64,
    dropped: u64,
    /// ffmpeg ended by itself (end of input or error), rather than being stopped by us
    input_ended: bool,
}

enum ReadResult {
    Frame,
    Eof,
    Truncated(usize),
}

/// Fills `buf` with one frame from ffmpeg
fn read_frame(pipe: &mut impl Read, buf: &mut [u8]) -> io::Result<ReadResult> {
    let mut filled = 0;
    while filled < buf.len() {
        match pipe.read(&mut buf[filled..]) {
            Ok(0) if filled == 0 => return Ok(ReadResult::Eof),
            Ok(0) => return Ok(ReadResult::Truncated(filled)),
            Ok(n) => filled += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(ReadResult::Frame)
}

fn human_bytes(bytes: usize) -> String {
    match bytes {
        b if b >= 1 << 30 => format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64),
        b if b >= 1 << 20 => format!("{:.1} MiB", b as f64 / (1u64 << 20) as f64),
        b => format!("{:.1} KiB", b as f64 / 1024.0),
    }
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

/// True once the process reading our stdout has exited. Only detectable when stdout
/// is a pipe.
fn downstream_closed() -> bool {
    reader_closed(libc::STDOUT_FILENO)
}

/// True when `fd` is the write end of a pipe whose read end is closed: it reports
/// POLLERR (Linux) or POLLHUP (macOS). macOS only reports it when POLLOUT is requested.
fn reader_closed(fd: libc::c_int) -> bool {
    let mut fds = libc::pollfd {
        fd,
        events: libc::POLLOUT,
        revents: 0,
    };
    let ready = unsafe { libc::poll(&mut fds, 1, 0) };
    ready > 0 && fds.revents & (libc::POLLERR | libc::POLLHUP) != 0
}

/// Claims the next free slot, scanning from `hint` so slots are used round-robin
fn try_acquire(arena: &ShmArena, hint: &mut usize) -> Option<usize> {
    let slot = arena.acquire_free_slot(*hint)?;
    *hint = slot + 1;
    Some(slot)
}

/// Waits for a free slot (backpressure). `None` if downstream exited or a signal
/// arrived meanwhile.
fn wait_for_slot(arena: &ShmArena, hint: &mut usize) -> Option<usize> {
    let mut backoff = Duration::from_micros(50);
    loop {
        if let Some(slot) = try_acquire(arena, hint) {
            return Some(slot);
        }
        if downstream_closed() || stopping() {
            return None;
        }
        std::thread::sleep(backoff);
        backoff = (backoff * 2).min(Duration::from_millis(2));
    }
}

/// Decodes frames into the arena and prints their JSON lines until the input ends
fn stream(
    arena: &ShmArena,
    ffmpeg: &mut Child,
    out: &mut impl Write,
    shape: [u32; 3],
    leaky: Leaky,
) -> Result<Stats> {
    let mut pipe = ffmpeg.stdout.take().context("ffmpeg has no stdout")?;
    let mut stats = Stats::default();
    let mut hint = 0;
    let mut frame_id = 0u64;
    // A leaky source reads the frames it drops here, to keep ffmpeg decoding at the
    // input's pace
    let mut scratch = Vec::new();

    loop {
        if stopping() {
            break;
        }
        let acquired = match leaky {
            Leaky::No => wait_for_slot(arena, &mut hint),
            Leaky::Upstream | Leaky::Downstream => match try_acquire(arena, &mut hint) {
                Some(slot) => Some(slot),
                None if downstream_closed() => None,
                None => {
                    if stats.dropped == 0 {
                        eprintln!("vpipe-source: every slot is busy, dropping frames");
                    }
                    scratch.resize(arena.frame_bytes(), 0);
                    match read_frame(&mut pipe, &mut scratch)
                        .context("failed to read from ffmpeg")?
                    {
                        ReadResult::Frame => {
                            stats.dropped += 1;
                            frame_id += 1;
                            continue;
                        }
                        ReadResult::Eof | ReadResult::Truncated(_) => {
                            stats.input_ended = true;
                            break;
                        }
                    }
                }
            },
        };
        let Some(slot) = acquired else {
            if !stopping() {
                eprintln!("vpipe-source: downstream exited, stopping");
            }
            break;
        };
        // We own the slot: it was just acquired and isn't published yet
        let pixels = unsafe { arena.payload_mut(slot)? };
        match read_frame(&mut pipe, pixels).context("failed to read from ffmpeg")? {
            ReadResult::Frame => {}
            ReadResult::Eof => {
                arena.release_slot(slot)?;
                stats.input_ended = true;
                break;
            }
            ReadResult::Truncated(n) => {
                eprintln!(
                    "vpipe-source: ffmpeg stopped in the middle of a frame ({} bytes)",
                    n
                );
                arena.release_slot(slot)?;
                stats.input_ended = true;
                break;
            }
        }

        let timestamp_ns = now_ns();
        let meta = FrameMeta {
            width: shape[1],
            height: shape[0],
            channels: shape[2],
            frame_id,
            timestamp_ns,
        };
        arena.write_frame_meta(slot, &meta)?;

        let line = Line {
            vpipe_version: VPIPE_VERSION,
            frame_id,
            timestamp_ns,
            leaky: leaky.as_str(),
            memory: Memory {
                kind: "posix_shm",
                shm_name: arena.shm_name(),
                num_slots: arena.num_slots(),
                slot_id: slot,
                shape,
                dtype: "uint8",
                layout: "HWC",
                color: "RGB",
            },
        };
        let mut json = serde_json::to_vec(&line)?;
        json.push(b'\n');
        if let Err(e) = out.write_all(&json) {
            // The line never reached downstream: the slot is still ours to release
            arena.release_slot(slot)?;
            if e.kind() == ErrorKind::BrokenPipe {
                eprintln!("vpipe-source: downstream exited, stopping");
                break;
            }
            return Err(e).context("failed to write to stdout");
        }
        stats.frames += 1;
        frame_id += 1;
    }
    Ok(stats)
}

/// Waits until every slot is free again. Gives up after `timeout` without progress,
/// or right away on a second signal.
fn drain(arena: &ShmArena, timeout: Duration) {
    let held = || {
        (0..arena.num_slots())
            .filter(|&slot| arena.ref_count(slot).unwrap_or(0) > 0)
            .count()
    };
    let mut last = held();
    let mut last_progress = Instant::now();
    while last > 0 {
        if ABORT.load(Ordering::SeqCst) {
            eprintln!(
                "vpipe-source: {} slot(s) still held, removing the arena anyway",
                last
            );
            return;
        }
        if last_progress.elapsed() >= timeout {
            eprintln!(
                "vpipe-source: {} slot(s) still held after {:.1}s without progress, removing the arena anyway",
                last,
                timeout.as_secs_f64()
            );
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
        let now = held();
        if now < last {
            last_progress = Instant::now();
        }
        last = now;
    }
}

fn run(args: Args) -> Result<()> {
    ctrlc::set_handler(on_signal).context("failed to install the signal handler")?;
    let input = args.input.into_input();
    let mut opts = DecodeOptions {
        size: args.width.zip(args.height),
        fps: args.fps,
        vf: resolve_vf(args.vf, &input),
        frames: args.frames,
        loop_input: args.loop_input,
        realtime: args.realtime,
    };
    let drain_timeout = Duration::try_from_secs_f64(args.drain_timeout)
        .context("--drain-timeout must be a positive number of seconds")?;
    let leaky = Leaky::resolve(args.leaky, &input);

    let (width, height) = match opts.size {
        Some(size) => size,
        None => ffmpeg::probe_size(&input)?,
    };
    if opts.vf.is_some() {
        // The filters may change the size (crop, pad): scale back to the arena's
        opts.size = Some((width, height));
    }
    let shape = [height, width, CHANNELS];
    let frame_bytes = (width as usize) * (height as usize) * (CHANNELS as usize);

    let name = args
        .shm
        .unwrap_or_else(|| format!("/vpipe_src_{}", std::process::id()));
    let arena = ShmArena::create_new(&name, args.pool_size as usize, frame_bytes)?;
    let _unlink = Unlink(&arena);
    eprintln!(
        "vpipe-source: {}x{} frames into {} ({} slots, {})",
        width,
        height,
        name,
        arena.num_slots(),
        human_bytes(arena.num_slots() * arena.slot_stride())
    );
    if let Some(vf) = &opts.vf {
        eprintln!("vpipe-source: ffmpeg filters (--vf): {}", vf);
    }

    let mut ffmpeg = Command::new("ffmpeg")
        .args(ffmpeg::ffmpeg_args(&input, &opts))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        // Own process group: Ctrl+C in the terminal reaches only us, and ffmpeg gets a
        // single SIGTERM from on_signal. A second signal makes ffmpeg abort noisily.
        .process_group(0)
        .spawn()
        .context("failed to start ffmpeg (is it installed?)")?;
    FFMPEG_PID.store(ffmpeg.id() as i32, Ordering::SeqCst);
    if stopping() {
        // A signal arrived before ffmpeg existed
        let _ = ffmpeg.kill();
    }

    // Owns fd 1 so it can be closed before draining: stages that wait for EOF (batching
    // plugins, the sink) can then finish and release their last slots
    let mut out = LineWriter::new(unsafe { File::from_raw_fd(libc::STDOUT_FILENO) });
    let streamed = stream(&arena, &mut ffmpeg, &mut out, shape, leaky);
    drop(out);

    let input_ended = streamed.as_ref().is_ok_and(|s| s.input_ended);
    if !input_ended {
        // We stopped first (downstream exited, signal, error): stop ffmpeg too
        let _ = ffmpeg.kill();
    }
    // Not a valid PID once ffmpeg is reaped: the handler must not signal it any more
    FFMPEG_PID.store(0, Ordering::SeqCst);
    let status = ffmpeg.wait().context("failed to wait for ffmpeg")?;

    drain(&arena, drain_timeout);
    let stats = streamed?;
    eprintln!(
        "vpipe-source: {} frame(s), {} dropped",
        stats.frames, stats.dropped
    );
    if input_ended && !status.success() && !stopping() && !interrupted(status) {
        anyhow::bail!("ffmpeg failed ({})", status);
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("vpipe-source: {:#}", e);
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_frame_reports_eof_and_truncation() {
        let mut buf = [0u8; 4];
        let mut full: &[u8] = &[1, 2, 3, 4, 5, 6];
        assert!(matches!(
            read_frame(&mut full, &mut buf).unwrap(),
            ReadResult::Frame
        ));
        assert_eq!(buf, [1, 2, 3, 4]);
        assert!(matches!(
            read_frame(&mut full, &mut buf).unwrap(),
            ReadResult::Truncated(2)
        ));
        assert!(matches!(
            read_frame(&mut full, &mut buf).unwrap(),
            ReadResult::Eof
        ));
    }

    #[test]
    fn leaky_defaults_to_downstream_for_live_inputs_only() {
        let rtsp = Input::Rtsp("rtsp://cam1".into());
        let video = Input::Video("in.mp4".into());
        assert_eq!(Leaky::resolve(None, &rtsp), Leaky::Downstream);
        assert_eq!(
            Leaky::resolve(None, &Input::Device("/dev/video0".into())),
            Leaky::Downstream
        );
        assert_eq!(Leaky::resolve(None, &video), Leaky::No);
        assert_eq!(
            Leaky::resolve(None, &Input::Lavfi("testsrc2".into())),
            Leaky::No
        );
        assert_eq!(Leaky::resolve(Some(Leaky::No), &rtsp), Leaky::No);
        assert_eq!(
            Leaky::resolve(Some(Leaky::Upstream), &video),
            Leaky::Upstream
        );
        assert_eq!(Leaky::Downstream.as_str(), "downstream");
    }

    #[test]
    fn vf_defaults_to_mpdecimate_for_live_inputs_only() {
        let rtsp = Input::Rtsp("rtsp://cam1".into());
        let video = Input::Video("in.mp4".into());
        let mpdecimate = Some("mpdecimate".to_string());
        assert_eq!(resolve_vf(None, &rtsp), mpdecimate);
        assert_eq!(
            resolve_vf(None, &Input::Device("/dev/video0".into())),
            mpdecimate
        );
        assert_eq!(resolve_vf(None, &video), None);
        assert_eq!(resolve_vf(None, &Input::Lavfi("testsrc2".into())), None);

        // --vf replaces the default, and --vf '' turns it off
        assert_eq!(
            resolve_vf(Some("hqdn3d".into()), &rtsp),
            Some("hqdn3d".into())
        );
        assert_eq!(resolve_vf(Some("".into()), &rtsp), None);
        assert_eq!(resolve_vf(Some(" ".into()), &rtsp), None);
        assert_eq!(resolve_vf(Some("mpdecimate".into()), &video), mpdecimate);
    }

    #[test]
    fn signaled_ffmpeg_is_not_a_failure() {
        assert!(interrupted(ExitStatus::from_raw(255 << 8))); // exit(255)
        assert!(interrupted(ExitStatus::from_raw(libc::SIGKILL))); // killed
        assert!(!interrupted(ExitStatus::from_raw(254 << 8))); // missing input
        assert!(!interrupted(ExitStatus::from_raw(1 << 8)));
    }

    #[test]
    fn reader_closed_detects_a_widowed_pipe() {
        let mut fds = [0; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let [read_end, write_end] = fds;
        assert!(!reader_closed(write_end));
        unsafe { libc::close(read_end) };
        assert!(reader_closed(write_end));
        unsafe { libc::close(write_end) };
    }

    #[test]
    fn human_bytes_picks_a_unit() {
        assert_eq!(human_bytes(12_544), "12.2 KiB");
        assert_eq!(human_bytes(16 * 6_220_864), "94.9 MiB");
        assert_eq!(human_bytes(3 << 30), "3.0 GiB");
    }

    #[test]
    fn exactly_one_input_is_required() {
        assert!(Args::try_parse_from(["vpipe-source"]).is_err());
        assert!(
            Args::try_parse_from(["vpipe-source", "--video", "a.mp4", "--lavfi", "x"]).is_err()
        );
        let args = Args::try_parse_from(["vpipe-source", "--lavfi", "testsrc2"]).unwrap();
        assert_eq!(args.input.into_input(), Input::Lavfi("testsrc2".into()));
    }

    #[test]
    fn flag_combinations_are_checked() {
        let parse = |extra: &[&str]| {
            let mut argv = vec!["vpipe-source", "--rtsp", "rtsp://cam1"];
            argv.extend(extra);
            Args::try_parse_from(argv)
        };
        assert!(parse(&["--width", "640"]).is_err());
        assert!(parse(&["--loop"]).is_err());
        assert!(parse(&["--realtime"]).is_err());
        assert!(parse(&["--pool-size", "0"]).is_err());
        assert!(parse(&["--width", "640", "--height", "480"]).is_ok());
        let args = parse(&["--vf", "mpdecimate=max=25"]).unwrap();
        assert_eq!(args.vf.as_deref(), Some("mpdecimate=max=25"));
    }
}
