//! Where the frames of one arena go: an ffplay window, or an ffmpeg recording.
//!
//! A thread per arena draws the detections and the `--draw` shapes, and writes the frames to the child's
//! stdin: raw `rgb24` frames to ffplay, and to ffmpeg a Matroska stream, which gives
//! each frame its time (`mkv`). Frames reach the thread through a one-frame mailbox,
//! so the main thread never waits for a window: when the window falls behind, the
//! newest frame replaces the one waiting (latest wins). A recording keeps every frame
//! instead: the main thread waits for the mailbox to empty.

use crate::log;
use crate::mkv::{self, Timeline};
use anyhow::{Context, Result};
use std::io::{ErrorKind, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use vpipe_cli::draw::{Image, Shape};
use vpipe_cli::protocol::Detection;

/// What to do with the frames
pub enum Mode {
    /// Show them in a window
    Show,
    /// Record them with ffmpeg to `out`, with ffmpeg's output `options` (codec,
    /// ...). Each frame keeps its time in the video (`pts_ns`): a frame without one
    /// comes `1 / fps` after the previous one
    Record {
        out: String,
        fps: f64,
        options: Vec<String>,
    },
}

/// A frame copied out of shared memory, and what to draw on it
pub struct Frame {
    pub pixels: Vec<u8>,
    pub detections: Vec<Detection>,
    /// The frame's time in the video, from its line
    pub pts_ns: Option<u64>,
}

#[derive(Default)]
struct State {
    /// The frame waiting for the writer thread
    next: Option<Frame>,
    /// Pixel buffers to reuse, so a frame isn't allocated for each line
    spare: Vec<Vec<u8>>,
    /// Frames replaced in the mailbox before the window could show them
    skipped: u64,
    /// No more frames will come (end of input)
    closed: bool,
    /// The child is gone (window closed, error): frames are no longer wanted
    stopped: bool,
}

#[derive(Default)]
struct Mailbox {
    state: Mutex<State>,
    /// Signaled whenever `next`, `closed` or `stopped` change
    changed: Condvar,
}

impl Mailbox {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The next frame to write, or `None` once the input is over
    fn take(&self) -> Option<Frame> {
        let mut state = self.lock();
        loop {
            if let Some(frame) = state.next.take() {
                self.changed.notify_all();
                return Some(frame);
            }
            if state.closed {
                return None;
            }
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn recycle(&self, pixels: Vec<u8>) {
        self.lock().spare.push(pixels);
    }

    fn stop(&self) {
        let mut state = self.lock();
        state.stopped = true;
        if let Some(frame) = state.next.take() {
            state.spare.push(frame.pixels);
        }
        self.changed.notify_all();
    }
}

pub struct Output {
    mailbox: Arc<Mailbox>,
    /// A recording keeps every frame: `send` waits for the mailbox to empty
    keep_every_frame: bool,
    /// Returns whether the child ended well
    thread: JoinHandle<bool>,
}

impl Output {
    /// Starts the child for `width` x `height` frames of the arena `name`, which
    /// draws `shapes` over every frame
    pub fn start(
        name: &str,
        width: usize,
        height: usize,
        mode: &Mode,
        shapes: &[Shape],
    ) -> Result<Self> {
        let size = format!("{width}x{height}");
        let quiet = ["-hide_banner", "-loglevel", "error"];
        let raw_input = [
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            &size,
        ];
        let mut command = match mode {
            Mode::Show => {
                let mut command = Command::new("ffplay");
                command
                    .args(quiet)
                    .args(raw_input)
                    // Frames are shown as soon as they arrive: with a high frame rate
                    // and the video as the clock, every waiting frame is late, and
                    // -framedrop skips to the newest one
                    .args(["-framerate", "1000", "-sync", "video", "-framedrop"])
                    .args(["-autoexit", "-window_title"])
                    .arg(format!("vpipe-view {name}"))
                    .args(["-i", "pipe:0"]);
                command
            }
            Mode::Record { out, options, .. } => {
                let mut command = Command::new("ffmpeg");
                command
                    // Keeps ffmpeg from reading keys on the terminal
                    .arg("-nostdin")
                    .args(quiet)
                    .args(["-f", "matroska", "-i", "pipe:0"])
                    // Each frame keeps its time. ffmpeg would otherwise give formats
                    // such as MP4 a constant frame rate, guessed from the first frames
                    // (a million fps for 1080p ones), and fill the gaps with copies.
                    // Before `options`, which can ask for that: -fps_mode cfr -r 25.
                    // `demux` keeps the input's time base: ffmpeg 6.1 deprecated its
                    // old spelling, -1, and ffmpeg 9 refuses it
                    .args(["-fps_mode", "vfr", "-enc_time_base", "demux"])
                    .args(options)
                    .arg(out);
                command
            }
        };
        let timeline = match mode {
            Mode::Show => None,
            Mode::Record { fps, .. } => Some(Timeline::new(*fps)),
        };
        let program = command.get_program().to_string_lossy().into_owned();
        let mut child = command
            .stdin(Stdio::piped())
            // stdout carries the JSONL lines: the child must not write to it
            .stdout(Stdio::null())
            .spawn()
            .with_context(|| format!("failed to start {program}"))?;
        let stdin = child.stdin.take().context("no stdin for the child")?;

        let mailbox = Arc::new(Mailbox::default());
        let label = format!("{name}: {program}");
        let thread_mailbox = Arc::clone(&mailbox);
        let shapes = shapes.to_vec();
        let thread = thread::spawn(move || {
            write_frames(
                &thread_mailbox,
                child,
                stdin,
                (width, height),
                timeline,
                &shapes,
                &label,
            )
        });
        Ok(Self {
            mailbox,
            keep_every_frame: matches!(mode, Mode::Record { .. }),
            thread,
        })
    }

    /// The child is gone: the lines of this arena only pass through now
    pub fn stopped(&self) -> bool {
        self.mailbox.lock().stopped
    }

    /// A buffer for the next frame's pixels
    pub fn buffer(&self) -> Vec<u8> {
        self.mailbox.lock().spare.pop().unwrap_or_default()
    }

    /// Hands a frame to the writer thread
    pub fn send(&self, frame: Frame) {
        let mut state = self.mailbox.lock();
        while self.keep_every_frame && state.next.is_some() && !state.stopped {
            state = self
                .mailbox
                .changed
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
        if state.stopped {
            state.spare.push(frame.pixels);
            return;
        }
        if let Some(replaced) = state.next.replace(frame) {
            state.skipped += 1;
            state.spare.push(replaced.pixels);
        }
        self.mailbox.changed.notify_all();
    }

    /// Writes the last frame, closes the child's input and waits for it. Returns the
    /// number of frames skipped, or `None` when the child failed.
    pub fn finish(self) -> Option<u64> {
        self.mailbox.lock().closed = true;
        self.mailbox.changed.notify_all();
        let ok = self.thread.join().unwrap_or(false);
        let skipped = self.mailbox.lock().skipped;
        ok.then_some(skipped)
    }
}

/// Draws and writes each frame until the input ends: its detections, then the
/// shapes over them. With a timeline, the frames go into a Matroska stream, each at
/// its time
fn write_all(
    mailbox: &Mailbox,
    stdin: &mut ChildStdin,
    (width, height): (usize, usize),
    mut timeline: Option<Timeline>,
    shapes: &[Shape],
) -> std::io::Result<()> {
    if let Some(timeline) = &timeline {
        stdin.write_all(&mkv::header(width, height, timeline.period_ns()))?;
    }
    while let Some(mut frame) = mailbox.take() {
        // The main thread checked the size against the arena
        if let Ok(mut image) = Image::new(&mut frame.pixels, width, height) {
            image.detections(&frame.detections);
            image.shapes(shapes);
        }
        let mut result = Ok(());
        if let Some(timeline) = &mut timeline {
            let time_ms = timeline.time_ms(frame.pts_ns);
            result = stdin.write_all(&mkv::frame_header(time_ms, frame.pixels.len()));
        }
        let result = result.and_then(|()| stdin.write_all(&frame.pixels));
        mailbox.recycle(frame.pixels);
        result?;
    }
    Ok(())
}

/// The writer thread: draws and writes each frame until the input ends or the child
/// goes away. Returns whether the child ended well.
fn write_frames(
    mailbox: &Mailbox,
    mut child: Child,
    mut stdin: ChildStdin,
    size: (usize, usize),
    timeline: Option<Timeline>,
    shapes: &[Shape],
    label: &str,
) -> bool {
    let written = write_all(mailbox, &mut stdin, size, timeline, shapes);
    mailbox.stop();
    // EOF for the child: ffplay -autoexit and ffmpeg then exit
    drop(stdin);
    let status = match child.wait() {
        Ok(status) => status,
        Err(e) => {
            log(&format!("{label}: {e}"));
            return false;
        }
    };

    match written {
        // ffplay exits with status 0 when its window is closed
        Err(e) if e.kind() == ErrorKind::BrokenPipe && status.success() => {
            log(&format!("{label}: closed, the lines only pass through now"));
            true
        }
        Err(e) => {
            log(&format!("{label}: failed to write a frame: {e} ({status})"));
            false
        }
        Ok(()) if !status.success() => {
            log(&format!("{label}: {status}"));
            false
        }
        Ok(()) => true,
    }
}
