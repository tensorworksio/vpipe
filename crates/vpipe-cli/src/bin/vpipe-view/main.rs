//! vpipe-view: passes JSONL lines through unchanged and shows their frames, with the
//! detections drawn on them, in an ffplay window per arena (or records them with
//! ffmpeg).

mod output;

use anyhow::{bail, ensure, Context, Result};
use clap::Parser;
use libvpipe_shm::ShmArena;
use output::{Frame, Mode, Output};
use serde_json::Value;
use std::collections::HashMap;
use std::io::{self, BufRead, ErrorKind, Write};
use std::process::ExitCode;
use vpipe_cli::protocol;

#[derive(Parser, Debug)]
#[command(
    name = "vpipe-view",
    version,
    about = "Pass JSONL lines through unchanged and show their frames, with the \
             detections drawn on them, in an ffplay window (or record them with ffmpeg)"
)]
struct Args {
    /// Record the frames to this file (or URL) with ffmpeg, instead of showing them.
    /// Every frame is recorded, so a slow encoder slows the pipeline down
    #[arg(long, value_name = "OUTPUT")]
    out: Option<String>,

    /// Frame rate of the recording
    #[arg(long, default_value = "25", requires = "out", value_parser = parse_fps)]
    fps: f64,

    /// Options of ffmpeg's output, placed before OUTPUT, e.g.
    /// `-- -c:v libx264 -pix_fmt yuv420p`
    #[arg(last = true, requires = "out", value_name = "FFMPEG_OPTIONS")]
    ffmpeg_options: Vec<String>,
}

fn parse_fps(s: &str) -> Result<f64, String> {
    let fps: f64 = s.parse().map_err(|e| format!("{e}"))?;
    if !fps.is_finite() || fps <= 0.0 {
        return Err("must be a positive number".into());
    }
    Ok(fps)
}

/// Prints one line on stderr in a single write, so lines of stages that print at the
/// same time don't mix
fn log(message: &str) {
    let _ = io::stderr().write_all(format!("vpipe-view: {message}\n").as_bytes());
}

/// The arena of a pipeline, and where its frames go
struct View {
    arena: ShmArena,
    /// `[height, width, channels]` of every frame
    shape: [usize; 3],
    output: Output,
}

/// Every arena seen, with `None` for the ones whose output couldn't start: their
/// lines only pass through
type Views = HashMap<String, Option<View>>;

/// Detections that can't be drawn. A stage that writes them usually does so on every
/// frame, so only the first one is reported, and the total at the end.
#[derive(Default)]
struct Invalid(u64);

impl Invalid {
    fn report(&mut self, line_no: usize, error: impl std::fmt::Display) {
        if self.0 == 0 {
            log(&format!(
                "line {line_no}: {error}; not drawn (only the first one is reported)"
            ));
        }
        self.0 += 1;
    }
}

/// `memory.shape`, which must be an RGB `[height, width, 3]`
fn rgb_shape(memory: &Value) -> Result<[usize; 3]> {
    let shape = memory
        .get("shape")
        .and_then(Value::as_array)
        .and_then(|shape| {
            shape
                .iter()
                .map(|n| n.as_u64().and_then(|n| usize::try_from(n).ok()))
                .collect::<Option<Vec<_>>>()
        })
        .and_then(|shape| <[usize; 3]>::try_from(shape).ok())
        .context("memory.shape must be [height, width, channels]")?;
    ensure!(shape[2] == 3, "memory.shape {shape:?} isn't RGB");
    Ok(shape)
}

fn start(name: &str, shape: [usize; 3], mode: &Mode, views: &Views) -> Result<View> {
    if matches!(mode, Mode::Record { .. }) && views.values().any(Option::is_some) {
        bail!("--out records one arena only");
    }
    let arena = ShmArena::open(name)?;
    let [height, width, channels] = shape;
    let bytes = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(channels));
    ensure!(
        bytes == Some(arena.frame_bytes()),
        "memory.shape {shape:?} doesn't match the {} bytes of each slot",
        arena.frame_bytes()
    );
    let output = Output::start(name, width, height, mode)?;
    Ok(View {
        arena,
        shape,
        output,
    })
}

/// Copies the frame of a line, with its detections, before the line is passed on:
/// after that, the sink can release the slot and the source refill it. Returns the
/// arena and the frame, or `None` when the line has no frame to show.
fn capture(
    views: &mut Views,
    mode: &Mode,
    invalid: &mut Invalid,
    line_no: usize,
    line: &[u8],
) -> Result<Option<(String, Frame)>> {
    let meta: Value = serde_json::from_slice(line).context("invalid JSON")?;
    let Some(memory) = meta.get("memory") else {
        return Ok(None);
    };
    let name = memory
        .get("shm_name")
        .and_then(Value::as_str)
        .context("memory.shm_name is missing or not a string")?;
    let slot_id = memory
        .get("slot_id")
        .and_then(Value::as_u64)
        .context("memory.slot_id is missing or not an unsigned integer")?;
    let shape = rgb_shape(memory)?;

    if !views.contains_key(name) {
        let view = match start(name, shape, mode, views) {
            Ok(view) => Some(view),
            Err(e) => {
                log(&format!("{name}: {e:#}; its lines only pass through"));
                None
            }
        };
        views.insert(name.to_string(), view);
    }
    let Some(view) = views.get(name).and_then(Option::as_ref) else {
        return Ok(None);
    };
    if view.output.stopped() {
        return Ok(None);
    }
    ensure!(
        shape == view.shape,
        "memory.shape {shape:?} differs from the first frame of {name}, {:?}",
        view.shape
    );

    let slot = view.arena.payload_ptr(usize::try_from(slot_id)?)?;
    // SAFETY: the line holds a reference to the slot, which the source doesn't write
    // to until the sink releases it, and the sink only sees the line after this copy
    let pixels = unsafe { std::slice::from_raw_parts(slot, view.arena.frame_bytes()) };
    let mut copy = view.output.buffer();
    copy.clear();
    copy.extend_from_slice(pixels);

    let mut detections = Vec::new();
    match protocol::detections(&meta) {
        Ok(entries) => {
            for (index, entry) in entries.into_iter().enumerate() {
                match entry {
                    Ok(detection) => detections.push(detection),
                    Err(e) => invalid.report(line_no, format!("detections[{index}]: {e:#}")),
                }
            }
        }
        Err(e) => invalid.report(line_no, format!("{e:#}")),
    }
    Ok(Some((
        name.to_string(),
        Frame {
            pixels: copy,
            detections,
        },
    )))
}

/// Copies stdin to stdout line by line, and sends each frame to its output
fn pass_through(views: &mut Views, mode: &Mode, invalid: &mut Invalid) -> io::Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    for (index, line) in stdin.lock().split(b'\n').enumerate() {
        let mut line = line?;
        let frame = if line.iter().all(u8::is_ascii_whitespace) {
            None
        } else {
            capture(views, mode, invalid, index + 1, &line).unwrap_or_else(|e| {
                // The line still goes on: a later stage releases its slot
                log(&format!("line {}: {e:#}", index + 1));
                None
            })
        };

        // Passed on byte for byte, in one write
        line.push(b'\n');
        stdout.write_all(&line)?;
        stdout.flush()?;

        if let Some((name, frame)) = frame {
            if let Some(Some(view)) = views.get(name.as_str()) {
                view.output.send(frame);
            }
        }
    }
    Ok(())
}

fn run(args: Args) -> Result<ExitCode> {
    let mode = match args.out {
        Some(out) => Mode::Record {
            out,
            fps: args.fps,
            options: args.ffmpeg_options,
        },
        None => Mode::Show,
    };
    let mut views = Views::new();
    let mut invalid = Invalid::default();
    let result = pass_through(&mut views, &mode, &mut invalid);
    if invalid.0 > 0 {
        log(&format!("{} invalid detection(s) not drawn", invalid.0));
    }

    let mut failed = false;
    for (name, view) in views {
        let Some(view) = view else {
            failed = true;
            continue;
        };
        match view.output.finish() {
            Some(0) => {}
            Some(skipped) => log(&format!(
                "{name}: {skipped} frame(s) skipped, the window was behind"
            )),
            None => failed = true,
        }
    }

    match result {
        Ok(()) => Ok(if failed {
            ExitCode::FAILURE
        } else {
            ExitCode::SUCCESS
        }),
        Err(e) if e.kind() == ErrorKind::BrokenPipe => {
            log("stdout closed by the next stage, stopping");
            Ok(ExitCode::FAILURE)
        }
        Err(e) => Err(e).context("failed to pass the lines through"),
    }
}

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(code) => code,
        Err(e) => {
            log(&format!("{e:#}"));
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn fps_must_be_positive() {
        assert_eq!(parse_fps("12.5"), Ok(12.5));
        assert!(parse_fps("0").is_err());
        assert!(parse_fps("-1").is_err());
        assert!(parse_fps("inf").is_err());
        assert!(parse_fps("fast").is_err());
    }

    #[test]
    fn frames_must_be_rgb() {
        assert_eq!(
            rgb_shape(&json!({"shape": [48, 64, 3]})).unwrap(),
            [48, 64, 3]
        );
        for shape in [
            json!([48, 64, 4]),
            json!([48, 64]),
            json!("48x64x3"),
            json!(null),
        ] {
            assert!(rgb_shape(&json!({ "shape": shape })).is_err(), "{shape}");
        }
    }

    #[test]
    fn recording_options_need_an_output() {
        assert!(Args::try_parse_from(["vpipe-view", "--fps", "10"]).is_err());
        assert!(Args::try_parse_from(["vpipe-view", "--", "-c:v", "ffv1"]).is_err());
        let args =
            Args::try_parse_from(["vpipe-view", "--out", "a.mkv", "--", "-c:v", "ffv1"]).unwrap();
        assert_eq!(args.out.as_deref(), Some("a.mkv"));
        assert_eq!(args.fps, 25.0);
        assert_eq!(args.ffmpeg_options, ["-c:v", "ffv1"]);
    }
}
