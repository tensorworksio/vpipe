//! Builds the ffmpeg / ffprobe command lines that decode an input into raw RGB frames.

use anyhow::{bail, Context, Result};
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::{Command, Stdio};

/// ffmpeg input options of capture devices. AVFoundation opens cameras at 29.97 fps
/// by default, which most Mac cameras reject (they offer exactly 30): ask for 30.
#[cfg(target_os = "macos")]
const DEVICE_ARGS: &[&str] = &["-f", "avfoundation", "-framerate", "30"];
#[cfg(not(target_os = "macos"))]
const DEVICE_ARGS: &[&str] = &["-f", "v4l2"];

/// The descriptor on which ffmpeg writes one line per frame, with its time in the
/// video (`-stats_mux_pre`). The line comes before the frame's pixels on stdout
pub const TIMES_FD: i32 = 3;

/// Where the frames come from
#[derive(Debug, Clone, PartialEq)]
pub enum Input {
    /// A video file
    Video(PathBuf),
    /// An RTSP stream (pulled over TCP)
    Rtsp(String),
    /// A capture device: /dev/video0 (V4L2) on Linux, a camera index or name such as
    /// `0` (AVFoundation) on macOS
    Device(PathBuf),
    /// An ffmpeg lavfi filter graph, e.g. `testsrc2=size=640x480:rate=30` (synthetic frames)
    Lavfi(String),
}

impl Input {
    /// Live inputs produce frames at their own pace: they can't wait for a free slot
    pub fn is_live(&self) -> bool {
        matches!(self, Input::Rtsp(_) | Input::Device(_))
    }

    /// Input options and `-i <input>`, shared by ffmpeg and ffprobe
    fn args(&self) -> Vec<OsString> {
        let mut args: Vec<OsString> = Vec::new();
        match self {
            Input::Video(path) => {
                args.push("-i".into());
                args.push(path.into());
            }
            Input::Rtsp(url) => {
                args.extend(["-rtsp_transport", "tcp", "-i"].map(OsString::from));
                args.push(url.into());
            }
            Input::Device(path) => {
                args.extend(DEVICE_ARGS.iter().map(OsString::from));
                args.push("-i".into());
                args.push(path.into());
            }
            Input::Lavfi(graph) => {
                args.extend(["-f", "lavfi", "-i"].map(OsString::from));
                args.push(graph.into());
            }
        }
        args
    }
}

/// How ffmpeg should decode the input
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecodeOptions {
    /// Scale every frame to (width, height)
    pub size: Option<(u32, u32)>,
    /// Resample to this frame rate
    pub fps: Option<f64>,
    /// Extra ffmpeg video filters, run after `fps` and before the scaling. They may
    /// change the frame size (crop): set `size` too, so frames are scaled back to the
    /// arena's
    pub vf: Option<String>,
    /// Stop after this many frames
    pub frames: Option<u64>,
    /// Restart the video file when it ends
    pub loop_input: bool,
    /// Read the input at its native frame rate (`-re`), like a camera
    pub realtime: bool,
}

/// `ffmpeg` arguments that decode `input` into raw `rgb24` frames on stdout
pub fn ffmpeg_args(input: &Input, opts: &DecodeOptions) -> Vec<OsString> {
    let mut args: Vec<OsString> = ["-hide_banner", "-loglevel", "error", "-nostdin"]
        .map(OsString::from)
        .to_vec();
    if opts.realtime {
        args.push("-re".into());
    }
    if opts.loop_input {
        args.extend(["-stream_loop", "-1"].map(OsString::from));
    }
    if let Input::Video(_) = input {
        // Keep the coded orientation: ffprobe reports the coded width and height.
        // ffmpeg-only option, so it isn't part of Input::args().
        args.push("-noautorotate".into());
    }
    args.extend(input.args());
    args.extend(["-map", "0:v:0"].map(OsString::from));

    let mut filters = Vec::new();
    if let Some(fps) = opts.fps {
        filters.push(format!("fps={}", fps));
    }
    // After fps, which would fill the gaps of a filter that drops frames (mpdecimate)
    if let Some(vf) = &opts.vf {
        filters.push(vf.clone());
    }
    if let Some((width, height)) = opts.size {
        filters.push(format!("scale={}:{}", width, height));
    }
    if !filters.is_empty() {
        args.push("-vf".into());
        args.push(filters.join(",").into());
    }
    // Raw video is written at a constant frame rate by default: ffmpeg would
    // duplicate frames to fill the gaps of a variable frame rate file, or of a filter
    // that drops some (mpdecimate). Write each frame once instead: its line carries
    // its time (pts_ns)
    args.extend(["-fps_mode", "vfr"].map(OsString::from));
    if let Some(frames) = opts.frames {
        args.push("-frames:v".into());
        args.push(frames.to_string().into());
    }
    // The timestamp and time base of each frame, as it goes to the output
    args.push("-stats_mux_pre".into());
    args.push(format!("pipe:{TIMES_FD}").into());
    args.extend(["-stats_mux_pre_fmt", "{pts} {tb}"].map(OsString::from));
    args.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"].map(OsString::from));
    args
}

/// Reads a line that ffmpeg writes on `TIMES_FD`, `<pts> <num>/<den>`: the frame's
/// time in nanoseconds, or `None` when ffmpeg has no timestamp for it
pub fn parse_frame_time(line: &str) -> Option<i64> {
    let (pts, time_base) = line.trim().split_once(' ')?;
    // ffmpeg prints a missing timestamp (AV_NOPTS_VALUE) as i64::MIN
    let pts: i64 = pts.parse().ok().filter(|&pts| pts != i64::MIN)?;
    let (num, den) = time_base.split_once('/')?;
    let num: i64 = num.parse().ok()?;
    let den: i64 = den.parse().ok().filter(|&den| den > 0)?;
    let ns = i128::from(pts) * i128::from(num) * 1_000_000_000 / i128::from(den);
    i64::try_from(ns).ok()
}

/// `ffprobe` arguments that print the size of the first video stream as `WxH`
pub fn ffprobe_args(input: &Input) -> Vec<OsString> {
    let mut args: Vec<OsString> = [
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "csv=p=0:s=x",
    ]
    .map(OsString::from)
    .to_vec();
    args.extend(input.args());
    args
}

/// Parses ffprobe's `WxH` output
pub fn parse_probe_output(output: &str) -> Result<(u32, u32)> {
    let line = output
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .context("ffprobe found no video stream")?;
    let parsed = line
        .split_once('x')
        .and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?)));
    match parsed {
        Some((w, h)) if w > 0 && h > 0 => Ok((w, h)),
        _ => bail!("unexpected ffprobe output {:?}", line),
    }
}

/// Asks ffprobe for the frame size of `input`
pub fn probe_size(input: &Input) -> Result<(u32, u32)> {
    let output = Command::new("ffprobe")
        .args(ffprobe_args(input))
        .stdin(Stdio::null())
        .output()
        .context("failed to run ffprobe (is ffmpeg installed?)")?;
    if !output.status.success() {
        bail!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    parse_probe_output(&String::from_utf8_lossy(&output.stdout))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(args: Vec<OsString>) -> Vec<String> {
        args.into_iter().map(|a| a.into_string().unwrap()).collect()
    }

    const OUTPUT: [&str; 11] = [
        "-fps_mode",
        "vfr",
        "-stats_mux_pre",
        "pipe:3",
        "-stats_mux_pre_fmt",
        "{pts} {tb}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ];

    #[test]
    fn decodes_a_video_file_to_rgb24_on_stdout() {
        let args = strings(ffmpeg_args(
            &Input::Video("in.mp4".into()),
            &DecodeOptions::default(),
        ));
        let mut expected = vec![
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-noautorotate",
            "-i",
            "in.mp4",
            "-map",
            "0:v:0",
        ];
        expected.extend(OUTPUT);
        assert_eq!(args, expected);
    }

    #[test]
    fn each_input_kind_has_its_own_options() {
        let input_args = |input: Input| strings(input.args());
        assert_eq!(
            input_args(Input::Rtsp("rtsp://cam1/stream".into())),
            ["-rtsp_transport", "tcp", "-i", "rtsp://cam1/stream"]
        );
        let device: &[&str] = if cfg!(target_os = "macos") {
            &["-f", "avfoundation", "-framerate", "30", "-i", "0"]
        } else {
            &["-f", "v4l2", "-i", "0"]
        };
        assert_eq!(input_args(Input::Device("0".into())), device);
        assert_eq!(
            input_args(Input::Lavfi("testsrc2".into())),
            ["-f", "lavfi", "-i", "testsrc2"]
        );
    }

    #[test]
    fn only_rtsp_and_devices_are_live() {
        assert!(Input::Rtsp("rtsp://cam1".into()).is_live());
        assert!(Input::Device("/dev/video0".into()).is_live());
        assert!(!Input::Video("in.mp4".into()).is_live());
        assert!(!Input::Lavfi("testsrc2".into()).is_live());
    }

    #[test]
    fn decode_options_map_to_ffmpeg_flags() {
        let opts = DecodeOptions {
            size: Some((640, 480)),
            fps: Some(12.5),
            frames: Some(100),
            loop_input: true,
            realtime: true,
            ..Default::default()
        };
        let args = strings(ffmpeg_args(&Input::Video("in.mp4".into()), &opts));
        let mut expected = vec![
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-re",
            "-stream_loop",
            "-1",
            "-noautorotate",
            "-i",
            "in.mp4",
            "-map",
            "0:v:0",
            "-vf",
            "fps=12.5,scale=640:480",
        ];
        expected.extend(&OUTPUT[..2]);
        expected.extend(["-frames:v", "100"]);
        expected.extend(&OUTPUT[2..]);
        assert_eq!(args, expected);
    }

    #[test]
    fn extra_filters_run_between_fps_and_scale() {
        let opts = DecodeOptions {
            size: Some((64, 48)),
            fps: Some(10.0),
            vf: Some("mpdecimate=max=25".into()),
            ..Default::default()
        };
        let args = strings(ffmpeg_args(&Input::Rtsp("rtsp://cam1".into()), &opts));
        let tail = &args[args.len() - 13..];
        assert_eq!(tail[..2], ["-vf", "fps=10,mpdecimate=max=25,scale=64:48"]);
        assert_eq!(tail[2..], OUTPUT);
    }

    #[test]
    fn frame_times_are_read_in_nanoseconds() {
        assert_eq!(parse_frame_time("0 1/25"), Some(0));
        assert_eq!(parse_frame_time("3 1/30\n"), Some(100_000_000));
        assert_eq!(parse_frame_time("1 1/30"), Some(33_333_333));
        assert_eq!(parse_frame_time("90000 1/90000"), Some(1_000_000_000));
        assert_eq!(parse_frame_time("-2 1/10"), Some(-200_000_000));
        // A day of a 1/1000000 time base, without overflow
        assert_eq!(
            parse_frame_time("86400000000 1/1000000"),
            Some(86_400_000_000_000)
        );
        assert_eq!(parse_frame_time("-9223372036854775808 1/25"), None);
        assert_eq!(parse_frame_time("12 1/0"), None);
        assert_eq!(parse_frame_time("12"), None);
        assert_eq!(parse_frame_time("a 1/25"), None);
        assert_eq!(parse_frame_time(""), None);
    }

    #[test]
    fn ffprobe_reads_the_same_input() {
        let args = strings(ffprobe_args(&Input::Lavfi("testsrc2".into())));
        assert_eq!(&args[..2], ["-v", "error"]);
        assert_eq!(&args[args.len() - 4..], ["-f", "lavfi", "-i", "testsrc2"]);

        // ffprobe rejects ffmpeg-only options such as -noautorotate
        let args = strings(ffprobe_args(&Input::Video("in.mp4".into())));
        assert_eq!(&args[args.len() - 2..], ["-i", "in.mp4"]);
        assert!(!args.contains(&"-noautorotate".to_string()));
    }

    #[test]
    fn parses_the_probed_size() {
        assert_eq!(parse_probe_output("1920x1080\n").unwrap(), (1920, 1080));
        assert_eq!(parse_probe_output("\n 64x48 \n").unwrap(), (64, 48));
        assert!(parse_probe_output("").is_err());
        assert!(parse_probe_output("1920\n").is_err());
        assert!(parse_probe_output("0x1080\n").is_err());
        assert!(parse_probe_output("axb\n").is_err());
    }
}
