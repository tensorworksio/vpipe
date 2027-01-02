//! vpipe-probe: passes JSONL lines through unchanged and reports on stderr the frame
//! rate, latency, dropped frames and pool occupancy at its place in a pipeline.

use anyhow::{Context, Result};
use clap::Parser;
use libvpipe_shm::ShmArena;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{self, BufRead, ErrorKind, IsTerminal, Write};
use std::process::ExitCode;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use vpipe_cli::describe::{self, Role};
use vpipe_cli::pipe::{exit_for_closed_stdout, watch_stdout};

#[derive(Parser, Debug)]
#[command(
    name = "vpipe-probe",
    version = vpipe_cli::long_version(),
    about = "Pass JSONL lines through unchanged and report the frame rate, latency, \
             dropped frames and pool occupancy on stderr"
)]
struct Args {
    /// Name shown in the reports, to tell the vpipe-probe of one pipeline apart
    #[arg(long)]
    name: Option<String>,

    /// Seconds between two reports
    #[arg(long, default_value = "1", value_parser = parse_interval)]
    interval: Duration,

    /// Write the reports as JSON lines
    #[arg(long)]
    json: bool,
}

fn parse_interval(s: &str) -> Result<Duration, String> {
    let secs: f64 = s.parse().map_err(|e| format!("{e}"))?;
    if secs.is_nan() || secs <= 0.0 {
        return Err("must be a positive number of seconds".into());
    }
    Duration::try_from_secs_f64(secs).map_err(|e| e.to_string())
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

fn ns_to_ms(ns: u64) -> f64 {
    round2(ns as f64 / 1e6)
}

/// Formats a duration in nanoseconds as milliseconds, with a decimal below 10 ms
fn ms(ns: u64) -> String {
    let ms = ns as f64 / 1e6;
    if ms < 10.0 {
        format!("{ms:.1} ms")
    } else {
        format!("{ms:.0} ms")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum SummaryReason {
    Eof,
    Signal,
    Downstream,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct PoolOccupancy {
    busy: usize,
    slots: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ReportLatency {
    p50: f64,
    max: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SummaryLatency {
    mean: f64,
    max: f64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Totals {
    lines: u64,
    dropped: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum JsonEvent {
    FirstLine {
        probe: Option<String>,
        t_ns: u64,
        shm_name: Option<String>,
    },
    Report {
        probe: Option<String>,
        t_ns: u64,
        interval_s: f64,
        lines: u64,
        fps: f64,
        latency_ms: Option<ReportLatency>,
        dropped: u64,
        total: Totals,
        pools: BTreeMap<String, PoolOccupancy>,
    },
    Summary {
        probe: Option<String>,
        t_ns: u64,
        reason: SummaryReason,
        lines: u64,
        seconds: f64,
        fps: Option<f64>,
        dropped: u64,
        latency_ms: Option<SummaryLatency>,
    },
    Warning {
        probe: Option<String>,
        t_ns: u64,
        message: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        line: Option<usize>,
    },
}

/// What happened since the last report
#[derive(Default)]
struct Window {
    lines: u64,
    dropped: u64,
    latencies_ns: Vec<u64>,
}

struct ReportData {
    interval_s: f64,
    lines: u64,
    fps: f64,
    latency_ns: Option<(u64, u64)>,
    dropped: u64,
    total_lines: u64,
    total_dropped: u64,
    pools: BTreeMap<String, PoolOccupancy>,
}

struct SummaryData {
    lines: u64,
    seconds: f64,
    fps: Option<f64>,
    dropped: u64,
    latency_ns: Option<(u64, u64)>,
}

struct Stats {
    window: Window,
    window_start: Instant,
    lines: u64,
    dropped: u64,
    latency_sum_ns: u128,
    latency_count: u64,
    latency_max_ns: u64,
    first_line: Option<Instant>,
    /// Sources already announced via `first_line` (`None` = line without `memory`)
    seen_sources: HashSet<Option<String>>,
    /// Highest `frame_id` seen per arena: a jump is a frame dropped upstream
    last_frame_id: HashMap<String, u64>,
    /// Every arena seen, mapped on the first report that finds it (`None` until then)
    arenas: BTreeMap<String, Option<ShmArena>>,
    /// The summary is printed: no report may follow it
    finished: bool,
}

impl Stats {
    fn new(now: Instant) -> Self {
        Self {
            window: Window::default(),
            window_start: now,
            lines: 0,
            dropped: 0,
            latency_sum_ns: 0,
            latency_count: 0,
            latency_max_ns: 0,
            first_line: None,
            seen_sources: HashSet::new(),
            last_frame_id: HashMap::new(),
            arenas: BTreeMap::new(),
            finished: false,
        }
    }

    /// Records a line that arrived at `at`, when the wall clock read `now_ns`.
    /// Returns `Some(shm_name)` the first time a source (or no-memory line) is seen.
    fn observe(&mut self, meta: &Value, at: Instant, now_ns: u64) -> Option<Option<String>> {
        if self.first_line.is_none() {
            self.first_line = Some(at);
            // Time spent waiting for the first line doesn't count in the frame rate
            self.window_start = at;
        }
        self.lines += 1;
        self.window.lines += 1;

        if let Some(timestamp) = meta.get("timestamp_ns").and_then(Value::as_u64) {
            let latency = now_ns.saturating_sub(timestamp);
            self.window.latencies_ns.push(latency);
            self.latency_sum_ns += u128::from(latency);
            self.latency_count += 1;
            self.latency_max_ns = self.latency_max_ns.max(latency);
        }

        let shm_name = meta
            .get("memory")
            .and_then(|m| m.get("shm_name"))
            .and_then(Value::as_str);
        if let Some(name) = shm_name {
            if !self.arenas.contains_key(name) {
                self.arenas.insert(name.to_string(), None);
            }
        }

        if let Some(frame_id) = meta.get("frame_id").and_then(Value::as_u64) {
            let key = shm_name.unwrap_or_default();
            match self.last_frame_id.get_mut(key) {
                Some(last) if frame_id > *last => {
                    let gap = frame_id - *last - 1;
                    self.dropped += gap;
                    self.window.dropped += gap;
                    *last = frame_id;
                }
                // A repeated or older frame_id (e.g. merged branches) is no gap
                Some(_) => {}
                None => {
                    self.last_frame_id.insert(key.to_string(), frame_id);
                }
            }
        }

        let source_key = shm_name.map(ToString::to_string);
        self.seen_sources
            .insert(source_key.clone())
            .then_some(source_key)
    }

    /// Busy and total slots per arena. An arena that can't be mapped (yet, or any more)
    /// is left out, and retried on the next report.
    fn pool_counts(&mut self) -> BTreeMap<String, PoolOccupancy> {
        let mut pools = BTreeMap::new();
        for (name, arena) in &mut self.arenas {
            if arena.is_none() {
                *arena = ShmArena::open(name).ok();
            }
            let Some(arena) = arena else { continue };
            let slots = arena.num_slots();
            let busy = (0..slots)
                .filter(|&slot| arena.ref_count(slot).is_ok_and(|count| count > 0))
                .count();
            pools.insert(name.clone(), PoolOccupancy { busy, slots });
        }
        pools
    }

    /// Busy slots per arena, formatted for people
    fn format_pools(pools: &BTreeMap<String, PoolOccupancy>) -> String {
        if pools.is_empty() {
            return "-".to_string();
        }
        let single = pools.len() == 1;
        pools
            .iter()
            .map(|(name, pool)| {
                let occupancy = format!("{}/{}", pool.busy, pool.slots);
                if single {
                    occupancy
                } else {
                    format!("{} {}", name.trim_start_matches('/'), occupancy)
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Structured report for the window ending `now`, which starts a new one. `None`
    /// until the first line arrives, so a stage waiting for its input stays quiet.
    fn report_data(&mut self, now: Instant) -> Option<ReportData> {
        self.first_line?;
        let mut window = std::mem::take(&mut self.window);
        let elapsed = now.duration_since(self.window_start).as_secs_f64();
        self.window_start = now;

        let fps = if elapsed > 0.0 {
            window.lines as f64 / elapsed
        } else {
            0.0
        };
        let latency_ns = if window.latencies_ns.is_empty() {
            None
        } else {
            window.latencies_ns.sort_unstable();
            let p50 = window.latencies_ns[window.latencies_ns.len() / 2];
            let max = window.latencies_ns[window.latencies_ns.len() - 1];
            Some((p50, max))
        };
        let pools = self.pool_counts();
        Some(ReportData {
            interval_s: elapsed,
            lines: window.lines,
            fps,
            latency_ns,
            dropped: window.dropped,
            total_lines: self.lines,
            total_dropped: self.dropped,
            pools,
        })
    }

    fn format_report(data: &ReportData) -> String {
        let latency = match data.latency_ns {
            None => "-".to_string(),
            Some((p50, max)) => format!("p50 {}, max {}", ms(p50), ms(max)),
        };
        format!(
            "{:.1} fps | latency {} | {} dropped | pool {}",
            data.fps,
            latency,
            data.dropped,
            Self::format_pools(&data.pools)
        )
    }

    /// Totals from the first line until `now` (the end of the input)
    fn summary_data(&self, now: Instant) -> SummaryData {
        let seconds = self
            .first_line
            .map_or(0.0, |first| now.duration_since(first).as_secs_f64());
        let fps = (seconds > 0.0).then_some(self.lines as f64 / seconds);
        let latency_ns = (self.latency_count > 0).then(|| {
            let mean = (self.latency_sum_ns / u128::from(self.latency_count)) as u64;
            (mean, self.latency_max_ns)
        });
        SummaryData {
            lines: self.lines,
            seconds,
            fps,
            dropped: self.dropped,
            latency_ns,
        }
    }

    fn format_summary(data: &SummaryData) -> String {
        let mut text = format!("{} line(s)", data.lines);
        if let Some(fps) = data.fps {
            text += &format!(" in {:.1} s ({:.1} fps)", data.seconds, fps);
        }
        text += &format!(", {} dropped", data.dropped);
        if let Some((mean, max)) = data.latency_ns {
            text += &format!(", latency mean {}, max {}", ms(mean), ms(max));
        }
        text
    }

    /// The summary, the first time only
    fn finish(&mut self, now: Instant) -> Option<SummaryData> {
        if self.finished {
            return None;
        }
        self.finished = true;
        Some(self.summary_data(now))
    }
}

/// Distinct 256-color terminal colors, readable on dark and light backgrounds
const PALETTE: [u8; 8] = [39, 208, 41, 170, 220, 44, 141, 203];

/// What starts each line on stderr: `vpipe-probe[name]`, and the color of its lines
#[derive(Clone)]
struct Prefix {
    text: String,
    color: Option<u8>,
}

impl Prefix {
    /// The prefix of a `vpipe-probe --name name`, colored when `color` is true
    fn new(name: Option<&str>, color: bool) -> Self {
        let text = match name {
            Some(name) => format!("vpipe-probe[{name}]"),
            None => "vpipe-probe".to_string(),
        };
        let color = color.then(|| color_of(name.unwrap_or_default()));
        Prefix { text, color }
    }

    fn line(&self, message: &str) -> String {
        match self.color {
            Some(color) => format!("\x1b[38;5;{color}m{}: {message}\x1b[0m\n", self.text),
            None => format!("{}: {message}\n", self.text),
        }
    }
}

/// Where reports go: colored text for a person, or JSON lines for a program
#[derive(Clone)]
enum Output {
    Text(Prefix),
    Json { probe: Option<String> },
}

impl Output {
    fn new(name: Option<&str>, json: bool) -> Self {
        if json {
            Output::Json {
                probe: name.map(ToString::to_string),
            }
        } else {
            Output::Text(Prefix::new(name, use_color()))
        }
    }

    fn write_line(line: &str) {
        let _ = io::stderr().write_all(line.as_bytes());
    }

    fn write_json(event: &JsonEvent) {
        if let Ok(mut text) = serde_json::to_string(event) {
            text.push('\n');
            Self::write_line(&text);
        }
    }

    fn first_line(&self, shm_name: Option<String>, t_ns: u64) {
        if let Output::Json { probe } = self {
            Self::write_json(&JsonEvent::FirstLine {
                probe: probe.clone(),
                t_ns,
                shm_name,
            });
        }
    }

    fn report(&self, data: &ReportData, t_ns: u64) {
        match self {
            Output::Text(prefix) => Self::write_line(&prefix.line(&Stats::format_report(data))),
            Output::Json { probe } => Self::write_json(&JsonEvent::Report {
                probe: probe.clone(),
                t_ns,
                interval_s: round2(data.interval_s),
                lines: data.lines,
                fps: round2(data.fps),
                latency_ms: data.latency_ns.map(|(p50, max)| ReportLatency {
                    p50: ns_to_ms(p50),
                    max: ns_to_ms(max),
                }),
                dropped: data.dropped,
                total: Totals {
                    lines: data.total_lines,
                    dropped: data.total_dropped,
                },
                pools: data.pools.clone(),
            }),
        }
    }

    fn summary(&self, data: &SummaryData, reason: SummaryReason, t_ns: u64) {
        match self {
            Output::Text(prefix) => Self::write_line(&prefix.line(&Stats::format_summary(data))),
            Output::Json { probe } => Self::write_json(&JsonEvent::Summary {
                probe: probe.clone(),
                t_ns,
                reason,
                lines: data.lines,
                seconds: round2(data.seconds),
                fps: data.fps.map(round2),
                dropped: data.dropped,
                latency_ms: data.latency_ns.map(|(mean, max)| SummaryLatency {
                    mean: ns_to_ms(mean),
                    max: ns_to_ms(max),
                }),
            }),
        }
    }

    fn warning(&self, message: &str, line: Option<usize>, t_ns: u64) {
        match self {
            Output::Text(prefix) => {
                let text = match line {
                    Some(n) => format!("line {n}: {message}"),
                    None => message.to_string(),
                };
                Self::write_line(&prefix.line(&text));
            }
            Output::Json { probe } => Self::write_json(&JsonEvent::Warning {
                probe: probe.clone(),
                t_ns,
                message: message.to_string(),
                line,
            }),
        }
    }

    fn downstream_closed(&self) {
        if let Output::Text(prefix) = self {
            Self::write_line(&prefix.line("stdout closed by the next stage, stopping"));
        }
    }
}

/// The color of a name: the same in every run (FNV-1a hash), so that each
/// vpipe-probe of a pipeline keeps its color
fn color_of(name: &str) -> u8 {
    let hash = name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    PALETTE[(hash % PALETTE.len() as u64) as usize]
}

/// Colors only for a person: stderr is a terminal and NO_COLOR isn't set
/// (https://no-color.org), so logs written to a file stay plain text
fn use_color() -> bool {
    io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
}

/// Every thread keeps going after another one panicked: the counters stay usable
fn lock(stats: &Mutex<Stats>) -> MutexGuard<'_, Stats> {
    stats.lock().unwrap_or_else(|e| e.into_inner())
}

fn emit_summary(stats: &Mutex<Stats>, output: &Output, reason: SummaryReason) {
    if let Some(summary) = lock(stats).finish(Instant::now()) {
        output.summary(&summary, reason, now_ns());
    }
}

fn report_every(stats: &Mutex<Stats>, interval: Duration, output: &Output) {
    let mut next = Instant::now() + interval;
    loop {
        thread::sleep(next.saturating_duration_since(Instant::now()));
        let now = Instant::now();
        next = (next + interval).max(now);
        // Printed under the lock, so no report can follow the summary
        let mut stats = lock(stats);
        if stats.finished {
            return;
        }
        if let Some(report) = stats.report_data(now) {
            output.report(&report, now_ns());
        }
    }
}

/// Copies stdin to stdout line by line and records each line
fn pass_through(stats: &Mutex<Stats>, output: &Output) -> io::Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    for (index, line) in stdin.lock().split(b'\n').enumerate() {
        let mut line = line?;
        let (at, now) = (Instant::now(), now_ns());
        // Forwarded first, byte for byte, in one write: measuring never delays a line
        line.push(b'\n');
        stdout.write_all(&line)?;
        stdout.flush()?;

        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        match serde_json::from_slice::<Value>(&line) {
            Ok(meta) if meta.is_object() => {
                if let Some(first) = lock(stats).observe(&meta, at, now) {
                    output.first_line(first, now);
                }
            }
            Ok(_) => output.warning("not a JSON object", Some(index + 1), now),
            Err(_) => output.warning("invalid JSON", Some(index + 1), now),
        }
    }
    Ok(())
}

/// The next stage is gone: the message, then the summary, and exit with status 1
fn closed_stdout(stats: &Mutex<Stats>, output: &Output) -> ! {
    exit_for_closed_stdout(|| {
        output.downstream_closed();
        emit_summary(stats, output, SummaryReason::Downstream);
    })
}

fn run(args: &Args, output: &Output) -> Result<ExitCode> {
    let stats = Arc::new(Mutex::new(Stats::new(Instant::now())));

    // Ctrl+C reaches the whole pipeline: print what was measured, then exit like a
    // stage killed by the signal
    let (handler_stats, handler_output) = (Arc::clone(&stats), output.clone());
    ctrlc::set_handler(move || {
        emit_summary(&handler_stats, &handler_output, SummaryReason::Signal);
        std::process::exit(130);
    })
    .context("failed to install the signal handler")?;

    // The next stage exited, found by the watch, even while no line comes, or by a
    // failed write
    let (watch_stats, watch_output) = (Arc::clone(&stats), output.clone());
    watch_stdout(move || closed_stdout(&watch_stats, &watch_output));

    let (reporter_stats, reporter_output) = (Arc::clone(&stats), output.clone());
    let interval = args.interval;
    thread::spawn(move || report_every(&reporter_stats, interval, &reporter_output));

    let result = pass_through(&stats, output);
    match result {
        Ok(()) => {
            emit_summary(&stats, output, SummaryReason::Eof);
            Ok(ExitCode::SUCCESS)
        }
        Err(e) if e.kind() == ErrorKind::BrokenPipe => closed_stdout(&stats, output),
        Err(e) => {
            emit_summary(&stats, output, SummaryReason::Eof);
            Err(e).context("failed to pass the lines through")
        }
    }
}

fn main() -> ExitCode {
    let args: Args = describe::parse(Role::MetaStage, &[]);
    let output = Output::new(args.name.as_deref(), args.json);
    match run(&args, &output) {
        Ok(code) => code,
        Err(e) => {
            output.warning(&format!("{e:#}"), None, now_ns());
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn each_name_keeps_its_color() {
        let det = Prefix::new(Some("det"), true);
        assert_eq!(
            det.line("10.0 fps"),
            format!(
                "\x1b[38;5;{}mvpipe-probe[det]: 10.0 fps\x1b[0m\n",
                color_of("det")
            )
        );
        assert_eq!(det.color, Prefix::new(Some("det"), true).color);
        // The usual names of one pipeline get different colors
        assert_ne!(det.color, Prefix::new(Some("src"), true).color);
        assert!(PALETTE.contains(&color_of("anything")));
    }

    #[test]
    fn without_color_lines_are_plain_text() {
        assert_eq!(
            Prefix::new(Some("det"), false).line("10.0 fps"),
            "vpipe-probe[det]: 10.0 fps\n"
        );
        assert_eq!(Prefix::new(None, false).line("x"), "vpipe-probe: x\n");
    }

    const SECOND: u64 = 1_000_000_000;

    fn line(shm_name: &str, frame_id: u64, timestamp_ns: u64) -> Value {
        json!({
            "frame_id": frame_id,
            "timestamp_ns": timestamp_ns,
            "memory": {"shm_name": shm_name, "slot_id": 0},
        })
    }

    #[test]
    fn interval_must_be_positive() {
        assert_eq!(parse_interval("0.5"), Ok(Duration::from_millis(500)));
        assert!(parse_interval("0").is_err());
        assert!(parse_interval("-1").is_err());
        assert!(parse_interval("NaN").is_err());
        assert!(parse_interval("inf").is_err());
        assert!(parse_interval("soon").is_err());
    }

    #[test]
    fn milliseconds_keep_a_decimal_below_ten() {
        assert_eq!(ms(400_000), "0.4 ms");
        assert_eq!(ms(9_940_000), "9.9 ms");
        assert_eq!(ms(3_180_400_000), "3180 ms");
    }

    #[test]
    fn frame_id_gaps_count_as_dropped_per_arena() {
        let start = Instant::now();
        let mut stats = Stats::new(start);
        for (name, id) in [("/a", 0), ("/a", 1), ("/b", 5), ("/a", 4), ("/b", 7)] {
            stats.observe(&line(name, id, 0), start, 0);
        }
        // a: 2 and 3 are missing, b: 6 is missing
        assert_eq!(stats.dropped, 3);

        // A repeated or older frame_id is no gap, and doesn't move the last one back
        stats.observe(&line("/a", 4, 0), start, 0);
        stats.observe(&line("/a", 2, 0), start, 0);
        stats.observe(&line("/a", 5, 0), start, 0);
        assert_eq!(stats.dropped, 3);
        assert_eq!(stats.lines, 8);
    }

    #[test]
    fn first_line_fires_once_per_arena_and_once_without_memory() {
        let start = Instant::now();
        let mut stats = Stats::new(start);
        assert_eq!(
            stats.observe(&line("/a", 0, 0), start, 0),
            Some(Some("/a".into()))
        );
        assert_eq!(stats.observe(&line("/a", 1, 0), start, 0), None);
        assert_eq!(
            stats.observe(&line("/b", 0, 0), start, 0),
            Some(Some("/b".into()))
        );
        assert_eq!(stats.observe(&json!({"frame_id": 0}), start, 0), Some(None));
        assert_eq!(stats.observe(&json!({"frame_id": 1}), start, 0), None);
    }

    #[test]
    fn lines_without_memory_have_their_own_frame_ids() {
        let start = Instant::now();
        let mut stats = Stats::new(start);
        stats.observe(&json!({"frame_id": 0}), start, 0);
        stats.observe(&json!({"frame_id": 3}), start, 0);
        stats.observe(&json!({"event": "eos"}), start, 0);
        assert_eq!(stats.dropped, 2);
        assert_eq!(stats.lines, 3);
        assert!(stats.arenas.is_empty());
    }

    #[test]
    fn latency_is_the_age_of_the_timestamp() {
        let start = Instant::now();
        let mut stats = Stats::new(start);
        let now = 100 * SECOND;
        for (id, age_ms) in [10, 30, 20].into_iter().enumerate() {
            stats.observe(&line("/a", id as u64, now - age_ms * 1_000_000), start, now);
        }
        // A timestamp from the future (clock skew) counts as no latency
        stats.observe(&line("/a", 3, now + SECOND), start, now);

        let report_data = stats.report_data(start + Duration::from_secs(2)).unwrap();
        let report = Stats::format_report(&report_data);
        assert!(
            report.starts_with("2.0 fps | latency p50 20 ms, max 30 ms | 0 dropped"),
            "{report}"
        );
        let summary_data = stats.summary_data(start + Duration::from_secs(2));
        let summary = Stats::format_summary(&summary_data);
        assert!(
            summary.ends_with("latency mean 15 ms, max 30 ms"),
            "{summary}"
        );
    }

    #[test]
    fn a_report_starts_a_new_window() {
        let start = Instant::now();
        let mut stats = Stats::new(start);
        assert!(
            stats.report_data(start).is_none(),
            "quiet until the first line"
        );

        let first = start + Duration::from_secs(5);
        stats.observe(&line("/a", 0, 0), first, 0);
        stats.observe(&line("/a", 2, 0), first, 0);
        // The 5 s spent waiting for the first line don't count
        let report =
            Stats::format_report(&stats.report_data(first + Duration::from_secs(1)).unwrap());
        assert!(report.starts_with("2.0 fps | latency "), "{report}");
        assert!(report.contains("| 1 dropped |"), "{report}");

        // Nothing flows any more: the stall shows up
        let report =
            Stats::format_report(&stats.report_data(first + Duration::from_secs(2)).unwrap());
        assert!(
            report.starts_with("0.0 fps | latency - | 0 dropped"),
            "{report}"
        );
    }

    #[test]
    fn pool_leaves_out_arenas_it_cannot_map() {
        let mut stats = Stats::new(Instant::now());
        assert_eq!(Stats::format_pools(&stats.pool_counts()), "-");
        let missing = format!("/vpipe_test_probe_missing_{}", std::process::id());
        stats.observe(&line(&missing, 0, 0), Instant::now(), 0);
        assert_eq!(Stats::format_pools(&stats.pool_counts()), "-");
    }

    #[test]
    fn summary_reports_the_rate_since_the_first_line() {
        let start = Instant::now();
        let mut stats = Stats::new(start);
        assert_eq!(
            Stats::format_summary(&stats.summary_data(start)),
            "0 line(s), 0 dropped"
        );

        let first = start + Duration::from_secs(5);
        for id in 0..10 {
            let at = first + Duration::from_millis(100 * id);
            stats.observe(&json!({"frame_id": id * 2}), at, 0);
        }
        let end = first + Duration::from_secs(1);
        assert_eq!(
            Stats::format_summary(&stats.summary_data(end)),
            "10 line(s) in 1.0 s (10.0 fps), 9 dropped"
        );
        assert!(stats.finish(end).is_some());
        assert!(stats.finish(end).is_none(), "the summary is printed once");
    }

    #[test]
    fn golden_probe_events_round_trip() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../interface/probe/events.jsonl");
        let content = std::fs::read_to_string(&path).expect("interface/probe/events.jsonl");
        let mut events = Vec::new();
        for line in content.lines().filter(|l| !l.trim().is_empty()) {
            let parsed: JsonEvent = serde_json::from_str(line).unwrap();
            let value: Value = serde_json::from_str(line).unwrap();
            assert_eq!(serde_json::to_value(&parsed).unwrap(), value);
            events.push(parsed);
        }
        assert_eq!(events.len(), 4);
    }
}
