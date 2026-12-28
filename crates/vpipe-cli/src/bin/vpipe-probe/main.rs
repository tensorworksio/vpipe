//! vpipe-probe: passes JSONL lines through unchanged and reports on stderr the frame
//! rate, latency, dropped frames and pool occupancy at its place in a pipeline.

use anyhow::{Context, Result};
use clap::Parser;
use libvpipe_shm::ShmArena;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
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

/// Formats a duration in nanoseconds as milliseconds, with a decimal below 10 ms
fn ms(ns: u64) -> String {
    let ms = ns as f64 / 1e6;
    if ms < 10.0 {
        format!("{ms:.1} ms")
    } else {
        format!("{ms:.0} ms")
    }
}

/// What happened since the last report
#[derive(Default)]
struct Window {
    lines: u64,
    dropped: u64,
    latencies_ns: Vec<u64>,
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
            last_frame_id: HashMap::new(),
            arenas: BTreeMap::new(),
            finished: false,
        }
    }

    /// Records a line that arrived at `at`, when the wall clock read `now_ns`
    fn observe(&mut self, meta: &Value, at: Instant, now_ns: u64) {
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
    }

    /// Busy slots per arena. An arena that can't be mapped (yet, or any more) is left
    /// out, and retried on the next report.
    fn pool(&mut self) -> String {
        let mut parts = Vec::new();
        let single = self.arenas.len() == 1;
        for (name, arena) in &mut self.arenas {
            if arena.is_none() {
                *arena = ShmArena::open(name).ok();
            }
            let Some(arena) = arena else { continue };
            let busy = (0..arena.num_slots())
                .filter(|&slot| arena.ref_count(slot).is_ok_and(|count| count > 0))
                .count();
            let occupancy = format!("{}/{}", busy, arena.num_slots());
            parts.push(if single {
                occupancy
            } else {
                format!("{} {}", name.trim_start_matches('/'), occupancy)
            });
        }
        if parts.is_empty() {
            "-".to_string()
        } else {
            parts.join(", ")
        }
    }

    /// The report of the window that ends `now`, which starts a new one. `None` until
    /// the first line arrives, so a stage waiting for its input stays quiet.
    fn report(&mut self, now: Instant) -> Option<String> {
        self.first_line?;
        let mut window = std::mem::take(&mut self.window);
        let elapsed = now.duration_since(self.window_start).as_secs_f64();
        self.window_start = now;

        let fps = if elapsed > 0.0 {
            window.lines as f64 / elapsed
        } else {
            0.0
        };
        let latency = if window.latencies_ns.is_empty() {
            "-".to_string()
        } else {
            window.latencies_ns.sort_unstable();
            let p50 = window.latencies_ns[window.latencies_ns.len() / 2];
            let max = window.latencies_ns[window.latencies_ns.len() - 1];
            format!("p50 {}, max {}", ms(p50), ms(max))
        };
        Some(format!(
            "{:.1} fps | latency {} | {} dropped | pool {}",
            fps,
            latency,
            window.dropped,
            self.pool()
        ))
    }

    /// Totals from the first line until `now` (the end of the input)
    fn summary(&self, now: Instant) -> String {
        let mut text = format!("{} line(s)", self.lines);
        if let Some(first) = self.first_line {
            let secs = now.duration_since(first).as_secs_f64();
            if secs > 0.0 {
                let fps = self.lines as f64 / secs;
                text += &format!(" in {secs:.1} s ({fps:.1} fps)");
            }
        }
        text += &format!(", {} dropped", self.dropped);
        if self.latency_count > 0 {
            let mean = (self.latency_sum_ns / u128::from(self.latency_count)) as u64;
            text += &format!(
                ", latency mean {}, max {}",
                ms(mean),
                ms(self.latency_max_ns)
            );
        }
        text
    }

    /// The summary, the first time only
    fn finish(&mut self, now: Instant) -> Option<String> {
        if self.finished {
            return None;
        }
        self.finished = true;
        Some(self.summary(now))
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

/// Prints one line on stderr in a single write. eprintln! writes each piece of its
/// format separately, which mixes the lines of stages that print at the same time.
fn log(prefix: &Prefix, message: &str) {
    let _ = io::stderr().write_all(prefix.line(message).as_bytes());
}

/// Every thread keeps going after another one panicked: the counters stay usable
fn lock(stats: &Mutex<Stats>) -> MutexGuard<'_, Stats> {
    stats.lock().unwrap_or_else(|e| e.into_inner())
}

fn print_summary(stats: &Mutex<Stats>, prefix: &Prefix) {
    if let Some(summary) = lock(stats).finish(Instant::now()) {
        log(prefix, &summary);
    }
}

fn report_every(stats: &Mutex<Stats>, interval: Duration, prefix: &Prefix) {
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
        if let Some(report) = stats.report(now) {
            log(prefix, &report);
        }
    }
}

/// Copies stdin to stdout line by line and records each line
fn pass_through(stats: &Mutex<Stats>, prefix: &Prefix) -> io::Result<()> {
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
            Ok(meta) if meta.is_object() => lock(stats).observe(&meta, at, now),
            Ok(_) => log(prefix, &format!("line {}: not a JSON object", index + 1)),
            Err(_) => log(prefix, &format!("line {}: invalid JSON", index + 1)),
        }
    }
    Ok(())
}

/// The next stage is gone: the message, then the summary, and exit with status 1
fn closed_stdout(stats: &Mutex<Stats>, prefix: &Prefix) -> ! {
    exit_for_closed_stdout(|| {
        log(prefix, "stdout closed by the next stage, stopping");
        print_summary(stats, prefix);
    })
}

fn run(args: Args) -> Result<ExitCode> {
    let prefix = Prefix::new(args.name.as_deref(), use_color());
    let stats = Arc::new(Mutex::new(Stats::new(Instant::now())));

    // Ctrl+C reaches the whole pipeline: print what was measured, then exit like a
    // stage killed by the signal
    let (handler_stats, handler_prefix) = (Arc::clone(&stats), prefix.clone());
    ctrlc::set_handler(move || {
        print_summary(&handler_stats, &handler_prefix);
        std::process::exit(130);
    })
    .context("failed to install the signal handler")?;

    // The next stage exited, found by the watch, even while no line comes, or by a
    // failed write
    let (watch_stats, watch_prefix) = (Arc::clone(&stats), prefix.clone());
    watch_stdout(move || closed_stdout(&watch_stats, &watch_prefix));

    let (reporter_stats, reporter_prefix) = (Arc::clone(&stats), prefix.clone());
    thread::spawn(move || report_every(&reporter_stats, args.interval, &reporter_prefix));

    let result = pass_through(&stats, &prefix);
    match result {
        Ok(()) => {
            print_summary(&stats, &prefix);
            Ok(ExitCode::SUCCESS)
        }
        Err(e) if e.kind() == ErrorKind::BrokenPipe => closed_stdout(&stats, &prefix),
        Err(e) => {
            print_summary(&stats, &prefix);
            Err(e).context("failed to pass the lines through")
        }
    }
}

fn main() -> ExitCode {
    match run(describe::parse(Role::MetaStage, &[])) {
        Ok(code) => code,
        Err(e) => {
            log(&Prefix::new(None, false), &format!("{:#}", e));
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

        let report = stats.report(start + Duration::from_secs(2)).unwrap();
        assert!(
            report.starts_with("2.0 fps | latency p50 20 ms, max 30 ms | 0 dropped"),
            "{report}"
        );
        let summary = stats.summary(start + Duration::from_secs(2));
        assert!(
            summary.ends_with("latency mean 15 ms, max 30 ms"),
            "{summary}"
        );
    }

    #[test]
    fn a_report_starts_a_new_window() {
        let start = Instant::now();
        let mut stats = Stats::new(start);
        assert_eq!(stats.report(start), None, "quiet until the first line");

        let first = start + Duration::from_secs(5);
        stats.observe(&line("/a", 0, 0), first, 0);
        stats.observe(&line("/a", 2, 0), first, 0);
        // The 5 s spent waiting for the first line don't count
        let report = stats.report(first + Duration::from_secs(1)).unwrap();
        assert!(report.starts_with("2.0 fps | latency "), "{report}");
        assert!(report.contains("| 1 dropped |"), "{report}");

        // Nothing flows any more: the stall shows up
        let report = stats.report(first + Duration::from_secs(2)).unwrap();
        assert!(
            report.starts_with("0.0 fps | latency - | 0 dropped"),
            "{report}"
        );
    }

    #[test]
    fn pool_leaves_out_arenas_it_cannot_map() {
        let mut stats = Stats::new(Instant::now());
        assert_eq!(stats.pool(), "-");
        let missing = format!("/vpipe_test_probe_missing_{}", std::process::id());
        stats.observe(&line(&missing, 0, 0), Instant::now(), 0);
        assert_eq!(stats.pool(), "-");
    }

    #[test]
    fn summary_reports_the_rate_since_the_first_line() {
        let start = Instant::now();
        let mut stats = Stats::new(start);
        assert_eq!(stats.summary(start), "0 line(s), 0 dropped");

        let first = start + Duration::from_secs(5);
        for id in 0..10 {
            let at = first + Duration::from_millis(100 * id);
            stats.observe(&json!({"frame_id": id * 2}), at, 0);
        }
        let end = first + Duration::from_secs(1);
        assert_eq!(
            stats.summary(end),
            "10 line(s) in 1.0 s (10.0 fps), 9 dropped"
        );
        assert!(stats.finish(end).is_some());
        assert_eq!(stats.finish(end), None, "the summary is printed once");
    }
}
