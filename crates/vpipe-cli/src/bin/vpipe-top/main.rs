//! vpipe-top: shows the vpipe arenas of `shm_dir()` (busy slots, frame rate, the
//! processes that map them) and refreshes the view until Ctrl+C. It reads the arenas
//! from outside the pipelines, so it can run at any time, next to any of them.

mod procs;
mod view;

use clap::Parser;
use std::io::{self, IsTerminal, Write};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use view::{Monitor, Style};
use vpipe_cli::describe::{self, Bound, Role};

#[derive(Parser, Debug)]
#[command(
    name = "vpipe-top",
    version = vpipe_cli::long_version(),
    about = "Show the vpipe arenas: busy slots, frame rate, and the processes that map \
             them. Refreshes until Ctrl+C on a terminal, prints once otherwise"
)]
struct Args {
    /// Print the arenas once and exit
    #[arg(long)]
    once: bool,

    /// Seconds between two refreshes
    #[arg(long, default_value = "1", value_parser = parse_interval)]
    interval: Duration,

    /// Write each snapshot as a JSON line
    #[arg(long)]
    json: bool,
}

/// The shortest time between two refreshes, in seconds: what --interval checks, and
/// how it is described
const INTERVAL_MIN: f64 = 0.1;

fn parse_interval(s: &str) -> Result<Duration, String> {
    let secs: f64 = s.parse().map_err(|e| format!("{e}"))?;
    if secs.is_nan() || secs < INTERVAL_MIN {
        return Err(format!("must be at least {INTERVAL_MIN} seconds"));
    }
    Duration::try_from_secs_f64(secs).map_err(|e| e.to_string())
}

/// Colors only for a person: stdout is a terminal and NO_COLOR isn't set
fn use_color() -> bool {
    io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
}

/// Columns of the terminal on stdout, if it is one
fn terminal_width() -> Option<usize> {
    let mut size: libc::winsize = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut size) } == 0;
    (ok && size.ws_col > 0).then_some(usize::from(size.ws_col))
}

// The live view is drawn on the terminal's alternate screen, like top: the
// terminal comes back as it was on exit
const ENTER_SCREEN: &str = "\x1b[?1049h\x1b[?25l";
const LEAVE_SCREEN: &str = "\x1b[?25h\x1b[?1049l";

fn live(args: &Args) -> io::Result<()> {
    let stop = Arc::new(AtomicBool::new(false));
    let handler_stop = Arc::clone(&stop);
    ctrlc::set_handler(move || handler_stop.store(true, Ordering::SeqCst))
        .map_err(io::Error::other)?;

    let mut monitor = Monitor::default();
    let style = Style { color: use_color() };
    let mut stdout = io::stdout().lock();
    stdout.write_all(ENTER_SCREEN.as_bytes())?;
    let result = (|| {
        while !stop.load(Ordering::SeqCst) {
            let footer = format!(
                "\nrefreshed every {:.1} s · Ctrl+C to quit",
                args.interval.as_secs_f64()
            );
            let text = view::render(&monitor.snapshot(), &style, terminal_width());
            // Redrawn in place: each line clears what was left of the previous one
            let mut screen = String::from("\x1b[H");
            for line in text.lines().chain(footer.lines()) {
                screen.push_str(line);
                screen.push_str("\x1b[K\n");
            }
            screen.push_str("\x1b[J");
            stdout.write_all(screen.as_bytes())?;
            stdout.flush()?;

            let next = Instant::now() + args.interval;
            while !stop.load(Ordering::SeqCst) && Instant::now() < next {
                thread::sleep(Duration::from_millis(50));
            }
        }
        Ok(())
    })();
    stdout.write_all(LEAVE_SCREEN.as_bytes())?;
    stdout.flush()?;
    result
}

fn once() -> io::Result<()> {
    let text = view::render(
        &Monitor::default().snapshot(),
        &Style { color: use_color() },
        terminal_width(),
    );
    io::stdout().write_all(text.as_bytes())
}

fn write_json_line(stdout: &mut impl Write, snapshot: &view::Snapshot) -> io::Result<()> {
    let mut line = serde_json::to_string(&view::to_json(snapshot)).map_err(io::Error::other)?;
    line.push('\n');
    stdout.write_all(line.as_bytes())?;
    stdout.flush()
}

fn json_once() -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    write_json_line(&mut stdout, &Monitor::default().snapshot())
}

fn json_live(args: &Args) -> io::Result<()> {
    let stop = Arc::new(AtomicBool::new(false));
    let handler_stop = Arc::clone(&stop);
    ctrlc::set_handler(move || handler_stop.store(true, Ordering::SeqCst))
        .map_err(io::Error::other)?;

    let mut monitor = Monitor::default();
    let mut stdout = io::stdout().lock();
    while !stop.load(Ordering::SeqCst) {
        write_json_line(&mut stdout, &monitor.snapshot())?;
        let next = Instant::now() + args.interval;
        while !stop.load(Ordering::SeqCst) && Instant::now() < next {
            thread::sleep(Duration::from_millis(50));
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Args = describe::parse(Role::Tool, &[Bound::Min("interval", INTERVAL_MIN)]);
    let result = if args.json {
        if args.once {
            json_once()
        } else {
            json_live(&args)
        }
    } else if args.once || !io::stdout().is_terminal() {
        once()
    } else {
        live(&args)
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        // `vpipe-top --once | head`: the reader is done
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("vpipe-top: {e}");
            ExitCode::FAILURE
        }
    }
}
