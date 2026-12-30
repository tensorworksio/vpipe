//! vpipe-tap: passes JSONL lines through unchanged and sends their frames, with their
//! line, to the programs that connect to its socket and ask for them.

mod clients;
mod message;

use anyhow::{ensure, Context, Result};
use clap::Parser;
use clients::{Client, Clients};
use libvpipe_shm::ShmArena;
use message::Frame;
use serde_json::Value;
use std::collections::HashMap;
use std::io::{self, BufRead, ErrorKind, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use vpipe_cli::describe::{self, Role};
use vpipe_cli::pipe::{exit_for_closed_stdout, watch_stdout};
use vpipe_cli::protocol::Memory;

#[derive(Parser, Debug)]
#[command(
    name = "vpipe-tap",
    version = vpipe_cli::long_version(),
    about = "Pass JSONL lines through unchanged and send their frames to the programs \
             that ask for them, on a Unix socket"
)]
struct Args {
    /// Unix socket to listen on. The file is removed at the end
    #[arg(long, value_name = "PATH")]
    socket: PathBuf,

    /// Name sent to the programs that connect, to tell the taps of one pipeline apart
    #[arg(long)]
    name: Option<String>,
}

/// Logs in one write, so that lines of several stages don't mix. A closed stderr
/// doesn't stop the pipeline
fn log(message: &str) {
    let _ = io::stderr().write_all(format!("vpipe-tap: {message}\n").as_bytes());
}

/// The socket file, until an exit path removes it. It is removed once: another tap may
/// listen on the same path right after
static SOCKET: Mutex<Option<PathBuf>> = Mutex::new(None);

fn remove_socket() {
    let socket = SOCKET.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(path) = socket {
        let _ = std::fs::remove_file(path);
    }
}

/// Copies the frames that clients wait for
#[derive(Default)]
struct Camera {
    arenas: HashMap<String, ShmArena>,
    /// The last copy, whose memory is used again once every client sent it
    pixels: Arc<Vec<u8>>,
    failed: bool,
}

impl Camera {
    /// The frame of a line and the clients that get it, or `None` when nobody does
    fn capture(
        &mut self,
        clients: &Clients,
        now: Instant,
        line: &[u8],
    ) -> Result<Option<(Vec<Arc<Client>>, Frame)>> {
        let meta: Value = serde_json::from_slice(line).context("invalid JSON")?;
        if meta.get("memory").is_none() {
            return Ok(None);
        }
        let Memory { slot, shape, .. } = Memory::from_line(&meta)?;
        let ready = clients.ready(now, &slot.shm_name);
        if ready.is_empty() {
            return Ok(None);
        }

        if !self.arenas.contains_key(&slot.shm_name) {
            let arena = ShmArena::open(&slot.shm_name)?;
            self.arenas.insert(slot.shm_name.clone(), arena);
        }
        let arena = &self.arenas[&slot.shm_name];
        let [height, width, channels] = shape;
        let bytes = height
            .checked_mul(width)
            .and_then(|n| n.checked_mul(channels));
        ensure!(
            bytes == Some(arena.frame_bytes()),
            "memory.shape {shape:?} doesn't match the {} bytes of each slot",
            arena.frame_bytes()
        );

        // A slot refilled since the line holds another frame (a stage released it too
        // early): checked before the copy, and after, in case it was refilled meanwhile
        let check_frame = || match slot.frame_id {
            Some(frame_id) => arena.check_frame(slot.slot_id, frame_id),
            None => Ok(()),
        };
        check_frame()?;
        let payload = arena.payload_ptr(slot.slot_id)?;
        // SAFETY: the line holds a reference to the slot, which the source doesn't write
        // to until the sink releases it, and the sink only sees the line after this
        // copy. If a stage broke that rule, the check below finds it.
        let pixels = unsafe { std::slice::from_raw_parts(payload, arena.frame_bytes()) };
        if Arc::get_mut(&mut self.pixels).is_none() {
            self.pixels = Arc::default();
        }
        let copy = Arc::get_mut(&mut self.pixels).expect("no client holds it");
        copy.clear();
        copy.extend_from_slice(pixels);
        check_frame()?;

        let number = |key: &str| meta.get(key).cloned().unwrap_or(Value::Null);
        let frame = Frame {
            pixels: Arc::clone(&self.pixels),
            width,
            height,
            line: line.to_vec(),
            shm_name: slot.shm_name,
            frame_id: number("frame_id"),
            pts_ns: number("pts_ns"),
            timestamp_ns: number("timestamp_ns"),
        };
        Ok(Some((ready, frame)))
    }
}

fn pass_through(clients: &Clients) -> io::Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    let mut camera = Camera::default();
    for (index, line) in stdin.lock().split(b'\n').enumerate() {
        let mut line = line?;
        let now = Instant::now();
        let is_blank = || line.iter().all(u8::is_ascii_whitespace);
        let captured = if clients.are_waiting(now) && !is_blank() {
            camera.capture(clients, now, &line).unwrap_or_else(|e| {
                // The line still goes on: a later stage releases its slot, and says
                // what is wrong with each one
                if !camera.failed {
                    log(&format!(
                        "line {}: {e:#}; not sent (only the first one is reported)",
                        index + 1
                    ));
                }
                camera.failed = true;
                None
            })
        } else {
            None
        };

        // Passed on byte for byte, in one write
        line.push(b'\n');
        stdout.write_all(&line)?;
        stdout.flush()?;

        if let Some((ready, frame)) = captured {
            clients::give(ready, now, frame);
        }
    }
    Ok(())
}

fn run(args: Args) -> Result<()> {
    let listener = clients::listen(&args.socket)?;
    *SOCKET.lock().unwrap_or_else(|e| e.into_inner()) = Some(args.socket);
    ctrlc::set_handler(|| {
        remove_socket();
        std::process::exit(130);
    })
    .context("failed to install the signal handler")?;
    // The next stage exited, found by the watch, even while no line comes, or by a
    // failed write
    watch_stdout(|| closed_stdout());

    let clients = Clients::default();
    clients.welcome(listener, args.name)?;
    let result = pass_through(&clients);
    if matches!(&result, Err(e) if e.kind() == ErrorKind::BrokenPipe) {
        closed_stdout();
    }
    remove_socket();
    clients.end();
    result.context("failed to pass the lines through")
}

fn closed_stdout() -> ! {
    exit_for_closed_stdout(|| {
        remove_socket();
        log("stdout closed by the next stage, stopping");
    })
}

fn main() -> ExitCode {
    match run(describe::parse(Role::FrameStage, &[])) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            remove_socket();
            log(&format!("{e:#}"));
            ExitCode::FAILURE
        }
    }
}
