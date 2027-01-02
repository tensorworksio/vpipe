//! vpipe-tee: copies each JSONL line to stdout and to every FILE, like GNU tee. Each
//! copy is a branch with its own reference to the line's slot, so each branch ends
//! with its own vpipe-sink.

use anyhow::{bail, Context, Result};
use clap::Parser;
use libvpipe_shm::ShmArena;
use serde_json::Value;
use std::collections::hash_map::{Entry, HashMap};
use std::fs::OpenOptions;
use std::io::{self, BufRead, BufReader, ErrorKind, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::path::PathBuf;
use std::process::ExitCode;
use vpipe_cli::describe::{self, Role};
use vpipe_cli::pipe::reader_closed;
use vpipe_cli::protocol::SlotRef;

/// How often the branches are checked while no line comes, in milliseconds
const CHECK_EVERY_MS: libc::c_int = 50;

#[derive(Parser, Debug)]
#[command(
    name = "vpipe-tee",
    version = vpipe_cli::long_version(),
    about = "Copy each JSONL line to stdout and to every FILE, like tee, and give each \
             copy its own reference to the frame's slot: end each branch with vpipe-sink"
)]
struct Args {
    /// Files or FIFOs to copy the lines to, besides stdout: one branch each
    #[arg(required = true, value_name = "FILE")]
    files: Vec<PathBuf>,
}

/// Where the copies of a line go
struct Branch {
    name: String,
    out: Box<dyn Write>,
    fd: RawFd,
}

/// The arenas of the lines read so far, each opened once
#[derive(Default)]
struct Arenas(HashMap<String, ShmArena>);

impl Arenas {
    fn get(&mut self, shm_name: &str) -> Result<&ShmArena> {
        // A failed open isn't cached, so a later line can retry
        Ok(match self.0.entry(shm_name.to_owned()) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                let arena = ShmArena::open(e.key())?;
                e.insert(arena)
            }
        })
    }

    /// Releases `count` references of a slot, for copies that no branch will release
    fn release(&mut self, slot: &SlotRef, count: usize) {
        for _ in 0..count {
            let released = self
                .get(&slot.shm_name)
                .and_then(|arena| arena.release_slot(slot.slot_id));
            if let Err(e) = released {
                eprintln!(
                    "vpipe-tee: could not release slot {}: {:#}",
                    slot.slot_id, e
                );
                return;
            }
        }
    }
}

/// Adds `extra` references to the line's slot, one per branch after the first.
/// Returns the slot, or None for a line that holds none (no `memory`, or blank).
fn retain(arenas: &mut Arenas, line: &[u8], extra: u32) -> Result<Option<SlotRef>> {
    if line.iter().all(u8::is_ascii_whitespace) {
        return Ok(None);
    }
    let meta: Value = serde_json::from_slice(line).context("invalid JSON")?;
    if !meta.is_object() {
        bail!("not a JSON object");
    }
    if meta.get("memory").is_none() {
        return Ok(None);
    }
    let slot = SlotRef::from_line(&meta)?;
    let arena = arenas.get(&slot.shm_name)?;
    // A slot refilled since the line holds another frame: the line holds no
    // reference to share, and retaining would add some to the other frame
    if let Some(frame_id) = slot.frame_id {
        arena.check_frame(slot.slot_id, frame_id)?;
    }
    arena.retain_slot(slot.slot_id, extra)?;
    Ok(Some(slot))
}

/// Opens the branches: stdout, then each FILE. Like GNU tee, a regular file is
/// created or truncated. Opening a FIFO waits until its reader opens it.
fn open_branches(files: &[PathBuf]) -> Result<Vec<Branch>> {
    let mut branches = vec![Branch {
        name: "stdout".into(),
        out: Box::new(io::stdout().lock()),
        fd: libc::STDOUT_FILENO,
    }];
    for path in files {
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .with_context(|| format!("failed to open {}", path.display()))?;
        branches.push(Branch {
            name: path.display().to_string(),
            fd: file.as_raw_fd(),
            out: Box::new(file),
        });
    }
    Ok(branches)
}

/// Waits until stdin can be read: a line, EOF or an error. Meanwhile, returns the
/// first branch whose reader exited. Its lines are lost with their slots, and the
/// source may be waiting for those slots: then no line would come to find out.
fn wait_for_input(branches: &[Branch]) -> Option<&Branch> {
    loop {
        let mut fds = libc::pollfd {
            fd: libc::STDIN_FILENO,
            events: libc::POLLIN,
            revents: 0,
        };
        let ready = unsafe { libc::poll(&mut fds, 1, CHECK_EVERY_MS) };
        let interrupted = ready < 0 && io::Error::last_os_error().kind() == ErrorKind::Interrupted;
        if ready != 0 && !interrupted {
            return None;
        }
        if let Some(branch) = branches.iter().find(|b| reader_closed(b.fd)) {
            return Some(branch);
        }
    }
}

fn run(args: Args) -> Result<ExitCode> {
    let extra = u32::try_from(args.files.len()).context("too many FILEs")?;
    let mut branches = open_branches(&args.files)?;
    let mut arenas = Arenas::default();
    let mut failed = 0;

    // Reads past Stdin's own buffer, so that a line it holds is never missed by poll
    let mut input = BufReader::with_capacity(1 << 16, io::stdin());
    let mut index = 0;
    loop {
        if !input.buffer().contains(&b'\n') {
            if let Some(branch) = wait_for_input(&branches) {
                eprintln!("vpipe-tee: {} closed by its branch, stopping", branch.name);
                return Ok(ExitCode::FAILURE);
            }
        }
        let mut line = Vec::new();
        if input
            .read_until(b'\n', &mut line)
            .context("failed to read stdin")?
            == 0
        {
            break;
        }
        index += 1;
        if line.last() != Some(&b'\n') {
            line.push(b'\n');
        }

        // The references are added before the first copy is written: a fast branch
        // could otherwise release the only one while the other copies are on their way
        let (slot, copies) = match retain(&mut arenas, &line, extra) {
            Ok(slot) => (slot, branches.len()),
            Err(e) => {
                // Its one reference, if any, goes on with its one copy: the sink of
                // the stdout branch reports it too, or releases it
                failed += 1;
                eprintln!(
                    "vpipe-tee: line {}: {:#} (passed on to stdout only)",
                    index, e
                );
                (None, 1)
            }
        };

        for (i, branch) in branches[..copies].iter_mut().enumerate() {
            // One write per copy: a line of at most PIPE_BUF bytes reaches a pipe whole
            if let Err(e) = branch
                .out
                .write_all(&line)
                .and_then(|()| branch.out.flush())
            {
                // This copy and the next ones are never delivered: no stage will
                // release their references
                if let Some(slot) = &slot {
                    arenas.release(slot, copies - i);
                }
                if e.kind() == ErrorKind::BrokenPipe {
                    eprintln!("vpipe-tee: {} closed by its branch, stopping", branch.name);
                    return Ok(ExitCode::FAILURE);
                }
                return Err(e).with_context(|| format!("failed to write to {}", branch.name));
            }
        }
    }

    if failed > 0 {
        eprintln!("vpipe-tee: {} line(s) failed", failed);
        return Ok(ExitCode::FAILURE);
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    match run(describe::parse(Role::MetaStage, &[])) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("vpipe-tee: {:#}", e);
            ExitCode::FAILURE
        }
    }
}
