use anyhow::{bail, Context, Result};
use clap::Parser;
use libvpipe_shm::ShmArena;
use serde_json::Value;
use std::collections::hash_map::{Entry, HashMap};
use std::io::{self, BufRead, Write};
use std::process::ExitCode;
use vpipe_cli::describe::{self, Role};
use vpipe_cli::pipe::{exit_for_closed_stdout, watch_stdout};
use vpipe_cli::protocol::SlotRef;

/// Releases the slot of a line, unless the slot was refilled since: the line then
/// holds no reference, and releasing would take one from the frame that refilled it
fn release(arenas: &mut HashMap<String, ShmArena>, meta: &Value) -> Result<()> {
    let SlotRef {
        shm_name,
        slot_id,
        frame_id,
    } = SlotRef::from_line(meta)?;

    // Opens each arena once; a failed open isn't cached, so a later line can retry
    let arena = match arenas.entry(shm_name) {
        Entry::Occupied(e) => e.into_mut(),
        Entry::Vacant(e) => {
            let arena = ShmArena::open(e.key())?;
            e.insert(arena)
        }
    };
    if let Some(frame_id) = frame_id {
        arena.check_frame(slot_id, frame_id)?;
    }
    // Atomically decrements ref_count in the shared arena
    arena.release_slot(slot_id)?;
    Ok(())
}

fn process_line(arenas: &mut HashMap<String, ShmArena>, line: &[u8]) -> Result<()> {
    let meta: Value = serde_json::from_slice(line).context("invalid JSON")?;
    if !meta.is_object() {
        bail!("not a JSON object");
    }
    if meta.get("memory").is_some() {
        release(arenas, &meta)?;
    }
    Ok(())
}

/// Returns the number of lines that failed. Only I/O errors stop the sink early.
fn run() -> Result<usize> {
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    let mut arenas: HashMap<String, ShmArena> = HashMap::new();
    let mut failed = 0;

    for (index, line) in stdin.lock().split(b'\n').enumerate() {
        let line = line.context("failed to read stdin")?;
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }

        match process_line(&mut arenas, &line) {
            Ok(()) => {
                stdout.write_all(&line)?;
                stdout.write_all(b"\n")?;
            }
            Err(e) => {
                // A bad line is dropped: only lines whose slot was released go downstream
                failed += 1;
                eprintln!("vpipe-sink: line {}: {:#}", index + 1, e);
            }
        }
    }
    stdout.flush()?;
    Ok(failed)
}

fn closed_stdout() -> ! {
    exit_for_closed_stdout(|| eprintln!("vpipe-sink: stdout closed by the next stage, stopping"))
}

#[derive(Parser, Debug)]
#[command(
    name = "vpipe-sink",
    version = vpipe_cli::long_version(),
    about = "End a pipeline: release each line's slot, then print the line unchanged"
)]
struct Args {}

fn main() -> ExitCode {
    let Args {} = describe::parse(Role::Sink, &[]);
    // The next stage exited, found by the watch, even while no line comes (the lines
    // left in stdin hold their slots, and the stages before may be waiting for them),
    // or by a failed write
    watch_stdout(|| closed_stdout());
    match run() {
        Ok(0) => ExitCode::SUCCESS,
        Ok(failed) => {
            eprintln!("vpipe-sink: {} line(s) failed", failed);
            ExitCode::FAILURE
        }
        Err(e)
            if e.downcast_ref::<io::Error>().map(io::Error::kind)
                == Some(io::ErrorKind::BrokenPipe) =>
        {
            closed_stdout()
        }
        Err(e) => {
            eprintln!("vpipe-sink: {:#}", e);
            ExitCode::FAILURE
        }
    }
}
