use anyhow::{bail, Context, Result};
use libvpipe_shm::ShmArena;
use serde_json::Value;
use std::collections::hash_map::{Entry, HashMap};
use std::io::{self, BufRead, Write};
use std::process::ExitCode;

/// Releases the slot described by a line's `memory` object
fn release(arenas: &mut HashMap<String, ShmArena>, mem: &Value) -> Result<()> {
    let name = mem
        .get("shm_name")
        .and_then(Value::as_str)
        .context("memory.shm_name is missing or not a string")?;
    let slot_id = mem
        .get("slot_id")
        .and_then(Value::as_u64)
        .context("memory.slot_id is missing or not an unsigned integer")?;

    // Opens each arena once; a failed open isn't cached, so a later line can retry
    let arena = match arenas.entry(name.to_string()) {
        Entry::Occupied(e) => e.into_mut(),
        Entry::Vacant(e) => e.insert(ShmArena::open(name)?),
    };
    // Atomically decrements ref_count in the shared arena
    arena.release_slot(usize::try_from(slot_id)?)?;
    Ok(())
}

fn process_line(arenas: &mut HashMap<String, ShmArena>, line: &[u8]) -> Result<()> {
    let meta: Value = serde_json::from_slice(line).context("invalid JSON")?;
    if !meta.is_object() {
        bail!("not a JSON object");
    }
    if let Some(mem) = meta.get("memory") {
        release(arenas, mem)?;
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

fn main() -> ExitCode {
    match run() {
        Ok(0) => ExitCode::SUCCESS,
        Ok(failed) => {
            eprintln!("vpipe-sink: {} line(s) failed", failed);
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("vpipe-sink: {:#}", e);
            ExitCode::FAILURE
        }
    }
}
