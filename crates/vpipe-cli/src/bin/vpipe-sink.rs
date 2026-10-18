use anyhow::Result;
use libvpipe_shm::ShmArena;
use serde_json::Value;
use std::collections::HashMap;
use std::io::{self, BufRead, Write};

fn main() -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    let mut arenas: HashMap<String, ShmArena> = HashMap::new();

    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }

        let meta: Value = serde_json::from_str(&line)?;
        if let Some(mem) = meta.get("memory") {
            let name = mem["shm_name"].as_str().unwrap();
            let num_slots = mem["num_slots"].as_u64().unwrap() as usize;
            let shape = mem["shape"].as_array().unwrap();
            let frame_bytes = (shape[0].as_u64().unwrap()
                * shape[1].as_u64().unwrap()
                * shape[2].as_u64().unwrap()) as usize;
            let slot_id = mem["slot_id"].as_u64().unwrap() as usize;

            let arena = arenas
                .entry(name.to_string())
                .or_insert_with(|| ShmArena::open(name, num_slots, frame_bytes).unwrap());

            // Atomically decrements ref_count in /dev/shm
            arena.release_slot(slot_id)?;
        }
        writeln!(stdout, "{}", line)?;
    }
    Ok(())
}
