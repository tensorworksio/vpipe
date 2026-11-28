//! End-to-end tests: run the `vpipe-top` binary next to real arenas and check what it
//! prints, with its output piped (so once, without colors).

mod common;

use common::ShmGuard;
use libvpipe_shm::{FrameMeta, ShmArena};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const FRAME_BYTES: usize = 64 * 64 * 3;

fn vpipe_top(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_vpipe-top"))
        .args(args)
        .output()
        .expect("failed to run vpipe-top");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

/// The lines of one arena's block: from its name to the next blank line
fn block(text: &str, name: &str) -> Vec<String> {
    text.lines()
        .skip_while(|line| !line.starts_with(&format!("{name}  ")))
        .take_while(|line| !line.is_empty())
        .map(str::to_string)
        .collect()
}

#[test]
fn shows_each_arena_with_its_busy_slots_and_processes() {
    let guard = ShmGuard::new("top_live");
    let arena = ShmArena::create(&guard.0, 4, FRAME_BYTES).unwrap();
    let slot = arena.acquire_free_slot(0).unwrap();
    let timestamp_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;
    let meta = FrameMeta {
        width: 64,
        height: 64,
        channels: 3,
        frame_id: 7,
        timestamp_ns,
    };
    arena.write_frame_meta(slot, &meta).unwrap();

    // Without a terminal it prints once and exits, without colors
    let text = vpipe_top(&[]);
    assert!(text.starts_with("vpipe-top  "), "{text}");
    assert!(!text.contains('\x1b'), "{text}");

    let lines = block(&text, &guard.0);
    assert!(lines[0].contains("64×64 · 4 slots"), "{text}");
    assert!(lines[0].contains("newest frame #7"), "{text}");
    assert_eq!(lines[1], "  slots  █░░░  1/4 busy");
    assert!(
        lines[2].starts_with("         oldest: slot 0, frame #7, held ")
            && lines[2].ends_with(" ms, the newest"),
        "{text}"
    );
    // This test maps the arena: it is listed, one line per process
    let pid = std::process::id().to_string();
    assert!(
        lines[2..]
            .iter()
            .any(|line| line.split_whitespace().next() == Some(pid.as_str())),
        "{text}"
    );
}

#[test]
fn shows_the_slot_held_the_longest() {
    let guard = ShmGuard::new("top_held");
    let arena = ShmArena::create(&guard.0, 4, FRAME_BYTES).unwrap();
    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;
    // Slot 0 holds frame 3 since 30 s (a leak), slot 1 the newest frame, and slot 2
    // is being filled by the source: no frame yet
    for (frame_id, timestamp_ns) in [(3, now_ns - 30_000_000_000), (40, now_ns)] {
        let slot = arena.acquire_free_slot(0).unwrap();
        let meta = FrameMeta {
            width: 64,
            height: 64,
            channels: 3,
            frame_id,
            timestamp_ns,
        };
        arena.write_frame_meta(slot, &meta).unwrap();
    }
    arena.acquire_free_slot(0).unwrap();

    let lines = block(&vpipe_top(&["--once"]), &guard.0);

    assert!(lines[0].contains("newest frame #40"), "{lines:?}");
    assert_eq!(lines[1], "  slots  ███░  3/4 busy");
    assert!(
        lines[2].starts_with("         oldest: slot 0, frame #3, held 30.")
            && lines[2].ends_with(" s, 37 frames behind"),
        "{lines:?}"
    );
}

#[test]
fn an_arena_no_process_maps_is_stale() {
    let guard = ShmGuard::new("top_stale");
    // Created, then unmapped: like a source killed with SIGKILL
    drop(ShmArena::create(&guard.0, 2, FRAME_BYTES).unwrap());

    let text = vpipe_top(&["--once"]);

    let lines = block(&text, &guard.0);
    assert!(lines[0].contains("2 slots"), "{text}");
    assert_eq!(lines[1], "  slots  ░░  0/2 busy");
    assert_eq!(
        lines[2],
        format!(
            "  stale: no process maps it, remove it with: rm {}",
            guard.path().display()
        )
    );
}
