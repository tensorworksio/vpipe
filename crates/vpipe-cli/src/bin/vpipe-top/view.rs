//! What vpipe-top shows: a snapshot of every arena of `shm_dir()`, and how it is
//! drawn as text.

use crate::procs::{self, Process};
use libvpipe_shm::{shm_dir, ShmArena};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::CString;
use std::fmt::Write as _;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Slots drawn per row of the slot bar
const SLOTS_PER_ROW: usize = 64;
/// Width of the bar of the directory's usage
const USAGE_BAR: usize = 20;

/// One arena, as read at one point in time
#[derive(Debug, Clone)]
pub struct ArenaView {
    /// Name, as in the JSON lines: `/vpipe_cam1`
    pub name: String,
    pub path: PathBuf,
    pub file_bytes: u64,
    /// `ref_count` of each slot
    pub ref_counts: Vec<u32>,
    /// Width and height of the newest frame, once the source wrote one
    pub frame_size: Option<(u32, u32)>,
    /// Channels of the newest frame, once the source wrote one
    pub channels: Option<u32>,
    /// `frame_id` and `timestamp_ns` of the newest frame
    pub newest: Option<(u64, u64)>,
    /// The busy slot that holds the oldest frame: the one held the longest
    pub oldest_busy: Option<Held>,
    /// Frames decoded per second by the source (dropped ones included), from the
    /// growth of the newest `frame_id` since the previous snapshot
    pub fps: Option<f64>,
    pub procs: Vec<Process>,
}

/// A busy slot, and the frame it holds
#[derive(Debug, Clone, PartialEq)]
pub struct Held {
    pub slot: usize,
    pub frame_id: u64,
    /// When the source wrote the frame
    pub timestamp_ns: u64,
}

#[derive(Debug, Clone)]
pub struct Snapshot {
    pub dir: PathBuf,
    /// Bytes used and in total on the directory's file system
    pub usage: Option<(u64, u64)>,
    pub arenas: Vec<ArenaView>,
    pub now_ns: u64,
}

/// Keeps every arena mapped between two snapshots (mapped once per process, like
/// every stage), and the newest frame of each, to compute its frame rate.
#[derive(Default)]
pub struct Monitor {
    arenas: HashMap<String, ShmArena>,
    previous: HashMap<String, (Instant, u64)>,
}

impl Monitor {
    pub fn snapshot(&mut self) -> Snapshot {
        let dir = shm_dir();
        let users = procs::mapping_processes(&dir);
        let mut views = Vec::new();
        let mut seen = Vec::new();
        for (file_name, path, file_bytes) in own_files(&dir) {
            let name = format!("/{file_name}");
            if !self.arenas.contains_key(&name) {
                // Not a vpipe arena (or not readable): skipped
                let Ok(arena) = ShmArena::open(&name) else {
                    continue;
                };
                self.arenas.insert(name.clone(), arena);
            }
            seen.push(name.clone());
            let arena = &self.arenas[&name];
            let mut view = read_arena(arena, name, path, file_bytes);
            view.procs = users.get(&file_name).cloned().unwrap_or_default();
            view.fps = self.fps(&view);
            views.push(view);
        }
        // Arenas whose file is gone: unmapped, so their memory is given back
        self.arenas.retain(|name, _| seen.contains(name));
        self.previous.retain(|name, _| seen.contains(name));
        Snapshot {
            usage: usage(&dir),
            dir,
            arenas: views,
            now_ns: now_ns(),
        }
    }

    fn fps(&mut self, view: &ArenaView) -> Option<f64> {
        let (frame_id, _) = view.newest?;
        let now = Instant::now();
        let previous = self.previous.insert(view.name.clone(), (now, frame_id));
        let (at, previous_id) = previous?;
        let secs = now.duration_since(at).as_secs_f64();
        (secs > 0.0 && frame_id >= previous_id).then(|| (frame_id - previous_id) as f64 / secs)
    }
}

/// The regular files of `dir` that belong to this user, sorted by name
fn own_files(dir: &Path) -> Vec<(String, PathBuf, u64)> {
    let uid = unsafe { libc::getuid() };
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let meta = entry.metadata().ok()?;
            let name = entry.file_name().into_string().ok()?;
            (meta.is_file() && meta.uid() == uid).then(|| (name, entry.path(), meta.len()))
        })
        .collect();
    files.sort();
    files
}

fn read_arena(arena: &ShmArena, name: String, path: PathBuf, file_bytes: u64) -> ArenaView {
    let slots = 0..arena.num_slots();
    let ref_counts: Vec<u32> = slots
        .clone()
        .map(|slot| arena.ref_count(slot).unwrap_or(0))
        .collect();
    // A slot being filled has no timestamp yet: the source holds it, not a stage
    let oldest_busy = slots
        .clone()
        .filter(|&slot| ref_counts[slot] > 0)
        .filter_map(|slot| Some((slot, arena.frame_meta(slot).ok()?)))
        .filter(|(_, meta)| meta.timestamp_ns != 0)
        .min_by_key(|(_, meta)| meta.timestamp_ns)
        .map(|(slot, meta)| Held {
            slot,
            frame_id: meta.frame_id,
            timestamp_ns: meta.timestamp_ns,
        });
    // The newest frame the source wrote: a slot never written has no timestamp
    let newest = slots
        .filter_map(|slot| arena.frame_meta(slot).ok())
        .filter(|meta| meta.timestamp_ns != 0)
        .max_by_key(|meta| meta.frame_id);
    ArenaView {
        name,
        path,
        file_bytes,
        ref_counts,
        frame_size: newest.as_ref().map(|meta| (meta.width, meta.height)),
        channels: newest.as_ref().map(|meta| meta.channels),
        newest: newest
            .as_ref()
            .map(|meta| (meta.frame_id, meta.timestamp_ns)),
        oldest_busy,
        fps: None,
        procs: Vec::new(),
    }
}

/// The busy slot held the longest: how long, and how many frames came after its own.
/// A slot leaked by a stage stays behind while the other slots cycle.
fn held_longest(held: &Held, arena: &ArenaView, now_ns: u64, style: &Style) -> String {
    let age_ms = now_ns.saturating_sub(held.timestamp_ns) as f64 / 1e6;
    let age = if age_ms < 1000.0 {
        format!("{age_ms:.0} ms")
    } else {
        format!("{:.1} s", age_ms / 1000.0)
    };
    let behind = match arena
        .newest
        .map_or(0, |(newest, _)| newest.saturating_sub(held.frame_id))
    {
        0 => "the newest".to_string(),
        1 => "1 frame behind".to_string(),
        n => format!("{n} frames behind"),
    };
    let text = format!(
        "oldest: slot {}, frame #{}, held {age}, {behind}",
        held.slot, held.frame_id
    );
    if age_ms < 1000.0 {
        text
    } else {
        style.yellow(&text)
    }
}

/// Bytes used and in total on the file system of `dir`
fn usage(dir: &Path) -> Option<(u64, u64)> {
    let path = CString::new(dir.as_os_str().as_bytes()).ok()?;
    let mut stats: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(path.as_ptr(), &mut stats) } != 0 {
        return None;
    }
    // The field types differ between Linux (u64) and macOS (u32)
    #[allow(clippy::unnecessary_cast)]
    let (blocks, free, size) = (
        stats.f_blocks as u64,
        stats.f_bfree as u64,
        stats.f_frsize as u64,
    );
    Some(((blocks - free) * size, blocks * size))
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

/// Terminal colors, or none
pub struct Style {
    pub color: bool,
}

impl Style {
    fn paint(&self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }
    fn bold(&self, text: &str) -> String {
        self.paint("1", text)
    }
    fn dim(&self, text: &str) -> String {
        self.paint("2", text)
    }
    fn green(&self, text: &str) -> String {
        self.paint("32", text)
    }
    fn yellow(&self, text: &str) -> String {
        self.paint("33", text)
    }
    fn red(&self, text: &str) -> String {
        self.paint("31", text)
    }
}

pub fn human(bytes: u64) -> String {
    let mut size = bytes as f64;
    for unit in ["B", "KiB", "MiB", "GiB"] {
        if size < 1024.0 || unit == "GiB" {
            return if unit == "B" {
                format!("{bytes} B")
            } else {
                format!("{size:.1} {unit}")
            };
        }
        size /= 1024.0;
    }
    unreachable!()
}

/// Machine-readable snapshot for `vpipe-top --json` (`interface/README.md`)
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TopJson {
    pub interface: u32,
    pub t_ns: u64,
    pub shm_dir: String,
    pub filesystem: Option<FilesystemJson>,
    pub arenas: Vec<ArenaJson>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilesystemJson {
    pub used_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArenaJson {
    pub shm_name: String,
    pub bytes: u64,
    pub slots: usize,
    pub busy: usize,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub channels: Option<u32>,
    pub fps: Option<f64>,
    pub newest: Option<NewestJson>,
    pub oldest: Option<OldestJson>,
    pub ref_counts: Vec<u32>,
    pub processes: Vec<ProcessJson>,
    pub stale: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NewestJson {
    pub frame_id: u64,
    pub age_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OldestJson {
    pub slot: usize,
    pub frame_id: u64,
    pub held_ms: f64,
    pub behind: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessJson {
    pub pid: u32,
    pub command: String,
}

fn round1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

pub fn to_json(snapshot: &Snapshot) -> TopJson {
    let arenas = snapshot
        .arenas
        .iter()
        .map(|arena| {
            let slots = arena.ref_counts.len();
            let busy = arena.ref_counts.iter().filter(|&&c| c > 0).count();
            let (width, height) = match arena.frame_size {
                Some((w, h)) => (Some(w), Some(h)),
                None => (None, None),
            };
            let newest = arena.newest.map(|(frame_id, ts)| NewestJson {
                frame_id,
                age_ms: round1(snapshot.now_ns.saturating_sub(ts) as f64 / 1e6),
            });
            let oldest = arena.oldest_busy.as_ref().map(|held| OldestJson {
                slot: held.slot,
                frame_id: held.frame_id,
                held_ms: round1(snapshot.now_ns.saturating_sub(held.timestamp_ns) as f64 / 1e6),
                behind: arena
                    .newest
                    .map_or(0, |(newest_id, _)| newest_id.saturating_sub(held.frame_id)),
            });
            ArenaJson {
                shm_name: arena.name.clone(),
                bytes: arena.file_bytes,
                slots,
                busy,
                width,
                height,
                channels: arena.channels,
                fps: arena.fps.map(round1),
                newest,
                oldest,
                ref_counts: arena.ref_counts.clone(),
                processes: arena
                    .procs
                    .iter()
                    .map(|p| ProcessJson {
                        pid: p.pid,
                        command: p.command.clone(),
                    })
                    .collect(),
                stale: arena.procs.is_empty(),
            }
        })
        .collect();
    TopJson {
        interface: 1,
        t_ns: snapshot.now_ns,
        shm_dir: snapshot.dir.to_string_lossy().into_owned(),
        filesystem: snapshot
            .usage
            .map(|(used_bytes, total_bytes)| FilesystemJson {
                used_bytes,
                total_bytes,
            }),
        arenas,
    }
}

/// Draws a snapshot. `width` cuts the process lines to the terminal's width.
pub fn render(snapshot: &Snapshot, style: &Style, width: Option<usize>) -> String {
    let mut out = String::new();
    let dir = snapshot.dir.display();
    match snapshot.usage {
        Some((used, total)) => {
            let share = used as f64 / total.max(1) as f64;
            let filled = ((share * USAGE_BAR as f64).round() as usize).min(USAGE_BAR);
            let bar = "█".repeat(filled) + &"░".repeat(USAGE_BAR - filled);
            let bar = match share {
                s if s >= 0.9 => style.red(&bar),
                s if s >= 0.7 => style.yellow(&bar),
                _ => style.green(&bar),
            };
            let _ = writeln!(
                out,
                "{}  {dir}  {} of {} used  {bar}  {:.0}%",
                style.bold("vpipe-top"),
                human(used),
                human(total),
                share * 100.0
            );
        }
        None => {
            let _ = writeln!(out, "{}  {dir}", style.bold("vpipe-top"));
        }
    }
    if snapshot.arenas.is_empty() {
        let _ = writeln!(out, "\n{}", style.dim("no vpipe arena"));
    }
    for arena in &snapshot.arenas {
        out.push('\n');
        render_arena(&mut out, arena, snapshot.now_ns, style, width);
    }
    out
}

fn render_arena(
    out: &mut String,
    arena: &ArenaView,
    now_ns: u64,
    style: &Style,
    width: Option<usize>,
) {
    let mut facts = Vec::new();
    if let Some((w, h)) = arena.frame_size {
        facts.push(format!("{w}×{h}"));
    }
    facts.push(format!("{} slots", arena.ref_counts.len()));
    facts.push(human(arena.file_bytes));
    if let Some(fps) = arena.fps {
        facts.push(format!("{fps:.1} fps"));
    }
    if let Some((frame_id, timestamp_ns)) = arena.newest {
        let age_ms = now_ns.saturating_sub(timestamp_ns) as f64 / 1e6;
        let age = if age_ms < 1000.0 {
            format!("newest frame #{frame_id}, {age_ms:.0} ms old")
        } else {
            style.yellow(&format!(
                "newest frame #{frame_id}, {:.0} s old",
                age_ms / 1000.0
            ))
        };
        facts.push(age);
    }
    let _ = writeln!(out, "{}  {}", style.bold(&arena.name), facts.join(" · "));

    let busy = arena.ref_counts.iter().filter(|&&r| r > 0).count();
    for (row, counts) in arena.ref_counts.chunks(SLOTS_PER_ROW).enumerate() {
        let cells: String = counts
            .iter()
            .map(|&count| match count {
                0 => style.dim("░"),
                1 => style.green("█"),
                _ => style.yellow("█"),
            })
            .collect();
        let label = if row == 0 { "slots" } else { "" };
        let total = if row == 0 {
            format!("  {busy}/{} busy", arena.ref_counts.len())
        } else {
            String::new()
        };
        let _ = writeln!(out, "  {label:<5}  {cells}{total}");
    }
    if let Some(held) = &arena.oldest_busy {
        let _ = writeln!(
            out,
            "  {:<5}  {}",
            "",
            held_longest(held, arena, now_ns, style)
        );
    }

    if arena.procs.is_empty() {
        let stale = format!(
            "stale: no process maps it, remove it with: rm {}",
            arena.path.display()
        );
        let _ = writeln!(out, "  {}", style.red(&stale));
    }
    for proc in &arena.procs {
        let line = format!("{:>7}  {}", proc.pid, proc.command);
        let line = match width {
            Some(width) if line.chars().count() > width.saturating_sub(2) => line
                .chars()
                .take(width.saturating_sub(3))
                .chain(std::iter::once('…'))
                .collect(),
            _ => line,
        };
        let _ = writeln!(out, "  {line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arena(name: &str, ref_counts: Vec<u32>, procs: &[(u32, &str)]) -> ArenaView {
        ArenaView {
            name: name.into(),
            path: PathBuf::from(format!("/dev/shm{name}")),
            file_bytes: 44_236_864,
            ref_counts,
            frame_size: Some((1280, 720)),
            channels: Some(3),
            newest: Some((1042, 1_000_000_000 - 12_000_000)),
            oldest_busy: None,
            fps: Some(25.0),
            procs: procs
                .iter()
                .map(|&(pid, command)| Process {
                    pid,
                    command: command.into(),
                })
                .collect(),
        }
    }

    fn snapshot(arenas: Vec<ArenaView>) -> Snapshot {
        Snapshot {
            dir: "/dev/shm".into(),
            usage: Some((158_000_000, 8_000_000_000)),
            arenas,
            now_ns: 1_000_000_000,
        }
    }

    #[test]
    fn two_pipelines_are_drawn_one_block_each() {
        let mut counts = vec![0; 16];
        counts[..2].copy_from_slice(&[1, 2]);
        let text = render(
            &snapshot(vec![
                arena(
                    "/vpipe_cam1",
                    counts,
                    &[(10, "vpipe-source --device 0"), (11, "vpipe-sink")],
                ),
                arena("/vpipe_cam2", vec![0; 4], &[]),
            ]),
            &Style { color: false },
            None,
        );
        let expected = "\
vpipe-top  /dev/shm  150.7 MiB of 7.5 GiB used  ░░░░░░░░░░░░░░░░░░░░  2%

/vpipe_cam1  1280×720 · 16 slots · 42.2 MiB · 25.0 fps · newest frame #1042, 12 ms old
  slots  ██░░░░░░░░░░░░░░  2/16 busy
       10  vpipe-source --device 0
       11  vpipe-sink

/vpipe_cam2  1280×720 · 4 slots · 42.2 MiB · 25.0 fps · newest frame #1042, 12 ms old
  slots  ░░░░  0/4 busy
  stale: no process maps it, remove it with: rm /dev/shm/vpipe_cam2
";
        assert_eq!(text, expected);
    }

    #[test]
    fn long_pools_wrap_and_long_commands_are_cut() {
        let text = render(
            &snapshot(vec![arena(
                "/vpipe_big",
                vec![1; 70],
                &[(10, "vpipe-detect --onnx a-model-with-a-very-long-name.onnx")],
            )]),
            &Style { color: false },
            Some(30),
        );
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[3], format!("  slots  {}  70/70 busy", "█".repeat(64)));
        assert_eq!(lines[4], format!("         {}", "█".repeat(6)));
        // Cut to the terminal's width, with an ellipsis
        assert_eq!(lines[5], "       10  vpipe-detect --onn…");
        assert_eq!(lines[5].chars().count(), 30);
    }

    #[test]
    fn colors_show_the_references_of_each_slot() {
        let text = render(
            &snapshot(vec![arena("/vpipe_cam1", vec![0, 1, 2], &[(10, "x")])]),
            &Style { color: true },
            None,
        );
        assert!(text.contains("\x1b[2m░\x1b[0m\x1b[32m█\x1b[0m\x1b[33m█\x1b[0m"));
    }

    #[test]
    fn the_slot_held_longest_is_shown_under_the_slots() {
        let mut view = arena("/vpipe_cam1", vec![1, 1, 0, 0], &[(10, "x")]);
        view.oldest_busy = Some(Held {
            slot: 1,
            frame_id: 1041,
            timestamp_ns: 1_000_000_000 - 52_000_000,
        });
        let text = render(&snapshot(vec![view.clone()]), &Style { color: false }, None);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[3], "  slots  ██░░  2/4 busy");
        assert_eq!(
            lines[4],
            "         oldest: slot 1, frame #1041, held 52 ms, 1 frame behind"
        );

        // A leak: held for a minute while 1000 newer frames went through, in yellow
        view.newest = Some((2041, 61_000_000_000));
        view.oldest_busy = Some(Held {
            slot: 0,
            frame_id: 1041,
            timestamp_ns: 1_000_000_000,
        });
        let mut snap = snapshot(vec![view.clone()]);
        snap.now_ns = 61_500_000_000;
        let text = render(&snap, &Style { color: true }, None);
        assert!(text.contains(
            "\x1b[33moldest: slot 0, frame #1041, held 60.5 s, 1000 frames behind\x1b[0m"
        ));

        view.newest = Some((1041, 1_000_000_000));
        let text = render(&snapshot(vec![view]), &Style { color: false }, None);
        assert!(
            text.contains("frame #1041, held 0 ms, the newest\n"),
            "{text}"
        );
    }

    #[test]
    fn sizes_are_human_readable() {
        assert_eq!(human(512), "512 B");
        assert_eq!(human(2048), "2.0 KiB");
        assert_eq!(human(99_614_720), "95.0 MiB");
        assert_eq!(human(8 << 40), "8192.0 GiB");
    }

    #[test]
    fn json_snapshot_matches_contract_and_golden_file() {
        let mut view = arena("/vpipe_cam1", vec![0, 1, 0, 0], &[(10, "vpipe-source")]);
        view.oldest_busy = Some(Held {
            slot: 1,
            frame_id: 1041,
            timestamp_ns: 1_000_000_000 - 52_000_000,
        });
        let json = to_json(&snapshot(vec![view]));
        assert_eq!(json.interface, 1);
        assert_eq!(json.arenas.len(), 1);
        assert_eq!(json.arenas[0].busy, 1);
        assert_eq!(json.arenas[0].slots, 4);
        assert_eq!(json.arenas[0].channels, Some(3));
        assert!(!json.arenas[0].stale);
        assert_eq!(json.arenas[0].oldest.as_ref().unwrap().behind, 1);

        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../interface/top/snapshot.json");
        let text = std::fs::read_to_string(&path).expect("interface/top/snapshot.json");
        let parsed: TopJson = serde_json::from_str(&text).unwrap();
        let raw: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(serde_json::to_value(&parsed).unwrap(), raw);
    }
}
