//! Which processes map each arena file: `/proc/<pid>/maps` on Linux, `lsof` on
//! macOS, which has no `/proc`.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// The command name of vpipe-top. Every vpipe-top maps every arena only to read
/// it: none counts as a process of the pipelines, or one would keep a stale arena
/// from being reported, and show up under every arena of another vpipe-top.
const MONITOR: &str = "vpipe-top";

/// Whether a process that maps arenas is left out: this one, or another vpipe-top
fn is_monitor(pid: u32, comm: &str, own_pid: u32) -> bool {
    pid == own_pid || comm == MONITOR
}

/// One process that maps an arena
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Process {
    pub pid: u32,
    /// Its command line, or its name when the command line can't be read
    pub command: String,
}

/// Arena file name (in `dir`) → the processes that map it, by pid. Leaves every
/// vpipe-top out, this one included (see [`MONITOR`]).
pub fn mapping_processes(dir: &Path) -> HashMap<String, Vec<Process>> {
    let users = users(dir, std::process::id());
    users
        .into_iter()
        .map(|(name, pids)| {
            let procs = pids
                .into_iter()
                .map(|(pid, comm)| Process {
                    command: command_line(pid).unwrap_or(comm),
                    pid,
                })
                .collect();
            (name, procs)
        })
        .collect()
}

type Users = HashMap<String, BTreeMap<u32, String>>;

#[cfg(target_os = "linux")]
fn users(dir: &Path, own_pid: u32) -> Users {
    let mut users = Users::new();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return users;
    };
    for entry in entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        // Gone, or another user's: skipped
        let Ok(comm) = std::fs::read_to_string(entry.path().join("comm")) else {
            continue;
        };
        let comm = comm.trim();
        if is_monitor(pid, comm, own_pid) {
            continue;
        }
        let Ok(maps) = std::fs::read_to_string(entry.path().join("maps")) else {
            continue;
        };
        for name in arenas_in_maps(&maps, dir) {
            users.entry(name).or_default().insert(pid, comm.to_string());
        }
    }
    users
}

/// The file names in `dir` that a `/proc/<pid>/maps` maps
#[cfg(any(target_os = "linux", test))]
fn arenas_in_maps(maps: &str, dir: &Path) -> Vec<String> {
    let prefix = format!("{}/", dir.display());
    let mut names: Vec<String> = maps
        .lines()
        // address perms offset dev inode path: the path is the 6th field
        .filter_map(|line| line.splitn(6, char::is_whitespace).nth(5))
        .map(str::trim)
        .filter_map(|path| path.strip_prefix(&prefix))
        .map(|name| name.trim_end_matches(" (deleted)").to_string())
        .collect();
    names.sort();
    names.dedup();
    names
}

#[cfg(target_os = "linux")]
fn command_line(pid: u32) -> Option<String> {
    let raw = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    let args: Vec<String> = raw
        .split(|&b| b == 0)
        .filter(|arg| !arg.is_empty())
        .map(|arg| String::from_utf8_lossy(arg).into_owned())
        .collect();
    short_command(&args)
}

#[cfg(target_os = "macos")]
fn users(dir: &Path, own_pid: u32) -> Users {
    // lsof prints the real path: $TMPDIR is a symlink into /private on macOS
    let dir = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    let out = std::process::Command::new("lsof")
        .args(["-w", "-F", "pcn", "+d"])
        .arg(&dir)
        .output();
    match out {
        Ok(out) => parse_lsof(&String::from_utf8_lossy(&out.stdout), &dir, own_pid),
        Err(_) => Users::new(),
    }
}

/// Parses `lsof -F pcn`: one field per line, `p<pid>`, `c<command>`, `n<path>`
#[cfg(any(target_os = "macos", test))]
fn parse_lsof(out: &str, dir: &Path, own_pid: u32) -> Users {
    let mut users = Users::new();
    let (mut pid, mut comm) = (0u32, String::new());
    for line in out.lines() {
        let Some(field) = line.chars().next() else {
            continue;
        };
        let value = &line[field.len_utf8()..];
        match field {
            'p' => (pid, comm) = (value.parse().unwrap_or(0), String::new()),
            'c' => comm = value.to_string(),
            'n' if pid != 0 && !is_monitor(pid, &comm, own_pid) => {
                let path = Path::new(value);
                if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
                    if parent == dir {
                        users
                            .entry(name.to_string_lossy().into_owned())
                            .or_default()
                            .insert(pid, comm.clone());
                    }
                }
            }
            _ => {}
        }
    }
    users
}

#[cfg(target_os = "macos")]
fn command_line(pid: u32) -> Option<String> {
    let out = std::process::Command::new("ps")
        .args(["-o", "args=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    let args: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .map(str::to_string)
        .collect();
    short_command(&args)
}

/// A command line as it reads best in a list: the program's file name, then its
/// arguments. An interpreter running a script (`python3 plugin.py`) keeps both.
fn short_command(args: &[String]) -> Option<String> {
    let (program, rest) = args.split_first()?;
    let program = Path::new(program)
        .file_name()
        .map_or(program.clone(), |name| name.to_string_lossy().into_owned());
    Some(
        std::iter::once(program)
            .chain(rest.iter().cloned())
            .collect::<Vec<_>>()
            .join(" "),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_lines_give_the_arenas_of_the_directory() {
        let maps = "\
7f00-7f10 rw-s 00000000 00:1a 12 /dev/shm/vpipe_cam1
7f10-7f20 rw-s 00000000 00:1a 12 /dev/shm/vpipe_cam1
7f20-7f30 rw-s 00000000 00:1a 13 /dev/shm/vpipe_old (deleted)
7f30-7f40 r-xp 00000000 08:01 99 /usr/lib/libc.so.6
7f40-7f50 rw-p 00000000 00:00 0
7f50-7f60 rw-s 00000000 00:1a 14 /dev/shm/sub/dir
";
        assert_eq!(
            arenas_in_maps(maps, Path::new("/dev/shm")),
            ["sub/dir", "vpipe_cam1", "vpipe_old"]
        );
    }

    #[test]
    fn lsof_output_gives_the_arenas_of_the_directory() {
        let dir = Path::new("/private/var/folders/xy/T");
        let out = format!(
            "p100\ncvpipe-source\nftxt\nn{d}/vpipe_cam1\nf3\nn{d}/other.lock\n\
             p200\ncpython3.14\nftxt\nn{d}/vpipe_cam1\nftxt\nn/usr/lib/dyld\n\
             p300\ncvpipe-top\nftxt\nn{d}/vpipe_cam1\n\
             p400\ncvpipe-top\nftxt\nn{d}/vpipe_cam1\nftxt\nn{d}/vpipe_old\n",
            d = dir.display()
        );
        let users = parse_lsof(&out, dir, 300);
        assert_eq!(users.len(), 2);
        assert_eq!(
            users["vpipe_cam1"],
            BTreeMap::from([(100, "vpipe-source".into()), (200, "python3.14".into())])
        );
        assert_eq!(
            users["other.lock"],
            BTreeMap::from([(100, "vpipe-source".into())])
        );
    }

    #[test]
    fn every_vpipe_top_is_left_out() {
        assert!(is_monitor(300, "vpipe-source", 300));
        assert!(is_monitor(400, "vpipe-top", 300));
        assert!(!is_monitor(400, "vpipe-source", 300));
    }

    #[test]
    fn commands_show_the_program_name_and_the_arguments() {
        let args = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            short_command(&args(&[
                "/home/me/.local/bin/vpipe-source",
                "--device",
                "0"
            ])),
            Some("vpipe-source --device 0".into())
        );
        assert_eq!(
            short_command(&args(&["/usr/bin/python3", "mean_plugin.py"])),
            Some("python3 mean_plugin.py".into())
        );
        assert_eq!(short_command(&[]), None);
    }
}
