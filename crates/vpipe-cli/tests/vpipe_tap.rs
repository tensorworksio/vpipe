//! vpipe-tap, from outside: the lines it passes on, and what its socket answers.

mod common;

use common::{acquire, wait_at_most, write_frame_id, ShmGuard};
use libvpipe_shm::ShmArena;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Output, Stdio};
use std::time::{Duration, Instant};

const TAP: &str = env!("CARGO_BIN_EXE_vpipe-tap");
const TIMEOUT: Duration = Duration::from_secs(10);

/// A 4x2 RGB frame
const SHAPE: [usize; 3] = [2, 4, 3];
const FRAME_BYTES: usize = 24;

/// A socket path of its own, removed when dropped
struct Socket(PathBuf);

impl Socket {
    fn new(test: &str) -> Self {
        let name = format!("vpipe_tap_{test}_{}.sock", std::process::id());
        Self(std::env::temp_dir().join(name))
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct Tap {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

impl Tap {
    fn start(socket: &Socket) -> Self {
        let mut child = Command::new(TAP)
            .arg("--socket")
            .arg(&socket.0)
            .args(["--name", "cam"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let (stdin, stdout) = (child.stdin.take(), child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        }
    }

    /// Writes a line and waits until it comes out, the same
    fn pass(&mut self, line: &str) {
        writeln!(self.stdin.as_mut().unwrap(), "{line}").unwrap();
        let mut out = String::new();
        self.stdout.read_line(&mut out).unwrap();
        assert_eq!(out, format!("{line}\n"));
    }

    fn end(mut self) -> (Option<i32>, String) {
        drop(self.stdin.take());
        self.exit()
    }

    fn exit(&mut self) -> (Option<i32>, String) {
        let status = wait_at_most(&mut self.child, TIMEOUT);
        let mut stderr = String::new();
        let mut pipe = self.child.stderr.take().unwrap();
        pipe.read_to_string(&mut stderr).unwrap();
        (status.code(), stderr)
    }
}

impl Drop for Tap {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct Client(UnixStream);

impl Client {
    /// Connects as soon as the tap listens, and reads its hello
    fn connect(socket: &Socket) -> Self {
        let deadline = Instant::now() + TIMEOUT;
        let stream = loop {
            match UnixStream::connect(&socket.0) {
                Ok(stream) => break stream,
                Err(e) if Instant::now() > deadline => panic!("no tap: {e}"),
                Err(_) => std::thread::sleep(Duration::from_millis(5)),
            }
        };
        stream.set_read_timeout(Some(TIMEOUT)).unwrap();
        let mut client = Self(stream);
        assert_eq!(client.receive(), (golden("hello"), vec![]));
        client
    }

    fn send(&mut self, header: &Value) {
        let header = header.to_string();
        let mut message = (header.len() as u32).to_le_bytes().to_vec();
        message.extend([0; 4]);
        message.extend(header.as_bytes());
        self.0.write_all(&message).unwrap();
    }

    fn receive(&mut self) -> (Value, Vec<u8>) {
        let mut length = || {
            let mut bytes = [0; 4];
            self.0.read_exact(&mut bytes).unwrap();
            u32::from_le_bytes(bytes) as usize
        };
        let (header_length, payload_length) = (length(), length());
        let (mut header, mut payload) = (vec![0; header_length], vec![0; payload_length]);
        self.0.read_exact(&mut header).unwrap();
        self.0.read_exact(&mut payload).unwrap();
        (serde_json::from_slice(&header).unwrap(), payload)
    }

    /// Asks for frames, and waits until the tap knows it: it reads the messages in
    /// order, and answers the second one with an error
    fn subscribe(&mut self, asked: &Value) {
        self.send(asked);
        self.send(&json!({"type": "anything else"}));
        assert_eq!(self.receive(), (golden("error"), vec![]));
    }

    /// Whether something came to read, within a few milliseconds
    fn has_more(&self) -> bool {
        let mut fd = libc::pollfd {
            fd: self.0.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one pollfd, which outlives the call
        unsafe { libc::poll(&mut fd, 1, 5) > 0 }
    }

    fn is_closed(&mut self) -> bool {
        matches!(self.0.read(&mut [0]), Ok(0))
    }
}

/// A message of the golden file, which the programs that read a tap are tested on
fn golden(name: &str) -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/interface/tap/messages.json"
    );
    let messages: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    messages[name].clone()
}

fn arena(guard: &ShmGuard) -> ShmArena {
    ShmArena::create(&guard.0, 2, FRAME_BYTES).unwrap()
}

/// Fills a slot: pixel n of the frame is (10 n, 0, 255)
fn fill(arena: &ShmArena) -> usize {
    let slot = acquire(arena);
    let pixels: Vec<u8> = (0..8).flat_map(|n| [n * 10, 0, 255]).collect();
    let payload = arena.payload_ptr(slot).unwrap();
    // SAFETY: the slot was just acquired, and holds FRAME_BYTES
    unsafe { std::ptr::copy_nonoverlapping(pixels.as_ptr(), payload, FRAME_BYTES) };
    slot
}

fn line(guard: &ShmGuard, slot: usize) -> String {
    let memory = json!({"shm_name": guard.0, "slot_id": slot, "shape": SHAPE});
    json!({"frame_id": slot, "memory": memory}).to_string()
}

fn everything() -> Value {
    json!({"type": "subscribe", "frames": true})
}

#[test]
fn sends_a_frame_with_its_line_as_the_golden_file_says() {
    let (guard, socket) = (ShmGuard::new("tap_golden"), Socket::new("golden"));
    let arena = arena(&guard);
    let slot = fill(&arena);
    let mut tap = Tap::start(&socket);
    let mut client = Client::connect(&socket);

    let mut asked = golden("subscribe");
    asked["shm_name"] = json!(guard.0);
    client.subscribe(&asked);
    let mut expected = golden("frame");
    expected["shm_name"] = json!(guard.0);
    expected["line"]["memory"]["shm_name"] = json!(guard.0);
    tap.pass(&expected["line"].to_string());

    let (header, payload) = client.receive();
    assert_eq!(header, expected);
    // 4x2 reduced to 2x1: the averages of 0, 10, 40, 50 and of 20, 30, 60, 70
    assert_eq!(payload, [25, 0, 255, 45, 0, 255]);
    // It only watches
    assert_eq!(arena.ref_count(slot).unwrap(), 1);

    let (status, stderr) = tap.end();
    assert_eq!((status, stderr.as_str()), (Some(0), ""));
    assert_eq!(client.receive(), (golden("end"), vec![]));
    assert!(client.is_closed());
    assert!(!socket.0.exists());
}

#[test]
fn passes_any_line_on_without_reading_it_when_nobody_watches() {
    let socket = Socket::new("bytes");
    let mut tap = Tap::start(&socket);
    let mut client = Client::connect(&socket);
    // Not even JSON, and no frame was asked for
    for text in ["", "  not JSON", r#"{"b": 1.10, "a": 2}"#] {
        tap.pass(text);
    }
    client.subscribe(&everything());
    client.subscribe(&json!({"type": "subscribe"}));
    tap.pass("still not JSON");
    assert_eq!(tap.end(), (Some(0), String::new()));
    assert_eq!(client.receive(), (golden("end"), vec![]));
}

#[test]
fn a_line_it_cannot_read_goes_on_and_is_reported_once() {
    let (guard, socket) = (ShmGuard::new("tap_stale"), Socket::new("stale"));
    let arena = arena(&guard);
    let (stale, fresh) = (fill(&arena), fill(&arena));
    let stale_line = line(&guard, stale);
    // Released too early, and filled with another frame
    write_frame_id(&arena, stale, 77);
    let mut tap = Tap::start(&socket);
    let mut client = Client::connect(&socket);
    client.subscribe(&everything());

    tap.pass(&stale_line);
    tap.pass("not JSON");
    tap.pass(&line(&guard, fresh));
    let (header, payload) = client.receive();
    assert_eq!(
        header["frame_id"],
        json!(fresh),
        "only the fresh one is sent"
    );
    assert_eq!(header["pts_ns"], Value::Null);
    assert_eq!(payload.len(), FRAME_BYTES);

    let (status, stderr) = tap.end();
    assert_eq!(status, Some(0));
    assert_eq!(stderr.lines().count(), 1, "{stderr}");
    assert!(stderr.starts_with("vpipe-tap: line 1: "), "{stderr}");
}

#[test]
fn a_stalled_client_holds_nothing_back() {
    let (guard, socket) = (ShmGuard::new("tap_stalled"), Socket::new("stalled"));
    // Larger than what a socket keeps: the tap can't even write one frame
    let shape = [1080, 1920, 3];
    let arena = ShmArena::create(&guard.0, 1, 1080 * 1920 * 3).unwrap();
    let slot = acquire(&arena);
    let memory = json!({"shm_name": guard.0, "slot_id": slot, "shape": shape});
    let text = json!({"frame_id": slot, "memory": memory}).to_string();
    let mut tap = Tap::start(&socket);
    let mut stalled = Client::connect(&socket);
    stalled.subscribe(&everything());
    let mut reader = Client::connect(&socket);
    reader.subscribe(&json!({"type": "subscribe", "frames": true, "max_width": 16}));

    for _ in 0..20 {
        tap.pass(&text);
        // The other client gets every frame meanwhile
        assert_eq!(reader.receive().0["skipped"], 0);
        reader.subscribe(&json!({"type": "subscribe", "frames": true, "max_width": 16}));
    }
    // It reads again: the frame that it was sent first, then the next one, which says
    // how many it missed
    assert_eq!(stalled.receive().1.len(), 1080 * 1920 * 3);
    let mut passed = 20;
    while !stalled.has_more() {
        tap.pass(&text);
        passed += 1;
    }
    let missed = stalled.receive().0["skipped"].as_u64().unwrap();
    assert!((19..passed).contains(&missed), "{missed} of {passed}");
    // Nor does one that is gone, or stalled at the end
    drop(reader);
    tap.pass(&text);
    let started = Instant::now();
    assert_eq!(tap.end().0, Some(0));
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[test]
fn only_one_tap_listens_on_a_socket() {
    let socket = Socket::new("busy");
    let start = |path: &PathBuf| -> Output {
        let mut tap = Command::new(TAP);
        tap.arg("--socket").arg(path).output().unwrap()
    };
    // Left by a tap that was killed: nobody listens, so it is replaced
    drop(UnixListener::bind(&socket.0).unwrap());
    // A child that another test spawns can hold a copy of it until its exec
    while UnixStream::connect(&socket.0).is_ok() {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(socket.0.exists());
    let tap = Tap::start(&socket);
    Client::connect(&socket);
    let mode = std::fs::metadata(&socket.0).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);

    let second = start(&socket.0);
    assert_eq!(second.status.code(), Some(1));
    let stderr = String::from_utf8(second.stderr).unwrap();
    assert!(stderr.contains("another program listens"), "{stderr}");
    assert!(socket.0.exists(), "it isn't the second one's to remove");
    assert_eq!(tap.end().0, Some(0));

    // Another file is never removed
    std::fs::write(&socket.0, "notes").unwrap();
    assert_eq!(start(&socket.0).status.code(), Some(1));
    assert_eq!(std::fs::read_to_string(&socket.0).unwrap(), "notes");
}

#[test]
fn the_socket_is_removed_on_a_signal() {
    let socket = Socket::new("signal");
    let mut tap = Tap::start(&socket);
    Client::connect(&socket);
    // SAFETY: kill() touches no memory of this process
    unsafe { libc::kill(tap.child.id() as libc::pid_t, libc::SIGTERM) };
    assert_eq!(tap.exit(), (Some(130), String::new()));
    assert!(!socket.0.exists());
}

#[test]
fn stops_with_the_next_stage() {
    let socket = Socket::new("closed");
    let mut tap = Tap::start(&socket);
    Client::connect(&socket);
    // Closes the pipe that the tap writes to, while no line comes
    let (reader, _) = std::io::pipe().unwrap();
    drop(std::mem::replace(
        &mut tap.stdout,
        BufReader::new(ChildStdout::from(std::os::fd::OwnedFd::from(reader))),
    ));
    let (status, stderr) = tap.exit();
    assert_eq!(status, Some(1), "{stderr}");
    assert!(stderr.contains("stdout closed by the next stage"));
    assert!(!socket.0.exists());
}
