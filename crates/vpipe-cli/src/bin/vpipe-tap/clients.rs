//! The clients of a tap. Each one has a mailbox of one frame, that the stage fills and
//! that a thread of its own empties into the socket: a slow client misses frames, and
//! never holds the pipeline back.

use crate::message::{self, Frame, Subscription};
use anyhow::{bail, Context, Result};
use std::collections::VecDeque;
use std::io;
use std::net::Shutdown;
use std::os::unix::fs::FileTypeExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

/// Errors kept for a client that doesn't read them. The next ones are lost
const MAX_ERRORS: usize = 8;

/// How long the end of the input waits for the clients to get it
const LAST_WORDS: Duration = Duration::from_millis(500);

/// Listens on `path`, which only the user can connect to
pub fn listen(path: &Path) -> Result<UnixListener> {
    if let Ok(file) = std::fs::symlink_metadata(path) {
        if !file.file_type().is_socket() {
            bail!("{} exists, and isn't a socket", path.display());
        }
        if UnixStream::connect(path).is_ok() {
            bail!("another program listens on {}", path.display());
        }
        // Left by a tap that was killed
        std::fs::remove_file(path).with_context(|| format!("can't replace {}", path.display()))?;
    }
    // The socket is made with its mode, rather than opened to everyone for an instant.
    // SAFETY: umask() touches no memory, and no other thread runs yet
    let mask = unsafe { libc::umask(0o177) };
    let listener = UnixListener::bind(path);
    unsafe { libc::umask(mask) };
    listener.with_context(|| format!("can't listen on {}", path.display()))
}

/// What a client gets of a line
#[derive(Debug, PartialEq)]
pub enum Turn {
    /// Nothing: it asked for no frame, not for this arena, or not so soon
    Pass,
    /// It wants this frame, and still writes the one before
    Busy,
    Ready,
}

struct State {
    asked: Subscription,
    /// When it may get its next frame. `None`: at once
    due: Option<Instant>,
    mailbox: Option<(Arc<Frame>, Subscription, u64)>,
    /// From the moment its mailbox is filled until the frame is written
    busy: bool,
    skipped: u64,
    errors: VecDeque<String>,
    ended: bool,
    open: bool,
}

pub struct Client {
    state: Mutex<State>,
    changed: Condvar,
    stream: UnixStream,
    /// How many clients want frames, of the whole tap
    watching: Arc<AtomicUsize>,
}

impl Client {
    fn new(stream: UnixStream, watching: Arc<AtomicUsize>) -> Self {
        Client {
            state: Mutex::new(State {
                asked: Subscription::default(),
                due: None,
                mailbox: None,
                busy: false,
                skipped: 0,
                errors: VecDeque::new(),
                ended: false,
                open: true,
            }),
            changed: Condvar::new(),
            stream,
            watching,
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn subscribe(&self, state: &mut State, asked: Subscription) {
        match (state.asked.frames, asked.frames) {
            (false, true) => self.watching.fetch_add(1, Ordering::Relaxed),
            (true, false) => self.watching.fetch_sub(1, Ordering::Relaxed),
            _ => 0,
        };
        state.asked = asked;
        state.due = None;
    }

    fn is_due(&self, now: Instant) -> bool {
        let state = self.lock();
        state.asked.frames && state.due.is_none_or(|due| now >= due)
    }

    /// Whether the client gets the frame of this arena. One that is busy misses it
    fn turn(&self, now: Instant, shm_name: &str) -> Turn {
        let mut state = self.lock();
        let wants = state.asked.frames
            && state.due.is_none_or(|due| now >= due)
            && state
                .asked
                .shm_name
                .as_deref()
                .is_none_or(|name| name == shm_name);
        if !wants {
            Turn::Pass
        } else if state.busy {
            state.skipped += 1;
            state.wait_for_next(now);
            Turn::Busy
        } else {
            Turn::Ready
        }
    }

    fn give(&self, now: Instant, frame: Arc<Frame>) {
        let mut state = self.lock();
        // It may have left, or changed its mind, since its turn
        if state.open && state.asked.frames && !state.busy {
            let skipped = std::mem::take(&mut state.skipped);
            state.mailbox = Some((frame, state.asked.clone(), skipped));
            state.busy = true;
            state.wait_for_next(now);
            self.changed.notify_all();
        }
    }

    /// Reads what the client asks for, until it leaves
    fn read(&self) {
        let mut stream = &self.stream;
        while let Ok(request) = message::receive(&mut stream) {
            let mut state = self.lock();
            if !state.open {
                break;
            }
            match request {
                Ok(asked) => self.subscribe(&mut state, asked),
                Err(reason) if state.errors.len() < MAX_ERRORS => {
                    state.errors.push_back(reason);
                    self.changed.notify_all();
                }
                Err(_) => {}
            }
        }
        self.close();
    }

    /// Writes what the client gets, until it leaves or the input ends
    fn write(&self, name: Option<&str>) -> io::Result<()> {
        let mut stream = &self.stream;
        message::send_hello(&mut stream, name)?;
        let mut state = self.lock();
        while state.open {
            if let Some(reason) = state.errors.pop_front() {
                drop(state);
                message::send_error(&mut stream, &reason)?;
                state = self.lock();
            } else if let Some((frame, asked, skipped)) = state.mailbox.take() {
                drop(state);
                message::send_frame(&mut stream, &frame, &asked, skipped)?;
                // Its pixels can be used again
                drop(frame);
                state = self.lock();
                state.busy = false;
            } else if state.ended {
                drop(state);
                return message::send_end(&mut stream);
            } else {
                state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        }
        Ok(())
    }

    fn close(&self) {
        let mut state = self.lock();
        if state.open {
            self.subscribe(&mut state, Subscription::default());
            state.open = false;
            state.mailbox = None;
            // Ends the read, or the write, of the other thread
            let _ = self.stream.shutdown(Shutdown::Both);
            self.changed.notify_all();
        }
    }

    fn end(&self) {
        self.lock().ended = true;
        self.changed.notify_all();
    }

    fn wait_closed(&self, deadline: Instant) {
        let mut state = self.lock();
        while state.open {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            let waited = self.changed.wait_timeout(state, left);
            state = waited.unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}

impl State {
    /// Plans the next frame after `max_fps`. The times are regular, rather than counted
    /// from each frame: 30 fps limited to 20 would otherwise give 15
    fn wait_for_next(&mut self, now: Instant) {
        self.due = self.asked.max_fps.map(|fps| {
            let interval = Duration::try_from_secs_f64(1.0 / fps).unwrap_or(Duration::MAX);
            let next = self.due.and_then(|due| due.checked_add(interval));
            next.filter(|next| *next + interval.min(Duration::from_secs(1)) > now)
                .or_else(|| now.checked_add(interval))
                // So rarely that the clock can't tell: once in a while
                .unwrap_or(now + Duration::from_secs(86_400))
        });
    }
}

/// Every client of a tap
#[derive(Clone, Default)]
pub struct Clients {
    all: Arc<Mutex<Vec<Arc<Client>>>>,
    watching: Arc<AtomicUsize>,
}

impl Clients {
    fn lock(&self) -> MutexGuard<'_, Vec<Arc<Client>>> {
        self.all.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Welcomes the clients that connect, from a thread of its own
    pub fn welcome(&self, listener: UnixListener, name: Option<String>) -> Result<()> {
        let clients = self.clone();
        let name: Option<Arc<str>> = name.map(Into::into);
        let accept = move || {
            for stream in listener.incoming() {
                // No file or no thread left: the client is lost, not the pipeline
                if stream
                    .and_then(|stream| clients.add(stream, name.clone()))
                    .is_err()
                {
                    thread::sleep(Duration::from_millis(100));
                }
            }
        };
        thread::Builder::new()
            .spawn(accept)
            .context("can't start a thread")?;
        Ok(())
    }

    fn add(&self, stream: UnixStream, name: Option<Arc<str>>) -> io::Result<()> {
        let client = Arc::new(Client::new(stream, Arc::clone(&self.watching)));
        let (reader, writer) = (Arc::clone(&client), Arc::clone(&client));
        self.lock().push(Arc::clone(&client));
        let all = self.clone();
        let write = move || {
            let _ = writer.write(name.as_deref());
            writer.close();
            all.lock().retain(|other| !Arc::ptr_eq(other, &writer));
        };
        let started = thread::Builder::new()
            .spawn(write)
            .and_then(|_| thread::Builder::new().spawn(move || reader.read()));
        if started.is_err() {
            client.close();
            self.lock().retain(|other| !Arc::ptr_eq(other, &client));
        }
        started.map(|_| ())
    }

    /// Whether a client may want the next frame. Without one that wants frames, it
    /// costs one atomic read
    pub fn are_waiting(&self, now: Instant) -> bool {
        self.watching.load(Ordering::Relaxed) > 0
            && self.lock().iter().any(|client| client.is_due(now))
    }

    /// The clients that get the frame of this arena
    pub fn ready(&self, now: Instant, shm_name: &str) -> Vec<Arc<Client>> {
        let mut ready = self.lock().clone();
        ready.retain(|client| client.turn(now, shm_name) == Turn::Ready);
        ready
    }

    /// Tells the clients that the input ended, and waits a moment until they know
    pub fn end(&self) {
        let clients = self.lock().clone();
        clients.iter().for_each(|client| client.end());
        let deadline = Instant::now() + LAST_WORDS;
        for client in clients {
            client.wait_closed(deadline);
        }
    }
}

/// Gives a frame to the clients that were ready for it
pub fn give(clients: Vec<Arc<Client>>, now: Instant, frame: Frame) {
    let frame = Arc::new(frame);
    for client in clients {
        client.give(now, Arc::clone(&frame));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn client(asked: Subscription) -> Client {
        let (stream, _) = UnixStream::pair().unwrap();
        let client = Client::new(stream, Arc::default());
        client.subscribe(&mut client.lock(), asked);
        client
    }

    fn frame() -> Arc<Frame> {
        Arc::new(Frame {
            pixels: Arc::default(),
            width: 1,
            height: 1,
            line: Vec::new(),
            shm_name: "/a".into(),
            frame_id: Value::Null,
            pts_ns: Value::Null,
            timestamp_ns: Value::Null,
        })
    }

    fn frames(max_fps: Option<f64>) -> Subscription {
        Subscription {
            frames: true,
            max_fps,
            ..Subscription::default()
        }
    }

    #[test]
    fn a_client_gets_frames_once_it_asks_and_from_its_arena() {
        let now = Instant::now();
        assert_eq!(client(Subscription::default()).turn(now, "/a"), Turn::Pass);
        assert_eq!(client(frames(None)).turn(now, "/a"), Turn::Ready);
        let asked = Subscription {
            shm_name: Some("/b".into()),
            ..frames(None)
        };
        assert_eq!(client(asked.clone()).turn(now, "/a"), Turn::Pass);
        assert_eq!(client(asked).turn(now, "/b"), Turn::Ready);
    }

    #[test]
    fn a_busy_client_misses_frames_and_is_told_how_many() {
        let now = Instant::now();
        let client = client(frames(None));
        client.give(now, frame());
        assert_eq!(client.turn(now, "/a"), Turn::Busy);
        assert_eq!(client.turn(now, "/a"), Turn::Busy);
        client.lock().busy = false;
        assert_eq!(client.turn(now, "/a"), Turn::Ready);
        client.give(now, frame());
        assert_eq!(client.lock().mailbox.as_ref().unwrap().2, 2);
    }

    #[test]
    fn max_fps_holds_on_average() {
        for (rate, max_fps, expected) in [(30, 20.0, 200), (30, 15.0, 150), (30, 60.0, 300)] {
            let client = client(frames(Some(max_fps)));
            let start = Instant::now();
            let sent = (0..rate * 10)
                .map(|n| start + Duration::from_secs(1) * n / rate)
                .filter(|&at| {
                    let ready = client.turn(at, "/a") == Turn::Ready;
                    if ready {
                        client.give(at, frame());
                        client.lock().busy = false;
                    }
                    ready
                })
                .count();
            assert!(sent.abs_diff(expected) <= 1, "{sent} at {max_fps} fps");
        }
    }

    #[test]
    fn a_pause_in_the_input_is_not_caught_up() {
        let client = client(frames(Some(10.0)));
        let start = Instant::now();
        client.give(start, frame());
        client.lock().busy = false;
        let later = start + Duration::from_secs(60);
        assert_eq!(client.turn(later, "/a"), Turn::Ready);
        client.give(later, frame());
        client.lock().busy = false;
        assert_eq!(
            client.turn(later + Duration::from_millis(50), "/a"),
            Turn::Pass
        );
    }

    #[test]
    fn watching_counts_the_clients_that_want_frames() {
        let watcher = client(frames(None));
        let watching = Arc::clone(&watcher.watching);
        assert_eq!(watching.load(Ordering::Relaxed), 1);
        watcher.subscribe(&mut watcher.lock(), frames(Some(5.0)));
        assert_eq!(watching.load(Ordering::Relaxed), 1);
        watcher.close();
        watcher.close();
        assert_eq!(watching.load(Ordering::Relaxed), 0);
    }
}
