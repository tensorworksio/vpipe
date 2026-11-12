//! Checks on the pipes that connect the stages.

use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

/// How often `watch_stdout` checks that the next stage is still there
const WATCH_EVERY: Duration = Duration::from_millis(50);

/// Calls `on_closed` once the process reading stdout has exited, from a thread that
/// checks every 50 ms. The stage then stops at once, even while it waits for a line,
/// a free slot or a frame of a still camera, instead of at its next write: the slots
/// that the next stage held are lost with it, and the source may be waiting for them,
/// so no line would come to write. Never called when stdout isn't a pipe or a FIFO.
pub fn watch_stdout(on_closed: impl FnOnce() + Send + 'static) {
    watch(libc::STDOUT_FILENO, on_closed);
}

/// Stops a stage whose next stage is gone: `report` says so, then the process exits
/// with status 1. The watch and a failed write can find out at the same time: only the
/// first one reports, and the other waits for it to exit.
pub fn exit_for_closed_stdout(report: impl FnOnce()) -> ! {
    static EXITING: AtomicBool = AtomicBool::new(false);
    if EXITING.swap(true, Ordering::SeqCst) {
        loop {
            thread::park();
        }
    }
    report();
    std::process::exit(1);
}

fn watch(fd: libc::c_int, on_closed: impl FnOnce() + Send + 'static) {
    thread::spawn(move || {
        while !reader_closed(fd) {
            thread::sleep(WATCH_EVERY);
        }
        on_closed();
    });
}

/// True when `fd` is the write end of a pipe or a FIFO whose read end is closed.
/// Always false for other files (a terminal, a regular file).
pub fn reader_closed(fd: libc::c_int) -> bool {
    poll_reports_closed(fd) || (cfg!(target_os = "macos") && empty_write_fails(fd))
}

/// A pipe whose reader exited reports POLLERR (Linux) or POLLHUP (macOS). macOS only
/// reports it when POLLOUT is requested, and never for a FIFO.
fn poll_reports_closed(fd: libc::c_int) -> bool {
    let mut fds = libc::pollfd {
        fd,
        events: libc::POLLOUT,
        revents: 0,
    };
    let ready = unsafe { libc::poll(&mut fds, 1, 0) };
    ready > 0 && fds.revents & (libc::POLLERR | libc::POLLHUP) != 0
}

/// On macOS, a write of no bytes to a FIFO fails with EPIPE once its reader exited
/// (Rust programs ignore SIGPIPE). Otherwise it writes nothing and doesn't block, even
/// on a full FIFO. Linux returns 0 without looking at the reader. Only tried on pipes
/// and FIFOs: on some sockets, an empty write sends an empty datagram.
fn empty_write_fails(fd: libc::c_int) -> bool {
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut stat) } != 0 || stat.st_mode & libc::S_IFMT != libc::S_IFIFO {
        return false;
    }
    let written = unsafe { libc::write(fd, [0u8; 0].as_ptr().cast(), 0) };
    written < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EPIPE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reader_closed_detects_a_widowed_pipe() {
        let mut fds = [0; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let [read_end, write_end] = fds;
        assert!(!reader_closed(write_end));
        unsafe { libc::close(read_end) };
        assert!(reader_closed(write_end));
        unsafe { libc::close(write_end) };
    }

    #[test]
    fn reader_closed_detects_a_widowed_fifo() {
        // macOS reports no POLLHUP on a FIFO, unlike on a pipe
        let path = std::env::temp_dir().join(format!("vpipe_pipe_fifo_{}", std::process::id()));
        let c_path = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        let read_end = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_NONBLOCK) };
        let write_end = unsafe { libc::open(c_path.as_ptr(), libc::O_WRONLY) };
        std::fs::remove_file(&path).unwrap();
        assert!(read_end >= 0 && write_end >= 0);

        assert!(!reader_closed(write_end));
        unsafe { libc::close(read_end) };
        assert!(reader_closed(write_end));
        unsafe { libc::close(write_end) };
    }

    #[test]
    fn watch_calls_back_once_the_reader_exits() {
        let mut fds = [0; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let [read_end, write_end] = fds;
        let (closed, on_closed) = std::sync::mpsc::channel();
        watch(write_end, move || closed.send(()).unwrap());
        // Not while the reader is there
        assert!(on_closed.recv_timeout(Duration::from_millis(200)).is_err());

        unsafe { libc::close(read_end) };
        on_closed.recv_timeout(Duration::from_secs(10)).unwrap();
        unsafe { libc::close(write_end) };
    }

    #[test]
    fn reader_closed_is_false_for_a_regular_file() {
        let file = std::fs::File::open("Cargo.toml").unwrap();
        assert!(!reader_closed(std::os::fd::AsRawFd::as_raw_fd(&file)));
    }
}
