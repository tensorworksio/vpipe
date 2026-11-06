//! Checks on the pipes that connect the stages.

/// True when `fd` is the write end of a pipe whose read end is closed: it reports
/// POLLERR (Linux) or POLLHUP (macOS). macOS only reports it when POLLOUT is requested.
/// Always false for other files (a terminal, a regular file).
pub fn reader_closed(fd: libc::c_int) -> bool {
    let mut fds = libc::pollfd {
        fd,
        events: libc::POLLOUT,
        revents: 0,
    };
    let ready = unsafe { libc::poll(&mut fds, 1, 0) };
    ready > 0 && fds.revents & (libc::POLLERR | libc::POLLHUP) != 0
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
}
