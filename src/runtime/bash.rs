//! The single `bash` tool: fresh `bash -lc` in a PTY, optional detached jobs.

use anyhow::{Context, Result, bail};
use nix::errno::Errno;
use nix::fcntl::{FcntlArg, OFlag, fcntl};
use nix::poll::{PollFd, PollFlags, PollTimeout, poll};
use nix::pty::openpty;
use nix::sys::signal::{Signal, kill, killpg};
use nix::unistd::{Pid, setsid};
use std::io::{ErrorKind, Read, Write};
use std::os::fd::{AsFd, FromRawFd, IntoRawFd};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::runtime::clock::{Clock, SystemClock};
use crate::util::text::strip_ansi;

nix::ioctl_write_ptr_bad!(set_controlling_tty, nix::libc::TIOCSCTTY, nix::libc::c_int);

/// Environment forced for every tool command: no paging, no colors.
fn tool_env(cmd: &mut Command) {
    cmd.env("TERM", "dumb")
        .env("PAGER", "cat")
        .env("GIT_PAGER", "cat")
        .env("NO_COLOR", "1")
        .env("GIT_TERMINAL_PROMPT", "0");
}

const WINSIZE: nix::pty::Winsize = nix::pty::Winsize {
    ws_row: 50,
    ws_col: 200,
    ws_xpixel: 0,
    ws_ypixel: 0,
};

#[allow(dead_code)]
pub struct RunOutcome {
    /// Stripped combined stdout+stderr, before any truncation for history.
    pub output: String,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    /// Killed because `cancelled()` said so (Ctrl-C) rather than by the timeout.
    pub cancelled: bool,
    pub elapsed: Duration,
}

/// Runs `command` in a fresh PTY-backed `bash -c` and waits for it.
/// On timeout, or when `cancelled()` returns true, the whole process group is
/// killed with SIGKILL.
pub fn run_in_pty(
    command: &str,
    cwd: &Path,
    timeout: Duration,
    cancelled: &dyn Fn() -> bool,
    on_output: &dyn Fn(&str),
) -> Result<RunOutcome> {
    run_in_pty_with_clock(
        &SystemClock::new(),
        command,
        cwd,
        timeout,
        cancelled,
        on_output,
    )
}

fn run_in_pty_with_clock(
    clock: &dyn Clock,
    command: &str,
    cwd: &Path,
    timeout: Duration,
    cancelled: &dyn Fn() -> bool,
    on_output: &dyn Fn(&str),
) -> Result<RunOutcome> {
    let pty = openpty(Some(&WINSIZE), None::<&nix::sys::termios::Termios>).context("openpty")?;
    let master = pty.master;
    let slave = pty.slave;

    let mut cmd = Command::new("bash");
    cmd.arg("-lc")
        .arg(command)
        .current_dir(cwd)
        .stdin(Stdio::from(slave.try_clone()?))
        .stdout(Stdio::from(slave.try_clone()?))
        .stderr(Stdio::from(slave.try_clone()?));
    tool_env(&mut cmd);
    unsafe {
        cmd.pre_exec(|| {
            setsid().map_err(std::io::Error::from)?;
            set_controlling_tty(0, std::ptr::null()).map_err(std::io::Error::from)?;
            Ok(())
        });
    }
    let mut child = cmd.spawn().context("spawning bash")?;
    drop(cmd);
    drop(slave);

    // Wrap the master fd in a File so it gets `Read` and is closed on drop.
    let master = unsafe { std::fs::File::from_raw_fd(master.into_raw_fd()) };
    set_nonblocking(&master)?;

    let pid = child.id();
    let start = clock.now();
    let deadline = start + timeout;
    let mut buf = [0u8; 16 * 1024];
    let mut status: Option<ExitStatus> = None;
    let mut timed_out = false;
    let mut was_cancelled = false;
    let mut killed = false;
    let mut drain_until: Option<Instant> = None;
    let mut eof = false;
    let mut last_live = start;
    let mut out: Vec<u8> = Vec::new();

    loop {
        if status.is_none()
            && let Some(st) = child.try_wait().context("waiting for bash")?
        {
            status = Some(st);
            drain_until.get_or_insert_with(|| clock.now() + Duration::from_millis(250));
        }
        let now = clock.now();
        if status.is_none() && !killed {
            if cancelled() {
                kill_group(pid);
                killed = true;
                was_cancelled = true;
                drain_until = Some(now + Duration::from_millis(400));
            } else if now >= deadline {
                kill_group(pid);
                killed = true;
                timed_out = true;
                drain_until = Some(now + Duration::from_millis(400));
            }
        }
        if let Some(until) = drain_until
            && now >= until
        {
            break;
        }

        let wait = if let Some(until) = drain_until {
            until
                .saturating_duration_since(now)
                .as_millis()
                .clamp(1, 50) as u16
        } else {
            deadline
                .saturating_duration_since(now)
                .as_millis()
                .clamp(1, 100) as u16
        };

        if eof {
            if status.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(wait.min(20).into()));
            continue;
        }

        let mut fds = [PollFd::new(master.as_fd(), PollFlags::POLLIN)];
        match poll(&mut fds, PollTimeout::from(wait)) {
            Ok(0) if status.is_some() => break,
            Ok(_) => {}
            Err(Errno::EINTR) => continue,
            Err(e) => return Err(e).context("poll pty"),
        }
        loop {
            match (&master).read(&mut buf) {
                Ok(0) => {
                    eof = true;
                    break;
                }
                Ok(n) => {
                    out.extend_from_slice(&buf[..n]);
                    if now.saturating_duration_since(last_live) >= Duration::from_millis(120) {
                        last_live = now;
                        // The tail of what has been printed so far, escapes and all.
                        on_output(&strip_ansi(&lossy_tail(&out)));
                    }
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                // EIO: the slave side is gone.
                Err(_) => {
                    eof = true;
                    break;
                }
            }
        }
    }

    let status = match status {
        Some(st) => Some(st),
        None => Some(child.wait().context("reaping bash")?),
    };
    let elapsed = clock.now().saturating_duration_since(start);
    let exit_code = status
        .and_then(|s| s.code())
        .or_else(|| status.and_then(|s| s.signal().map(|sig| 128 + sig)));

    let raw = String::from_utf8_lossy(&out);
    let output = strip_ansi(&raw);

    Ok(RunOutcome {
        output,
        exit_code,
        timed_out,
        cancelled: was_cancelled,
        elapsed,
    })
}

/// Blocks until `pid` has exited, using a pidfd when the kernel offers one.
/// Returns true when the process is gone (including already absent).
#[cfg(test)]
pub fn wait_pid_gone(pid: u32) -> bool {
    let raw = unsafe { nix::libc::syscall(nix::libc::SYS_pidfd_open, pid as i32, 0) } as i32;
    if raw < 0 {
        return std::io::Error::last_os_error().raw_os_error() == Some(nix::libc::ESRCH);
    }
    let fd = unsafe { std::os::fd::OwnedFd::from_raw_fd(raw) };
    let mut fds = [PollFd::new(fd.as_fd(), PollFlags::POLLIN)];
    loop {
        match poll(&mut fds, PollTimeout::NONE) {
            Ok(_) => return true,
            Err(Errno::EINTR) => continue,
            Err(_) => return false,
        }
    }
}

/// Kills the child's process group (and the child itself as a fallback).
pub fn kill_group(pid: u32) {
    let pid = Pid::from_raw(pid as i32);
    let _ = killpg(pid, Signal::SIGKILL);
    let _ = kill(pid, Signal::SIGKILL);
}

/// A command running in a PTY that outlives the first `check_interval` wait.
///
/// The reader thread keeps draining the PTY, appends output to an optional
/// job log and reaps the child. `PtyRun` is a cheap handle to that shared state.
#[derive(Clone)]
pub struct PtyRun {
    inner: Arc<SharedJob>,
    pub pid: u32,
    pub started: Instant,
    clock: Arc<dyn Clock>,
}

struct SharedJob {
    state: Mutex<PtyState>,
    cv: Condvar,
}

/// In-memory output window limits. Above `KEEP_MAX`, with a job log active,
/// the oldest bytes are dropped down to about `KEEP_MIN`.
const KEEP_MAX: usize = 8 * 1024 * 1024;
const KEEP_MIN: usize = 4 * 1024 * 1024;

struct PtyState {
    output: Vec<u8>,
    /// Absolute offset of `output[0]` in the job's cumulative raw output.
    base: usize,
    finished: Option<FinishInfo>,
    log_file: Option<std::fs::File>,
    keep_max: usize,
    keep_min: usize,
}

impl PtyState {
    fn new() -> Self {
        Self {
            output: Vec::new(),
            base: 0,
            finished: None,
            log_file: None,
            keep_max: KEEP_MAX,
            keep_min: KEEP_MIN,
        }
    }

    /// Starts keeping the whole output in `path`: bytes already produced are
    /// written first, later bytes are appended by [`Self::push_output`].
    fn enable_log(&mut self, mut file: std::fs::File, path: &Path) -> Result<()> {
        file.write_all(&self.output)
            .with_context(|| format!("writing {}", path.display()))?;
        let _ = file.flush();
        self.log_file = Some(file);
        self.trim();
        Ok(())
    }

    /// Adds a chunk of raw output to the memory window and the job log.
    fn push_output(&mut self, bytes: &[u8]) {
        self.output.extend_from_slice(bytes);
        if let Some(file) = &mut self.log_file {
            let _ = file.write_all(bytes);
            let _ = file.flush();
        }
        self.trim();
    }

    /// Shortens the in-memory window once it exceeds `keep_max`, provided the
    /// whole output is being kept in the job log.
    fn trim(&mut self) {
        if self.log_file.is_none() || self.output.len() <= self.keep_max {
            return;
        }
        let target = self.output.len().saturating_sub(self.keep_min);
        let cut = match self.output[target..].iter().position(|&b| b == b'\n') {
            Some(pos) => target + pos + 1,
            None => {
                let mut cut = target;
                while cut < self.output.len() && (self.output[cut] & 0b1100_0000) == 0b1000_0000 {
                    cut += 1;
                }
                cut
            }
        };
        if cut == 0 {
            return;
        }
        self.base += cut;
        self.output = self.output[cut..].to_vec();
    }

    fn end_offset(&self) -> usize {
        self.base + self.output.len()
    }

    /// Stripped output since absolute offset `from`; when that part has been
    /// dropped from memory, starts at `base` with a marker.
    fn output_since(&self, from: usize) -> (String, usize) {
        let end = self.end_offset();
        let raw = if from < self.base {
            let omitted = self.base - from;
            let mut raw = format!("[… {omitted} bytes only in the job log]\n").into_bytes();
            raw.extend_from_slice(&self.output);
            raw
        } else {
            let rel = (from - self.base).min(self.output.len());
            self.output[rel..].to_vec()
        };
        (strip_ansi(&String::from_utf8_lossy(&raw)), end)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FinishInfo {
    pub exit_code: Option<i32>,
    pub elapsed: Duration,
}

#[derive(Debug)]
pub struct WaitOutcome {
    /// Stripped output since the offset the caller last saw.
    pub output: String,
    /// Byte offset of the end of `output` in the job's cumulative raw output.
    pub end_offset: usize,
    pub exit_code: Option<i32>,
    pub cancelled: bool,
    pub elapsed: Duration,
    /// True when control returned because of `until` (or cancellation) while
    /// the command is still running.
    pub running: bool,
}

impl PtyRun {
    /// Starts `command` in a fresh PTY-backed `bash -lc`; it runs until it
    /// finishes or someone kills its process group.
    pub fn start(command: &str, cwd: &Path) -> Result<PtyRun> {
        Self::start_with_clock(Arc::new(SystemClock::new()), command, cwd)
    }

    fn start_with_clock(clock: Arc<dyn Clock>, command: &str, cwd: &Path) -> Result<PtyRun> {
        let pty =
            openpty(Some(&WINSIZE), None::<&nix::sys::termios::Termios>).context("openpty")?;
        let master = pty.master;
        let slave = pty.slave;

        let mut cmd = Command::new("bash");
        cmd.arg("-lc")
            .arg(command)
            .current_dir(cwd)
            .stdin(Stdio::from(slave.try_clone()?))
            .stdout(Stdio::from(slave.try_clone()?))
            .stderr(Stdio::from(slave.try_clone()?));
        tool_env(&mut cmd);
        unsafe {
            cmd.pre_exec(|| {
                setsid().map_err(std::io::Error::from)?;
                set_controlling_tty(0, std::ptr::null()).map_err(std::io::Error::from)?;
                Ok(())
            });
        }
        let child = cmd.spawn().context("spawning bash")?;
        drop(slave);

        let master = unsafe { std::fs::File::from_raw_fd(master.into_raw_fd()) };
        set_nonblocking(&master)?;
        let pid = child.id();
        let started = clock.now();
        let inner = Arc::new(SharedJob {
            state: Mutex::new(PtyState::new()),
            cv: Condvar::new(),
        });
        let thread_inner = Arc::clone(&inner);
        let reader_clock = Arc::clone(&clock);
        std::thread::spawn(move || {
            reader_loop(child, master, thread_inner, pid, started, reader_clock);
        });
        Ok(PtyRun {
            inner,
            pid,
            started,
            clock,
        })
    }

    /// Starts keeping the whole output in `path`; bytes already produced are
    /// written first and later bytes are appended under the same lock.
    pub fn enable_log(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let file =
            std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
        self.lock().enable_log(file, path)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PtyState> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn finish_info(&self) -> Option<FinishInfo> {
        self.lock().finished
    }

    /// Stripped output since absolute offset `from` and the new end offset.
    pub fn output_since(&self, from: usize) -> (String, usize) {
        self.lock().output_since(from)
    }

    pub fn kill(&self) {
        kill_group(self.pid);
    }

    /// Waits for new output from `from` until `until`, completion, or
    /// cancellation. With `cancel_kills` the command's group is killed on
    /// cancellation (a foreground command); otherwise it keeps running (a
    /// background job the turn merely waits on).
    #[allow(dead_code)]
    pub fn wait(
        &self,
        from: usize,
        until: Instant,
        cancelled: &dyn Fn() -> bool,
        cancel_kills: bool,
        on_output: &dyn Fn(&str),
    ) -> WaitOutcome {
        self.wait_releasable(from, until, cancelled, &|| false, cancel_kills, on_output)
    }

    /// Like [`Self::wait`], but `released` stops the wait without touching the
    /// process. The caller can then hand the still-running PTY to a job.
    #[allow(clippy::too_many_arguments)]
    pub fn wait_releasable(
        &self,
        from: usize,
        until: Instant,
        cancelled: &dyn Fn() -> bool,
        released: &dyn Fn() -> bool,
        cancel_kills: bool,
        on_output: &dyn Fn(&str),
    ) -> WaitOutcome {
        let mut last_len = from;
        let mut last_live = self.clock.now();
        let mut saw_cancel = false;
        let mut cancel_deadline: Option<Instant> = None;

        loop {
            let now = self.clock.now();
            let state = self.lock();
            let len = state.end_offset();
            if len != last_len {
                last_len = len;
                if on_output_allowed(last_live, now) {
                    last_live = now;
                    let tail = strip_ansi(&lossy_tail(&state.output));
                    drop(state);
                    on_output(&tail);
                    continue;
                }
            }
            if let Some(finished) = state.finished {
                let (output, end) = state.output_since(from);
                drop(state);
                return WaitOutcome {
                    output,
                    end_offset: end,
                    exit_code: finished.exit_code,
                    cancelled: saw_cancel,
                    elapsed: finished.elapsed,
                    running: false,
                };
            }
            if !saw_cancel && cancelled() {
                saw_cancel = true;
                if cancel_kills {
                    kill_group(self.pid);
                    cancel_deadline = Some(now + Duration::from_millis(400));
                } else {
                    let (output, end) = state.output_since(from);
                    let elapsed = now.saturating_duration_since(self.started);
                    drop(state);
                    return WaitOutcome {
                        output,
                        end_offset: end,
                        exit_code: None,
                        cancelled: true,
                        elapsed,
                        running: true,
                    };
                }
            }
            if !saw_cancel && released() {
                let (output, end) = state.output_since(from);
                let elapsed = now.saturating_duration_since(self.started);
                drop(state);
                return WaitOutcome {
                    output,
                    end_offset: end,
                    exit_code: None,
                    cancelled: false,
                    elapsed,
                    running: true,
                };
            }
            if saw_cancel
                && let Some(deadline) = cancel_deadline
                && now >= deadline
            {
                let (output, end) = state.output_since(from);
                let elapsed = now.saturating_duration_since(self.started);
                drop(state);
                return WaitOutcome {
                    output,
                    end_offset: end,
                    exit_code: None,
                    cancelled: true,
                    elapsed,
                    running: true,
                };
            }
            if now >= until {
                let (output, end) = state.output_since(from);
                let elapsed = now.saturating_duration_since(self.started);
                drop(state);
                return WaitOutcome {
                    output,
                    end_offset: end,
                    exit_code: None,
                    cancelled: saw_cancel,
                    elapsed,
                    running: true,
                };
            }
            let wake = cancel_deadline.map_or(until, |deadline| deadline.min(until));
            let span = wake
                .saturating_duration_since(now)
                .min(Duration::from_millis(50));
            let _ = self
                .inner
                .cv
                .wait_timeout(state, span)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}

fn on_output_allowed(last_live: Instant, now: Instant) -> bool {
    now.saturating_duration_since(last_live) >= Duration::from_millis(120)
}

/// The last ~4096 bytes of `bytes` as UTF-8, skipping continuation bytes at
/// the cut so a split character does not turn into U+FFFD.
fn lossy_tail(bytes: &[u8]) -> String {
    let mut start = bytes.len().saturating_sub(4096);
    while start < bytes.len() && (bytes[start] & 0b1100_0000) == 0b1000_0000 {
        start += 1;
    }
    String::from_utf8_lossy(&bytes[start..]).into_owned()
}

fn reader_loop(
    mut child: Child,
    master: std::fs::File,
    inner: Arc<SharedJob>,
    _pid: u32,
    started: Instant,
    clock: Arc<dyn Clock>,
) {
    let mut buf = [0u8; 16 * 1024];
    let mut status: Option<ExitStatus> = None;
    let mut drain_until: Option<Instant> = None;
    let mut eof = false;
    let lock = || {
        inner
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    };

    loop {
        if status.is_none()
            && let Ok(Some(st)) = child.try_wait()
        {
            status = Some(st);
            drain_until.get_or_insert_with(|| clock.now() + Duration::from_millis(250));
        }
        let now = clock.now();
        if let Some(until) = drain_until
            && now >= until
        {
            break;
        }

        let wait = if let Some(until) = drain_until {
            until
                .saturating_duration_since(now)
                .as_millis()
                .clamp(1, 50) as u16
        } else {
            100
        };

        if eof {
            if status.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(wait.min(20).into()));
            continue;
        }

        let mut fds = [PollFd::new(master.as_fd(), PollFlags::POLLIN)];
        match poll(&mut fds, PollTimeout::from(wait)) {
            Ok(0) if status.is_some() => break,
            Ok(_) => {}
            Err(Errno::EINTR) => continue,
            Err(_) => {
                eof = true;
                continue;
            }
        }
        loop {
            match (&master).read(&mut buf) {
                Ok(0) => {
                    eof = true;
                    break;
                }
                Ok(n) => {
                    let mut state = lock();
                    state.push_output(&buf[..n]);
                    drop(state);
                    inner.cv.notify_all();
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => {
                    eof = true;
                    break;
                }
            }
        }
    }

    let status = match status {
        Some(st) => Some(st),
        None => child.wait().ok(),
    };
    let elapsed = clock.now().saturating_duration_since(started);
    let exit_code = status
        .and_then(|s| s.code())
        .or_else(|| status.and_then(|s| s.signal().map(|sig| 128 + sig)));
    let mut state = lock();
    state.finished = Some(FinishInfo { exit_code, elapsed });
    drop(state);
    inner.cv.notify_all();
}

pub struct Detached {
    pub pid: u32,
    pub log: PathBuf,
    pub child: Child,
}

impl Detached {
    /// `Some(code)` once the job has finished, `None` while it is still running.
    pub fn try_finish(&mut self) -> Option<i32> {
        match self.child.try_wait() {
            Ok(Some(st)) => Some(st.code().unwrap_or(128 + st.signal().unwrap_or(0))),
            _ => None,
        }
    }
}

/// Starts `command` outside the PTY, in its own session, with output to `log`.
pub fn spawn_detached(command: &str, cwd: &Path, log: &Path) -> Result<Detached> {
    if let Some(dir) = log.parent() {
        std::fs::create_dir_all(dir).ok();
    }
    let file = std::fs::File::create(log).with_context(|| format!("creating {}", log.display()))?;
    let mut cmd = Command::new("bash");
    cmd.arg("-lc")
        .arg(command)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::from(file.try_clone()?))
        .stderr(Stdio::from(file));
    tool_env(&mut cmd);
    unsafe {
        cmd.pre_exec(|| {
            setsid().map_err(std::io::Error::from)?;
            Ok(())
        });
    }
    let child = cmd.spawn().context("spawning detached bash")?;
    Ok(Detached {
        pid: child.id(),
        log: log.to_path_buf(),
        child,
    })
}

fn set_nonblocking(file: &std::fs::File) -> Result<()> {
    let flags = fcntl(file, FcntlArg::F_GETFL).context("fcntl F_GETFL")?;
    let flags = OFlag::from_bits_truncate(flags);
    fcntl(file, FcntlArg::F_SETFL(flags | OFlag::O_NONBLOCK)).context("fcntl F_SETFL")?;
    Ok(())
}

pub fn ensure_cwd(cwd: &Path) -> Result<()> {
    if !cwd.is_dir() {
        bail!("working directory does not exist: {}", cwd.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::clock::ManualClock;
    use std::sync::Arc;

    fn never() -> bool {
        false
    }

    fn quiet(_: &str) {}

    fn dir() -> &'static Path {
        Path::new("/tmp")
    }

    #[test]
    fn runs_command_and_reports_exit() {
        let clock = ManualClock::new();
        let out = run_in_pty_with_clock(
            &clock,
            "echo hello; exit 3",
            dir(),
            Duration::from_secs(10),
            &never,
            &quiet,
        )
        .unwrap();
        assert_eq!(out.exit_code, Some(3));
        assert!(!out.timed_out);
        assert!(out.output.contains("hello"), "{}", out.output);
        assert!(out.output.starts_with("hello\n"));
    }

    #[test]
    fn shell_state_does_not_leak_between_calls() {
        let clock = ManualClock::new();
        let _ = run_in_pty_with_clock(
            &clock,
            "X=1; cd /tmp",
            dir(),
            Duration::from_secs(5),
            &never,
            &quiet,
        )
        .unwrap();
        let out = run_in_pty_with_clock(
            &clock,
            "echo \"X=${X-unset}\"; pwd",
            dir(),
            Duration::from_secs(5),
            &never,
            &quiet,
        )
        .unwrap();
        assert!(out.output.contains("X=unset"));
        assert!(out.output.contains("/tmp"));
    }

    #[test]
    fn timeout_kills_sleep() {
        let clock = ManualClock::new();
        let pidfile = std::env::temp_dir().join(format!("rh-timeout-pid-{}", std::process::id()));
        let _ = std::fs::remove_file(&pidfile);
        let cmd = format!(
            "echo before; echo $$ > {f}; sleep 30",
            f = pidfile.display()
        );
        // Time moves only when the wait loop asks for it; the process is killed
        // once the fake deadline passes.
        let tick = || {
            clock.advance(Duration::from_millis(250));
            false
        };
        let out = run_in_pty_with_clock(
            &clock,
            &cmd,
            dir(),
            Duration::from_millis(400),
            &tick,
            &quiet,
        )
        .unwrap();
        assert!(out.timed_out);
        assert!(out.output.contains("before"), "{}", out.output);
        let pid: i32 = std::fs::read_to_string(&pidfile)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let _ = std::fs::remove_file(&pidfile);
        assert!(kill(Pid::from_raw(pid), None).is_err(), "sleep must be killed");
    }

    #[test]
    fn cancellation_kills_the_command() {
        let clock = ManualClock::new();
        let marker = std::env::temp_dir().join(format!("rh-cancel-marker-{}", std::process::id()));
        let _ = std::fs::remove_file(&marker);
        let cmd = format!(
            "echo before; touch {m}; sleep 30",
            m = marker.display()
        );
        let cancelled = || {
            clock.advance(Duration::from_millis(100));
            marker.exists()
        };
        let out = run_in_pty_with_clock(&clock, &cmd, dir(), Duration::from_secs(60), &cancelled, &quiet)
            .unwrap();
        let _ = std::fs::remove_file(&marker);
        assert!(out.cancelled);
        assert!(!out.timed_out);
        assert!(out.output.contains("before"), "{}", out.output);
    }

    #[test]
    fn live_tail_keeps_cyrillic_whole_when_cut_mid_character() {
        let input = format!("{}€", "а".repeat(3000));
        let tail = lossy_tail(input.as_bytes());
        assert!(!tail.contains('\u{FFFD}'), "{tail}");
        assert_eq!(tail, format!("{}€", "а".repeat(2046)));
    }

    #[test]
    fn strips_ansi_from_pty_output() {
        let clock = ManualClock::new();
        let out = run_in_pty_with_clock(
            &clock,
            "printf '\\033[31mred\\033[0m\\r\\n'",
            dir(),
            Duration::from_secs(5),
            &never,
            &quiet,
        )
        .unwrap();
        assert_eq!(out.output, "red\n");
    }

    #[test]
    fn detach_writes_log_and_pid() {
        let log = PathBuf::from("/tmp/rhand-detach-test.log");
        let mut job = spawn_detached("echo detached-ok; exit 0", dir(), &log).unwrap();
        assert!(job.pid > 0);
        let status = job.child.wait().unwrap();
        assert_eq!(status.code(), Some(0));
        let text = std::fs::read_to_string(&log).unwrap();
        assert!(text.contains("detached-ok"));
        let _ = std::fs::remove_file(&log);
    }

    #[test]
    fn pty_wait_cancel_kills_a_foreground_command() {
        let clock = Arc::new(ManualClock::new());
        let marker = std::env::temp_dir().join(format!("rh-pty-cancel-{}", std::process::id()));
        let _ = std::fs::remove_file(&marker);
        let cmd = format!("echo before; touch {m}; sleep 30", m = marker.display());
        let pty = PtyRun::start_with_clock(clock.clone(), &cmd, dir()).unwrap();
        let cancelled = || {
            clock.advance(Duration::from_millis(100));
            marker.exists()
        };
        let out = pty.wait(
            0,
            clock.now() + Duration::from_secs(10),
            &cancelled,
            true,
            &quiet,
        );
        let _ = std::fs::remove_file(&marker);
        assert!(out.cancelled);
        assert!(!out.running);
        assert!(out.output.contains("before"), "{}", out.output);
    }

    #[test]
    fn pty_wait_cancel_leaves_a_background_job_running() {
        let clock = Arc::new(ManualClock::new());
        let pty = PtyRun::start_with_clock(clock.clone(), "echo up; sleep 30", dir()).unwrap();
        let tick = || {
            clock.advance(Duration::from_millis(500));
            false
        };
        let first = pty.wait(
            0,
            clock.now() + Duration::from_millis(400),
            &tick,
            true,
            &quiet,
        );
        assert!(first.running);
        assert!(first.output.contains("up"), "{}", first.output);
        let cancelled = pty.wait(
            first.end_offset,
            clock.now() + Duration::from_secs(10),
            &|| true,
            false,
            &quiet,
        );
        assert!(cancelled.running);
        assert!(cancelled.cancelled);
        assert!(pty.finish_info().is_none(), "job must still be running");
        pty.kill();
        let after = pty.wait(
            cancelled.end_offset,
            clock.now() + Duration::from_secs(5),
            &never,
            true,
            &quiet,
        );
        assert!(!after.running, "killed job must finish");
    }

    fn set_limits(pty: &PtyRun, keep_max: usize, keep_min: usize) {
        let mut state = pty.lock();
        state.keep_max = keep_max;
        state.keep_min = keep_min;
    }

    #[test]
    fn bounded_window_keeps_full_log_and_absolute_offsets() {
        let clock = Arc::new(ManualClock::new());
        let log = PathBuf::from("/tmp/rhand-window-test.log");
        let flag = PathBuf::from("/tmp/rhand-window-test.go");
        let _ = std::fs::remove_file(&log);
        let _ = std::fs::remove_file(&flag);
        let cmd = format!(
            "sleep 0.1; for i in $(seq 1 4000); do echo line-$i; done; echo BIG-DONE; \
             while [ ! -e {flag} ]; do sleep 0.02; done; echo trailing; echo TAIL-DONE",
            flag = flag.display()
        );
        let pty = PtyRun::start_with_clock(clock.clone(), &cmd, dir()).unwrap();
        set_limits(&pty, 4096, 2048);
        pty.enable_log(&log).unwrap();

        let mut from = 0;
        let mut seen = String::new();
        while !seen.contains("BIG-DONE") {
            let out = pty.wait(from, clock.now(), &never, true, &quiet);
            assert!(out.running);
            from = out.end_offset;
            seen.push_str(&out.output);
            if !seen.contains("BIG-DONE") {
                std::thread::yield_now();
            }
        }
        let big_end = from;
        let mem = pty.lock().output.len();
        assert!(mem <= 4096, "window must stay bounded: {mem}");
        assert!(big_end > 4096, "end offset must be absolute: {big_end}");

        std::fs::write(&flag, b"go").unwrap();
        let mut rest = String::new();
        loop {
            let out = pty.wait(
                from,
                clock.now() + Duration::from_secs(10),
                &never,
                true,
                &quiet,
            );
            from = out.end_offset;
            rest.push_str(&out.output);
            if !out.running {
                break;
            }
        }
        let _ = std::fs::remove_file(&flag);
        assert!(rest.contains("trailing"), "{rest}");
        assert!(rest.contains("TAIL-DONE"), "{rest}");
        assert!(!rest.contains("line-1\n"), "{rest}");

        let log_text = std::fs::read_to_string(&log).unwrap();
        assert!(log_text.contains("line-1\r\n"), "{log_text:.80}");
        assert!(log_text.contains("BIG-DONE"));
        assert!(log_text.contains("TAIL-DONE"));
        assert_eq!(from, log_text.len());
        let _ = std::fs::remove_file(&log);
    }

    #[test]
    fn without_log_output_is_not_trimmed() {
        let clock = Arc::new(ManualClock::new());
        let pty = PtyRun::start_with_clock(
            clock.clone(),
            "sleep 0.1; for i in $(seq 1 3000); do echo line-$i; done",
            dir(),
        )
        .unwrap();
        set_limits(&pty, 4096, 2048);
        let out = pty.wait(
            0,
            clock.now() + Duration::from_secs(10),
            &never,
            true,
            &quiet,
        );
        assert!(!out.running);
        assert!(
            out.output.starts_with("line-1\n"),
            "{:?}",
            &out.output[..out.output.len().min(80)]
        );
        assert!(out.output.contains("line-3000"));
        let state = pty.lock();
        assert_eq!(state.base, 0);
        assert!(state.output.len() > 4096);
    }

    #[test]
    fn wait_with_stale_offset_reports_missing_bytes() {
        let clock = Arc::new(ManualClock::new());
        let log = PathBuf::from("/tmp/rhand-window-stale-test.log");
        let _ = std::fs::remove_file(&log);
        let pty = PtyRun::start_with_clock(
            clock.clone(),
            "sleep 0.1; for i in $(seq 1 3000); do echo line-$i; done; echo END",
            dir(),
        )
        .unwrap();
        set_limits(&pty, 4096, 2048);
        pty.enable_log(&log).unwrap();
        let out = pty.wait(
            0,
            clock.now() + Duration::from_secs(10),
            &never,
            true,
            &quiet,
        );
        assert!(!out.running);
        let base = pty.lock().base;
        assert!(base > 0);
        let prefix = format!("[… {base} bytes only in the job log]\n");
        assert!(
            out.output.starts_with(&prefix),
            "{:?}",
            &out.output[..out.output.len().min(120)]
        );
        assert!(out.output.contains("END"));
        assert!(!out.output.contains("line-1\n"));
        assert_eq!(
            out.end_offset,
            std::fs::metadata(&log).unwrap().len() as usize
        );
        let _ = std::fs::remove_file(&log);
    }

    #[test]
    fn keeps_the_whole_output_for_the_caller_to_truncate() {
        let clock = ManualClock::new();
        let out = run_in_pty_with_clock(
            &clock,
            "seq 1 20000",
            dir(),
            Duration::from_secs(10),
            &never,
            &quiet,
        )
        .unwrap();
        assert!(out.output.chars().count() > 40000);
        assert!(out.output.starts_with("1\n2\n"));
        assert!(out.output.trim_end().ends_with("20000"));
        assert_eq!(out.exit_code, Some(0));
    }

    #[test]
    fn pty_large_output_before_exit_is_complete() {
        let clock = Arc::new(ManualClock::new());
        let pty = PtyRun::start_with_clock(clock.clone(), "seq 1 20000; exit 7", dir()).unwrap();
        let out = pty.wait(
            0,
            clock.now() + Duration::from_secs(10),
            &never,
            true,
            &quiet,
        );
        assert!(!out.running);
        assert_eq!(out.exit_code, Some(7));
        assert!(out.output.starts_with("1\n2\n"));
        assert!(out.output.trim_end().ends_with("20000"));
    }

    fn read_and_kill_alive_holder(path: &Path) -> bool {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        let pid = text.trim().parse::<i32>().ok().map(Pid::from_raw);
        let alive = pid.is_some_and(|p| kill(p, None).is_ok());
        if let Some(p) = pid {
            let _ = kill(p, Signal::SIGKILL);
        }
        let _ = std::fs::remove_file(path);
        alive
    }

    #[test]
    fn foreground_returns_when_child_holds_pty_open() {
        let clock = ManualClock::new();
        let pid_file = PathBuf::from(format!("/tmp/rhand-fg-holder-{}.pid", std::process::id()));
        let _ = std::fs::remove_file(&pid_file);
        let cmd = format!(
            "(trap '' HUP; echo $BASHPID > {f}; exec sleep 10) & \
             while [ ! -s {f} ]; do sleep 0.01; done; echo started; exit 0",
            f = pid_file.display()
        );
        let out =
            run_in_pty_with_clock(&clock, &cmd, dir(), Duration::from_secs(10), &never, &quiet)
                .unwrap();
        let alive = read_and_kill_alive_holder(&pid_file);
        assert!(
            alive,
            "holder process should still be alive when run_in_pty returns"
        );
        assert_eq!(out.exit_code, Some(0));
        assert!(out.output.contains("started"), "{}", out.output);
    }

    #[test]
    fn pty_returns_when_child_holds_pty_open() {
        let clock = Arc::new(ManualClock::new());
        let pid_file = PathBuf::from(format!("/tmp/rhand-pty-holder-{}.pid", std::process::id()));
        let _ = std::fs::remove_file(&pid_file);
        let cmd = format!(
            "(trap '' HUP; echo $BASHPID > {f}; exec sleep 10) & \
             while [ ! -s {f} ]; do sleep 0.01; done; echo started; exit 0",
            f = pid_file.display()
        );
        let pty = PtyRun::start_with_clock(clock.clone(), &cmd, dir()).unwrap();
        let out = pty.wait(
            0,
            clock.now() + Duration::from_secs(10),
            &never,
            true,
            &quiet,
        );
        let alive = read_and_kill_alive_holder(&pid_file);
        assert!(
            alive,
            "holder process should still be alive when PtyRun returns"
        );
        assert!(!out.running);
        assert_eq!(out.exit_code, Some(0));
        assert!(out.output.contains("started"), "{}", out.output);
    }

    #[test]
    fn foreground_fast_command_does_not_sleep_after_eof() {
        let clock = ManualClock::new();
        for _ in 0..5 {
            let out =
                run_in_pty_with_clock(&clock, "echo ok", dir(), Duration::from_secs(5), &never, &quiet)
                    .unwrap();
            assert_eq!(out.exit_code, Some(0));
        }
    }

    #[test]
    fn pty_fast_command_does_not_sleep_after_eof() {
        let clock = Arc::new(ManualClock::new());
        for _ in 0..5 {
            let pty = PtyRun::start_with_clock(clock.clone(), "echo ok", dir()).unwrap();
            let out = pty.wait(
                0,
                clock.now() + Duration::from_secs(5),
                &never,
                true,
                &quiet,
            );
            assert!(!out.running);
            assert_eq!(out.exit_code, Some(0));
        }
    }
}
