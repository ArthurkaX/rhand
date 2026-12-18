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

use crate::text::strip_ansi;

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
    drop(slave);

    // Wrap the master fd in a File so it gets `Read` and is closed on drop.
    let master = unsafe { std::fs::File::from_raw_fd(master.into_raw_fd()) };
    set_nonblocking(&master)?;

    let pid = child.id();
    let start = Instant::now();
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
            drain_until.get_or_insert_with(|| Instant::now() + Duration::from_millis(250));
        }
        let now = Instant::now();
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
                    if last_live.elapsed() >= Duration::from_millis(120) {
                        last_live = Instant::now();
                        // The tail of what has been printed so far, escapes and all.
                        let tail: String = out
                            .iter()
                            .rev()
                            .take(4096)
                            .rev()
                            .map(|b| char::from(*b))
                            .collect();
                        on_output(&strip_ansi(&tail));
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
    let elapsed = start.elapsed();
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

/// Kills the child's process group (and the child itself as a fallback).
pub fn kill_group(pid: u32) {
    let pid = Pid::from_raw(pid as i32);
    let _ = killpg(pid, Signal::SIGKILL);
    let _ = kill(pid, Signal::SIGKILL);
}

/// A command running in a PTY that outlives the first `check_s` wait.
///
/// The reader thread keeps draining the PTY, appends output to an optional
/// job log, enforces the hard timeout from the command's start and reaps the
/// child. `PtyRun` is a cheap handle to that shared state.
#[derive(Clone)]
pub struct PtyRun {
    inner: Arc<SharedJob>,
    pub pid: u32,
    pub started: Instant,
}

struct SharedJob {
    state: Mutex<PtyState>,
    cv: Condvar,
}

struct PtyState {
    output: Vec<u8>,
    finished: Option<FinishInfo>,
    timed_out: bool,
    log_file: Option<std::fs::File>,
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
    pub timed_out: bool,
    pub cancelled: bool,
    pub elapsed: Duration,
    /// True when control returned because of `until` (or cancellation) while
    /// the command is still running.
    pub running: bool,
}

impl PtyRun {
    /// Starts `command` in a fresh PTY-backed `bash -lc`. The hard timeout runs
    /// from this instant, whether or not the caller stays around to wait.
    pub fn start(command: &str, cwd: &Path, timeout: Duration) -> Result<PtyRun> {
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
        let started = Instant::now();
        let inner = Arc::new(SharedJob {
            state: Mutex::new(PtyState {
                output: Vec::new(),
                finished: None,
                timed_out: false,
                log_file: None,
            }),
            cv: Condvar::new(),
        });
        let thread_inner = Arc::clone(&inner);
        let deadline = started + timeout;
        std::thread::spawn(move || {
            reader_loop(child, master, thread_inner, pid, started, deadline);
        });
        Ok(PtyRun {
            inner,
            pid,
            started,
        })
    }

    /// Starts keeping the whole output in `path`; bytes already produced are
    /// written first and later bytes are appended under the same lock.
    pub fn enable_log(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).ok();
        }
        let mut file =
            std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
        let mut state = self.lock();
        file.write_all(&state.output)
            .with_context(|| format!("writing {}", path.display()))?;
        file.flush().ok();
        state.log_file = Some(file);
        Ok(())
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

    pub fn timed_out(&self) -> bool {
        self.lock().timed_out
    }

    pub fn kill(&self) {
        kill_group(self.pid);
    }

    /// Waits for new output from `from` until `until`, completion, or
    /// cancellation. With `cancel_kills` the command's group is killed on
    /// cancellation (a foreground command); otherwise it keeps running (a
    /// background job the turn merely waits on).
    pub fn wait(
        &self,
        from: usize,
        until: Instant,
        cancelled: &dyn Fn() -> bool,
        cancel_kills: bool,
        on_output: &dyn Fn(&str),
    ) -> WaitOutcome {
        let mut last_len = from;
        let mut last_live = Instant::now();
        let mut saw_cancel = false;
        let mut cancel_deadline: Option<Instant> = None;

        loop {
            let now = Instant::now();
            let state = self.lock();
            let len = state.output.len();
            if len != last_len {
                last_len = len;
                if on_output_allowed(&last_live) {
                    last_live = Instant::now();
                    let tail: String = state
                        .output
                        .iter()
                        .rev()
                        .take(4096)
                        .rev()
                        .map(|b| char::from(*b))
                        .collect();
                    let tail = strip_ansi(&tail);
                    drop(state);
                    on_output(&tail);
                    continue;
                }
            }
            if let Some(finished) = state.finished {
                let end = state.output.len();
                let raw = state.output[from.min(end)..end].to_vec();
                let timed_out = state.timed_out;
                drop(state);
                return WaitOutcome {
                    output: strip_ansi(&String::from_utf8_lossy(&raw)),
                    end_offset: end,
                    exit_code: finished.exit_code,
                    timed_out,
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
                    let end = state.output.len();
                    let raw = state.output[from.min(end)..end].to_vec();
                    let timed_out = state.timed_out;
                    let elapsed = self.started.elapsed();
                    drop(state);
                    return WaitOutcome {
                        output: strip_ansi(&String::from_utf8_lossy(&raw)),
                        end_offset: end,
                        exit_code: None,
                        timed_out,
                        cancelled: true,
                        elapsed,
                        running: true,
                    };
                }
            }
            if saw_cancel
                && let Some(deadline) = cancel_deadline
                && now >= deadline
            {
                let end = state.output.len();
                let raw = state.output[from.min(end)..end].to_vec();
                let timed_out = state.timed_out;
                let elapsed = self.started.elapsed();
                drop(state);
                return WaitOutcome {
                    output: strip_ansi(&String::from_utf8_lossy(&raw)),
                    end_offset: end,
                    exit_code: None,
                    timed_out,
                    cancelled: true,
                    elapsed,
                    running: true,
                };
            }
            if now >= until {
                let end = state.output.len();
                let raw = state.output[from.min(end)..end].to_vec();
                let timed_out = state.timed_out;
                let elapsed = self.started.elapsed();
                drop(state);
                return WaitOutcome {
                    output: strip_ansi(&String::from_utf8_lossy(&raw)),
                    end_offset: end,
                    exit_code: None,
                    timed_out,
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

fn on_output_allowed(last_live: &Instant) -> bool {
    last_live.elapsed() >= Duration::from_millis(120)
}

fn reader_loop(
    mut child: Child,
    master: std::fs::File,
    inner: Arc<SharedJob>,
    pid: u32,
    started: Instant,
    deadline: Instant,
) {
    let mut buf = [0u8; 16 * 1024];
    let mut status: Option<ExitStatus> = None;
    let mut timed_out = false;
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
            drain_until.get_or_insert_with(|| Instant::now() + Duration::from_millis(250));
        }
        let now = Instant::now();
        if status.is_none() && !timed_out && now >= deadline {
            kill_group(pid);
            timed_out = true;
            {
                let mut state = lock();
                state.timed_out = true;
            }
            inner.cv.notify_all();
            drain_until = Some(now + Duration::from_millis(400));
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
                    state.output.extend_from_slice(&buf[..n]);
                    if let Some(file) = &mut state.log_file {
                        let _ = file.write_all(&buf[..n]);
                        let _ = file.flush();
                    }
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
    let elapsed = started.elapsed();
    let exit_code = status
        .and_then(|s| s.code())
        .or_else(|| status.and_then(|s| s.signal().map(|sig| 128 + sig)));
    let mut state = lock();
    state.finished = Some(FinishInfo { exit_code, elapsed });
    if timed_out {
        state.timed_out = true;
    }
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

    fn never() -> bool {
        false
    }

    fn quiet(_: &str) {}

    fn dir() -> &'static Path {
        Path::new("/tmp")
    }

    #[test]
    fn runs_command_and_reports_exit() {
        let out = run_in_pty(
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
        let _ = run_in_pty(
            "X=1; cd /tmp",
            dir(),
            Duration::from_secs(5),
            &never,
            &quiet,
        )
        .unwrap();
        let out = run_in_pty(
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
        let start = Instant::now();
        let out = run_in_pty(
            "echo before; sleep 30",
            dir(),
            Duration::from_millis(400),
            &never,
            &quiet,
        )
        .unwrap();
        assert!(out.timed_out);
        assert!(start.elapsed() < Duration::from_secs(5));
        assert!(out.output.contains("before"));
    }

    #[test]
    fn cancellation_kills_the_command() {
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let setter = flag.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            setter.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        let start = Instant::now();
        let out = run_in_pty(
            "echo before; sleep 30",
            dir(),
            Duration::from_secs(60),
            &|| flag.load(std::sync::atomic::Ordering::SeqCst),
            &quiet,
        )
        .unwrap();
        assert!(out.cancelled);
        assert!(!out.timed_out);
        assert!(start.elapsed() < Duration::from_secs(5));
        assert!(out.output.contains("before"));
    }

    #[test]
    fn strips_ansi_from_pty_output() {
        let out = run_in_pty(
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
        let mut code = None;
        for _ in 0..100 {
            if let Some(c) = job.try_finish() {
                code = Some(c);
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(code, Some(0));
        let text = std::fs::read_to_string(&log).unwrap();
        assert!(text.contains("detached-ok"));
        let _ = std::fs::remove_file(&log);
    }

    #[test]
    fn pty_wait_cancel_kills_a_foreground_command() {
        let pty = PtyRun::start("echo before; sleep 30", dir(), Duration::from_secs(60)).unwrap();
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let setter = flag.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            setter.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        let start = Instant::now();
        let out = pty.wait(
            0,
            start + Duration::from_secs(10),
            &|| flag.load(std::sync::atomic::Ordering::SeqCst),
            true,
            &quiet,
        );
        assert!(out.cancelled);
        assert!(!out.running);
        assert!(start.elapsed() < Duration::from_secs(5));
        assert!(out.output.contains("before"), "{}", out.output);
    }

    #[test]
    fn pty_wait_cancel_leaves_a_background_job_running() {
        let pty = PtyRun::start("echo up; sleep 30", dir(), Duration::from_secs(60)).unwrap();
        let first = pty.wait(
            0,
            Instant::now() + Duration::from_millis(400),
            &never,
            true,
            &quiet,
        );
        assert!(first.running);
        assert!(first.output.contains("up"), "{}", first.output);
        let cancelled = pty.wait(
            first.end_offset,
            Instant::now() + Duration::from_secs(10),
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
            Instant::now() + Duration::from_secs(5),
            &never,
            true,
            &quiet,
        );
        assert!(!after.running, "killed job must finish");
    }

    #[test]
    fn keeps_the_whole_output_for_the_caller_to_truncate() {
        let out = run_in_pty(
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
    }
}
