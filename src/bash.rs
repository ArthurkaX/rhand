//! The single `bash` tool: fresh `bash -c` in a PTY, optional detached jobs.

use anyhow::{Context, Result, bail};
use nix::errno::Errno;
use nix::fcntl::{FcntlArg, OFlag, fcntl};
use nix::poll::{PollFd, PollFlags, PollTimeout, poll};
use nix::pty::openpty;
use nix::sys::signal::{Signal, kill, killpg};
use nix::unistd::{Pid, setsid};
use std::io::{ErrorKind, Read};
use std::os::fd::{AsFd, FromRawFd, IntoRawFd};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use crate::text::{strip_ansi, truncate_middle};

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

pub struct RunOutcome {
    /// Stripped and possibly truncated output.
    pub output: String,
    /// Stripped output as produced, before truncation.
    pub full: String,
    /// Length of the full stripped output in characters.
    pub full_chars: usize,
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
    output_limit: usize,
    cancelled: &dyn Fn() -> bool,
    on_output: &dyn Fn(&str),
) -> Result<RunOutcome> {
    let pty = openpty(Some(&WINSIZE), None::<&nix::sys::termios::Termios>).context("openpty")?;
    let master = pty.master;
    let slave = pty.slave;

    let mut cmd = Command::new("bash");
    cmd.arg("-c")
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
    let mut out: Vec<u8> = Vec::new();
    let mut buf = [0u8; 16 * 1024];
    let mut status: Option<ExitStatus> = None;
    let mut timed_out = false;
    let mut was_cancelled = false;
    let mut killed = false;
    let mut drain_until: Option<Instant> = None;
    let mut eof = false;
    let mut last_live = start;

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
    let text = strip_ansi(&raw);
    let full_chars = text.chars().count();
    let (output, _cut) = truncate_middle(&text, output_limit);

    Ok(RunOutcome {
        output,
        full: text,
        full_chars,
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
    cmd.arg("-c")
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

/// Header line for a tool result, e.g. `#3 exit=0 1.2s`.
pub fn header(n: u32, out: &RunOutcome) -> String {
    let code = match (out.timed_out, out.exit_code) {
        (true, _) => "timeout".to_string(),
        (false, Some(c)) => format!("exit={c}"),
        (false, None) => "exit=?".to_string(),
    };
    format!("#{n} {code} {:.1}s", out.elapsed.as_secs_f64())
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
            20_000,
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
            1000,
            &never,
            &quiet,
        )
        .unwrap();
        let out = run_in_pty(
            "echo \"X=${X-unset}\"; pwd",
            dir(),
            Duration::from_secs(5),
            1000,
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
            10_000,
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
            10_000,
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
            1000,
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
    fn truncates_long_output() {
        let out = run_in_pty(
            "seq 1 20000",
            dir(),
            Duration::from_secs(10),
            200,
            &never,
            &quiet,
        )
        .unwrap();
        assert!(out.full_chars > 200);
        assert!(out.output.contains("chars cut"));
        assert!(out.output.starts_with("1\n2\n"));
        assert!(out.output.trim_end().ends_with("20000"));
    }
}
