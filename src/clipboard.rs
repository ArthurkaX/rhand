//! Copying text to the system clipboard.
//!
//! `wl-copy` or `xclip` is used when one is available; otherwise [`copy`]
//! returns the OSC 52 escape sequence for the caller to write to the terminal
//! (which also works over SSH, where the local tools would copy to the wrong
//! machine). Over SSH the local tools are skipped.

use std::ffi::OsStr;
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const TOOLS: [&[&str]; 2] = [&["wl-copy"], &["xclip", "-selection", "clipboard"]];
const PASTE_TOOLS: [&[&str]; 2] = [
    &["wl-paste", "--no-newline"],
    &["xclip", "-o", "-selection", "clipboard"],
];
const TOOL_TIMEOUT: Duration = Duration::from_secs(2);

/// Copies `text` to the clipboard. Returns `None` when `wl-copy` or `xclip`
/// took it, or `Some(osc52_sequence)` when the caller should write that
/// sequence to the terminal instead.
pub fn copy(text: &str) -> Option<String> {
    let ssh = std::env::var_os("SSH_CONNECTION").is_some();
    let path = std::env::var_os("PATH");
    copy_with(text, ssh, path.as_deref())
}

/// Text from the local clipboard (Ctrl-V), or None when no tool has it.
/// Over SSH the local clipboard would be the wrong machine's.
pub fn paste() -> Option<String> {
    let ssh = std::env::var_os("SSH_CONNECTION").is_some();
    let path = std::env::var_os("PATH");
    paste_with(ssh, path.as_deref())
}

fn paste_with(skip_tools: bool, path: Option<&OsStr>) -> Option<String> {
    if skip_tools {
        return None;
    }
    for argv in PASTE_TOOLS {
        if let Some(text) = read_tool(argv, path) {
            return Some(text);
        }
    }
    None
}

fn read_tool(argv: &[&str], path: Option<&OsStr>) -> Option<String> {
    let mut cmd = Command::new(argv[0]);
    cmd.args(&argv[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    if let Some(path) = path {
        cmd.env("PATH", path);
    }
    let mut child = cmd.spawn().ok()?;
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => {
                return child
                    .wait_with_output()
                    .ok()
                    .map(|out| String::from_utf8_lossy(&out.stdout).to_string());
            }
            Ok(Some(_)) => return None,
            Ok(None) if started.elapsed() < TOOL_TIMEOUT => {
                std::thread::sleep(Duration::from_millis(10))
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// The OSC 52 sequence that asks the terminal itself to copy `text`.
pub fn osc52(text: &str) -> String {
    format!("\x1b]52;c;{}\x07", base64(text.as_bytes()))
}

fn copy_with(text: &str, skip_tools: bool, path: Option<&OsStr>) -> Option<String> {
    if !skip_tools {
        for argv in TOOLS {
            if run_tool(argv, text, path) {
                return None;
            }
        }
    }
    Some(osc52(text))
}

fn run_tool(argv: &[&str], text: &str, path: Option<&OsStr>) -> bool {
    let mut cmd = Command::new(argv[0]);
    cmd.args(&argv[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(path) = path {
        cmd.env("PATH", path);
    }
    let Ok(mut child) = cmd.spawn() else {
        return false;
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(text.as_bytes());
    }
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) if started.elapsed() < TOOL_TIMEOUT => {
                std::thread::sleep(Duration::from_millis(10))
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }
}

fn base64(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        out.push(ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(ALPHABET[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    struct TempBin {
        dir: PathBuf,
    }

    impl TempBin {
        fn new(name: &str) -> Self {
            let home = std::env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
            let n = COUNTER.fetch_add(1, Ordering::SeqCst);
            let dir = home
                .join("Scratch/rhand/tmp/clipboard-tests")
                .join(format!("{}-{n}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self { dir }
        }

        fn script(&self, name: &str, body: &str) {
            let path = self.dir.join(name);
            std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
            let mut perms = std::fs::metadata(&path).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&path, perms).unwrap();
        }

        fn path(&self) -> &OsStr {
            self.dir.as_os_str()
        }

        fn read(&self, name: &str) -> String {
            std::fs::read_to_string(self.dir.join(name)).unwrap()
        }
    }

    impl Drop for TempBin {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn q(path: &Path) -> String {
        format!("'{}'", path.display().to_string().replace('\'', "'\\''"))
    }

    #[test]
    fn osc52_wraps_rfc4648_base64() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foob"), "Zm9vYg==");
        assert_eq!(base64("привет".as_bytes()), "0L/RgNC40LLQtdGC");
        assert_eq!(osc52("foo"), "\x1b]52;c;Zm9v\x07");
    }

    #[test]
    fn wl_copy_takes_the_text_and_returns_none() {
        let bin = TempBin::new("wl");
        let out = bin.dir.join("out");
        bin.script("wl-copy", &format!("/bin/cat > {}", q(&out)));
        assert_eq!(copy_with("hello\nworld", false, Some(bin.path())), None);
        assert_eq!(std::fs::read_to_string(out).unwrap(), "hello\nworld");
    }

    #[test]
    fn xclip_is_tried_when_wl_copy_fails() {
        let bin = TempBin::new("xclip");
        let out = bin.dir.join("out");
        let args = bin.dir.join("args");
        bin.script("wl-copy", "exit 1");
        bin.script(
            "xclip",
            &format!(
                "printf '%s\\n' \"$@\" > {}; /bin/cat > {}",
                q(&args),
                q(&out)
            ),
        );
        assert_eq!(copy_with("via xclip", false, Some(bin.path())), None);
        assert_eq!(bin.read("out"), "via xclip");
        assert_eq!(bin.read("args"), "-selection\nclipboard\n");
    }

    #[test]
    fn falls_back_to_osc52_without_working_tools() {
        let bin = TempBin::new("fallback");
        assert_eq!(copy_with("hi", false, Some(bin.path())), Some(osc52("hi")));
        bin.script("wl-copy", "exit 1");
        assert_eq!(copy_with("hi", false, Some(bin.path())), Some(osc52("hi")));
    }

    #[test]
    fn ssh_skips_local_tools() {
        let bin = TempBin::new("ssh");
        let out = bin.dir.join("out");
        bin.script("wl-copy", &format!("/bin/cat > {}", q(&out)));
        assert_eq!(
            copy_with("remote", true, Some(bin.path())),
            Some(osc52("remote"))
        );
        assert!(
            !out.exists(),
            "the local clipboard tool must not run over SSH"
        );
    }
}
