//! Copying text and reading text or images from the system clipboard.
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
const PASTE_TOOLS: [&[&str]; 3] = [
    &["wl-paste", "--no-newline", "--type", "text"],
    &[
        "xclip",
        "-o",
        "-selection",
        "clipboard",
        "-t",
        "UTF8_STRING",
    ],
    &["xclip", "-o", "-selection", "clipboard", "-t", "STRING"],
];
const IMAGE_TYPES: [&str; 3] = ["image/png", "image/jpeg", "image/webp"];
const TOOL_TIMEOUT: Duration = Duration::from_secs(2);

/// What Ctrl-V found in the clipboard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Content {
    Text(String),
    Image { media_type: String, data: Vec<u8> },
}

/// Copies `text` to the clipboard. Returns `None` when `wl-copy` or `xclip`
/// took it, or `Some(osc52_sequence)` when the caller should write that
/// sequence to the terminal instead.
pub fn copy(text: &str) -> Option<String> {
    let ssh = std::env::var_os("SSH_CONNECTION").is_some();
    let path = std::env::var_os("PATH");
    copy_with(text, ssh, path.as_deref())
}

/// Text or an image from the local clipboard (Ctrl-V), or None when no tool
/// has it. Over SSH the local clipboard would be the wrong machine's.
pub fn paste() -> Option<Content> {
    let ssh = std::env::var_os("SSH_CONNECTION").is_some();
    let path = std::env::var_os("PATH");
    paste_with(ssh, path.as_deref())
}

pub fn paste_with(skip_tools: bool, path: Option<&OsStr>) -> Option<Content> {
    if skip_tools {
        return None;
    }
    if let Some((media_type, data)) = preferred_image(path) {
        return Some(Content::Image { media_type, data });
    }
    if let Some(text) = paste_text(path) {
        return Some(Content::Text(text));
    }
    paste_image(path).map(|(media_type, data)| Content::Image { media_type, data })
}

/// An image wins over text when the clipboard offers one and no plain-text
/// target: browsers also offer `text/html` next to `image/png`.
fn preferred_image(path: Option<&OsStr>) -> Option<(String, Vec<u8>)> {
    if let Some(types) = read_tool(&["wl-paste", "--list-types"], path)
        && image_over_text(&types)
        && let Some(media_type) = pick_image_type(&types)
    {
        let argv = ["wl-paste", "--type", media_type];
        if let Some(data) = read_tool_bytes(&argv, path).filter(|data| !data.is_empty()) {
            return Some((media_type.to_string(), data));
        }
    }
    let targets = ["xclip", "-selection", "clipboard", "-t", "TARGETS", "-o"];
    if let Some(types) = read_tool(&targets, path)
        && image_over_text(&types)
        && let Some(media_type) = pick_image_type(&types)
    {
        let argv = ["xclip", "-selection", "clipboard", "-t", media_type, "-o"];
        if let Some(data) = read_tool_bytes(&argv, path).filter(|data| !data.is_empty()) {
            return Some((media_type.to_string(), data));
        }
    }
    None
}

fn image_over_text(types: &str) -> bool {
    pick_image_type(types).is_some() && !types.lines().any(is_plain_text_type)
}

fn is_plain_text_type(line: &str) -> bool {
    let lower = line.trim().to_ascii_lowercase();
    let compact: String = lower.chars().filter(|c| !c.is_whitespace()).collect();
    compact == "text/plain"
        || compact == "text/plain;charset=utf-8"
        || compact == "utf8_string"
        || compact == "string"
}

fn paste_text(path: Option<&OsStr>) -> Option<String> {
    for argv in PASTE_TOOLS {
        if let Some(text) = read_tool(argv, path).filter(|text| !text.is_empty()) {
            return Some(text);
        }
    }
    None
}

fn paste_image(path: Option<&OsStr>) -> Option<(String, Vec<u8>)> {
    if let Some(types) = read_tool(&["wl-paste", "--list-types"], path)
        && let Some(media_type) = pick_image_type(&types)
    {
        let argv = ["wl-paste", "--type", media_type];
        if let Some(data) = read_tool_bytes(&argv, path).filter(|data| !data.is_empty()) {
            return Some((media_type.to_string(), data));
        }
    }
    let targets = ["xclip", "-selection", "clipboard", "-t", "TARGETS", "-o"];
    if let Some(types) = read_tool(&targets, path)
        && let Some(media_type) = pick_image_type(&types)
    {
        let argv = ["xclip", "-selection", "clipboard", "-t", media_type, "-o"];
        if let Some(data) = read_tool_bytes(&argv, path).filter(|data| !data.is_empty()) {
            return Some((media_type.to_string(), data));
        }
    }
    None
}

fn pick_image_type(types: &str) -> Option<&'static str> {
    let offered: Vec<&str> = types
        .lines()
        .map(|line| line.split(';').next().unwrap_or("").trim())
        .collect();
    IMAGE_TYPES
        .iter()
        .copied()
        .find(|mime| offered.iter().any(|line| line.eq_ignore_ascii_case(mime)))
}

fn read_tool(argv: &[&str], path: Option<&OsStr>) -> Option<String> {
    let bytes = read_tool_bytes(argv, path)?;
    let text = String::from_utf8(bytes).ok()?;
    (!text.contains('\0')).then_some(text)
}

/// Whether a bracketed paste looks like text rather than binary garbage:
/// NUL bytes are rejected, and control characters (other than line breaks and
/// tabs) must stay a small share of the text.
pub fn pasteable_text(text: &str) -> bool {
    if text.contains('\0') {
        return false;
    }
    let total = text.chars().count();
    if total == 0 {
        return true;
    }
    let controls = text
        .chars()
        .filter(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
        .count();
    controls * 10 <= total
}

fn read_tool_bytes(argv: &[&str], path: Option<&OsStr>) -> Option<Vec<u8>> {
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
                return child.wait_with_output().ok().map(|out| out.stdout);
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
    format!(
        "\x1b]52;c;{}\x07",
        crate::util::base64::encode(text.as_bytes())
    )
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
        use crate::util::base64::encode as base64;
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
    fn paste_asks_for_text_explicitly() {
        let bin = TempBin::new("paste-text");
        let args = bin.dir.join("args");
        bin.script(
            "wl-paste",
            &format!("printf '%s\\n' \"$@\" > {}; printf 'hello'", q(&args)),
        );
        assert_eq!(
            paste_with(false, Some(bin.path())),
            Some(Content::Text("hello".into()))
        );
        assert_eq!(bin.read("args"), "--no-newline\n--type\ntext\n");
    }

    #[test]
    fn xclip_falls_back_from_utf8_string_to_string() {
        let bin = TempBin::new("paste-xclip");
        bin.script("wl-paste", "exit 1");
        let args = bin.dir.join("args");
        bin.script(
            "xclip",
            &format!(
                "printf '%s\\n' \"$@\" >> {}; case \" $* \" in *' UTF8_STRING '*) exit 1;; esac; printf 'via string'",
                q(&args)
            ),
        );
        assert_eq!(
            paste_with(false, Some(bin.path())),
            Some(Content::Text("via string".into()))
        );
        assert_eq!(
            bin.read("args"),
            "-selection\nclipboard\n-t\nTARGETS\n-o\n-o\n-selection\nclipboard\n-t\nUTF8_STRING\n-o\n-selection\nclipboard\n-t\nSTRING\n"
        );
    }

    #[test]
    fn invalid_utf8_and_nul_are_not_text() {
        let bin = TempBin::new("paste-binary");
        bin.script("wl-paste", "printf '\\211PNG\\r\\n\\032'");
        assert_eq!(paste_with(false, Some(bin.path())), None);
        bin.script("wl-paste", "printf 'a\\000b'");
        assert_eq!(paste_with(false, Some(bin.path())), None);
    }

    #[test]
    fn pasteable_text_rejects_binary_garbage() {
        assert!(pasteable_text("hello\nworld\t!"));
        assert!(!pasteable_text("hello\0world"));
        assert!(!pasteable_text("\u{1}\u{2}\u{3}\u{4}abc"));
        assert!(pasteable_text("a\u{1}bcdefghij"));
    }

    #[test]
    fn wl_paste_reads_an_image_from_the_clipboard() {
        let bin = TempBin::new("wl-image");
        bin.script(
            "wl-paste",
            "case \" $* \" in\n\
             *' --list-types '*) printf 'text/plain\\nimage/png\\n' ;;\n\
             *' --type image/png '*) printf '\\211PNG\\r\\n\\032\\n' ;;\n\
             *) exit 1 ;;\n\
             esac",
        );
        assert_eq!(
            paste_with(false, Some(bin.path())),
            Some(Content::Image {
                media_type: "image/png".into(),
                data: b"\x89PNG\r\n\x1a\n".to_vec(),
            })
        );
    }

    #[test]
    fn browser_image_beats_html_text() {
        let bin = TempBin::new("browser-image");
        bin.script(
            "wl-paste",
            "case \" $* \" in\n\
             *' --list-types '*) printf 'text/html\\nimage/png\\n' ;;\n\
             *' --type image/png '*) printf 'PNG' ;;\n\
             *' --type text '*) printf '<html>fallback</html>' ;;\n\
             *) exit 1 ;;\n\
             esac",
        );
        assert_eq!(
            paste_with(false, Some(bin.path())),
            Some(Content::Image {
                media_type: "image/png".into(),
                data: b"PNG".to_vec(),
            })
        );
    }

    #[test]
    fn plain_text_still_beats_an_image_when_offered() {
        let bin = TempBin::new("plain-text-image");
        bin.script(
            "wl-paste",
            "case \" $* \" in\n\
             *' --list-types '*) printf 'text/plain;charset=utf-8\\nimage/png\\n' ;;\n\
             *' --type text '*) printf 'caption' ;;\n\
             *' --type image/png '*) printf 'PNG' ;;\n\
             *) exit 1 ;;\n\
             esac",
        );
        assert_eq!(
            paste_with(false, Some(bin.path())),
            Some(Content::Text("caption".into()))
        );
    }

    #[test]
    fn xclip_reads_image_targets_when_wl_paste_fails() {
        let bin = TempBin::new("xclip-image");
        bin.script("wl-paste", "exit 1");
        bin.script(
            "xclip",
            "case \" $* \" in\n\
             *' -t TARGETS -o '*) printf 'TARGETS\\ntext/plain\\nimage/jpeg\\n' ;;\n\
             *' -t image/jpeg -o '*) printf 'JPEGDATA' ;;\n\
             *) exit 1 ;;\n\
             esac",
        );
        assert_eq!(
            paste_with(false, Some(bin.path())),
            Some(Content::Image {
                media_type: "image/jpeg".into(),
                data: b"JPEGDATA".to_vec(),
            })
        );
        bin.script("wl-paste", "exit 1");
        bin.script(
            "xclip",
            "case \" $* \" in\n\
             *' -t TARGETS -o '*) printf 'text/plain\\n' ;;\n\
             *) exit 1 ;;\n\
             esac",
        );
        assert_eq!(paste_with(false, Some(bin.path())), None);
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
