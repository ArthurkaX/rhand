//! Project context prefetched into task user messages.
//!
//! The block is deliberately small (at most [`MAX_BYTES`], roughly 6k tokens
//! at the 4-bytes-per-token estimate used elsewhere), never touches the
//! system prompt or earlier history, and only exposes regular text files
//! inside the project root. Secrets, binaries, symlinks and paths escaping
//! the project are left out.
//!
//! Every task message gets excerpts of files mentioned in it, including the
//! first; the git status and top-level tree go only into the first message of
//! a session, and a later message without mentioned files gets no block.

use std::io::Read;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use nix::sys::signal::{Signal, killpg};
use nix::unistd::Pid;

use crate::runtime::clock::{Clock, SystemClock};

/// Opening marker of a prefetch block (also used to hide it in the UI).
pub const OPEN: &str = "<project_context>\n";
const CLOSE: &str = "</project_context>\n";

/// Budget of the whole block in bytes: ≈6k tokens by `est_tokens`.
pub const MAX_BYTES: usize = 24_000;
const MAX_GIT_BYTES: usize = 2_000;
const MAX_GIT_LINES: usize = 40;
const MAX_TREE_ENTRIES: usize = 80;
const MAX_MENTIONED_FILES: usize = 8;
const MAX_FILE_BYTES: usize = 8_000;
const MAX_FILE_LINES: usize = 200;
const REDACTED: &str = "[line omitted: possible secret]";
const TRUNCATED: &str = "… [truncated]";
const GIT_TIMEOUT: Duration = Duration::from_secs(2);

/// Whether a text block is the project prefetch block.
pub fn is_block(text: &str) -> bool {
    text.starts_with(OPEN)
}

/// Builds the project data block for a task started in `cwd`.
///
/// Git and filesystem work runs on a blocking thread so a large repository or
/// slow `git status` cannot stall the async loop.
pub async fn project_block(cwd: &Path, task: &str, include_project: bool) -> Option<String> {
    let cwd = cwd.to_path_buf();
    let task = task.to_string();
    tokio::task::spawn_blocking(move || project_block_sync(&cwd, &task, include_project))
        .await
        .ok()
        .flatten()
}

fn project_block_sync(cwd: &Path, task: &str, include_project: bool) -> Option<String> {
    let (root, root_timed_out) = project_root(cwd)?;
    let mut body = String::new();

    if include_project {
        body.push_str(&format!("root: {}\n", root.display()));
        if root_timed_out {
            body.push_str("git status -sb: unavailable (timed out)\n");
        } else {
            match git_status(cwd) {
                GitStatus::Ok(status) if status.is_empty() => {}
                GitStatus::Ok(status) => {
                    body.push_str("git status -sb:\n");
                    body.push_str(&status);
                    if !status.ends_with('\n') {
                        body.push('\n');
                    }
                }
                GitStatus::Timeout => {
                    body.push_str("git status -sb: unavailable (timed out)\n");
                }
                GitStatus::Failed => {
                    body.push_str("git status -sb: unavailable (not a git repository)\n");
                }
            }
        }

        if let Some(tree) = top_level(&root) {
            body.push_str("top level:\n");
            if tree.is_empty() {
                body.push_str("(empty)\n");
            } else {
                body.push_str(&tree);
            }
        }
    }

    let budget = MAX_BYTES.saturating_sub(OPEN.len() + CLOSE.len());
    let mut mentioned = String::new();
    for file in mentioned_files(&root, cwd, task) {
        let rel = file
            .strip_prefix(&root)
            .unwrap_or(&file)
            .display()
            .to_string();
        let Some(content) = read_text(&file) else {
            continue;
        };
        let header = format!("--- {rel} ---\n");
        let used = body.len() + mentioned.len();
        if used + header.len() + TRUNCATED.len() + 1 > budget {
            mentioned.push_str("… [prefetch budget reached]\n");
            break;
        }
        let room = budget - used - header.len();
        mentioned.push_str(&header);
        mentioned.push_str(&fit(&content, room));
        if !mentioned.ends_with('\n') {
            mentioned.push('\n');
        }
    }
    if !mentioned.is_empty() {
        body.push_str("mentioned files:\n");
        body.push_str(&mentioned);
    } else if !include_project {
        return None;
    }

    let body = fit(&body, budget);
    Some(format!("{OPEN}{body}{CLOSE}"))
}

fn project_root(cwd: &Path) -> Option<(PathBuf, bool)> {
    match git_toplevel(cwd) {
        GitRun::Ok(root) => Some((root, false)),
        GitRun::Timeout => Some((cwd.canonicalize().ok()?, true)),
        GitRun::Failed => Some((cwd.canonicalize().ok()?, false)),
    }
}

fn git_command(cwd: &Path) -> Command {
    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(cwd)
        .arg("-c")
        .arg("core.fsmonitor=false")
        .stdin(Stdio::null())
        .stderr(Stdio::null());
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("GIT_") {
            cmd.env_remove(name);
        }
    }
    cmd.env("GIT_OPTIONAL_LOCKS", "0");
    cmd
}

enum GitRun {
    Ok(PathBuf),
    Failed,
    Timeout,
}

enum GitStatus {
    Ok(String),
    Failed,
    Timeout,
}

fn git_toplevel(cwd: &Path) -> GitRun {
    match run_git(cwd, &["rev-parse", "--show-toplevel"], GIT_TIMEOUT) {
        GitOutput::Ok(raw) => {
            let root = raw.trim();
            if root.is_empty() {
                GitRun::Failed
            } else {
                let path = PathBuf::from(root);
                GitRun::Ok(path.canonicalize().unwrap_or(path))
            }
        }
        GitOutput::Failed => GitRun::Failed,
        GitOutput::Timeout => GitRun::Timeout,
    }
}

fn git_status(cwd: &Path) -> GitStatus {
    let raw = match run_git(
        cwd,
        &["status", "--no-color", "-sb", "--untracked-files=normal"],
        GIT_TIMEOUT,
    ) {
        GitOutput::Ok(raw) => raw,
        GitOutput::Failed => return GitStatus::Failed,
        GitOutput::Timeout => return GitStatus::Timeout,
    };
    let mut lines = Vec::new();
    let mut bytes = 0usize;
    let mut truncated = false;
    for line in raw.lines() {
        if lines.len() >= MAX_GIT_LINES {
            truncated = true;
            break;
        }
        if !line.starts_with("## ") {
            let path = line.get(3..).unwrap_or(line).trim();
            if secret_path(path) {
                continue;
            }
        }
        if bytes + line.len() + 1 > MAX_GIT_BYTES {
            truncated = true;
            break;
        }
        bytes += line.len() + 1;
        lines.push(line);
    }
    let mut text = lines.join("\n");
    if truncated {
        text.push('\n');
        text.push_str("… [git status truncated]");
    }
    GitStatus::Ok(text)
}

enum GitOutput {
    Ok(String),
    Failed,
    Timeout,
}

/// Runs git with a hard timeout; see [`run_command`].
fn run_git(cwd: &Path, args: &[&str], timeout: Duration) -> GitOutput {
    let mut cmd = git_command(cwd);
    cmd.args(args).stdout(Stdio::piped());
    run_command_with_clock(&SystemClock::new(), &mut cmd, timeout)
}

/// Runs `cmd` with stdout drained on a separate thread (so a full pipe cannot
/// deadlock) and a hard timeout: after it the process is killed and waited for.
enum CommandEvent {
    Output(Vec<u8>),
    Eof,
    Exit(std::io::Result<std::process::ExitStatus>),
}

fn run_command_with_clock(clock: &dyn Clock, cmd: &mut Command, timeout: Duration) -> GitOutput {
    cmd.stdout(Stdio::piped());
    cmd.process_group(0);
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(_) => return GitOutput::Failed,
    };
    let pid = child.id();
    let Some(mut stdout) = child.stdout.take() else {
        kill_process_group(pid);
        let _ = child.kill();
        let _ = child.wait();
        return GitOutput::Failed;
    };
    let (tx, rx) = mpsc::channel();
    let output_tx = tx.clone();
    let reader = std::thread::spawn(move || {
        let mut buf = [0u8; 8192];
        loop {
            match stdout.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if output_tx
                        .send(CommandEvent::Output(buf[..n].to_vec()))
                        .is_err()
                    {
                        return;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        let _ = output_tx.send(CommandEvent::Eof);
    });
    let exit_tx = tx;
    let waiter = std::thread::spawn(move || {
        let result = child.wait();
        let _ = exit_tx.send(CommandEvent::Exit(result));
    });

    let deadline = clock.now() + timeout;
    let mut bytes = Vec::new();
    let mut status = None;
    let mut eof = false;
    let mut timed_out = false;
    let mut failed = false;
    let mut remaining = timeout;
    loop {
        match rx.recv_timeout(remaining) {
            Ok(CommandEvent::Output(chunk)) => {
                bytes.extend_from_slice(&chunk);
                remaining = deadline.saturating_duration_since(clock.now());
                if remaining.is_zero() {
                    timed_out = true;
                    break;
                }
            }
            Ok(CommandEvent::Eof) => {
                eof = true;
                remaining = deadline.saturating_duration_since(clock.now());
                if eof && status.is_some() {
                    break;
                }
            }
            Ok(CommandEvent::Exit(result)) => match result {
                Ok(done) => {
                    status = Some(done);
                    if eof {
                        break;
                    }
                    remaining = deadline.saturating_duration_since(clock.now());
                }
                Err(_) => {
                    failed = true;
                    break;
                }
            },
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                timed_out = true;
                break;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    if timed_out || failed {
        kill_process_group(pid);
        let _ = reader.join();
        let _ = waiter.join();
        return if timed_out {
            GitOutput::Timeout
        } else {
            GitOutput::Failed
        };
    }
    let _ = reader.join();
    let _ = waiter.join();
    match status {
        Some(status) if status.success() => {
            GitOutput::Ok(String::from_utf8_lossy(&bytes).into_owned())
        }
        _ => GitOutput::Failed,
    }
}

/// Kills the whole process group led by `pid`, then the leader as a fallback.
fn kill_process_group(pid: u32) {
    let pgid = Pid::from_raw(pid as i32);
    let _ = killpg(pgid, Signal::SIGKILL);
    let _ = nix::sys::signal::kill(pgid, Signal::SIGKILL);
}

fn top_level(root: &Path) -> Option<String> {
    let mut entries: Vec<String> = Vec::new();
    let mut skipped = 0usize;
    for entry in std::fs::read_dir(root).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.is_empty() || noise_name(&name) || secret_path(&name) {
            continue;
        }
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_symlink() {
            // Following a symlink could leave the project.
            continue;
        }
        if kind.is_dir() {
            entries.push(format!("{name}/"));
        } else if kind.is_file() {
            if binary_name(&name) {
                continue;
            }
            entries.push(name);
        }
    }
    entries.sort();
    if entries.len() > MAX_TREE_ENTRIES {
        skipped = entries.len() - MAX_TREE_ENTRIES;
        entries.truncate(MAX_TREE_ENTRIES);
    }
    let mut out = String::new();
    for entry in entries {
        out.push_str(&entry);
        out.push('\n');
    }
    if skipped > 0 {
        out.push_str(&format!("… (+{skipped} more)\n"));
    }
    Some(out)
}

fn noise_name(name: &str) -> bool {
    matches!(
        name,
        ".git"
            | ".hg"
            | ".svn"
            | "target"
            | "node_modules"
            | "__pycache__"
            | ".venv"
            | "venv"
            | ".mypy_cache"
            | ".pytest_cache"
            | ".ruff_cache"
            | ".tox"
            | ".DS_Store"
    )
}

fn secret_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower == ".env"
        || lower.starts_with(".env.")
        || lower.ends_with(".env")
        || lower == ".envrc"
        || matches!(
            lower.as_str(),
            ".netrc" | ".npmrc" | ".pypirc" | ".git-credentials"
        )
        || lower.starts_with("id_rsa")
        || lower.starts_with("id_ed25519")
        || lower.starts_with("id_ecdsa")
        || lower.contains("credential")
        || lower.contains("secret")
        || lower.contains("password")
        || lower.contains("passwd")
        || lower.contains("apikey")
        || lower.contains("api_key")
        || lower.contains("api-key")
        || lower.contains("private_key")
    {
        return true;
    }
    matches!(
        Path::new(name).extension().and_then(|e| e.to_str()),
        Some("pem" | "key" | "p12" | "pfx" | "jks" | "keystore" | "der" | "kdbx" | "asc" | "gpg")
    )
}

fn secret_path(path: &str) -> bool {
    path.split(['/', '\\', ' ', '>'])
        .filter(|part| !part.is_empty() && *part != "." && *part != "..")
        .any(secret_name)
}

fn binary_name(name: &str) -> bool {
    matches!(
        Path::new(name)
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some(
            "png"
                | "jpg"
                | "jpeg"
                | "gif"
                | "webp"
                | "ico"
                | "bmp"
                | "tiff"
                | "pdf"
                | "zip"
                | "tar"
                | "gz"
                | "xz"
                | "bz2"
                | "zst"
                | "7z"
                | "rar"
                | "exe"
                | "dll"
                | "so"
                | "dylib"
                | "o"
                | "a"
                | "rlib"
                | "wasm"
                | "class"
                | "jar"
                | "pyc"
                | "mp3"
                | "mp4"
                | "wav"
                | "ogg"
                | "flac"
                | "woff"
                | "woff2"
                | "ttf"
                | "otf"
                | "db"
                | "sqlite"
                | "sqlite3"
                | "bin"
                | "dat"
                | "iso"
                | "img"
        )
    )
}

/// Extracts files mentioned in the task text, restricted to regular files
/// inside `root` (no symlinks, no `..` escapes, no secrets).
fn mentioned_files(root: &Path, cwd: &Path, task: &str) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for raw in task.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '`' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ',' | ';'
            )
    }) {
        let token = raw.trim_matches(|c: char| {
            matches!(
                c,
                '`' | '"'
                    | '\''
                    | ','
                    | ';'
                    | ':'
                    | '!'
                    | '?'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '<'
                    | '>'
            )
        });
        let token = token.strip_prefix('@').unwrap_or(token);
        let token = strip_line_suffix(token);
        let token = token.strip_suffix('.').unwrap_or(token);
        if token.is_empty() || token == "." || token == ".." || token.contains("://") {
            continue;
        }
        let path = Path::new(token);
        let candidates = if path.is_absolute() {
            vec![path.to_path_buf()]
        } else {
            vec![cwd.join(path), root.join(path)]
        };
        for candidate in candidates {
            if let Some(file) = safe_file(root, &candidate)
                && !found.contains(&file)
            {
                found.push(file);
                break;
            }
        }
        if found.len() >= MAX_MENTIONED_FILES {
            break;
        }
    }
    found
}

fn strip_line_suffix(token: &str) -> &str {
    let mut base = token;
    loop {
        let Some((head, tail)) = base.rsplit_once(':') else {
            return base;
        };
        if head.is_empty() {
            return base;
        }
        let lineish = tail
            .split_once(':')
            .map(|(a, b)| is_digits(a) && is_digits(b))
            .unwrap_or_else(|| is_digits(tail));
        if !lineish {
            return base;
        }
        base = head;
    }
}

fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

fn safe_file(root: &Path, candidate: &Path) -> Option<PathBuf> {
    // `symlink_metadata` rejects symlinks themselves; canonicalization then
    // makes sure no parent component escapes the project.
    let meta = std::fs::symlink_metadata(candidate).ok()?;
    if !meta.file_type().is_file() {
        return None;
    }
    let canonical = candidate.canonicalize().ok()?;
    if !canonical.starts_with(root) {
        return None;
    }
    let rel = canonical.strip_prefix(root).ok()?;
    let mut has_normal = false;
    for component in rel.components() {
        match component {
            Component::Normal(part) => {
                has_normal = true;
                let name = part.to_string_lossy();
                if secret_name(&name) || binary_name(&name) {
                    return None;
                }
            }
            Component::CurDir => {}
            _ => return None,
        }
    }
    has_normal.then_some(canonical)
}

fn read_text(path: &Path) -> Option<String> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut bytes = Vec::new();
    file.by_ref()
        .take((MAX_FILE_BYTES * 2) as u64)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.contains(&0) {
        return None;
    }
    let text = match std::str::from_utf8(&bytes) {
        Ok(text) => text,
        // A multi-byte character split by the read limit: drop its tail.
        Err(err) if err.error_len().is_none() => {
            std::str::from_utf8(&bytes[..err.valid_up_to()]).ok()?
        }
        Err(_) => return None,
    };
    let lower = text.to_ascii_lowercase();
    if lower.contains("-----begin ") && lower.contains("private key") {
        return None;
    }
    let mut lines = Vec::new();
    let mut truncated = false;
    for line in text.lines() {
        if lines.len() >= MAX_FILE_LINES {
            truncated = true;
            break;
        }
        let line = if line_is_secret(line) {
            REDACTED.to_string()
        } else {
            line.to_string()
        };
        if lines.iter().map(|l: &String| l.len() + 1).sum::<usize>() + line.len() + 1
            > MAX_FILE_BYTES
        {
            truncated = true;
            break;
        }
        lines.push(line);
    }
    let mut out = lines.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    if truncated {
        out.push_str(TRUNCATED);
        out.push('\n');
    }
    Some(out)
}

fn line_is_secret(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    if lower.contains("-----begin ") && lower.contains("private key") {
        return true;
    }
    if has_bearer_value(&lower) {
        return true;
    }
    for (idx, ch) in line.char_indices() {
        if ch != '=' && ch != ':' {
            continue;
        }
        if !is_assignment_separator(line, idx, ch) {
            continue;
        }
        let Some((name, name_start)) = name_before(line, idx) else {
            continue;
        };
        if !is_secret_name(name) {
            continue;
        }
        let value = line[idx + ch.len_utf8()..].trim_start();
        let quoted = value
            .as_bytes()
            .first()
            .is_some_and(|b| matches!(*b, b'"' | b'\'' | b'`'));
        if !quoted && code_prefix(&lower[..name_start]) {
            continue;
        }
        if value_is_literal(value) {
            return true;
        }
    }
    false
}

fn is_assignment_separator(line: &str, idx: usize, sep: char) -> bool {
    let prev = line[..idx].chars().next_back();
    let next = line[idx + sep.len_utf8()..].chars().next();
    match sep {
        '=' => !matches!(prev, Some('=' | '<' | '>' | '!')) && !matches!(next, Some('=' | '>')),
        ':' => !matches!(prev, Some(':' | '-')) && !matches!(next, Some(':' | '=' | '/')),
        _ => false,
    }
}

fn name_before(line: &str, idx: usize) -> Option<(&str, usize)> {
    let mut end = idx;
    while end > 0 {
        let c = line[..end].chars().next_back()?;
        if !c.is_whitespace() {
            break;
        }
        end -= c.len_utf8();
    }
    if end == 0 {
        return None;
    }
    let last = line[..end].chars().next_back()?;
    if matches!(last, '"' | '\'' | '`') {
        let inner_end = end - last.len_utf8();
        let start = line[..inner_end].rfind(last)? + last.len_utf8();
        return (start < inner_end).then_some((&line[start..inner_end], start));
    }
    let mut start = end;
    while start > 0 {
        let c = line[..start].chars().next_back()?;
        if c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '$') {
            start -= c.len_utf8();
        } else {
            break;
        }
    }
    (start < end).then_some((&line[start..end], start))
}

fn is_secret_name(name: &str) -> bool {
    let words = identifier_words(name);
    const SECRET_WORDS: [&str; 8] = [
        "secret",
        "password",
        "passwd",
        "passphrase",
        "token",
        "credential",
        "credentials",
        "apikey",
    ];
    if words.iter().any(|w| SECRET_WORDS.contains(&w.as_str())) {
        return true;
    }
    for pair in words.windows(2) {
        if pair[1] == "key"
            && matches!(
                pair[0].as_str(),
                "api"
                    | "access"
                    | "private"
                    | "auth"
                    | "secret"
                    | "signing"
                    | "encryption"
                    | "master"
                    | "client"
            )
        {
            return true;
        }
    }
    false
}

fn identifier_words(name: &str) -> Vec<String> {
    let chars: Vec<char> = name.chars().collect();
    let mut words = Vec::new();
    let mut current = String::new();
    for (i, &c) in chars.iter().enumerate() {
        if !c.is_ascii_alphanumeric() {
            if !current.is_empty() {
                words.push(std::mem::take(&mut current));
            }
            continue;
        }
        if !current.is_empty() && c.is_ascii_uppercase() {
            let prev = chars[i - 1];
            let next_is_lower = chars.get(i + 1).is_some_and(|n| n.is_ascii_lowercase());
            if prev.is_ascii_lowercase()
                || prev.is_ascii_digit()
                || (prev.is_ascii_uppercase() && next_is_lower)
            {
                words.push(std::mem::take(&mut current));
            }
        }
        current.push(c.to_ascii_lowercase());
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

/// A declaration before the name means the unquoted value is a type or code
/// expression, not a config literal.
fn code_prefix(prefix: &str) -> bool {
    prefix
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .any(|word| {
            matches!(
                word,
                "let"
                    | "pub"
                    | "fn"
                    | "const"
                    | "static"
                    | "mut"
                    | "struct"
                    | "enum"
                    | "type"
                    | "impl"
            )
        })
}

fn word_boundaries(bytes: &[u8], start: usize, end: usize) -> bool {
    let before_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
    let after_ok =
        end >= bytes.len() || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
    before_ok && after_ok
}

/// An assignment value: a quoted string, or an unquoted config-like value,
/// never a type or a code expression such as `strip(token);`.
fn value_is_literal(value: &str) -> bool {
    let value = value.trim();
    let Some(first) = value.as_bytes().first() else {
        return false;
    };
    if matches!(*first, b'"' | b'\'' | b'`') {
        return true;
    }
    let value = strip_trailing_comment(value);
    if value.is_empty() {
        return false;
    }
    if value
        .chars()
        .any(|c| matches!(c, '(' | ')' | '{' | '}' | '[' | ']' | '<' | '>' | '&' | '|'))
    {
        return false;
    }
    if value.contains("->") || value.contains("=>") || value.contains("::") {
        return false;
    }
    if matches!(value.chars().last(), Some(';' | ',' | '\\')) {
        return false;
    }
    if [" == ", " != ", " && ", " || "]
        .iter()
        .any(|op| value.contains(op))
    {
        return false;
    }
    true
}

fn strip_trailing_comment(value: &str) -> &str {
    for (idx, _) in value.match_indices('#') {
        if idx > 0
            && value[..idx]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_whitespace())
        {
            return value[..idx].trim_end();
        }
    }
    value.trim_end()
}

fn has_bearer_value(lower: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = lower[start..].find("bearer") {
        let at = start + pos;
        let end = at + "bearer".len();
        start = at + 1;
        if !word_boundaries(lower.as_bytes(), at, end) {
            continue;
        }
        let rest = &lower[end..];
        let trimmed = rest.trim_start_matches([' ', '\t']);
        if trimmed.len() == rest.len() {
            continue;
        }
        let value = trimmed.split_whitespace().next().unwrap_or("");
        if value.is_empty()
            || value.starts_with('=')
            || value
                .chars()
                .any(|c| matches!(c, '(' | ')' | '{' | '}' | ';' | ',' | '"' | '\'' | '`'))
        {
            continue;
        }
        return true;
    }
    false
}

/// Fits `text` into at most `max` bytes, cutting on a character boundary and
/// appending a marker when something was dropped.
fn fit(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let marker = format!("\n{TRUNCATED}\n");
    if max <= marker.len() {
        return cut_chars(text, max);
    }
    let mut out = cut_chars(text, max - marker.len());
    out.push_str(&marker);
    out
}

fn cut_chars(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let mut end = max;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn temp(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("rh-prefetch-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[tokio::test]
    async fn block_has_project_data_and_leaves_secrets_binaries_and_escapes_out() {
        let root = temp("basic");
        let outside = temp("outside");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn answer() -> u32 { 42 }\n").unwrap();
        std::fs::write(root.join(".env"), "API_KEY=super-secret-value\n").unwrap();
        std::fs::write(root.join("logo.png"), b"\x89PNG\r\n\x1a\n\0\0binary").unwrap();
        std::fs::write(outside.join("private.txt"), "outside-secret").unwrap();
        symlink(outside.join("private.txt"), root.join("link.txt")).unwrap();
        std::fs::write(
            root.join("config.toml"),
            "api_key = \"sk-hidden\"\nname = \"visible\"\n",
        )
        .unwrap();

        let task =
            "look at src/lib.rs and `config.toml`, ../outside/private.txt, link.txt and logo.png";
        let block = project_block(&root, task, true).await.unwrap();
        assert!(is_block(&block), "{block}");
        assert!(block.contains(&format!("root: {}", root.canonicalize().unwrap().display())));
        assert!(block.contains("Cargo.toml"));
        assert!(block.contains("src/"));
        assert!(block.contains("git status -sb: unavailable (not a git repository)"));
        assert!(block.contains("pub fn answer() -> u32 { 42 }"), "{block}");
        assert!(block.contains("name = \"visible\""), "{block}");
        assert!(block.contains("src/lib.rs"), "{block}");
        assert!(block.contains("config.toml"), "{block}");
        assert!(!block.contains("super-secret-value"), "{block}");
        assert!(!block.contains(".env"), "{block}");
        assert!(!block.contains("sk-hidden"), "{block}");
        assert!(block.contains(REDACTED), "{block}");
        assert!(!block.contains("outside-secret"), "{block}");
        assert!(!block.contains("link.txt"), "{block}");
        assert!(!block.contains("logo.png"), "{block}");
        assert!(block.len() <= MAX_BYTES, "{}", block.len());
        let _ = std::fs::remove_dir_all(root);
        let _ = std::fs::remove_dir_all(outside);
    }

    #[tokio::test]
    async fn first_block_has_overview_later_blocks_only_mentioned_files() {
        let root = temp("later");
        std::fs::write(root.join("a.txt"), "alpha\n").unwrap();
        std::fs::write(root.join("b.txt"), "bravo\n").unwrap();

        let first = project_block(&root, "read b.txt and a.txt", true)
            .await
            .unwrap();
        assert!(first.contains("root:"), "{first}");
        assert!(first.contains("top level:"), "{first}");
        assert!(
            first.contains("a.txt") && first.contains("b.txt"),
            "{first}"
        );
        assert!(
            first.contains("alpha") && first.contains("bravo"),
            "{first}"
        );
        let a = first.find("--- b.txt ---").unwrap();
        let b = first.find("--- a.txt ---").unwrap();
        assert!(a < b, "mentioned files keep task order: {first}");

        let later = project_block(&root, "now check a.txt", false)
            .await
            .unwrap();
        assert!(!later.contains("root:"), "{later}");
        assert!(!later.contains("git status"), "{later}");
        assert!(!later.contains("top level:"), "{later}");
        assert!(later.contains("--- a.txt ---"), "{later}");
        assert!(later.contains("alpha"), "{later}");
        assert!(!later.contains("bravo"), "{later}");

        assert!(
            project_block(&root, "next task", false).await.is_none(),
            "no mentioned files means no block"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn block_is_capped_around_the_token_budget() {
        let root = temp("budget");
        std::fs::write(root.join("big.txt"), "x".repeat(MAX_BYTES * 2)).unwrap();
        let block = project_block(&root, "read big.txt", true).await.unwrap();
        assert!(block.len() <= MAX_BYTES, "{}", block.len());
        assert!(block.contains(TRUNCATED), "{block}");
        assert!(
            crate::history::est_tokens(&block) <= 6_000,
            "{}",
            crate::history::est_tokens(&block)
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn git_status_is_short_and_skips_secret_paths() {
        let root = temp("git");
        let git = Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(["init", "-q"])
            .status();
        if git.map(|s| s.success()).unwrap_or(false) {
            std::fs::write(root.join("new.txt"), "hello\n").unwrap();
            std::fs::write(root.join(".env"), "TOKEN=hidden\n").unwrap();
            let block = project_block(&root, "task", true).await.unwrap();
            assert!(block.contains("git status -sb:"), "{block}");
            assert!(block.contains("new.txt"), "{block}");
            assert!(!block.contains(".env"), "{block}");
        }
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn line_suffixes_and_trailing_punctuation_are_stripped() {
        assert_eq!(strip_line_suffix("src/foo.rs:12"), "src/foo.rs");
        assert_eq!(strip_line_suffix("src/foo.rs:12:3"), "src/foo.rs");
        assert_eq!(strip_line_suffix("a:b"), "a:b");
    }

    #[test]
    fn secret_lines_cut_only_literal_assignments_and_headers() {
        let cut = [
            "secret_key = \"abc\"",
            "SECRET_KEY_BASE=abc123",
            "DB_PASSWORD_PROD=hunter2",
            "clientSecret: \"abc\"",
            "\"accessToken\": \"abc\"",
            "PASSWORD=YWJjZA==",
            "password = p@ss,word;1",
            "password: correct horse battery",
            "TOKEN=abc # comment",
            "api_key = \"sk-x\"",
            "API_KEY=abc",
            "password: hunter2",
            "Authorization: Bearer abc",
            "AWS_SECRET_ACCESS_KEY=abc/def+1",
            "export GITHUB_TOKEN=ghp_abc",
            "let api_key = \"sk-x\";",
            "api_key=\"sk-hidden\" # comment?",
            "\"password\": \"hunter2\",",
            "token: eyJhbGciOiJIUzI1NiJ9.payload.sig",
            "-----BEGIN RSA PRIVATE KEY-----",
            "-----BEGIN OPENSSH PRIVATE KEY-----",
            "  client_secret = 'shh'",
            "auth_token=xyz",
        ];
        for line in cut {
            assert!(line_is_secret(line), "should cut: {line:?}");
        }
        let keep = [
            "pub tokens: usize,",
            "let token = strip(token);",
            "token: String,",
            "fn f(token: &str) -> bool {",
            "if token == \".\" {",
            "max_tokens: 100,",
            "let tokens = 5;",
            "self.token = token;",
            "pub fn token(&self) -> &str {",
            "let count: usize = tokens.len();",
            "let x = if token == \"abc\" { 1 } else { 0 };",
            "if password == other {",
            "type Token = String;",
            "name = \"visible\"",
            "let bearer = value;",
            "let secret = compute_secret();",
            "api_key = std::env::var(\"KEY\")",
            "token: Vec<String>,",
            "pub token: String",
            "let refresh_token: String",
            "const API_KEY: &str = \"x\";",
        ];
        for line in keep {
            assert!(!line_is_secret(line), "should keep: {line:?}");
        }
    }

    #[test]
    fn cyrillic_file_cut_inside_a_character_is_kept() {
        let root = temp("utf8-boundary");
        // Lines of two-byte Cyrillic characters with an ASCII first line so
        // the 16000-byte read limit falls inside a character.
        let mut content = String::from("a\n");
        content.push_str(&("я".repeat(100) + "\n").repeat(100));
        assert!(content.len() > MAX_FILE_BYTES * 2);
        assert!(!content.is_char_boundary(MAX_FILE_BYTES * 2));
        std::fs::write(root.join("cyr.txt"), &content).unwrap();
        let text =
            read_text(&root.join("cyr.txt")).expect("truncated UTF-8 must not drop the file");
        assert!(text.contains('я'), "{text}");
        assert!(text.is_char_boundary(text.len()));
        // A genuinely invalid file is still skipped.
        std::fs::write(root.join("bad.txt"), b"ok \xff\xfe bad").unwrap();
        assert!(read_text(&root.join("bad.txt")).is_none());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn command_timeout_drains_large_output_without_deadlock() {
        use crate::runtime::clock::ManualClock;

        let clock = ManualClock::new();
        let mut big = Command::new("sh");
        big.args(["-c", "yes x | head -c 200000"]);
        let out = run_command_with_clock(&clock, &mut big, Duration::from_secs(5));
        match out {
            GitOutput::Ok(raw) => assert_eq!(raw.len(), 200_000),
            _ => panic!("large output should be read without deadlocking"),
        }

        let mut slow = Command::new("sh");
        slow.args(["-c", "sleep 10"]);
        let out = run_command_with_clock(&clock, &mut slow, Duration::ZERO);
        assert!(matches!(out, GitOutput::Timeout));
    }

    #[test]
    fn command_timeout_kills_the_whole_process_group() {
        use crate::runtime::clock::{Clock, ManualClock};
        use crate::runtime::bash::wait_pid_gone;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Instant;

        /// Time stays at the start for the first reading (the deadline) and
        /// expires as soon as the command produces its first event.
        struct ExpireAfterFirstEvent {
            base: Instant,
            timeout: Duration,
            readings: AtomicUsize,
        }
        impl Clock for ExpireAfterFirstEvent {
            fn now(&self) -> Instant {
                let n = self.readings.fetch_add(1, Ordering::SeqCst);
                self.base + if n == 0 { Duration::ZERO } else { self.timeout }
            }
        }

        let root = temp("timeout-group");
        for (name, script) in [
            ("wait", "sleep 37 & echo $! > PIDFILE; echo ready; wait"),
            ("exit", "sleep 37 & echo $! > PIDFILE; echo ready; exit 0"),
        ] {
            let pidfile = root.join(format!("{name}.pid"));
            let script = script.replace("PIDFILE", &format!("{:?}", pidfile));
            let mut cmd = Command::new("sh");
            cmd.args(["-c", &script]);
            let clock = ExpireAfterFirstEvent {
                base: ManualClock::new().now(),
                timeout: Duration::from_millis(300),
                readings: AtomicUsize::new(0),
            };
            let out = run_command_with_clock(&clock, &mut cmd, Duration::from_millis(300));
            assert!(matches!(out, GitOutput::Timeout), "{name}: must time out");
            let pid: i32 = std::fs::read_to_string(&pidfile)
                .unwrap_or_else(|e| panic!("{name}: no pid file: {e}"))
                .trim()
                .parse()
                .unwrap();
            assert!(wait_pid_gone(pid as u32), "{name}: sleep process {pid} is still alive");
        }
        let _ = std::fs::remove_dir_all(root);
    }
}
