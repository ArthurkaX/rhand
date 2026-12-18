//! Small formatting and parsing helpers shared by the TUI and its commands.

use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

use crate::events::ToolResult;

/// A span of time the way freehand writes it: `5s`, `1m 02s`, `1h 02m`.
///
/// Whole seconds only; minutes and seconds are zero-padded once a larger unit
/// leads the string.
pub(super) fn duration(d: Duration) -> String {
    let s = d.as_secs();
    if s < 60 {
        format!("{s}s")
    } else if s < 3600 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{}h {:02}m", s / 3600, (s % 3600) / 60)
    }
}

pub(super) fn tokens_text(n: u64) -> String {
    if n < 1000 {
        n.to_string()
    } else if n < 1_000_000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    }
}

/// The nearest candidate to `word`, within two edits.
pub(super) fn closest<'a>(word: &str, candidates: &[&'a str]) -> Option<&'a str> {
    let mut best: Option<(usize, &'a str)> = None;
    for candidate in candidates {
        let distance = edit_distance(word, candidate);
        if distance <= 2 && best.is_none_or(|(best, _)| distance < best) {
            best = Some((distance, candidate));
        }
    }
    best.map(|(_, candidate)| candidate)
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut previous: Vec<usize> = (0..=b.len()).collect();
    let mut current = vec![0; b.len() + 1];
    for i in 1..=a.len() {
        current[0] = i;
        for j in 1..=b.len() {
            let change = previous[j - 1] + usize::from(a[i - 1] != b[j - 1]);
            current[j] = change.min(previous[j] + 1).min(current[j - 1] + 1);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[b.len()]
}

/// A path with the home directory written as `~`.
pub(super) fn short_path(path: &std::path::Path) -> String {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    if let Some(home) = home
        && let Ok(rest) = path.strip_prefix(&home)
    {
        if rest.as_os_str().is_empty() {
            return "~".to_string();
        }
        return format!("~/{}", rest.display());
    }
    path.display().to_string()
}

/// Cells in the footer's context bar, 0 when the terminal is too narrow.
pub(super) fn bar_width(columns: usize) -> usize {
    if columns < 72 {
        0
    } else if columns < 90 {
        12
    } else if columns < 100 {
        16
    } else if columns < 140 {
        24
    } else {
        32
    }
}

/// Rebuilds what the feed needs from a stored tool result: its header, exit,
/// output and the markers the agent appends (full output, timeout, prune).
pub(super) fn tool_result(content: &str, n: u32, is_error: bool) -> ToolResult {
    let mut lines: Vec<&str> = content.lines().map(str::trim_end).collect();
    let head = lines.first().copied().unwrap_or("").to_string();
    if !head.starts_with('#') {
        return ToolResult {
            n,
            head: head.clone(),
            exit: None,
            timed_out: false,
            cancelled: false,
            elapsed: Duration::ZERO,
            output: String::new(),
            full: None,
            error: Some(head),
            forget: None,
        };
    }
    let mut full = None;
    let mut cancelled = false;
    let mut timed_out = false;
    let mut forget = None;
    while let Some(last) = lines.last().copied() {
        if let Some(path) = last.strip_prefix("full output: ") {
            full = Some(PathBuf::from(path.trim()));
            lines.pop();
        } else if last.starts_with("[killed by timeout after") {
            timed_out = true;
            lines.pop();
        } else if last == "[killed by the user]" {
            cancelled = true;
            lines.pop();
        } else if last.starts_with("forgot ")
            || last.starts_with("nothing forgotten")
            || last.starts_with("note: ")
        {
            forget = Some(last.to_string());
            lines.pop();
        } else {
            break;
        }
    }
    let output = if lines.len() > 1 {
        lines[1..].join("\n")
    } else {
        String::new()
    };
    let rest = head.strip_prefix(&format!("#{n} ")).unwrap_or(&head);
    let error = (is_error
        || rest.contains("failed to run")
        || rest.contains("invalid bash input")
        || rest.contains("command is empty")
        || rest.contains("detach failed"))
    .then(|| rest.to_string());
    let (exit, timeout_word) = match rest.strip_prefix("exit=") {
        Some(code) => (
            code.split_whitespace()
                .next()
                .and_then(|c| c.parse::<i32>().ok()),
            false,
        ),
        None => (None, rest.starts_with("timeout")),
    };
    let elapsed = head
        .rsplit(' ')
        .next()
        .and_then(|t| t.strip_suffix('s'))
        .and_then(|s| s.parse::<f64>().ok())
        .map(Duration::from_secs_f64)
        .unwrap_or_default();
    ToolResult {
        n,
        head,
        exit,
        timed_out: timed_out || timeout_word,
        cancelled,
        elapsed,
        output,
        full,
        error,
        forget,
    }
}

pub(super) fn send_to_clipboard(text: &str) {
    if let Some(sequence) = crate::clipboard::copy(text) {
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(sequence.as_bytes());
        let _ = out.flush();
    }
}

/// `low, medium, high, xhigh or max`.
pub(super) fn levels_text(levels: &[&str]) -> String {
    match levels {
        [] => String::new(),
        [one] => (*one).to_string(),
        [rest @ .., last] => format!("{} or {last}", rest.join(", ")),
    }
}

/// A checkpoint label with `…` when it was cut at the full width.
pub(super) fn label_text(label: &str) -> String {
    if label.chars().count() >= 80 && !label.ends_with('…') {
        format!("{label}…")
    } else {
        label.to_string()
    }
}

/// The note the model gets after `/undo`.
pub(super) fn undo_note(label: &str, files: &[String]) -> String {
    let shown: Vec<&str> = files.iter().take(20).map(String::as_str).collect();
    let mut list = shown.join(", ");
    if files.len() > 20 {
        list.push_str(&format!(" and {} more", files.len() - 20));
    }
    format!(
        "[harness] the user undid the file changes made since their message “{label}”; these files are back to their earlier state: {list}."
    )
}

/// Fenced code blocks of a Markdown reply, as `(language, code)`.
pub(super) fn code_blocks(text: &str) -> Vec<(String, String)> {
    let lines: Vec<&str> = text.lines().collect();
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim_start();
        let indent = lines[i].len() - trimmed.len();
        let fence_char = trimmed.chars().next().unwrap_or('\0');
        let fence_len = trimmed.chars().take_while(|&c| c == fence_char).count();
        if indent > 3 || !matches!(fence_char, '`' | '~') || fence_len < 3 {
            i += 1;
            continue;
        }
        let lang = trimmed[fence_len..].trim().to_string();
        let mut body = Vec::new();
        let mut j = i + 1;
        let mut closed = false;
        while j < lines.len() {
            let close = lines[j].trim_start();
            let close_indent = lines[j].len() - close.len();
            let close_len = close.chars().take_while(|&c| c == fence_char).count();
            if close_indent <= 3 && close_len >= fence_len && close[close_len..].trim().is_empty() {
                closed = true;
                break;
            }
            body.push(lines[j]);
            j += 1;
        }
        if closed {
            blocks.push((lang, body.join("\n")));
            i = j + 1;
        } else {
            i += 1;
        }
    }
    blocks
}

#[cfg(test)]
mod tests {
    use super::{duration, short_path};
    use std::path::Path;
    use std::time::Duration;

    #[test]
    fn writes_durations_like_freehand() {
        assert_eq!(duration(Duration::from_secs(5)), "5s");
        assert_eq!(duration(Duration::from_secs(62)), "1m 02s");
        assert_eq!(duration(Duration::from_secs(3720)), "1h 02m");
    }

    #[test]
    fn suggests_the_nearest_command() {
        let commands = ["/help", "/resume", "/rename", "/new"];
        assert_eq!(closest("/hepl", &commands), Some("/help"));
        assert_eq!(closest("/resum", &commands), Some("/resume"));
        assert_eq!(closest("/zzz", &commands), None);
    }

    #[test]
    fn shortens_the_home_directory() {
        let home = std::env::var("HOME").expect("HOME");
        let path = Path::new(&home).join("Projects/rh");
        assert_eq!(short_path(&path), "~/Projects/rh");
        assert_eq!(short_path(Path::new(&home)), "~");
        assert_eq!(short_path(Path::new("/tmp/x")), "/tmp/x");
    }

    use super::*;

    #[test]
    fn parses_stored_tool_results() {
        let result = tool_result(
            "#2 exit=1 0.5s\nboom\nfull output: /tmp/x\n[killed by the user]\nforgot #1",
            2,
            false,
        );
        assert_eq!(result.exit, Some(1));
        assert_eq!(result.elapsed, Duration::from_millis(500));
        assert_eq!(result.output, "boom");
        assert_eq!(result.full, Some(PathBuf::from("/tmp/x")));
        assert!(result.cancelled);
        assert_eq!(result.forget.as_deref(), Some("forgot #1"));
        assert!(result.error.is_none());

        let timed = tool_result(
            "#3 timeout 5.0s\nslow\n[killed by timeout after 5s]",
            3,
            false,
        );
        assert!(timed.timed_out);
        assert_eq!(timed.exit, None);

        let bad = tool_result("#4 failed to run: no pty", 4, true);
        assert_eq!(bad.error.as_deref(), Some("failed to run: no pty"));

        let stopped = tool_result(
            "interrupted by the user (Ctrl-C); the output was discarded",
            5,
            true,
        );
        assert!(stopped.error.is_some());
        assert!(stopped.output.is_empty());
    }

    #[test]
    fn code_blocks_are_extracted_with_their_language() {
        let text = "before\n```rust\nfn main() {}\n```\n~~~

echo hi
~~~\nafter";
        assert_eq!(
            code_blocks(text),
            vec![
                ("rust".to_string(), "fn main() {}".to_string()),
                (String::new(), "\necho hi".to_string()),
            ]
        );
        assert!(code_blocks("no code here").is_empty());
    }

    #[test]
    fn undo_messages_name_the_files_and_the_label() {
        let label = "x".repeat(80);
        assert_eq!(label_text(&label), format!("{label}…"));
        assert_eq!(label_text("short"), "short");
        let note = undo_note("fix it", &["a.txt".into(), "b.txt".into()]);
        assert!(
            note.contains("fix it") && note.contains("a.txt, b.txt"),
            "{note}"
        );
    }
}
