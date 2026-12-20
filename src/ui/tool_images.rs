//! Local image paths referenced by a bash call. Only the command text and an
//! explicit `image` argument are parsed; command output is never scanned and
//! nothing is executed or expanded.

use std::path::{Path, PathBuf};

/// Candidate local image paths for one successful bash call: the explicit
/// `image` argument first, then paths produced or opened by grim, tesseract
/// and Python's `PIL.Image.open`. Relative paths are resolved against the
/// call's working directory (following literal `cd DIR` segments).
pub(super) fn image_paths(command: &str, explicit: Option<&str>, cwd: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(raw) = explicit
        && let Some(path) = resolve_path(raw, cwd)
    {
        push_unique(&mut out, path);
    }
    let mut local_cwd = cwd.to_path_buf();
    let mut python_cwd: Option<PathBuf> = None;
    for words in shell_segments(command) {
        let Some(name) = command_name(&words) else {
            continue;
        };
        let args = &words[args_start(&words) + 1..];
        match name.as_str() {
            "cd" => {
                if let Some(dir) = args.first()
                    && !dir.starts_with('-')
                    && let Some(path) = resolve_path(dir, &local_cwd)
                {
                    local_cwd = path;
                }
            }
            "grim" => {
                if let Some(raw) = grim_output(args)
                    && let Some(path) = resolve_path(raw, &local_cwd)
                {
                    push_unique(&mut out, path);
                }
            }
            "tesseract" => {
                if let Some(raw) = tesseract_input(args)
                    && let Some(path) = resolve_path(raw, &local_cwd)
                {
                    push_unique(&mut out, path);
                }
            }
            name if name.starts_with("python") => {
                python_cwd.get_or_insert_with(|| local_cwd.clone());
            }
            _ => {}
        }
    }
    if let Some(cwd) = python_cwd {
        for raw in pil_image_paths(command) {
            if let Some(path) = resolve_path(&raw, &cwd) {
                push_unique(&mut out, path);
            }
        }
    }
    out
}

fn push_unique(out: &mut Vec<PathBuf>, path: PathBuf) {
    if !out.contains(&path) {
        out.push(path);
    }
}

fn args_start(words: &[String]) -> usize {
    for (i, word) in words.iter().enumerate() {
        if !is_assignment(word) {
            return i;
        }
    }
    words.len()
}

fn command_name(words: &[String]) -> Option<String> {
    let start = args_start(words);
    let word = words.get(start)?;
    let base = Path::new(word).file_name()?.to_str()?;
    Some(base.to_string())
}

fn is_assignment(word: &str) -> bool {
    let Some((name, _)) = word.split_once('=') else {
        return false;
    };
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn resolve_path(raw: &str, cwd: &Path) -> Option<PathBuf> {
    let raw = raw.trim();
    if raw.is_empty()
        || raw == "-"
        || raw.contains('\0')
        || raw.contains('\n')
        || raw.contains('\r')
        || raw.contains("://")
        || raw
            .chars()
            .any(|c| c.is_control() || matches!(c, '$' | '`' | '*' | '?' | '[' | ']' | '{' | '}'))
    {
        return None;
    }
    let path = if let Some(rest) = raw.strip_prefix("~/") {
        let home = std::env::var_os("HOME")?;
        PathBuf::from(home).join(rest)
    } else if raw.starts_with('~') {
        return None;
    } else {
        PathBuf::from(raw)
    };
    if path.is_absolute() {
        Some(path)
    } else {
        Some(cwd.join(path))
    }
}

/// Splits a shell command into simple commands without evaluating it.
fn shell_segments(command: &str) -> Vec<Vec<String>> {
    let mut segments = Vec::new();
    let mut words = Vec::new();
    let mut word = String::new();
    let mut in_word = false;
    let mut skip_target = false;
    let mut chars = command.chars().peekable();
    let flush_word = |words: &mut Vec<String>, word: &mut String, in_word: &mut bool| {
        if *in_word {
            words.push(std::mem::take(word));
            *in_word = false;
        }
    };
    let end_segment = |segments: &mut Vec<Vec<String>>,
                       words: &mut Vec<String>,
                       word: &mut String,
                       in_word: &mut bool| {
        flush_word(words, word, in_word);
        if !words.is_empty() {
            segments.push(std::mem::take(words));
        }
    };
    while let Some(c) = chars.next() {
        if skip_target {
            if c.is_whitespace() {
                skip_target = false;
                if c == '\n' {
                    end_segment(&mut segments, &mut words, &mut word, &mut in_word);
                }
            } else if c == '\'' || c == '"' {
                let quote = c;
                while let Some(next) = chars.next() {
                    if next == '\\' && quote == '"' {
                        chars.next();
                    } else if next == quote {
                        break;
                    }
                }
                skip_target = false;
            } else if matches!(c, ';' | '|' | '&') {
                skip_target = false;
                end_segment(&mut segments, &mut words, &mut word, &mut in_word);
                if chars.peek() == Some(&c) && c != ';' {
                    chars.next();
                }
            } else {
                while let Some(&next) = chars.peek() {
                    if next.is_whitespace() || matches!(next, ';' | '|' | '&' | '<' | '>') {
                        break;
                    }
                    chars.next();
                }
                skip_target = false;
            }
            continue;
        }
        match c {
            '\'' | '"' => {
                let quote = c;
                in_word = true;
                while let Some(next) = chars.next() {
                    if next == quote {
                        break;
                    }
                    if next == '\\' && quote == '"' {
                        if let Some(&escaped) = chars.peek() {
                            if matches!(escaped, '"' | '\\' | '$' | '`' | '\n') {
                                chars.next();
                                if escaped != '\n' {
                                    word.push(escaped);
                                }
                                continue;
                            }
                        }
                    }
                    word.push(next);
                }
            }
            '\\' => {
                if let Some(next) = chars.next() {
                    if next != '\n' {
                        word.push(next);
                        in_word = true;
                    }
                }
            }
            '#' if !in_word => {
                for next in chars.by_ref() {
                    if next == '\n' {
                        end_segment(&mut segments, &mut words, &mut word, &mut in_word);
                        break;
                    }
                }
            }
            ' ' | '\t' | '\r' => flush_word(&mut words, &mut word, &mut in_word),
            '\n' | ';' => end_segment(&mut segments, &mut words, &mut word, &mut in_word),
            '&' | '|' => {
                end_segment(&mut segments, &mut words, &mut word, &mut in_word);
                if chars.peek() == Some(&c) && c == '&' {
                    chars.next();
                }
            }
            '<' | '>' => {
                if in_word && word.chars().all(|ch| ch.is_ascii_digit()) {
                    word.clear();
                    in_word = false;
                } else {
                    flush_word(&mut words, &mut word, &mut in_word);
                }
                while matches!(chars.peek(), Some('<' | '>')) {
                    chars.next();
                }
                skip_target = true;
            }
            other => {
                word.push(other);
                in_word = true;
            }
        }
    }
    end_segment(&mut segments, &mut words, &mut word, &mut in_word);
    segments
}

fn grim_output(args: &[String]) -> Option<&str> {
    let mut file = None;
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--" {
            if let Some(next) = args.get(i + 1)
                && next != "-"
            {
                file = Some(next.as_str());
            }
            break;
        }
        if arg == "-" {
            i += 1;
            continue;
        }
        if let Some(long) = arg.strip_prefix("--") {
            let name = long.split('=').next().unwrap_or(long);
            if !long.contains('=')
                && matches!(
                    name,
                    "scale" | "geometry" | "type" | "quality" | "level" | "output" | "toplevel"
                )
            {
                i += 1;
            }
            i += 1;
            continue;
        }
        if let Some(short) = arg.strip_prefix('-') {
            if matches!(short, "s" | "g" | "t" | "q" | "l" | "o" | "T") {
                i += 1;
            }
            i += 1;
            continue;
        }
        file = Some(arg.as_str());
        i += 1;
    }
    file
}

fn tesseract_input(args: &[String]) -> Option<&str> {
    let first = args.first()?;
    if first.starts_with('-') || first == "-" {
        return None;
    }
    Some(first.as_str())
}

fn pil_image_paths(command: &str) -> Vec<String> {
    const NEEDLE: &str = "Image.open";
    let mut out = Vec::new();
    let mut rest = command;
    while let Some(at) = rest.find(NEEDLE) {
        let after = &rest[at + NEEDLE.len()..];
        if let Some(paren) = after.find('(')
            && after[..paren].trim().is_empty()
        {
            let inside = after[paren + 1..].trim_start();
            let mut chars = inside.chars();
            if let Some(quote) = chars.next()
                && (quote == '\'' || quote == '"')
            {
                let body = &inside[quote.len_utf8()..];
                if let Some(end) = body.find(quote) {
                    let raw = &body[..end];
                    if !raw.is_empty() && !raw.contains('\\') && !out.iter().any(|p| p == raw) {
                        out.push(raw.to_string());
                    }
                }
            }
        }
        rest = after;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_real_grim_and_tesseract_commands() {
        let cwd = Path::new("/work");
        let capture = "set -e\nniri msg action focus-workspace 1\nsleep 0.8\ngrim -o HDMI-A-3 /tmp/zen_shot.png\nniri msg action focus-workspace 2\nsleep 0.4\nniri msg -j focused-window | python3 -c \"import sys,json; print('focused:', json.load(sys.stdin)['title'])\"\npython3 -c \"from PIL import Image; im=Image.open('/tmp/zen_shot.png'); print(im.size)\"";
        assert_eq!(
            image_paths(capture, None, cwd),
            [PathBuf::from("/tmp/zen_shot.png")]
        );
        let ocr = "tesseract --list-langs 2>&1; echo ---; tesseract /tmp/zen_shot.png stdout -l rus+eng --psm 3 2>/dev/null | head -80";
        assert_eq!(
            image_paths(ocr, None, cwd),
            [PathBuf::from("/tmp/zen_shot.png")]
        );
    }

    #[test]
    fn explicit_image_comes_first_and_is_deduplicated() {
        let paths = image_paths("grim /tmp/a.png", Some("/tmp/a.png"), Path::new("/work"));
        assert_eq!(paths, [PathBuf::from("/tmp/a.png")]);
    }

    #[test]
    fn literal_cd_changes_the_relative_base_for_following_commands() {
        let command = "cd /tmp && python3 - <<'EOF'\nfrom PIL import Image\nim=Image.open('zen_shot.png')\nEOF\necho done; tesseract zen_left.png stdout";
        let paths = image_paths(command, None, Path::new("/work"));
        assert_eq!(
            paths,
            [
                PathBuf::from("/tmp/zen_left.png"),
                PathBuf::from("/tmp/zen_shot.png")
            ]
        );
    }

    #[test]
    fn ignores_output_text_globs_variables_and_remote_urls() {
        let cwd = Path::new("/work");
        assert!(image_paths("echo /tmp/a.png", None, cwd).is_empty());
        assert!(image_paths("cat /tmp/a.png", None, cwd).is_empty());
        assert!(image_paths("grim /tmp/$SHOT.png", None, cwd).is_empty());
        assert!(image_paths("grim '/tmp/*.png'", None, cwd).is_empty());
        assert!(image_paths("grim https://example.com/a.png", None, cwd).is_empty());
        assert!(image_paths("true", Some("https://example.com/a.png"), cwd).is_empty());
    }

    #[test]
    fn ignores_grim_stdout_and_handles_options_with_values() {
        let cwd = Path::new("/work");
        assert!(image_paths("grim -o HDMI-A-3 -", None, cwd).is_empty());
        assert_eq!(
            image_paths("grim -g 10,20 30x40 -o HDMI-A-3 -t png rel.png", None, cwd),
            [PathBuf::from("/work/rel.png")]
        );
    }
}
