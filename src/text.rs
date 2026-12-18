//! Text helpers for tool output: ANSI/CR stripping and head+tail truncation.

/// Removes ANSI escape sequences, carriage returns and stray control characters.
pub fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\r' => {}
            '\t' | '\n' => out.push(c),
            '\u{1b}' => match chars.next() {
                // CSI: ESC [ params final
                Some('[') => {
                    for c in chars.by_ref() {
                        if ('\u{40}'..='\u{7e}').contains(&c) {
                            break;
                        }
                    }
                }
                // OSC: ESC ] ... BEL or ESC \
                Some(']') => {
                    while let Some(c) = chars.next() {
                        if c == '\u{7}' {
                            break;
                        }
                        if c == '\u{1b}' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                // Charset selection: ESC ( X, ESC ) X
                Some('(') | Some(')') => {
                    chars.next();
                }
                _ => {}
            },
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// Truncates `s` to `limit` characters keeping the head and the tail, with a
/// marker naming how many characters were dropped and where the full text lives.
/// Returns the new text and the number of dropped characters.
pub fn truncate_middle(s: &str, limit: usize, full_path: Option<&str>) -> (String, usize) {
    let chars: Vec<char> = s.chars().collect();
    let total = chars.len();
    if total <= limit || limit == 0 {
        return (s.to_string(), 0);
    }
    let head_len = limit / 2;
    let tail_len = limit - head_len;
    let dropped = total - head_len - tail_len;
    let where_part = full_path
        .map(|path| format!("; full output: {path}"))
        .unwrap_or_default();
    let mut out: String = chars[..head_len].iter().collect();
    out.push_str(&format!("\n…[{dropped} chars truncated{where_part}]…\n"));
    out.extend(chars[total - tail_len..].iter());
    (out, dropped)
}

/// Reads a truncation marker line: `…[N chars truncated; full output: PATH]…`.
pub fn parse_truncation_marker(line: &str) -> Option<(usize, Option<String>)> {
    let rest = line.strip_prefix("…[")?.strip_suffix("]…")?;
    let (count, rest) = rest.split_once(" chars truncated")?;
    let dropped = count.parse().ok()?;
    if rest.is_empty() {
        return Some((dropped, None));
    }
    let path = rest.strip_prefix("; full output: ")?.to_string();
    Some((dropped, Some(path)))
}

/// Removes truncation marker lines from displayed output, keeping real lines.
pub fn without_truncation_marker(text: &str) -> String {
    let lines: Vec<&str> = text
        .lines()
        .filter(|line| parse_truncation_marker(line).is_none())
        .collect();
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_sgr_and_cr() {
        assert_eq!(
            strip_ansi("\x1b[31mred\x1b[0m\r\nplain\r\n"),
            "red\nplain\n"
        );
    }

    #[test]
    fn strips_osc_title() {
        assert_eq!(strip_ansi("\x1b]0;title\x07text"), "text");
    }

    #[test]
    fn keeps_tabs_and_utf8() {
        assert_eq!(strip_ansi("a\tb\nпривет"), "a\tb\nпривет");
    }

    #[test]
    fn no_truncation_when_short() {
        let (s, dropped) = truncate_middle("hello", 10, Some("/tmp/full"));
        assert_eq!((s.as_str(), dropped), ("hello", 0));
    }

    #[test]
    fn truncates_keeping_both_ends_like_freehand() {
        let src: String = (0..1000)
            .map(|i| char::from(b'a' + (i % 26) as u8))
            .collect();
        let (s, dropped) = truncate_middle(&src, 100, Some("/tmp/full.txt"));
        assert_eq!(dropped, 900);
        assert!(s.starts_with(&src[..50]));
        assert!(s.ends_with(&src[950..]));
        assert!(s.contains("\n…[900 chars truncated; full output: /tmp/full.txt]…\n"));
        let (text, path) = parse_truncation_marker_line(&s);
        assert_eq!(text, 900);
        assert_eq!(path.as_deref(), Some("/tmp/full.txt"));
    }

    fn parse_truncation_marker_line(text: &str) -> (usize, Option<String>) {
        text.lines()
            .find_map(parse_truncation_marker)
            .expect("a marker line")
    }

    #[test]
    fn truncation_respects_char_boundaries() {
        let src = "привет".repeat(100);
        let (s, dropped) = truncate_middle(&src, 25, None);
        assert_eq!(dropped, 575);
        assert!(s.contains("…[575 chars truncated]…"));
    }

    #[test]
    fn removes_truncation_marker_for_display() {
        let text = "head\n…[12 chars truncated; full output: /tmp/x]…\ntail";
        assert_eq!(without_truncation_marker(text), "head\ntail");
    }
}
