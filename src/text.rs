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

/// Truncates `s` to `limit` characters keeping the head and the tail.
/// Returns the new text and the number of dropped characters.
pub fn truncate_middle(s: &str, limit: usize) -> (String, usize) {
    let total = s.chars().count();
    if total <= limit || limit == 0 {
        return (s.to_string(), 0);
    }
    let head_len = limit * 3 / 5;
    let tail_len = limit - head_len;
    let head: String = s.chars().take(head_len).collect();
    let tail: String = s.chars().skip(total - tail_len).collect();
    let dropped = total - head_len - tail_len;
    (
        format!("{head}\n… [{dropped} chars cut] …\n{tail}"),
        dropped,
    )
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
        let (s, dropped) = truncate_middle("hello", 10);
        assert_eq!((s.as_str(), dropped), ("hello", 0));
    }

    #[test]
    fn truncates_keeping_both_ends() {
        let src: String = (0..1000)
            .map(|i| char::from(b'a' + (i % 26) as u8))
            .collect();
        let (s, dropped) = truncate_middle(&src, 100);
        assert!(s.len() > 100);
        assert!(s.starts_with("abcde"));
        assert!(s.ends_with(&src[src.len() - 4..]));
        assert_eq!(dropped, 900);
        assert!(s.contains("900 chars cut"));
    }

    #[test]
    fn truncation_respects_char_boundaries() {
        let src = "привет".repeat(100);
        let (s, _) = truncate_middle(&src, 25);
        assert!(s.contains("chars cut"));
    }
}
