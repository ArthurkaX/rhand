//! Styled lines of the feed: the one type the Markdown renderer and the feed
//! produce, plus the wrapper they share. Everything here is pure logic.

use ratatui::style::{Color, Modifier, Style};

use crate::ui::theme;
use unicode_width::UnicodeWidthChar;

#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    pub text: String,
    pub style: Style,
}

impl Span {
    pub fn new(text: impl Into<String>, style: Style) -> Self {
        Self {
            text: text.into(),
            style,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LogLine {
    pub spans: Vec<Span>,
    /// Thumbnail top-left cells on this line: (column, image ordinal in the feed).
    pub thumbs: Vec<(usize, usize)>,
}

impl LogLine {
    pub fn new(text: impl Into<String>, style: Style) -> Self {
        Self {
            spans: vec![Span::new(text, style)],
            thumbs: Vec::new(),
        }
    }

    pub fn from_spans(spans: Vec<Span>) -> Self {
        Self {
            spans,
            thumbs: Vec::new(),
        }
    }

    pub fn push(&mut self, text: impl Into<String>, style: Style) {
        let text = text.into();
        if !text.is_empty() {
            self.spans.push(Span::new(text, style));
        }
    }

    pub fn plain(&self) -> String {
        self.spans.iter().map(|s| s.text.as_str()).collect()
    }

    pub fn width(&self) -> usize {
        self.spans.iter().map(|s| width(&s.text)).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.iter().all(|s| s.text.is_empty())
    }

    /// The text between two display columns, for dragging a selection.
    pub fn slice(&self, start: usize, end: usize) -> String {
        let mut out = String::new();
        let mut col = 0;
        for span in &self.spans {
            for ch in span.text.chars() {
                let w = ch.width().unwrap_or(0);
                if w > 0 && col >= start && col < end {
                    out.push(ch);
                }
                col += w;
            }
        }
        out
    }
}

pub fn width(text: &str) -> usize {
    text.chars().map(|c| c.width().unwrap_or(0)).sum()
}

/// Width of one tab stop: tabs land on multiples of this column.
pub const TAB: usize = 8;

/// Tabs to the next tab stop and every other control character to a space, so
/// columns from tools such as `find -printf '%s\t%p'` stay aligned and
/// nothing disappears to glue words together. `start` is the display column
/// the text begins at.
/// `text` cut to `width` cells with a trailing `…` when something was lost.
pub fn cut(text: &str, budget: usize) -> String {
    if width(text) <= budget {
        return text.to_string();
    }
    let mut out = String::new();
    let mut used = 0;
    for ch in text.chars() {
        let w = ch.width().unwrap_or(0);
        if used + w > budget.saturating_sub(1) {
            break;
        }
        used += w;
        out.push(ch);
    }
    out.push('…');
    out
}

pub fn clean(text: &str, start: usize) -> String {
    let mut out = String::with_capacity(text.len());
    let mut col = start;
    for ch in text.chars() {
        match ch {
            '\n' => {
                out.push('\n');
                col = 0;
            }
            '\t' => {
                let pad = TAB - col % TAB;
                for _ in 0..pad {
                    out.push(' ');
                }
                col += pad;
            }
            c if c.is_control() => {
                out.push(' ');
                col += 1;
            }
            c => {
                out.push(c);
                col += c.width().unwrap_or(0);
            }
        }
    }
    out
}

pub fn accent() -> Style {
    Style::new()
        .fg(theme::current().accent)
        .add_modifier(Modifier::BOLD)
}

pub fn accent_plain() -> Style {
    Style::new().fg(theme::current().accent)
}

pub fn accent_color() -> Color {
    theme::current().accent
}

pub fn text() -> Style {
    Style::new().fg(theme::current().text)
}

pub fn bold() -> Style {
    Style::new()
        .fg(theme::current().text)
        .add_modifier(Modifier::BOLD)
}

pub fn dim() -> Style {
    Style::new().fg(theme::current().dim)
}

pub fn rule() -> Style {
    Style::new().fg(theme::current().rule)
}

pub fn error() -> Style {
    Style::new().fg(theme::current().err)
}

pub fn ok() -> Style {
    Style::new().fg(theme::current().ok)
}

pub fn warn() -> Style {
    Style::new().fg(theme::current().warn)
}

pub fn shell() -> Style {
    Style::new().fg(theme::current().shell)
}

pub fn string() -> Style {
    Style::new().fg(theme::current().str)
}

pub fn number() -> Style {
    Style::new().fg(theme::current().num)
}

pub fn italic_dim() -> Style {
    Style::new()
        .fg(theme::current().dim)
        .add_modifier(Modifier::ITALIC)
}

pub fn code() -> Style {
    Style::new().fg(theme::current().code)
}

/// The user's band: the background colour alone, text on top of it.
/// Blends two colours; `t` 0 is `from`, 1 is `to`.
pub fn blend(from: Color, to: Color, t: f64) -> Color {
    let (Color::Rgb(r1, g1, b1), Color::Rgb(r2, g2, b2)) = (from, to) else {
        return to;
    };
    let t = t.clamp(0.0, 1.0);
    let mix = |a: u8, b: u8| (f64::from(a) + (f64::from(b) - f64::from(a)) * t).round() as u8;
    Color::Rgb(mix(r1, r2), mix(g1, g2), mix(b1, b2))
}

/// A band of light running along `text`, for the activity line.
pub fn shimmer(text: &str, base: Style, phase: f64) -> Vec<Span> {
    let accent = theme::current().accent;
    let base_color = base.fg.unwrap_or_else(|| theme::current().text);
    text.chars()
        .enumerate()
        .map(|(i, ch)| {
            let wave = ((i as f64 * 0.35 - phase * 4.0).sin() * 0.5 + 0.5).powi(3);
            Span::new(
                ch.to_string(),
                Style::new().fg(blend(base_color, accent, wave * 0.8)),
            )
        })
        .collect()
}

pub fn band() -> Style {
    Style::new().bg(theme::current().band)
}

/// Wraps styled spans to `width` cells, putting `first` on the first line and
/// `rest` on every continuation line. Words longer than the available space are
/// broken; tabs become four spaces; explicit newlines force a break.
pub fn wrap(spans: &[Span], width: usize, first: &[Span], rest: &[Span]) -> Vec<LogLine> {
    let width = width.max(1);
    let first_w = spans_width(first);
    let rest_w = spans_width(rest);
    let avail = |rows: usize| {
        width
            .saturating_sub(if rows == 0 { first_w } else { rest_w })
            .max(1)
    };

    let mut tokens: Vec<Vec<(char, Style)>> = Vec::new();
    let mut word: Vec<(char, Style)> = Vec::new();
    for span in spans {
        for ch in clean(&span.text, 0).chars() {
            if ch.is_whitespace() {
                if !word.is_empty() {
                    tokens.push(std::mem::take(&mut word));
                }
                if ch == '\n' {
                    tokens.push(vec![('\n', span.style)]);
                }
            } else {
                word.push((ch, span.style));
            }
        }
    }
    if !word.is_empty() {
        tokens.push(word);
    }
    if tokens.is_empty() {
        return Vec::new();
    }

    let mut rows: Vec<Vec<(char, Style)>> = Vec::new();
    let mut cur: Vec<(char, Style)> = Vec::new();
    let mut cur_w = 0usize;
    for token in tokens {
        if token.len() == 1 && token[0].0 == '\n' {
            rows.push(std::mem::take(&mut cur));
            cur_w = 0;
            continue;
        }
        let token_w: usize = token.iter().map(|(c, _)| c.width().unwrap_or(0)).sum();
        if !cur.is_empty() && cur_w + 1 + token_w > avail(rows.len()) {
            rows.push(std::mem::take(&mut cur));
            cur_w = 0;
        }
        if token_w > avail(rows.len()) {
            for (ch, style) in token {
                let ch_w = ch.width().unwrap_or(0);
                if !cur.is_empty() && cur_w + ch_w > avail(rows.len()) {
                    rows.push(std::mem::take(&mut cur));
                    cur_w = 0;
                }
                cur.push((ch, style));
                cur_w += ch_w;
            }
        } else {
            if !cur.is_empty() {
                // The gap belongs to the text before it, not to the next word.
                let style = cur.last().map(|(_, style)| *style).unwrap_or(token[0].1);
                cur.push((' ', style));
                cur_w += 1;
            }
            cur_w += token_w;
            cur.extend(token);
        }
    }
    if !cur.is_empty() || rows.is_empty() {
        rows.push(cur);
    }

    let mut out = Vec::with_capacity(rows.len());
    for (i, row) in rows.into_iter().enumerate() {
        let mut line = LogLine::default();
        for span in if i == 0 { first } else { rest } {
            line.push(span.text.clone(), span.style);
        }
        let mut run = String::new();
        let mut style = None;
        for (ch, st) in row {
            if style.is_some_and(|s| s != st) {
                line.push(std::mem::take(&mut run), style.unwrap());
            }
            style = Some(st);
            run.push(ch);
        }
        if let Some(st) = style {
            line.push(run, st);
        }
        out.push(line);
    }
    out
}

fn spans_width(spans: &[Span]) -> usize {
    spans.iter().map(|s| width(&s.text)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(lines: &[LogLine]) -> Vec<String> {
        lines.iter().map(LogLine::plain).collect()
    }

    #[test]
    fn wraps_on_words_with_a_prefix() {
        let spans = [Span::new("hello world", Style::default())];
        let first = [Span::new("> ", Style::default())];
        let rest = [Span::new("  ", Style::default())];
        assert_eq!(
            plain(&wrap(&spans, 10, &first, &rest)),
            ["> hello", "  world"]
        );
    }

    #[test]
    fn breaks_long_words_and_keeps_newlines() {
        let spans = [Span::new("abcdefghij\nx", Style::default())];
        assert_eq!(
            plain(&wrap(&spans, 4, &[], &[])),
            ["abcd", "efgh", "ij", "x"]
        );
    }

    #[test]
    fn empty_text_has_no_lines() {
        assert!(wrap(&[], 20, &[], &[]).is_empty());
        assert!(wrap(&[Span::new("   ", Style::default())], 20, &[], &[]).is_empty());
    }

    #[test]
    fn slices_by_display_columns() {
        let line = LogLine::new("ab cd", Style::default());
        assert_eq!(line.slice(1, 4), "b c");
        assert_eq!(line.slice(0, 100), "ab cd");
        assert_eq!(line.width(), 5);
    }

    #[test]
    fn blends_and_shimmers() {
        assert_eq!(
            blend(Color::Rgb(0, 0, 0), Color::Rgb(255, 255, 255), 0.5),
            Color::Rgb(128, 128, 128)
        );
        let spans = shimmer("Running", Style::new(), 1.0);
        assert_eq!(spans.len(), 7);
        assert_eq!(
            spans.iter().map(|s| s.text.as_str()).collect::<String>(),
            "Running"
        );
    }

    #[test]
    fn cuts_to_a_cell_budget() {
        assert_eq!(cut("hello", 10), "hello");
        assert_eq!(cut("hello", 4), "hel…");
        assert_eq!(cut("hello", 0), "…");
    }

    #[test]
    fn expands_tabs_to_tab_stops() {
        assert_eq!(clean("a\tb", 0), "a       b");
        assert_eq!(clean("1422818\t/etc/passwd", 0), "1422818 /etc/passwd");
        assert_eq!(clean("abc\tdef", 2), "abc   def");
        assert_eq!(clean("a\nb\tc", 0), "a\nb       c");
    }

    #[test]
    fn control_characters_become_spaces() {
        assert_eq!(clean("a\u{7}b\r\u{1b}c", 0), "a b  c");
    }

    #[test]
    fn wrapping_never_keeps_control_characters() {
        let lines = wrap(&[Span::new("a\u{7}b\tc", Style::default())], 20, &[], &[]);
        assert_eq!(plain(&lines), ["a b c"]);
    }

    #[test]
    fn counts_wide_characters() {
        let line = LogLine::new("日本", Style::default());
        assert_eq!(line.width(), 4);
        assert_eq!(line.slice(2, 3), "本");
    }
}
