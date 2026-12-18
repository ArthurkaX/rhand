use ratatui::style::{Modifier, Style};
use ratatui::text::{Line as TextLine, Span as TextSpan};
use unicode_width::UnicodeWidthChar;

use crate::ui::line::LogLine;
use crate::ui::theme;

pub(super) fn to_text_line(
    line: &LogLine,
    selection: Option<((usize, usize), (usize, usize))>,
    index: usize,
    matches: &[(usize, usize)],
    query_len: usize,
    current: Option<(usize, usize)>,
    focused: bool,
) -> TextLine<'static> {
    let mut spans = Vec::new();
    let mut run = String::new();
    let mut run_style = Style::default();
    let mut run_selected = false;
    let mut run_hit = 0u8;
    let mut col = 0usize;
    let mut chars = 0usize;
    let style_of = |style: Style, selected: bool, hit: u8| {
        let mut out = style;
        match hit {
            2 => {
                out = out
                    .fg(theme::current().band)
                    .bg(theme::current().accent)
                    .add_modifier(Modifier::BOLD);
            }
            1 => {
                out = out
                    .fg(theme::current().warn)
                    .bg(theme::current().band)
                    .add_modifier(Modifier::UNDERLINED);
            }
            _ => {}
        }
        if selected || focused {
            out = out.add_modifier(Modifier::REVERSED);
        }
        out
    };
    for span in &line.spans {
        for ch in span.text.chars() {
            let w = ch.width().unwrap_or(0);
            let selected = selection.is_some_and(|range| selected_cell(index, col, w, range));
            let hit = if query_len > 0
                && matches
                    .iter()
                    .any(|(line, at)| *line == index && chars >= *at && chars < *at + query_len)
            {
                if current
                    == Some((
                        index,
                        matches
                            .iter()
                            .find(|(line, at)| {
                                *line == index && chars >= *at && chars < *at + query_len
                            })
                            .map(|(_, at)| *at)
                            .unwrap_or(0),
                    ))
                {
                    2
                } else {
                    1
                }
            } else {
                0
            };
            if !run.is_empty()
                && (selected != run_selected || hit != run_hit || span.style != run_style)
            {
                spans.push(TextSpan::styled(
                    std::mem::take(&mut run),
                    style_of(run_style, run_selected, run_hit),
                ));
            }
            run_selected = selected;
            run_hit = hit;
            run_style = span.style;
            run.push(ch);
            col += w;
            chars += 1;
        }
    }
    if !run.is_empty() {
        spans.push(TextSpan::styled(
            run,
            style_of(run_style, run_selected, run_hit),
        ));
    }
    TextLine::from(spans)
}

pub(super) fn find_matches(lines: &[LogLine], query: &str) -> Vec<(usize, usize)> {
    let query = query.to_lowercase();
    if query.is_empty() {
        return Vec::new();
    }
    let mut found = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let lower = line.plain().to_lowercase();
        let mut from = 0;
        while let Some(at) = lower[from..].find(&query) {
            let byte = from + at;
            found.push((index, lower[..byte].chars().count()));
            from = byte + query.len().max(1);
            if from >= lower.len() {
                break;
            }
        }
    }
    found
}
/// Drops the thread and prompt marks from a copied line, so a drag takes
/// the text and not the interface.
pub(super) fn strip_marks(text: &str) -> String {
    const MARKS: [&str; 9] = [
        " ╰─ ",
        " ├─ ",
        " │      ",
        " │    ",
        " │  ",
        " │",
        " › ",
        " ! ",
        " ⌕ ",
    ];
    let mut out = text;
    for mark in MARKS {
        if let Some(rest) = out.strip_prefix(mark) {
            out = rest;
            break;
        }
    }
    out.trim_end().to_string()
}

pub(super) fn selected_cell(
    index: usize,
    col: usize,
    width: usize,
    range: ((usize, usize), (usize, usize)),
) -> bool {
    let ((first, start), (last, end)) = range;
    if index < first || index > last {
        return false;
    }
    if first == last {
        return col < end && col + width > start;
    }
    if index == first {
        return col + width > start;
    }
    if index == last {
        return col < end;
    }
    true
}
