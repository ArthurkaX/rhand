//! The scrolling feed: conversation items rendered to styled lines at a width.

use std::path::PathBuf;
use std::time::Instant;
use ratatui::style::Style;

use crate::events::ToolResult;
use crate::ui::line::{self, LogLine, Span};
use crate::ui::markdown;

pub enum Item {
    User(String),
    Assistant { text: String, done: bool },
    Thinking(String),
    Tool { n: u32, command: String, detach: bool, started: Instant, result: Option<ToolResult> },
    Detached { n: u32, job: u32, pid: u32, log: PathBuf },
    Prune { n: u32, report: String },
    Notice(String),
    Error(String),
    /// A command's answer (`/help`), rendered as Markdown.
    Local(String),
}

#[derive(Default)]
pub struct Feed {
    items: Vec<Item>,
    cache: Option<(usize, Vec<LogLine>)>,
}

impl Feed {
    pub fn push(&mut self, item: Item) {
        self.items.push(item);
        self.cache = None;
    }

    pub fn clear(&mut self) {
        self.items.clear();
        self.cache = None;
    }

    pub fn append_text(&mut self, text: &str) {
        if let Some(Item::Assistant { text: body, done: false }) = self.items.last_mut() {
            body.push_str(text);
        } else {
            self.items.push(Item::Assistant { text: text.to_string(), done: false });
        }
        self.cache = None;
    }

    pub fn end_text(&mut self) {
        if let Some(Item::Assistant { done, .. }) = self.items.last_mut() {
            *done = true;
        }
    }

    /// Attaches an outcome to its running tool; false when there was no such call.
    pub fn finish_tool(&mut self, n: u32, result: ToolResult) -> bool {
        for item in self.items.iter_mut().rev() {
            if let Item::Tool { n: id, result: slot, .. } = item
                && *id == n
                && slot.is_none()
            {
                *slot = Some(result);
                self.cache = None;
                return true;
            }
        }
        false
    }

    /// The lines for `width`, rebuilt when the feed or the width changed.
    pub fn lines(&mut self, width: usize) -> &[LogLine] {
        let running = self
            .items
            .iter()
            .any(|i| matches!(i, Item::Tool { result: None, .. }));
        let stale = running
            || match &self.cache {
                Some((cached, _)) => *cached != width,
                None => true,
            };
        if stale {
            self.rebuild(width);
        }
        self.cache.as_ref().map(|c| c.1.as_slice()).unwrap_or_default()
    }

    fn rebuild(&mut self, width: usize) {
        let width = width.max(16);
        let mut lines = Vec::new();
        for item in &self.items {
            let rendered = render(item, width);
            if rendered.is_empty() {
                continue;
            }
            if !lines.is_empty() {
                lines.push(LogLine::default());
            }
            lines.extend(rendered);
        }
        self.cache = Some((width, lines));
    }
}

fn render(item: &Item, width: usize) -> Vec<LogLine> {
    match item {
        Item::User(text) => line::wrap(
            &[Span::new(text.clone(), line::bold())],
            width,
            &[Span::new("› ", line::accent())],
            &[Span::new("  ", Style::default())],
        ),
        Item::Assistant { text, .. } | Item::Local(text) => markdown::render(text, width),
        Item::Thinking(text) => {
            let mut lines = line::wrap(
                &[Span::new(text.clone(), line::italic_dim())],
                width,
                &[Span::new("✻ ", line::dim())],
                &[Span::new("  ", Style::default())],
            );
            if lines.len() > 6 {
                lines.truncate(6);
                lines.push(LogLine::new("  …", line::dim()));
            }
            lines
        }
        Item::Tool { command, detach, started, result, .. } => {
            tool(*started, command, *detach, result.as_ref(), width)
        }
        Item::Detached { n, job, pid, log } => {
            let mut lines = Vec::new();
            let mut head = LogLine::default();
            head.push("╭ ", line::dim());
            head.push("$ ", line::accent_plain());
            head.push(format!("job {job}"), Style::default());
            head.push(format!("  detached from #{n}"), line::dim());
            lines.push(head);
            lines.push(LogLine::new(format!("│ pid {pid}"), line::dim()));
            lines.push(LogLine::new(format!("│ log {}", log.display()), line::dim()));
            lines
        }
        Item::Prune { n, report } => line::wrap(
            &[Span::new(report.clone(), line::dim())],
            width,
            &[
                Span::new("◇ ", line::accent_plain()),
                Span::new(format!("#{n} prune: "), line::dim()),
            ],
            &[Span::new("  ", Style::default())],
        ),
        Item::Notice(text) => wrap_prefixed("· ", line::dim(), text, line::dim(), width),
        Item::Error(text) => wrap_prefixed("✖ ", line::error(), text, line::error(), width),
    }
}

fn tool(started: Instant, command: &str, detach: bool, result: Option<&ToolResult>, width: usize) -> Vec<LogLine> {
    let (status, status_style) = match result {
        None => (format!("running {:.0}s", started.elapsed().as_secs_f64()), line::warn()),
        Some(r) => match (&r.error, r.cancelled, r.timed_out, r.exit) {
            (Some(_), _, _, _) => ("failed".to_string(), line::error()),
            (_, true, _, _) => ("stopped".to_string(), line::warn()),
            (_, _, true, _) => ("timeout".to_string(), line::error()),
            (_, _, _, Some(code)) => (
                format!("exit={code} · {:.1}s", r.elapsed.as_secs_f64()),
                if code == 0 { line::ok() } else { line::error() },
            ),
            _ => (format!("exit=? · {:.1}s", r.elapsed.as_secs_f64()), line::dim()),
        },
    };
    let prefix = "╭ ";
    let marker = "$ ";
    let room = width.saturating_sub(line::width(prefix) + line::width(marker) + status.len() + 2);
    let first = command.lines().next().unwrap_or("");
    let more = command.lines().nth(1).is_some();
    let mut shown = cut(&line::clean(first, 0), room.max(8));
    if more {
        shown.push_str(" …");
    }
    let mut head = LogLine::default();
    head.push(prefix, line::dim());
    head.push(marker, line::accent_plain());
    head.push(shown, Style::default());
    if detach {
        head.push(" · detached", line::dim());
    }
    let used = head.width() + status.len();
    if used < width {
        head.push(" ".repeat(width - used), Style::default());
    } else {
        head.push(" ", Style::default());
    }
    head.push(status, status_style);

    let mut lines = vec![head];
    let Some(r) = result else {
        return lines;
    };
    if let Some(error) = &r.error {
        for text in error.lines().take(3) {
            let text = line::clean(text, 0);
            lines.push(LogLine::new(
                format!("│ {}", cut(&text, width.saturating_sub(2))),
                line::error(),
            ));
        }
        return lines;
    }
    let body: Vec<&str> = r.output.lines().collect();
    if body.is_empty() {
        lines.push(LogLine::new("│ (no output)", line::dim()));
    } else {
        if body.len() > 3 {
            lines.push(LogLine::new(format!("│ … +{} lines", body.len() - 3), line::dim()));
        }
        for text in &body[body.len().saturating_sub(3)..] {
            let text = line::clean(text, 0);
            lines.push(LogLine::new(
                format!("│ {}", cut(&text, width.saturating_sub(2))),
                line::dim(),
            ));
        }
    }
    if let Some(path) = &r.full {
        lines.push(LogLine::new(format!("│ full: {}", path.display()), line::dim()));
    }
    if let Some(report) = &r.forget {
        lines.push(LogLine::new(
            format!("│ ⚑ {}", cut(&line::clean(report, 0), width.saturating_sub(4))),
            line::dim(),
        ));
    }
    lines
}

fn wrap_prefixed(marker: &str, marker_style: Style, text: &str, text_style: Style, width: usize) -> Vec<LogLine> {
    line::wrap(
        &[Span::new(text.to_string(), text_style)],
        width,
        &[Span::new(marker.to_string(), marker_style)],
        &[Span::new(" ".repeat(line::width(marker)), Style::default())],
    )
}

fn cut(text: &str, width: usize) -> String {
    let text = text.trim_end();
    if line::width(text) <= width {
        return text.to_string();
    }
    let mut out = String::new();
    let mut used = 0;
    for ch in text.chars() {
        let w = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
        if used + w > width.saturating_sub(1) {
            break;
        }
        used += w;
        out.push(ch);
    }
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn result(output: &str, exit: Option<i32>) -> ToolResult {
        ToolResult {
            n: 1,
            head: "#1 exit=0 1.2s".into(),
            exit,
            timed_out: false,
            cancelled: false,
            elapsed: Duration::from_millis(1200),
            output: output.into(),
            full: None,
            error: None,
            forget: None,
        }
    }

    fn plain(feed: &mut Feed, width: usize) -> Vec<String> {
        feed.lines(width).iter().map(LogLine::plain).collect()
    }

    #[test]
    fn renders_a_user_turn_with_a_gutter() {
        let mut feed = Feed::default();
        feed.push(Item::User("hello there".into()));
        assert_eq!(plain(&mut feed, 40), ["› hello there"]);
    }

    #[test]
    fn tool_lines_show_the_command_status_and_the_tail() {
        let mut feed = Feed::default();
        feed.push(Item::Tool { n: 1, command: "seq 1 10".into(), detach: false, started: Instant::now(), result: None });
        feed.finish_tool(1, result("1\n2\n3\n4\n5\n", Some(0)));
        let lines = plain(&mut feed, 60);
        assert!(lines[0].starts_with("╭ $ seq 1 10"), "{lines:?}");
        assert!(lines[0].trim_end().ends_with("exit=0 · 1.2s"), "{lines:?}");
        assert!(lines.iter().any(|l| l == "│ … +2 lines"), "{lines:?}");
        assert!(lines.iter().any(|l| l == "│ 5"), "{lines:?}");
    }

    #[test]
    fn tabs_in_tool_output_are_expanded() {
        let mut feed = Feed::default();
        feed.push(Item::Tool {
            n: 1,
            command: "find -printf '%s\\t%p'".into(),
            detach: false,
            started: Instant::now(),
            result: None,
        });
        feed.finish_tool(1, result("1422818\t/etc/passwd\n17\t/etc/shadow\n", Some(0)));
        let lines = plain(&mut feed, 60);
        assert!(lines.iter().any(|l| l == "│ 1422818 /etc/passwd"), "{lines:?}");
        assert!(lines.iter().any(|l| l == "│ 17      /etc/shadow"), "{lines:?}");
    }

    #[test]
    fn failed_tool_keeps_its_reason() {
        let mut feed = Feed::default();
        feed.push(Item::Tool { n: 1, command: "nope".into(), detach: false, started: Instant::now(), result: None });
        let mut r = result("", None);
        r.error = Some("failed to run: no pty".into());
        feed.finish_tool(1, r);
        let lines = plain(&mut feed, 60);
        assert!(lines[0].contains("failed"), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("failed to run: no pty")), "{lines:?}");
    }

    #[test]
    fn assistant_text_is_rendered_as_markdown() {
        let mut feed = Feed::default();
        feed.push(Item::Assistant { text: "# Done\n\n- one\n- two".into(), done: true });
        let lines = plain(&mut feed, 40);
        assert_eq!(lines[0], "Done");
        assert!(lines.iter().any(|l| l == "• one"), "{lines:?}");
    }

    #[test]
    fn streaming_appends_to_one_assistant_item() {
        let mut feed = Feed::default();
        feed.append_text("hel");
        feed.append_text("lo");
        feed.end_text();
        feed.append_text("! next");
        assert_eq!(plain(&mut feed, 40), ["hello", "", "! next"]);
    }

    #[test]
    fn items_are_separated_by_a_blank_line() {
        let mut feed = Feed::default();
        feed.push(Item::User("hi".into()));
        feed.push(Item::Notice("note".into()));
        assert_eq!(plain(&mut feed, 40), ["› hi", "", "· note"]);
    }
}
