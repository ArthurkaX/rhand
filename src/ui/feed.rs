//! The scrolling feed: a turn is a thread (`├─` branches, `╰─` receipt), your
//! message a band, tool calls a summary. Rendering only; the TUI owns keys.

use std::path::PathBuf;
use std::time::Duration;

use ratatui::style::Style;

use crate::events::ToolResult;
use crate::ui::format::duration;
use crate::ui::help;
use crate::ui::line::{self, LogLine, Span};
use crate::ui::markdown;
use crate::ui::theme;

const FAILED_SHOWN: usize = 3;
const FAILED_LINES: usize = 8;
const TAIL_LINES: usize = 3;
const EXPANDED_LINES: usize = 500;
const USER_LINES: usize = 12;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditCall {
    pub old: String,
    pub new: String,
}

pub struct Call {
    pub n: u32,
    pub command: String,
    pub description: Option<String>,
    pub detach: bool,
    /// Set for an `edit` call; `command` then holds the path.
    pub edit: Option<EditCall>,
    pub result: Option<ToolResult>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NoticeKind {
    Note,
    Warn,
    Ok,
}

pub enum Receipt {
    Success,
    /// A replayed turn: its time was not recorded.
    Done,
    Interrupted,
    Error(String),
}

pub enum Item {
    /// What you sent: a band across the screen.
    User(String),
    /// Harness notes that started a turn, shown as a distinct band.
    Harness(String),
    /// A slash command as it was typed, outside any turn.
    Command(String),
    Assistant {
        text: String,
        done: bool,
    },
    /// A reasoning step: its `◇` title and, in full mode, the body.
    Thinking {
        title: String,
        body: Option<String>,
    },
    ToolRun(Vec<Call>),
    Detached {
        n: u32,
        job: u32,
        pid: u32,
        log: PathBuf,
    },
    Prune {
        n: u32,
        report: String,
    },
    Notice {
        text: String,
        kind: NoticeKind,
    },
    /// The turn's last branch: how it ended.
    Receipt {
        receipt: Receipt,
        elapsed: Duration,
    },
    /// Your own `!` command: run here, not by the model.
    Shell {
        command: String,
        output: String,
        exit: Option<i32>,
    },
    /// `/diff`: the file list and the unified diff since a checkpoint.
    Diff {
        since: String,
        text: String,
    },
    /// `/status`: a two-column grid of labels and values.
    Info(Vec<(String, String)>),
    /// `/help`: commands by group, then the keys.
    Help,
    /// The welcome at the top of a fresh screen.
    Banner {
        name: String,
        meta: String,
        cwd: String,
    },
}

#[derive(Default)]
pub struct Feed {
    items: Vec<Item>,
    cache: Option<(usize, Vec<LogLine>)>,
    /// Ctrl-O: every command and its whole output.
    expanded: bool,
    /// The line each of your messages starts on, for Alt-↑/↓.
    marks: Vec<usize>,
    /// Each of your messages as the half-open line range of its band.
    bands: Vec<(usize, usize)>,
}

impl Feed {
    pub fn push(&mut self, item: Item) {
        self.items.push(item);
        self.cache = None;
    }

    pub fn clear(&mut self) {
        self.items.clear();
        self.cache = None;
        self.marks.clear();
        self.bands.clear();
    }

    pub fn user_marks(&self) -> &[usize] {
        &self.marks
    }

    /// The band lines of the `index`th message of yours, oldest first.
    pub fn user_band_at(&self, index: usize) -> Option<(usize, usize)> {
        self.bands.get(index).copied()
    }

    /// Takes back the echo of a command that was cancelled before it did anything.
    pub fn remove_command(&mut self, text: &str) -> bool {
        let Some(index) = self
            .items
            .iter()
            .rposition(|item| matches!(item, Item::Command(command) if command == text))
        else {
            return false;
        };
        self.items.remove(index);
        self.cache = None;
        true
    }

    pub fn toggle_expanded(&mut self) -> bool {
        self.expanded = !self.expanded;
        self.cache = None;
        self.expanded
    }

    pub fn append_text(&mut self, text: &str) {
        if let Some(Item::Assistant {
            text: body,
            done: false,
        }) = self.items.last_mut()
        {
            body.push_str(text);
        } else {
            self.items.push(Item::Assistant {
                text: text.to_string(),
                done: false,
            });
        }
        self.cache = None;
    }

    pub fn end_text(&mut self) {
        if let Some(Item::Assistant { done, .. }) = self.items.last_mut() {
            *done = true;
        }
    }

    pub fn thinking(&mut self, title: String, body: Option<String>) {
        self.push(Item::Thinking { title, body });
    }

    pub fn start_tool(
        &mut self,
        n: u32,
        command: String,
        description: Option<String>,
        detach: bool,
    ) {
        let call = Call {
            n,
            command,
            description,
            detach,
            edit: None,
            result: None,
        };
        if let Some(Item::ToolRun(calls)) = self.items.last_mut() {
            calls.push(call);
        } else {
            self.items.push(Item::ToolRun(vec![call]));
        }
        self.cache = None;
    }

    pub fn start_edit(&mut self, n: u32, path: String, old: String, new: String) {
        let call = Call {
            n,
            command: path,
            description: None,
            detach: false,
            edit: Some(EditCall { old, new }),
            result: None,
        };
        if let Some(Item::ToolRun(calls)) = self.items.last_mut() {
            calls.push(call);
        } else {
            self.items.push(Item::ToolRun(vec![call]));
        }
        self.cache = None;
    }

    pub fn finish_shell(&mut self, output: String, exit: Option<i32>) {
        if let Some(Item::Shell {
            output: body,
            exit: code,
            ..
        }) = self.items.last_mut()
        {
            *body = output;
            *code = exit;
            self.cache = None;
        }
    }

    /// Attaches an outcome to its running call; false when there was no such call.
    pub fn finish_tool(&mut self, n: u32, result: ToolResult) -> bool {
        for item in self.items.iter_mut().rev() {
            if let Item::ToolRun(calls) = item
                && let Some(call) = calls.iter_mut().find(|c| c.n == n && c.result.is_none())
            {
                call.result = Some(result);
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
            .any(|i| matches!(i, Item::ToolRun(calls) if calls.iter().any(|c| c.result.is_none())));
        let stale = running
            || match &self.cache {
                Some((cached, _)) => *cached != width,
                None => true,
            };
        if stale {
            self.rebuild(width);
        }
        self.cache
            .as_ref()
            .map(|c| c.1.as_slice())
            .unwrap_or_default()
    }

    fn rebuild(&mut self, width: usize) {
        let width = width.max(20);
        let mut lines = Vec::new();
        let mut marks = Vec::new();
        let mut bands = Vec::new();
        let mut in_turn = false;
        let mut printed = false;
        for item in &self.items {
            match item {
                Item::User(text) => {
                    if !lines.is_empty() {
                        lines.push(LogLine::default());
                    }
                    marks.push(lines.len());
                    let start = lines.len();
                    user_band(&mut lines, text, width);
                    bands.push((start, lines.len()));
                    in_turn = true;
                    printed = true;
                }
                Item::Harness(text) => {
                    if !lines.is_empty() && !in_turn {
                        lines.push(LogLine::default());
                    }
                    harness_band(&mut lines, text, width);
                    in_turn = true;
                    printed = true;
                }
                Item::Receipt { receipt, elapsed } => {
                    if in_turn && printed {
                        lines.push(pipe_line());
                    }
                    lines.push(receipt_line(receipt, *elapsed));
                    in_turn = false;
                    printed = false;
                }
                branch => {
                    let outside = matches!(
                        branch,
                        Item::Command(_)
                            | Item::Help
                            | Item::Info(_)
                            | Item::Diff { .. }
                            | Item::Shell { .. }
                    );
                    if in_turn && !outside {
                        if printed {
                            lines.push(pipe_line());
                        }
                        branch_lines(&mut lines, branch, width, self.expanded);
                    } else {
                        if !lines.is_empty() {
                            lines.push(LogLine::default());
                        }
                        outside_lines(&mut lines, branch, width, self.expanded);
                    }
                    printed = true;
                }
            }
        }
        self.marks = marks;
        self.bands = bands;
        self.cache = Some((width, lines));
    }
}

fn pipe_line() -> LogLine {
    LogLine::new(" │", line::rule())
}

/// A run of styled pieces on one line, for the tool summary.
fn pieces(parts: &[(&str, Style)]) -> LogLine {
    let mut line = LogLine::default();
    for (text, style) in parts {
        line.push((*text).to_string(), *style);
    }
    line
}

fn user_band(lines: &mut Vec<LogLine>, text: &str, width: usize) {
    band_lines(
        lines,
        text,
        width,
        " › ",
        line::accent().bg(theme::current().band),
        line::bold().bg(theme::current().band),
    );
}

fn harness_band(lines: &mut Vec<LogLine>, text: &str, width: usize) {
    band_lines(
        lines,
        text,
        width,
        " ⚙ ",
        line::accent().bg(theme::current().band),
        line::dim().bg(theme::current().band),
    );
}

fn band_lines(
    lines: &mut Vec<LogLine>,
    text: &str,
    width: usize,
    marker: &str,
    mark: Style,
    body: Style,
) {
    let rest = line::band();
    let mut source: Vec<String> = text.lines().map(str::to_string).collect();
    if source.is_empty() {
        source.push(String::new());
    }
    if source.len() > USER_LINES {
        let more = source.len() - 9;
        let mut shown: Vec<String> = source.iter().take(6).cloned().collect();
        shown.push(format!("… {more} more lines"));
        shown.extend(source.iter().skip(source.len() - 3).cloned());
        source = shown;
    }
    for (i, row) in source.iter().enumerate() {
        let (first, rest_mark) = if i == 0 {
            (
                vec![Span::new(marker.to_string(), mark)],
                vec![Span::new("   ", rest)],
            )
        } else {
            (vec![Span::new("   ", rest)], vec![Span::new("   ", rest)])
        };
        let mut wrapped = line::wrap(&[Span::new(row.clone(), body)], width, &first, &rest_mark);
        if wrapped.is_empty() {
            wrapped.push(LogLine::default());
        }
        for mut line in wrapped {
            let used = line.width();
            if used < width {
                line.push(" ".repeat(width - used), rest);
            }
            lines.push(line);
        }
    }
}

fn branch_lines(lines: &mut Vec<LogLine>, item: &Item, width: usize, expanded: bool) {
    let content = match item {
        Item::Assistant { text, done } => {
            markdown::render_streaming(text, width.saturating_sub(4), *done)
        }
        Item::Thinking { title, body } => {
            let mut line = LogLine::new(" ◇ ", line::text());
            line.push(line::cut(title, width.saturating_sub(4)), line::text());
            lines.push(line);
            if let Some(body) = body {
                for text in body.lines().filter(|line| !line.trim().is_empty()).take(40) {
                    for line in line::wrap(
                        &[Span::new(text.to_string(), line::italic_dim())],
                        width.saturating_sub(4),
                        &[],
                        &[],
                    ) {
                        let mut out = LogLine::new(" │   ", line::rule());
                        for span in line.spans {
                            out.push(span.text, span.style);
                        }
                        lines.push(out);
                    }
                }
            }
            return;
        }
        Item::Notice { text, kind } => {
            let style = match kind {
                NoticeKind::Note => line::dim(),
                NoticeKind::Warn => line::warn(),
                NoticeKind::Ok => line::ok(),
            };
            for line in line::wrap(
                &[Span::new(text.clone(), style)],
                width.saturating_sub(4),
                &[],
                &[],
            ) {
                let mut out = LogLine::new(" │  ", line::rule());
                for span in line.spans {
                    out.push(span.text, span.style);
                }
                lines.push(out);
            }
            return;
        }
        Item::ToolRun(calls) => {
            tool_run(lines, calls, width, expanded);
            return;
        }
        Item::Detached { n, job, pid, log } => {
            lines.push(pieces(&[
                (" ├─ ", line::rule()),
                ("$ job ", line::shell()),
                (&format!("{job}"), Style::default()),
                (&format!("  detached from #{n}"), line::dim()),
            ]));
            lines.push(LogLine::new(
                format!(" │    pid {pid} · log {}", log.display()),
                line::dim(),
            ));
            return;
        }
        Item::Prune { n, report } => {
            lines.push(LogLine::new(
                format!(" ├─ ◇ #{n} prune: {report}"),
                line::dim(),
            ));
            return;
        }
        _ => Vec::new(),
    };
    for (i, line) in content.into_iter().enumerate() {
        let mut out = LogLine::new(if i == 0 { " ├─ " } else { " │  " }, line::rule());
        for span in line.spans {
            out.push(span.text, span.style);
        }
        lines.push(out);
    }
}

fn outside_lines(lines: &mut Vec<LogLine>, item: &Item, width: usize, expanded: bool) {
    match item {
        Item::Help => {
            for line in help::full(width.saturating_sub(2)) {
                if line.is_empty() {
                    lines.push(LogLine::default());
                } else {
                    let mut out = LogLine::new("  ", Style::default());
                    for span in line.spans {
                        out.push(span.text, span.style);
                    }
                    lines.push(out);
                }
            }
        }
        Item::Banner { name, meta, cwd } => {
            let mut line = LogLine::default();
            line.push(" ⌁ ", line::accent());
            line.push(name.clone(), line::bold());
            line.push(format!(" · {meta}"), line::dim());
            lines.push(line);
            lines.push(LogLine::new(format!("   {cwd}"), line::dim()));
        }
        Item::Command(text) => {
            let mut line = LogLine::default();
            line.push(" › ", line::accent());
            line.push(text.clone(), line::text());
            lines.push(line);
        }
        Item::Notice { text, kind } => {
            let style = match kind {
                NoticeKind::Note => line::dim(),
                NoticeKind::Warn => line::warn(),
                NoticeKind::Ok => line::ok(),
            };
            for line in line::wrap(
                &[Span::new(text.clone(), style)],
                width.saturating_sub(2),
                &[],
                &[],
            ) {
                let mut out = LogLine::new("  ", Style::default());
                for span in line.spans {
                    out.push(span.text, span.style);
                }
                lines.push(out);
            }
        }
        Item::Shell {
            command,
            output,
            exit,
        } => {
            lines.push(pieces(&[
                (
                    " ! ",
                    line::shell().add_modifier(ratatui::style::Modifier::BOLD),
                ),
                (command, line::shell()),
            ]));
            let body: Vec<&str> = output.lines().collect();
            let start = body.len().saturating_sub(20);
            for text in &body[start..] {
                lines.push(LogLine::new(
                    format!(
                        " │    {}",
                        line::cut(&line::clean(text, 0), width.saturating_sub(6))
                    ),
                    line::dim(),
                ));
            }
            if let Some(code) = exit
                && *code != 0
            {
                lines.push(LogLine::new(format!(" │    exit {code}"), line::error()));
            }
        }
        Item::ToolRun(calls) => tool_run(lines, calls, width, expanded),
        Item::Diff { since, text } => diff_view(lines, since, text, width),
        Item::Info(rows) => info_view(lines, rows, width),
        other => branch_lines(lines, other, width, expanded),
    }
}

const DIFF_LINES: usize = 400;

struct ChangedFile {
    path: String,
    status: char,
    added: usize,
    deleted: usize,
    binary: bool,
}

fn diff_files(text: &str) -> Vec<ChangedFile> {
    let mut files: Vec<ChangedFile> = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("diff --git ") {
            let path = rest.split(" b/").last().unwrap_or(rest).to_string();
            files.push(ChangedFile {
                path,
                status: 'M',
                added: 0,
                deleted: 0,
                binary: false,
            });
            continue;
        }
        let Some(file) = files.last_mut() else {
            continue;
        };
        if line.starts_with("new file mode") {
            file.status = 'A';
        } else if line.starts_with("deleted file mode") {
            file.status = 'D';
        } else if line.starts_with("Binary files ") {
            file.binary = true;
        } else if line.starts_with('+') && !line.starts_with("+++ ") {
            file.added += 1;
        } else if line.starts_with('-') && !line.starts_with("--- ") {
            file.deleted += 1;
        }
    }
    files
}

fn diff_view(lines: &mut Vec<LogLine>, since: &str, text: &str, width: usize) {
    let files = diff_files(text);
    let added: usize = files.iter().filter(|f| !f.binary).map(|f| f.added).sum();
    let deleted: usize = files.iter().filter(|f| !f.binary).map(|f| f.deleted).sum();
    let mut head = LogLine::new("  ", Style::default());
    head.push(
        format!(
            "{} file{} changed ",
            files.len(),
            if files.len() == 1 { "" } else { "s" }
        ),
        line::dim(),
    );
    head.push(since.to_string(), line::dim());
    head.push(" · ", line::dim());
    head.push(format!("+{added}"), line::ok());
    head.push(" ", Style::default());
    head.push(format!("−{deleted}"), line::error());
    lines.push(head);

    let path_w = files
        .iter()
        .map(|f| line::width(&f.path))
        .max()
        .unwrap_or(0)
        .min(width.saturating_sub(24).max(12));
    for file in &files {
        let (mark, style) = match file.status {
            'A' => ("A", line::ok()),
            'D' => ("D", line::error()),
            _ => ("M", line::warn()),
        };
        let mut row = LogLine::new("  ", Style::default());
        row.push(mark, style);
        row.push(" ", Style::default());
        let path = line::cut(&file.path, path_w);
        row.push(path.clone(), Style::default());
        let used = 4 + line::width(&path);
        if file.binary {
            if width > used + 8 {
                row.push("  binary", line::dim());
            }
        } else {
            if file.added > 0 {
                row.push(format!(" +{}", file.added), line::ok());
            }
            if file.deleted > 0 {
                row.push(format!(" −{}", file.deleted), line::error());
            }
        }
        lines.push(row);
    }

    let mut shown = 0usize;
    let mut body = false;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("diff --git ") {
            let path = rest.split(" b/").last().unwrap_or(rest);
            lines.push(LogLine::default());
            lines.push(LogLine::new(
                format!("  {}", line::cut(path, width.saturating_sub(2))),
                line::accent(),
            ));
            body = true;
            continue;
        }
        if line.starts_with("index ")
            || line.starts_with("--- ")
            || line.starts_with("+++ ")
            || line.starts_with("new file mode")
            || line.starts_with("deleted file mode")
            || line.starts_with("old mode")
            || line.starts_with("new mode")
            || line.starts_with("similarity index")
        {
            continue;
        }
        shown += 1;
        if shown > DIFF_LINES {
            lines.push(LogLine::new(
                "  … more lines · /diff PATH shows one file or folder",
                line::dim(),
            ));
            break;
        }
        let clean = line::clean(line, 0);
        let cut = line::cut(&clean, width.saturating_sub(2));
        let style = if line.starts_with("@@") {
            line::accent_plain()
        } else if line.starts_with('+') {
            line::ok()
        } else if line.starts_with('-') {
            line::error()
        } else if line.starts_with('\\') || line.starts_with("Binary") {
            line::dim()
        } else {
            Style::default()
        };
        lines.push(LogLine::new(format!("  {cut}"), style));
    }
    if !body && !text.trim().is_empty() {
        lines.push(LogLine::new("  (empty diff)", line::dim()));
    }
}

fn info_view(lines: &mut Vec<LogLine>, rows: &[(String, String)], width: usize) {
    let label_w = rows
        .iter()
        .map(|(label, _)| line::width(label))
        .max()
        .unwrap_or(0);
    for (label, value) in rows {
        let used = 2 + label_w + 3;
        let room = width.saturating_sub(used).max(8);
        let mut wrapped = line::wrap(&[Span::new(value.clone(), line::text())], room, &[], &[]);
        if wrapped.is_empty() {
            wrapped.push(LogLine::default());
        }
        for (i, row) in wrapped.into_iter().enumerate() {
            let mut out = LogLine::new("  ", Style::default());
            if i == 0 {
                out.push(label.clone(), line::dim());
                out.push(
                    " ".repeat(label_w - line::width(label) + 3),
                    Style::default(),
                );
            } else {
                out.push(" ".repeat(label_w + 3), Style::default());
            }
            for span in row.spans {
                out.push(span.text, span.style);
            }
            lines.push(out);
        }
    }
}

fn receipt_line(receipt: &Receipt, elapsed: Duration) -> LogLine {
    let mut line = LogLine::new(" ╰─ ", line::rule());
    match receipt {
        Receipt::Success => {
            line.push("✓ ", line::ok());
            line.push(format!("Worked for {}", duration(elapsed)), line::dim());
        }
        Receipt::Done => {
            line.push("✓ ", line::ok());
            line.push("Done", line::dim());
        }
        Receipt::Interrupted => {
            line.push("Interrupted", line::error());
            line.push(" · tell the model what to do instead", line::dim());
        }
        Receipt::Error(text) => line.push(format!("error: {text}"), line::error()),
    }
    line
}

fn tool_run(lines: &mut Vec<LogLine>, calls: &[Call], width: usize, expanded: bool) {
    let active = calls.iter().any(|c| c.result.is_none());
    let failed: Vec<&Call> = calls
        .iter()
        .filter(|c| c.result.as_ref().is_some_and(|r| !ok(r)))
        .collect();
    let single = calls.len() == 1 && !calls[0].detach;

    if single && (calls[0].result.is_some() || !active) {
        call_header(lines, &calls[0], width);
        if let Some(result) = &calls[0].result {
            if calls[0].edit.is_some() {
                if ok(result) {
                    call_edit_diff(lines, &calls[0], width);
                } else {
                    call_output(lines, result, width, FAILED_LINES, false, true);
                }
            } else {
                call_output(
                    lines,
                    result,
                    width,
                    if ok(result) { TAIL_LINES } else { FAILED_LINES },
                    false,
                    !ok(result),
                );
            }
        } else if let Some(edit) = &calls[0].edit {
            edit_diff(lines, edit, width);
        }
        return;
    }
    if expanded {
        for (i, call) in calls.iter().enumerate() {
            if i > 0 {
                lines.push(pipe_line());
            }
            call_header(lines, call, width);
            if let Some(result) = &call.result {
                if call.edit.is_some() {
                    if ok(result) {
                        call_edit_diff(lines, call, width);
                    } else {
                        call_output(lines, result, width, FAILED_LINES, false, true);
                    }
                } else {
                    call_output(lines, result, width, EXPANDED_LINES, true, false);
                }
            } else if let Some(edit) = &call.edit {
                edit_diff(lines, edit, width);
            }
        }
        return;
    }

    let mut summary = LogLine::new(" ├─ ", line::rule());
    for span in summary_text(calls, active) {
        summary.push(span.text, span.style);
    }
    if !active
        && failed.is_empty()
        && let Some(call) = calls.first()
        && let Some(result) = &call.result
    {
        let status = status_text(result);
        let used = summary.width() + status.0.len();
        if used + 2 < width {
            summary.push(
                " ".repeat(width.min(110).saturating_sub(used + 1)),
                Style::default(),
            );
            summary.push(status.0, status.1);
        }
    }
    if !failed.is_empty() {
        summary.push(format!(" · {} failed", failed.len()), line::error());
    }
    if calls
        .iter()
        .any(|c| c.result.as_ref().is_some_and(|r| r.cancelled))
    {
        summary.push(" · stopped", line::dim());
    }
    lines.push(summary);
    for call in failed.iter().take(FAILED_SHOWN) {
        call_failure(lines, call, width);
    }
    if failed.len() > FAILED_SHOWN {
        lines.push(LogLine::new(
            format!(" │    … and {} more failed", failed.len() - FAILED_SHOWN),
            line::dim(),
        ));
    }
    // An edit always shows its path and diff, even among several calls.
    for call in calls
        .iter()
        .filter(|call| call.edit.is_some())
        .filter(|call| call.result.as_ref().is_none_or(ok))
    {
        call_header(lines, call, width);
        if let Some(result) = &call.result {
            if result.error.is_none() {
                call_edit_diff(lines, call, width);
            }
        } else if let Some(edit) = &call.edit {
            edit_diff(lines, edit, width);
        }
    }
}

fn edit_header(
    lines: &mut Vec<LogLine>,
    call: &Call,
    width: usize,
    status: &(String, Style),
    prefix: &'static str,
) {
    let edge = width.min(110);
    let room = edge.saturating_sub(8 + line::width(&status.0) + 2);
    let mut head = LogLine::new(prefix, line::rule());
    head.push("✎ ", line::shell());
    head.push("edit ", line::shell());
    head.push(
        line::cut(&line::clean(&one_line(&call.command), 0), room.max(8)),
        Style::default(),
    );
    let used = head.width() + status.0.len();
    if used < edge {
        head.push(" ".repeat(edge - used), Style::default());
    } else {
        head.push(" ", Style::default());
    }
    head.push(status.0.clone(), status.1);
    lines.push(head);
}

fn call_header(lines: &mut Vec<LogLine>, call: &Call, width: usize) {
    let status = match &call.result {
        None => ("running".to_string(), line::warn()),
        Some(result) if call.detach => ("detached".to_string(), line::dim()),
        Some(result) => status_text(result),
    };
    if call.edit.is_some() {
        edit_header(lines, call, width, &status, " ├─ ");
        return;
    }
    let marker = if call.detach { " · detached" } else { "" };
    let edge = width.min(110);
    if let Some(description) = call
        .description
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
    {
        let room = edge.saturating_sub(4 + line::width(&status.0) + marker.len() + 2);
        let mut head = LogLine::new(" ├─ ", line::rule());
        head.push("$ ", line::shell());
        head.push(
            line::cut(&line::clean(description, 0), room.max(8)),
            Style::default(),
        );
        head.push(marker.to_string(), line::dim());
        let used = head.width() + status.0.len();
        head.push(
            " ".repeat(edge.saturating_sub(used).max(1)),
            Style::default(),
        );
        head.push(status.0, status.1);
        lines.push(head);

        let mut command = LogLine::new(" │    ", line::rule());
        command.push("$ ", line::dim());
        command.push(
            line::cut(
                &line::clean(&one_line(&call.command), 0),
                edge.saturating_sub(6).max(8),
            ),
            line::dim(),
        );
        lines.push(command);
        return;
    }
    let first = call.command.lines().next().unwrap_or("");
    let more = call.command.lines().nth(1).is_some();
    let room = edge.saturating_sub(4 + line::width(&status.0) + marker.len() + 2);
    let mut shown = line::cut(&line::clean(first, 0), room.max(8));
    if more {
        shown.push_str(" …");
    }
    let mut head = LogLine::new(" ├─ ", line::rule());
    head.push("$ ", line::shell());
    head.push(shown, Style::default());
    head.push(marker.to_string(), line::dim());
    let used = head.width() + status.0.len();
    if used < edge {
        head.push(" ".repeat(edge - used), Style::default());
    } else {
        head.push(" ", Style::default());
    }
    head.push(status.0, status.1);
    lines.push(head);
}

fn one_line(text: &str) -> String {
    let mut lines = text.lines();
    let first = lines.next().unwrap_or("");
    if lines.next().is_some() {
        format!("{first} …")
    } else {
        first.to_string()
    }
}

fn call_failure(lines: &mut Vec<LogLine>, call: &Call, width: usize) {
    let Some(result) = &call.result else {
        return;
    };
    let status = status_text(result);
    let edge = width.min(110);
    if call.edit.is_some() {
        edit_header(lines, call, width, &status, " │    ");
        call_output(lines, result, width, FAILED_LINES, false, true);
        return;
    }
    if let Some(description) = call
        .description
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
    {
        let room = edge.saturating_sub(8 + line::width(&status.0) + 2);
        let mut head = LogLine::new(" │    ", line::rule());
        head.push("$ ", line::shell());
        head.push(
            line::cut(&line::clean(description, 0), room.max(8)),
            Style::default(),
        );
        let used = head.width() + status.0.len();
        if used + 2 < edge {
            head.push(" ".repeat(edge - used - 1), Style::default());
        }
        head.push(status.0, status.1);
        lines.push(head);
        let mut command = LogLine::new(" │    ", line::rule());
        command.push("$ ", line::dim());
        command.push(
            line::cut(
                &line::clean(&one_line(&call.command), 0),
                edge.saturating_sub(6).max(8),
            ),
            line::dim(),
        );
        lines.push(command);
    } else {
        let first = call.command.lines().next().unwrap_or("");
        let room = edge.saturating_sub(8 + line::width(&status.0) + 2);
        let mut head = LogLine::new(" │    ", line::rule());
        head.push("$ ", line::shell());
        head.push(
            line::cut(&line::clean(first, 0), room.max(8)),
            Style::default(),
        );
        if call.command.lines().nth(1).is_some() {
            head.push(" …", line::dim());
        }
        let used = head.width() + status.0.len();
        if used + 2 < edge {
            head.push(" ".repeat(edge - used - 1), Style::default());
        }
        head.push(status.0, status.1);
        lines.push(head);
    }
    call_output(lines, result, width, FAILED_LINES, false, true);
}

const EDIT_DIFF_LINES: usize = 12;

fn call_edit_diff(lines: &mut Vec<LogLine>, call: &Call, width: usize) {
    if let Some(edit) = &call.edit {
        edit_diff(lines, edit, width);
    }
}

fn edit_diff(lines: &mut Vec<LogLine>, edit: &EditCall, width: usize) {
    let diff = crate::edit::diff_lines(&edit.old, &edit.new);
    let width = width.max(20);
    for (sign, text) in diff.iter().take(EDIT_DIFF_LINES) {
        let style = match sign {
            '-' => line::error(),
            _ => line::ok(),
        };
        lines.push(LogLine::new(
            format!(
                " │    {sign}{}",
                line::cut(&line::clean(text, 0), width.saturating_sub(9))
            ),
            style,
        ));
    }
    if diff.len() > EDIT_DIFF_LINES {
        lines.push(LogLine::new(
            format!(" │    … +{} lines", diff.len() - EDIT_DIFF_LINES),
            line::dim(),
        ));
    }
}

fn call_output(
    lines: &mut Vec<LogLine>,
    result: &ToolResult,
    width: usize,
    keep: usize,
    everything: bool,
    deep: bool,
) {
    let indent = if deep { " │      " } else { " │    " };
    let room = if deep { 9 } else { 6 };
    if let Some(error) = &result.error {
        for text in error.lines().take(keep) {
            lines.push(LogLine::new(
                format!(
                    "{indent}{}",
                    line::cut(&line::clean(text, 0), width.saturating_sub(room))
                ),
                line::error(),
            ));
        }
        return;
    }
    let body: Vec<&str> = result.output.lines().collect();
    if body.is_empty() {
        lines.push(LogLine::new(format!("{indent}(no output)"), line::rule()));
    } else {
        let tail = if everything { body.len() } else { keep };
        let start = body.len().saturating_sub(tail);
        if start > 0 {
            lines.push(LogLine::new(
                format!("{indent}… +{start} earlier lines"),
                line::rule(),
            ));
        }
        for text in &body[start..] {
            lines.push(LogLine::new(
                format!(
                    "{indent}{}",
                    line::cut(&line::clean(text, 0), width.saturating_sub(room))
                ),
                line::dim(),
            ));
        }
    }
    if let Some(path) = &result.full {
        lines.push(LogLine::new(
            format!("{indent}full: {}", path.display()),
            line::rule(),
        ));
    }
    if let Some(report) = &result.forget {
        lines.push(LogLine::new(
            format!(
                "{indent}⚑ {}",
                line::cut(&line::clean(report, 0), width.saturating_sub(room + 2))
            ),
            line::dim(),
        ));
    }
}

fn ok(result: &ToolResult) -> bool {
    result.error.is_none()
        && !result.timed_out
        && !result.cancelled
        && result.exit.unwrap_or(0) == 0
}

fn status_text(result: &ToolResult) -> (String, Style) {
    let time = format!("{:.1}s", result.elapsed.as_secs_f64());
    if let Some(_error) = &result.error {
        return ("failed".to_string(), line::error());
    }
    if let Some(job) = result.job {
        return (format!("{time} · in background, job {job}"), line::dim());
    }
    if result.cancelled {
        return (format!("{time} · stopped"), line::warn());
    }
    if result.timed_out {
        return (format!("{time} · timeout"), line::error());
    }
    match result.exit {
        Some(0) => (time, line::dim()),
        Some(code) => (format!("{time} · exit {code}"), line::error()),
        None => (format!("{time} · exit ?"), line::dim()),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Search,
    Read,
    List,
    Run,
    Edit,
}

const KINDS: [Kind; 5] = [Kind::Search, Kind::Read, Kind::List, Kind::Run, Kind::Edit];

fn command_kind(command: &str) -> Kind {
    if writes(command) {
        return Kind::Run;
    }
    for segment in command.trim().split([';', '|', '\n', '&']) {
        let segment = segment.trim();
        if segment.is_empty() {
            continue;
        }
        let mut words = segment.split_whitespace();
        let Some(first) = words.next() else {
            continue;
        };
        if matches!(
            first,
            "cd" | "export" | "set" | "source" | "." | "pushd" | "popd"
        ) {
            continue;
        }
        if first == "git" && words.next() == Some("grep") {
            return Kind::Search;
        }
        return match first {
            "grep" | "rg" | "ag" | "ack" | "find" | "fd" => Kind::Search,
            "cat" | "head" | "tail" | "less" | "more" | "nl" | "wc" | "bat" => Kind::Read,
            "ls" | "tree" | "du" | "exa" | "eza" => Kind::List,
            _ => Kind::Run,
        };
    }
    Kind::Run
}

/// A command that writes a file is `run`, not a read: `>`, `>>`, `tee`, `sed -i`.
fn writes(command: &str) -> bool {
    let words: Vec<&str> = command.split_whitespace().collect();
    if words.contains(&"tee") {
        return true;
    }
    if words
        .windows(2)
        .any(|w| w[0] == "sed" && w[1].starts_with("-i"))
    {
        return true;
    }
    let bytes = command.as_bytes();
    for (i, b) in bytes.iter().enumerate() {
        if *b != b'>' {
            continue;
        }
        if i > 0 && (bytes[i - 1].is_ascii_digit() || bytes[i - 1] == b'&') {
            continue;
        }
        let after = &command[i + 1..];
        let target = after.trim_start_matches('>').trim_start();
        if target.starts_with('&') || target.starts_with("/dev/null") || target.is_empty() {
            continue;
        }
        return true;
    }
    false
}

fn summary_text(calls: &[Call], active: bool) -> Vec<Span> {
    let mut counts: Vec<(Kind, usize)> = Vec::new();
    for call in calls {
        let kind = if call.edit.is_some() {
            Kind::Edit
        } else {
            command_kind(&call.command)
        };
        match counts.iter_mut().find(|(k, _)| *k == kind) {
            Some((_, n)) => *n += 1,
            None => counts.push((kind, 1)),
        }
    }
    let present: Vec<(Kind, usize)> = KINDS
        .iter()
        .filter_map(|k| counts.iter().find(|(kind, _)| kind == k).copied())
        .collect();
    let mut spans = Vec::new();
    for (i, (kind, n)) in present.iter().enumerate() {
        let (doing, did, one, many) = match kind {
            Kind::Search => ("Searching for", "Searched for", "pattern", "patterns"),
            Kind::Read => ("Reading", "Read", "file", "files"),
            Kind::List => ("Listing", "Listed", "directory", "directories"),
            Kind::Run => ("Running", "Ran", "shell command", "shell commands"),
            Kind::Edit => ("Editing", "Edited", "file", "files"),
        };
        let verb = if active { doing } else { did };
        let verb = if i == 0 {
            verb.to_string()
        } else {
            let mut chars = verb.chars();
            chars
                .next()
                .map(|c| c.to_lowercase().collect::<String>() + chars.as_str())
                .unwrap_or_default()
        };
        spans.push(Span::new(format!("{verb} "), line::dim()));
        spans.push(Span::new(n.to_string(), line::bold()));
        spans.push(Span::new(
            format!(" {}", if *n == 1 { one } else { many }),
            line::dim(),
        ));
        if i + 1 < present.len() {
            spans.push(Span::new(", ", line::dim()));
        }
    }
    if active {
        spans.push(Span::new("…", line::dim()));
    }
    spans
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
            job: None,
        }
    }

    fn call(n: u32, command: &str) -> Call {
        Call {
            n,
            command: command.into(),
            description: None,
            detach: false,
            edit: None,
            result: None,
        }
    }

    fn plain(feed: &mut Feed, width: usize) -> Vec<String> {
        feed.lines(width).iter().map(LogLine::plain).collect()
    }

    #[test]
    fn a_turn_opens_with_a_band_and_closes_with_a_receipt() {
        let mut feed = Feed::default();
        feed.push(Item::User("hello there".into()));
        feed.push(Item::Assistant {
            text: "hi".into(),
            done: true,
        });
        feed.push(Item::Receipt {
            receipt: Receipt::Success,
            elapsed: Duration::from_millis(1200),
        });
        let lines = plain(&mut feed, 40);
        assert!(lines[0].starts_with(" › hello there"), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with(" ├─ hi")), "{lines:?}");
        assert!(
            lines.iter().any(|l| l.starts_with(" ╰─ ✓ Worked for 1s")),
            "{lines:?}"
        );
    }

    #[test]
    fn the_user_band_fills_the_width_with_a_background() {
        let mut feed = Feed::default();
        feed.push(Item::User("hi".into()));
        let lines = feed.lines(30);
        let line = &lines[0];
        assert_eq!(line.width(), 30);
        assert!(line.spans.iter().all(|s| s.style.bg.is_some()), "{line:?}");
    }

    #[test]
    fn long_user_messages_are_collapsed() {
        let mut feed = Feed::default();
        let text = (1..=20)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        feed.push(Item::User(text));
        let lines = plain(&mut feed, 60);
        assert!(
            lines.iter().any(|l| l.contains("… 11 more lines")),
            "{lines:?}"
        );
        assert!(lines.iter().any(|l| l.contains("line 18")), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("line 10")), "{lines:?}");
    }

    #[test]
    fn failures_are_expanded_under_the_summary() {
        let mut feed = Feed::default();
        feed.push(Item::User("go".into()));
        feed.start_tool(1, "cargo test".into(), None, false);
        feed.start_tool(2, "cargo clippy".into(), None, false);
        let mut failed = result("error[E0308]\nboom", Some(1));
        failed.n = 2;
        feed.finish_tool(1, result("ok", Some(0)));
        feed.finish_tool(2, failed);
        let lines = plain(&mut feed, 80);
        assert!(
            lines.iter().any(|l| l.contains("Ran 2 shell commands")),
            "{lines:?}"
        );
        assert!(lines.iter().any(|l| l.contains("1 failed")), "{lines:?}");
        assert!(
            lines
                .iter()
                .any(|l| l.contains("$ cargo clippy") && l.contains("2s · exit 1")),
            "{lines:?}"
        );
        assert!(lines.iter().any(|l| l.contains("boom")), "{lines:?}");
    }

    #[test]
    fn kinds_and_summaries() {
        assert_eq!(command_kind("rg -n foo"), Kind::Search);
        assert_eq!(command_kind("cat a b"), Kind::Read);
        assert_eq!(command_kind("ls -la"), Kind::List);
        assert_eq!(command_kind("cargo test"), Kind::Run);
        assert_eq!(command_kind("cd src && grep x *"), Kind::Search);
        assert_eq!(command_kind("echo hi > out.txt"), Kind::Run);
        let calls = vec![call(1, "cat a"), call(2, "rg x"), call(3, "ls")];
        let text: String = summary_text(&calls, false)
            .iter()
            .map(|s| s.text.as_str())
            .collect();
        assert_eq!(
            text,
            "Searched for 1 pattern, read 1 file, listed 1 directory"
        );
        let text: String = summary_text(&calls, true)
            .iter()
            .map(|s| s.text.as_str())
            .collect();
        assert!(text.ends_with('…'), "{text}");
        let calls = vec![
            call(1, "ls a"),
            call(2, "ls b"),
            call(3, "rg x"),
            call(4, "rg y"),
        ];
        let text: String = summary_text(&calls, false)
            .iter()
            .map(|s| s.text.as_str())
            .collect();
        assert_eq!(text, "Searched for 2 patterns, listed 2 directories");
    }

    #[test]
    fn commands_and_notices_stay_outside_the_thread() {
        let mut feed = Feed::default();
        feed.push(Item::Command("/help".into()));
        feed.push(Item::Notice {
            text: "note".into(),
            kind: NoticeKind::Note,
        });
        let lines = plain(&mut feed, 40);
        assert_eq!(lines[0], " › /help");

        assert!(lines.iter().any(|l| l == "  note"), "{lines:?}");
    }

    #[test]
    fn a_description_sits_above_the_command() {
        let mut feed = Feed::default();
        feed.push(Item::User("go".into()));
        feed.start_tool(
            1,
            "git status --short".into(),
            Some("Show working tree status".into()),
            false,
        );
        feed.finish_tool(1, result(" M src/main.rs", Some(0)));
        let lines = plain(&mut feed, 80);
        let head = lines
            .iter()
            .find(|l| l.contains("$ Show working tree status"))
            .expect("the description in the header");
        assert!(head.contains("1.2s"), "{head}");
        assert!(
            lines.iter().any(|l| l.contains("$ git status --short")),
            "the command is not lost: {lines:?}"
        );
    }

    #[test]
    fn a_background_tool_call_shows_its_job_number() {
        let mut feed = Feed::default();
        feed.push(Item::User("go".into()));
        feed.start_tool(1, "long task".into(), None, false);
        let mut bg = result("started", None);
        bg.job = Some(3);
        bg.exit = None;
        feed.finish_tool(1, bg);
        let lines = plain(&mut feed, 80);
        let header = lines.iter().find(|l| l.contains("$ long task")).unwrap();
        assert!(header.contains("in background, job 3"), "{header}");
    }

    #[test]
    fn a_harness_band_is_distinct_from_a_user_message() {
        let mut feed = Feed::default();
        feed.push(Item::Harness("[harness] job 1 output:\nhello".into()));
        feed.push(Item::User("look at it".into()));
        feed.push(Item::Receipt {
            receipt: Receipt::Success,
            elapsed: Duration::from_millis(1000),
        });
        let lines = plain(&mut feed, 80);
        let harness = lines
            .iter()
            .find(|l| l.contains("[harness] job 1 output:"))
            .unwrap();
        assert!(harness.starts_with(" ⚙ "), "{harness}");
        assert!(!harness.starts_with(" › "), "{harness}");
        assert!(
            lines.iter().any(|l| l.starts_with(" › look at it")),
            "{lines:?}"
        );
        assert!(lines.iter().any(|l| l.contains("hello")), "{lines:?}");
    }

    #[test]
    fn a_single_tool_call_keeps_its_command_and_time() {
        let mut feed = Feed::default();
        feed.push(Item::User("go".into()));
        feed.start_tool(1, "seq 1 10".into(), None, false);
        feed.finish_tool(1, result("1\n2\n3\n4\n5\n", Some(0)));
        let lines = plain(&mut feed, 60);
        let header = lines.iter().find(|l| l.contains("$ seq 1 10")).unwrap();
        assert!(header.ends_with("1.2s"), "{header}");
        assert!(
            lines.iter().any(|l| l.contains("│    … +2 earlier lines")),
            "{lines:?}"
        );
    }
    #[test]
    fn edit_calls_show_path_and_a_compact_diff() {
        let mut feed = Feed::default();
        feed.push(Item::User("go".into()));
        let old = (1..=10)
            .map(|i| format!("old {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let new = (1..=10)
            .map(|i| format!("new {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        feed.start_edit(1, "src/a.rs".into(), old, new);
        feed.finish_tool(1, result("", Some(0)));
        let lines = plain(&mut feed, 80);
        let header = lines
            .iter()
            .find(|l| l.contains("✎ edit src/a.rs"))
            .expect("the edit line");
        assert!(header.contains("1.2s"), "{header}");
        assert!(!lines.iter().any(|l| l.contains('$')), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("-old 1")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("+new 1")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("… +8 lines")), "{lines:?}");
    }

    #[test]
    fn failed_edit_shows_the_error_in_red() {
        let mut feed = Feed::default();
        feed.push(Item::User("go".into()));
        feed.start_edit(1, "a.txt".into(), "old".into(), "new".into());
        let mut failed = result("", None);
        failed.exit = None;
        failed.error = Some("old not found in a.txt".into());
        feed.finish_tool(1, failed);
        let lines = feed.lines(80);
        let text: Vec<String> = lines.iter().map(LogLine::plain).collect();
        let header = text
            .iter()
            .find(|l| l.contains("✎ edit a.txt"))
            .expect("the edit line");
        assert!(header.contains("failed"), "{header}");
        let error = lines
            .iter()
            .find(|l| l.plain().contains("old not found in a.txt"))
            .expect("the error line");
        assert_eq!(error.spans[0].style, line::error());
        assert!(!text.iter().any(|l| l.contains("-old")), "{text:?}");
    }

    #[test]
    fn diff_summary_counts_files_and_lines() {
        let diff = "diff --git a/a.txt b/a.txt\nindex 1..2 100644\n--- a/a.txt\n+++ b/a.txt\n@@ -1 +1,2 @@\n-old\n+new\n+more\ndiff --git a/b.txt b/b.txt\nnew file mode 100644\n--- /dev/null\n+++ b/b.txt\n@@ -0,0 +1 @@\n+hello\n";
        let files = diff_files(diff);
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].path, "a.txt");
        assert_eq!(files[0].status, 'M');
        assert_eq!((files[0].added, files[0].deleted), (2, 1));
        assert_eq!(files[1].path, "b.txt");
        assert_eq!(files[1].status, 'A');
        assert_eq!((files[1].added, files[1].deleted), (1, 0));

        let mut lines = Vec::new();
        diff_view(&mut lines, "since your last message, “x”", diff, 80);
        let text = lines
            .iter()
            .map(LogLine::plain)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            text.contains("2 files changed since your last message, “x” · +3 −1"),
            "{text}"
        );
        assert!(text.contains("M a.txt +2 −1"), "{text}");
        assert!(text.contains("A b.txt +1"), "{text}");
        assert!(text.contains("+new"), "{text}");
    }

    #[test]
    fn info_aligns_labels_and_values() {
        let rows = vec![
            ("Model".to_string(), "m · high".to_string()),
            ("Session".to_string(), "/tmp/s".to_string()),
        ];
        let mut lines = Vec::new();
        info_view(&mut lines, &rows, 60);
        let text = lines
            .iter()
            .map(LogLine::plain)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("  Model     m · high"), "{text}");
        assert!(text.contains("  Session   /tmp/s"), "{text}");
    }
}
