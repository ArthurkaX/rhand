//! Modals: the session picker, the title prompt and the delete confirmation.
//! They own their keys, their drawing and their state; the app only opens them
//! and carries out the requests they return.

use std::path::{Path, PathBuf};

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line as TextLine, Span as TextSpan};
use ratatui::widgets::{Clear, Paragraph};

use crate::session::{self, Entry};
use crate::ui::help;
use crate::ui::image::{ImageViewer, ViewerStep};
use crate::ui::input::Editor;
use crate::ui::line;

/// Something the event loop must do to the agent, which the app does not own.
/// Session commands and the modals both produce these.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Request {
    New,
    Fork,
    RenameCurrent(String),
    Rename(PathBuf, String),
    Delete(PathBuf),
    Open(PathBuf),
    SetModel(String),
    SetEffort(String),
    SetAutocompact(Option<u64>),
    ListModels,
    CopyCode { text: String, which: String },
    Undo { commit: String, label: String },
    EditContext,
    Restart,
    InsertText(String),
    ListTurns,
    Rewind(usize),
}

/// What a modal wants from the loop: nothing, closing rh, or a session change.
pub(super) enum Outcome {
    None,
    Quit,
    Request(Request),
}

#[derive(Default)]
pub(super) enum Overlay {
    #[default]
    None,
    Picker(Picker),
    Prompt(Prompt),
    Confirm(Confirm),
    Select(Select),
    Help(Help),
    Image(ImageViewer),
}

impl Overlay {
    pub(super) fn is_open(&self) -> bool {
        !matches!(self, Overlay::None)
    }

    pub(super) fn picker(startup: bool, cwd: &Path, current: &Path) -> Self {
        Overlay::Picker(Picker::new(startup, cwd, current))
    }

    pub(super) fn select_models(models: &[String], current: &str) -> Self {
        let rows = models
            .iter()
            .map(|model| SelectRow {
                label: model.clone(),
                detail: if model == current {
                    "current".into()
                } else {
                    String::new()
                },
                value: model.clone(),
            })
            .collect::<Vec<_>>();
        let at = models
            .iter()
            .position(|model| model == current)
            .unwrap_or(0);
        Overlay::Select(Select {
            title: "Model".into(),
            subtitle:
                "Used for this session and new ones · type a name the list does not have to use it"
                    .into(),
            rows,
            shown: (0..models.len()).collect(),
            filter: String::new(),
            at,
            filterable: true,
            allow_typed: true,
            action: SelectAction::Model,
        })
    }

    pub(super) fn select_efforts(levels: &[&str], current: Option<&str>) -> Self {
        let rows = levels
            .iter()
            .map(|level| SelectRow {
                label: (*level).to_string(),
                detail: if Some(*level) == current {
                    "current".into()
                } else {
                    String::new()
                },
                value: (*level).to_string(),
            })
            .collect::<Vec<_>>();
        let at = current
            .and_then(|level| levels.iter().position(|l| *l == level))
            .unwrap_or(0);
        Overlay::Select(Select {
            title: "Reasoning effort".into(),
            subtitle: String::new(),
            rows,
            shown: (0..levels.len()).collect(),
            filter: String::new(),
            at,
            filterable: false,
            allow_typed: false,
            action: SelectAction::Effort,
        })
    }

    pub(super) fn select_code(blocks: &[(String, String)], which: &str) -> Self {
        let rows = blocks
            .iter()
            .enumerate()
            .map(|(i, (lang, text))| {
                let first = text.lines().next().unwrap_or("");
                let lines = text.lines().count();
                SelectRow {
                    label: line::cut(first, 70),
                    detail: format!(
                        "{} · {lines} line{}",
                        if lang.is_empty() { "text" } else { lang },
                        if lines == 1 { "" } else { "s" }
                    ),
                    value: i.to_string(),
                }
            })
            .collect::<Vec<_>>();
        Overlay::Select(Select {
            title: "Copy which code block?".into(),
            subtitle: format!("From the model's {which}"),
            rows,
            shown: (0..blocks.len()).collect(),
            filter: String::new(),
            at: 0,
            filterable: false,
            allow_typed: false,
            action: SelectAction::Code {
                which: which.to_string(),
                blocks: blocks.to_vec(),
            },
        })
    }

    /// Ctrl-R: what you sent before, newest first; Enter puts it in the input.
    pub(super) fn select_history(entries: &[String]) -> Self {
        let rows = entries
            .iter()
            .map(|text| SelectRow {
                label: line::cut(text.lines().next().unwrap_or(""), 70),
                detail: if text.lines().count() > 1 {
                    format!("{} lines", text.lines().count())
                } else {
                    String::new()
                },
                value: text.clone(),
            })
            .collect::<Vec<_>>();
        Overlay::Select(Select {
            title: "Search what you sent".into(),
            subtitle: "Type to filter · Enter puts it in the input".into(),
            rows,
            shown: (0..entries.len()).collect(),
            filter: String::new(),
            at: 0,
            filterable: true,
            allow_typed: false,
            action: SelectAction::History,
        })
    }

    /// Esc Esc on an empty input: go back to before one of your messages.
    pub(super) fn select_turns(turns: &[(usize, String)]) -> Self {
        let rows = turns
            .iter()
            .rev()
            .map(|(index, text)| SelectRow {
                label: line::cut(text, 70),
                detail: String::new(),
                value: index.to_string(),
            })
            .collect::<Vec<_>>();
        Overlay::Select(Select {
            title: "Rewind to before a message".into(),
            subtitle: "The conversation goes back to before it and the message returns to the input; the files stay as they are (/undo restores the last one).".into(),
            rows,
            shown: (0..turns.len()).collect(),
            filter: String::new(),
            at: 0,
            filterable: true,
            allow_typed: false,
            action: SelectAction::Rewind,
        })
    }

    pub(super) fn confirm_undo(label: &str, commit: &str) -> Self {
        Overlay::Confirm(Confirm {
            title: "Undo these changes?".into(),
            question: format!("Restore the files to how they were before “{label}”?"),
            no: "No, keep them".into(),
            yes: "Yes, restore these files".into(),
            detail: String::new(),
            at: 0,
            action: ConfirmAction::Undo {
                commit: commit.to_string(),
                label: label.to_string(),
            },
            back: None,
        })
    }

    pub(super) fn help() -> Self {
        Overlay::Help(Help { page: 0 })
    }

    /// Rows the modal wants; the help fills what it is given.
    pub(super) fn height(&self, max: u16) -> u16 {
        let wanted = match self {
            Overlay::None => 0,
            Overlay::Picker(picker) => picker.height(),
            Overlay::Select(select) => select.height(),
            Overlay::Prompt(_) => 4,
            Overlay::Confirm(_) => 8,
            Overlay::Help(_) => max,
            Overlay::Image(_) => max,
        };
        wanted.min(max)
    }

    pub(super) fn prompt_rename_current(title: &str) -> Self {
        let mut editor = Editor::default();
        editor.set_text(title);
        Overlay::Prompt(Prompt {
            title: "Rename the session".into(),
            editor,
            action: PromptAction::RenameCurrent,
            back: None,
        })
    }

    pub(super) fn key(&mut self, key: KeyEvent) -> Outcome {
        if key.kind == KeyEventKind::Release {
            return Outcome::None;
        }
        match std::mem::replace(self, Overlay::None) {
            Overlay::None => Outcome::None,
            Overlay::Picker(mut picker) => match picker.key(key) {
                Step::Keep => {
                    *self = Overlay::Picker(picker);
                    Outcome::None
                }
                Step::Close => Outcome::None,
                Step::Request(request) => Outcome::Request(request),
                Step::Prompt(prompt) => {
                    *self = Overlay::Prompt(prompt);
                    Outcome::None
                }
                Step::Confirm(confirm) => {
                    *self = Overlay::Confirm(confirm);
                    Outcome::None
                }
                Step::Quit => Outcome::Quit,
            },
            Overlay::Prompt(mut prompt) => match prompt.key(key) {
                PromptStep::Keep => {
                    *self = Overlay::Prompt(prompt);
                    Outcome::None
                }
                PromptStep::Request(request) => Outcome::Request(request),
                PromptStep::Close(back) => {
                    *self = back.map(Overlay::Picker).unwrap_or(Overlay::None);
                    Outcome::None
                }
            },
            Overlay::Confirm(mut confirm) => match confirm.key(key) {
                ConfirmStep::Keep => {
                    *self = Overlay::Confirm(confirm);
                    Outcome::None
                }
                ConfirmStep::Request(request) => Outcome::Request(request),
                ConfirmStep::Close(back) => {
                    *self = back.map(Overlay::Picker).unwrap_or(Overlay::None);
                    Outcome::None
                }
            },
            Overlay::Select(mut select) => match select.key(key) {
                SelectStep::Keep => {
                    *self = Overlay::Select(select);
                    Outcome::None
                }
                SelectStep::Close => Outcome::None,
                SelectStep::Request(request) => Outcome::Request(request),
            },
            Overlay::Help(mut help) => match help.key(key) {
                HelpStep::Keep => {
                    *self = Overlay::Help(help);
                    Outcome::None
                }
                HelpStep::Close => Outcome::None,
            },
            Overlay::Image(mut viewer) => match viewer.key(key) {
                ViewerStep::Keep => {
                    *self = Overlay::Image(viewer);
                    Outcome::None
                }
                ViewerStep::Close => Outcome::None,
            },
        }
    }

    /// Draws in the bottom part of the screen, under the log: a title, the
    /// body, and no frame (the input and footer are hidden meanwhile).
    pub(super) fn render(&mut self, frame: &mut Frame, area: Rect) {
        let width = (area.width as usize).saturating_sub(1);
        let height = area.height as usize;
        let (title, lines, cursor) = match self {
            Overlay::None => return,
            Overlay::Picker(picker) => picker.view(width, height),
            Overlay::Prompt(prompt) => prompt.view(width),
            Overlay::Confirm(confirm) => confirm.view(width),
            Overlay::Select(select) => select.view(width, height),
            Overlay::Help(help) => help.view(width, height),
            Overlay::Image(_) => return,
        };
        frame.render_widget(Clear, area);
        let mut out = Vec::new();
        if !title.is_empty() {
            out.push(TextLine::from(TextSpan::styled(
                format!(" {title}"),
                line::bold(),
            )));
        }
        out.extend(lines);
        frame.render_widget(Paragraph::new(out), area);
        if let Some((x, y)) = cursor {
            frame.set_cursor_position((
                area.x + x.min(area.width.saturating_sub(1)),
                area.y + 1 + y,
            ));
        }
    }
}

enum HelpStep {
    Keep,
    Close,
}

pub(super) struct Help {
    page: usize,
}

impl Help {
    fn key(&mut self, key: KeyEvent) -> HelpStep {
        match key.code {
            KeyCode::Esc | KeyCode::Char('?') | KeyCode::Char('q') => return HelpStep::Close,
            KeyCode::Up | KeyCode::PageUp => self.page = self.page.saturating_sub(1),
            KeyCode::Down | KeyCode::PageDown => self.page += 1,
            KeyCode::Home => self.page = 0,
            _ => {}
        }
        HelpStep::Keep
    }

    fn view(
        &mut self,
        width: usize,
        height: usize,
    ) -> (String, Vec<TextLine<'static>>, Option<(u16, u16)>) {
        let all = help::keys(width);
        let paged = all.len() > height;
        let per = if paged {
            height.saturating_sub(1).max(1)
        } else {
            height.max(1)
        };
        let pages = all.len().div_ceil(per).max(1);
        self.page = self.page.min(pages - 1);
        let start = self.page * per;
        let mut lines: Vec<TextLine<'static>> = all
            .into_iter()
            .skip(start)
            .take(per)
            .map(|line| {
                TextLine::from(
                    line.spans
                        .into_iter()
                        .map(|span| TextSpan::styled(span.text, span.style))
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        if paged {
            lines.push(TextLine::from(TextSpan::styled(
                format!(" {}/{} · ↑↓ more · esc close", self.page + 1, pages),
                line::dim(),
            )));
        }
        (String::new(), lines, None)
    }
}

const PICKER_ROWS: usize = 10;
const PICKER_SHORT: usize = 6;
const PICKER_LABEL: usize = 36;

fn banded(style: Style, selected: bool) -> Style {
    if selected {
        style.patch(line::band())
    } else {
        style
    }
}

fn pad_row(mut line: TextLine<'static>, width: usize, selected: bool) -> TextLine<'static> {
    if selected {
        let used = line.width();
        if used < width {
            line.push_span(TextSpan::styled(" ".repeat(width - used), line::band()));
        }
    }
    line
}

fn pad_right(text: &str, width: usize) -> String {
    let used = line::width(text);
    format!("{text}{}", " ".repeat(width.saturating_sub(used)))
}

/// The rows of a picker or a select: the chosen one on a full band, details in
/// a column aligned to the longest label, and long lists cut to ten rows.
fn list_lines(
    rows: &[(String, String)],
    at: usize,
    width: usize,
    short: bool,
) -> Vec<TextLine<'static>> {
    if rows.is_empty() {
        return vec![TextLine::from(TextSpan::styled(
            "   nothing matches",
            line::dim(),
        ))];
    }
    let count = rows.len().min(PICKER_ROWS);
    let start = at
        .saturating_sub(count / 2)
        .min(rows.len().saturating_sub(count));
    let room = width.saturating_sub(4).max(12);
    let label_max = rows
        .iter()
        .map(|(label, _)| line::width(label))
        .max()
        .unwrap_or(0);
    let detail_max = rows
        .iter()
        .map(|(_, detail)| line::width(detail))
        .max()
        .unwrap_or(0);
    let stacked =
        short && detail_max > 0 && (label_max + 2 + detail_max > room || label_max > PICKER_LABEL);
    let label_w = if stacked || detail_max == 0 {
        label_max.min(room)
    } else {
        label_max.min(room.saturating_sub(14).max(10))
    };
    let detail_w = if stacked {
        0
    } else {
        detail_max.min(room.saturating_sub(label_w + 2))
    };
    let mut out = Vec::new();
    for (pos, (label, detail)) in rows.iter().enumerate().skip(start).take(count) {
        let selected = pos == at;
        let label_style = banded(
            if selected {
                line::accent()
            } else {
                Style::default()
            },
            selected,
        );
        let detail_style = banded(
            if selected {
                line::accent_plain()
            } else {
                line::dim()
            },
            selected,
        );
        let label = line::cut(label, label_w);
        let mut line = TextLine::from(vec![
            TextSpan::styled(
                if selected { " ❯ " } else { "   " },
                banded(line::accent_plain(), selected),
            ),
            TextSpan::styled(pad_right(&label, label_w), label_style),
        ]);
        if detail_w > 0 && !detail.is_empty() {
            let detail = line::cut(detail, detail_w);
            line.push_span(TextSpan::styled("  ", banded(Style::default(), selected)));
            line.push_span(TextSpan::styled(pad_right(&detail, detail_w), detail_style));
        }
        out.push(pad_row(line, width, selected));
        if stacked && !detail.is_empty() {
            let spans = [crate::ui::line::Span::new(detail.clone(), detail_style)];
            for wrapped in line::wrap(&spans, width.saturating_sub(6).max(8), &[], &[]) {
                let mut extra = TextLine::from(TextSpan::styled(
                    "     ",
                    if selected {
                        line::band()
                    } else {
                        Style::default()
                    },
                ));
                for span in wrapped.spans {
                    extra.push_span(TextSpan::styled(span.text, span.style));
                }
                out.push(pad_row(extra, width, selected));
            }
        }
    }
    out
}

fn filter_hint(base: &str, filter: &str) -> String {
    if filter.is_empty() {
        format!("{base} · type to filter")
    } else {
        format!("{base} · filter: {filter}")
    }
}

/// What the picker's key did: nothing, a request, a sub-modal, or leaving.
enum Step {
    Keep,
    Close,
    Request(Request),
    Prompt(Prompt),
    Confirm(Confirm),
    Quit,
}

#[derive(Clone)]
pub(super) struct Picker {
    entries: Vec<Entry>,
    /// Indices into `entries` that match the filter.
    shown: Vec<usize>,
    filter: String,
    at: usize,
    everywhere: bool,
    /// Opened by `rh -r`: canceling it leaves rh.
    startup: bool,
    /// The folder the list is filtered to.
    cwd: PathBuf,
    /// The session the agent is in; it is not offered for resume or delete.
    current: PathBuf,
    /// No session in this folder, but some elsewhere.
    elsewhere: bool,
}

impl Picker {
    fn new(startup: bool, cwd: &Path, current: &Path) -> Self {
        let mut picker = Self {
            entries: Vec::new(),
            shown: Vec::new(),
            filter: String::new(),
            at: 0,
            everywhere: false,
            startup,
            cwd: cwd.to_path_buf(),
            current: current.to_path_buf(),
            elsewhere: false,
        };
        picker.reload();
        picker
    }

    fn reload(&mut self) {
        let base = session::base();
        self.entries = session::list_in(
            &base,
            if self.everywhere {
                None
            } else {
                Some(&self.cwd)
            },
        );
        self.entries.retain(|entry| entry.dir != self.current);
        self.elsewhere = !self.everywhere
            && self.entries.is_empty()
            && session::list_in(&base, None)
                .iter()
                .any(|entry| entry.dir != self.current);
        self.refilter();
    }

    fn refilter(&mut self) {
        let query = self.filter.to_lowercase();
        self.shown = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                query.is_empty()
                    || entry.meta.title.to_lowercase().contains(&query)
                    || entry.meta.id.contains(&query)
                    || entry
                        .meta
                        .cwd
                        .to_string_lossy()
                        .to_lowercase()
                        .contains(&query)
            })
            .map(|(i, _)| i)
            .collect();
        if self.at >= self.shown.len() {
            self.at = self.shown.len().saturating_sub(1);
        }
    }

    fn selected(&self) -> Option<&Entry> {
        self.shown.get(self.at).map(|i| &self.entries[*i])
    }

    fn step(&mut self, step: isize) {
        if self.shown.is_empty() {
            self.at = 0;
            return;
        }
        self.at = (self.at as isize + step).clamp(0, self.shown.len() as isize - 1) as usize;
    }

    fn key(&mut self, key: KeyEvent) -> Step {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => {
                return if self.startup {
                    Step::Quit
                } else {
                    Step::Close
                };
            }
            KeyCode::Char('c') if ctrl => {
                return if self.startup {
                    Step::Quit
                } else {
                    Step::Close
                };
            }
            KeyCode::Enter => {
                if let Some(entry) = self.selected() {
                    return Step::Request(Request::Open(entry.dir.clone()));
                }
            }
            KeyCode::Up => self.step(-1),
            KeyCode::Char('p') if ctrl => self.step(-1),
            KeyCode::Down => self.step(1),
            KeyCode::Char('n') if ctrl => self.step(1),
            KeyCode::PageUp => self.step(-10),
            KeyCode::PageDown => self.step(10),
            KeyCode::Char('a') if ctrl => {
                self.everywhere = !self.everywhere;
                self.reload();
            }
            KeyCode::Char('r') if ctrl => {
                if let Some(entry) = self.selected() {
                    let dir = entry.dir.clone();
                    let mut editor = Editor::default();
                    editor.set_text(&entry.meta.title);
                    return Step::Prompt(Prompt {
                        title: "Rename the session".into(),
                        editor,
                        action: PromptAction::RenameSession(dir),
                        back: Some(self.clone()),
                    });
                }
            }
            KeyCode::Char('d') if ctrl => {
                if let Some(entry) = self.selected() {
                    let title = if entry.meta.title.is_empty() {
                        entry.meta.id.clone()
                    } else {
                        entry.meta.title.clone()
                    };
                    let dir = entry.dir.clone();
                    let trash = crate::ui::format::short_path(&session::base().join(".trash"));
                    return Step::Confirm(Confirm {
                        title: format!("Delete “{title}”?"),
                        question: String::new(),
                        no: "No, keep it".into(),
                        yes: "Yes, delete it".into(),
                        detail: format!("moved to {trash}, from where it can come back"),
                        at: 0,
                        action: ConfirmAction::Delete(dir),
                        back: Some(self.clone()),
                    });
                }
            }
            KeyCode::Backspace => {
                self.filter.pop();
                self.refilter();
            }
            KeyCode::Char(c) if !ctrl && !key.modifiers.contains(KeyModifiers::ALT) => {
                self.filter.push(c);
                self.refilter();
            }
            _ => {}
        }
        Step::Keep
    }

    fn height(&self) -> u16 {
        let rows = self.shown.len().clamp(1, PICKER_ROWS);
        let counter = usize::from(self.shown.len() > PICKER_ROWS);
        let subtitle = usize::from(self.elsewhere || self.everywhere && self.shown.is_empty());
        (1 + subtitle + 1 + rows + counter + 1 + 1) as u16
    }

    fn view(
        &self,
        width: usize,
        height: usize,
    ) -> (String, Vec<TextLine<'static>>, Option<(u16, u16)>) {
        let _ = height;
        let title = if self.everywhere {
            "Resume a session · every folder"
        } else {
            "Resume a session"
        };
        let mut out = Vec::new();
        if self.elsewhere {
            out.push(TextLine::from(TextSpan::styled(
                " None in this folder: ctrl+a shows every folder's.",
                line::dim(),
            )));
        }
        out.push(TextLine::default());
        let full: Vec<(String, String)> = self
            .shown
            .iter()
            .map(|index| {
                let entry = &self.entries[*index];
                let label = if entry.meta.title.is_empty() {
                    "(untitled)".to_string()
                } else {
                    entry.meta.title.clone()
                };
                let detail = format!(
                    "{} · {} · {} · {}",
                    crate::ui::format::short_path(&entry.meta.cwd),
                    entry.meta.model,
                    session::stamp(entry.meta.updated),
                    turns_text(entry.meta.turns)
                );
                (label, detail)
            })
            .collect();
        out.extend(list_lines(
            &full,
            self.at,
            width,
            full.len() <= PICKER_SHORT,
        ));
        if self.shown.len() > PICKER_ROWS {
            out.push(TextLine::from(TextSpan::styled(
                format!("   {} of {}", self.at + 1, self.shown.len()),
                line::dim(),
            )));
        }
        out.push(TextLine::default());
        let keys = if self.everywhere {
            "↑↓ move · enter select · esc cancel · ctrl+a this folder · ctrl+r rename · ctrl+d delete"
        } else {
            "↑↓ move · enter select · esc cancel · ctrl+a every folder · ctrl+r rename · ctrl+d delete"
        };
        let hint = filter_hint(keys, &self.filter);
        out.push(TextLine::from(TextSpan::styled(
            line::cut(&format!(" {hint}"), width),
            line::dim(),
        )));
        (title.to_string(), out, None)
    }
}

enum PromptStep {
    Keep,
    Request(Request),
    Close(Option<Picker>),
}

pub(super) struct Prompt {
    title: String,
    editor: Editor,
    action: PromptAction,
    /// Where Esc goes back to, when the prompt was opened from the picker.
    back: Option<Picker>,
}

enum PromptAction {
    RenameCurrent,
    RenameSession(PathBuf),
}

impl Prompt {
    fn key(&mut self, key: KeyEvent) -> PromptStep {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => return PromptStep::Close(self.back.take()),
            KeyCode::Char('c') | KeyCode::Char('d') if ctrl => {
                return PromptStep::Close(self.back.take());
            }
            KeyCode::Enter => {
                let text = self.editor.text().trim().to_string();
                if text.is_empty() {
                    return PromptStep::Keep;
                }
                return PromptStep::Request(match &self.action {
                    PromptAction::RenameCurrent => Request::RenameCurrent(text),
                    PromptAction::RenameSession(dir) => Request::Rename(dir.clone(), text),
                });
            }
            KeyCode::Backspace => self.editor.backspace(),
            KeyCode::Delete => self.editor.delete(),
            KeyCode::Left => self.editor.left(),
            KeyCode::Right => self.editor.right(),
            KeyCode::Home => self.editor.home(),
            KeyCode::End => self.editor.end(),
            KeyCode::Char('u') if ctrl => self.editor.kill_line(),
            KeyCode::Char(c) if !ctrl && !key.modifiers.contains(KeyModifiers::ALT) => {
                self.editor.insert(c)
            }
            _ => {}
        }
        PromptStep::Keep
    }

    fn view(&self, width: usize) -> (String, Vec<TextLine<'static>>, Option<(u16, u16)>) {
        let text = self.editor.lines.first().cloned().unwrap_or_default();
        let before: String = text.chars().take(self.editor.col).collect();
        let cursor = line::width(&before);
        let scroll = cursor.saturating_sub(width.saturating_sub(3));
        let shown: String = text.chars().skip(scroll).collect();
        let lines = vec![
            TextLine::from(vec![
                TextSpan::styled(" › ", line::accent()),
                TextSpan::styled(line::cut(&shown, width.saturating_sub(3)), line::text()),
            ]),
            TextLine::default(),
            TextLine::from(TextSpan::styled(" enter done · esc cancel", line::dim())),
        ];
        let x = 3 + cursor.saturating_sub(scroll) as u16;
        (self.title.clone(), lines, Some((x, 0)))
    }
}

enum ConfirmStep {
    Keep,
    Request(Request),
    Close(Option<Picker>),
}

pub(super) struct Confirm {
    title: String,
    question: String,
    no: String,
    yes: String,
    detail: String,
    at: usize,
    action: ConfirmAction,
    back: Option<Picker>,
}

enum ConfirmAction {
    Delete(PathBuf),
    Undo { commit: String, label: String },
}

impl Confirm {
    fn key(&mut self, key: KeyEvent) -> ConfirmStep {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => return ConfirmStep::Close(self.back.take()),
            KeyCode::Char('c') | KeyCode::Char('d') if ctrl => {
                return ConfirmStep::Close(self.back.take());
            }
            KeyCode::Up | KeyCode::Down | KeyCode::Tab | KeyCode::BackTab => self.at = 1 - self.at,
            KeyCode::Enter => {
                if self.at == 1 {
                    return ConfirmStep::Request(match &self.action {
                        ConfirmAction::Delete(dir) => Request::Delete(dir.clone()),
                        ConfirmAction::Undo { commit, label } => Request::Undo {
                            commit: commit.clone(),
                            label: label.clone(),
                        },
                    });
                }
                return ConfirmStep::Close(self.back.take());
            }
            _ => {}
        }
        ConfirmStep::Keep
    }

    fn view(&self, width: usize) -> (String, Vec<TextLine<'static>>, Option<(u16, u16)>) {
        let mut lines = Vec::new();
        if !self.question.is_empty() {
            lines.push(TextLine::from(TextSpan::styled(
                format!(" {}", line::cut(&self.question, width.saturating_sub(1))),
                line::dim(),
            )));
        }
        lines.push(TextLine::default());
        let rows = [
            (self.no.clone(), String::new()),
            (self.yes.clone(), self.detail.clone()),
        ];
        lines.extend(list_lines(&rows, self.at, width, true));
        lines.push(TextLine::default());
        lines.push(TextLine::from(TextSpan::styled(
            " ↑↓ move · enter select · esc cancel",
            line::dim(),
        )));
        (self.title.clone(), lines, None)
    }
}

struct SelectRow {
    label: String,
    detail: String,
    value: String,
}

enum SelectAction {
    Model,
    Effort,
    Code {
        which: String,
        blocks: Vec<(String, String)>,
    },
    History,
    Rewind,
}

enum SelectStep {
    Keep,
    Close,
    Request(Request),
}

pub(super) struct Select {
    title: String,
    subtitle: String,
    rows: Vec<SelectRow>,
    shown: Vec<usize>,
    filter: String,
    at: usize,
    filterable: bool,
    allow_typed: bool,
    action: SelectAction,
}

impl Select {
    fn refilter(&mut self) {
        let query = self.filter.trim().to_lowercase();
        self.shown = self
            .rows
            .iter()
            .enumerate()
            .filter(|(_, row)| {
                query.is_empty()
                    || row.label.to_lowercase().contains(&query)
                    || row.value.to_lowercase().contains(&query)
                    || row.detail.to_lowercase().contains(&query)
            })
            .map(|(i, _)| i)
            .collect();
        self.at = 0;
    }

    fn has_typed_row(&self) -> bool {
        let typed = self.filter.trim();
        self.allow_typed && !typed.is_empty() && !self.rows.iter().any(|row| row.value == typed)
    }

    fn total(&self) -> usize {
        self.shown.len() + usize::from(self.has_typed_row())
    }

    fn step(&mut self, step: isize) {
        let total = self.total();
        if total == 0 {
            self.at = 0;
            return;
        }
        self.at = (self.at as isize + step).clamp(0, total as isize - 1) as usize;
    }

    fn chosen(&self) -> Option<&str> {
        if let Some(index) = self.shown.get(self.at) {
            return Some(&self.rows[*index].value);
        }
        self.has_typed_row().then(|| self.filter.trim())
    }

    fn key(&mut self, key: KeyEvent) -> SelectStep {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => return SelectStep::Close,
            KeyCode::Char('c') | KeyCode::Char('d') if ctrl => return SelectStep::Close,
            KeyCode::Enter => {
                let Some(value) = self.chosen().map(str::to_string) else {
                    return SelectStep::Keep;
                };
                let request = match &self.action {
                    SelectAction::Model => Request::SetModel(value),
                    SelectAction::Effort => Request::SetEffort(value),
                    SelectAction::Code { which, blocks } => {
                        let index = value.parse::<usize>().unwrap_or(0);
                        let text = blocks
                            .get(index)
                            .map(|(_, text)| text.clone())
                            .unwrap_or_default();
                        Request::CopyCode {
                            text,
                            which: format!("code block from the {which}"),
                        }
                    }
                    SelectAction::History => Request::InsertText(value),
                    SelectAction::Rewind => match value.parse::<usize>() {
                        Ok(index) => Request::Rewind(index),
                        Err(_) => return SelectStep::Keep,
                    },
                };
                return SelectStep::Request(request);
            }
            KeyCode::Up => self.step(-1),
            KeyCode::Char('p') if ctrl => self.step(-1),
            KeyCode::Down => self.step(1),
            KeyCode::Char('n') if ctrl => self.step(1),
            KeyCode::PageUp => self.step(-10),
            KeyCode::PageDown => self.step(10),
            KeyCode::Backspace if self.filterable => {
                self.filter.pop();
                self.refilter();
            }
            KeyCode::Char('u') if ctrl && self.filterable => {
                self.filter.clear();
                self.refilter();
            }
            KeyCode::Char(c)
                if self.filterable && !ctrl && !key.modifiers.contains(KeyModifiers::ALT) =>
            {
                self.filter.push(c);
                self.refilter();
            }
            _ => {}
        }
        SelectStep::Keep
    }

    fn height(&self) -> u16 {
        let total = self.total();
        let rows = total.clamp(1, PICKER_ROWS);
        let counter = usize::from(total > PICKER_ROWS);
        let subtitle = usize::from(!self.subtitle.is_empty());
        (1 + subtitle + 1 + rows + counter + 1 + 1) as u16
    }

    fn view(
        &self,
        width: usize,
        height: usize,
    ) -> (String, Vec<TextLine<'static>>, Option<(u16, u16)>) {
        let _ = height;
        let mut out = Vec::new();
        if !self.subtitle.is_empty() {
            out.push(TextLine::from(TextSpan::styled(
                line::cut(&self.subtitle, width),
                line::dim(),
            )));
        }
        out.push(TextLine::default());
        let mut rows: Vec<(String, String)> = self
            .shown
            .iter()
            .map(|index| {
                let row = &self.rows[*index];
                (row.label.clone(), row.detail.clone())
            })
            .collect();
        if self.has_typed_row() {
            rows.push((
                format!("Use “{}”", self.filter.trim()),
                "a name the service did not list".to_string(),
            ));
        }
        out.extend(list_lines(
            &rows,
            self.at,
            width,
            self.rows.len() <= PICKER_SHORT,
        ));
        if rows.len() > PICKER_ROWS {
            out.push(TextLine::from(TextSpan::styled(
                format!(
                    "   {} of {}",
                    self.at.saturating_add(1).min(rows.len()),
                    rows.len()
                ),
                line::dim(),
            )));
        }
        out.push(TextLine::default());
        let hint = if self.filterable {
            filter_hint("↑↓ move · enter select · esc cancel", &self.filter)
        } else {
            "↑↓ move · enter select · esc cancel".to_string()
        };
        out.push(TextLine::from(TextSpan::styled(
            line::cut(&format!(" {hint}"), width),
            line::dim(),
        )));
        (self.title.clone(), out, None)
    }
}

fn turns_text(turns: u32) -> String {
    match turns {
        1 => "1 turn".to_string(),
        n => format!("{n} turns"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::Meta;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn key_with(code: KeyCode, modifiers: KeyModifiers) -> KeyEvent {
        KeyEvent::new(code, modifiers)
    }

    fn entry(id: &str, title: &str) -> Entry {
        Entry {
            meta: Meta {
                id: id.into(),
                cwd: PathBuf::from("/work"),
                title: title.into(),
                model: "model".into(),
                created: 10,
                updated: 20,
                turns: 3,
                context: 500,
                usage: Default::default(),
                transcript_sha: String::new(),
                transcript_edit_pending: false,
                ..Default::default()
            },
            dir: PathBuf::from(format!("/sessions/{id}")),
        }
    }

    fn picker(entries: Vec<Entry>) -> Overlay {
        let mut picker = Picker {
            entries,
            shown: Vec::new(),
            filter: String::new(),
            at: 0,
            everywhere: false,
            startup: false,
            cwd: PathBuf::from("/work"),
            current: PathBuf::from("/sessions/current"),
            elsewhere: false,
        };
        picker.refilter();
        Overlay::Picker(picker)
    }

    #[test]
    fn the_picker_filters_and_moves() {
        let overlay = picker(vec![
            entry("a", "alpha"),
            entry("b", "beta"),
            entry("c", "gamma"),
        ]);
        let Overlay::Picker(mut picker) = overlay else {
            panic!()
        };
        assert_eq!(picker.shown, [0, 1, 2]);
        picker.filter = "ga".into();
        picker.refilter();
        assert_eq!(picker.shown, [2]);
        assert_eq!(picker.selected().unwrap().meta.id, "c");
        picker.filter = "WORK".into();
        picker.refilter();
        assert_eq!(picker.shown, [0, 1, 2]);
        picker.filter.clear();
        picker.refilter();
        picker.step(9);
        assert_eq!(picker.at, 2);
        picker.step(-9);
        assert_eq!(picker.at, 0);
    }

    #[test]
    fn picker_enter_opens_the_selected_session() {
        let mut overlay = picker(vec![entry("a", "alpha"), entry("b", "beta")]);
        if let Overlay::Picker(picker) = &mut overlay {
            picker.filter = "beta".into();
            picker.refilter();
        }
        assert!(matches!(
            overlay.key(key(KeyCode::Enter)),
            Outcome::Request(Request::Open(dir)) if dir == Path::new("/sessions/b")
        ));
        assert!(!overlay.is_open());
    }

    #[test]
    fn picker_rename_and_delete_ask_through_modals() {
        let mut overlay = picker(vec![entry("a", "alpha")]);
        assert!(matches!(
            overlay.key(key_with(KeyCode::Char('r'), KeyModifiers::CONTROL)),
            Outcome::None
        ));
        let Overlay::Prompt(prompt) = &overlay else {
            panic!("a rename prompt")
        };
        assert_eq!(prompt.editor.text(), "alpha");
        let Outcome::Request(Request::Rename(dir, title)) = overlay.key(key(KeyCode::Enter)) else {
            panic!("a rename request");
        };
        assert_eq!(
            (dir, title),
            (PathBuf::from("/sessions/a"), "alpha".to_string())
        );

        let mut overlay = picker(vec![entry("a", "alpha")]);
        overlay.key(key_with(KeyCode::Char('d'), KeyModifiers::CONTROL));
        let Overlay::Confirm(confirm) = &overlay else {
            panic!("a delete confirmation")
        };
        assert_eq!(confirm.at, 0);
        overlay.key(key(KeyCode::Down));
        assert!(matches!(
            overlay.key(key(KeyCode::Enter)),
            Outcome::Request(Request::Delete(dir)) if dir == Path::new("/sessions/a")
        ));
    }

    #[test]
    fn escape_returns_from_a_prompt_to_the_picker() {
        let mut overlay = picker(vec![entry("a", "alpha")]);
        overlay.key(key_with(KeyCode::Char('r'), KeyModifiers::CONTROL));
        overlay.key(key(KeyCode::Esc));
        assert!(matches!(overlay, Overlay::Picker(_)));
        overlay.key(key(KeyCode::Esc));
        assert!(!overlay.is_open());
    }

    #[test]
    fn canceling_the_startup_picker_leaves() {
        let mut picker = Picker {
            entries: vec![entry("a", "alpha")],
            shown: Vec::new(),
            filter: String::new(),
            at: 0,
            everywhere: false,
            startup: true,
            cwd: PathBuf::from("/work"),
            current: PathBuf::from("/sessions/current"),
            elsewhere: false,
        };
        picker.refilter();
        let mut overlay = Overlay::Picker(picker);
        assert!(matches!(overlay.key(key(KeyCode::Esc)), Outcome::Quit));

        let mut overlay = self::picker(vec![entry("a", "alpha")]);
        assert!(matches!(overlay.key(key(KeyCode::Esc)), Outcome::None));
        assert!(!overlay.is_open());
    }

    fn text_of(line: &TextLine<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn modals_draw_the_selection_on_a_band_and_put_filter_in_the_hint() {
        let mut overlay = picker(vec![entry("a", "alpha"), entry("b", "beta")]);
        let Overlay::Picker(picker) = &mut overlay else {
            panic!()
        };
        picker.filter = "be".into();
        picker.refilter();
        let (title, lines, _) = picker.view(120, 20);
        assert!(title.contains("Resume a session"));
        let text: String = lines.iter().map(text_of).collect::<Vec<_>>().join("\n");
        assert!(text.contains("filter: be"), "{text}");
        assert!(text.contains("enter select"), "{text}");
        assert!(!text.contains("type to filter"), "{text}");
        let chosen = lines
            .iter()
            .find(|line| text_of(line).contains("beta"))
            .unwrap();
        assert_eq!(chosen.width(), 120, "the selected row fills the width");
        assert!(chosen.spans.iter().all(|span| span.style.bg.is_some()));
    }

    #[test]
    fn rename_and_delete_match_the_shortcut_sheet() {
        let overlay = Overlay::prompt_rename_current("old");
        let Overlay::Prompt(prompt) = &overlay else {
            panic!()
        };
        let (_, lines, cursor) = prompt.view(40);
        assert!(
            text_of(&lines[0]).starts_with(" › old"),
            "{:?}",
            text_of(&lines[0])
        );
        assert!(
            text_of(&lines[2]).contains("enter done"),
            "{:?}",
            text_of(&lines[2])
        );
        assert_eq!(cursor, Some((6, 0)));

        let mut overlay = picker(vec![entry("a", "alpha")]);
        overlay.key(key_with(KeyCode::Char('d'), KeyModifiers::CONTROL));
        let Overlay::Confirm(confirm) = &overlay else {
            panic!("a delete confirmation")
        };
        let (title, lines, _) = confirm.view(60);
        assert_eq!(title, "Delete “alpha”?");
        let text: String = lines.iter().map(text_of).collect::<Vec<_>>().join("\n");
        assert!(text.contains("No, keep it"), "{text}");
        assert!(text.contains("Yes, delete it"), "{text}");
        assert!(text.contains("moved to"), "{text}");
        assert!(text.contains("enter select"), "{text}");
    }

    #[test]
    fn ctrl_c_and_ctrl_d_close_every_modal() {
        let mut select = Overlay::select_models(&["a".into(), "b".into()], "a");
        assert!(matches!(
            select.key(key_with(KeyCode::Char('c'), KeyModifiers::CONTROL)),
            Outcome::None
        ));
        assert!(!select.is_open());
        let mut select = Overlay::select_models(&["a".into(), "b".into()], "a");
        select.key(key_with(KeyCode::Char('d'), KeyModifiers::CONTROL));
        assert!(!select.is_open());
        let mut prompt = Overlay::prompt_rename_current("x");
        prompt.key(key_with(KeyCode::Char('d'), KeyModifiers::CONTROL));
        assert!(!prompt.is_open());
        let mut confirm = Overlay::confirm_undo("x", "abc");
        confirm.key(key_with(KeyCode::Char('c'), KeyModifiers::CONTROL));
        assert!(!confirm.is_open());
    }

    #[test]
    fn a_rename_prompt_takes_typing() {
        let mut overlay = Overlay::prompt_rename_current("old");
        for ch in ['!', '!'] {
            overlay.key(key(KeyCode::Char(ch)));
        }
        let Overlay::Prompt(prompt) = &overlay else {
            panic!()
        };
        assert_eq!(prompt.editor.text(), "old!!");
        assert!(matches!(
            overlay.key(key(KeyCode::Enter)),
            Outcome::Request(Request::RenameCurrent(title)) if title == "old!!"
        ));
    }
    #[test]
    fn model_picker_filters_and_accepts_a_typed_name() {
        let models = vec!["alpha".to_string(), "beta".to_string()];
        let mut overlay = Overlay::select_models(&models, "beta");
        let Overlay::Select(select) = &overlay else {
            panic!("a model picker")
        };
        assert_eq!(select.at, 1);
        overlay.key(key(KeyCode::Up));
        assert!(matches!(
            overlay.key(key(KeyCode::Enter)),
            Outcome::Request(Request::SetModel(model)) if model == "alpha"
        ));

        let mut overlay = Overlay::select_models(&models, "alpha");
        for ch in "custom".chars() {
            overlay.key(key(KeyCode::Char(ch)));
        }
        assert!(matches!(
            overlay.key(key(KeyCode::Enter)),
            Outcome::Request(Request::SetModel(model)) if model == "custom"
        ));
    }

    #[test]
    fn effort_picker_starts_at_the_current_level() {
        let levels = ["low", "medium", "high"];
        let mut overlay = Overlay::select_efforts(&levels, Some("medium"));
        overlay.key(key(KeyCode::Down));
        assert!(matches!(
            overlay.key(key(KeyCode::Enter)),
            Outcome::Request(Request::SetEffort(level)) if level == "high"
        ));
        let mut overlay = Overlay::select_efforts(&levels, None);
        assert!(matches!(overlay.key(key(KeyCode::Esc)), Outcome::None));
        assert!(!overlay.is_open());
    }

    #[test]
    fn code_picker_returns_the_chosen_block() {
        let blocks = vec![
            ("rust".to_string(), "fn main() {}".to_string()),
            (String::new(), "plain text".to_string()),
        ];
        let mut overlay = Overlay::select_code(&blocks, "last reply");
        overlay.key(key(KeyCode::Down));
        assert!(matches!(
            overlay.key(key(KeyCode::Enter)),
            Outcome::Request(Request::CopyCode { text, which })
                if text == "plain text" && which == "code block from the last reply"
        ));
    }

    #[test]
    fn undo_confirmation_defaults_to_keeping_the_files() {
        let mut overlay = Overlay::confirm_undo("fix it", "abc123");
        assert!(matches!(overlay.key(key(KeyCode::Enter)), Outcome::None));
        assert!(!overlay.is_open());

        let mut overlay = Overlay::confirm_undo("fix it", "abc123");
        overlay.key(key(KeyCode::Down));
        assert!(matches!(
            overlay.key(key(KeyCode::Enter)),
            Outcome::Request(Request::Undo { commit, label })
                if commit == "abc123" && label == "fix it"
        ));
    }
}
