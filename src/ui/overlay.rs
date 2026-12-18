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
use crate::ui::input::Editor;
use crate::ui::help;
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
    ListModels,
    CopyCode { text: String, which: String },
    Undo { commit: String, label: String },
    EditContext,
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
                detail: if model == current { "current".into() } else { String::new() },
                value: model.clone(),
            })
            .collect::<Vec<_>>();
        let at = models.iter().position(|model| model == current).unwrap_or(0);
        Overlay::Select(Select {
            title: "Model".into(),
            subtitle: "Used for this session and new ones · type a name the list does not have to use it"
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
                detail: if Some(*level) == current { "current".into() } else { String::new() },
                value: (*level).to_string(),
            })
            .collect::<Vec<_>>();
        let at = current.and_then(|level| levels.iter().position(|l| *l == level)).unwrap_or(0);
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
                    detail: format!("{} · {lines} line{}", if lang.is_empty() { "text" } else { lang }, if lines == 1 { "" } else { "s" }),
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
            action: SelectAction::Code { which: which.to_string(), blocks: blocks.to_vec() },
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
            subtitle: String::new(),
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
            at: 0,
            action: ConfirmAction::Undo { commit: commit.to_string(), label: label.to_string() },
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
            Overlay::Prompt(_) => 5,
            Overlay::Confirm(_) => 8,
            Overlay::Help(_) => max,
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
        };
        frame.render_widget(Clear, area);
        let mut out = vec![TextLine::from(TextSpan::styled(format!(" {title}"), line::bold()))];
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

    fn view(&mut self, width: usize, height: usize) -> (String, Vec<TextLine<'static>>, Option<(u16, u16)>) {
        let all = help::lines(width);
        let per = height.saturating_sub(4).max(4);
        let pages = all.len().div_ceil(per).max(1);
        self.page = self.page.min(pages - 1);
        let start = self.page * per;
        let mut lines: Vec<TextLine<'static>> = all
            .into_iter()
            .skip(start)
            .take(per)
            .map(|line| TextLine::from(line.spans))
            .collect();
        lines.push(TextLine::default());
        if pages > 1 {
            lines.push(TextLine::from(TextSpan::styled(
                format!(" {} of {pages} · ↑↓ more · ? or esc closes", self.page + 1),
                line::dim(),
            )));
        } else {
            lines.push(TextLine::from(TextSpan::styled(
                " ? or esc closes",
                line::dim(),
            )));
        }
        ("Help".to_string(), lines, None)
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
        };
        picker.reload();
        picker
    }

    fn reload(&mut self) {
        let base = session::base();
        self.entries =
            session::list_in(&base, if self.everywhere { None } else { Some(&self.cwd) });
        self.entries.retain(|entry| entry.dir != self.current);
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
                    || entry.meta.cwd.to_string_lossy().to_lowercase().contains(&query)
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
                return if self.startup { Step::Quit } else { Step::Close };
            }
            KeyCode::Char('c') if ctrl => {
                return if self.startup { Step::Quit } else { Step::Close };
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
                    return Step::Confirm(Confirm {
                        title: "Delete a session".into(),
                        question: format!("Delete \"{title}\"?"),
                        no: "No, keep it".into(),
                        yes: "Yes, delete it (moved to .trash)".into(),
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
        let rows = self.shown.len().min(8);
        (rows + 5 + usize::from(self.shown.len() > 8)) as u16
    }

    fn view(&self, width: usize, height: usize) -> (String, Vec<TextLine<'static>>, Option<(u16, u16)>) {
        let counter = usize::from(self.shown.len() > 8);
        let room = height.saturating_sub(5 + counter).max(1);
        let title = if self.everywhere {
            "Resume a session · every folder"
        } else {
            "Resume a session"
        };
        let mut lines = Vec::new();
        let filter = if self.filter.is_empty() {
            TextSpan::styled(" type to filter", line::dim())
        } else {
            TextSpan::styled(line::cut(&format!(" filter: {}", self.filter), width), Style::default())
        };
        lines.push(TextLine::from(filter));
        lines.push(TextLine::default());
        if self.shown.is_empty() {
            let hint = if self.everywhere {
                "   no sessions yet"
            } else {
                "   no earlier sessions here · ctrl+a shows every folder"
            };
            lines.push(TextLine::from(TextSpan::styled(line::cut(hint, width), line::dim())));
        } else {
            let count = self.shown.len().min(room);
            let start = self
                .at
                .saturating_sub(count / 2)
                .min(self.shown.len().saturating_sub(count));
            for (pos, index) in self.shown.iter().enumerate().skip(start).take(count) {
                let entry = &self.entries[*index];
                let selected = pos == self.at;
                let label = if entry.meta.title.is_empty() {
                    "(untitled)".to_string()
                } else {
                    entry.meta.title.clone()
                };
                let label = line::cut(&label, width.saturating_sub(28).max(12));
                let mut line = TextLine::from(vec![
                    TextSpan::styled(if selected { " ❯ " } else { "   " }, line::accent_plain()),
                    TextSpan::styled(
                        label.clone(),
                        if selected { line::accent() } else { Style::default() },
                    ),
                ]);
                let detail = format!(
                    "{} · {} · {} · {}",
                    entry.meta.cwd.display(),
                    entry.meta.model,
                    session::stamp(entry.meta.updated),
                    turns_text(entry.meta.turns)
                );
                let used = 3 + line::width(&label);
                if width > used + 18 {
                    let room = width - used - 2;
                    line.push_span(TextSpan::styled(
                        format!("  {}", line::cut(&detail, room)),
                        line::dim(),
                    ));
                }
                lines.push(line);
            }
        }
        lines.push(TextLine::default());
        let hint = format!(
            " ↑↓ move · enter resume · ctrl+a {} · ctrl+r rename · ctrl+d delete · esc cancel",
            if self.everywhere { "this folder" } else { "every folder" }
        );
        lines.push(TextLine::from(TextSpan::styled(line::cut(&hint, width), line::dim())));
        (title.to_string(), lines, None)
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
            TextLine::from(TextSpan::styled(
                format!(" {}", line::cut(&shown, width.saturating_sub(1))),
                Style::default(),
            )),
            TextLine::default(),
            TextLine::from(TextSpan::styled(" enter save · esc cancel", line::dim())),
        ];
        let x = 1 + cursor.saturating_sub(scroll) as u16;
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
        match key.code {
            KeyCode::Esc => return ConfirmStep::Close(self.back.take()),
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
        let mut lines = vec![
            TextLine::from(TextSpan::styled(
                format!(" {}", line::cut(&self.question, width.saturating_sub(1))),
                Style::default(),
            )),
            TextLine::default(),
        ];
        for (i, label) in [&self.no, &self.yes].iter().enumerate() {
            let selected = self.at == i;
            lines.push(TextLine::from(vec![
                TextSpan::styled(if selected { " ❯ " } else { "   " }, line::accent_plain()),
                TextSpan::styled(
                    line::cut(label, width.saturating_sub(3)),
                    if selected { line::accent() } else { Style::default() },
                ),
            ]));
        }
        lines.push(TextLine::default());
        lines.push(TextLine::from(TextSpan::styled(
            " ↑↓ choose · enter confirm · esc cancel",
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
    Code { which: String, blocks: Vec<(String, String)> },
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
    fn height(&self) -> u16 {
        let mut height = 3; // title, blank line, hint
        if !self.subtitle.is_empty() {
            height += 2;
        }
        if self.filterable {
            height += 2;
        }
        height + self.total().min(8) as u16
    }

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
        self.allow_typed
            && !typed.is_empty()
            && !self.rows.iter().any(|row| row.value == typed)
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
            KeyCode::Enter => {
                let Some(value) = self.chosen().map(str::to_string) else {
                    return SelectStep::Keep;
                };
                let request = match &self.action {
                    SelectAction::Model => Request::SetModel(value),
                    SelectAction::Effort => Request::SetEffort(value),
                    SelectAction::Code { which, blocks } => {
                        let index = value.parse::<usize>().unwrap_or(0);
                        let text = blocks.get(index).map(|(_, text)| text.clone()).unwrap_or_default();
                        Request::CopyCode { text, which: format!("code block from the {which}") }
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
            KeyCode::Char(c) if self.filterable && !ctrl && !key.modifiers.contains(KeyModifiers::ALT) => {
                self.filter.push(c);
                self.refilter();
            }
            _ => {}
        }
        SelectStep::Keep
    }

    fn view(&self, width: usize, height: usize) -> (String, Vec<TextLine<'static>>, Option<(u16, u16)>) {
        let mut fixed = 3; // the title, the blank before the hint, the hint
        if !self.subtitle.is_empty() {
            fixed += 2;
        }
        if self.filterable {
            fixed += 2;
        }
        let room = height.saturating_sub(fixed).max(1);
        let mut lines = Vec::new();
        if !self.subtitle.is_empty() {
            lines.push(TextLine::from(TextSpan::styled(
                line::cut(&self.subtitle, width),
                line::dim(),
            )));
            lines.push(TextLine::default());
        }
        if self.filterable {
            let filter = if self.filter.is_empty() {
                TextSpan::styled(" type to filter or type a name", line::dim())
            } else {
                TextSpan::styled(line::cut(&format!(" filter: {}", self.filter), width), Style::default())
            };
            lines.push(TextLine::from(filter));
            lines.push(TextLine::default());
        }
        let total = self.total();
        if total == 0 {
            lines.push(TextLine::from(TextSpan::styled("   no choices", line::dim())));
        } else {
            let count = total.min(room);
            let start = self.at.saturating_sub(count / 2).min(total.saturating_sub(count));
            for pos in start..start + count {
                let selected = pos == self.at;
                let (label, detail) = if let Some(index) = self.shown.get(pos) {
                    let row = &self.rows[*index];
                    (row.label.clone(), row.detail.clone())
                } else {
                    (
                        format!("Use “{}”", self.filter.trim()),
                        "a name the service did not list".to_string(),
                    )
                };
                let label = line::cut(&label, width.saturating_sub(24).max(12));
                let mut line = TextLine::from(vec![
                    TextSpan::styled(if selected { " ❯ " } else { "   " }, line::accent_plain()),
                    TextSpan::styled(
                        label.clone(),
                        if selected { line::accent() } else { Style::default() },
                    ),
                ]);
                let used = 3 + line::width(&label);
                if !detail.is_empty() && width > used + 12 {
                    line.push_span(TextSpan::styled(
                        format!("  {}", line::cut(&detail, width - used - 2)),
                        line::dim(),
                    ));
                }
                lines.push(line);
            }
        }
        lines.push(TextLine::default());
        let hint = if self.filterable {
            " ↑↓ move · enter choose · esc cancel · typing filters"
        } else {
            " ↑↓ move · enter choose · esc cancel"
        };
        lines.push(TextLine::from(TextSpan::styled(line::cut(hint, width), line::dim())));
        (self.title.clone(), lines, None)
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
        let Overlay::Picker(mut picker) = overlay else { panic!() };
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
        assert!(matches!(overlay.key(key_with(KeyCode::Char('r'), KeyModifiers::CONTROL)), Outcome::None));
        let Overlay::Prompt(prompt) = &overlay else { panic!("a rename prompt") };
        assert_eq!(prompt.editor.text(), "alpha");
        let Outcome::Request(Request::Rename(dir, title)) = overlay.key(key(KeyCode::Enter)) else {
            panic!("a rename request");
        };
        assert_eq!((dir, title), (PathBuf::from("/sessions/a"), "alpha".to_string()));

        let mut overlay = picker(vec![entry("a", "alpha")]);
        overlay.key(key_with(KeyCode::Char('d'), KeyModifiers::CONTROL));
        let Overlay::Confirm(confirm) = &overlay else { panic!("a delete confirmation") };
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
        };
        picker.refilter();
        let mut overlay = Overlay::Picker(picker);
        assert!(matches!(overlay.key(key(KeyCode::Esc)), Outcome::Quit));

        let mut overlay = self::picker(vec![entry("a", "alpha")]);
        assert!(matches!(overlay.key(key(KeyCode::Esc)), Outcome::None));
        assert!(!overlay.is_open());
    }

    #[test]
    fn a_rename_prompt_takes_typing() {
        let mut overlay = Overlay::prompt_rename_current("old");
        for ch in ['!', '!'] {
            overlay.key(key(KeyCode::Char(ch)));
        }
        let Overlay::Prompt(prompt) = &overlay else { panic!() };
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
        let Overlay::Select(select) = &overlay else { panic!("a model picker") };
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
