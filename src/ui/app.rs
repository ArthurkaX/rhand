//! The full-screen TUI's state: the feed, the input, the live part and the
//! footer. Keys, events and drawing are here; the terminal loop is in `tui`.

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::Result;
use crossterm::event::{
    Event as TermEvent, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent,
    MouseEventKind,
};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line as TextLine, Span as TextSpan};
use ratatui::widgets::Paragraph;
use unicode_width::UnicodeWidthChar;

use crate::events::{Event, ToolResult};
use crate::history::{Block as MsgBlock, Msg, Role};
use crate::session::Meta;
use crate::ui::feed::{Feed, Item, NoticeKind, Receipt};
use crate::ui::input::{self, Completion, Editor, History};
use crate::ui::line::{self, LogLine};
use crate::ui::markdown;
use crate::ui::overlay::{Outcome, Overlay, Request};
use crate::ui::repl::{State, Status};

const HELP: &str = "\
**keys**
enter sends · shift-enter or alt-enter adds a line
↑/↓ walks the input history · tab completes `/commands` and `@files`
pgup/pgdn or the wheel scrolls the feed · drag to select and copy
ctrl-c interrupts the turn; twice on an empty input leaves rh · ctrl-d leaves rh

**commands**
`/help` this list · `/clear` clears the feed (the history stays)
`/new` a fresh session · `/resume` picks an earlier one · `/fork` (or `/branch`) copies this one
`/rename <title>` titles this session · `/quit` or `/exit` leaves rh";

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Action {
    None,
    Task(String),
    Interrupt,
    Quit,
}

enum Phase {
    Idle,
    Thinking,
    Writing,
    Running { command: String, started: Instant },
}

struct Menu {
    completion: Completion,
    at: usize,
}

#[derive(Clone, Copy)]
struct Selection {
    anchor: (usize, usize),
    head: (usize, usize),
}

impl Selection {
    fn ordered(self) -> ((usize, usize), (usize, usize)) {
        if self.anchor <= self.head { (self.anchor, self.head) } else { (self.head, self.anchor) }
    }
}

pub struct App {
    model: String,
    effort: Option<String>,
    window: u64,
    context: u64,
    turn: u32,
    title: String,
    feed: Feed,
    input: Editor,
    history: History,
    history_path: PathBuf,
    files: Option<Vec<String>>,
    menu: Option<Menu>,
    queue: VecDeque<String>,
    phase: Phase,
    turn_start: Option<Instant>,
    streamed: usize,
    scroll: usize,
    selection: Option<Selection>,
    status: Status,
    status_state: State,
    flash: Option<(String, Instant)>,
    /// The last percentage the context warning was printed at.
    warned_pct: u64,
    quit: bool,
    ctrl_c: Option<Instant>,
    feed_area: Rect,
    view_start: usize,
    /// The directory of the session the agent is in, so the picker can skip it.
    current_session: PathBuf,
    /// Where the agent works: `@files` and the picker's folder filter use it.
    cwd: PathBuf,
    overlay: Overlay,
    requests: VecDeque<Request>,
}

impl App {
    pub(super) fn new(model: String, effort: Option<String>, window: u64) -> Self {
        let history_path = History::path();
        Self {
            model,
            effort,
            window,
            context: 0,
            turn: 0,
            title: String::new(),
            feed: Feed::default(),
            input: Editor::default(),
            history: History::load(&history_path),
            history_path,
            files: None,
            menu: None,
            queue: VecDeque::new(),
            phase: Phase::Idle,
            turn_start: None,
            streamed: 0,
            scroll: 0,
            selection: None,
            status: Status::new(true),
            status_state: State::Idle,
            flash: None,
            warned_pct: 0,
            quit: false,
            ctrl_c: None,
            feed_area: Rect::default(),
            view_start: 0,
            current_session: PathBuf::new(),
            cwd: PathBuf::new(),
            overlay: Overlay::None,
            requests: VecDeque::new(),
        }
    }

    fn busy(&self) -> bool {
        self.turn_start.is_some()
    }

    pub(super) fn announce_idle(&mut self) {
        self.status.set(State::Idle);
        self.status_state = State::Idle;
    }

    pub(super) fn wants_quit(&self) -> bool {
        self.quit
    }

    pub(super) fn request_quit(&mut self) {
        self.quit = true;
    }

    pub(super) fn next_queued(&mut self) -> Option<String> {
        self.queue.pop_front()
    }

    pub(super) fn animating(&self) -> bool {
        self.flash_active() || self.selection.is_some()
    }

    /// Points the footer at a session (used at startup and after switch).
    pub(super) fn attach(&mut self, dir: &Path, meta: &Meta) {
        self.current_session = dir.to_path_buf();
        self.cwd = meta.cwd.clone();
        self.context = meta.context;
        self.turn = meta.turns;
        self.title = meta.title.clone();
        self.warned_pct = 0;
        self.queue.clear();
        self.menu = None;
        self.selection = None;
        self.input.clear();
        self.scroll = 0;
    }

    /// Shows a session: clears the feed and replays its history.
    pub(super) fn load(&mut self, dir: &Path, meta: &Meta, history: &[Msg]) {
        self.feed.clear();
        self.attach(dir, meta);
        self.replay(history);
    }

    /// Draws a provider history the way it happened: tasks, answers, tools.
    pub(super) fn replay(&mut self, history: &[Msg]) {
        let mut pending: HashMap<String, (String, bool)> = HashMap::new();
        for msg in history {
            for block in &msg.blocks {
                match block {
                    MsgBlock::Text(text) => match msg.role {
                        Role::User => {
                            if text.starts_with("[meter] ")
                                || text.starts_with("Your last reply was cut off")
                            {
                                continue;
                            }
                            if text.starts_with("Summary of the work so far:") {
                                self.notice("context compacted");
                                continue;
                            }
                            self.feed.push(Item::User(text.clone()));
                        }
                        Role::Assistant => {
                            if !text.trim().is_empty() {
                                self.feed.push(Item::Assistant { text: text.clone(), done: true });
                            }
                        }
                    },
                    MsgBlock::Thinking(value) => {
                        if let Some(text) = value.get("thinking").and_then(|v| v.as_str())
                            && let Some(title) = markdown::thinking_title(text)
                        {
                            self.feed.thinking(title);
                        }
                    }
                    MsgBlock::ToolUse { id, input, .. } => {
                        let command =
                            input.get("command").and_then(|v| v.as_str()).unwrap_or("").to_string();
                        let detach = input.get("detach").and_then(|v| v.as_bool()).unwrap_or(false);
                        pending.insert(id.clone(), (command, detach));
                    }
                    MsgBlock::ToolResult { id, n, content, is_error } => {
                        let (command, detach) = pending.remove(id).unwrap_or_default();
                        let result = tool_result(content, *n, *is_error);
                        self.feed.start_tool(*n, command, detach);
                        self.feed.finish_tool(*n, result);
                    }
                }
            }
        }
    }

    /// One warning when the context passes 85%, again only after it grows.
    fn warn_context(&mut self) {
        if self.window == 0 {
            return;
        }
        let pct = self.context.saturating_mul(100) / self.window;
        if pct >= 85 && pct > self.warned_pct {
            self.warned_pct = pct;
            self.feed.push(Item::Notice {
                text: format!(
                    "The context is {pct}% full. The model sees this too and can trim its transcript."
                ),
                kind: NoticeKind::Warn,
            });
        }
    }

    pub(super) fn next_request(&mut self) -> Option<Request> {
        self.requests.pop_front()
    }

    fn notice(&mut self, text: impl Into<String>) {
        self.feed
            .push(Item::Notice { text: text.into(), kind: NoticeKind::Note });
    }

    /// Feedback from the event loop after a session change.
    pub(super) fn notify(&mut self, text: impl Into<String>) {
        self.flash(text);
    }

    pub(super) fn set_cwd(&mut self, cwd: &Path) {
        if self.cwd != cwd {
            self.cwd = cwd.to_path_buf();
            self.files = None;
        }
    }

    pub(super) fn set_title(&mut self, title: &str) {
        self.title = title.to_string();
    }

    pub(super) fn show_error(&mut self, text: impl Into<String>) {
        self.feed
            .push(Item::Notice { text: text.into(), kind: NoticeKind::Warn });
    }

    pub(super) fn open_picker(&mut self, startup: bool) {
        self.overlay = Overlay::picker(startup, &self.cwd, &self.current_session);
    }

    pub(super) fn set_status(&mut self, state: State) {
        if self.status_state != state {
            self.status.set(state);
            self.status_state = state;
        }
    }

    fn flash(&mut self, text: impl Into<String>) {
        self.flash = Some((text.into(), Instant::now() + Duration::from_secs(4)));
    }

    pub(super) fn begin_turn(&mut self, task: &str) {
        self.turn_start = Some(Instant::now());
        self.streamed = 0;
        self.phase = Phase::Thinking;
        self.feed.push(Item::User(task.to_string()));
        self.scroll = 0;
        self.selection = None;
        self.set_status(State::Working);
    }

    pub(super) fn end_turn(&mut self, outcome: &TurnOutcome) {
        let elapsed = self.turn_start.map(|start| start.elapsed()).unwrap_or_default();
        self.turn_start = None;
        self.phase = Phase::Idle;
        self.streamed = 0;
        self.files = None;
        // An interrupted or failed reply must not be extended by the next one.
        self.feed.end_text();
        let receipt = match outcome {
            TurnOutcome::Done(Ok(_)) => {
                self.set_status(State::Done);
                Receipt::Success
            }
            TurnOutcome::Done(Err(e)) => {
                self.set_status(State::Error);
                Receipt::Error(format!("{e:#}"))
            }
            TurnOutcome::Interrupted => {
                self.set_status(State::Idle);
                Receipt::Interrupted
            }
        };
        self.feed.push(Item::Receipt { receipt, elapsed });
    }

    pub(super) fn on_event(&mut self, event: Event) {
        match event {
            Event::Startup { tokens, model: _, session } => self.notice(format!(
                "prompt + tool schema ≈ {tokens} tokens · session {}",
                session.display()
            )),
            Event::Text(text) => {
                self.streamed += text.chars().count();
                self.feed.append_text(&text);
                if matches!(self.phase, Phase::Thinking) {
                    self.phase = Phase::Writing;
                }
            }
            Event::TextEnd => self.feed.end_text(),
            Event::Thinking(text) => {
                if let Some(title) = markdown::thinking_title(&text) {
                    self.feed.thinking(title);
                }
            }
            Event::ToolStart { n, command, detach } => {
                self.phase = Phase::Running { command: command.clone(), started: Instant::now() };
                // A detached job gets its own line when it starts; it never finishes.
                if !detach {
                    self.feed.start_tool(n, command, detach);
                }
            }
            Event::ToolDone(result) => {
                if !self.feed.finish_tool(result.n, result.clone()) {
                    self.show_error(result.head);
                }
                self.phase = Phase::Thinking;
            }
            Event::Detached { n, job, pid, log } => {
                self.feed.push(Item::Detached { n, job, pid, log });
                self.phase = Phase::Thinking;
            }
            Event::Prune { n, report } => self.feed.push(Item::Prune { n, report }),
            Event::Compacting { .. } => {}
            Event::Compacted { before, after, .. } => self.feed.push(Item::Notice {
                text: format!(
                    "Context nearly full, compacted as a fallback: {before} → ~{after} tokens; original transcript archived"
                ),
                kind: NoticeKind::Note,
            }),
            Event::Meter(meter) => {
                self.context = meter.context;
                if meter.window > 0 {
                    self.window = meter.window;
                }
                self.turn = meter.turn;
                self.phase = Phase::Thinking;
                self.warn_context();
            }
            Event::Notice(text) => self.notice(text),
        }
    }

    pub(super) fn on_term(&mut self, event: TermEvent) -> Action {
        match event {
            TermEvent::Key(key) => self.on_key(key),
            TermEvent::Mouse(mouse) => {
                self.on_mouse(mouse);
                Action::None
            }
            TermEvent::Paste(text) => {
                self.input.insert_str(&text);
                self.refresh_menu();
                Action::None
            }
            _ => Action::None,
        }
    }

    fn on_key(&mut self, key: KeyEvent) -> Action {
        if key.kind == KeyEventKind::Release {
            return Action::None;
        }
        if self.overlay.is_open() {
            return self.overlay_key(key);
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);

        if ctrl && key.code == KeyCode::Char('c') {
            if self.busy() {
                return Action::Interrupt;
            }
            if !self.input.is_blank() {
                self.input.clear();
                self.menu = None;
                self.ctrl_c = None;
                return Action::None;
            }
            if self.ctrl_c.is_some_and(|at| at.elapsed() < Duration::from_secs(2)) {
                return Action::Quit;
            }
            self.ctrl_c = Some(Instant::now());
            self.flash("ctrl-c again to leave");
            return Action::None;
        }
        if ctrl && key.code == KeyCode::Char('d') {
            return Action::Quit;
        }
        self.ctrl_c = None;

        if key.code == KeyCode::Esc {
            self.menu = None;
            return Action::None;
        }
        if key.code == KeyCode::Tab {
            if self.menu.is_some() {
                self.accept_menu();
            } else if input::complete(self.input.line(), self.input.col, self.files.as_deref().unwrap_or(&[]))
                .is_some()
            {
                self.refresh_menu();
            } else {
                self.input.insert_str("    ");
            }
            return Action::None;
        }
        if key.code == KeyCode::BackTab {
            return Action::None;
        }
        if key.code == KeyCode::Up && self.menu.is_some() {
            self.move_menu(-1);
            return Action::None;
        }
        if key.code == KeyCode::Down && self.menu.is_some() {
            self.move_menu(1);
            return Action::None;
        }

        match key.code {
            KeyCode::Enter => {
                if self.menu.is_some() {
                    if self.menu_exact() {
                        return self.submit();
                    }
                    self.accept_menu();
                } else if shift || alt {
                    self.input.insert('\n');
                    self.refresh_menu();
                } else {
                    return self.submit();
                }
            }
            KeyCode::Char('j') if ctrl => {
                self.input.insert('\n');
                self.refresh_menu();
            }
            KeyCode::Char('w') if ctrl => {
                self.input.delete_word();
                self.refresh_menu();
            }
            KeyCode::Char('u') if ctrl => {
                self.input.kill_line();
                self.refresh_menu();
            }
            KeyCode::Char('o') if ctrl => {
                let expanded = self.feed.toggle_expanded();
                self.flash(if expanded { "every command and its output" } else { "summaries" });
            }
            KeyCode::Char('a') if ctrl => self.input.home(),
            KeyCode::Char('e') if ctrl => self.input.end(),
            KeyCode::Char(c) if !ctrl && !alt => {
                self.input.insert(c);
                self.refresh_menu();
            }
            KeyCode::Backspace => {
                self.input.backspace();
                self.refresh_menu();
            }
            KeyCode::Delete => {
                self.input.delete();
                self.refresh_menu();
            }
            KeyCode::Left => self.input.left(),
            KeyCode::Right => self.input.right(),
            KeyCode::Home => self.input.home(),
            KeyCode::End => self.input.end(),
            KeyCode::Up => {
                if self.input.row > 0 {
                    self.input.up();
                } else if let Some(text) = self.history.prev(&self.input.text()) {
                    self.input.set_text(&text);
                }
            }
            KeyCode::Down => {
                if self.input.row + 1 < self.input.lines.len() {
                    self.input.down();
                } else if let Some(text) = self.history.next() {
                    self.input.set_text(&text);
                }
            }
            KeyCode::PageUp => self.scroll_up(10),
            KeyCode::PageDown => self.scroll_down(10),
            _ => {}
        }
        Action::None
    }

    fn overlay_key(&mut self, key: KeyEvent) -> Action {
        match self.overlay.key(key) {
            Outcome::None => Action::None,
            Outcome::Quit => Action::Quit,
            Outcome::Request(request) => {
                self.requests.push_back(request);
                Action::None
            }
        }
    }

    fn submit(&mut self) -> Action {
        let text = self.input.text();
        if text.trim().is_empty() {
            self.input.clear();
            self.menu = None;
            return Action::None;
        }
        self.input.clear();
        self.menu = None;
        self.history.push(&text);
        self.history.reset();
        if let Err(e) = self.history.save(&self.history_path) {
            self.flash(format!("input history: {e}"));
        }
        if let Some(rest) = text.strip_prefix('/') {
            let (name, arg) = match rest.split_once(char::is_whitespace) {
                Some((name, arg)) => (name, arg.trim()),
                None => (rest, ""),
            };
            let session_command = matches!(name, "new" | "fork" | "branch" | "resume" | "rename");
            if session_command && self.busy() {
                self.flash("interrupt the turn before switching sessions");
                return Action::None;
            }
            self.feed.push(Item::Command(text.trim().to_string()));
            match name {
                "quit" | "exit" => return Action::Quit,
                "help" => self.feed.push(Item::Local(HELP.into())),
                "clear" => {
                    self.feed.clear();
                    self.scroll = 0;
                }
                "new" => self.requests.push_back(Request::New),
                "fork" | "branch" => self.requests.push_back(Request::Fork),
                "resume" => self.open_picker(false),
                "rename" if arg.is_empty() => {
                    self.overlay = Overlay::prompt_rename_current(&self.title);
                }
                "rename" => self.requests.push_back(Request::RenameCurrent(arg.to_string())),
                other => {
                    self.feed.push(Item::Notice {
                        text: format!(
                            "No command /{other}. /help lists them; a space first sends it to the model."
                        ),
                        kind: NoticeKind::Warn,
                    });
                    self.input.set_text(&text);
                }
            }
            return Action::None;
        }
        if self.busy() {
            self.queue.push_back(text);
            self.flash("queued · it goes at the next step");
            return Action::None;
        }
        Action::Task(text)
    }

    fn refresh_menu(&mut self) {
        if self.input.line().contains('@') && self.files.is_none() {
            self.files = Some(input::list_files(&self.cwd));
        }
        let files = self.files.as_deref().unwrap_or(&[]);
        let completion = input::complete(self.input.line(), self.input.col, files);
        self.menu = completion.map(|completion| Menu { completion, at: 0 });
    }

    /// True when what is typed already is the selected completion (`/exit`, not `/e`).
    fn menu_exact(&self) -> bool {
        let Some(menu) = &self.menu else {
            return false;
        };
        let Some(item) = menu.completion.items.get(menu.at) else {
            return false;
        };
        let typed: String = self
            .input
            .line()
            .chars()
            .skip(menu.completion.start)
            .take(menu.completion.end.saturating_sub(menu.completion.start))
            .collect();
        typed.trim_end() == item.insert.trim_end()
    }

    fn flash_active(&self) -> bool {
        self.flash.as_ref().is_some_and(|(_, until)| Instant::now() < *until)
    }

    fn move_menu(&mut self, step: isize) {
        if let Some(menu) = &mut self.menu {
            let len = menu.completion.items.len();
            if len > 0 {
                menu.at = (menu.at as isize + step).rem_euclid(len as isize) as usize;
            }
        }
    }

    fn accept_menu(&mut self) {
        let Some(menu) = self.menu.take() else {
            return;
        };
        let Some(item) = menu.completion.items.get(menu.at).cloned() else {
            return;
        };
        self.input.replace_range(menu.completion.start, menu.completion.end, &item.insert);
        self.menu = None;
    }

    fn scroll_up(&mut self, n: usize) {
        self.scroll = self.scroll.saturating_add(n);
    }

    fn scroll_down(&mut self, n: usize) {
        self.scroll = self.scroll.saturating_sub(n);
    }

    fn on_mouse(&mut self, mouse: MouseEvent) {
        match mouse.kind {
            MouseEventKind::ScrollUp => self.scroll_up(3),
            MouseEventKind::ScrollDown => self.scroll_down(3),
            MouseEventKind::Down(MouseButton::Left) => {
                if let Some(point) = self.feed_point(mouse.column, mouse.row) {
                    self.selection = Some(Selection { anchor: point, head: point });
                }
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                if let Some(point) = self.feed_point(mouse.column, mouse.row)
                    && let Some(selection) = &mut self.selection
                {
                    selection.head = point;
                }
            }
            MouseEventKind::Up(MouseButton::Left) => {
                if let Some(selection) = self.selection.take()
                    && selection.anchor != selection.head
                {
                    self.copy_selection(selection);
                }
            }
            _ => {}
        }
    }

    fn feed_point(&self, column: u16, row: u16) -> Option<(usize, usize)> {
        let area = self.feed_area;
        if column < area.x
            || column >= area.x + area.width
            || row < area.y
            || row >= area.y + area.height
        {
            return None;
        }
        let index = self.view_start + (row - area.y) as usize;
        Some((index, (column - area.x) as usize))
    }

    fn copy_selection(&mut self, selection: Selection) {
        let ((first, start), (last, end)) = selection.ordered();
        let width = self.feed_area.width as usize;
        let lines = self.feed.lines(width.max(16));
        if lines.is_empty() {
            return;
        }
        let last = last.min(lines.len() - 1);
        let mut parts = Vec::new();
        for (i, line) in lines.iter().enumerate().take(last + 1).skip(first) {
            let text = if i == first && i == last {
                line.slice(start, end)
            } else if i == first {
                line.slice(start, usize::MAX)
            } else if i == last {
                line.slice(0, end)
            } else {
                line.slice(0, usize::MAX)
            };
            parts.push(text);
        }
        let text = parts.join("\n");
        let text = text.trim_end().to_string();
        if text.is_empty() {
            return;
        }
        copy_to_clipboard(&text);
        self.flash(format!("copied {} chars", text.chars().count()));
    }

    pub(super) fn render(&mut self, frame: &mut Frame) {
        let area = frame.area();
        let width = area.width as usize;
        if area.height < 6 || width < 20 {
            frame.render_widget(Paragraph::new("rh: the terminal is too small"), area);
            return;
        }

        let input_h = self.input.lines.len().clamp(1, 6) as u16;
        let activity_h = (1 + self.queue.len().min(2)) as u16;
        let menu_h = self.menu_height();
        let rows = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(activity_h),
            Constraint::Length(menu_h),
            Constraint::Length(1),
            Constraint::Length(input_h),
            Constraint::Length(1),
            Constraint::Length(1),
        ])
        .split(area);

        self.feed_area = rows[0];
        let text = self.visible_feed(width);
        frame.render_widget(Paragraph::new(text), rows[0]);

        if activity_h > 0 {
            let lines = self.activity(area.width as usize);
            frame.render_widget(Paragraph::new(lines), rows[1]);
        }

        if menu_h > 0 {
            let lines = self.menu_lines(area.width as usize);
            frame.render_widget(Paragraph::new(lines), rows[2]);
        }

        let rule = TextLine::from(TextSpan::styled("─".repeat(width), line::rule()));
        frame.render_widget(Paragraph::new(rule.clone()), rows[3]);

        self.render_input(frame, rows[4]);

        frame.render_widget(Paragraph::new(rule), rows[5]);

        let footer = self.footer(area.width as usize);
        frame.render_widget(Paragraph::new(footer), rows[6]);

        if self.overlay.is_open() {
            self.overlay.render(frame, area);
        }
    }

    fn visible_feed(&mut self, width: usize) -> Vec<TextLine<'static>> {
        let height = self.feed_area.height as usize;
        let selection = self.selection.map(Selection::ordered);
        let lines = self.feed.lines(width);
        let total = lines.len();
        self.scroll = self.scroll.min(total.saturating_sub(height));
        let start = total.saturating_sub(height + self.scroll);
        self.view_start = start;
        let end = (start + height).min(total);
        lines[start..end]
            .iter()
            .enumerate()
            .map(|(offset, line)| to_text_line(line, selection, start + offset))
            .collect()
    }

    fn render_input(&mut self, frame: &mut Frame, area: Rect) {
        let width = area.width as usize;
        let avail = width.saturating_sub(2).max(1);
        let from = self.input.row.saturating_sub(area.height as usize - 1);
        let mut lines = Vec::new();
        for (offset, text) in self.input.lines.iter().enumerate().skip(from).take(area.height as usize) {
            let prefix = if offset == 0 {
                TextSpan::styled("❯ ", line::accent())
            } else {
                TextSpan::styled("  ", Style::default())
            };
            let mut row = TextLine::from(prefix);
            if offset == self.input.row {
                let before: String = text.chars().take(self.input.col).collect();
                let cursor_cells = line::width(&before);
                let scroll = cursor_cells.saturating_sub(avail.saturating_sub(1));
                let shown: String = text.chars().skip(scroll).take(avail + 1).collect();
                row.push_span(TextSpan::raw(shown));
            } else {
                let shown: String = text.chars().take(avail + 1).collect();
                row.push_span(TextSpan::raw(shown));
            }
            lines.push(row);
        }
        frame.render_widget(Paragraph::new(lines), area);

        let before: String = self.input.line().chars().take(self.input.col).collect();
        let cursor_cells = line::width(&before);
        let scroll = cursor_cells.saturating_sub(avail.saturating_sub(1));
        let x = area.x + 2 + (cursor_cells - scroll) as u16;
        let y = area.y + (self.input.row - from) as u16;
        if x < area.x + area.width && !self.overlay.is_open() {
            frame.set_cursor_position((x, y));
        }
    }

    fn menu_height(&self) -> u16 {
        self.menu
            .as_ref()
            .map(|m| m.completion.items.len().min(6) as u16)
            .unwrap_or(0)
    }

    fn menu_lines(&self, width: usize) -> Vec<TextLine<'static>> {
        let Some(menu) = &self.menu else {
            return Vec::new();
        };
        let label_w = menu
            .completion
            .items
            .iter()
            .map(|i| line::width(&i.label))
            .max()
            .unwrap_or(0)
            .min(36);
        menu.completion
            .items
            .iter()
            .take(6)
            .enumerate()
            .map(|(i, item)| {
                let selected = i == menu.at;
                let mut line = TextLine::from(TextSpan::styled(
                    if selected { " ❯ " } else { "   " },
                    line::accent_plain(),
                ));
                let label = line::cut(&item.label, label_w.max(8));
                let label_style = if selected { line::accent() } else { Style::default() };
                line.push_span(TextSpan::styled(label.clone(), label_style));
                if !item.desc.is_empty() {
                    let pad = label_w.saturating_sub(line::width(&label)) + 2;
                    let room = width.saturating_sub(3 + label_w + 2 + 2);
                    if room > 8 {
                        line.push_span(TextSpan::styled(" ".repeat(pad), Style::default()));
                        line.push_span(TextSpan::styled(
                            line::cut(&item.desc, room),
                            if selected { line::accent_plain() } else { line::dim() },
                        ));
                    }
                }
                line
            })
            .collect()
    }

    fn activity(&self, width: usize) -> Vec<TextLine<'static>> {
        const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        let elapsed = self.turn_start.map(|t| t.elapsed()).unwrap_or_default();
        let frame = FRAMES[(elapsed.as_millis() / 90) as usize % FRAMES.len()];
        let pulse = if self.busy() { frame } else { "○" };
        let (doing, style) = match &self.phase {
            Phase::Running { command, started } => {
                let first = command.lines().next().unwrap_or("");
                (
                    format!(
                        "Running $ {} {:.0}s",
                        line::cut(first, width.saturating_sub(40)),
                        started.elapsed().as_secs_f64()
                    ),
                    Style::default(),
                )
            }
            Phase::Writing => ("Writing…".to_string(), Style::default()),
            Phase::Thinking => ("Thinking…".to_string(), line::dim()),
            Phase::Idle => ("Ready".to_string(), line::dim()),
        };
        let mut tail = String::new();
        if self.busy() {
            tail.push_str(&format!("{}s", elapsed.as_secs()));
            let tokens = self.streamed / 4;
            if tokens > 0 {
                tail.push_str(&format!(" · ↓ {tokens} tokens"));
            }
            tail.push_str(" · ctrl-c to interrupt");
        }

        let mut line = TextLine::from(TextSpan::styled(format!(" {pulse} "), line::accent_plain()));
        let room = width.saturating_sub(1 + 3 + tail.chars().count() + 2);
        line.push_span(TextSpan::styled(line::cut(&doing, room.max(8)), style));
        line.push_span(TextSpan::styled(tail, line::dim()));

        let mut lines = vec![line];
        for queued in self.queue.iter().take(2) {
            let first = queued.lines().next().unwrap_or("");
            lines.push(TextLine::from(vec![
                TextSpan::styled(" ↳ ", line::accent_plain()),
                TextSpan::styled(line::cut(first, width.saturating_sub(24)), line::dim()),
                TextSpan::styled(" · queued", line::dim()),
            ]));
        }
        lines
    }

    fn footer(&self, width: usize) -> TextLine<'static> {
        let mut left = format!(" {}", self.model);
        if let Some(effort) = &self.effort
            && !effort.is_empty()
        {
            left.push_str(&format!(" · {effort}"));
        }
        let percent = if self.window > 0 {
            (self.context as f64 / self.window as f64 * 100.0).round() as u64
        } else {
            0
        };
        let bar = self.bar(width.min(14));
        let mut right = String::new();
        if self.context > 0 {
            right.push_str(&format!(
                "context {}/{} {bar} {percent}%",
                crate::meter::human(self.context),
                crate::meter::human(self.window)
            ));
        } else if self.window > 0 {
            right.push_str(&format!("context 0/{}", crate::meter::human(self.window)));
        }
        if self.turn > 0 {
            if !right.is_empty() {
                right.push_str(" · ");
            }
            right.push_str(&format!("turn {}", self.turn));
        }
        let hint = match &self.flash {
            Some((text, until)) if Instant::now() < *until => text.clone(),
            _ if self.busy() => "enter queues a message · ctrl-c stops".to_string(),
            _ => "/help for shortcuts".to_string(),
        };

        let left_w = line::width(&left);
        let right_w = line::width(&right);
        let hint_w = line::width(&hint);
        if left_w + right_w + 2 > width {
            return TextLine::from(TextSpan::styled(line::cut(&left, width), line::dim()));
        }
        let with_hint = !hint.is_empty() && left_w + right_w + hint_w + 4 <= width;
        let reserved = if with_hint { hint_w + 2 } else { 0 };
        let pad = width.saturating_sub(left_w + right_w + reserved).max(1);
        let mut spans = vec![
            TextSpan::styled(left, line::dim()),
            TextSpan::styled(" ".repeat(pad), Style::default()),
            TextSpan::styled(right, line::dim()),
        ];
        if with_hint {
            spans.push(TextSpan::styled(format!("  {hint}"), line::dim()));
        }
        TextLine::from(spans)
    }

    fn bar(&self, cells: usize) -> String {
        let level = if self.window > 0 {
            (self.context as f64 / self.window as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let filled = (level * cells as f64).round() as usize;
        format!(
            "▕{}{}▏",
            "█".repeat(filled.min(cells)),
            "░".repeat(cells.saturating_sub(filled))
        )
    }
}


/// Rebuilds what the feed needs from a stored tool result: its header, exit,
/// output and the markers the agent appends (full output, timeout, prune).
fn tool_result(content: &str, n: u32, is_error: bool) -> ToolResult {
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
    let output = if lines.len() > 1 { lines[1..].join("\n") } else { String::new() };
    let rest = head.strip_prefix(&format!("#{n} ")).unwrap_or(&head);
    let error = (is_error
        || rest.contains("failed to run")
        || rest.contains("invalid bash input")
        || rest.contains("command is empty")
        || rest.contains("detach failed"))
    .then(|| rest.to_string());
    let (exit, timeout_word) = match rest.strip_prefix("exit=") {
        Some(code) => (code.split_whitespace().next().and_then(|c| c.parse::<i32>().ok()), false),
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

#[derive(Debug)]
pub(super) enum TurnOutcome {
    Done(Result<String>),
    Interrupted,
}

fn to_text_line(line: &LogLine, selection: Option<((usize, usize), (usize, usize))>, index: usize) -> TextLine<'static> {
    let mut spans = Vec::new();
    let mut run = String::new();
    let mut run_style = Style::default();
    let mut run_selected = false;
    let mut col = 0usize;
    for span in &line.spans {
        for ch in span.text.chars() {
            let w = ch.width().unwrap_or(0);
            let selected = selection.is_some_and(|range| selected_cell(index, col, w, range));
            if !run.is_empty() && (selected != run_selected || span.style != run_style) {
                let style = if run_selected { run_style.add_modifier(Modifier::REVERSED) } else { run_style };
                spans.push(TextSpan::styled(std::mem::take(&mut run), style));
            }
            run_selected = selected;
            run_style = span.style;
            run.push(ch);
            col += w;
        }
    }
    if !run.is_empty() {
        let style = if run_selected { run_style.add_modifier(Modifier::REVERSED) } else { run_style };
        spans.push(TextSpan::styled(run, style));
    }
    TextLine::from(spans)
}

fn selected_cell(index: usize, col: usize, width: usize, range: ((usize, usize), (usize, usize))) -> bool {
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

fn copy_to_clipboard(text: &str) {
    let mut out = std::io::stdout().lock();
    let _ = write!(out, "\x1b]52;c;{}\x07", base64(text.as_bytes()));
    let _ = out.flush();
    let text = text.to_string();
    std::thread::spawn(move || {
        let Ok(mut child) = std::process::Command::new("wl-copy")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        else {
            return;
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(text.as_bytes());
        }
        let _ = child.wait();
    });
}

fn base64(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        out.push(ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(ALPHABET[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { ALPHABET[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { ALPHABET[n as usize & 63] as char } else { '=' });
    }
    out
}


#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    #[test]
    fn base64_matches_the_rfc_examples() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foob"), "Zm9vYg==");
        assert_eq!(base64("привет".as_bytes()), "0L/RgNC40LLQtdGC");
    }

    #[test]
    fn selection_covers_partial_first_and_last_lines() {
        let range = ((1, 4), (3, 2));
        assert!(!selected_cell(0, 0, 1, range));
        assert!(selected_cell(1, 4, 1, range));
        assert!(selected_cell(2, 0, 1, range));
        assert!(selected_cell(3, 1, 1, range));
        assert!(!selected_cell(3, 2, 1, range));
        assert!(!selected_cell(2, 0, 1, ((2, 0), (2, 0))));
    }

    #[test]
    fn footer_keeps_the_model_and_the_turn() {
        let mut app = App::new("test-model".into(), Some("high".into()), 1_000_000);
        app.context = 23_400;
        app.turn = 5;
        let text: String = app.footer(100).spans.iter().map(|s| s.content.to_string()).collect();
        assert!(text.contains("test-model"), "{text}");
        assert!(text.contains("23.4k/1M"), "{text}");
        assert!(text.contains("turn 5"), "{text}");
        assert!(text.contains("2%"), "{text}");
    }

    fn screen_text(terminal: &Terminal<TestBackend>) -> Vec<String> {
        let buffer = terminal.backend().buffer();
        let width = buffer.area.width as usize;
        buffer
            .content
            .chunks(width)
            .map(|row| row.iter().map(|c| c.symbol()).collect::<String>())
            .collect()
    }

    #[test]
    fn renders_the_feed_the_input_and_the_footer() {
        let mut app = App::new("test-model".into(), None, 128_000);
        app.on_event(Event::Startup {
            tokens: 374,
            model: "test-model".into(),
            session: PathBuf::from("/tmp/session"),
        });
        app.on_event(Event::Text("# Done\n\n- one\n- two".into()));
        app.on_event(Event::TextEnd);
        app.context = 1_200;
        app.turn = 2;
        app.input.set_text("next task");

        let mut terminal = Terminal::new(TestBackend::new(60, 16)).unwrap();
        terminal.draw(|frame| app.render(frame)).unwrap();
        let rows = screen_text(&terminal);
        let screen = rows.join("\n");
        assert!(screen.contains("Done"), "{screen}");
        assert!(screen.contains("• one"), "{screen}");
        assert!(screen.contains("❯ next task"), "{screen}");
        assert!(screen.contains("test-model"), "{screen}");
        assert!(screen.contains("turn 2"), "{screen}");
        assert!(rows.iter().all(|r| r.chars().count() <= 60), "{screen}");
    }

    #[test]
    fn a_busy_turn_shows_the_activity_and_the_queue() {
        let mut app = App::new("m".into(), None, 128_000);
        app.begin_turn("first");
        app.phase = Phase::Running { command: "cargo test".into(), started: Instant::now() };
        app.queue.push_back("second".into());
        app.feed.start_tool(1, "cargo test".into(), false);
        let mut terminal = Terminal::new(TestBackend::new(70, 18)).unwrap();
        terminal.draw(|frame| app.render(frame)).unwrap();
        let screen = screen_text(&terminal).join("\n");
        assert!(screen.contains("cargo test"), "{screen}");
        assert!(screen.contains("queued"), "{screen}");
        assert!(screen.contains("ctrl-c to interrupt"), "{screen}");
    }

    #[test]
    fn slash_commands_are_handled_in_place() {
        let mut app = App::new("m".into(), None, 1000);
        app.feed.push(Item::User("old".into()));
        app.input.set_text("/clear");
        assert_eq!(app.submit(), Action::None);
        assert!(app.feed.lines(40).is_empty(), "the feed must be cleared");

        app.input.set_text("/help");
        assert_eq!(app.submit(), Action::None);
        let text: String = app.feed.lines(60).iter().map(LogLine::plain).collect::<Vec<_>>().join("\n");
        assert!(text.contains("ctrl-c interrupts"), "{text}");

        app.input.set_text("/nope");
        assert_eq!(app.submit(), Action::None);
        let text: String = app.feed.lines(60).iter().map(LogLine::plain).collect::<Vec<_>>().join("\n");
        assert!(text.contains("No command /nope"), "{text}");

        app.input.set_text("/quit");
        assert_eq!(app.submit(), Action::Quit);
        app.input.set_text("  ");
        assert_eq!(app.submit(), Action::None);
    }

    #[test]
    fn a_submit_during_a_turn_is_queued() {
        let mut app = App::new("m".into(), None, 1000);
        app.begin_turn("first");
        app.input.set_text("second");
        assert_eq!(app.submit(), Action::None);
        assert_eq!(app.queue.pop_front().as_deref(), Some("second"));
        assert!(app.input.is_blank());
    }

    #[test]
    fn enter_sends_an_exact_command_but_takes_a_prefix_completion() {
        let mut app = App::new("m".into(), None, 1000);
        app.input.set_text("/ex");
        app.input.col = 3;
        app.refresh_menu();
        assert!(!app.menu_exact());
        app.input.set_text("/exit");
        app.input.col = 5;
        app.refresh_menu();
        assert!(app.menu_exact());
    }

    #[test]
    fn a_selection_is_highlighted_in_the_feed() {
        use ratatui::style::Modifier;
        let mut app = App::new("m".into(), None, 1000);
        app.feed.push(Item::User("selected text".into()));
        let mut terminal = Terminal::new(TestBackend::new(40, 10)).unwrap();
        terminal.draw(|frame| app.render(frame)).unwrap();
        // row 0 of the feed is the user line: "› selected text"
        app.selection = Some(Selection { anchor: (0, 2), head: (0, 8) });
        terminal.draw(|frame| app.render(frame)).unwrap();
        let buffer = terminal.backend().buffer();
        let reversed = buffer
            .cell(ratatui::layout::Position { x: 2, y: 0 })
            .is_some_and(|c| c.modifier.contains(Modifier::REVERSED));
        assert!(reversed, "the selected cells must be reversed");
        let plain = buffer.cell(ratatui::layout::Position { x: 12, y: 0 });
        assert!(plain.is_some_and(|c| !c.modifier.contains(Modifier::REVERSED)));
    }

    #[test]
    fn scrolling_is_clamped_to_the_feed() {
        let mut app = App::new("m".into(), None, 1000);
        app.scroll_up(5);
        assert_eq!(app.scroll, 5);
        app.scroll_down(9);
        assert_eq!(app.scroll, 0);
    }

    fn sample_meta(id: &str, title: &str) -> Meta {
        Meta {
            id: id.into(),
            cwd: PathBuf::from("/work"),
            title: title.into(),
            model: "model".into(),
            created: 10,
            updated: 20,
            turns: 3,
            context: 500,
        }
    }

    fn flat(app: &mut App) -> String {
        app.feed.lines(80).iter().map(LogLine::plain).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn replays_a_history_without_the_meter() {
        use serde_json::json;
        let mut app = App::new("m".into(), None, 1000);
        let history = vec![
            Msg::user_text("do it"),
            Msg {
                role: Role::Assistant,
                blocks: vec![
                    MsgBlock::Thinking(json!({"type": "thinking", "thinking": "pondering"})),
                    MsgBlock::Text("looking".into()),
                    MsgBlock::ToolUse {
                        id: "tu_1".into(),
                        name: "bash".into(),
                        input: json!({"command": "ls -l"}),
                    },
                ],
            },
            Msg {
                role: Role::User,
                blocks: vec![
                    MsgBlock::ToolResult {
                        id: "tu_1".into(),
                        n: 1,
                        content: "#1 exit=0 0.2s\nfile.txt".into(),
                        is_error: false,
                    },
                    MsgBlock::Text("[meter] context 120/128k".into()),
                ],
            },
            Msg {
                role: Role::Assistant,
                blocks: vec![MsgBlock::Text("done".into())],
            },
        ];
        app.replay(&history);
        let text = flat(&mut app);
        assert!(text.contains("do it"), "{text}");
        assert!(text.contains("looking"), "{text}");
        assert!(text.contains("pondered"), "{text}");
        assert!(text.contains("$ ls -l"), "{text}");
        assert!(text.contains("0.2s"), "{text}");
        assert!(text.contains("file.txt"), "{text}");
        assert!(text.contains("done"), "{text}");
        assert!(!text.contains("[meter]"), "{text}");
    }

    #[test]
    fn parses_stored_tool_results() {
        let result = tool_result("#2 exit=1 0.5s\nboom\nfull output: /tmp/x\n[killed by the user]\nforgot #1", 2, false);
        assert_eq!(result.exit, Some(1));
        assert_eq!(result.elapsed, Duration::from_millis(500));
        assert_eq!(result.output, "boom");
        assert_eq!(result.full, Some(PathBuf::from("/tmp/x")));
        assert!(result.cancelled);
        assert_eq!(result.forget.as_deref(), Some("forgot #1"));
        assert!(result.error.is_none());

        let timed = tool_result("#3 timeout 5.0s\nslow\n[killed by timeout after 5s]", 3, false);
        assert!(timed.timed_out);
        assert_eq!(timed.exit, None);

        let bad = tool_result("#4 failed to run: no pty", 4, true);
        assert_eq!(bad.error.as_deref(), Some("failed to run: no pty"));

        let stopped = tool_result("interrupted by the user (Ctrl-C); the output was discarded", 5, true);
        assert!(stopped.error.is_some());
        assert!(stopped.output.is_empty());
    }

    #[test]
    fn session_commands_become_requests() {
        let mut app = App::new("m".into(), None, 1000);
        for (command, request) in [
            ("/new", Request::New),
            ("/fork", Request::Fork),
            ("/branch", Request::Fork),
            ("/rename a title", Request::RenameCurrent("a title".into())),
        ] {
            app.input.set_text(command);
            assert_eq!(app.submit(), Action::None);
            assert_eq!(app.next_request(), Some(request.clone()), "{command}");
        }

        app.input.set_text("/resume");
        app.submit();
        assert!(app.overlay.is_open());

        app.begin_turn("busy");
        app.input.set_text("/new");
        app.submit();
        assert!(app.next_request().is_none(), "a turn is running");
    }

    #[test]
    fn loading_a_session_resets_the_feed_and_the_footer() {
        let mut app = App::new("m".into(), None, 1000);
        app.feed.push(Item::User("old".into()));
        let meta = sample_meta("s2", "a title");
        let history = vec![Msg::user_text("fresh start")];
        app.load(Path::new("/sessions/s2"), &meta, &history);
        assert_eq!(app.context, meta.context);
        assert_eq!(app.turn, meta.turns);
        assert_eq!(app.title, "a title");
        assert_eq!(app.current_session, PathBuf::from("/sessions/s2"));
        let text = flat(&mut app);
        assert!(text.contains("fresh start"), "{text}");
        assert!(!text.contains("old"), "{text}");
    }

    #[test]
    fn help_lists_every_command() {
        for (name, _) in input::COMMANDS {
            assert!(HELP.contains(name), "HELP misses {name}");
        }
    }
}
