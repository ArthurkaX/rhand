//! The full-screen TUI's state: the feed, the input, the live part and the
//! footer. Keys, events and drawing are here; the terminal loop is in `tui`.

use std::collections::{HashMap, VecDeque};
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

use crate::config::EFFORTS;
use crate::events::Event;
use crate::history::{Block as MsgBlock, Msg, Role};
use crate::session::Meta;
use crate::snapshots::Snapshots;
use crate::ui::feed::{Feed, Item, NoticeKind, Receipt};
use crate::ui::format::{
    bar_width, code_blocks, duration, label_text, levels_text, send_to_clipboard, tokens_text,
    tool_result,
};
use crate::ui::input::{self, Completion, Editor, History};
use crate::ui::line::{self, LogLine};
use crate::ui::markdown;
use crate::ui::overlay::{Outcome, Overlay, Request};
use crate::ui::theme;
use crate::ui::repl::{State, Status};

const HELP: &str = "\
**keys**
enter sends · shift-enter or alt-enter adds a line
↑/↓ walks the input history · tab completes `/commands` and `@files`
pgup/pgdn or the wheel scrolls the feed · drag to select and copy
ctrl-c interrupts the turn; twice on an empty input leaves rh · ctrl-d leaves rh

**commands**
`/diff` file changes since your last message (`/diff all` for the whole session, `/diff PATH` for one file)
`/undo` put the files back as they were before your last message
`/copy` copy the model's last reply (`/copy 2` for the one before it, `/copy code` for a code block)
`/context` open the model's editable transcript in `$EDITOR`
`/model` switch the model · `/effort` reasoning effort · `/status` this session's model and context
`/help` this list · `/clear` clears the feed (the history stays)
`/new` a fresh session · `/resume` picks an earlier one · `/fork` (or `/branch`) copies this one
`/rename <title>` titles this session · `/quit` or `/exit` leaves rh";

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Action {
    None,
    Task(String),
    Shell(String),
    Interrupt,
    Quit,
    Clear,
}

enum Phase {
    Idle,
    Thinking,
    Writing,
    Running { command: String, started: Instant },
    Retrying { until: Instant, text: String },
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
    provider: String,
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
    /// The tail of the running command's output.
    live_tail: String,
    live_for: u32,
    /// When the last turn event arrived, for "Waiting for …".
    last_event: Instant,
    /// Host of the provider, named when it is slow to answer.
    host: String,
    scroll: usize,
    selection: Option<Selection>,
    status: Status,
    status_state: State,
    flash: Option<(String, Instant)>,
    /// Esc and Ctrl-D twice on the same input.
    esc_at: Option<Instant>,
    ctrl_d: Option<Instant>,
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
    /// The model's replies, oldest first, for `/copy`.
    replies: Vec<String>,
    /// The reply currently streaming.
    current_reply: String,
}

impl App {
    pub(super) fn new(model: String, effort: Option<String>, window: u64, host: String) -> Self {
        let history_path = History::path();
        Self {
            model,
            effort,
            provider: String::new(),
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
            live_tail: String::new(),
            live_for: 0,
            last_event: Instant::now(),
            host,
            scroll: 0,
            selection: None,
            status: Status::new(true),
            status_state: State::Idle,
            flash: None,
            esc_at: None,
            ctrl_d: None,
            warned_pct: 0,
            quit: false,
            ctrl_c: None,
            feed_area: Rect::default(),
            view_start: 0,
            current_session: PathBuf::new(),
            cwd: PathBuf::new(),
            overlay: Overlay::None,
            requests: VecDeque::new(),
            replies: Vec::new(),
            current_reply: String::new(),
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
        self.replies.clear();
        self.current_reply.clear();
        let mut pending: HashMap<String, (String, bool)> = HashMap::new();
        for msg in history {
            for block in &msg.blocks {
                match block {
                    MsgBlock::Text(text) => match msg.role {
                        Role::User => {
                            if text.starts_with("[meter] ")
                                || text.starts_with("[harness] ")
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
                                self.replies.push(text.clone());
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

    pub(super) fn set_provider(&mut self, provider: &str) {
        self.provider = provider.to_string();
    }

    pub(super) fn set_model(&mut self, model: &str) {
        self.model = model.to_string();
    }

    pub(super) fn set_effort(&mut self, effort: Option<&str>) {
        self.effort = effort.map(str::to_string);
    }

    pub(super) fn session_dir(&self) -> &Path {
        &self.current_session
    }

    pub(super) fn say(&mut self, text: impl Into<String>) {
        self.feed.push(Item::Notice { text: text.into(), kind: NoticeKind::Note });
    }

    pub(super) fn say_ok(&mut self, text: impl Into<String>) {
        self.feed.push(Item::Notice { text: text.into(), kind: NoticeKind::Ok });
    }

    pub(super) fn say_warn(&mut self, text: impl Into<String>) {
        self.feed.push(Item::Notice { text: text.into(), kind: NoticeKind::Warn });
    }

    pub(super) fn clear_flash(&mut self) {
        self.flash = None;
    }

    pub(super) fn open_model_picker(&mut self, models: &[String]) {
        if models.is_empty() {
            self.say("/model NAME switches to another model.");
            return;
        }
        self.overlay = Overlay::select_models(models, &self.model);
    }

    pub(super) fn copy_text(&mut self, text: &str, what: &str) {
        send_to_clipboard(text);
        self.say_ok(format!(
            "Copied the model's {what} ({} characters).",
            text.chars().count()
        ));
    }

    pub(super) fn undo_snapshot(&mut self, commit: &str, _label: &str) -> Result<Vec<String>> {
        let snaps = Snapshots::new(&self.current_session, &self.cwd);
        let files = snaps.undo(commit)?;
        let count = files.len();
        if count == 0 {
            self.say("No files were restored.");
        } else {
            self.say_ok(format!(
                "Undone: {count} file{} restored. The model will be told with your next message.",
                if count == 1 { "" } else { "s" }
            ));
        }
        Ok(files)
    }

    pub(super) fn set_cwd(&mut self, cwd: &Path) {
        if self.cwd != cwd {
            self.cwd = cwd.to_path_buf();
            self.files = None;
        }
    }

    pub(super) fn begin_shell(&mut self, command: &str) {
        self.turn_start = Some(Instant::now());
        self.last_event = Instant::now();
        self.live_tail.clear();
        self.phase = Phase::Running { command: command.to_string(), started: Instant::now() };
        self.feed.push(Item::Shell { command: command.to_string(), output: String::new(), exit: None });
        self.scroll = 0;
        self.selection = None;
        self.set_status(State::Working);
    }

    pub(super) fn finish_shell(&mut self, output: String, exit: Option<i32>) {
        self.turn_start = None;
        self.phase = Phase::Idle;
        self.feed.finish_shell(output, exit);
        self.set_status(State::Idle);
    }

    pub(super) fn cwd(&self) -> &Path {
        &self.cwd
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
        self.last_event = Instant::now();
        self.streamed = 0;
        self.current_reply.clear();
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
        if !self.current_reply.trim().is_empty() {
            let text = std::mem::take(&mut self.current_reply);
            self.replies.push(text);
        }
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
        self.last_event = Instant::now();
        match event {
            Event::Startup { tokens, model: _, session } => self.notice(format!(
                "prompt + tool schema ≈ {tokens} tokens · session {}",
                session.display()
            )),
            Event::Text(text) => {
                self.streamed += text.chars().count();
                self.current_reply.push_str(&text);
                self.feed.append_text(&text);
                if matches!(self.phase, Phase::Thinking) {
                    self.phase = Phase::Writing;
                }
            }
            Event::TextEnd => {
                if !self.current_reply.trim().is_empty() {
                    let text = std::mem::take(&mut self.current_reply);
                    self.replies.push(text);
                } else {
                    self.current_reply.clear();
                }
                self.feed.end_text();
            }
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
            Event::ToolOutput { n, output } => {
                if matches!(self.phase, Phase::Running { .. }) {
                    self.live_for = n;
                    self.live_tail = output;
                }
            }
            Event::Retry { seconds, text } => {
                self.phase = Phase::Retrying {
                    until: Instant::now() + Duration::from_secs(seconds),
                    text,
                };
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
                self.clear_input_to_history("Cleared");
                return Action::None;
            }
            if self.ctrl_c.is_some_and(|at| at.elapsed() < Duration::from_millis(1500)) {
                return Action::Quit;
            }
            self.ctrl_c = Some(Instant::now());
            self.flash("Press Ctrl-C again to quit");
            return Action::None;
        }
        if ctrl && key.code == KeyCode::Char('d') {
            if !self.input.is_blank() {
                self.input.delete();
                self.refresh_menu();
                return Action::None;
            }
            if self.busy() {
                if self.ctrl_d.is_some_and(|at| at.elapsed() < Duration::from_secs(3)) {
                    return Action::Quit;
                }
                self.ctrl_d = Some(Instant::now());
                self.flash(
                    "The model is working: Esc stops the turn; Ctrl-D again stops it and quits",
                );
                return Action::None;
            }
            return Action::Quit;
        }
        if ctrl && key.code == KeyCode::Char('l') {
            return Action::Clear;
        }
        if ctrl && key.code == KeyCode::End {
            self.scroll = 0;
            return Action::None;
        }
        self.ctrl_c = None;
        self.ctrl_d = None;

        if key.code == KeyCode::Esc {
            if self.menu.is_some() {
                self.menu = None;
                self.esc_at = None;
                return Action::None;
            }
            if self.busy() {
                return Action::Interrupt;
            }
            if !self.input.is_blank() {
                if self.esc_at.is_some_and(|at| at.elapsed() < Duration::from_secs(1)) {
                    self.clear_input_to_history("Cleared");
                    self.esc_at = None;
                } else {
                    self.esc_at = Some(Instant::now());
                    self.flash("Esc again to clear the input");
                }
            } else {
                self.esc_at = None;
            }
            return Action::None;
        }
        self.esc_at = None;

        if key.code == KeyCode::Tab {
            if self.menu.is_some() {
                self.accept_menu();
            }
            return Action::None;
        }
        if key.code == KeyCode::BackTab {
            return Action::None;
        }
        if self.menu.is_some() {
            match key.code {
                KeyCode::Up => {
                    self.move_menu(-1);
                    return Action::None;
                }
                KeyCode::Down => {
                    self.move_menu(1);
                    return Action::None;
                }
                _ => {}
            }
        }

        match key.code {
            KeyCode::Enter => {
                if self.menu.is_some() {
                    let insert = self.menu_insert().unwrap_or_default();
                    self.accept_menu();
                    if insert.starts_with('/') {
                        // A command from the menu runs at once; /rename wants its title.
                        if insert.trim() == "/rename" {
                            return Action::None;
                        }
                        return self.submit();
                    }
                } else if shift || alt {
                    self.newline();
                } else if self.input.line().ends_with('\\') {
                    self.input.backspace();
                    self.newline();
                } else {
                    return self.submit();
                }
            }
            KeyCode::Char('j') if ctrl => self.newline(),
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
                } else if self.input.is_blank()
                    && self.busy()
                    && let Some(text) = self.queue.pop_back()
                {
                    self.input.set_text(&text);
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

    fn newline(&mut self) {
        self.input.insert('\n');
        self.refresh_menu();
    }

    /// Ctrl-C or Esc on a typed input: it goes into the history, not nowhere.
    fn clear_input_to_history(&mut self, label: &str) {
        let text = self.input.text();
        if !text.trim().is_empty() {
            self.history.push(&text);
            self.history.reset();
            if let Err(e) = self.history.save(&self.history_path) {
                self.flash(format!("input history: {e}"));
                return;
            }
        }
        self.input.clear();
        self.menu = None;
        self.flash(format!("{label} · ↑ brings it back"));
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
        if let Some(command) = text.strip_prefix('!') {
            let command = command.trim_start_matches('!').trim().to_string();
            self.input.clear();
            self.menu = None;
            self.history.push(&text);
            self.history.reset();
            let _ = self.history.save(&self.history_path);
            if command.is_empty() {
                return Action::None;
            }
            return Action::Shell(command);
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
            let edit_command = matches!(name, "undo" | "model" | "effort" | "context");
            if edit_command && self.busy() {
                self.flash(format!("interrupt the turn before /{name}"));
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
                "diff" => self.show_diff(arg),
                "undo" => self.preview_undo(),
                "copy" => self.copy_command(arg),
                "context" => self.requests.push_back(Request::EditContext),
                "model" => self.model_command(arg),
                "effort" => self.effort_command(arg),
                "status" => self.show_status(),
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

    fn show_diff(&mut self, arg: &str) {
        let snaps = Snapshots::new(&self.current_session, &self.cwd);
        if let Some(reason) = snaps.disabled() {
            self.say_warn(reason.to_string());
            return;
        }
        let entries = snaps.checkpoints();
        let Some(last) = entries.last() else {
            self.say("Nothing to compare with yet: the files are recorded when you send a message.");
            return;
        };
        let every = arg == "all" || arg.starts_with("all ");
        let path = if every { arg.strip_prefix("all").unwrap_or("").trim() } else { arg.trim() };
        let base = if every { &entries[0] } else { last };
        let text = match snaps.diff(&base.commit, (!path.is_empty()).then_some(path)) {
            Ok(text) => text,
            Err(e) => {
                self.show_error(format!("Could not compare the files: {e:#}"));
                return;
            }
        };
        let which = if every && entries.len() > 1 { "your first message" } else { "your last message" };
        let mut since = format!("since {which}, “{}”", label_text(&base.label));
        if !every && entries.len() > 1 {
            since.push_str(" (/diff all: the whole session)");
        }
        if text.trim().is_empty() {
            let where_ = if path.is_empty() { String::new() } else { format!(" in {path}") };
            self.say(format!("No file changes {since}{where_}."));
        } else {
            self.feed.push(Item::Diff { since, text });
        }
    }

    fn preview_undo(&mut self) {
        let snaps = Snapshots::new(&self.current_session, &self.cwd);
        if let Some(reason) = snaps.disabled() {
            self.say_warn(reason.to_string());
            return;
        }
        let entries = snaps.checkpoints();
        let Some(last) = entries.last() else {
            self.say("Nothing to undo in this session.");
            return;
        };
        let label = label_text(&last.label);
        let changes = match snaps.changes(&last.commit) {
            Ok(changes) => changes,
            Err(e) => {
                self.show_error(format!("The files could not be checked: {e:#}"));
                return;
            }
        };
        if changes.is_empty() {
            if let Err(e) = snaps.undo(&last.commit) {
                self.show_error(format!("The files could not be restored: {e:#}"));
                return;
            }
            self.say(format!(
                "No file changes since before “{label}”. /undo again to go further back."
            ));
            return;
        }
        let name = |status: &str| match status {
            "A" => "remove (added)",
            "D" => "restore (deleted)",
            _ => "restore",
        };
        let mut listing = format!("Restore the files to how they were before “{label}”:");
        for (status, path) in changes.iter().take(30) {
            listing.push_str(&format!("\n  {:<18}{path}", name(status)));
        }
        if changes.len() > 30 {
            listing.push_str(&format!("\n  … {} more", changes.len() - 30));
        }
        self.feed.push(Item::Notice { text: listing, kind: NoticeKind::Note });
        self.overlay = Overlay::confirm_undo(&label, &last.commit);
    }

    fn copy_command(&mut self, arg: &str) {
        let arg = arg.trim();
        let (what, rest) = match arg.split_once(char::is_whitespace) {
            Some((what, rest)) => (what, rest.trim()),
            None => (arg, ""),
        };
        let code = what == "code";
        let nth = if code { rest } else { what };
        if !nth.is_empty() && !nth.chars().all(|c| c.is_ascii_digit()) {
            self.say_warn("Use /copy, /copy N (the Nth reply from the end) or /copy code.");
            return;
        }
        let n = if nth.is_empty() { 1 } else { nth.parse::<usize>().unwrap_or(0) };
        if self.replies.is_empty() {
            self.say("No reply to copy yet.");
            return;
        }
        if n == 0 || n > self.replies.len() {
            let count = self.replies.len();
            self.say(format!(
                "There {} {count} repl{} to copy from.",
                if count == 1 { "is" } else { "are" },
                if count == 1 { "y" } else { "ies" }
            ));
            return;
        }
        let text = self.replies[self.replies.len() - n].clone();
        let which = if n == 1 { "last reply".to_string() } else { format!("reply {n} from the end") };
        if code {
            let blocks = code_blocks(&text);
            if blocks.is_empty() {
                self.say(format!("No code block in the model's {which}."));
                return;
            }
            if blocks.len() == 1 {
                self.copy_text(&blocks[0].1, &format!("code block from the {which}"));
                return;
            }
            self.overlay = Overlay::select_code(&blocks, &which);
        } else {
            self.copy_text(&text, &which);
        }
    }

    fn model_command(&mut self, arg: &str) {
        let arg = arg.trim();
        if arg.is_empty() {
            self.flash("Listing the models…");
            self.requests.push_back(Request::ListModels);
            return;
        }
        if arg == self.model {
            self.say(format!("Model: {}", self.model));
            return;
        }
        self.requests.push_back(Request::SetModel(arg.to_string()));
    }

    fn effort_command(&mut self, arg: &str) {
        let arg = arg.trim();
        if arg.is_empty() {
            self.overlay = Overlay::select_efforts(&EFFORTS, self.effort.as_deref());
            return;
        }
        if EFFORTS.contains(&arg) {
            self.requests.push_back(Request::SetEffort(arg.to_string()));
        } else {
            self.say_warn(format!("{} takes the effort {}", self.model, levels_text(&EFFORTS)));
        }
    }

    fn show_status(&mut self) {
        let pct = if self.window > 0 {
            format!(" ({:.0}%)", self.context as f64 / self.window as f64 * 100.0)
        } else {
            String::new()
        };
        let context = if self.window > 0 {
            format!("{} tokens of {}{pct}", self.context, self.window)
        } else {
            format!("{} tokens", self.context)
        };
        let snaps = Snapshots::new(&self.current_session, &self.cwd);
        let snapshots = match snaps.disabled() {
            Some(reason) => reason.to_string(),
            None => {
                let count = snaps.checkpoints().len();
                format!("{count} checkpoint{} · /diff, /undo", if count == 1 { "" } else { "s" })
            }
        };
        let effort = self.effort.as_deref().unwrap_or("default");
        let provider = if self.provider.is_empty() { "?" } else { &self.provider };
        let rows = vec![
            ("Model".to_string(), format!("{} · {effort} · {provider}", self.model)),
            ("Endpoint".to_string(), self.host.clone()),
            ("Context".to_string(), context),
            ("Session".to_string(), self.current_session.display().to_string()),
            ("Folder".to_string(), self.cwd.display().to_string()),
            ("Turns".to_string(), self.turn.to_string()),
            ("Snapshots".to_string(), snapshots),
        ];
        self.feed.push(Item::Info(rows));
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

    fn menu_insert(&self) -> Option<String> {
        let menu = self.menu.as_ref()?;
        menu.completion.items.get(menu.at).map(|item| item.insert.clone())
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
        send_to_clipboard(&text);
        self.flash(format!("copied {} chars", text.chars().count()));
    }

    pub(super) fn render(&mut self, frame: &mut Frame) {
        let area = frame.area();
        let width = area.width as usize;
        if area.height < 6 || width < 20 {
            frame.render_widget(Paragraph::new("rh: the terminal is too small"), area);
            return;
        }

        let input_rows = self.input.visual_rows(width.saturating_sub(2));
        let cursor_row = input_rows
            .iter()
            .position(|row| row.cursor.is_some())
            .unwrap_or(0);
        let input_h = input_rows.len().clamp(1, 12) as u16;
        let busy = self.busy();
        let activity_h = self.activity_height();
        let menu_h = self.menu_height();
        let bottom = if menu_h > 0 { menu_h } else { 1 };
        let rows = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(if busy { activity_h + 1 } else { 0 }),
            Constraint::Length(1),
            Constraint::Length(input_h),
            Constraint::Length(1),
            Constraint::Length(bottom),
        ])
        .split(area);

        self.feed_area = rows[0];
        let text = self.visible_feed(width);
        frame.render_widget(Paragraph::new(text), rows[0]);

        if busy {
            let mark = TextLine::from(TextSpan::styled(" ┆", line::rule()));
            frame.render_widget(Paragraph::new(mark), rows[1]);
            let lines = self.activity(width);
            frame.render_widget(Paragraph::new(lines), rows[2]);
        }

        let shell = self.shell_mode();
        let rule_style = if shell { line::shell() } else { line::rule() };
        let rule = TextLine::from(TextSpan::styled("─".repeat(width), rule_style));
        frame.render_widget(Paragraph::new(rule.clone()), rows[3]);
        self.render_input(frame, rows[4], &input_rows, cursor_row, shell);
        frame.render_widget(Paragraph::new(rule), rows[5]);

        if menu_h > 0 {
            let lines = self.menu_lines(width);
            frame.render_widget(Paragraph::new(lines), rows[6]);
        } else {
            let footer = self.footer(width);
            frame.render_widget(Paragraph::new(footer), rows[6]);
        }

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

    fn shell_mode(&self) -> bool {
        self.input.text().starts_with('!')
    }

    fn render_input(
        &mut self,
        frame: &mut Frame,
        area: Rect,
        rows: &[input::Visual],
        cursor_row: usize,
        shell: bool,
    ) {
        let height = area.height as usize;
        let from = cursor_row.saturating_sub(height.saturating_sub(1));
        let mark = if shell {
            TextSpan::styled("! ", line::shell().add_modifier(Modifier::BOLD))
        } else {
            TextSpan::styled("› ", line::accent())
        };
        let mut lines = Vec::new();
        if self.input.is_blank() && rows.len() == 1 {
            let hint = if self.busy() {
                "Write to the model; it reads this before its next step"
            } else {
                "Ask anything · / commands · @ files"
            };
            let mut line = TextLine::from(mark.clone());
            line.push_span(TextSpan::styled(
                line::cut(hint, area.width.saturating_sub(2) as usize),
                line::dim(),
            ));
            lines.push(line);
        } else {
            for (i, row) in rows.iter().enumerate().skip(from).take(height) {
                let mut line = TextLine::from(if i == 0 {
                    mark.clone()
                } else {
                    TextSpan::styled("  ", Style::default())
                });
                line.push_span(TextSpan::styled(row.text.clone(), line::text()));
                lines.push(line);
            }
        }
        frame.render_widget(Paragraph::new(lines), area);

        let col = rows.get(cursor_row).and_then(|row| row.cursor).unwrap_or(0);
        let x = area.x + 2 + col.min(area.width.saturating_sub(3) as usize) as u16;
        let y = area.y + cursor_row.saturating_sub(from) as u16;
        if !self.overlay.is_open() {
            frame.set_cursor_position((x, y));
        }
    }

    fn menu_height(&self) -> u16 {
        let Some(menu) = &self.menu else {
            return 0;
        };
        let rows = menu.completion.items.len().min(8);
        let more = usize::from(menu.completion.items.len() > 8);
        (rows + more) as u16
    }

    fn menu_lines(&self, width: usize) -> Vec<TextLine<'static>> {
        let Some(menu) = &self.menu else {
            return Vec::new();
        };
        let items = &menu.completion.items;
        let label_w = items
            .iter()
            .map(|i| line::width(&i.label))
            .max()
            .unwrap_or(0)
            .min(40);
        let mut lines: Vec<TextLine<'static>> = items
            .iter()
            .take(8)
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
                    let room = width.saturating_sub(3 + label_w + 4);
                    if room > 12 {
                        line.push_span(TextSpan::styled(" ".repeat(pad), Style::default()));
                        line.push_span(TextSpan::styled(
                            line::cut(&item.desc, room),
                            if selected { line::accent_plain() } else { line::dim() },
                        ));
                    }
                }
                line
            })
            .collect();
        if items.len() > 8 {
            lines.push(TextLine::from(TextSpan::styled(
                format!("   {} of {} · ↑↓ for more", menu.at + 1, items.len()),
                line::dim(),
            )));
        }
        lines
    }

    fn live_lines(&self) -> Vec<&str> {
        let lines: Vec<&str> = self
            .live_tail
            .lines()
            .filter(|line| !line.trim().is_empty())
            .collect();
        lines[lines.len().saturating_sub(4)..].to_vec()
    }

    fn activity_height(&self) -> u16 {
        if !self.busy() {
            return 0;
        }
        let mut height = 1;
        if matches!(self.phase, Phase::Running { .. }) {
            height += 1 + self.live_lines().len();
        }
        height += self.queue.len().min(3);
        height.min(9) as u16
    }

    fn activity(&self, width: usize) -> Vec<TextLine<'static>> {
        let now = Instant::now();
        let elapsed = self.turn_start.map(|start| start.elapsed()).unwrap_or_default();
        let phase = elapsed.as_secs_f64();
        let pulse = 0.5 + 0.5 * (phase * std::f64::consts::TAU / 2.6).sin();
        let dot = line::blend(line::dim().fg.unwrap_or(theme::current().text), theme::current().accent, 0.35 + 0.65 * pulse);
        let (doing, tail_extra) = match &self.phase {
            Phase::Retrying { until, text } => {
                let left = until.saturating_duration_since(now).as_secs();
                (format!("Retrying in {left}s · {text}"), None)
            }
            Phase::Running { command, .. } => ("Running".to_string(), Some(command.clone())),
            Phase::Writing => ("Writing".to_string(), None),
            Phase::Thinking => {
                if self.last_event.elapsed() > Duration::from_secs(5) {
                    let host = if self.host.is_empty() { "the model".to_string() } else { self.host.clone() };
                    (format!("Waiting for {host} to answer"), None)
                } else {
                    ("Thinking".to_string(), None)
                }
            }
            Phase::Idle => return Vec::new(),
        };
        let mut spans = vec![
            TextSpan::styled(" ● ", Style::new().fg(dot)),
        ];
        for span in line::shimmer(&format!("{doing}…"), line::text(), phase) {
            spans.push(TextSpan::styled(span.text, span.style));
        }
        let tokens = self.streamed / 4;
        let mut tail = format!("  {}", duration(elapsed));
        if tokens > 0 {
            tail.push_str(&format!(" · ↓ {} tokens", tokens_text(tokens as u64)));
        }
        tail.push_str(" · esc to interrupt");
        spans.push(TextSpan::styled(tail, line::dim()));
        let mut lines = vec![TextLine::from(spans)];

        if let Some(command) = tail_extra {
            let started = match &self.phase {
                Phase::Running { started, .. } => started.elapsed(),
                _ => Duration::ZERO,
            };
            let first = command.lines().next().unwrap_or("");
            let line = TextLine::from(vec![
                TextSpan::styled(" │  ", line::rule()),
                TextSpan::styled("$ ", line::shell()),
                TextSpan::styled(
                    line::cut(first, width.saturating_sub(12)),
                    Style::default(),
                ),
                TextSpan::styled(format!(" · {}", duration(started)), line::dim()),
            ]);
            lines.push(line);
            for text in self.live_lines() {
                let mut line = TextLine::from(TextSpan::styled(" │    ", line::rule()));
                line.push_span(TextSpan::styled(
                    line::cut(text, width.saturating_sub(6)),
                    line::dim(),
                ));
                lines.push(line);
            }
        }
        for (i, queued) in self.queue.iter().take(3).enumerate() {
            let first = queued.lines().next().unwrap_or("");
            let last = i + 1 == self.queue.len().min(3);
            let mut line = TextLine::from(vec![
                TextSpan::styled(" │  ", line::rule()),
                TextSpan::styled("↳ ", line::accent_plain()),
                TextSpan::styled(line::cut(first, width.saturating_sub(30)), line::dim()),
                TextSpan::styled(" · at the next step", line::dim()),
            ]);
            if last && width > 40 {
                line.push_span(TextSpan::styled(" · ↑ takes it back", line::dim()));
            }
            lines.push(line);
        }
        lines
    }

    fn footer(&self, width: usize) -> TextLine<'static> {
        let mut left = format!("  {}", self.model);
        if let Some(effort) = &self.effort
            && !effort.is_empty()
        {
            left.push_str(&format!(" · {effort}"));
        }
        let flash = match &self.flash {
            Some((text, until)) if Instant::now() < *until => Some(text.clone()),
            _ => None,
        };
        let hint = flash.clone().unwrap_or_else(|| {
            if self.busy() {
                "enter queues a message".to_string()
            } else if self.shell_mode() {
                "! shell · runs here, the model does not see it".to_string()
            } else {
                "/help for shortcuts".to_string()
            }
        });
        let percent = if self.window > 0 {
            (self.context as f64 / self.window as f64 * 100.0).round() as u64
        } else {
            0
        };
        let cells = bar_width(width);
        let level = if self.window > 0 {
            (self.context as f64 / self.window as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut bar = Vec::new();
        if cells > 0 && self.context > 0 {
            let filled = (level * cells as f64).round() as usize;
            bar.push(("━".repeat(filled.min(cells)), line::accent_plain()));
            bar.push(("━".repeat(cells - filled.min(cells)), line::rule()));
        }
        let mut right: Vec<(String, Style)> = Vec::new();
        if self.context > 0 {
            right.push(("context ".to_string(), line::dim()));
            right.extend(bar.iter().cloned());
            right.push((format!(" {percent:>3}%"), line::dim()));
        }
        if self.turn > 0 {
            right.push((format!(" · turn {}", self.turn), line::dim()));
        }

        let hint_style = if flash.is_some() { line::warn() } else { line::dim() };
        let left_w = line::width(&left);
        let hint_w = line::width(&hint);
        let right_w: usize = right.iter().map(|(text, _)| line::width(text)).sum();
        let with_hint = !hint.is_empty();
        let fits = |hint: bool, right: bool| {
            left_w + 3 + if hint { hint_w } else { 0 } + if right { right_w } else { 0 } + 2 <= width
        };
        let (show_hint, show_right) = if fits(with_hint, true) {
            (with_hint, true)
        } else if fits(with_hint, false) {
            (with_hint, false)
        } else {
            (false, false)
        };
        if !show_right && !show_hint {
            return TextLine::from(TextSpan::styled(line::cut(&left, width), line::dim()));
        }
        let mut spans = vec![TextSpan::styled(left, line::dim())];
        if show_hint {
            spans.push(TextSpan::styled(format!("   {hint}"), hint_style));
        }
        if show_right {
            let used = left_w + 3 + if show_hint { hint_w } else { 0 };
            let pad = width.saturating_sub(used + right_w);
            spans.push(TextSpan::styled(" ".repeat(pad), Style::default()));
            for (text, style) in right {
                spans.push(TextSpan::styled(text, style));
            }
        }
        TextLine::from(spans)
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

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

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
        let mut app = App::new("test-model".into(), Some("high".into()), 1_000_000, String::new());
        app.context = 23_400;
        app.turn = 5;
        let text: String = app.footer(100).spans.iter().map(|s| s.content.to_string()).collect();
        assert!(text.contains("test-model"), "{text}");
        assert!(text.contains("2%"), "{text}");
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
        let mut app = App::new("test-model".into(), None, 128_000, String::new());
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
        assert!(screen.contains("- one"), "{screen}");
        assert!(screen.contains("› next task"), "{screen}");
        assert!(screen.contains("test-model"), "{screen}");
        assert!(screen.contains("turn 2"), "{screen}");
        assert!(rows.iter().all(|r| r.chars().count() <= 60), "{screen}");
    }

    #[test]
    fn a_busy_turn_shows_the_activity_and_the_queue() {
        let mut app = App::new("m".into(), None, 128_000, String::new());
        app.begin_turn("first");
        app.phase = Phase::Running { command: "cargo test".into(), started: Instant::now() };
        app.queue.push_back("second".into());
        app.feed.start_tool(1, "cargo test".into(), false);
        let mut terminal = Terminal::new(TestBackend::new(70, 18)).unwrap();
        terminal.draw(|frame| app.render(frame)).unwrap();
        let screen = screen_text(&terminal).join("\n");
        assert!(screen.contains("Running"), "{screen}");
        assert!(screen.contains("at the next step"), "{screen}");
        assert!(screen.contains("esc to interrupt"), "{screen}");
    }

    #[test]
    fn slash_commands_are_handled_in_place() {
        let mut app = App::new("m".into(), None, 1000, String::new());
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
        let mut app = App::new("m".into(), None, 1000, String::new());
        app.begin_turn("first");
        app.input.set_text("second");
        assert_eq!(app.submit(), Action::None);
        assert_eq!(app.queue.pop_front().as_deref(), Some("second"));
        assert!(app.input.is_blank());
    }

    #[test]
    fn enter_runs_a_command_from_the_menu() {
        let mut app = App::new("m".into(), None, 1000, String::new());
        app.input.set_text("/exi");
        app.input.col = 4;
        app.refresh_menu();
        assert_eq!(app.on_key(press(KeyCode::Enter)), Action::Quit);

        let mut app = App::new("m".into(), None, 1000, String::new());
        app.input.set_text("/rename");
        app.refresh_menu();
        assert_eq!(app.on_key(press(KeyCode::Enter)), Action::None);
        assert_eq!(app.input.text(), "/rename ");
    }

    #[test]
    fn a_selection_is_highlighted_in_the_feed() {
        use ratatui::style::Modifier;
        let mut app = App::new("m".into(), None, 1000, String::new());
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
        let mut app = App::new("m".into(), None, 1000, String::new());
        app.scroll_up(5);
        assert_eq!(app.scroll, 5);
        app.scroll_down(9);
        assert_eq!(app.scroll, 0);
    }

    fn press(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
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
        let mut app = App::new("m".into(), None, 1000, String::new());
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
    fn session_commands_become_requests() {
        let mut app = App::new("m".into(), None, 1000, String::new());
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
        let mut app = App::new("m".into(), None, 1000, String::new());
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
    #[test]
    fn step_c_commands_queue_requests_and_warn_on_bad_effort() {
        let mut app = App::new("m".into(), Some("high".into()), 1000, String::new());
        app.input.set_text("/model");
        assert_eq!(app.submit(), Action::None);
        assert_eq!(app.next_request(), Some(Request::ListModels));

        app.input.set_text("/model gpt-5");
        assert_eq!(app.submit(), Action::None);
        assert_eq!(app.next_request(), Some(Request::SetModel("gpt-5".into())));

        app.input.set_text("/effort xhigh");
        assert_eq!(app.submit(), Action::None);
        assert_eq!(app.next_request(), Some(Request::SetEffort("xhigh".into())));

        app.input.set_text("/effort huge");
        assert_eq!(app.submit(), Action::None);
        assert!(app.next_request().is_none());
        let text = flat(&mut app);
        assert!(text.contains("m takes the effort low, medium, high, xhigh or max"), "{text}");

        app.input.set_text("/context");
        assert_eq!(app.submit(), Action::None);
        assert_eq!(app.next_request(), Some(Request::EditContext));

        app.begin_turn("busy");
        for command in ["/model gpt", "/effort low", "/context", "/undo"] {
            app.input.set_text(command);
            assert_eq!(app.submit(), Action::None);
            assert!(app.next_request().is_none(), "{command} must wait for the turn");
        }
    }

    #[test]
    fn copy_collects_replies_and_validates_its_argument() {
        let mut app = App::new("m".into(), None, 1000, String::new());
        app.input.set_text("/copy");
        app.submit();
        assert!(flat(&mut app).contains("No reply to copy yet."));

        let first = "first:\n```rust\nfn a() {}\n```\n```py\nprint(1)\n```";
        app.on_event(Event::Text(first.into()));
        app.on_event(Event::TextEnd);
        app.on_event(Event::Text("second answer".into()));
        app.on_event(Event::TextEnd);
        assert_eq!(app.replies, [first.to_string(), "second answer".to_string()]);

        app.input.set_text("/copy nope");
        app.submit();
        assert!(flat(&mut app).contains("Use /copy, /copy N"));

        app.input.set_text("/copy 3");
        app.submit();
        assert!(flat(&mut app).contains("There are 2 replies to copy from."), "{}", flat(&mut app));

        app.input.set_text("/copy code");
        app.submit();
        assert!(flat(&mut app).contains("No code block in the model's last reply."));
        app.input.set_text("/copy code 2");
        app.submit();
        assert!(matches!(app.overlay, Overlay::Select(_)), "two code blocks open a picker");

        app.replay(&[Msg {
            role: Role::Assistant,
            blocks: vec![MsgBlock::Text("old reply".into())],
        }]);
        assert_eq!(app.replies, ["old reply"]);
        app.input.set_text("/copy 2");
        app.submit();
        assert!(flat(&mut app).contains("There is 1 reply to copy from."));
    }

    #[test]
    fn status_shows_the_model_context_and_session() {
        let mut app = App::new("m".into(), Some("high".into()), 1000, "api.test".into());
        app.set_provider("openai");
        app.context = 250;
        app.turn = 3;
        app.current_session = PathBuf::from("/tmp/rhand-status-session");
        app.cwd = PathBuf::from("/tmp");
        app.input.set_text("/status");
        app.submit();
        let text = flat(&mut app);
        assert!(text.contains("Model") && text.contains("m · high · openai"), "{text}");
        assert!(text.contains("250 tokens of 1000 (25%)"), "{text}");
        assert!(text.contains("/tmp/rhand-status-session"), "{text}");
        assert!(text.contains("Turns") && text.contains("3"), "{text}");
        assert!(text.contains("Snapshots"), "{text}");
    }

    #[test]
    fn diff_and_undo_without_a_checkpoint_say_so() {
        let mut app = App::new("m".into(), None, 1000, String::new());
        app.current_session = PathBuf::from("/tmp/rhand-no-checkpoints");
        app.cwd = PathBuf::from("/tmp");
        app.input.set_text("/diff");
        app.submit();
        assert!(flat(&mut app).contains("Nothing to compare with yet"));

        app.input.set_text("/undo");
        app.submit();
        assert!(flat(&mut app).contains("Nothing to undo in this session."));
    }

}
