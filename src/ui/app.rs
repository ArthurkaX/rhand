//! The full-screen TUI's state: the feed, the input, the live part and the
//! footer. Keys, events and drawing are here; the terminal loop is in `tui`.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::Result;
use crossterm::event::{Event as TermEvent, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line as TextLine, Span as TextSpan};
use ratatui::widgets::Paragraph;

use crate::agent::{HarnessTurn, UserMessage};
use crate::compaction;
use crate::config::EFFORTS;
use crate::events::Event;
use crate::history::{Block as MsgBlock, Msg, Role};
use crate::session::Meta;
use crate::snapshots::Snapshots;
use crate::ui::feed::{Feed, Item, NoticeKind, Receipt};
use crate::ui::format;
use crate::ui::format::{
    bar_width, code_blocks, duration, edit_tool_result, label_text, levels_text, send_to_clipboard,
    tokens_text, tool_result,
};
use crate::ui::input::{self, Completion, Editor, History};
use crate::ui::line;
#[cfg(test)]
use crate::ui::line::LogLine;
use crate::ui::markdown;
use crate::ui::overlay::{Outcome, Overlay, Request};
use crate::ui::repl::{State, Status};
use crate::ui::theme;
use crate::watch::WatchKind;

mod nav;
mod text;
use text::{find_matches, to_text_line};
#[cfg(test)]
use text::{selected_cell, strip_marks};

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Action {
    None,
    Task(String),
    Shell(String),
    Interrupt,
    Quit,
    Clear,
    EditInput(String),
    Suspend,
    Mouse(bool),
    /// A user message carrying pasted images (plain text stays `Task`).
    Message(UserMessage),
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
        if self.anchor <= self.head {
            (self.anchor, self.head)
        } else {
            (self.head, self.anchor)
        }
    }
}

/// How much of a reasoning step the feed shows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ThinkingMode {
    Titles,
    Full,
    Off,
}

impl ThinkingMode {
    fn name(self) -> &'static str {
        match self {
            ThinkingMode::Titles => "titles",
            ThinkingMode::Full => "full",
            ThinkingMode::Off => "off",
        }
    }
}

/// Ctrl-F: find text in the feed, newest match first.
#[derive(Default)]
struct Search {
    query: String,
    matches: Vec<(usize, usize)>,
    at: usize,
}

impl Search {
    fn current(&self) -> Option<(usize, usize)> {
        self.matches.get(self.at).copied()
    }

    fn older(&mut self) {
        if !self.matches.is_empty() {
            self.at = if self.at == 0 {
                self.matches.len() - 1
            } else {
                self.at - 1
            };
        }
    }

    fn newer(&mut self) {
        if !self.matches.is_empty() {
            self.at = (self.at + 1) % self.matches.len();
        }
    }
}

fn watch_limit(seconds: u64) -> String {
    if seconds >= 60 && seconds.is_multiple_of(60) {
        let minutes = seconds / 60;
        if minutes >= 60 && minutes.is_multiple_of(60) {
            format!("{}h", minutes / 60)
        } else {
            format!("{minutes}m")
        }
    } else {
        duration(Duration::from_secs(seconds))
    }
}

#[derive(Clone, Debug)]
struct PendingImage {
    media_type: String,
    data: Vec<u8>,
}

pub struct App {
    model: String,
    effort: Option<String>,
    autocompact: Option<u64>,
    check_interval: u64,
    watch: bool,
    react: u64,
    stall: u64,
    provider: String,
    window: u64,
    context: u64,
    turn: u32,
    title: String,
    feed: Feed,
    /// A command whose modal can still be cancelled: its echo then goes too.
    pending_echo: Option<String>,
    /// The band of your message Alt-↑/↓ last jumped to, highlighted while it is in view.
    focused_message: Option<usize>,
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
    /// When the running command last produced output, for the quiet timer.
    last_output: Instant,
    /// A suspicious line waiting for the reaction timer, and when it matched.
    watch_armed: Option<(WatchKind, Instant)>,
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
    /// Ctrl-X was pressed: the next Ctrl-E edits the input in $EDITOR.
    ctrl_x: bool,
    /// Ctrl-F: the feed search, while it is open.
    search: Option<Search>,
    thinking: ThinkingMode,
    ctrl_d: Option<Instant>,
    /// The last percentage the context warning was printed at.
    warned_pct: u64,
    quit: bool,
    ctrl_c: Option<Instant>,
    feed_area: Rect,
    view_start: usize,
    /// Blank rows above a feed shorter than the viewport, so it sits at the bottom.
    view_pad: usize,
    /// The directory of the session the agent is in, so the picker can skip it.
    current_session: PathBuf,
    /// Where the agent works: `@files` and the picker's folder filter use it.
    cwd: PathBuf,
    overlay: Overlay,
    requests: VecDeque<Request>,
    /// The model's replies, oldest first, for `/copy`.
    replies: Vec<String>,
    /// Whether the mouse is captured by the interface.
    mouse: bool,
    /// The reply currently streaming.
    current_reply: String,
    /// Pasted blocks standing behind `[Pasted text #N +M lines]` placeholders.
    pastes: HashMap<u32, String>,
    next_paste: u32,
    /// Pasted images standing behind `[Image #N]` markers.
    images: HashMap<u32, PendingImage>,
    next_image: u32,
}

impl App {
    pub(super) fn new(model: String, effort: Option<String>, window: u64, host: String) -> Self {
        let history_path = History::path();
        Self {
            model,
            effort,
            autocompact: None,
            check_interval: 60,
            watch: false,
            react: 10,
            stall: 300,
            provider: String::new(),
            window,
            context: 0,
            turn: 0,
            title: String::new(),
            feed: Feed::default(),
            pending_echo: None,
            focused_message: None,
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
            last_output: Instant::now(),
            watch_armed: None,
            last_event: Instant::now(),
            host,
            scroll: 0,
            selection: None,
            status: Status::new(true),
            status_state: State::Idle,
            flash: None,
            esc_at: None,
            ctrl_x: false,
            search: None,
            thinking: ThinkingMode::Titles,
            ctrl_d: None,
            warned_pct: 0,
            quit: false,
            ctrl_c: None,
            feed_area: Rect::default(),
            view_start: 0,
            view_pad: 0,
            current_session: PathBuf::new(),
            cwd: PathBuf::new(),
            overlay: Overlay::None,
            requests: VecDeque::new(),
            replies: Vec::new(),
            mouse: true,
            current_reply: String::new(),
            pastes: HashMap::new(),
            next_paste: 0,
            images: HashMap::new(),
            next_image: 0,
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

    pub(super) fn next_queued(&mut self) -> Option<UserMessage> {
        let text = self.queue.pop_front()?;
        Some(self.user_message(&text))
    }

    pub(super) fn animating(&self) -> bool {
        self.flash_active() || self.selection.is_some()
    }

    /// Points the footer at a session (used at startup and after switch).
    pub(super) fn attach(&mut self, dir: &Path, meta: &Meta) {
        self.current_session = dir.to_path_buf();
        self.cwd = meta.cwd.clone();
        self.history.set_cwd(&self.cwd);
        self.context = meta.context;
        self.turn = meta.turns;
        self.title = meta.title.clone();
        self.warned_pct = 0;
        self.queue.clear();
        self.menu = None;
        self.selection = None;
        self.focused_message = None;
        self.pending_echo = None;
        self.input.clear();
        self.images.clear();
        self.next_image = 0;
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
        #[derive(Default)]
        struct PendingCall {
            name: String,
            command: String,
            description: Option<String>,
            detach: bool,
            old: String,
            new: String,
        }
        let mut pending: HashMap<String, PendingCall> = HashMap::new();
        let mut in_turn = false;
        let mut image_no = 0u32;
        for msg in history {
            match msg.role {
                Role::User => {
                    let mut display = String::new();
                    let mut compacted = false;
                    for block in &msg.blocks {
                        match block {
                            MsgBlock::Text(text) => {
                                if crate::session::is_context_block(text)
                                    || text.starts_with("[meter] ")
                                    || text.starts_with("[harness] ")
                                    || text.starts_with("Your last reply was cut off")
                                {
                                    continue;
                                }
                                if compaction::is_summary_message(text)
                                    || text.starts_with("Summary of the work so far:")
                                {
                                    compacted = true;
                                    continue;
                                }
                                display.push_str(text);
                            }
                            MsgBlock::Image { .. } => {
                                image_no += 1;
                                display.push_str(&format!("[Image #{image_no}]"));
                            }
                            MsgBlock::ToolResult {
                                id,
                                n,
                                content,
                                is_error,
                            } => {
                                let call = pending.remove(id).unwrap_or_default();
                                let (edit, result) = if call.name == "edit" {
                                    (true, edit_tool_result(content, *n, *is_error))
                                } else {
                                    (false, tool_result(content, *n, *is_error))
                                };
                                if edit {
                                    self.feed.start_edit(*n, call.command, call.old, call.new);
                                } else {
                                    self.feed.start_tool(
                                        *n,
                                        call.command,
                                        call.description,
                                        call.detach,
                                    );
                                }
                                self.feed.finish_tool(*n, result);
                            }
                            _ => {}
                        }
                    }
                    if compacted {
                        self.notice("context compacted");
                    }
                    if !display.is_empty() {
                        if in_turn {
                            self.feed.push(Item::Receipt {
                                receipt: Receipt::Done,
                                elapsed: Duration::ZERO,
                            });
                        }
                        self.feed.push(Item::User(display));
                        in_turn = true;
                    }
                }
                Role::Assistant => {
                    for block in &msg.blocks {
                        match block {
                            MsgBlock::Text(text) => {
                                if !text.trim().is_empty() {
                                    self.replies.push(text.clone());
                                    self.feed.push(Item::Assistant {
                                        text: text.clone(),
                                        done: true,
                                    });
                                }
                            }
                            MsgBlock::Thinking(value) => {
                                if let Some(text) = value.get("thinking").and_then(|v| v.as_str()) {
                                    self.add_thinking(text);
                                }
                            }
                            MsgBlock::ToolUse { id, name, input } => {
                                let text = |key: &str| {
                                    input
                                        .get(key)
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("")
                                        .to_string()
                                };
                                let command = if name == "edit" {
                                    text("path")
                                } else {
                                    text("command")
                                };
                                let description = input
                                    .get("description")
                                    .and_then(|v| v.as_str())
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty())
                                    .map(str::to_string);
                                let detach = input
                                    .get("detach")
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(false);
                                pending.insert(
                                    id.clone(),
                                    PendingCall {
                                        name: name.clone(),
                                        command,
                                        description,
                                        detach,
                                        old: text("old"),
                                        new: text("new"),
                                    },
                                );
                            }
                            MsgBlock::ToolResult {
                                id,
                                n,
                                content,
                                is_error,
                            } => {
                                let call = pending.remove(id).unwrap_or_default();
                                let (edit, result) = if call.name == "edit" {
                                    (true, edit_tool_result(content, *n, *is_error))
                                } else {
                                    (false, tool_result(content, *n, *is_error))
                                };
                                if edit {
                                    self.feed.start_edit(*n, call.command, call.old, call.new);
                                } else {
                                    self.feed.start_tool(
                                        *n,
                                        call.command,
                                        call.description,
                                        call.detach,
                                    );
                                }
                                self.feed.finish_tool(*n, result);
                            }
                            MsgBlock::Image { .. } => {}
                        }
                    }
                }
            }
        }
        if in_turn {
            self.feed.push(Item::Receipt {
                receipt: Receipt::Done,
                elapsed: Duration::ZERO,
            });
        }
        self.next_image = image_no;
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
        self.feed.push(Item::Notice {
            text: text.into(),
            kind: NoticeKind::Note,
        });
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

    pub(super) fn set_autocompact(&mut self, threshold: Option<u64>) {
        self.autocompact = threshold;
    }

    pub(super) fn set_check_interval(&mut self, seconds: u64) {
        self.check_interval = seconds;
    }

    pub(super) fn set_watch(&mut self, watch: bool, react: u64, stall: u64) {
        self.watch = watch;
        self.react = react;
        self.stall = stall;
    }

    pub(super) fn session_dir(&self) -> &Path {
        &self.current_session
    }

    pub(super) fn say(&mut self, text: impl Into<String>) {
        self.feed.push(Item::Notice {
            text: text.into(),
            kind: NoticeKind::Note,
        });
    }

    pub(super) fn say_ok(&mut self, text: impl Into<String>) {
        self.feed.push(Item::Notice {
            text: text.into(),
            kind: NoticeKind::Ok,
        });
    }

    pub(super) fn say_warn(&mut self, text: impl Into<String>) {
        self.feed.push(Item::Notice {
            text: text.into(),
            kind: NoticeKind::Warn,
        });
    }

    pub(super) fn clear_flash(&mut self) {
        self.flash = None;
    }

    /// A command that opened no modal after all keeps its echo.
    pub(super) fn clear_pending_echo(&mut self) {
        self.pending_echo = None;
    }

    fn cancel_pending_echo(&mut self) {
        if let Some(text) = self.pending_echo.take() {
            self.feed.remove_command(&text);
        }
    }

    pub(super) fn open_model_picker(&mut self, models: &[String]) {
        if models.is_empty() {
            self.clear_pending_echo();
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
        self.history.set_cwd(cwd);
        if self.cwd != cwd {
            self.cwd = cwd.to_path_buf();
            self.files = None;
        }
    }

    pub(super) fn begin_shell(&mut self, command: &str) {
        self.turn_start = Some(Instant::now());
        self.last_event = Instant::now();
        self.live_tail.clear();
        self.phase = Phase::Running {
            command: command.to_string(),
            started: Instant::now(),
        };
        self.feed.push(Item::Shell {
            command: command.to_string(),
            output: String::new(),
            exit: None,
        });
        self.scroll = 0;
        self.selection = None;
        self.focused_message = None;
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

    /// Puts text into the input (from the history search or a rewind).
    /// The welcome at the top of the screen: name, model, effort, provider, cwd.
    fn add_thinking(&mut self, text: &str) {
        if self.thinking == ThinkingMode::Off {
            return;
        }
        let (title, body) = markdown::thinking_parts(text);
        let Some(title) = title else {
            return;
        };
        let body = (self.thinking == ThinkingMode::Full && !body.is_empty()).then_some(body);
        self.feed.thinking(title, body);
    }

    fn thinking_command(&mut self, arg: &str) {
        let mode = match arg.trim() {
            "" => {
                self.say(format!("Thinking: {}.", self.thinking.name()));
                return;
            }
            "titles" => ThinkingMode::Titles,
            "full" => ThinkingMode::Full,
            "off" => ThinkingMode::Off,
            other => {
                self.say_warn(format!(
                    "{other} is not a thinking mode; use /thinking titles, full or off."
                ));
                return;
            }
        };
        self.thinking = mode;
        self.say(format!("Thinking: {}.", mode.name()));
    }

    pub(super) fn banner(&mut self) {
        let mut meta = self.model.clone();
        if let Some(effort) = &self.effort
            && !effort.is_empty()
        {
            meta.push_str(" · ");
            meta.push_str(effort);
        }
        if !self.provider.is_empty() {
            meta.push_str(" · ");
            meta.push_str(&self.provider);
        }
        self.feed.push(Item::Banner {
            name: format!("rh {}", env!("CARGO_PKG_VERSION")),
            meta,
            cwd: format::short_path(&self.cwd),
        });
    }

    /// The last lines of the feed, printed to the scrollback on the way out.
    pub(super) fn dump(&mut self, width: usize) -> Vec<String> {
        let lines = self.feed.lines(width.max(20));
        let start = lines.len().saturating_sub(5000);
        lines[start..]
            .iter()
            .map(|line| line.plain().trim_end().to_string())
            .collect()
    }

    pub(super) fn set_input(&mut self, text: &str) {
        self.input.set_text(text);
        self.refresh_menu();
    }

    pub(super) fn open_rewind_picker(&mut self, turns: &[(usize, String)]) {
        self.pending_echo = None;
        self.overlay = Overlay::select_turns(turns);
    }

    fn paste(&mut self) {
        self.paste_content(crate::clipboard::paste());
    }

    fn paste_content(&mut self, content: Option<crate::clipboard::Content>) {
        match content {
            Some(crate::clipboard::Content::Text(text)) if !text.is_empty() => {
                self.paste_text(&text)
            }
            Some(crate::clipboard::Content::Image { media_type, data }) => {
                self.paste_image(media_type, data)
            }
            _ => self.flash("Nothing to paste"),
        }
    }

    fn paste_image(&mut self, media_type: String, data: Vec<u8>) {
        self.next_image += 1;
        let n = self.next_image;
        self.images.insert(n, PendingImage { media_type, data });
        self.input.insert_str(&format!("[Image #{n}] "));
        self.refresh_menu();
    }

    fn paste_text(&mut self, data: &str) {
        let data = data.replace("\r\n", "\n").replace('\r', "\n");
        let lines = data.trim_end_matches('\n').matches('\n').count() + 1;
        if data.len() > 1500 || lines > 20 {
            self.next_paste += 1;
            let n = self.next_paste;
            self.pastes.insert(n, data);
            self.input
                .insert_str(&format!("[Pasted text #{n} +{lines} lines] "));
        } else {
            self.input.insert_str(&data);
        }
        self.refresh_menu();
    }

    fn expand_pastes(&self, text: &str) -> String {
        let mut out = text.to_string();
        for (n, body) in &self.pastes {
            let lines = body.trim_end_matches('\n').matches('\n').count() + 1;
            out = out.replace(&format!("[Pasted text #{n} +{lines} lines]"), body);
        }
        out
    }

    /// Replaces `[Image #N]` markers with image blocks, keeping the text
    /// around and between them as text blocks.
    fn user_message(&self, text: &str) -> UserMessage {
        const PREFIX: &str = "[Image #";
        let mut blocks = Vec::new();
        let mut last = 0usize;
        let mut at = 0usize;
        let mut found = false;
        while let Some(rel) = text[at..].find(PREFIX) {
            let start = at + rel;
            let inner_start = start + PREFIX.len();
            let Some(rel_end) = text[inner_start..].find(']') else {
                break;
            };
            let end = inner_start + rel_end + 1;
            let digits = &text[inner_start..end - 1];
            let n = (!digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()))
                .then(|| digits.parse::<u32>().ok())
                .flatten();
            if let Some(image) = n.and_then(|n| self.images.get(&n)) {
                if start > last {
                    blocks.push(MsgBlock::Text(text[last..start].to_string()));
                }
                blocks.push(MsgBlock::Image {
                    media_type: image.media_type.clone(),
                    data: crate::base64::encode(&image.data),
                });
                last = end;
                found = true;
            }
            at = end;
        }
        if !found {
            return UserMessage {
                label: text.to_string(),
                blocks: vec![MsgBlock::Text(text.to_string())],
            };
        }
        if last < text.len() {
            blocks.push(MsgBlock::Text(text[last..].to_string()));
        }
        UserMessage {
            label: text.to_string(),
            blocks,
        }
    }

    pub(super) fn set_title(&mut self, title: &str) {
        self.title = title.to_string();
    }

    pub(super) fn show_error(&mut self, text: impl Into<String>) {
        self.feed.push(Item::Notice {
            text: text.into(),
            kind: NoticeKind::Warn,
        });
    }

    pub(super) fn open_picker(&mut self, startup: bool) {
        if !startup {
            let base = crate::session::base();
            let any = crate::session::list_in(&base, None)
                .iter()
                .any(|entry| entry.dir != self.current_session);
            if !any {
                self.say("No earlier sessions.");
                return;
            }
        }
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
        self.focused_message = None;
        self.set_status(State::Working);
    }

    pub(super) fn begin_harness_turn(&mut self, turn: &HarnessTurn) {
        self.turn_start = Some(Instant::now());
        self.last_event = Instant::now();
        self.streamed = 0;
        self.current_reply.clear();
        self.phase = Phase::Thinking;
        self.feed.push(Item::Harness(turn.notes.clone()));
        if let Some(user) = &turn.user {
            self.feed.push(Item::User(user.label.clone()));
        }
        self.scroll = 0;
        self.selection = None;
        self.focused_message = None;
        self.set_status(State::Working);
    }

    #[cfg(test)]
    pub(super) fn input_text(&self) -> String {
        self.input.text()
    }

    pub(super) fn end_turn(&mut self, outcome: &TurnOutcome) {
        let elapsed = self
            .turn_start
            .map(|start| start.elapsed())
            .unwrap_or_default();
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
            // The banner says who and where; the prompt size is a headless detail.
            Event::Startup { .. } => {}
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
            Event::Thinking(text) => self.add_thinking(&text),
            Event::ToolStart {
                n,
                command,
                description,
                detach,
            } => {
                self.live_tail.clear();
                self.live_for = n;
                self.last_output = Instant::now();
                self.watch_armed = None;
                self.phase = Phase::Running {
                    command: command.clone(),
                    started: Instant::now(),
                };
                // A detached job gets its own line when it starts; it never finishes.
                if !detach {
                    self.feed.start_tool(n, command, description, detach);
                }
            }
            Event::EditStart { n, path, old, new } => {
                self.live_tail.clear();
                self.live_for = n;
                self.last_output = Instant::now();
                self.watch_armed = None;
                self.phase = Phase::Running {
                    command: format!("edit {path}"),
                    started: Instant::now(),
                };
                self.feed.start_edit(n, path, old, new);
            }
            Event::ToolOutput { n, output } => {
                if matches!(self.phase, Phase::Running { .. }) {
                    self.live_for = n;
                    self.live_tail = output;
                    self.last_output = Instant::now();
                    self.watch_armed = None;
                }
            }
            Event::Retry { seconds, text } => {
                self.phase = Phase::Retrying {
                    until: Instant::now() + Duration::from_secs(seconds),
                    text,
                };
            }
            Event::Watch { n, quiet, armed } => {
                if n == self.live_for {
                    let now = Instant::now();
                    self.last_output = now.checked_sub(quiet).unwrap_or(now);
                    self.watch_armed = armed
                        .map(|(kind, elapsed)| (kind, now.checked_sub(elapsed).unwrap_or(now)));
                }
            }
            Event::ToolDone(result) => {
                self.watch_armed = None;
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
                text: format!("context compacted: {before} → {after} tokens"),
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
                if crate::clipboard::pasteable_text(&text) {
                    self.paste_text(&text);
                } else {
                    self.flash("Pasted data is not text; skipped");
                }
                Action::None
            }
            _ => Action::None,
        }
    }

    fn on_key(&mut self, key: KeyEvent) -> Action {
        if key.kind == KeyEventKind::Release {
            return Action::None;
        }
        let jump = (key.modifiers.contains(KeyModifiers::ALT)
            || key.modifiers.contains(KeyModifiers::CONTROL))
            && matches!(key.code, KeyCode::Up | KeyCode::Down);
        if !jump {
            self.focused_message = None;
        }
        if self.overlay.is_open() {
            return self.overlay_key(key);
        }
        if self.search.is_some() {
            return self.search_key(key);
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
            if self
                .ctrl_c
                .is_some_and(|at| at.elapsed() < Duration::from_millis(1500))
            {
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
                if self
                    .ctrl_d
                    .is_some_and(|at| at.elapsed() < Duration::from_secs(3))
                {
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
        if ctrl && key.code == KeyCode::Char('f') {
            self.search = Some(Search::default());
            self.menu = None;
            return Action::None;
        }
        if ctrl && key.code == KeyCode::Char('l') {
            return Action::Clear;
        }
        if ctrl && key.code == KeyCode::Char('r') {
            self.pending_echo = None;
            let entries = self.history.recent();
            if entries.is_empty() {
                self.flash("Nothing sent yet");
            } else {
                self.overlay = Overlay::select_history(&entries);
            }
            return Action::None;
        }
        if ctrl && key.code == KeyCode::Char('g') {
            return Action::EditInput(self.expand_pastes(&self.input.text()));
        }
        if ctrl && key.code == KeyCode::Char('v') {
            self.paste();
            return Action::None;
        }
        if ctrl && key.code == KeyCode::Char('z') {
            return Action::Suspend;
        }
        if alt && key.code == KeyCode::Char('p') {
            if self.busy() {
                self.flash("Alt-P switches the model once it is done (esc stops it)");
            } else {
                self.flash("Listing the models…");
                self.requests.push_back(Request::ListModels);
            }
            return Action::None;
        }
        if ctrl && key.code == KeyCode::Char('x') {
            self.ctrl_x = true;
            return Action::None;
        }
        if ctrl && key.code == KeyCode::Char('e') && std::mem::take(&mut self.ctrl_x) {
            return Action::EditInput(self.expand_pastes(&self.input.text()));
        }
        self.ctrl_x = false;
        if ctrl && key.code == KeyCode::End {
            self.scroll = 0;
            return Action::None;
        }
        if (alt || ctrl) && key.code == KeyCode::Up {
            self.jump_message(-1);
            return Action::None;
        }
        if (alt || ctrl) && key.code == KeyCode::Down {
            self.jump_message(1);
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
                if self
                    .esc_at
                    .is_some_and(|at| at.elapsed() < Duration::from_secs(1))
                {
                    self.clear_input_to_history("Cleared");
                    self.esc_at = None;
                } else {
                    self.esc_at = Some(Instant::now());
                    self.flash("Esc again to clear the input");
                }
            } else if self
                .esc_at
                .is_some_and(|at| at.elapsed() < Duration::from_secs(1))
            {
                self.esc_at = None;
                self.requests.push_back(Request::ListTurns);
            } else {
                self.esc_at = Some(Instant::now());
                self.flash("Esc again to rewind");
            }
            return Action::None;
        }
        self.esc_at = None;

        if key.code == KeyCode::Char('?') && !ctrl && !alt && self.input.is_blank() {
            self.menu = None;
            self.pending_echo = None;
            self.overlay = Overlay::help();
            return Action::None;
        }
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
                self.flash(if expanded {
                    "every command and its output"
                } else {
                    "summaries"
                });
            }
            KeyCode::Char('a') if ctrl => self.input.home(),
            KeyCode::Char('e') if ctrl => self.input.end(),
            KeyCode::Char(c) if !ctrl && !alt => {
                self.input.insert(c);
                self.refresh_menu();
            }
            KeyCode::Backspace => {
                if !self.input.delete_placeholder(true) {
                    self.input.backspace();
                }
                self.refresh_menu();
            }
            KeyCode::Delete => {
                if !self.input.delete_placeholder(false) {
                    self.input.delete();
                }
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
        let text = self.expand_pastes(&self.input.text());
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

    fn search_key(&mut self, key: KeyEvent) -> Action {
        let Some(mut search) = self.search.take() else {
            return Action::None;
        };
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => return Action::None,
            KeyCode::Char('c') if ctrl => return Action::None,
            KeyCode::Char('f') if ctrl => return Action::None,
            KeyCode::Enter | KeyCode::Char('n') => {
                search.older();
                self.search = Some(search);
            }
            KeyCode::Char('N') => {
                search.newer();
                self.search = Some(search);
            }
            KeyCode::Up => {
                search.older();
                self.search = Some(search);
            }
            KeyCode::Down => {
                search.newer();
                self.search = Some(search);
            }
            KeyCode::Backspace => {
                search.query.pop();
                self.search_refresh(&mut search);
                self.search = Some(search);
            }
            KeyCode::Char(c) if !ctrl && !key.modifiers.contains(KeyModifiers::ALT) => {
                search.query.push(c);
                self.search_refresh(&mut search);
                self.search = Some(search);
            }
            KeyCode::End => {
                self.scroll = 0;
                self.search = Some(search);
            }
            KeyCode::PageDown => {
                self.scroll_down(10);
                self.search = Some(search);
            }
            KeyCode::PageUp => {
                self.scroll_up(10);
                self.search = Some(search);
            }
            _ => self.search = Some(search),
        }
        Action::None
    }

    fn search_refresh(&mut self, search: &mut Search) {
        let width = (self.feed_area.width as usize).max(20);
        let lines = self.feed.lines(width);
        search.matches = find_matches(lines, &search.query);
        search.at = search.matches.len().saturating_sub(1);
    }

    fn overlay_key(&mut self, key: KeyEvent) -> Action {
        let outcome = self.overlay.key(key);
        if matches!(outcome, Outcome::None) && !self.overlay.is_open() {
            self.cancel_pending_echo();
        }
        match outcome {
            Outcome::None => Action::None,
            Outcome::Quit => Action::Quit,
            Outcome::Request(request) => {
                self.pending_echo = None;
                self.requests.push_back(request);
                Action::None
            }
        }
    }

    fn submit(&mut self) -> Action {
        let text = self.expand_pastes(&self.input.text());
        if text.trim().is_empty() {
            self.input.clear();
            self.menu = None;
            return Action::None;
        }
        self.pending_echo = None;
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
            let waiting = matches!(
                name,
                "new"
                    | "clear"
                    | "fork"
                    | "branch"
                    | "resume"
                    | "rename"
                    | "undo"
                    | "model"
                    | "effort"
                    | "autocompact"
                    | "context"
            );
            if waiting && self.busy() {
                self.input.set_text(&text);
                self.flash(format!(
                    "/{name} runs once the model is done; it is back in the input (esc stops the model)"
                ));
                return Action::None;
            }
            self.feed.push(Item::Command(text.trim().to_string()));
            let cancelable = match name {
                "resume" | "undo" => true,
                "rename" | "effort" | "model" => arg.is_empty(),
                "copy" => arg == "code" || arg.starts_with("code "),
                _ => false,
            };
            if cancelable {
                self.pending_echo = Some(text.trim().to_string());
            }
            match name {
                "quit" | "exit" => return Action::Quit,
                "help" => self.feed.push(Item::Help),
                "clear" | "new" => self.requests.push_back(Request::New),
                "fork" | "branch" => self.requests.push_back(Request::Fork),
                "resume" => self.open_picker(false),
                "rename" if arg.is_empty() => {
                    self.overlay = Overlay::prompt_rename_current(&self.title);
                }
                "rename" => self
                    .requests
                    .push_back(Request::RenameCurrent(arg.to_string())),
                "diff" => self.show_diff(arg),
                "undo" => self.preview_undo(),
                "copy" => self.copy_command(arg),
                "context" => self.requests.push_back(Request::EditContext),
                "model" => self.model_command(arg),
                "effort" => self.effort_command(arg),
                "autocompact" => self.autocompact_command(arg),
                "status" => self.show_status(),
                "thinking" => self.thinking_command(arg),
                "mouse" => {
                    self.mouse = !self.mouse;
                    self.flash(if self.mouse {
                        "mouse capture on · the wheel scrolls, drag copies"
                    } else {
                        "mouse capture off · the terminal selects"
                    });
                    return Action::Mouse(self.mouse);
                }
                other => {
                    let names: Vec<&str> = input::COMMANDS.iter().map(|(name, _)| *name).collect();
                    let hint = format::closest(&format!("/{other}"), &names)
                        .map(|found| format!(" Did you mean {found}?"))
                        .unwrap_or_default();
                    self.feed.push(Item::Notice {
                        text: format!(
                            "No command /{other}.{hint} /help lists them; a space first sends it to the model."
                        ),
                        kind: NoticeKind::Warn,
                    });
                    self.input.set_text(&text);
                }
            }
            if self.pending_echo.is_some()
                && !self.overlay.is_open()
                && !(name == "model" && arg.is_empty())
            {
                self.pending_echo = None;
            }
            return Action::None;
        }
        if self.busy() {
            self.queue.push_back(text);
            self.flash("queued · it goes at the next step");
            return Action::None;
        }
        let message = self.user_message(&text);
        if message
            .blocks
            .iter()
            .any(|block| matches!(block, MsgBlock::Image { .. }))
        {
            Action::Message(message)
        } else {
            Action::Task(text)
        }
    }

    fn show_diff(&mut self, arg: &str) {
        let snaps = Snapshots::new(&self.current_session, &self.cwd);
        if let Some(reason) = snaps.disabled() {
            self.say_warn(reason.to_string());
            return;
        }
        let entries = snaps.checkpoints();
        let Some(last) = entries.last() else {
            self.say(
                "Nothing to compare with yet: the files are recorded when you send a message.",
            );
            return;
        };
        let every = arg == "all" || arg.starts_with("all ");
        let path = if every {
            arg.strip_prefix("all").unwrap_or("").trim()
        } else {
            arg.trim()
        };
        let base = if every { &entries[0] } else { last };
        let text = match snaps.diff(&base.commit, (!path.is_empty()).then_some(path)) {
            Ok(text) => text,
            Err(e) => {
                self.show_error(format!("Could not compare the files: {e:#}"));
                return;
            }
        };
        let which = if every && entries.len() > 1 {
            "your first message"
        } else {
            "your last message"
        };
        let mut since = format!("since {which}, “{}”", label_text(&base.label));
        if !every && entries.len() > 1 {
            since.push_str(" (/diff all: the whole session)");
        }
        if text.trim().is_empty() {
            let where_ = if path.is_empty() {
                String::new()
            } else {
                format!(" in {path}")
            };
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
        self.feed.push(Item::Notice {
            text: listing,
            kind: NoticeKind::Note,
        });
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
        let n = if nth.is_empty() {
            1
        } else {
            nth.parse::<usize>().unwrap_or(0)
        };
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
        let which = if n == 1 {
            "last reply".to_string()
        } else {
            format!("reply {n} from the end")
        };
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
            self.say_warn(format!(
                "{} takes the effort {}",
                self.model,
                levels_text(&EFFORTS)
            ));
        }
    }

    fn autocompact_command(&mut self, arg: &str) {
        let arg = arg.trim();
        if arg.is_empty() {
            let window = if self.window > 0 {
                format!(" · context window {}", self.window)
            } else {
                String::new()
            };
            let state = match self.autocompact {
                Some(tokens) => format!("{tokens} tokens"),
                None => "off".to_string(),
            };
            self.say(format!("Autocompact: {state}{window}"));
            return;
        }
        if arg.eq_ignore_ascii_case("off") {
            self.requests.push_back(Request::SetAutocompact(None));
            return;
        }
        match compaction::parse_limit(arg) {
            Ok(tokens) => self
                .requests
                .push_back(Request::SetAutocompact(Some(tokens))),
            Err(_) => self.say_warn(
                "Use /autocompact 300k, /autocompact 300000, /autocompact 1m or /autocompact off.",
            ),
        }
    }

    fn show_status(&mut self) {
        let pct = if self.window > 0 {
            format!(
                " ({:.0}%)",
                self.context as f64 / self.window as f64 * 100.0
            )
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
                format!(
                    "{count} checkpoint{} · /diff, /undo",
                    if count == 1 { "" } else { "s" }
                )
            }
        };
        let effort = self.effort.as_deref().unwrap_or("default");
        let provider = if self.provider.is_empty() {
            "?"
        } else {
            &self.provider
        };
        let rows = vec![
            (
                "Model".to_string(),
                format!("{} · {effort} · {provider}", self.model),
            ),
            ("Endpoint".to_string(), self.host.clone()),
            ("Context".to_string(), context),
            (
                "Autocompact".to_string(),
                match self.autocompact {
                    Some(tokens) => format!("{tokens} tokens"),
                    None => "off".to_string(),
                },
            ),
            (
                "Session".to_string(),
                self.current_session.display().to_string(),
            ),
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
        self.flash
            .as_ref()
            .is_some_and(|(_, until)| Instant::now() < *until)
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
        menu.completion
            .items
            .get(menu.at)
            .map(|item| item.insert.clone())
    }

    fn accept_menu(&mut self) {
        let Some(menu) = self.menu.take() else {
            return;
        };
        let Some(item) = menu.completion.items.get(menu.at).cloned() else {
            return;
        };
        let folder = item.insert.ends_with('/');
        self.input
            .replace_range(menu.completion.start, menu.completion.end, &item.insert);
        self.menu = None;
        if folder {
            self.refresh_menu();
        }
    }

    pub(super) fn render(&mut self, frame: &mut Frame) {
        let area = frame.area();
        let width = area.width as usize;
        if area.height < 6 || width < 20 {
            frame.render_widget(Paragraph::new("rh: the terminal is too small"), area);
            return;
        }

        if self.overlay.is_open() {
            let max = area.height.saturating_sub(2).max(4);
            let height = self.overlay.height(max).max(4);
            let rows = Layout::vertical([
                Constraint::Min(1),
                Constraint::Length(1),
                Constraint::Length(height),
            ])
            .split(area);
            self.feed_area = rows[0];
            let text = self.visible_feed(width);
            frame.render_widget(Paragraph::new(text), rows[0]);
            self.overlay.render(frame, rows[2]);
            return;
        }

        let input_rows = self.input.visual_rows(width.saturating_sub(2));
        let cursor_row = input_rows
            .iter()
            .position(|row| row.cursor.is_some())
            .unwrap_or(0);
        let input_h = if self.search.is_some() {
            1
        } else {
            input_rows.len().clamp(1, 12) as u16
        };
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
        if self.search.is_some() {
            self.render_search(frame, rows[4]);
        } else {
            self.render_input(frame, rows[4], &input_rows, cursor_row, shell);
        }
        frame.render_widget(Paragraph::new(rule), rows[5]);

        if menu_h > 0 {
            let lines = self.menu_lines(width);
            frame.render_widget(Paragraph::new(lines), rows[6]);
        } else {
            let footer = self.footer(width);
            frame.render_widget(Paragraph::new(footer), rows[6]);
        }
    }

    fn visible_feed(&mut self, width: usize) -> Vec<TextLine<'static>> {
        let height = self.feed_area.height as usize;
        let selection = self.selection.map(Selection::ordered);
        let (matches, current, query_len) = match &self.search {
            Some(search) => (
                search.matches.clone(),
                search.current(),
                search.query.chars().count(),
            ),
            None => (Vec::new(), None, 0),
        };
        let band = self
            .focused_message
            .and_then(|index| self.feed.user_band_at(index));
        let lines = self.feed.lines(width);
        let total = lines.len();
        self.scroll = self.scroll.min(total.saturating_sub(height));
        if let Some((line, _)) = current {
            let start = total.saturating_sub(height + self.scroll);
            if line < start || line >= start + height {
                let desired = line.saturating_sub(height / 2);
                self.scroll = total.saturating_sub(desired + height);
            }
        }
        let start = total.saturating_sub(height + self.scroll);
        self.view_start = start;
        let end = (start + height).min(total);
        let pad = height.saturating_sub(end - start);
        self.view_pad = pad;
        let mut out: Vec<TextLine<'static>> = std::iter::repeat_with(TextLine::default)
            .take(pad)
            .collect();
        out.extend(lines[start..end].iter().enumerate().map(|(offset, line)| {
            let index = start + offset;
            let focused = band.is_some_and(|(first, last)| index >= first && index < last);
            to_text_line(
                line, selection, index, &matches, query_len, current, focused,
            )
        }));
        if self.scroll > 0 && !out.is_empty() {
            let hint = format!("  ↓ {} newer lines · PgDn or Ctrl-End", self.scroll);
            *out.last_mut().expect("a visible line") =
                TextLine::from(TextSpan::styled(line::cut(&hint, width), line::dim()));
        }
        out
    }

    fn render_search(&mut self, frame: &mut Frame, area: Rect) {
        let search = self
            .search
            .as_ref()
            .expect("the search row is only drawn while searching");
        let line = TextLine::from(vec![
            TextSpan::styled("⌕ ", line::accent()),
            TextSpan::styled("search: ", line::dim()),
            TextSpan::styled(search.query.clone(), Style::default()),
        ]);
        frame.render_widget(Paragraph::new(line), area);
        let x = area.x
            + (2 + 8 + line::width(&search.query)).min(area.width.saturating_sub(1) as usize)
                as u16;
        frame.set_cursor_position((x, area.y));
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
        let total = items.len();
        let count = total.min(8);
        let start = menu
            .at
            .saturating_sub(count / 2)
            .min(total.saturating_sub(count));
        let label_w = (items
            .iter()
            .map(|i| line::width(&i.label))
            .max()
            .unwrap_or(0)
            + 3)
        .min(40)
        .min(width.saturating_sub(4).max(10));
        let mut lines: Vec<TextLine<'static>> = items
            .iter()
            .enumerate()
            .skip(start)
            .take(count)
            .map(|(pos, item)| {
                let selected = pos == menu.at;
                let mut line = TextLine::from(TextSpan::styled(
                    if selected { " ❯ " } else { "   " },
                    line::accent_plain(),
                ));
                let label = line::cut(&item.label, label_w.saturating_sub(1).max(1));
                let style = if selected {
                    line::accent()
                } else {
                    Style::default()
                };
                line.push_span(TextSpan::styled(
                    format!("{label:<width$}", width = label_w),
                    style,
                ));
                if !item.desc.is_empty() && width.saturating_sub(label_w + 4) >= 12 {
                    line.push_span(TextSpan::styled(
                        line::cut(&item.desc, width.saturating_sub(label_w + 4)),
                        if selected {
                            line::accent_plain()
                        } else {
                            line::dim()
                        },
                    ));
                }
                line
            })
            .collect();
        if total > 8 {
            lines.push(TextLine::from(TextSpan::styled(
                format!("   {} of {} · ↑↓ for more", menu.at + 1, total),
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
        let elapsed = self
            .turn_start
            .map(|start| start.elapsed())
            .unwrap_or_default();
        let phase = elapsed.as_secs_f64();
        let pulse = 0.5 + 0.5 * (phase * std::f64::consts::TAU / 2.6).sin();
        let dot = line::blend(
            line::dim().fg.unwrap_or(theme::current().text),
            theme::current().accent,
            0.35 + 0.65 * pulse,
        );
        let (doing, tail_extra) = match &self.phase {
            Phase::Retrying { until, text } => {
                let left = until.saturating_duration_since(now).as_secs();
                (format!("Retrying in {left}s · {text}"), None)
            }
            Phase::Running { command, .. } => ("Running".to_string(), Some(command.clone())),
            Phase::Writing => ("Writing".to_string(), None),
            Phase::Thinking => {
                if self.last_event.elapsed() > Duration::from_secs(5) {
                    let host = if self.host.is_empty() {
                        "the model".to_string()
                    } else {
                        self.host.clone()
                    };
                    (format!("Waiting for {host} to answer"), None)
                } else {
                    ("Thinking".to_string(), None)
                }
            }
            Phase::Idle => return Vec::new(),
        };
        let mut spans = vec![TextSpan::styled(" ● ", Style::new().fg(dot))];
        for span in line::shimmer(&format!("{doing}…"), line::text(), phase) {
            spans.push(TextSpan::styled(span.text, span.style));
        }
        let tokens = self.streamed / 4;
        let mut tail = format!("  {}", duration(elapsed));
        if let Phase::Running { started, .. } = &self.phase {
            if self.watch {
                let quiet = self.last_output.elapsed();
                tail.push_str(&format!(
                    " · quiet {} / {}",
                    duration(quiet),
                    watch_limit(self.stall)
                ));
                if let Some((kind, at)) = self.watch_armed {
                    let left = self.react.saturating_sub(at.elapsed().as_secs());
                    tail.push_str(&format!(" · suspicious: {}, {}s", kind.label(), left));
                }
            } else {
                let check_in = self
                    .check_interval
                    .saturating_sub(started.elapsed().as_secs());
                tail.push_str(&format!(" · check in {check_in}s"));
            }
        }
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
                TextSpan::styled(line::cut(first, width.saturating_sub(12)), Style::default()),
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
        let search_hint = self.search.as_ref().map(|search| {
            if search.query.is_empty() {
                "type to search".to_string()
            } else if search.matches.is_empty() {
                "no match".to_string()
            } else {
                format!(
                    "{} of {} · enter/n older · N newer · esc close",
                    search.at + 1,
                    search.matches.len()
                )
            }
        });
        let hint = search_hint.clone().unwrap_or_else(|| {
            if self.busy() {
                "enter queues a message".to_string()
            } else if self.shell_mode() {
                "! shell · runs here, the model does not see it".to_string()
            } else {
                "? for shortcuts".to_string()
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

        let hint_style = if search_hint.is_some() {
            line::dim()
        } else if flash.is_some() {
            line::warn()
        } else {
            line::dim()
        };
        let left_w = line::width(&left);
        let hint_w = line::width(&hint);
        let right_w: usize = right.iter().map(|(text, _)| line::width(text)).sum();
        let with_hint = !hint.is_empty();
        let fits = |hint: bool, right: bool| {
            left_w + 3 + if hint { hint_w } else { 0 } + if right { right_w } else { 0 } + 2
                <= width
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

#[cfg(test)]
mod tests;
