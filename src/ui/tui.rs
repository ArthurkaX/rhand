//! The terminal loop: raw mode, the alternate screen, the tick and the select
//! between the agent's turn, terminal events and the event channel.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use anyhow::{Context, Result};
use crossterm::event::{
    Event as TermEvent, EventStream, KeyCode, KeyEventKind, KeyModifiers, KeyboardEnhancementFlags,
    PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use crossterm::style::Print;
use crossterm::{cursor, execute, terminal};
use futures_util::StreamExt;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::MissedTickBehavior;

use crate::agent::{Agent, HarnessTurn, TranscriptLoad, TurnResult, UserMessage};
use crate::runtime::events::Event;
use crate::session;
use crate::ui::app::{Action, App, TurnOutcome};
use crate::ui::format::undo_note;
use crate::ui::overlay::Request;
use crate::ui::repl::State;

pub struct UiSettings {
    pub host: String,
}

/// The one place the interface takes its settings from the agent, both at
/// startup and after `/resume` switches to another project.
pub(super) fn apply_agent_settings(app: &mut App, agent: &Agent) {
    app.apply_settings(&agent.settings());
}

/// What `/restart` execs: the binary path taken once at startup and the
/// startup flags the new process needs. The model is not forwarded: the
/// session's own choices restore it on resume, and `-m` would override them.
#[derive(Clone, Debug)]
pub struct Restart {
    pub exe: PathBuf,
    pub config: Option<PathBuf>,
    pub provider: Option<crate::config::ProviderKind>,
}

impl Restart {
    pub fn args(&self, session_id: &str) -> Vec<OsString> {
        let mut args = vec![OsString::from(format!("--resume={session_id}"))];
        if let Some(config) = &self.config {
            args.push(OsString::from("--config"));
            args.push(config.clone().into_os_string());
        }
        if let Some(provider) = self.provider {
            args.push(OsString::from("-p"));
            args.push(OsString::from(match provider {
                crate::config::ProviderKind::Anthropic => "anthropic",
                crate::config::ProviderKind::Openai => "openai",
            }));
        }
        args
    }

    pub fn command(&self, session_id: &str) -> Command {
        let mut cmd = Command::new(&self.exe);
        cmd.args(self.args(session_id));
        cmd
    }
}

/// Why `/restart` cannot run; checked before the TUI is left.
fn restart_refusal(running_jobs: usize, exe: &Path) -> Option<String> {
    if running_jobs > 0 {
        return Some(format!(
            "Cannot restart: {running_jobs} background job{} still running. Finish {} first.",
            if running_jobs == 1 { "" } else { "s" },
            if running_jobs == 1 { "it" } else { "them" },
        ));
    }
    if !exe.is_file() {
        return Some(format!(
            "Cannot restart: {} was not found. The session is still open.",
            exe.display()
        ));
    }
    None
}

enum PendingTurn {
    User(UserMessage),
    Harness(HarnessTurn),
}

/// Starts a harness turn when events are waiting, joining the user's message
/// if there is one; otherwise it is just the user's next turn.
fn pending_turn(agent: &mut Agent, user: Option<UserMessage>) -> Option<PendingTurn> {
    if agent.has_pending_events() {
        agent.take_harness_turn(user).map(PendingTurn::Harness)
    } else {
        user.map(PendingTurn::User)
    }
}

/// An idle tick with pending events starts a harness turn from the notes and
/// an already submitted queued message; the input draft is never touched.
fn idle_wake(agent: &mut Agent, app: &mut App) -> Option<PendingTurn> {
    if !agent.has_pending_events() {
        return None;
    }
    pending_turn(agent, app.next_queued())
}

pub async fn run(
    mut agent: Agent,
    mut rx: UnboundedReceiver<Event>,
    settings: UiSettings,
    picker: bool,
    restart: Restart,
    first: Option<String>,
) -> Result<()> {
    let UiSettings { host } = settings;
    let mut app = App::new(String::new(), None, 0, host);
    app.use_inbox(agent.inbox());
    apply_agent_settings(&mut app, &agent);
    app.set_provider(agent.provider_name());
    app.announce_idle();
    // The banner and the resume notice were queued before the app existed.
    let mut early = Vec::new();
    while let Ok(event) = rx.try_recv() {
        early.push(event);
    }
    let snapshot = agent.snapshot();
    app.attach(&snapshot.dir, &snapshot.meta);
    app.set_cwd(&snapshot.cwd);
    app.banner();
    for event in early {
        app.on_event(event);
    }
    app.replay(&snapshot.history);
    if picker {
        app.open_picker(true);
    }
    if let Some(task) = first {
        app.queue_task(task);
    }
    let mut terminal = enter()?;
    let guard = Guard;
    let mut events = EventStream::new();
    let mut tick = tokio::time::interval(Duration::from_millis(90));
    tick.set_missed_tick_behavior(MissedTickBehavior::Delay);

    let result = event_loop(
        &mut agent,
        &mut app,
        &mut terminal,
        &mut events,
        &mut rx,
        &mut tick,
        &restart,
    )
    .await;
    let restarting = result.is_ok() && app.wants_restart();
    if restarting {
        // The new process resumes this very directory, even when it is empty.
        agent.save_now();
    }
    agent.shutdown_jobs();
    drain(&mut rx, &mut app);
    let width = terminal
        .size()
        .map(|size| size.width as usize)
        .unwrap_or(80);
    let dump = app.dump(width);
    let (input, output) = agent.totals();
    if !restarting {
        agent.discard_if_empty();
    }
    drop(guard);
    // Back in the scrollback: the conversation and how to come back to it.
    let mut out = std::io::stdout().lock();
    for line in &dump {
        let _ = writeln!(out, "{line}");
    }
    if !dump.is_empty() {
        let _ = writeln!(
            out,
            "Session saved · {} in · {} out · rh -c resumes it here",
            crate::ui::format::tokens_text(input),
            crate::ui::format::tokens_text(output)
        );
    }
    let _ = out.flush();
    if restarting {
        let id = agent.session_id();
        let mut command = restart.command(&id);
        let err = command.exec();
        return Err(anyhow::anyhow!(
            "could not exec {}: {err}\nRun: rh -r {id}",
            restart.exe.display()
        ));
    }
    result
}

async fn event_loop(
    agent: &mut Agent,
    app: &mut App,
    terminal: &mut Terminal<CrosstermBackend<std::io::Stdout>>,
    events: &mut EventStream,
    rx: &mut UnboundedReceiver<Event>,
    tick: &mut tokio::time::Interval,
    restart: &Restart,
) -> Result<()> {
    let mut next: Option<PendingTurn> = pending_turn(agent, app.next_queued());
    let mut steered: VecDeque<UserMessage> = VecDeque::new();
    let mut dirty = true;
    loop {
        if app.wants_quit() || app.wants_restart() {
            return Ok(());
        }
        if let Some(turn) = next.take() {
            match &turn {
                PendingTurn::User(user) => app.begin_user_turn(user),
                PendingTurn::Harness(harness) => app.begin_harness_turn(harness),
            }
            draw(terminal, app)?;
            let (outcome, more) = run_turn(agent, app, terminal, events, rx, tick, &turn).await?;
            steered.extend(more);
            drain(rx, app);
            let quit = app.wants_quit();
            app.end_turn(&outcome);
            agent.report_jobs();
            apply_requests(agent, app, terminal, restart).await?;
            drain(rx, app);
            if quit || app.wants_restart() {
                return Ok(());
            }
            let user = steered.pop_front().or_else(|| app.next_queued());
            next = pending_turn(agent, user);
            dirty = true;
            continue;
        }

        app.set_status(State::Idle);
        if std::mem::take(&mut dirty) {
            draw(terminal, app)?;
        }
        tokio::select! {
            event = events.next() => {
                match event {
                    Some(Ok(event)) => match app.on_term(event) {
                        Action::Task(task) => {
                            agent.poll_jobs();
                            next = pending_turn(agent, Some(UserMessage::text(task)));
                        }
                        Action::Message(message) => {
                            agent.poll_jobs();
                            next = pending_turn(agent, Some(message));
                        }
                        Action::Steer(message) => {
                            agent.poll_jobs();
                            next = pending_turn(agent, Some(message));
                        }
                        Action::Shell(command) => {
                            run_shell(app, terminal, events, tick, &command).await?;
                            next = pending_turn(agent, app.next_queued());
                        }
                        Action::Quit => return Ok(()),
                        Action::Clear => {
                            terminal.clear()?;
                            app.reset_terminal_images();
                        }
                        Action::EditInput(draft) => edit_input(app, terminal, &draft)?,
                        Action::Suspend => suspend(terminal, app)?,
                        Action::Mouse(on) => set_mouse(on)?,
                        Action::Interrupt | Action::None => {}
                    },
                    Some(Err(e)) => return Err(e).context("reading terminal events"),
                    None => return Ok(()),
                }
                dirty = true;
            }
            event = rx.recv() => {
                if let Some(event) = event {
                    app.on_event(event);
                    dirty = true;
                }
            }
            _ = tick.tick() => {
                agent.poll_jobs();
                if let Some(turn) = idle_wake(agent, app) {
                    next = Some(turn);
                }
                dirty = app.animating();
            }
        }
        apply_requests(agent, app, terminal, restart).await?;
        if drain(rx, app) {
            dirty = true;
        }
        if app.wants_quit() || app.wants_restart() {
            return Ok(());
        }
    }
}

/// Commands leave the app as requests: the agent is not the app's.
async fn apply_requests(
    agent: &mut Agent,
    app: &mut App,
    terminal: &mut Terminal<CrosstermBackend<std::io::Stdout>>,
    restart: &Restart,
) -> Result<()> {
    while let Some(request) = app.next_request() {
        match request {
            Request::New => {
                if let Err(e) = agent.new_session() {
                    app.show_error(format!("{e:#}"));
                    continue;
                }
                let snapshot = agent.snapshot();
                app.set_cwd(&snapshot.cwd);
                app.set_provider(agent.provider_name());
                app.load(&snapshot.dir, &snapshot.meta, &snapshot.history);
                app.reset_terminal_images();
                app.banner();
                app.notify("new session");
            }
            Request::Fork => match agent.fork_session() {
                Ok(dir) => {
                    let snapshot = agent.snapshot();
                    app.set_cwd(&snapshot.cwd);
                    app.load(&snapshot.dir, &snapshot.meta, &snapshot.history);
                    app.reset_terminal_images();
                    app.banner();
                    app.notify(format!("forked to {}", session::id_of(&dir)));
                }
                Err(e) => app.show_error(format!("{e:#}")),
            },
            Request::RenameCurrent(title) => {
                agent.rename(&title);
                app.set_title(&title);
                app.notify(format!("renamed to {title}"));
            }
            Request::Rename(dir, title) => {
                if let Err(e) = session::rename(&dir, &title) {
                    app.show_error(format!("{e:#}"));
                } else {
                    app.notify(format!("renamed to {title}"));
                }
            }
            Request::Delete(dir) => match session::trash(&dir) {
                Ok(_) => app.notify("session moved to the trash"),
                Err(e) => app.show_error(format!("{e:#}")),
            },
            Request::Open(dir) => match agent.open_session(&dir) {
                Ok(()) => {
                    let snapshot = agent.snapshot();
                    app.set_cwd(&snapshot.cwd);
                    app.set_provider(agent.provider_name());
                    apply_agent_settings(app, agent);
                    app.load(&snapshot.dir, &snapshot.meta, &snapshot.history);
                    app.reset_terminal_images();
                    app.banner();
                }
                Err(e) => app.show_error(format!("{e:#}")),
            },
            Request::ListModels => {
                let result = agent.list_models().await;
                app.clear_flash();
                match result {
                    Ok(models) => app.open_model_picker(&models),
                    Err(e) => {
                        app.clear_pending_echo();
                        app.show_error(format!("Listing the models: {e:#}"));
                    }
                }
            }
            Request::SetModel(model) => match agent.set_model(&model) {
                Ok(()) => {
                    app.set_model(&model);
                    if let Err(e) = session::remember_model(&model) {
                        app.show_error(format!("Saving the model choice: {e:#}"));
                    }
                    app.say(format!("Model: {model}"));
                }
                Err(e) => app.show_error(format!("{e:#}")),
            },
            Request::SetEffort(effort) => match agent.set_effort(Some(&effort)) {
                Ok(()) => {
                    app.set_effort(Some(&effort));
                    if let Err(e) = session::remember_effort(Some(&effort)) {
                        app.show_error(format!("Saving the effort choice: {e:#}"));
                    }
                    app.say(format!("Reasoning effort: {effort}"));
                }
                Err(e) => app.show_error(format!("{e:#}")),
            },
            Request::SetAutocompact(threshold) => {
                agent.set_autocompact(threshold);
                app.sync_autocompact(&agent.settings());
                if let Err(e) = session::remember_autocompact(threshold) {
                    app.show_error(format!("Saving the autocompact choice: {e:#}"));
                }
                match threshold {
                    Some(tokens) => app.say(format!("Autocompact: {tokens} tokens")),
                    None => app.say("Autocompact: off"),
                }
            }
            Request::CopyCode { text, which } => app.copy_text(&text, &which),
            Request::Undo { commit, label } => match app.undo_snapshot(&commit, &label) {
                Ok(files) if !files.is_empty() => agent.note(undo_note(&label, &files)),
                Ok(_) => {}
                Err(e) => app.show_error(format!("The files could not be restored: {e:#}")),
            },
            Request::EditContext => edit_context(agent, app, terminal)?,
            Request::Restart => {
                if let Some(reason) = restart_refusal(agent.running_job_count(), &restart.exe) {
                    app.show_error(reason);
                } else {
                    app.request_restart();
                }
            }
            Request::InsertText(text) => app.set_input(&text),
            Request::ListTurns => {
                let turns = agent.checkpoints();
                if turns.is_empty() {
                    app.say("Nothing to rewind to.");
                } else {
                    app.open_rewind_picker(&turns);
                }
            }
            Request::Rewind(at) => match agent.rewind_to(at) {
                Ok(text) => {
                    let snapshot = agent.snapshot();
                    app.set_cwd(&snapshot.cwd);
                    app.set_provider(agent.provider_name());
                    app.load(&snapshot.dir, &snapshot.meta, &snapshot.history);
                    app.reset_terminal_images();
                    app.set_input(&text);
                    app.notify("rewound · the message is back in the input");
                }
                Err(e) => app.show_error(format!("{e:#}")),
            },
        }
    }
    Ok(())
}

/// `/context`: restores the terminal, runs $EDITOR on the session transcript, comes
/// back to the full screen and applies the edit when it is valid.
fn edit_context(
    agent: &mut Agent,
    app: &mut App,
    terminal: &mut Terminal<CrosstermBackend<std::io::Stdout>>,
) -> Result<()> {
    agent.save_now();
    let dir = app.session_dir().to_path_buf();
    let path = dir.join(session::TRANSCRIPT_FILE);
    let before = std::fs::read(&path).unwrap_or_default();
    restore();
    let edited = run_editor(&path);
    *terminal = enter()?;
    terminal.clear()?;
    app.forget_window_title();
    app.reset_terminal_images();
    if let Err(e) = edited {
        app.show_error(format!("The editor could not be started: {e:#}"));
        return Ok(());
    }
    let after = std::fs::read(&path).unwrap_or_default();
    if after == before {
        app.say("The context is unchanged.");
        return Ok(());
    }
    let outcome = agent.reload_context();
    let snapshot = agent.snapshot();
    app.set_cwd(&snapshot.cwd);
    app.load(&snapshot.dir, &snapshot.meta, &snapshot.history);
    app.reset_terminal_images();
    match outcome {
        TranscriptLoad::Loaded {
            before,
            after,
            thinking_dropped,
            ..
        } => app.say(format!(
            "Context updated: {before} → {after} messages; {thinking_dropped} thinking block{} reset. Your edits are sent with the next message.",
            if thinking_dropped == 1 { "" } else { "s" }
        )),
        TranscriptLoad::Invalid(e) => app.show_error(format!(
            "transcript.json was edited but could not be loaded ({e}); the previous transcript is used."
        )),
        TranscriptLoad::Unchanged => app.say("The context is unchanged."),
    }
    Ok(())
}

/// Ctrl-G / Ctrl-X Ctrl-E: the input draft in $EDITOR, then back to the screen.
fn edit_input(
    app: &mut App,
    terminal: &mut Terminal<CrosstermBackend<std::io::Stdout>>,
    draft: &str,
) -> Result<()> {
    let path = std::env::temp_dir().join(format!("rh-input-{}.md", std::process::id()));
    if let Err(e) = std::fs::write(&path, draft) {
        app.show_error(format!("The input draft could not be written: {e:#}"));
        return Ok(());
    }
    restore();
    let edited = run_editor(&path);
    *terminal = enter()?;
    terminal.clear()?;
    app.forget_window_title();
    app.reset_terminal_images();
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let _ = std::fs::remove_file(&path);
    if let Err(e) = edited {
        app.show_error(format!("The editor could not be started: {e:#}"));
        return Ok(());
    }
    app.set_input(text.trim_end_matches('\n'));
    Ok(())
}

/// Ctrl-Z: back to the shell until `fg`, then the screen again.
fn suspend(
    terminal: &mut Terminal<CrosstermBackend<std::io::Stdout>>,
    app: &mut App,
) -> Result<()> {
    restore();
    let _ = nix::sys::signal::raise(nix::sys::signal::Signal::SIGTSTP);
    *terminal = enter()?;
    terminal.clear()?;
    app.forget_window_title();
    app.reset_terminal_images();
    Ok(())
}

fn run_editor(path: &Path) -> Result<()> {
    let editor = std::env::var("VISUAL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("EDITOR")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or_else(|| "vi".into());
    let _ = std::process::Command::new("sh")
        .arg("-c")
        .arg(format!("exec {editor} \"$1\""))
        .arg("sh")
        .arg(path)
        .status()
        .with_context(|| format!("starting editor {editor:?}"))?;
    Ok(())
}

async fn run_turn(
    agent: &mut Agent,
    app: &mut App,
    terminal: &mut Terminal<CrosstermBackend<std::io::Stdout>>,
    events: &mut EventStream,
    rx: &mut UnboundedReceiver<Event>,
    tick: &mut tokio::time::Interval,
    turn: &PendingTurn,
) -> Result<(TurnOutcome, VecDeque<UserMessage>)> {
    let steer = agent.steer_handle();
    steer.reset();
    let mut pending: VecDeque<UserMessage> = VecDeque::new();
    let outcome = {
        let future = async {
            match turn {
                PendingTurn::User(user) => agent.run_user_outcome(user.clone()).await,
                PendingTurn::Harness(turn) => agent.run_harness_outcome(turn.clone()).await,
            }
        };
        tokio::pin!(future);
        loop {
            tokio::select! {
                result = &mut future => break Some(result),
                Some(event) = rx.recv() => {
                    // Coalesce a burst of streamed deltas into one frame.
                    app.on_event(event);
                    while let Ok(event) = rx.try_recv() {
                        app.on_event(event);
                    }
                }
                event = events.next() => {
                    match event {
                        Some(Ok(event)) => match app.on_term(event) {
                            Action::Quit => {
                                app.request_quit();
                                break None;
                            }
                            Action::Interrupt => break None,
                            Action::Steer(message) => {
                                pending.push_back(message);
                                steer.request();
                            }
                            Action::Clear => {
                                terminal.clear()?;
                                app.reset_terminal_images();
                            }
                            Action::EditInput(draft) => edit_input(app, terminal, &draft)?,
                            Action::Suspend => suspend(terminal, app)?,
                            Action::Mouse(on) => set_mouse(on)?,
                            _ => {}
                        },
                        Some(Err(e)) => return Err(e).context("reading terminal events"),
                        None => break None,
                    }
                    draw(terminal, app)?;
                }
                _ = tick.tick() => draw(terminal, app)?,
            }
        }
    };
    let outcome = match outcome {
        None => {
            agent.interrupt_turn();
            TurnOutcome::Interrupted
        }
        Some(Ok(TurnResult::Answer(answer))) => TurnOutcome::Done(Ok(answer)),
        Some(Ok(TurnResult::Steered)) => TurnOutcome::Interrupted,
        Some(Err(error)) => TurnOutcome::Done(Err(error)),
    };
    Ok((outcome, pending))
}

/// Applies every queued event; true when there was at least one.
/// Your own `!` command: a local bash, its output in the feed, the model never
/// sees it. Esc or Ctrl-C kills it.
async fn run_shell(
    app: &mut App,
    terminal: &mut Terminal<CrosstermBackend<std::io::Stdout>>,
    events: &mut EventStream,
    tick: &mut tokio::time::Interval,
    command: &str,
) -> Result<()> {
    app.begin_shell(command);
    draw(terminal, app)?;
    let cwd = app.cwd().to_path_buf();
    let command = command.to_string();
    let cancel = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&cancel);
    let handle = tokio::task::spawn_blocking(move || {
        let cancelled = || flag.load(Ordering::SeqCst);
        crate::runtime::bash::run_in_pty(
            &command,
            &cwd,
            Duration::from_secs(600),
            &cancelled,
            &|_| {},
        )
    });
    tokio::pin!(handle);
    let outcome = loop {
        tokio::select! {
            result = &mut handle => break result,
            event = events.next() => {
                if let Some(Ok(TermEvent::Key(key))) = event
                    && key.kind == KeyEventKind::Press
                    && (key.code == KeyCode::Esc
                        || (key.modifiers.contains(KeyModifiers::CONTROL)
                            && key.code == KeyCode::Char('c')))
                {
                    cancel.store(true, Ordering::SeqCst);
                }
                draw(terminal, app)?;
            }
            _ = tick.tick() => draw(terminal, app)?,
        }
    };
    match outcome {
        Ok(Ok(run)) => app.finish_shell(run.output, run.exit_code),
        Ok(Err(e)) => app.finish_shell(format!("failed to run: {e:#}"), None),
        Err(e) => app.finish_shell(format!("join error: {e}"), None),
    }
    Ok(())
}

fn drain(rx: &mut UnboundedReceiver<Event>, app: &mut App) -> bool {
    let mut any = false;
    while let Ok(event) = rx.try_recv() {
        app.on_event(event);
        any = true;
    }
    any
}

fn draw(terminal: &mut Terminal<CrosstermBackend<std::io::Stdout>>, app: &mut App) -> Result<()> {
    terminal.draw(|frame| app.render(frame))?;
    app.present_images().context("drawing terminal images")?;
    if let Some(title) = app.window_title_change() {
        execute!(std::io::stdout(), terminal::SetTitle(title)).context("setting the title")?;
    }
    Ok(())
}

/// XTWINOPS: save the window title and bring it back.
const PUSH_TITLE: &str = "\x1b[22;0t";
const POP_TITLE: &str = "\x1b[23;0t";

/// 0 = not probed, 1 = unsupported, 2 = supported.
static KEYBOARD_ENHANCED: AtomicU8 = AtomicU8::new(0);
/// Whether this enter pushed the kitty keyboard flags, so restore pops them.
static KEYBOARD_PUSHED: AtomicBool = AtomicBool::new(false);

fn keyboard_enhancement_supported() -> bool {
    match KEYBOARD_ENHANCED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let supported = matches!(
                crossterm::terminal::supports_keyboard_enhancement(),
                Ok(true)
            );
            KEYBOARD_ENHANCED.store(if supported { 2 } else { 1 }, Ordering::Relaxed);
            supported
        }
    }
}

fn enter() -> Result<Terminal<CrosstermBackend<std::io::Stdout>>> {
    terminal::enable_raw_mode().context("enabling raw mode")?;
    let mut out = std::io::stdout();
    KEYBOARD_PUSHED.store(false, Ordering::Relaxed);
    let entered = execute!(
        out,
        Print(PUSH_TITLE),
        terminal::EnterAlternateScreen,
        crossterm::event::EnableMouseCapture,
        crossterm::event::EnableBracketedPaste,
        cursor::Hide
    );
    if let Err(e) = entered {
        let _ = terminal::disable_raw_mode();
        return Err(e).context("entering the alternate screen");
    }
    // Kitty keyboard stacks are separate for main and alternate screens, so push
    // after entering the alternate screen (and restore pops before leaving it).
    if keyboard_enhancement_supported()
        && execute!(
            out,
            PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
        )
        .is_ok()
    {
        KEYBOARD_PUSHED.store(true, Ordering::Relaxed);
    }
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore();
            hook(info);
        }));
    });
    Terminal::new(CrosstermBackend::new(std::io::stdout())).context("creating the terminal")
}

struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        restore();
    }
}

fn set_mouse(on: bool) -> Result<()> {
    let mut out = std::io::stdout();
    if on {
        execute!(out, crossterm::event::EnableMouseCapture)?;
    } else {
        execute!(out, crossterm::event::DisableMouseCapture)?;
    }
    Ok(())
}

fn restore() {
    crate::ui::image::reset_terminal();
    let mut out = std::io::stdout();
    if KEYBOARD_PUSHED.swap(false, Ordering::Relaxed) {
        let _ = execute!(out, PopKeyboardEnhancementFlags);
    }
    let _ = execute!(
        out,
        crossterm::event::DisableBracketedPaste,
        crossterm::event::DisableMouseCapture,
        terminal::LeaveAlternateScreen,
        Print(POP_TITLE),
        cursor::Show
    );
    let _ = terminal::disable_raw_mode();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::events::Null;
    use std::sync::atomic::{AtomicU32, Ordering};

    fn test_agent(name: &str) -> (Agent, std::path::PathBuf) {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let root =
            std::env::temp_dir().join(format!("rh-tui-test-{}-{n}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let work = root.join("work");
        std::fs::create_dir_all(&work).unwrap();
        let (session, _) =
            crate::session::Session::create_in(&root.join("state"), &work, "test-model").unwrap();
        let agent = Agent::new(
            crate::config::test_config(),
            None,
            reqwest::Client::new(),
            session,
            work,
            Box::new(Null),
        )
        .unwrap();
        (agent, root)
    }

    #[test]
    fn idle_event_keeps_the_draft_and_starts_a_turn() {
        let mut app = App::new("m".into(), None, 1000, String::new());
        app.set_input("half typed message");
        let (mut agent, root) = test_agent("draft-wake");
        agent.queue_test_notice("[harness] job 1 output:\nhello");
        let turn = idle_wake(&mut agent, &mut app).expect("a harness turn");
        match turn {
            PendingTurn::Harness(harness) => {
                assert_eq!(harness.notes, "[harness] job 1 output:\nhello");
                assert!(harness.user.is_none());
            }
            PendingTurn::User(_) => panic!("expected a harness turn"),
        }
        assert_eq!(app.input_text(), "half typed message");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn restart_args_pass_resume_config_and_provider_and_no_model() {
        use crate::config::ProviderKind;
        let exe = PathBuf::from("/opt/rh/rh");
        let config = Path::new("/etc/rhand/config.toml");
        let id = "20261219-140933";
        let cases: [(Option<&Path>, Option<ProviderKind>, &[&str]); 4] = [
            (None, None, &["--resume=20261219-140933"]),
            (
                Some(config),
                None,
                &[
                    "--resume=20261219-140933",
                    "--config",
                    "/etc/rhand/config.toml",
                ],
            ),
            (
                None,
                Some(ProviderKind::Openai),
                &["--resume=20261219-140933", "-p", "openai"],
            ),
            (
                Some(config),
                Some(ProviderKind::Anthropic),
                &[
                    "--resume=20261219-140933",
                    "--config",
                    "/etc/rhand/config.toml",
                    "-p",
                    "anthropic",
                ],
            ),
        ];
        for (config, provider, expected) in cases {
            let restart = Restart {
                exe: exe.clone(),
                config: config.map(Path::to_path_buf),
                provider,
            };
            let command = restart.command(id);
            assert_eq!(command.get_program(), exe.as_os_str());
            let args: Vec<String> = command
                .get_args()
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect();
            assert_eq!(args, expected);
            assert!(
                !args
                    .iter()
                    .any(|arg| arg == "-m" || arg == "--model" || arg == "gpt-5"),
                "the model flag must not be forwarded: {args:?}"
            );
        }
    }

    #[test]
    fn restart_refuses_while_background_jobs_run() {
        let exe = Path::new("/tmp/rh-does-not-matter");
        let reason = restart_refusal(2, exe).expect("jobs must refuse a restart");
        assert!(reason.contains("2 background jobs"), "{reason}");
        assert!(reason.contains("Finish them first"), "{reason}");
        let reason = restart_refusal(1, exe).expect("a job must refuse a restart");
        assert!(reason.contains("1 background job"), "{reason}");
        assert!(reason.contains("Finish it first"), "{reason}");
    }

    #[test]
    fn restart_refuses_a_missing_binary() {
        let dir = std::env::temp_dir().join(format!("rh-restart-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("rh");
        let reason = restart_refusal(0, &exe).expect("a missing binary must refuse");
        assert!(reason.contains("was not found"), "{reason}");
        std::fs::write(&exe, b"#!/bin/sh\n").unwrap();
        assert!(restart_refusal(0, &exe).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }
}
