//! The terminal loop: raw mode, the alternate screen, the tick and the select
//! between the agent's turn, terminal events and the event channel.

use std::time::Duration;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};
use crossterm::event::{Event as TermEvent, EventStream, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::{cursor, execute, terminal};
use futures_util::StreamExt;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::MissedTickBehavior;

use crate::agent::Agent;
use crate::events::Event;
use crate::session;
use crate::ui::app::{Action, App, TurnOutcome};
use crate::ui::overlay::Request;
use crate::ui::repl::State;

pub async fn run(
    mut agent: Agent,
    mut rx: UnboundedReceiver<Event>,
    model: String,
    effort: Option<String>,
    window: u64,
    picker: bool,
    host: String,
) -> Result<()> {
    let mut app = App::new(model, effort, window, host);
    app.announce_idle();
    // The banner and the resume notice were queued before the app existed.
    let mut early = Vec::new();
    while let Ok(event) = rx.try_recv() {
        early.push(event);
    }
    for event in early {
        app.on_event(event);
    }
    let snapshot = agent.snapshot();
    app.attach(&snapshot.dir, &snapshot.meta);
    app.set_cwd(&snapshot.cwd);
    app.replay(&snapshot.history);
    if picker {
        app.open_picker(true);
    }
    let mut terminal = enter()?;
    let guard = Guard;
    let mut events = EventStream::new();
    let mut tick = tokio::time::interval(Duration::from_millis(90));
    tick.set_missed_tick_behavior(MissedTickBehavior::Delay);

    let result = event_loop(&mut agent, &mut app, &mut terminal, &mut events, &mut rx, &mut tick).await;
    agent.discard_if_empty();
    drop(guard);
    result
}

async fn event_loop(
    agent: &mut Agent,
    app: &mut App,
    terminal: &mut Terminal<CrosstermBackend<std::io::Stdout>>,
    events: &mut EventStream,
    rx: &mut UnboundedReceiver<Event>,
    tick: &mut tokio::time::Interval,
) -> Result<()> {
    let mut next: Option<String> = None;
    let mut dirty = true;
    loop {
        if app.wants_quit() {
            return Ok(());
        }
        if let Some(task) = next.take() {
            app.begin_turn(&task);
            draw(terminal, app)?;
            let outcome = run_turn(agent, app, terminal, events, rx, tick, &task).await?;
            drain(rx, app);
            let quit = app.wants_quit();
            app.end_turn(&outcome);
            agent.report_jobs();
            apply_requests(agent, app);
            drain(rx, app);
            if quit {
                return Ok(());
            }
            next = app.next_queued();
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
                        Action::Task(task) => next = Some(task),
                        Action::Shell(command) => {
                            run_shell(app, terminal, events, tick, &command).await?;
                            next = app.next_queued();
                        }
                        Action::Quit => return Ok(()),
                        Action::Clear => {
                            terminal.clear()?;
                        }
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
            _ = tick.tick() => dirty = app.animating(),
        }
        apply_requests(agent, app);
        if drain(rx, app) {
            dirty = true;
        }
        if app.wants_quit() {
            return Ok(());
        }
    }
}

/// Session commands leave the app as requests: the agent is not the app's.
fn apply_requests(agent: &mut Agent, app: &mut App) {
    while let Some(request) = app.next_request() {
        let result = match request {
            Request::New => agent.new_session().map(|()| {
                let snapshot = agent.snapshot();
                app.set_cwd(&snapshot.cwd);
                app.load(&snapshot.dir, &snapshot.meta, &snapshot.history);
                app.notify("new session");
            }),
            Request::Fork => agent.fork_session().map(|dir| {
                let snapshot = agent.snapshot();
                app.set_cwd(&snapshot.cwd);
                app.attach(&snapshot.dir, &snapshot.meta);
                app.notify(format!("forked to {}", session::id_of(&dir)));
            }),
            Request::RenameCurrent(title) => {
                agent.rename(&title);
                app.set_title(&title);
                app.notify(format!("renamed to {title}"));
                Ok(())
            }
            Request::Rename(dir, title) => session::rename(&dir, &title)
                .map(|()| app.notify(format!("renamed to {title}"))),
            Request::Delete(dir) => {
                session::trash(&dir).map(|_| app.notify("session moved to the trash"))
            }
            Request::Open(dir) => agent.open_session(&dir).map(|()| {
                let snapshot = agent.snapshot();
                app.set_cwd(&snapshot.cwd);
                app.load(&snapshot.dir, &snapshot.meta, &snapshot.history);
            }),
        };
        if let Err(e) = result {
            app.show_error(format!("{e:#}"));
        }
    }
}

async fn run_turn(
    agent: &mut Agent,
    app: &mut App,
    terminal: &mut Terminal<CrosstermBackend<std::io::Stdout>>,
    events: &mut EventStream,
    rx: &mut UnboundedReceiver<Event>,
    tick: &mut tokio::time::Interval,
    task: &str,
) -> Result<TurnOutcome> {
    let outcome = {
        let future = agent.run(task.to_string());
        tokio::pin!(future);
        loop {
            tokio::select! {
                result = &mut future => break TurnOutcome::Done(result),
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
                                break TurnOutcome::Interrupted;
                            }
                            Action::Interrupt => break TurnOutcome::Interrupted,
                            Action::Clear => {
                                terminal.clear()?;
                            }
                            _ => {}
                        },
                        Some(Err(e)) => return Err(e).context("reading terminal events"),
                        None => break TurnOutcome::Interrupted,
                    }
                    draw(terminal, app)?;
                }
                _ = tick.tick() => draw(terminal, app)?,
            }
        }
    };
    if matches!(outcome, TurnOutcome::Interrupted) {
        agent.interrupt_turn();
    }
    Ok(outcome)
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
        crate::bash::run_in_pty(
            &command,
            &cwd,
            Duration::from_secs(600),
            30_000,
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
    Ok(())
}

fn enter() -> Result<Terminal<CrosstermBackend<std::io::Stdout>>> {
    terminal::enable_raw_mode().context("enabling raw mode")?;
    let mut out = std::io::stdout();
    let entered = execute!(
        out,
        terminal::EnterAlternateScreen,
        crossterm::event::EnableMouseCapture,
        crossterm::event::EnableBracketedPaste,
        cursor::Hide
    );
    if let Err(e) = entered {
        let _ = terminal::disable_raw_mode();
        return Err(e).context("entering the alternate screen");
    }
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore();
        hook(info);
    }));
    Terminal::new(CrosstermBackend::new(std::io::stdout())).context("creating the terminal")
}

struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        restore();
    }
}

fn restore() {
    let mut out = std::io::stdout();
    let _ = execute!(
        out,
        crossterm::event::DisableBracketedPaste,
        crossterm::event::DisableMouseCapture,
        terminal::LeaveAlternateScreen,
        cursor::Show
    );
    let _ = terminal::disable_raw_mode();
}

