//! The terminal loop: raw mode, the alternate screen, the tick and the select
//! between the agent's turn, terminal events and the event channel.

use std::time::Duration;

use anyhow::{Context, Result};
use crossterm::event::EventStream;
use crossterm::{cursor, execute, terminal};
use futures_util::StreamExt;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::MissedTickBehavior;

use crate::agent::Agent;
use crate::events::Event;
use crate::ui::app::{Action, App, TurnOutcome};
use crate::ui::repl::State;

pub async fn run(
    mut agent: Agent,
    mut rx: UnboundedReceiver<Event>,
    model: String,
    effort: Option<String>,
    window: u64,
) -> Result<()> {
    let mut app = App::new(model, effort, window);
    app.announce_idle();
    let mut terminal = enter()?;
    let guard = Guard;
    let mut events = EventStream::new();
    let mut tick = tokio::time::interval(Duration::from_millis(90));
    tick.set_missed_tick_behavior(MissedTickBehavior::Delay);

    let result = event_loop(&mut agent, &mut app, &mut terminal, &mut events, &mut rx, &mut tick).await;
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
                        Action::Quit => return Ok(()),
                        Action::Interrupt | Action::None => {}
                    },
                    Some(Err(e)) => return Err(e).context("reading terminal events"),
                    None => return Ok(()),
                }
                dirty = true;
            }
            _ = tick.tick() => dirty = app.animating(),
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

fn drain(rx: &mut UnboundedReceiver<Event>, app: &mut App) {
    while let Ok(event) = rx.try_recv() {
        app.on_event(event);
    }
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

