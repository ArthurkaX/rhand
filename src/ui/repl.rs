//! Interactive mode: a line-based REPL over the same agent, plus Herdr status
//! reports (OSC 7501) when stdout is a terminal.

use anyhow::{Context, Result};
use std::io::Write;
use std::time::Duration;
use tokio::signal::unix::{SignalKind, signal};
use tokio::time::MissedTickBehavior;

use crate::agent::{Agent, HarnessTurn};

const PROMPT: &str = "rh> ";

#[derive(Debug, PartialEq, Eq)]
pub enum Action {
    Task(String),
    Exit,
    Skip,
}

/// `/exit` (alone on the line) ends the REPL; blank lines are skipped.
pub fn parse(line: &str) -> Action {
    let line = line.trim();
    if line.is_empty() {
        Action::Skip
    } else if line == "/exit" {
        Action::Exit
    } else {
        Action::Task(line.to_string())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Idle,
    Working,
    Done,
    Error,
}

impl State {
    fn as_str(self) -> &'static str {
        match self {
            State::Idle => "idle",
            State::Working => "working",
            State::Done => "done",
            State::Error => "error",
        }
    }
}

/// Herdr learns an agent's status from `ESC ] 7501;state=<s>:app=<app> BEL` on stdout.
pub fn report(state: State) -> String {
    format!("\x1b]7501;state={}:app=rhand\x07", state.as_str())
}

/// Writes status reports to stdout, but only when stdout is a terminal.
pub struct Status {
    enabled: bool,
}

impl Status {
    pub fn new(enabled: bool) -> Self {
        Self { enabled }
    }

    pub fn set(&self, state: State) {
        if !self.enabled {
            return;
        }
        let mut out = std::io::stdout().lock();
        let _ = write!(out, "{}", report(state));
        let _ = out.flush();
    }
}

enum TurnInput {
    User(String),
    Harness(HarnessTurn),
}

enum LineEvent {
    Line(String),
    Eof,
    Error(std::io::Error),
}

pub async fn run(mut agent: Agent, tty: bool) -> Result<()> {
    let status = Status::new(tty);
    status.set(State::Idle);
    let (line_tx, mut line_rx) = tokio::sync::mpsc::unbounded_channel();
    std::thread::spawn(move || {
        loop {
            let mut line = String::new();
            let event = match std::io::stdin().read_line(&mut line) {
                Ok(0) => LineEvent::Eof,
                Ok(_) => LineEvent::Line(line),
                Err(e) => LineEvent::Error(e),
            };
            let done = matches!(event, LineEvent::Eof | LineEvent::Error(_));
            if line_tx.send(event).is_err() || done {
                break;
            }
        }
    });
    let mut tick = tokio::time::interval(Duration::from_millis(100));
    tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        eprint!("{PROMPT}");
        let line = loop {
            tokio::select! {
                event = line_rx.recv() => match event {
                    Some(LineEvent::Line(line)) => break Some(line),
                    Some(LineEvent::Error(e)) => {
                        agent.shutdown_jobs();
                        return Err(e).context("reading stdin");
                    }
                    Some(LineEvent::Eof) | None => {
                        eprintln!();
                        agent.shutdown_jobs();
                        agent.discard_if_empty();
                        return Ok(());
                    }
                },
                _ = tick.tick() => {
                    agent.poll_jobs();
                    if agent.has_pending_events() {
                        let Some(turn) = agent.take_harness_turn(None) else {
                            continue;
                        };
                        eprintln!("\n{}", turn.notes);
                        run_turn(&mut agent, &status, TurnInput::Harness(turn)).await?;
                        status.set(State::Idle);
                        break None;
                    }
                }
            }
        };
        let Some(line) = line else {
            continue;
        };
        match parse(&line) {
            Action::Exit => {
                agent.shutdown_jobs();
                agent.discard_if_empty();
                return Ok(());
            }
            Action::Skip => {}
            Action::Task(task) => {
                agent.poll_jobs();
                let input = if agent.has_pending_events()
                    && let Some(turn) = agent.take_harness_turn(Some(task.clone().into()))
                {
                    eprintln!("\n{}", turn.notes);
                    TurnInput::Harness(turn)
                } else {
                    TurnInput::User(task)
                };
                run_turn(&mut agent, &status, input).await?;
            }
        }
        status.set(State::Idle);
    }
}

async fn run_turn(agent: &mut Agent, status: &Status, input: TurnInput) -> Result<()> {
    status.set(State::Working);
    let mut sigint = signal(SignalKind::interrupt()).context("installing the SIGINT handler")?;
    // Ctrl-C cancels the turn only; the REPL keeps its history and survives.
    let outcome = tokio::select! {
        result = async {
            match input {
                TurnInput::User(task) => agent.run(task).await,
                TurnInput::Harness(turn) => agent.run_harness(turn).await,
            }
        } => Some(result),
        _ = sigint.recv() => None,
    };
    agent.report_jobs();
    match outcome {
        Some(Ok(answer)) => {
            crate::print_answer(&answer);
            status.set(State::Done);
        }
        Some(Err(e)) => {
            eprintln!("rh: {e:#}");
            status.set(State::Error);
        }
        None => {
            agent.interrupt_turn();
            eprintln!("\n[rh] turn interrupted");
            status.set(State::Idle);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_exit_blank_lines_and_tasks() {
        assert_eq!(parse("/exit"), Action::Exit);
        assert_eq!(parse("  /exit \n"), Action::Exit);
        assert_eq!(parse("\n"), Action::Skip);
        assert_eq!(parse("   "), Action::Skip);
        assert_eq!(parse("fix the bug\n"), Action::Task("fix the bug".into()));
        assert_eq!(
            parse("  keep  spaces  "),
            Action::Task("keep  spaces".into())
        );
        // Only the exact command exits; anything else is a task.
        assert_eq!(parse("/exit now"), Action::Task("/exit now".into()));
        assert_eq!(parse("/quit"), Action::Task("/quit".into()));
    }

    #[test]
    fn reports_herdr_states() {
        assert_eq!(report(State::Idle), "\x1b]7501;state=idle:app=rhand\x07");
        assert_eq!(
            report(State::Working),
            "\x1b]7501;state=working:app=rhand\x07"
        );
        assert_eq!(report(State::Done), "\x1b]7501;state=done:app=rhand\x07");
        assert_eq!(report(State::Error), "\x1b]7501;state=error:app=rhand\x07");
    }
}
