//! Interactive mode: a line-based REPL over the same agent, plus Herdr status
//! reports (OSC 7501) when stdout is a terminal.

use anyhow::{Context, Result};
use std::io::Write;
use tokio::signal::unix::{SignalKind, signal};

use crate::agent::Agent;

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

pub async fn run(mut agent: Agent, tty: bool) -> Result<()> {
    let status = Status::new(tty);
    status.set(State::Idle);
    let mut line = String::new();
    loop {
        eprint!("{PROMPT}");
        line.clear();
        if std::io::stdin()
            .read_line(&mut line)
            .context("reading stdin")?
            == 0
        {
            eprintln!();
            agent.shutdown_jobs();
            agent.discard_if_empty();
            return Ok(());
        }
        match parse(&line) {
            Action::Exit => {
                agent.shutdown_jobs();
                agent.discard_if_empty();
                return Ok(());
            }
            Action::Skip => {}
            Action::Task(task) => {
                status.set(State::Working);
                let mut sigint =
                    signal(SignalKind::interrupt()).context("installing the SIGINT handler")?;
                // Ctrl-C cancels the turn only; the REPL keeps its history and survives.
                let outcome = tokio::select! {
                    result = agent.run(task) => Some(result),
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
            }
        }
        status.set(State::Idle);
    }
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
