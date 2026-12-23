//! Turn events: everything the agent tells the user goes through a `Sink`, so the
//! headless log and the TUI consume the same stream.

use std::path::PathBuf;
use std::time::Duration;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};

use crate::agent::UserMessage;
use crate::llm::provider::Usage;
use crate::meter;
use crate::runtime::watch::WatchKind;

/// What the footer shows after a reply.
#[derive(Clone, Copy, Debug)]
pub struct Meter {
    /// Context size after the reply, for the footer and the stored session.
    pub context: u64,
    /// Prompt tokens of the last request, the `context` freehand shows the model.
    pub prompt: u64,
    pub window: u64,
    /// Share of the current request's prompt served from cache; `None` when unknown.
    pub cache: Option<f64>,
    /// Current cached tokens over the previous request's full prompt, capped at
    /// 100%; `None` when either request's usage is unknown.
    pub reuse: Option<f64>,
    pub total: Usage,
    pub cost: Option<f64>,
    pub elapsed: Duration,
    pub turn: u32,
}

impl Meter {
    /// The one-line status appended to the tool results and echoed to stderr.
    pub fn line(&self) -> String {
        meter::line(
            self.prompt,
            self.window,
            self.total,
            self.cost,
            self.elapsed,
            self.turn,
        )
    }
}

/// The outcome of one `bash` call, as the feed needs it.
#[derive(Clone, Debug)]
pub struct ToolResult {
    pub n: u32,
    /// The status tail the model gets (`[exit 0, 1.2s]`), or the reason a call failed.
    pub head: String,
    pub exit: Option<i32>,
    pub timed_out: bool,
    pub cancelled: bool,
    pub elapsed: Duration,
    /// Stripped output, possibly cut in the middle by the output limit.
    pub output: String,
    /// The file with the whole output when `output` was truncated.
    pub full: Option<PathBuf>,
    /// The call never ran (bad input, spawn failure): `head` says why.
    pub error: Option<String>,
    /// The prune report appended to this result.
    pub forget: Option<String>,
    /// Background job id when this result reports a still-running job.
    pub job: Option<u32>,
}

#[derive(Clone, Debug)]
pub enum Event {
    /// Once per session, before the first request.
    Startup {
        tokens: u64,
        model: String,
        session: PathBuf,
    },
    /// A streamed piece of the model's text.
    Text(String),
    /// The text of one reply ended (a newline is due).
    TextEnd,
    /// The model's reasoning, shown dim.
    Thinking(String),
    ToolStart {
        n: u32,
        command: String,
        description: Option<String>,
        detach: bool,
    },
    /// The explicit local image path requested by this bash call, before ToolStart.
    ToolImage {
        n: u32,
        path: String,
    },
    /// The tail of a running command's output, for the activity line.
    ToolOutput {
        n: u32,
        output: String,
    },
    /// Watchdog state for the Running line: quiet time and an armed suspicious line.
    Watch {
        n: u32,
        quiet: Duration,
        /// The armed match and how long ago it matched.
        armed: Option<(WatchKind, Duration)>,
    },
    ToolDone(ToolResult),
    /// Waiting before a provider retry (`seconds` left, the reason in `text`).
    Retry {
        seconds: u64,
        text: String,
    },
    /// A detached job was started.
    Detached {
        n: u32,
        job: u32,
        pid: u32,
        log: PathBuf,
    },
    /// A prune-only call: nothing ran.
    Prune {
        n: u32,
        report: String,
    },
    /// Fallback compaction is starting.
    Compacting {
        estimated: u64,
        limit: u64,
        percent: u8,
        window: u64,
    },
    /// It finished: the old context became a summary.
    Compacted {
        before: u64,
        after: u64,
    },
    Meter(Meter),
    /// Messages typed during the turn were handed to the model.
    Delivered(Vec<UserMessage>),
    /// Anything worth a line of its own: retries, compaction, job exits.
    Notice(String),
}

pub trait Sink: Send {
    fn emit(&mut self, event: Event);
}

#[cfg(test)]
pub struct Null;

#[cfg(test)]
impl Sink for Null {
    fn emit(&mut self, _: Event) {}
}

/// Sends events to the TUI loop; `emit` never blocks.
pub struct Channel(UnboundedSender<Event>);

impl Sink for Channel {
    fn emit(&mut self, event: Event) {
        let _ = self.0.send(event);
    }
}

pub fn channel() -> (Box<dyn Sink>, UnboundedReceiver<Event>) {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    (Box::new(Channel(tx)), rx)
}

/// Writes the same lines the headless agent always wrote to stderr.
#[derive(Default)]
pub struct Headless {
    streaming: bool,
}

impl Sink for Headless {
    fn emit(&mut self, event: Event) {
        match event {
            Event::Startup {
                tokens,
                model,
                session,
            } => eprintln!(
                "[rh] prompt + tool schema ≈ {tokens} tokens · model {model} · session {}",
                session.display()
            ),
            Event::Text(text) => {
                self.streaming = true;
                eprint!("{text}");
            }
            Event::TextEnd => {
                if self.streaming {
                    eprintln!();
                    self.streaming = false;
                }
            }
            // Headless never showed the reasoning; keep it that way.
            Event::Thinking(_) => {}
            Event::ToolStart {
                n,
                command,
                description: _,
                detach,
            } => {
                eprintln!("#{n} $ {command}{}", if detach { " [detach]" } else { "" });
            }
            Event::ToolImage { .. } => {}
            Event::ToolOutput { .. } => {}
            Event::Watch { .. } => {}
            Event::Retry { text, .. } => eprintln!("[rh] {text}"),
            Event::ToolDone(t) => {
                if t.error.is_none() {
                    for line in preview(&t.output) {
                        eprintln!("  {line}");
                    }
                }
                eprintln!("{}", t.head);
                if let Some(report) = t.forget {
                    eprintln!("#{} prune: {report}", t.n);
                }
            }
            Event::Detached { n, job, pid, log } => {
                eprintln!("#{n} detached job {job} pid {pid} log {}", log.display());
            }
            Event::Prune { n, report } => eprintln!("#{n} prune: {report}"),
            Event::Compacting {
                estimated,
                limit,
                percent,
                window,
            } => eprintln!(
                "[rh] compaction: estimated context {estimated} > {limit} ({percent}% of {window})"
            ),
            Event::Compacted { before, after, .. } => {
                eprintln!("[rh] context compacted: {before} → {after} tokens")
            }
            Event::Delivered(messages) => {
                for message in messages {
                    eprintln!("[rh] message delivered: {}", message.label);
                }
            }
            Event::Meter(m) => eprintln!("{}", m.line()),
            Event::Notice(text) => {
                if self.streaming {
                    // Do not glue a notice to half a streamed line.
                    eprintln!();
                    self.streaming = false;
                }
                eprintln!("[rh] {text}");
            }
        }
    }
}

/// The first three lines of a tool result, plus a marker when there are more.
pub fn preview(output: &str) -> Vec<String> {
    let mut lines = Vec::new();
    for (shown, line) in output.lines().enumerate() {
        if shown == 3 {
            lines.push("…".to_string());
            break;
        }
        lines.push(line.chars().take(160).collect());
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_keeps_the_first_lines_and_marks_the_rest() {
        assert_eq!(preview("a\nb"), ["a", "b"]);
        assert_eq!(preview("1\n2\n3\n4\n5"), ["1", "2", "3", "…"]);
        let long = "x".repeat(300);
        assert_eq!(preview(&long)[0].chars().count(), 160);
    }

    #[test]
    fn a_channel_sink_is_immediate() {
        let (mut sink, mut rx) = channel();
        sink.emit(Event::Text("hi".into()));
        sink.emit(Event::TextEnd);
        assert!(matches!(rx.try_recv(), Ok(Event::Text(t)) if t == "hi"));
        assert!(matches!(rx.try_recv(), Ok(Event::TextEnd)));
    }
}
