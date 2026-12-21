//! Rule-based watchdog for long-running commands and its bounded output buffer.

use std::time::{Duration, Instant};

/// What kind of line armed the reaction timer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchKind {
    Input,
    Failure,
    Ready,
}

impl WatchKind {
    pub fn label(self) -> &'static str {
        match self {
            WatchKind::Input => "input",
            WatchKind::Failure => "failure",
            WatchKind::Ready => "ready",
        }
    }
}

/// Why the watchdog asked to wake the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Break {
    Match { kind: WatchKind, line: String },
    Stall(Duration),
    Running(Duration),
}

impl Break {
    pub fn reason(&self) -> String {
        match self {
            Break::Match {
                kind: WatchKind::Input,
                line,
            } => format!("waiting for input: \"{line}\""),
            Break::Match {
                kind: WatchKind::Failure,
                line,
            } => format!("failure: {line}"),
            Break::Match {
                kind: WatchKind::Ready,
                line,
            } => format!("ready: {line}"),
            Break::Stall(elapsed) => format!("no output for {}", span(*elapsed)),
            Break::Running(elapsed) => format!("running for {}", span(*elapsed)),
        }
    }
}

#[derive(Clone, Debug)]
struct Armed {
    kind: WatchKind,
    line: String,
    at: Instant,
}

const INPUT_PATTERNS: &[&str] = &[
    "password",
    "passphrase",
    "[y/n]",
    "(yes/no)",
    "press any key",
    "press enter",
    "continue?",
];

const FAILURE_PATTERNS: &[&str] = &[
    "Traceback (most recent call last)",
    "panicked at",
    "Segmentation fault",
    "core dumped",
    "Killed",
    "Out of memory",
    "No space left on device",
    "FATAL",
    "Fatal error",
    "command not found",
];

const READY_PATTERNS: &[&str] = &[
    "Listening on",
    "listening at",
    "Server started",
    "ready to accept connections",
];

fn failure(line: &str) -> bool {
    FAILURE_PATTERNS
        .iter()
        .any(|pattern| line.contains(pattern))
}

fn ready(line: &str) -> bool {
    READY_PATTERNS.iter().any(|pattern| line.contains(pattern))
}

fn input(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    INPUT_PATTERNS.iter().any(|pattern| lower.contains(pattern))
}

fn match_complete(line: &str) -> Option<WatchKind> {
    if failure(line) {
        Some(WatchKind::Failure)
    } else if ready(line) {
        Some(WatchKind::Ready)
    } else {
        None
    }
}

fn match_unfinished(line: &str) -> Option<WatchKind> {
    if input(line) {
        Some(WatchKind::Input)
    } else if failure(line) {
        Some(WatchKind::Failure)
    } else if ready(line) {
        Some(WatchKind::Ready)
    } else {
        None
    }
}

/// Collapses whitespace and cuts a matched line to about 120 characters.
pub fn short_line(line: &str) -> String {
    let joined = line.split_whitespace().collect::<Vec<_>>().join(" ");
    joined.chars().take(120).collect()
}

fn span(elapsed: Duration) -> String {
    let secs = elapsed.as_secs();
    if secs < 60 {
        format!("{secs}s")
    } else {
        let minutes = secs.div_ceil(60).max(1);
        if minutes < 60 {
            format!("{minutes}m")
        } else {
            let hours = minutes / 60;
            let rest = minutes % 60;
            if rest == 0 {
                format!("{hours}h")
            } else {
                format!("{hours}h{rest}m")
            }
        }
    }
}

/// Reacts only to output written since the last wake.
pub struct Watch {
    react: Duration,
    stall: Duration,
    watch_max: Duration,
    /// The unfinished line carried between output chunks.
    pending: String,
    armed: Option<Armed>,
    last_output: Instant,
    started: Instant,
}

impl Watch {
    pub fn new(react: Duration, stall: Duration, watch_max: Duration, now: Instant) -> Self {
        Self {
            react,
            stall,
            watch_max,
            pending: String::new(),
            armed: None,
            last_output: now,
            started: now,
        }
    }

    /// Feeds newly arrived output. A suspicious line arms or re-arms the
    /// reaction timer; any continued output cancels it first.
    pub fn feed(&mut self, chunk: &str, now: Instant) {
        if chunk.is_empty() {
            return;
        }
        self.last_output = now;
        self.armed = None;
        self.pending.push_str(chunk);

        while let Some(pos) = self.pending.find('\n') {
            let mut line: String = self.pending.drain(..=pos).collect();
            line.pop();
            let line = line.trim_end_matches('\r');
            self.armed = None;
            if let Some(kind) = match_complete(line) {
                self.armed = Some(Armed {
                    kind,
                    line: short_line(line),
                    at: now,
                });
            }
        }

        if !self.pending.is_empty() {
            // Keep an absurdly long unfinished line bounded in memory.
            let count = self.pending.chars().count();
            if count > 8192 {
                self.pending = self.pending.chars().skip(count - 4096).collect();
            }
            self.armed = None;
            if let Some(kind) = match_unfinished(&self.pending) {
                self.armed = Some(Armed {
                    kind,
                    line: short_line(&self.pending),
                    at: now,
                });
            }
        }
    }

    /// The earliest deadline the waiter must wake up for.
    pub fn deadline(&self) -> Instant {
        let react = self
            .armed
            .as_ref()
            .map_or(self.started + self.watch_max, |armed| armed.at + self.react);
        let stall = self.last_output + self.stall;
        let max = self.started + self.watch_max;
        react.min(stall).min(max)
    }

    /// Returns a wake reason once a timer has expired.
    pub fn check(&self, now: Instant) -> Option<Break> {
        if let Some(armed) = &self.armed
            && now.saturating_duration_since(armed.at) >= self.react
        {
            return Some(Break::Match {
                kind: armed.kind,
                line: armed.line.clone(),
            });
        }
        if now.saturating_duration_since(self.last_output) >= self.stall {
            return Some(Break::Stall(
                now.saturating_duration_since(self.last_output),
            ));
        }
        if now.saturating_duration_since(self.started) >= self.watch_max {
            return Some(Break::Running(now.saturating_duration_since(self.started)));
        }
        None
    }

    pub fn quiet(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.last_output)
    }

    pub fn armed(&self, now: Instant) -> Option<(WatchKind, Duration)> {
        self.armed
            .as_ref()
            .map(|armed| (armed.kind, now.saturating_duration_since(armed.at)))
    }
}

/// Keeps the beginning and the end of a long output within about twice the
/// model's output limit. The complete text lives in the job log.
pub struct OutputBuffer {
    limit: usize,
    head: String,
    tail: String,
    head_chars: usize,
    tail_chars: usize,
    lost: bool,
}

impl OutputBuffer {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            head: String::new(),
            tail: String::new(),
            head_chars: 0,
            tail_chars: 0,
            lost: false,
        }
    }

    pub fn push(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        if self.limit == 0 {
            self.head.push_str(chunk);
            self.head_chars += chunk.chars().count();
            return;
        }
        let chars: Vec<char> = chunk.chars().collect();
        let mut at = 0;
        if self.head_chars < self.limit {
            let take = (self.limit - self.head_chars).min(chars.len());
            self.head.extend(chars[..take].iter());
            self.head_chars += take;
            at = take;
        }
        if at < chars.len() {
            self.tail.extend(chars[at..].iter());
            self.tail_chars += chars.len() - at;
            if self.tail_chars > self.limit {
                let extra = self.tail_chars - self.limit;
                self.tail = self.tail.chars().skip(extra).collect();
                self.tail_chars = self.limit;
                self.lost = true;
            }
        }
    }

    pub fn text(&self) -> String {
        let mut text = String::with_capacity(self.head.len() + self.tail.len());
        text.push_str(&self.head);
        text.push_str(&self.tail);
        text
    }

    pub fn lost(&self) -> bool {
        self.lost
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::clock::{Clock, ManualClock};

    fn watch(clock: &ManualClock) -> Watch {
        Watch::new(
            Duration::from_secs(10),
            Duration::from_secs(300),
            Duration::from_secs(1800),
            clock.now(),
        )
    }

    #[test]
    fn input_waits_for_quiet_then_wakes() {
        let clock = ManualClock::new();
        let start = clock.now();
        let mut w = watch(&clock);
        w.feed("Password: ", start);
        assert!(w.check(start + Duration::from_secs(9)).is_none());
        let break_ = w.check(start + Duration::from_secs(10)).unwrap();
        assert_eq!(break_.reason(), "waiting for input: \"Password:\"");
    }

    #[test]
    fn continued_output_cancels_the_match() {
        let clock = ManualClock::new();
        let start = clock.now();
        let mut w = watch(&clock);
        w.feed("Traceback (most recent call last):\n", start);
        w.feed("  File x\n", start + Duration::from_secs(2));
        assert!(w.check(start + Duration::from_secs(20)).is_none());
    }

    #[test]
    fn failure_and_ready_lines_are_detected() {
        let clock = ManualClock::new();
        let start = clock.now();
        let mut w = watch(&clock);
        w.feed("FATAL: cannot start\n", start);
        assert_eq!(
            w.check(start + Duration::from_secs(10)).unwrap().reason(),
            "failure: FATAL: cannot start"
        );
        let mut w = watch(&clock);
        w.feed("Server started\n", start);
        assert_eq!(
            w.check(start + Duration::from_secs(10)).unwrap().reason(),
            "ready: Server started"
        );
    }

    #[test]
    fn error_alone_is_not_a_pattern() {
        let clock = ManualClock::new();
        let start = clock.now();
        let mut w = watch(&clock);
        w.feed("some error happened\n", start);
        assert!(w.check(start + Duration::from_secs(11)).is_none());
    }

    #[test]
    fn output_buffer_keeps_head_and_tail() {
        let mut b = OutputBuffer::new(5);
        b.push("abcdefghij");
        assert!(!b.lost());
        assert_eq!(b.text(), "abcdefghij");
        b.push("klmno");
        assert!(b.lost());
        assert_eq!(b.text(), "abcdeklmno");
    }
}
