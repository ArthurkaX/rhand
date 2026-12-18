//! The headless agent loop: model ↔ one bash tool.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::bash::{self, Detached, RunOutcome};
use crate::config::Config;
use crate::history::{Block, Msg, Role, est_msg_tokens, est_tokens};
use crate::meter;
use crate::provider::{self, Provider, ToolChoice, Usage};
use crate::providers;
use crate::session::{self, Session};

const COMPACT_PROMPT: &str = "Summarize the work so far for a fresh context: the task, what has been done, \
the current state of the machine and files, and the next steps. Be brief and specific; answer with the \
summary only.";

#[derive(Deserialize)]
struct BashInput {
    #[serde(default)]
    command: String,
    timeout: Option<u64>,
    detach: Option<bool>,
    /// Call ids whose results should be forgotten.
    #[serde(default)]
    forget: Vec<u32>,
    /// Replaces the first forgotten result (or, alone, becomes this call's result).
    note: Option<String>,
}

struct Job {
    id: u32,
    det: Detached,
    /// Exit code once it has been reported.
    finished: Option<i32>,
}

pub struct Agent {
    cfg: Config,
    provider: Box<dyn Provider>,
    session: Session,
    system: String,
    cwd: PathBuf,
    task: String,
    history: Vec<Msg>,
    calls: u32,
    jobs: Vec<Job>,
    /// Context size measured at the last reply.
    last_context: u64,
    /// `history.len()` at the moment of that measurement.
    measured_at: usize,
    total: Usage,
    started: Instant,
    /// Set to stop the command of the current turn (Ctrl-C).
    cancel: Arc<AtomicBool>,
}

impl Agent {
    pub fn new(cfg: Config, client: reqwest::Client, session: Session, cwd: PathBuf) -> Result<Self> {
        bash::ensure_cwd(&cwd)?;
        let system = provider::system_prompt(&cwd.display().to_string(), std::env::consts::OS);
        let schema = format!("{}{}", provider::tool_description(), provider::tool_parameters());
        let size = est_tokens(&system) + est_tokens(&schema);
        eprintln!(
            "[rh] prompt + tool schema ≈ {size} tokens · model {} · session {}",
            cfg.model,
            session.dir.display()
        );
        let provider = providers::build(&cfg, client);
        Ok(Self {
            cfg,
            provider,
            session,
            system,
            cwd,
            task: String::new(),
            history: Vec::new(),
            calls: 0,
            jobs: Vec::new(),
            last_context: 0,
            measured_at: 0,
            total: Usage::default(),
            started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
        })
    }

    pub async fn run(&mut self, task: String) -> Result<String> {
        self.task = task.clone();
        self.history.push(Msg::user_text(task));

        for turn in 1..=self.cfg.max_turns {
            self.maybe_compact().await?;

            let mut printed = false;
            let mut on_text = |t: &str| {
                printed = true;
                eprint!("{t}");
            };
            let mut retried_thinking = false;
            let reply = loop {
                match self
                    .provider
                    .complete(&self.system, &self.history, ToolChoice::Auto, &mut on_text)
                    .await
                {
                    Ok(r) => break r,
                    Err(e) if !retried_thinking && is_thinking_error(&e) => {
                        eprintln!("[rh] thinking signature rejected: dropping all thinking blocks and retrying");
                        self.drop_thinking();
                        retried_thinking = true;
                    }
                    Err(e) => return Err(e),
                }
            };
            if printed {
                eprintln!();
            }

            if reply.stop_reason.as_deref() == Some("refusal") {
                let text = reply.text();
                bail!(
                    "model refused to continue{}",
                    if text.is_empty() { String::new() } else { format!(": {text}") }
                );
            }
            self.total.plus(reply.usage);
            let truncated = reply.stop_reason.as_deref() == Some("max_tokens");
            let tool_uses: Vec<(String, Value)> = reply
                .blocks
                .iter()
                .filter_map(|b| match b {
                    Block::ToolUse { id, input, .. } => Some((id.clone(), input.clone())),
                    _ => None,
                })
                .collect();

            self.history.push(Msg { role: Role::Assistant, blocks: reply.blocks.clone() });
            self.last_context = reply.usage.context();
            self.measured_at = self.history.len();

            let meter_line = meter::line(
                self.last_context,
                self.cfg.context_window,
                reply.usage,
                self.cfg.price.as_ref().map(|p| self.total.cost(p)),
                self.started.elapsed(),
                turn,
            );

            if tool_uses.is_empty() {
                if truncated {
                    self.history.push(Msg::user_text(
                        "Your last reply was cut off by max_tokens. Continue from where it stopped.",
                    ));
                    continue;
                }
                eprintln!("{meter_line}");
                let text = reply.text();
                if text.trim().is_empty() {
                    bail!("model returned an empty reply without calling bash");
                }
                return Ok(text);
            }

            let mut results = Vec::new();
            for (id, input) in tool_uses {
                results.push(self.run_tool(&id, input).await);
            }
            if truncated {
                results.push(Block::Text(
                    "Your last reply was cut off by max_tokens; part of it may be missing. Continue the task."
                        .into(),
                ));
            }
            // Append-only: the meter is added to the same message, never rewritten.
            results.push(Block::Text(meter_line.clone()));
            self.history.push(Msg { role: Role::User, blocks: results });
            eprintln!("{meter_line}");
        }

        bail!("no final answer after {} turns", self.cfg.max_turns)
    }

    async fn run_tool(&mut self, id: &str, input: Value) -> Block {
        let parsed: BashInput = match serde_json::from_value(input) {
            Ok(p) => p,
            Err(e) => {
                return Block::ToolResult {
                    id: id.to_string(),
                    n: self.calls + 1,
                    content: format!("invalid bash input: {e}"),
                    is_error: true,
                };
            }
        };
        let forget = parsed.forget.clone();
        let note = parsed.note.clone();
        let prune_only = parsed.command.trim().is_empty() && (!forget.is_empty() || note.is_some());
        if parsed.command.trim().is_empty() && !prune_only {
            return Block::ToolResult {
                id: id.to_string(),
                n: self.calls + 1,
                content: "command is empty".into(),
                is_error: true,
            };
        }
        self.calls += 1;
        let n = self.calls;
        let pruning = !forget.is_empty() || note.is_some();

        if prune_only {
            let report = self.forget(&forget, note.as_deref());
            eprintln!("#{n} prune: {report}");
            return Block::ToolResult {
                id: id.to_string(),
                n,
                content: format!("#{n} {report}"),
                is_error: false,
            };
        }

        let mut block = self.run_command(id, n, parsed).await;
        if pruning
            && let Block::ToolResult { content, .. } = &mut block
        {
            let report = self.forget(&forget, note.as_deref());
            eprintln!("#{n} prune: {report}");
            content.push_str(&format!("\n{report}"));
        }
        block
    }

    async fn run_command(&mut self, id: &str, n: u32, parsed: BashInput) -> Block {
        if parsed.detach.unwrap_or(false) {
            eprintln!("#{n} $ {} [detach]", parsed.command);
            let job_id = self.jobs.len() as u32 + 1;
            let log = self.session.job_log(job_id);
            let command = parsed.command.clone();
            let cwd = self.cwd.clone();
            let spawned = tokio::task::spawn_blocking(move || bash::spawn_detached(&command, &cwd, &log))
                .await
                .context("join error");
            let det = match spawned {
                Ok(Ok(d)) => d,
                Ok(Err(e)) => {
                    return Block::ToolResult {
                        id: id.to_string(),
                        n,
                        content: format!("#{n} detach failed: {e:#}"),
                        is_error: true,
                    };
                }
                Err(e) => {
                    return Block::ToolResult {
                        id: id.to_string(),
                        n,
                        content: format!("#{n} detach failed: {e}"),
                        is_error: true,
                    };
                }
            };
            eprintln!("#{n} detached job {job_id} pid {} log {}", det.pid, det.log.display());
            let content = format!(
                "#{n} detached job={job_id} pid={} log={}",
                det.pid,
                det.log.display()
            );
            self.jobs.push(Job { id: job_id, det, finished: None });
            return Block::ToolResult { id: id.to_string(), n, content, is_error: false };
        }

        let timeout = match parsed.timeout {
            Some(0) | None => self.cfg.default_timeout,
            Some(t) => t,
        };
        eprintln!("#{n} $ {}", parsed.command);
        let command = parsed.command.clone();
        let cwd = self.cwd.clone();
        let limit = self.cfg.output_limit;
        let full_path = self.session.output_path(n);
        // A fresh flag per command: an interrupted turn can only stop its own command.
        let cancel = Arc::new(AtomicBool::new(false));
        self.cancel = cancel.clone();
        let outcome: RunOutcome = match tokio::task::spawn_blocking(move || {
            let cancelled = || cancel.load(Ordering::SeqCst);
            bash::run_in_pty(&command, &cwd, Duration::from_secs(timeout), limit, &cancelled)
        })
        .await
        {
            Ok(Ok(o)) => o,
            Ok(Err(e)) => {
                return Block::ToolResult {
                    id: id.to_string(),
                    n,
                    content: format!("#{n} failed to run: {e:#}"),
                    is_error: true,
                };
            }
            Err(e) => {
                return Block::ToolResult {
                    id: id.to_string(),
                    n,
                    content: format!("#{n} failed to run: {e}"),
                    is_error: true,
                };
            }
        };

        let head = bash::header(n, &outcome);
        let mut content = String::new();
        content.push_str(&head);
        content.push('\n');
        let truncated = outcome.output.chars().count() < outcome.full_chars;
        if truncated {
            // The full text is kept for the session; history only sees head+tail.
            content.push_str(&outcome.output);
            content.push('\n');
            content.push_str(&format!("full output: {}", full_path.display()));
            if let Err(e) = session::write_full(&full_path, &outcome.full) {
                eprintln!("[rh] warning: {e:#}");
            }
        } else {
            content.push_str(&outcome.output);
        }
        if outcome.timed_out {
            content.push_str(&format!("\n[killed by timeout after {timeout}s]"));
        }
        if outcome.cancelled {
            content.push_str("\n[killed by the user]");
        }

        preview(&head, &outcome.output);
        self.reap_jobs();

        Block::ToolResult { id: id.to_string(), n, content, is_error: false }
    }

    /// Replaces the contents of the given results and drops every thinking block
    /// (editing history invalidates preserved thinking).
    fn forget(&mut self, ids: &[u32], note: Option<&str>) -> String {
        let mut replaced = Vec::new();
        let mut first = true;
        for msg in &mut self.history {
            for b in &mut msg.blocks {
                if let Block::ToolResult { n, content, .. } = b
                    && ids.contains(n)
                    && !replaced.contains(n)
                {
                    *content = match note {
                        Some(note) if first => note.to_string(),
                        _ => format!("[#{n} forgotten]"),
                    };
                    replaced.push(*n);
                    first = false;
                }
            }
        }
        // Only a real edit to history invalidates preserved thinking.
        if !replaced.is_empty() {
            self.drop_thinking();
        }
        let missing: Vec<u32> = ids.iter().filter(|n| !replaced.contains(n)).copied().collect();
        let mut report = if replaced.is_empty() {
            // A note without ids has no result to land in; keep it as this call's result.
            match note {
                Some(note) if ids.is_empty() => format!("note: {note}"),
                _ => "nothing forgotten".to_string(),
            }
        } else {
            let list: Vec<String> = replaced.iter().map(|n| format!("#{n}")).collect();
            format!("forgot {}", list.join(", "))
        };
        if !missing.is_empty() {
            let list: Vec<String> = missing.iter().map(|n| format!("#{n}")).collect();
            report.push_str(&format!(" (unknown: {})", list.join(", ")));
        }
        report
    }

    fn drop_thinking(&mut self) {
        for msg in &mut self.history {
            msg.blocks.retain(|b| !matches!(b, Block::Thinking(_)));
        }
        self.history.retain(|m| !m.blocks.is_empty());
    }

    /// Forgets the older half of all tool results (used when compaction is too long).
    fn forget_older_half(&mut self) -> String {
        let mut ids = Vec::new();
        for msg in &self.history {
            for b in &msg.blocks {
                if let Block::ToolResult { n, .. } = b {
                    ids.push(*n);
                }
            }
        }
        let half = ids.len() / 2;
        ids.truncate(half);
        self.forget(&ids, None)
    }

    fn estimated_context(&self) -> u64 {
        let from = self.measured_at.min(self.history.len());
        let added: u64 = self.history[from..].iter().map(est_msg_tokens).sum();
        self.last_context + added
    }

    async fn maybe_compact(&mut self) -> Result<()> {
        let estimated = self.estimated_context();
        let limit = (self.cfg.context_window as f64 * self.cfg.compact_at) as u64;
        if estimated <= limit {
            return Ok(());
        }
        eprintln!(
            "[rh] compaction: estimated context {estimated} > {limit} ({:.0}% of {})",
            self.cfg.compact_at * 100.0,
            self.cfg.context_window
        );

        let mut retried = false;
        loop {
            let mut probe = self.history.clone();
            probe.push(Msg::user_text(COMPACT_PROMPT));
            let mut sink = |_: &str| {};
            match self
                .provider
                .complete(&self.system, &probe, ToolChoice::None, &mut sink)
                .await
            {
                Ok(reply) => {
                    let summary = reply.text().trim().to_string();
                    if summary.is_empty() {
                        bail!("compaction returned an empty summary");
                    }
                    self.history = vec![
                        Msg::user_text(self.task.clone()),
                        Msg::user_text(format!("Summary of the work so far:\n\n{summary}")),
                    ];
                    self.last_context = 0;
                    self.measured_at = 0;
                    eprintln!(
                        "[rh] compaction done: {} chars of summary, history reset to task + summary",
                        summary.len()
                    );
                    return Ok(());
                }
                Err(e) if !retried && is_length_error(&e) => {
                    eprintln!("[rh] compaction request is too long: forgetting older outputs");
                    let report = self.forget_older_half();
                    eprintln!("[rh] {report}");
                    retried = true;
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn reap_jobs(&mut self) {
        for job in &mut self.jobs {
            if job.finished.is_some() {
                continue;
            }
            if let Some(code) = job.det.try_finish() {
                job.finished = Some(code);
                eprintln!("[rh] job {} finished with exit {code}", job.id);
            }
        }
    }

    /// Tells the user which detached jobs are still alive. They are not killed.
    pub fn report_jobs(&mut self) {
        for job in &mut self.jobs {
            if job.finished.is_some() {
                continue;
            }
            if job.det.try_finish().is_none() {
                eprintln!(
                    "[rh] job {} is still running: pid {} log {}",
                    job.id,
                    job.det.pid,
                    job.det.log.display()
                );
            }
        }
    }

    /// After a cancelled turn, answers every dangling `tool_use` of the last
    /// assistant message so the next request stays valid for both APIs.
    pub fn interrupt_turn(&mut self) {
        // The cancelled future dropped its join handle, but the blocking bash loop
        // is still polling: this flag makes it kill the process group and return.
        self.cancel.store(true, Ordering::SeqCst);
        let Some(last) = self.history.last() else {
            return;
        };
        if last.role != Role::Assistant {
            return;
        }
        let ids: Vec<String> = last
            .blocks
            .iter()
            .filter_map(|b| match b {
                Block::ToolUse { id, .. } => Some(id.clone()),
                _ => None,
            })
            .collect();
        if ids.is_empty() {
            return;
        }
        let blocks = ids
            .into_iter()
            .map(|id| Block::ToolResult {
                id,
                n: self.calls,
                content: "interrupted by the user (Ctrl-C); the output was discarded".into(),
                is_error: true,
            })
            .collect();
        self.history.push(Msg { role: Role::User, blocks });
    }
}

fn is_thinking_error(e: &anyhow::Error) -> bool {
    let text = format!("{e:#}").to_lowercase();
    text.contains("400") && (text.contains("signature") || text.contains("thinking"))
}

fn is_length_error(e: &anyhow::Error) -> bool {
    let text = format!("{e:#}").to_lowercase();
    [
        "too long",
        "context length",
        "maximum context",
        "context_length_exceeded",
        "exceeds the maximum",
    ]
    .iter()
    .any(|needle| text.contains(needle))
}

fn preview(head: &str, output: &str) {
    eprintln!("{head}");
    for (shown, line) in output.lines().enumerate() {
        if shown == 3 {
            eprintln!("  …");
            break;
        }
        let short: String = line.chars().take(160).collect();
        eprintln!("  {short}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn agent() -> Agent {
        #[allow(deprecated)]
        rustls::crypto::ring::default_provider().install_default().ok();
        let cfg = crate::config::test_config();
        Agent {
            provider: providers::build(&cfg, reqwest::Client::new()),
            cfg,
            session: Session { dir: std::env::temp_dir() },
            system: String::new(),
            cwd: std::env::temp_dir(),
            task: "the task".into(),
            history: Vec::new(),
            calls: 0,
            jobs: Vec::new(),
            last_context: 0,
            measured_at: 0,
            total: Usage::default(),
            started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    fn result(n: u32, content: &str) -> Block {
        Block::ToolResult { id: format!("tu_{n}"), n, content: content.into(), is_error: false }
    }

    fn content_of(a: &Agent, n: u32) -> Option<String> {
        for msg in &a.history {
            for b in &msg.blocks {
                if let Block::ToolResult { n: m, content, .. } = b
                    && *m == n
                {
                    return Some(content.clone());
                }
            }
        }
        None
    }

    #[test]
    fn forgets_results_and_keeps_append_only_rest() {
        let mut a = agent();
        a.history.push(Msg {
            role: Role::Assistant,
            blocks: vec![Block::Thinking(serde_json::json!({"type": "thinking"})), Block::Text("ok".into())],
        });
        a.history.push(Msg { role: Role::User, blocks: vec![result(1, "one"), result(2, "two")] });
        a.history.push(Msg { role: Role::User, blocks: vec![result(3, "three")] });

        let report = a.forget(&[1, 3], None);
        assert!(report.contains("#1") && report.contains("#3"), "{report}");
        assert_eq!(content_of(&a, 1).as_deref(), Some("[#1 forgotten]"));
        assert_eq!(content_of(&a, 2).as_deref(), Some("two"));
        assert_eq!(content_of(&a, 3).as_deref(), Some("[#3 forgotten]"));
        // Every thinking block is gone after a prune.
        assert!(
            a.history.iter().all(|m| m.blocks.iter().all(|b| !matches!(b, Block::Thinking(_)))),
            "thinking blocks must be dropped"
        );
    }

    #[test]
    fn note_goes_into_the_first_forgotten_result() {
        let mut a = agent();
        a.history.push(Msg { role: Role::User, blocks: vec![result(1, "one"), result(2, "two")] });
        a.forget(&[1, 2], Some("kept: builds pass"));
        assert_eq!(content_of(&a, 1).as_deref(), Some("kept: builds pass"));
        assert_eq!(content_of(&a, 2).as_deref(), Some("[#2 forgotten]"));
    }

    fn has_thinking(a: &Agent) -> bool {
        a.history
            .iter()
            .any(|m| m.blocks.iter().any(|b| matches!(b, Block::Thinking(_))))
    }

    fn with_thinking(mut a: Agent) -> Agent {
        a.history.insert(
            0,
            Msg {
                role: Role::Assistant,
                blocks: vec![
                    Block::Thinking(serde_json::json!({"type": "thinking", "signature": "s"})),
                    Block::Text("ok".into()),
                ],
            },
        );
        a.history.push(Msg { role: Role::User, blocks: vec![result(1, "one")] });
        a
    }

    #[test]
    fn interrupt_closes_dangling_tool_use() {
        let mut a = agent();
        a.history.push(Msg {
            role: Role::Assistant,
            blocks: vec![
                Block::Text("running".into()),
                Block::ToolUse {
                    id: "tu_1".into(),
                    name: "bash".into(),
                    input: serde_json::json!({"command": "sleep 100"}),
                },
            ],
        });
        a.interrupt_turn();
        let last = a.history.last().unwrap();
        assert_eq!(last.role, Role::User);
        match &last.blocks[..] {
            [Block::ToolResult { id, content, is_error, .. }] => {
                assert_eq!(id, "tu_1");
                assert!(content.contains("interrupted"), "{content}");
                assert!(is_error);
            }
            other => panic!("unexpected blocks: {other:?}"),
        }
    }

    #[test]
    fn interrupt_leaves_history_alone_without_tool_use() {
        let mut a = agent();
        a.history.push(Msg { role: Role::Assistant, blocks: vec![Block::Text("hi".into())] });
        a.interrupt_turn();
        assert_eq!(a.history.len(), 1);

        let mut empty = agent();
        empty.interrupt_turn();
        assert!(empty.history.is_empty());

        let mut results = agent();
        results.history.push(Msg { role: Role::User, blocks: vec![result(1, "one")] });
        results.interrupt_turn();
        assert_eq!(results.history.len(), 1);
    }

    #[test]
    fn keeps_thinking_when_nothing_was_replaced() {
        let mut a = with_thinking(agent());
        let report = a.forget(&[], Some("just a note"));
        assert_eq!(report, "note: just a note");
        assert!(has_thinking(&a), "thinking must survive a no-op prune");
        assert_eq!(content_of(&a, 1).as_deref(), Some("one"));

        let mut a = with_thinking(agent());
        let report = a.forget(&[7], None);
        assert!(report.contains("nothing forgotten"), "{report}");
        assert!(has_thinking(&a), "thinking must survive unknown ids");
    }

    #[test]
    fn note_without_ids_is_kept_in_the_result() {
        let mut a = agent();
        a.history.push(Msg { role: Role::User, blocks: vec![result(1, "one")] });
        let report = a.forget(&[], Some("remember: build passes"));
        assert_eq!(report, "note: remember: build passes");
        assert_eq!(content_of(&a, 1).as_deref(), Some("one"));
    }

    #[test]
    fn reports_unknown_ids() {
        let mut a = agent();
        a.history.push(Msg { role: Role::User, blocks: vec![result(1, "one")] });
        let report = a.forget(&[1, 7], None);
        assert!(report.contains("forgot #1"));
        assert!(report.contains("unknown: #7"));
    }

    #[test]
    fn forget_older_half_keeps_the_newer_results() {
        let mut a = agent();
        a.history.push(Msg {
            role: Role::User,
            blocks: vec![result(1, "1"), result(2, "2"), result(3, "3"), result(4, "4")],
        });
        a.forget_older_half();
        assert_eq!(content_of(&a, 1).as_deref(), Some("[#1 forgotten]"));
        assert_eq!(content_of(&a, 2).as_deref(), Some("[#2 forgotten]"));
        assert_eq!(content_of(&a, 3).as_deref(), Some("3"));
        assert_eq!(content_of(&a, 4).as_deref(), Some("4"));
    }

    #[test]
    fn estimates_context_from_last_measurement() {
        let mut a = agent();
        a.history.push(Msg::user_text("first"));
        a.last_context = 1000;
        a.measured_at = 1;
        assert_eq!(a.estimated_context(), 1000);
        a.history.push(Msg::user_text("x".repeat(400)));
        assert_eq!(a.estimated_context(), 1000 + est_msg_tokens(&a.history[1]));
    }

    #[test]
    fn detects_thinking_and_length_errors() {
        let thinking = anyhow::anyhow!(
            "Anthropic returned 400 Bad Request: invalid `signature` in `thinking` block"
        );
        assert!(is_thinking_error(&thinking));
        assert!(!is_thinking_error(&anyhow::anyhow!("Anthropic returned 500: oops")));

        let length = anyhow::anyhow!("OpenAI returned 400: This model's maximum context length is 8192 tokens");
        assert!(is_length_error(&length));
        assert!(is_length_error(&anyhow::anyhow!("Anthropic returned 400: prompt is too long")));
        assert!(!is_length_error(&anyhow::anyhow!("connection reset")));
    }

    #[test]
    fn parses_forget_and_note_input() {
        let parsed: BashInput =
            serde_json::from_value(serde_json::json!({"forget": [1, 2], "note": "n", "command": ""})).unwrap();
        assert_eq!(parsed.forget, vec![1, 2]);
        assert_eq!(parsed.note.as_deref(), Some("n"));
        assert!(parsed.command.is_empty());

        let parsed: BashInput = serde_json::from_value(serde_json::json!({"command": "ls"})).unwrap();
        assert!(parsed.forget.is_empty());
        assert!(parsed.note.is_none());
    }
}
