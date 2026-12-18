//! The headless agent loop: model ↔ one bash tool.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::bash::{self, Detached, RunOutcome};
use crate::compaction::{self, Prepared, Settings};
use crate::config::{Config, EFFORTS, ProviderKind};
use crate::events::{Event, Meter, Sink, ToolResult};
use crate::history::{Block, Msg, Role, est_msg_tokens, est_tokens};
use crate::llm::provider::{self, Progress, Provider, Reply, RequestOptions, ToolChoice, Usage};
use crate::llm::providers;
use crate::session::{self, Meta, Session};
use crate::snapshots::Snapshots;
use crate::text;

#[derive(Deserialize)]
struct BashInput {
    #[serde(default)]
    command: String,
    timeout_s: Option<u64>,
    /// Legacy sessions used `timeout`; keep understanding it.
    timeout: Option<u64>,
    description: Option<String>,
    detach: Option<bool>,
    /// Call ids whose results should be forgotten (legacy sessions).
    #[serde(default)]
    forget: Vec<u32>,
    /// Replaces the first forgotten result (legacy sessions).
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
    client: reqwest::Client,
    provider: Box<dyn Provider>,
    session: Session,
    meta: Meta,
    /// Model replies so far, kept across resumes for the footer.
    turns_done: u32,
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
    /// Where turn events go: stderr when headless, the feed in the TUI.
    sink: Arc<Mutex<Box<dyn Sink>>>,
    /// Harness notes delivered to the model before the next user message (/undo, /context).
    notes: Vec<String>,
    /// Whether the snapshots-off notice has already been shown.
    snap_warned: bool,
}

impl Agent {
    fn emit(&self, event: Event) {
        match self.sink.lock() {
            Ok(mut sink) => sink.emit(event),
            Err(poisoned) => poisoned.into_inner().emit(event),
        }
    }

    pub fn new(
        cfg: Config,
        client: reqwest::Client,
        session: Session,
        cwd: PathBuf,
        sink: Box<dyn Sink>,
    ) -> Result<Self> {
        let meta = Meta::fresh(session.id(), &cwd, &cfg.model);
        Self::build(cfg, client, session, cwd, meta, Vec::new(), sink)
    }

    /// A session read from disk: its history, title and counters carry over.
    pub fn resume(
        cfg: Config,
        client: reqwest::Client,
        session: Session,
        cwd: PathBuf,
        meta: Meta,
        history: Vec<Msg>,
        sink: Box<dyn Sink>,
    ) -> Result<Self> {
        Self::build(cfg, client, session, cwd, meta, history, sink)
    }

    fn build(
        cfg: Config,
        client: reqwest::Client,
        session: Session,
        cwd: PathBuf,
        meta: Meta,
        history: Vec<Msg>,
        mut sink: Box<dyn Sink>,
    ) -> Result<Self> {
        bash::ensure_cwd(&cwd)?;
        let system = system_prompt(&session);
        let tool_description =
            provider::tool_description(&provider::current_user(), &cwd, cfg.default_timeout);
        let schema = format!("{}{}", tool_description, provider::tool_parameters());
        let size = est_tokens(&system) + est_tokens(&schema);
        sink.emit(Event::Startup {
            tokens: size,
            model: cfg.model.clone(),
            session: session.dir.clone(),
        });
        if !history.is_empty() {
            let title = if meta.title.is_empty() {
                String::new()
            } else {
                format!(" \"{}\"", meta.title)
            };
            sink.emit(Event::Notice(format!(
                "resumed session{title} · {} turns",
                meta.turns
            )));
        }
        let provider = providers::build(&cfg, client.clone());
        let task = first_task(&history);
        let calls = max_call(&history);
        let last_context = meta.context;
        let measured_at = history.len();
        let turns_done = meta.turns;
        let total = meta.usage;
        let mut agent = Self {
            cfg,
            client,
            provider,
            session,
            meta,
            turns_done,
            system,
            cwd,
            task,
            history,
            calls,
            jobs: Vec::new(),
            last_context,
            measured_at,
            total,
            started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
            sink: Arc::new(Mutex::new(sink)),
            notes: Vec::new(),
            snap_warned: false,
        };
        // Resuming marks the session as the newest and records the model in use.
        agent.persist();
        Ok(agent)
    }

    pub async fn run(&mut self, task: String) -> Result<String> {
        self.checkpoint_turn(&task);
        self.task = task.clone();
        if self.meta.title.is_empty() {
            self.meta.title = session::title_from(&task);
        }
        let first_message = self.history.is_empty();
        if !self.notes.is_empty() {
            let notes = std::mem::take(&mut self.notes).join("\n");
            self.history.push(Msg::user_text(notes));
        }
        if first_message {
            self.history.push(Msg {
                role: Role::User,
                blocks: vec![
                    Block::Text(session::context_block(&self.cwd)),
                    Block::Text(task),
                ],
            });
        } else {
            self.history.push(Msg::user_text(task));
        }
        self.persist();

        let mut overflow_compacted = false;
        for _ in 1..=self.cfg.max_turns {
            if !overflow_compacted {
                self.compact_context(false).await?;
            }

            let mut retried_thinking = false;
            let reply = loop {
                match self
                    .complete(RequestOptions::normal(ToolChoice::Auto))
                    .await
                {
                    Ok(r) => break r,
                    Err(e) if !retried_thinking && is_thinking_error(&e) => {
                        self.emit(Event::Notice(
                            "thinking signature rejected: dropping all thinking blocks and retrying"
                                .into(),
                        ));
                        self.drop_thinking();
                        retried_thinking = true;
                    }
                    Err(e) if compaction::overflow(&e) => {
                        if !overflow_compacted && self.compact_context(true).await? {
                            overflow_compacted = true;
                            continue;
                        }
                        let window = if self.cfg.context_window > 0 {
                            format!(" of {} tokens", self.cfg.context_window)
                        } else {
                            String::new()
                        };
                        return Err(e.context(format!(
                            "the context no longer fits the model's window{window}"
                        )));
                    }
                    Err(e) => return Err(e),
                }
            };
            overflow_compacted = false;

            if reply.stop_reason.as_deref() == Some("refusal") {
                let text = reply.text();
                bail!(
                    "model refused to continue{}",
                    if text.is_empty() {
                        String::new()
                    } else {
                        format!(": {text}")
                    }
                );
            }
            self.total.plus(reply.usage);
            self.turns_done += 1;
            if let Some(text) = thinking_text(&reply) {
                self.emit(Event::Thinking(text));
            }
            let truncated = reply.stop_reason.as_deref() == Some("max_tokens");
            let tool_uses: Vec<(String, Value)> = reply
                .blocks
                .iter()
                .filter_map(|b| match b {
                    Block::ToolUse { id, input, .. } => Some((id.clone(), input.clone())),
                    _ => None,
                })
                .collect();

            self.history.push(Msg {
                role: Role::Assistant,
                blocks: reply.blocks.clone(),
            });
            self.last_context = reply.usage.context();
            self.measured_at = self.history.len();
            self.persist();

            let meter = Meter {
                context: self.last_context,
                prompt: reply.usage.prompt(),
                window: self.cfg.context_window,
                total: self.total,
                cost: self.cfg.price.as_ref().map(|p| self.total.cost(p)),
                elapsed: self.started.elapsed(),
                turn: self.turns_done,
            };
            let meter_line = meter.line();

            if tool_uses.is_empty() {
                // Like freehand, every reply is followed by the meter, the final one too,
                // so the next task starts after it.
                let mut blocks = Vec::new();
                if truncated {
                    blocks.push(Block::Text(
                        "Your last reply was cut off by max_tokens. Continue from where it stopped."
                            .into(),
                    ));
                }
                blocks.push(Block::Text(meter_line));
                self.history.push(Msg {
                    role: Role::User,
                    blocks,
                });
                self.persist();
                if truncated {
                    continue;
                }
                self.emit(Event::Meter(meter));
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
            results.push(Block::Text(meter_line));
            self.history.push(Msg {
                role: Role::User,
                blocks: results,
            });
            self.persist();
            self.emit(Event::Meter(meter));
        }

        bail!("no final answer after {} turns", self.cfg.max_turns)
    }

    /// One provider request, streaming the reply's text to the sink.
    async fn complete(&mut self, options: RequestOptions) -> Result<Reply> {
        let mut printed = false;
        let sink = Arc::clone(&self.sink);
        let tool_description = provider::tool_description(
            &provider::current_user(),
            &self.cwd,
            self.cfg.default_timeout,
        );
        let provider: &dyn Provider = &*self.provider;
        let result = provider
            .complete(
                &self.system,
                &tool_description,
                &self.history,
                options,
                &mut |event: Progress<'_>| {
                    let mut sink = match sink.lock() {
                        Ok(sink) => sink,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    match event {
                        Progress::Text(text) => {
                            printed = true;
                            sink.emit(Event::Text(text.to_string()));
                        }
                        Progress::Notice(notice) => sink.emit(Event::Notice(notice.to_string())),
                        Progress::Retry { seconds, text } => sink.emit(Event::Retry {
                            seconds,
                            text: text.to_string(),
                        }),
                    }
                },
            )
            .await;
        if printed {
            self.emit(Event::TextEnd);
        }
        result
    }

    async fn run_tool(&mut self, id: &str, input: Value) -> Block {
        let parsed: BashInput = match serde_json::from_value(input) {
            Ok(p) => p,
            Err(e) => return self.failed(id, self.calls + 1, format!("invalid bash input: {e}")),
        };
        let forget = parsed.forget.clone();
        let note = parsed.note.clone();
        let prune_only = parsed.command.trim().is_empty() && (!forget.is_empty() || note.is_some());
        if parsed.command.trim().is_empty() && !prune_only {
            return self.failed(id, self.calls + 1, "command is empty".into());
        }
        self.calls += 1;
        let n = self.calls;
        let pruning = !forget.is_empty() || note.is_some();

        if prune_only {
            let report = self.forget(&forget, note.as_deref());
            self.emit(Event::Prune {
                n,
                report: report.clone(),
            });
            return Block::ToolResult {
                id: id.to_string(),
                n,
                content: format!("#{n} {report}"),
                is_error: false,
            };
        }

        let (mut block, mut result) = self.run_command(id, n, parsed).await;
        if pruning && let Block::ToolResult { content, .. } = &mut block {
            let report = self.forget(&forget, note.as_deref());
            content.push_str(&format!("\n{report}"));
            if let Some(tool) = &mut result {
                tool.forget = Some(report);
            }
        }
        if let Some(tool) = result {
            self.emit(Event::ToolDone(tool));
        }
        block
    }

    /// A call that never ran: the model gets the reason, the feed a failed tool line.
    fn failed(&mut self, id: &str, n: u32, message: String) -> Block {
        self.emit(Event::ToolDone(ToolResult {
            n,
            head: message.clone(),
            exit: None,
            timed_out: false,
            cancelled: false,
            elapsed: Duration::ZERO,
            output: String::new(),
            full: None,
            error: Some(message.clone()),
            forget: None,
        }));
        Block::ToolResult {
            id: id.to_string(),
            n,
            content: message,
            is_error: true,
        }
    }

    async fn run_command(
        &mut self,
        id: &str,
        n: u32,
        parsed: BashInput,
    ) -> (Block, Option<ToolResult>) {
        if parsed.detach.unwrap_or(false) {
            self.emit(Event::ToolStart {
                n,
                command: parsed.command.clone(),
                description: parsed.description.clone(),
                detach: true,
            });
            let job_id = self.jobs.len() as u32 + 1;
            let log = self.session.job_log(job_id);
            let command = parsed.command.clone();
            let cwd = self.cwd.clone();
            let spawned =
                tokio::task::spawn_blocking(move || bash::spawn_detached(&command, &cwd, &log))
                    .await
                    .context("join error");
            let det = match spawned {
                Ok(Ok(d)) => d,
                Ok(Err(e)) => {
                    return (self.failed(id, n, format!("detach failed: {e:#}")), None);
                }
                Err(e) => {
                    return (self.failed(id, n, format!("detach failed: {e}")), None);
                }
            };
            self.emit(Event::Detached {
                n,
                job: job_id,
                pid: det.pid,
                log: det.log.clone(),
            });
            let content = format!(
                "#{n} detached job={job_id} pid={} log={}",
                det.pid,
                det.log.display()
            );
            self.jobs.push(Job {
                id: job_id,
                det,
                finished: None,
            });
            return (
                Block::ToolResult {
                    id: id.to_string(),
                    n,
                    content,
                    is_error: false,
                },
                None,
            );
        }

        self.emit(Event::ToolStart {
            n,
            command: parsed.command.clone(),
            description: parsed.description.clone(),
            detach: false,
        });
        let timeout = match parsed.timeout_s.or(parsed.timeout) {
            Some(0) | None => self.cfg.default_timeout,
            Some(t) => t,
        };
        let command = parsed.command.clone();
        let cwd = self.cwd.clone();
        // A fresh flag per command: an interrupted turn can only stop its own command.
        let cancel = Arc::new(AtomicBool::new(false));
        self.cancel = cancel.clone();
        let live = Arc::clone(&self.sink);
        let outcome: RunOutcome = match tokio::task::spawn_blocking(move || {
            let cancelled = || cancel.load(Ordering::SeqCst);
            let on_output = |text: &str| {
                if let Ok(mut sink) = live.lock() {
                    sink.emit(Event::ToolOutput {
                        n,
                        output: text.to_string(),
                    });
                }
            };
            bash::run_in_pty(
                &command,
                &cwd,
                Duration::from_secs(timeout),
                &cancelled,
                &on_output,
            )
        })
        .await
        {
            Ok(Ok(o)) => o,
            Ok(Err(e)) => {
                return (self.failed(id, n, format!("failed to run: {e:#}")), None);
            }
            Err(e) => {
                return (self.failed(id, n, format!("failed to run: {e}")), None);
            }
        };

        let limit = self.cfg.output_limit;
        let full_path = self.session.output_path(n);
        let full_text = outcome.output;
        let (shown, dropped) =
            text::truncate_middle(&full_text, limit, Some(&full_path.display().to_string()));
        let truncated = dropped > 0;
        let mut full = None;
        if truncated {
            // The full text is kept for the session; history only sees head+tail.
            if let Err(e) = session::write_full(&full_path, &full_text) {
                self.emit(Event::Notice(format!("warning: {e:#}")));
            }
            full = Some(full_path);
        }
        let tail = if outcome.cancelled {
            "[killed by the user]".to_string()
        } else if outcome.timed_out {
            format!("[killed after {timeout}s timeout]")
        } else {
            let code = outcome
                .exit_code
                .map(|code| code.to_string())
                .unwrap_or_else(|| "?".to_string());
            format!("[exit {code}, {:.1}s]", outcome.elapsed.as_secs_f64())
        };
        let mut content = String::new();
        if !shown.trim().is_empty() {
            content.push_str(shown.trim_end_matches('\n'));
            content.push('\n');
        }
        content.push_str(&tail);
        let display_output = if truncated {
            text::without_truncation_marker(&shown)
        } else {
            shown
        };

        self.reap_jobs();

        let tool = ToolResult {
            n,
            head: tail,
            exit: outcome.exit_code,
            timed_out: outcome.timed_out,
            cancelled: outcome.cancelled,
            elapsed: outcome.elapsed,
            output: display_output,
            full,
            error: None,
            forget: None,
        };
        (
            Block::ToolResult {
                id: id.to_string(),
                n,
                content,
                is_error: false,
            },
            Some(tool),
        )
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
        let missing: Vec<u32> = ids
            .iter()
            .filter(|n| !replaced.contains(n))
            .copied()
            .collect();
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
            msg.blocks.retain(|b| !b.is_signed_thinking());
        }
        self.history.retain(|m| !m.blocks.is_empty());
    }

    fn context_tokens(&self) -> u64 {
        if self.last_context > 0 && self.measured_at <= self.history.len() {
            let added: u64 = self.history[self.measured_at..]
                .iter()
                .map(est_msg_tokens)
                .sum();
            self.last_context.saturating_add(added)
        } else {
            let tool_description = provider::tool_description(
                &provider::current_user(),
                &self.cwd,
                self.cfg.default_timeout,
            );
            let schema = format!("{}{}", tool_description, provider::tool_parameters());
            est_tokens(&self.system)
                + est_tokens(&schema)
                + compaction::estimate_history(&self.history)
        }
    }

    fn compaction_settings(&self) -> Settings {
        Settings {
            enabled: self.cfg.autocompact.is_some(),
            threshold_tokens: self.cfg.autocompact,
            ..Settings::default()
        }
    }

    fn compaction_failed(&mut self, error: impl Into<String>) {
        self.emit(Event::Notice(format!(
            "compaction failed: {}",
            error.into()
        )));
    }

    fn archive_history(&self) -> Result<PathBuf> {
        let mut n = 1u32;
        let path = loop {
            let candidate = self.session.dir.join(format!("compaction-{n:04}.json"));
            if !candidate.exists() {
                break candidate;
            }
            n += 1;
        };
        let bytes = serde_json::to_vec(&serde_json::json!({"items": self.history}))
            .context("serializing the old history")?;
        std::fs::write(&path, bytes).with_context(|| format!("writing {}", path.display()))?;
        Ok(path)
    }

    async fn compact_context(&mut self, force: bool) -> Result<bool> {
        let window = (self.cfg.context_window > 0).then_some(self.cfg.context_window);
        let settings = self.compaction_settings();
        let before = self.context_tokens();
        let limit = compaction::threshold(window, &settings);
        if !force && limit.is_none_or(|limit| before <= limit) {
            return Ok(false);
        }
        let Some(prepared) = compaction::prepare(&self.history, settings.keep_recent_tokens) else {
            return Ok(false);
        };
        let percent = limit
            .filter(|_| self.cfg.context_window > 0)
            .map(|limit| (limit.saturating_mul(100) / self.cfg.context_window).min(255) as u8)
            .unwrap_or(0);
        self.emit(Event::Compacting {
            estimated: before,
            limit: limit.unwrap_or(0),
            percent,
            window: self.cfg.context_window,
        });

        let Prepared {
            previous,
            history,
            prefix,
            kept,
        } = prepared;
        let mut tasks = Vec::new();
        if !history.is_empty() || !previous.is_empty() {
            tasks.push((history, previous, false));
        }
        if !prefix.is_empty() {
            tasks.push((prefix, String::new(), true));
        }

        let mut parts = Vec::new();
        for (messages, previous, split) in tasks {
            let content = compaction::prompt(&messages, &previous, split);
            let user = Msg::user_text(content);
            let request_tokens = est_tokens(compaction::SYSTEM) + est_msg_tokens(&user);
            let Some(cap) = compaction::summary_cap(self.cfg.max_tokens, window, request_tokens)
            else {
                self.compaction_failed("not enough context space to generate a summary");
                return Ok(false);
            };
            let sink = Arc::clone(&self.sink);
            let reply = self
                .provider
                .complete(
                    compaction::SYSTEM,
                    "",
                    std::slice::from_ref(&user),
                    RequestOptions::summary(cap),
                    &mut |event: Progress<'_>| {
                        let mut sink = match sink.lock() {
                            Ok(sink) => sink,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        // The summary itself is not streamed into the feed.
                        match event {
                            Progress::Text(_) => {}
                            Progress::Notice(notice) => {
                                sink.emit(Event::Notice(notice.to_string()))
                            }
                            Progress::Retry { seconds, text } => sink.emit(Event::Retry {
                                seconds,
                                text: text.to_string(),
                            }),
                        }
                    },
                )
                .await;
            match reply {
                Ok(reply) => {
                    self.total.plus(reply.usage);
                    let summary = reply.text().trim().to_string();
                    let calls = reply
                        .blocks
                        .iter()
                        .any(|block| matches!(block, Block::ToolUse { .. }));
                    let incomplete = matches!(
                        reply.stop_reason.as_deref(),
                        Some("max_tokens" | "refusal" | "model_context_window_exceeded")
                    );
                    if summary.is_empty() || calls || incomplete {
                        self.persist();
                        self.compaction_failed(
                            "the summary was empty, incomplete, refused, or contained tool calls",
                        );
                        return Ok(false);
                    }
                    let mut part = String::new();
                    if split {
                        part.push_str("## Current Task (Early Messages)\n");
                    }
                    part.push_str(&summary);
                    parts.push(part);
                }
                Err(e) => {
                    self.persist();
                    self.compaction_failed(format!("{e:#}"));
                    return Ok(false);
                }
            }
        }

        let summary = parts.join("\n\n");
        let replacement: Vec<Msg> = std::iter::once(Msg::user_text(format!(
            "{}{}{}",
            compaction::PREFIX,
            summary,
            compaction::SUFFIX
        )))
        .chain(kept)
        .collect();
        if summary.is_empty()
            || compaction::estimate_history(&replacement)
                >= compaction::estimate_history(&self.history)
        {
            self.compaction_failed("the summary would not reduce the context");
            return Ok(false);
        }
        if let Err(e) = self.archive_history() {
            self.compaction_failed(format!("could not archive the old history: {e:#}"));
            return Ok(false);
        }
        self.history = replacement;
        self.last_context = 0;
        self.measured_at = 0;
        let after = self.context_tokens();
        self.persist();
        self.emit(Event::Compacted { before, after });
        Ok(true)
    }

    fn reap_jobs(&mut self) {
        let mut notices = Vec::new();
        for job in &mut self.jobs {
            if job.finished.is_some() {
                continue;
            }
            if let Some(code) = job.det.try_finish() {
                job.finished = Some(code);
                notices.push(format!("job {} finished with exit {code}", job.id));
            }
        }
        for text in notices {
            self.emit(Event::Notice(text));
        }
    }

    /// Tells the user which detached jobs are still alive. They are not killed.
    pub fn report_jobs(&mut self) {
        let mut notices = Vec::new();
        for job in &mut self.jobs {
            if job.finished.is_some() {
                continue;
            }
            if job.det.try_finish().is_none() {
                notices.push(format!(
                    "job {} is still running: pid {} log {}",
                    job.id,
                    job.det.pid,
                    job.det.log.display()
                ));
            }
        }
        for text in notices {
            self.emit(Event::Notice(text));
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
        self.history.push(Msg {
            role: Role::User,
            blocks,
        });
        self.persist();
    }

    /// What the UI needs after a session change, copied out so the agent's
    /// state stays its own.
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            dir: self.session.dir.clone(),
            cwd: self.cwd.clone(),
            meta: self.meta.clone(),
            history: self.history.clone(),
        }
    }

    /// The provider's name, for `/status`.
    /// Prompt and completion tokens over the whole session.
    pub fn totals(&self) -> (u64, u64) {
        (self.total.prompt(), self.total.output)
    }

    pub fn provider_name(&self) -> &'static str {
        match self.cfg.provider {
            ProviderKind::Anthropic => "anthropic",
            ProviderKind::Openai => "openai",
        }
    }

    /// The models offered by `/model`.
    pub async fn list_models(&self) -> Result<Vec<String>> {
        match self.cfg.provider {
            ProviderKind::Anthropic => Ok(anthropic_models(&self.cfg.model)),
            ProviderKind::Openai => {
                crate::llm::openai::list_models(
                    &self.client,
                    &self.cfg.base_url,
                    &self.cfg.api_key,
                    &self.cfg.headers,
                )
                .await
            }
        }
    }

    /// Switches the model of this session and of new ones made from it.
    pub fn set_model(&mut self, model: &str) -> Result<()> {
        let model = model.trim();
        if model.is_empty() {
            bail!("the model name is empty");
        }
        self.cfg.model = model.to_string();
        self.provider = providers::build(&self.cfg, self.client.clone());
        self.meta.model = self.cfg.model.clone();
        self.persist();
        Ok(())
    }

    /// Sets the reasoning effort (`None` leaves the provider default).
    pub fn set_effort(&mut self, effort: Option<&str>) -> Result<()> {
        if let Some(level) = effort
            && !EFFORTS.contains(&level)
        {
            bail!(
                "{} takes the effort {}",
                self.cfg.model,
                efforts_text(&EFFORTS)
            );
        }
        self.cfg.effort = effort.map(str::to_string);
        self.provider = providers::build(&self.cfg, self.client.clone());
        self.persist();
        Ok(())
    }

    /// Sets the rolling compaction threshold (`None` disables it).
    pub fn set_autocompact(&mut self, threshold: Option<u64>) {
        self.cfg.autocompact = threshold;
    }

    /// Queues a harness note for the model; it goes before the next user message.
    pub fn note(&mut self, text: impl Into<String>) {
        self.notes.push(text.into());
    }

    /// Makes sure the session's files on disk match what the agent holds.
    pub fn save_now(&mut self) {
        self.persist();
    }

    /// Adopts an edited `transcript.json`; thinking blocks are always reset.
    /// Returns `(messages before, messages after, thinking blocks dropped)`.
    pub fn apply_transcript(&mut self, history: Vec<Msg>) -> (usize, usize, usize) {
        let before = self.history.len();
        let (cleaned, dropped) = strip_thinking(history);
        let after = cleaned.len();
        self.history = cleaned;
        self.calls = max_call(&self.history);
        self.task = first_task(&self.history);
        self.measured_at = 0;
        self.last_context = 0;
        self.notes.push(format!(
            "[harness] loaded your edited transcript.json ({before} -> {after} messages)."
        ));
        self.persist();
        (before, after, dropped)
    }

    /// Records the folder before a turn for `/diff` and `/undo`; failures are notices, not turn errors.
    fn checkpoint_turn(&mut self, task: &str) {
        let snaps = Snapshots::new(&self.session.dir, &self.cwd);
        if let Some(reason) = snaps.disabled() {
            if !self.snap_warned {
                self.snap_warned = true;
                self.emit(Event::Notice(reason.to_string()));
            }
            return;
        }
        if let Err(e) = snaps.checkpoint(&snapshot_label(task)) {
            self.emit(Event::Notice(format!(
                "/diff and /undo: snapshot failed: {e:#}"
            )));
        }
    }

    /// `/new`: a fresh directory, an empty history; the provider stays.
    pub fn new_session(&mut self) -> Result<()> {
        let (session, meta) = Session::create(&self.cwd, &self.cfg.model)?;
        self.session = session;
        self.meta = meta;
        self.history.clear();
        self.calls = 0;
        self.turns_done = 0;
        self.last_context = 0;
        self.measured_at = 0;
        self.total = Usage::default();
        self.task.clear();
        self.jobs.clear();
        self.notes.clear();
        self.snap_warned = false;
        self.system = system_prompt(&self.session);
        self.persist();
        Ok(())
    }

    /// `/fork`: this history copied into a new session; the old one stays as it is.
    pub fn fork_session(&mut self) -> Result<std::path::PathBuf> {
        let (session, mut meta) = Session::create(&self.cwd, &self.cfg.model)?;
        meta.title = if self.meta.title.is_empty() {
            "branch".to_string()
        } else {
            format!("{} (branch)", self.meta.title)
        };
        meta.turns = self.turns_done;
        meta.context = self.last_context;
        meta.usage = self.total;
        session::save_meta(&session.dir, &meta)?;
        session::save_transcript(&session.dir, &self.history)?;
        self.session = session;
        self.meta = meta;
        self.jobs.clear();
        self.notes.clear();
        self.system = system_prompt(&self.session);
        Ok(self.session.dir.clone())
    }

    /// The user's messages, oldest first, for the rewind picker.
    pub fn checkpoints(&self) -> Vec<(usize, String)> {
        let mut found = Vec::new();
        for (index, msg) in self.history.iter().enumerate() {
            if msg.role != Role::User {
                continue;
            }
            for block in &msg.blocks {
                if let Block::Text(text) = block
                    && !session::is_context_block(text)
                    && !text.starts_with("[meter] ")
                    && !text.starts_with("[harness] ")
                    && !compaction::is_summary_message(text)
                    && !text.starts_with("Summary of the work so far:")
                    && !text.starts_with("Your last reply was cut off")
                {
                    let first = text.lines().next().unwrap_or("").trim().to_string();
                    found.push((index, first));
                    break;
                }
            }
        }
        found
    }

    /// Drops the history from `at` on and gives back the message that started
    /// that turn, for the input. The files are left as they are.
    pub fn rewind_to(&mut self, at: usize) -> Result<String> {
        if at >= self.history.len() {
            bail!("there is no message to rewind to");
        }
        let text = self
            .checkpoints()
            .into_iter()
            .find(|(index, _)| *index == at)
            .map(|(_, text)| text);
        let Some(text) = text else {
            bail!("the message at {at} is not one you sent");
        };
        self.history.truncate(at);
        self.turns_done = self
            .history
            .iter()
            .filter(|m| m.role == Role::Assistant)
            .count() as u32;
        self.last_context = 0;
        self.measured_at = 0;
        self.calls = max_call(&self.history);
        self.task = first_task(&self.history);
        self.persist();
        Ok(text)
    }

    /// `/resume` and `rh -r`: switch to a session already on disk. A session
    /// made in another folder takes the agent there, prompt and all.
    pub fn open_session(&mut self, dir: &std::path::Path) -> Result<()> {
        let mut meta = session::load_meta(dir)?;
        let history = session::load_transcript(dir)?;
        if meta.cwd.is_dir() && meta.cwd != self.cwd {
            self.cwd = meta.cwd.clone();
            self.emit(Event::Notice(format!("working in {}", self.cwd.display())));
        }
        self.session = Session {
            dir: dir.to_path_buf(),
        };
        self.system = system_prompt(&self.session);
        self.turns_done = meta.turns;
        self.last_context = meta.context;
        self.measured_at = history.len();
        self.calls = max_call(&history);
        self.task = first_task(&history);
        self.history = history;
        meta.updated = session::now();
        self.total = meta.usage;
        self.meta = meta;
        self.jobs.clear();
        self.notes.clear();
        self.persist();
        Ok(())
    }

    /// Removes a session directory nothing ever happened in, so quitting a
    /// fresh `rh` or canceling the startup picker leaves no litter.
    pub fn discard_if_empty(&mut self) {
        if self.meta.title.is_empty() && self.turns_done == 0 && self.history.is_empty() {
            let _ = std::fs::remove_dir_all(&self.session.dir);
        }
    }

    pub fn rename(&mut self, title: &str) {
        self.meta.title = title.trim().to_string();
        self.persist();
    }

    fn persist(&mut self) {
        self.meta.context = self.last_context;
        self.meta.turns = self.turns_done;
        self.meta.usage = self.total;
        self.meta.model = self.cfg.model.clone();
        self.meta.updated = session::now();
        let saved = session::save_meta(&self.session.dir, &self.meta)
            .and_then(|()| session::save_transcript(&self.session.dir, &self.history));
        if let Err(e) = saved {
            self.emit(Event::Notice(format!("session not saved: {e:#}")));
        }
    }
}

/// A session as the interface sees it.
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub dir: std::path::PathBuf,
    pub cwd: std::path::PathBuf,
    pub meta: Meta,
    pub history: Vec<Msg>,
}

/// The one-line start of a task used as a checkpoint label.
fn snapshot_label(task: &str) -> String {
    let first = task
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    if first.chars().count() > 80 {
        let mut out: String = first.chars().take(79).collect();
        out.push('…');
        out
    } else {
        first.to_string()
    }
}

/// Drops thinking blocks (and any message left empty) from an edited transcript.
fn strip_thinking(history: Vec<Msg>) -> (Vec<Msg>, usize) {
    let mut dropped = 0;
    let mut out = Vec::with_capacity(history.len());
    for mut msg in history {
        let before = msg.blocks.len();
        msg.blocks.retain(|block| !block.is_signed_thinking());
        dropped += before - msg.blocks.len();
        if !msg.blocks.is_empty() {
            out.push(msg);
        }
    }
    (out, dropped)
}

/// Models offered for Anthropic when `/model` has no service list.
fn anthropic_models(current: &str) -> Vec<String> {
    let mut models: Vec<String> = [
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "claude-fable-5-2",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    if !current.is_empty() && !models.iter().any(|model| model == current) {
        models.insert(0, current.to_string());
    }
    models
}

/// `low, medium, high, xhigh or max`.
fn efforts_text(levels: &[&str]) -> String {
    match levels {
        [] => String::new(),
        [one] => (*one).to_string(),
        [rest @ .., last] => format!("{} or {last}", rest.join(", ")),
    }
}

/// The system prompt names this session's transcript, so it is rebuilt on every session change.
fn system_prompt(session: &Session) -> String {
    provider::system_prompt(&session.transcript_path())
}

/// The first task of a history, which compaction keeps as its anchor.
fn first_task(history: &[Msg]) -> String {
    for msg in history {
        if msg.role != Role::User {
            continue;
        }
        for block in &msg.blocks {
            if let Block::Text(text) = block
                && !session::is_context_block(text)
                && !text.starts_with("[meter] ")
                && !text.starts_with("[harness] ")
                && !compaction::is_summary_message(text)
                && !text.starts_with("Summary of the work so far:")
                && !text.starts_with("Your last reply was cut off")
            {
                return text.clone();
            }
        }
    }
    String::new()
}

/// The highest call id in the history, so new calls do not reuse old numbers.
fn max_call(history: &[Msg]) -> u32 {
    history
        .iter()
        .flat_map(|m| m.blocks.iter())
        .filter_map(|b| match b {
            Block::ToolResult { n, .. } => Some(*n),
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

fn is_thinking_error(e: &anyhow::Error) -> bool {
    let text = format!("{e:#}").to_lowercase();
    text.contains("400") && (text.contains("signature") || text.contains("thinking"))
}

/// The text of the reply's thinking blocks, if the provider sent any.
fn thinking_text(reply: &Reply) -> Option<String> {
    let mut parts = Vec::new();
    for block in &reply.blocks {
        if let Block::Thinking(value) = block
            && let Some(text) = value.get("thinking").and_then(Value::as_str)
            && !text.trim().is_empty()
        {
            parts.push(text.trim().to_string());
        }
    }
    (!parts.is_empty()).then(|| parts.join("\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn agent() -> Agent {
        #[allow(deprecated)]
        rustls::crypto::ring::default_provider()
            .install_default()
            .ok();
        let cfg = crate::config::test_config();
        Agent {
            provider: providers::build(&cfg, reqwest::Client::new()),
            client: reqwest::Client::new(),
            cfg,
            session: Session {
                dir: std::env::temp_dir(),
            },
            meta: Meta::fresh("test".into(), std::env::temp_dir().as_path(), "test-model"),
            turns_done: 0,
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
            sink: Arc::new(Mutex::new(Box::new(crate::events::Null))),
            notes: Vec::new(),
            snap_warned: false,
        }
    }

    struct StubProvider {
        blocks: Vec<Block>,
        stop_reason: Option<String>,
        usage: Usage,
    }

    impl StubProvider {
        fn text(text: &str) -> Self {
            Self {
                blocks: vec![Block::Text(text.into())],
                stop_reason: Some("end_turn".into()),
                usage: Usage {
                    input: 10,
                    output: 20,
                    ..Usage::default()
                },
            }
        }
    }

    impl Provider for StubProvider {
        fn complete<'a>(
            &'a self,
            _system: &'a str,
            _tool_description: &'a str,
            _history: &'a [Msg],
            _options: RequestOptions,
            _progress: &'a mut dyn FnMut(Progress<'_>),
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Reply>> + 'a>> {
            let blocks = self.blocks.clone();
            let stop_reason = self.stop_reason.clone();
            let usage = self.usage;
            Box::pin(async move {
                Ok(Reply {
                    blocks,
                    stop_reason,
                    usage,
                })
            })
        }
    }

    fn compaction_history() -> Vec<Msg> {
        vec![
            Msg::user_text("a".repeat(80_000)),
            Msg {
                role: Role::Assistant,
                blocks: vec![Block::Text("old answer".into())],
            },
            Msg::user_text("b".repeat(80_000)),
            Msg {
                role: Role::Assistant,
                blocks: vec![Block::Text("new answer".into())],
            },
        ]
    }

    fn temp_agent(name: &str) -> (Agent, PathBuf) {
        static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let root = home
            .join("Scratch/rhand/tmp/agent-tests")
            .join(format!("{}-{n}-{name}", std::process::id()));
        let session_dir = root.join("session");
        let work = root.join("work");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&session_dir).unwrap();
        std::fs::create_dir_all(&work).unwrap();
        let mut a = agent();
        a.session = Session {
            dir: session_dir.clone(),
        };
        a.meta = Meta::fresh("test".into(), &work, &a.cfg.model);
        a.cwd = work;
        (a, root)
    }

    fn result(n: u32, content: &str) -> Block {
        Block::ToolResult {
            id: format!("tu_{n}"),
            n,
            content: content.into(),
            is_error: false,
        }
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
            blocks: vec![
                Block::Thinking(serde_json::json!({"type": "thinking"})),
                Block::Text("ok".into()),
            ],
        });
        a.history.push(Msg {
            role: Role::User,
            blocks: vec![result(1, "one"), result(2, "two")],
        });
        a.history.push(Msg {
            role: Role::User,
            blocks: vec![result(3, "three")],
        });

        let report = a.forget(&[1, 3], None);
        assert!(report.contains("#1") && report.contains("#3"), "{report}");
        assert_eq!(content_of(&a, 1).as_deref(), Some("[#1 forgotten]"));
        assert_eq!(content_of(&a, 2).as_deref(), Some("two"));
        assert_eq!(content_of(&a, 3).as_deref(), Some("[#3 forgotten]"));
        // Every thinking block is gone after a prune.
        assert!(
            a.history
                .iter()
                .all(|m| m.blocks.iter().all(|b| !matches!(b, Block::Thinking(_)))),
            "thinking blocks must be dropped"
        );
    }

    #[test]
    fn note_goes_into_the_first_forgotten_result() {
        let mut a = agent();
        a.history.push(Msg {
            role: Role::User,
            blocks: vec![result(1, "one"), result(2, "two")],
        });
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
        a.history.push(Msg {
            role: Role::User,
            blocks: vec![result(1, "one")],
        });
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
            [
                Block::ToolResult {
                    id,
                    content,
                    is_error,
                    ..
                },
            ] => {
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
        a.history.push(Msg {
            role: Role::Assistant,
            blocks: vec![Block::Text("hi".into())],
        });
        a.interrupt_turn();
        assert_eq!(a.history.len(), 1);

        let mut empty = agent();
        empty.interrupt_turn();
        assert!(empty.history.is_empty());

        let mut results = agent();
        results.history.push(Msg {
            role: Role::User,
            blocks: vec![result(1, "one")],
        });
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
        a.history.push(Msg {
            role: Role::User,
            blocks: vec![result(1, "one")],
        });
        let report = a.forget(&[], Some("remember: build passes"));
        assert_eq!(report, "note: remember: build passes");
        assert_eq!(content_of(&a, 1).as_deref(), Some("one"));
    }

    #[test]
    fn reports_unknown_ids() {
        let mut a = agent();
        a.history.push(Msg {
            role: Role::User,
            blocks: vec![result(1, "one")],
        });
        let report = a.forget(&[1, 7], None);
        assert!(report.contains("forgot #1"));
        assert!(report.contains("unknown: #7"));
    }

    #[test]
    fn estimates_context_from_last_measurement() {
        let mut a = agent();
        a.history.push(Msg::user_text("first"));
        a.last_context = 1000;
        a.measured_at = 1;
        assert_eq!(a.context_tokens(), 1000);
        a.history.push(Msg::user_text("x".repeat(400)));
        assert_eq!(a.context_tokens(), 1000 + est_msg_tokens(&a.history[1]));
    }

    #[test]
    fn detects_thinking_errors() {
        let thinking = anyhow::anyhow!(
            "Anthropic returned 400 Bad Request: invalid `signature` in `thinking` block"
        );
        assert!(is_thinking_error(&thinking));
        assert!(!is_thinking_error(&anyhow::anyhow!(
            "Anthropic returned 500: oops"
        )));
    }

    #[test]
    fn context_falls_back_to_an_estimate_without_usage() {
        let mut a = agent();
        a.history.push(Msg::user_text("x".repeat(400)));
        a.last_context = 0;
        assert!(a.context_tokens() >= 100);
    }

    #[test]
    fn discards_a_session_nothing_happened_in() {
        let base = std::env::temp_dir().join(format!("rh-discard-{}", std::process::id()));
        let dir = base.join("empty");
        std::fs::create_dir_all(&dir).unwrap();
        let mut a = agent();
        a.session.dir = dir.clone();
        a.discard_if_empty();
        assert!(!dir.exists());

        let dir = base.join("used");
        std::fs::create_dir_all(&dir).unwrap();
        a.session.dir = dir.clone();
        a.history.push(Msg::user_text("a task"));
        a.discard_if_empty();
        assert!(dir.exists(), "a session with history stays");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn rewinds_to_before_a_message() {
        let base = std::env::temp_dir().join(format!("rh-rewind-{}", std::process::id()));
        let dir = base.join("session");
        std::fs::create_dir_all(&dir).unwrap();
        let mut a = agent();
        a.session.dir = dir;
        a.history = vec![
            Msg::user_text("first"),
            Msg {
                role: Role::Assistant,
                blocks: vec![Block::Text("one".into())],
            },
            Msg::user_text("second"),
            Msg {
                role: Role::Assistant,
                blocks: vec![Block::Text("two".into())],
            },
            Msg::user_text("[meter] context 1/2"),
        ];
        let turns = a.checkpoints();
        assert_eq!(turns, [(0, "first".to_string()), (2, "second".to_string())]);
        let text = a.rewind_to(2).unwrap();
        assert_eq!(text, "second");
        assert_eq!(a.history.len(), 2);
        assert_eq!(a.turns_done, 1);
        assert_eq!(a.task, "first");
        assert!(a.rewind_to(9).is_err());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn opening_a_session_loads_its_history_folder_and_counters() {
        let base = std::env::temp_dir().join(format!("rh-open-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let folder = base.join("elsewhere");
        std::fs::create_dir_all(&folder).unwrap();
        let (session, mut meta) = Session::create_in(&base, &folder, "test-model").unwrap();
        meta.title = "earlier".into();
        meta.turns = 4;
        meta.context = 777;
        session::save_meta(&session.dir, &meta).unwrap();
        let history = vec![
            Msg::user_text("the first task"),
            Msg {
                role: Role::Assistant,
                blocks: vec![Block::ToolUse {
                    id: "tu_1".into(),
                    name: "bash".into(),
                    input: serde_json::json!({"command": "ls"}),
                }],
            },
            Msg {
                role: Role::User,
                blocks: vec![Block::ToolResult {
                    id: "tu_1".into(),
                    n: 7,
                    content: "#7 exit=0 0.1s".into(),
                    is_error: false,
                }],
            },
            Msg::user_text("[meter] context 1/2"),
        ];
        session::save_transcript(&session.dir, &history).unwrap();

        let mut a = agent();
        a.open_session(&session.dir).unwrap();
        let snapshot = a.snapshot();
        assert_eq!(snapshot.history.len(), 4);
        assert_eq!(snapshot.meta.title, "earlier");
        assert_eq!(a.turns_done, 4);
        assert_eq!(a.last_context, 777);
        assert_eq!(a.task, "the first task");
        assert_eq!(a.calls, 7);
        assert_eq!(snapshot.cwd, folder);
        assert_eq!(snapshot.dir, session.dir);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn parses_forget_and_note_input() {
        let parsed: BashInput = serde_json::from_value(
            serde_json::json!({"forget": [1, 2], "note": "n", "command": ""}),
        )
        .unwrap();
        assert_eq!(parsed.forget, vec![1, 2]);
        assert_eq!(parsed.note.as_deref(), Some("n"));
        assert!(parsed.command.is_empty());

        let parsed: BashInput =
            serde_json::from_value(serde_json::json!({"command": "ls"})).unwrap();
        assert!(parsed.forget.is_empty());
        assert!(parsed.note.is_none());
    }
    #[test]
    fn snapshot_labels_are_the_first_line_cut_to_80() {
        assert_eq!(snapshot_label("  fix it\nmore"), "fix it");
        let long = "x".repeat(100);
        let label = snapshot_label(&long);
        assert_eq!(label.chars().count(), 80);
        assert!(label.ends_with('…'));
    }

    #[test]
    fn stripping_thinking_keeps_the_rest_of_the_transcript() {
        let history = vec![
            Msg::user_text("do it"),
            Msg {
                role: Role::Assistant,
                blocks: vec![
                    Block::Thinking(serde_json::json!({"type": "thinking", "thinking": "hm"})),
                    Block::Text("done".into()),
                ],
            },
            Msg {
                role: Role::Assistant,
                blocks: vec![Block::Thinking(
                    serde_json::json!({"type": "thinking", "thinking": "only"}),
                )],
            },
        ];
        let (cleaned, dropped) = strip_thinking(history);
        assert_eq!(dropped, 2);
        assert_eq!(cleaned.len(), 2);
        assert!(
            cleaned
                .iter()
                .all(|m| !m.blocks.iter().any(|b| matches!(b, Block::Thinking(_))))
        );
    }

    #[test]
    fn anthropic_models_keep_the_current_one() {
        let models = anthropic_models("claude-opus-5-5");
        assert_eq!(models[0], "claude-opus-5-5");
        let custom = anthropic_models("my-model");
        assert_eq!(custom[0], "my-model");
        assert!(custom.iter().any(|m| m == "claude-opus-5-5"));
    }

    #[test]
    fn effort_text_lists_levels_readably() {
        assert_eq!(
            efforts_text(&["low", "medium", "high"]),
            "low, medium or high"
        );
        assert_eq!(efforts_text(&["high"]), "high");
    }

    #[tokio::test]
    async fn anthropic_model_list_works_without_the_network() {
        let a = agent();
        let models = a.list_models().await.unwrap();
        assert!(models.iter().any(|m| m == "claude-opus-5-5"), "{models:?}");
    }

    #[test]
    fn model_and_effort_changes_update_the_agent_and_its_session() {
        let (mut a, root) = temp_agent("model-effort");
        a.set_model("claude-sonnet-5-5").unwrap();
        assert_eq!(a.cfg.model, "claude-sonnet-5-5");
        assert_eq!(a.meta.model, "claude-sonnet-5-5");
        assert_eq!(
            session::load_meta(&a.session.dir).unwrap().model,
            "claude-sonnet-5-5"
        );
        assert!(a.set_model("  ").is_err());

        a.set_effort(Some("low")).unwrap();
        assert_eq!(a.cfg.effort.as_deref(), Some("low"));
        assert!(a.set_effort(Some("huge")).is_err());
        a.set_effort(None).unwrap();
        assert!(a.cfg.effort.is_none());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn edited_transcript_is_applied_without_thinking_blocks() {
        let (mut a, root) = temp_agent("transcript");
        a.history = vec![Msg::user_text("old")];
        a.save_now();
        let edited = vec![
            Msg::user_text("new"),
            Msg {
                role: Role::Assistant,
                blocks: vec![
                    Block::Thinking(serde_json::json!({"type": "thinking", "thinking": "hm"})),
                    Block::Text("kept".into()),
                ],
            },
        ];
        let (before, after, dropped) = a.apply_transcript(edited);
        assert_eq!((before, after, dropped), (1, 2, 1));
        assert_eq!(a.history.len(), 2);
        assert!(
            a.history
                .iter()
                .all(|m| m.blocks.iter().all(|b| !matches!(b, Block::Thinking(_))))
        );
        assert!(
            a.notes
                .iter()
                .any(|note| note.contains("edited transcript.json"))
        );
        let saved = session::load_transcript(&a.session.dir).unwrap();
        assert_eq!(saved.len(), 2);
        assert!(
            saved
                .iter()
                .all(|m| m.blocks.iter().all(|b| !matches!(b, Block::Thinking(_))))
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn compaction_replaces_old_history_and_archives_it() {
        let (mut a, root) = temp_agent("compact-ok");
        a.cfg.autocompact = Some(1);
        a.history = compaction_history();
        let original = a.history.clone();
        a.provider = Box::new(StubProvider::text("short summary"));

        assert!(a.compact_context(false).await.unwrap());
        assert_eq!(a.history.len(), 3);
        assert!(compaction::is_summary_message(&compaction::text(
            &a.history[0]
        )));
        assert!(compaction::text(&a.history[0]).contains("short summary"));
        assert_eq!(compaction::text(&a.history[1]), "b".repeat(80_000));
        assert_eq!(a.total.input, 10);
        assert_eq!(a.total.output, 20);

        let archive = a.session.dir.join("compaction-0001.json");
        assert!(archive.is_file());
        let archived: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&archive).unwrap()).unwrap();
        assert_eq!(archived["items"].as_array().unwrap().len(), original.len());
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn compaction_keeps_history_when_summary_does_not_reduce_it() {
        let (mut a, root) = temp_agent("compact-too-big");
        a.cfg.autocompact = Some(1);
        a.history = compaction_history();
        let original_len = a.history.len();
        a.provider = Box::new(StubProvider::text(&"s".repeat(300_000)));

        assert!(!a.compact_context(false).await.unwrap());
        assert_eq!(a.history.len(), original_len);
        assert!(!compaction::is_summary_message(&compaction::text(
            &a.history[0]
        )));
        assert!(!a.session.dir.join("compaction-0001.json").exists());
        assert_eq!(a.total.output, 20);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn final_reply_is_followed_by_the_meter() {
        let (mut a, root) = temp_agent("final-meter");
        a.provider = Box::new(StubProvider::text("done"));
        assert_eq!(a.run("task".into()).await.unwrap(), "done");
        let last = a.history.last().unwrap();
        assert_eq!(last.role, Role::User);
        assert!(compaction::text(last).starts_with("[harness] turn 1 |"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn compaction_rejects_summaries_with_tool_calls() {
        let (mut a, root) = temp_agent("compact-tools");
        a.cfg.autocompact = Some(1);
        a.history = compaction_history();
        a.provider = Box::new(StubProvider {
            blocks: vec![
                Block::Text("summary".into()),
                Block::ToolUse {
                    id: "c1".into(),
                    name: "bash".into(),
                    input: serde_json::json!({"command": "ls"}),
                },
            ],
            stop_reason: Some("tool_use".into()),
            usage: Usage::default(),
        });

        assert!(!a.compact_context(false).await.unwrap());
        assert_eq!(a.history.len(), 4);
        assert!(!compaction::is_summary_message(&compaction::text(
            &a.history[0]
        )));
        let _ = std::fs::remove_dir_all(root);
    }
}
