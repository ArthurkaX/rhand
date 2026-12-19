//! The headless agent loop: model ↔ one bash tool.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::bash::{self, Detached};
use crate::compaction::{self, Prepared, Settings};
use crate::config::{self, Autocompact, Config, EFFORTS, ProviderKind};
use crate::events::{Event, Meter, Sink, ToolResult};
use crate::history::{Block, Msg, Role, est_msg_tokens, est_tokens};
use crate::llm::provider::{self, Progress, Provider, Reply, RequestOptions, ToolChoice, Usage};
use crate::llm::providers;
use crate::prefetch;
use crate::session::{self, Meta, Session};
use crate::snapshots::Snapshots;
use crate::telemetry::{self, DeltaKind, StreamMetrics};
use crate::text;
use crate::watch;

#[derive(Deserialize)]
struct BashInput {
    #[serde(default)]
    command: String,
    /// Legacy sessions used `timeout`; parsed and ignored.
    #[allow(dead_code)]
    timeout: Option<u64>,
    description: Option<String>,
    /// Wait on an already running background job instead of starting a command.
    job: Option<u32>,
    /// Start the command as a job and return at once with its id and log.
    #[serde(default)]
    background: bool,
    /// With `background`: new output lines become harness events.
    #[serde(default)]
    wake_on_output: bool,
    detach: Option<bool>,
    /// Call ids whose results should be forgotten (legacy sessions).
    #[serde(default)]
    forget: Vec<u32>,
    /// Replaces the first forgotten result (legacy sessions).
    note: Option<String>,
}

#[derive(Clone, Copy, Debug)]
struct JobFinish {
    exit: Option<i32>,
    elapsed: Duration,
}

struct ToolOutput {
    text: String,
    tail: String,
    exit: Option<i32>,
    cancelled: bool,
    elapsed: Duration,
    job: Option<u32>,
    /// Full-output file when `text` was already bounded while the command ran.
    full_path: Option<PathBuf>,
}

/// One user message as the interface sends it: what the feed shows and the
/// blocks the model receives (text plus any pasted images).
#[derive(Clone, Debug, PartialEq)]
pub struct UserMessage {
    pub label: String,
    pub blocks: Vec<Block>,
}

impl UserMessage {
    pub fn text(text: impl Into<String>) -> Self {
        let label = text.into();
        Self {
            blocks: vec![Block::Text(label.clone())],
            label,
        }
    }
}

impl From<String> for UserMessage {
    fn from(text: String) -> Self {
        Self::text(text)
    }
}

impl From<&str> for UserMessage {
    fn from(text: &str) -> Self {
        Self::text(text)
    }
}

/// A turn started by harness events, optionally together with a user message.
#[derive(Clone, Debug)]
pub struct HarnessTurn {
    pub notes: String,
    pub user: Option<UserMessage>,
}

enum JobKind {
    Legacy(Detached),
    Pty(bash::PtyRun),
}

struct Job {
    id: u32,
    kind: JobKind,
    log: PathBuf,
    started: Instant,
    /// Output bytes already returned to the model (for `job=N` waits).
    offset: usize,
    finished: Option<JobFinish>,
    /// Completion already reported to the model, either by a wait result or
    /// by a `[harness] job ...` note.
    model_reported: bool,
    /// Completion already emitted as a user-facing Notice.
    ui_noticed: bool,
    /// Started with `background: true`; its output is monitored for events.
    background: bool,
    /// New output of this job becomes harness events.
    wake_on_output: bool,
    /// Raw output offset already fed to the background watcher.
    watched: usize,
    /// Quiet batching of new output for `wake_on_output`.
    batch: OutputBatch,
    /// Rule-based watchdog for a background job (`input`/`failure` only).
    watch: Option<watch::Watch>,
}

/// Batches new output after one second of silence; the caller advances the
/// delivery offset when the batch is emitted.
struct OutputBatch {
    /// Latest raw end offset observed from the PTY.
    end: usize,
    /// When `end` last grew.
    last_output: Option<Instant>,
}

const OUTPUT_BATCH_QUIET: Duration = Duration::from_secs(1);
const OUTPUT_BATCH_LIMIT: usize = 2048;

impl OutputBatch {
    fn new(offset: usize) -> Self {
        Self {
            end: offset,
            last_output: None,
        }
    }

    fn observe(&mut self, end: usize, now: Instant) {
        if end > self.end {
            self.end = end;
            self.last_output = Some(now);
        }
    }

    fn ready(&self, offset: usize, now: Instant) -> bool {
        self.end > offset
            && self
                .last_output
                .is_some_and(|at| now.saturating_duration_since(at) >= OUTPUT_BATCH_QUIET)
    }
}

impl Job {
    fn poll_finish(&mut self) -> Option<JobFinish> {
        if self.finished.is_some() {
            return self.finished;
        }
        let finish = match &mut self.kind {
            JobKind::Legacy(det) => det.try_finish().map(|code| JobFinish {
                exit: Some(code),
                elapsed: self.started.elapsed(),
            }),
            JobKind::Pty(pty) => pty.finish_info().map(|info| JobFinish {
                exit: info.exit_code,
                elapsed: info.elapsed,
            }),
        };
        if finish.is_some() {
            self.finished = finish;
        }
        finish
    }

    fn kill(&self) {
        match &self.kind {
            JobKind::Legacy(det) => bash::kill_group(det.pid),
            JobKind::Pty(pty) => pty.kill(),
        }
    }
}

pub struct Agent {
    cfg: Config,
    /// How `cfg` was made, so `/resume` into another folder re-reads its layers.
    source: Option<config::Source>,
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
    /// Finished-job notes waiting for the next bash result.
    job_notices: Vec<String>,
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
    /// sha256 of the raw `transcript.json` bytes we last wrote or observed.
    transcript_sha: String,
    /// Length of the history at that write; later items form the current turn's tail.
    saved_len: usize,
    /// Whether an edited transcript has not yet been accepted by the API.
    edited_pending: bool,
    /// Last sequence number written to `telemetry.jsonl`.
    telemetry_seq: u32,
    #[cfg(test)]
    test_events_after_turn: u32,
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
        let tool_description = provider::tool_description(
            &provider::current_user(),
            &cwd,
            cfg.check_interval,
            cfg.watch,
            cfg.react,
            cfg.stall,
            cfg.watch_max,
        );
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
        let transcript_sha = if !meta.transcript_sha.is_empty() {
            meta.transcript_sha.clone()
        } else {
            std::fs::read(session.transcript_path())
                .ok()
                .map(|bytes| session::sha256_hex(&bytes))
                .unwrap_or_default()
        };
        let saved_len = history.len();
        let edited_pending = meta.transcript_edit_pending;
        let telemetry_seq = telemetry::count(&session.dir);
        let mut agent = Self {
            cfg,
            source: None,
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
            job_notices: Vec::new(),
            last_context,
            measured_at,
            total,
            started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
            sink: Arc::new(Mutex::new(sink)),
            notes: Vec::new(),
            snap_warned: false,
            transcript_sha,
            saved_len,
            edited_pending,
            telemetry_seq,
            #[cfg(test)]
            test_events_after_turn: 0,
        };
        // Resuming marks the session as the newest and records the model in use.
        agent.persist();
        Ok(agent)
    }

    pub async fn run(&mut self, task: String) -> Result<String> {
        let blocks = vec![Block::Text(task.clone())];
        self.run_input(task.clone(), blocks, true, Some(task)).await
    }

    /// Runs a user turn whose blocks may include pasted images.
    pub async fn run_user(&mut self, message: UserMessage) -> Result<String> {
        let task = user_task_text(&message.blocks);
        self.run_input(message.label, message.blocks, true, Some(task))
            .await
    }

    /// Runs a new turn with harness notes (and an optional queued user message).
    pub async fn run_harness(&mut self, turn: HarnessTurn) -> Result<String> {
        let task = turn.user.as_ref().map(|user| user_task_text(&user.blocks));
        let label = turn
            .user
            .as_ref()
            .map(|user| user.label.clone())
            .unwrap_or_else(|| turn.notes.clone());
        let mut blocks = Vec::new();
        if !turn.notes.is_empty() {
            blocks.push(Block::Text(turn.notes));
        }
        if let Some(user) = turn.user {
            blocks.extend(user.blocks);
        }
        if blocks.is_empty() {
            blocks.push(Block::Text(String::new()));
        }
        let answer = self.run_input(label, blocks, false, task).await;
        #[cfg(test)]
        if answer.is_ok() && self.test_events_after_turn > 0 {
            self.test_events_after_turn -= 1;
            self.job_notices
                .push("[harness] test background event".into());
        }
        answer
    }

    async fn run_input(
        &mut self,
        label: String,
        mut blocks: Vec<Block>,
        add_prefetch: bool,
        new_task: Option<String>,
    ) -> Result<String> {
        self.load_transcript_if_edited("between turns");
        self.checkpoint_turn(&label);
        self.task = label.clone();
        if self.meta.title.is_empty() {
            self.meta.title = session::title_from(&label);
        }
        let first_message = self.history.is_empty();
        if !self.notes.is_empty() {
            self.flush_notes();
        }
        let on_task_compact = new_task.filter(|_| {
            self.previous_work_finished()
                && self
                    .on_task_compact_limit()
                    .is_some_and(|limit| self.context_tokens() as f64 > limit)
        });
        if first_message {
            blocks.insert(0, Block::Text(session::context_block(&self.cwd)));
        }
        if add_prefetch
            && self.cfg.prefetch
            && let Some(block) = prefetch::project_block(&self.cwd, &label, first_message).await
        {
            let at = if first_message { 1 } else { 0 };
            blocks.insert(at, Block::Text(block));
        }
        self.history.push(Msg {
            role: Role::User,
            blocks,
        });
        self.meta.unfinished_turn = true;
        self.persist();

        let mut on_task_compact = on_task_compact;
        let mut overflow_compacted = false;
        let mut accumulated = String::new();
        for _ in 1..=self.cfg.max_turns {
            if !overflow_compacted {
                self.prepare_request();
                if let Some(task) = on_task_compact.take() {
                    self.compact_context_with_task(true, Some(&task)).await?;
                }
                self.compact_context(false).await?;
            }

            let mut retried_thinking = false;
            let (reply, metrics) = loop {
                self.prepare_request();
                let (result, metrics) = self
                    .complete(RequestOptions::normal(ToolChoice::Auto))
                    .await;
                match result {
                    Ok(r) => {
                        self.edited_pending = false;
                        break (r, metrics);
                    }
                    Err(e) => {
                        self.record_telemetry(
                            "step",
                            self.turns_done + 1,
                            &metrics,
                            Usage::default(),
                            false,
                            None,
                            0,
                            Some(short_error(&e)),
                        );
                        if self.edited_pending
                            && provider::rejects_transcript_edit(&e)
                            && self.restore_last_good(&e)
                        {
                            continue;
                        }
                        if !retried_thinking && is_thinking_error(&e) {
                            self.emit(Event::Notice(
                                "thinking signature rejected: dropping all thinking blocks and retrying"
                                    .into(),
                            ));
                            self.drop_thinking();
                            retried_thinking = true;
                            self.persist();
                            continue;
                        }
                        if provider::image_rejection(&e) {
                            return Err(e.context(
                                "the model or endpoint rejected an image; edit transcript.json with /context or rewind to a message without images (nothing was removed automatically)",
                            ));
                        }
                        if compaction::overflow(&e) {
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
                        return Err(e);
                    }
                }
            };
            overflow_compacted = false;

            if reply.stop_reason.as_deref() == Some("refusal") {
                self.record_telemetry(
                    "step",
                    self.turns_done + 1,
                    &metrics,
                    reply.usage,
                    true,
                    None,
                    0,
                    Some("model refused".into()),
                );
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
            let tool_calls = tool_uses.len() as u32;

            let reply_context = reply.usage.context();
            self.history.push(Msg {
                role: Role::Assistant,
                blocks: reply.blocks.clone(),
            });
            self.last_context = reply_context;
            self.measured_at = self.history.len();

            let meter = Meter {
                context: reply_context,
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
                self.load_transcript_if_edited("mid-turn");
                self.flush_notes();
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
                accumulated.push_str(&reply.text());
                if !truncated && !accumulated.trim().is_empty() {
                    self.meta.unfinished_turn = false;
                }
                self.persist();
                self.record_telemetry(
                    "step",
                    self.turns_done,
                    &metrics,
                    reply.usage,
                    true,
                    None,
                    0,
                    None,
                );
                if truncated {
                    continue;
                }
                self.emit(Event::Meter(meter));
                let text = accumulated;
                if text.trim().is_empty() {
                    bail!("model returned an empty reply without calling bash");
                }
                return Ok(text);
            }

            accumulated.clear();
            let tools_started = Instant::now();
            let mut results = Vec::new();
            for (id, input) in tool_uses {
                results.push(self.run_tool(&id, input).await);
            }
            let bash_ms = Some(tools_started.elapsed().as_millis() as u64);
            if truncated {
                results.push(Block::Text(
                    "Your last reply was cut off by max_tokens; part of it may be missing. Continue the task."
                        .into(),
                ));
            }
            // Keep the tool results in the current turn's tail before adopting an edit
            // made through bash, then append the meter line after the edit.
            self.history.push(Msg {
                role: Role::User,
                blocks: results,
            });
            self.load_transcript_if_edited("mid-turn");
            self.flush_notes();
            if let Some(last) = self.history.last_mut()
                && last.role == Role::User
            {
                last.blocks.push(Block::Text(meter_line));
            } else {
                self.history.push(Msg::user_text(meter_line));
            }
            self.persist();
            self.record_telemetry(
                "step",
                self.turns_done,
                &metrics,
                reply.usage,
                true,
                bash_ms,
                tool_calls,
                None,
            );
            self.emit(Event::Meter(meter));
        }

        bail!("no final answer after {} turns", self.cfg.max_turns)
    }

    /// Adopts an edited transcript, moves queued notes into the history, and
    /// writes exactly the history the next request will send.
    fn prepare_request(&mut self) {
        self.load_transcript_if_edited("before the call");
        self.flush_notes();
        self.persist();
    }

    /// One provider request, streaming the reply's text to the sink.
    async fn complete(&mut self, options: RequestOptions) -> (Result<Reply>, StreamMetrics) {
        let mut printed = false;
        let sink = Arc::clone(&self.sink);
        let tool_description = provider::tool_description(
            &provider::current_user(),
            &self.cwd,
            self.cfg.check_interval,
            self.cfg.watch,
            self.cfg.react,
            self.cfg.stall,
            self.cfg.watch_max,
        );
        let provider: &dyn Provider = &*self.provider;
        let started = Instant::now();
        let mut recorder = telemetry::Recorder::new(started);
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
                            if !text.is_empty() {
                                recorder.observe(DeltaKind::Output, Instant::now());
                            }
                            printed = true;
                            sink.emit(Event::Text(text.to_string()));
                        }
                        Progress::Reasoning(piece) => {
                            if !piece.is_empty() {
                                recorder.observe(DeltaKind::Reasoning, Instant::now());
                            }
                        }
                        Progress::ToolCall => {
                            recorder.observe(DeltaKind::Output, Instant::now());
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
        let metrics = recorder.finish(Instant::now());
        (result, metrics)
    }

    /// Appends one telemetry record; a failure is reported as a notice only.
    #[allow(clippy::too_many_arguments)]
    fn record_telemetry(
        &mut self,
        kind: &str,
        turn: u32,
        metrics: &StreamMetrics,
        usage: Usage,
        ok: bool,
        bash_ms: Option<u64>,
        tool_calls: u32,
        error: Option<String>,
    ) {
        self.telemetry_seq += 1;
        let step = telemetry::Step {
            seq: self.telemetry_seq,
            turn,
            kind: kind.to_string(),
            time: session::now(),
            total_ms: metrics.request_ms + bash_ms.unwrap_or(0),
            request_ms: metrics.request_ms,
            first_delta_ms: metrics.first_delta_ms,
            reasoning_ms: metrics.reasoning_ms,
            generation_ms: metrics.generation_ms,
            bash_ms,
            cache_share: telemetry::cache_share(&usage),
            usage,
            tool_calls,
            ok,
            prefetch: self.cfg.prefetch,
            error,
        };
        if let Err(e) = telemetry::append(&self.session.dir, &step) {
            self.emit(Event::Notice(format!("telemetry not saved: {e:#}")));
        }
    }

    async fn run_tool(&mut self, id: &str, input: Value) -> Block {
        let parsed: BashInput = match serde_json::from_value(input) {
            Ok(p) => p,
            Err(e) => return self.failed(id, self.calls + 1, format!("invalid bash input: {e}")),
        };
        let forget = parsed.forget.clone();
        let note = parsed.note.clone();
        let has_command = !parsed.command.trim().is_empty();
        let has_job = parsed.job.is_some();
        let prune_only = !has_command && !has_job && (!forget.is_empty() || note.is_some());
        if !has_command && !has_job && !prune_only {
            return self.failed(id, self.calls + 1, "give either command or job".into());
        }
        if parsed.job == Some(0) {
            return self.failed(id, self.calls + 1, "job must be positive".into());
        }
        self.calls += 1;
        let n = self.calls;
        let pruning = !forget.is_empty() || note.is_some();

        if prune_only {
            self.detect_job_finishes(None);
            let report = self.forget(&forget, note.as_deref());
            let mut content = format!("#{n} {report}");
            self.prepend_job_notices(&mut content);
            self.emit(Event::Prune {
                n,
                report: report.clone(),
            });
            return Block::ToolResult {
                id: id.to_string(),
                n,
                content,
                is_error: false,
            };
        }

        let job_id = parsed.job;
        let (mut block, mut result) = if let Some(job_id) = job_id {
            // A wait for this very job is the report of its completion, not an
            // unexpected finish; other finishing jobs still get harness notes.
            self.detect_job_finishes(Some(job_id));
            let out = self.wait_job(id, n, job_id, parsed).await;
            self.detect_job_finishes(None);
            out
        } else {
            self.detect_job_finishes(None);
            let out = self.run_command(id, n, parsed).await;
            self.detect_job_finishes(None);
            out
        };
        if pruning && let Block::ToolResult { content, .. } = &mut block {
            let report = self.forget(&forget, note.as_deref());
            content.push_str(&format!("\n{report}"));
            if let Some(tool) = &mut result {
                tool.forget = Some(report);
            }
        }
        if let Some(job_id) = job_id {
            let prefix = format!("[harness] job {job_id} ");
            self.job_notices.retain(|note| !note.starts_with(&prefix));
        }
        if let Block::ToolResult { content, .. } = &mut block {
            self.prepend_job_notices(content);
        }
        let running_blocks = if job_id.is_none() {
            let exclude = result.as_ref().and_then(|tool| tool.job);
            self.running_job_blocks(exclude)
        } else {
            None
        };
        if let Some(blocks) = running_blocks
            && let Block::ToolResult { content, .. } = &mut block
        {
            if !content.is_empty() {
                content.push('\n');
            }
            content.push_str(&blocks);
        }
        if let Some(job_id) = job_id
            && has_command
            && let Block::ToolResult { content, .. } = &mut block
        {
            content.insert_str(
                0,
                &format!("[command ignored: job={job_id} given; waited for job {job_id}]\n"),
            );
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
            job: None,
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
        if parsed.background {
            return self.run_background(id, n, parsed).await;
        }
        if parsed.detach.unwrap_or(false) {
            self.emit(Event::ToolStart {
                n,
                command: parsed.command.clone(),
                description: parsed.description.clone(),
                detach: true,
            });
            let job_id = self.next_job_id();
            let log = self.session.job_log(job_id);
            let command = parsed.command.clone();
            let cwd = self.cwd.clone();
            let started = Instant::now();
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
            let log = det.log.clone();
            self.jobs.push(Job {
                id: job_id,
                kind: JobKind::Legacy(det),
                log,
                started,
                offset: 0,
                finished: None,
                model_reported: true,
                ui_noticed: false,
                background: false,
                wake_on_output: false,
                watched: 0,
                batch: OutputBatch::new(0),
                watch: None,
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
        let check_interval = Duration::from_secs(self.cfg.check_interval);
        let command = parsed.command.clone();
        let cwd = self.cwd.clone();
        // One flag per agent: a new command starts un-cancelled and an
        // interrupt can only stop the command currently waited on.
        self.cancel.store(false, Ordering::SeqCst);
        let cancel = self.cancel.clone();
        let start_command = command.clone();
        let pty =
            match tokio::task::spawn_blocking(move || bash::PtyRun::start(&start_command, &cwd))
                .await
            {
                Ok(Ok(pty)) => pty,
                Ok(Err(e)) => {
                    return (self.failed(id, n, format!("failed to run: {e:#}")), None);
                }
                Err(e) => {
                    return (self.failed(id, n, format!("failed to run: {e}")), None);
                }
            };
        let mut buffer = watch::OutputBuffer::new(self.cfg.output_limit);
        let mut tracker = self.cfg.watch.then(|| {
            watch::Watch::new(
                Duration::from_secs(self.cfg.react),
                Duration::from_secs(self.cfg.stall),
                Duration::from_secs(self.cfg.watch_max),
                Instant::now(),
            )
        });
        let mut from = 0usize;
        let mut job: Option<u32> = None;
        let mut first = true;
        loop {
            let now = Instant::now();
            let until = if self.cfg.watch {
                let mut until = now + Duration::from_secs(1);
                if let Some(tracker) = &tracker {
                    until = until.min(tracker.deadline());
                }
                if job.is_none() {
                    until = until.min(pty.started + check_interval);
                }
                until
            } else if first {
                pty.started + check_interval
            } else {
                now + check_interval
            };
            let live = Arc::clone(&self.sink);
            let wait_pty = pty.clone();
            let wait_cancel = Arc::clone(&cancel);
            let outcome = match tokio::task::spawn_blocking(move || {
                let cancelled = || wait_cancel.load(Ordering::SeqCst);
                let on_output = |text: &str| {
                    if let Ok(mut sink) = live.lock() {
                        sink.emit(Event::ToolOutput {
                            n,
                            output: text.to_string(),
                        });
                    }
                };
                wait_pty.wait(from, until, &cancelled, true, &on_output)
            })
            .await
            {
                Ok(o) => o,
                Err(e) => {
                    pty.kill();
                    return (self.failed(id, n, format!("failed to run: {e}")), None);
                }
            };
            let now = Instant::now();
            buffer.push(&outcome.output);
            if let Some(tracker) = &mut tracker {
                tracker.feed(&outcome.output, now);
            }
            from = outcome.end_offset;
            first = false;
            self.poll_at(now, job);

            if buffer.lost()
                && job.is_none()
                && let Err(e) = self.ensure_job(&pty, &mut job)
            {
                pty.kill();
                return (
                    self.failed(id, n, format!("failed to start the job log: {e:#}")),
                    None,
                );
            }

            if !outcome.running {
                if let Some(job_id) = job
                    && let Some(j) = self.jobs.iter_mut().find(|job| job.id == job_id)
                {
                    j.offset = from;
                    j.finished = Some(JobFinish {
                        exit: outcome.exit_code,
                        elapsed: outcome.elapsed,
                    });
                    j.model_reported = true;
                    j.ui_noticed = true;
                }
                let tail = if outcome.cancelled {
                    "[killed by the user]".to_string()
                } else {
                    let code = outcome
                        .exit_code
                        .map(|code| code.to_string())
                        .unwrap_or_else(|| "?".to_string());
                    format!("[exit {code}, {:.1}s]", outcome.elapsed.as_secs_f64())
                };
                let full_path = self.job_log_path(job, buffer.lost());
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail,
                        exit: outcome.exit_code,
                        cancelled: outcome.cancelled,
                        elapsed: outcome.elapsed,
                        job: None,
                        full_path,
                    },
                );
            }

            if outcome.cancelled {
                if let Some(job_id) = job
                    && let Some(j) = self.jobs.iter_mut().find(|job| job.id == job_id)
                {
                    j.offset = from;
                    j.finished = Some(JobFinish {
                        exit: outcome.exit_code,
                        elapsed: outcome.elapsed,
                    });
                    j.model_reported = true;
                    j.ui_noticed = true;
                }
                let full_path = self.job_log_path(job, buffer.lost());
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail: "[killed by the user]".to_string(),
                        exit: outcome.exit_code,
                        cancelled: true,
                        elapsed: outcome.elapsed,
                        job: None,
                        full_path,
                    },
                );
            }

            if !self.cfg.watch {
                let job_id = match self.ensure_job(&pty, &mut job) {
                    Ok(job_id) => job_id,
                    Err(e) => {
                        pty.kill();
                        return (
                            self.failed(id, n, format!("failed to start the job log: {e:#}")),
                            None,
                        );
                    }
                };
                if let Some(j) = self.jobs.iter_mut().find(|job| job.id == job_id) {
                    j.offset = from;
                }
                let full_path = self.job_log_path(job, buffer.lost());
                let tail = running_line(job_id, pty.pid, outcome.elapsed);
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail,
                        exit: None,
                        cancelled: false,
                        elapsed: outcome.elapsed,
                        job: Some(job_id),
                        full_path,
                    },
                );
            }

            if job.is_none()
                && now >= pty.started + check_interval
                && let Err(e) = self.ensure_job(&pty, &mut job)
            {
                pty.kill();
                return (
                    self.failed(id, n, format!("failed to start the job log: {e:#}")),
                    None,
                );
            }

            if let Some(tracker) = &tracker {
                let now = Instant::now();
                self.emit(Event::Watch {
                    n,
                    quiet: tracker.quiet(now),
                    armed: tracker.armed(now),
                });
            }
            let wake = tracker.as_ref().and_then(|tracker| tracker.check(now));
            if let Some(reason) = wake {
                let job_id = match self.ensure_job(&pty, &mut job) {
                    Ok(job_id) => job_id,
                    Err(e) => {
                        pty.kill();
                        return (
                            self.failed(id, n, format!("failed to start the job log: {e:#}")),
                            None,
                        );
                    }
                };
                if let Some(j) = self.jobs.iter_mut().find(|job| job.id == job_id) {
                    j.offset = from;
                }
                let full_path = self.job_log_path(job, buffer.lost());
                let tail = format!(
                    "{}\n[watch: {}]",
                    running_line(job_id, pty.pid, outcome.elapsed),
                    reason.reason()
                );
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail,
                        exit: None,
                        cancelled: false,
                        elapsed: outcome.elapsed,
                        job: Some(job_id),
                        full_path,
                    },
                );
            }
        }
    }

    async fn run_background(
        &mut self,
        id: &str,
        n: u32,
        parsed: BashInput,
    ) -> (Block, Option<ToolResult>) {
        self.emit(Event::ToolStart {
            n,
            command: parsed.command.clone(),
            description: parsed.description.clone(),
            detach: false,
        });
        let command = parsed.command.clone();
        let cwd = self.cwd.clone();
        let pty =
            match tokio::task::spawn_blocking(move || bash::PtyRun::start(&command, &cwd)).await {
                Ok(Ok(pty)) => pty,
                Ok(Err(e)) => return (self.failed(id, n, format!("failed to run: {e:#}")), None),
                Err(e) => return (self.failed(id, n, format!("failed to run: {e}")), None),
            };
        let job_id = self.next_job_id();
        let log = self.session.job_log(job_id);
        if let Err(e) = pty.enable_log(&log) {
            pty.kill();
            return (
                self.failed(id, n, format!("failed to start the job log: {e:#}")),
                None,
            );
        }
        let watch = self.cfg.watch.then(|| {
            watch::Watch::new(
                Duration::from_secs(self.cfg.react),
                Duration::from_secs(self.cfg.stall),
                Duration::from_secs(self.cfg.watch_max),
                Instant::now(),
            )
        });
        self.jobs.push(Job {
            id: job_id,
            kind: JobKind::Pty(pty.clone()),
            log: log.clone(),
            started: pty.started,
            offset: 0,
            finished: None,
            model_reported: false,
            ui_noticed: false,
            background: true,
            wake_on_output: parsed.wake_on_output,
            watched: 0,
            batch: OutputBatch::new(0),
            watch,
        });
        let content = format!(
            "[started job {job_id} pgid {}; log {}]",
            pty.pid,
            log.display()
        );
        let tool = ToolResult {
            n,
            head: content.clone(),
            exit: None,
            timed_out: false,
            cancelled: false,
            elapsed: Duration::ZERO,
            output: String::new(),
            full: None,
            error: None,
            forget: None,
            job: Some(job_id),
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

    fn ensure_job(&mut self, pty: &bash::PtyRun, job: &mut Option<u32>) -> Result<u32> {
        if let Some(id) = *job {
            return Ok(id);
        }
        let job_id = self.next_job_id();
        let log = self.session.job_log(job_id);
        pty.enable_log(&log)?;
        self.jobs.push(Job {
            id: job_id,
            kind: JobKind::Pty(pty.clone()),
            log,
            started: pty.started,
            offset: 0,
            finished: None,
            model_reported: false,
            ui_noticed: false,
            background: false,
            wake_on_output: false,
            watched: 0,
            batch: OutputBatch::new(0),
            watch: None,
        });
        *job = Some(job_id);
        Ok(job_id)
    }

    fn job_log_path(&self, job: Option<u32>, lost: bool) -> Option<PathBuf> {
        if !lost {
            return None;
        }
        let id = job?;
        self.jobs
            .iter()
            .find(|job| job.id == id)
            .map(|job| job.log.clone())
    }

    async fn wait_job(
        &mut self,
        id: &str,
        n: u32,
        job_id: u32,
        parsed: BashInput,
    ) -> (Block, Option<ToolResult>) {
        let Some(index) = self.jobs.iter().position(|job| job.id == job_id) else {
            return (self.failed(id, n, format!("job {job_id} not found")), None);
        };
        let (pty, original_from) = match &self.jobs[index].kind {
            JobKind::Pty(pty) => (pty.clone(), self.jobs[index].offset),
            JobKind::Legacy(_) => {
                return (
                    self.failed(
                        id,
                        n,
                        format!("job {job_id} is a detached job and cannot be waited on"),
                    ),
                    None,
                );
            }
        };
        self.emit(Event::ToolStart {
            n,
            command: format!("wait job {job_id}"),
            description: parsed.description.clone(),
            detach: false,
        });
        let check_interval = Duration::from_secs(self.cfg.check_interval);
        self.cancel.store(false, Ordering::SeqCst);
        let cancel = self.cancel.clone();
        let mut buffer = watch::OutputBuffer::new(self.cfg.output_limit);
        let mut tracker = self.cfg.watch.then(|| {
            watch::Watch::new(
                Duration::from_secs(self.cfg.react),
                Duration::from_secs(self.cfg.stall),
                Duration::from_secs(self.cfg.watch_max),
                Instant::now(),
            )
        });
        let mut from = original_from;
        loop {
            let now = Instant::now();
            let until = if self.cfg.watch {
                let mut until = now + Duration::from_secs(1);
                if let Some(tracker) = &tracker {
                    until = until.min(tracker.deadline());
                }
                until
            } else {
                now + check_interval
            };
            let live = Arc::clone(&self.sink);
            let wait_pty = pty.clone();
            let wait_cancel = Arc::clone(&cancel);
            let outcome = match tokio::task::spawn_blocking(move || {
                let cancelled = || wait_cancel.load(Ordering::SeqCst);
                let on_output = |text: &str| {
                    if let Ok(mut sink) = live.lock() {
                        sink.emit(Event::ToolOutput {
                            n,
                            output: text.to_string(),
                        });
                    }
                };
                wait_pty.wait(from, until, &cancelled, true, &on_output)
            })
            .await
            {
                Ok(o) => o,
                Err(e) => {
                    return (
                        self.failed(id, n, format!("failed to wait for job: {e}")),
                        None,
                    );
                }
            };
            let now = Instant::now();
            buffer.push(&outcome.output);
            if let Some(tracker) = &mut tracker {
                tracker.feed(&outcome.output, now);
            }
            let end = outcome.end_offset;
            let log = self.jobs[index].log.clone();
            self.poll_at(now, Some(job_id));

            if !outcome.running {
                let mut finish_notice = None;
                {
                    let job = &mut self.jobs[index];
                    job.offset = end;
                    job.watched = end;
                    job.batch = OutputBatch::new(end);
                    let finish = JobFinish {
                        exit: outcome.exit_code,
                        elapsed: outcome.elapsed,
                    };
                    job.finished = Some(finish);
                    job.model_reported = true;
                    if !job.ui_noticed {
                        job.ui_noticed = true;
                        finish_notice = Some(job_notice(job_id, &finish));
                    }
                }
                if let Some(text) = finish_notice {
                    self.emit(Event::Notice(text));
                }
                let tail = if outcome.cancelled {
                    "[killed by the user]".to_string()
                } else {
                    let code = outcome
                        .exit_code
                        .map(|code| code.to_string())
                        .unwrap_or_else(|| "?".to_string());
                    format!("[exit {code}, {:.1}s]", outcome.elapsed.as_secs_f64())
                };
                let full_path = buffer.lost().then_some(log);
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail,
                        exit: outcome.exit_code,
                        cancelled: outcome.cancelled,
                        elapsed: outcome.elapsed,
                        job: None,
                        full_path,
                    },
                );
            }

            if outcome.cancelled {
                {
                    let job = &mut self.jobs[index];
                    job.offset = end;
                    job.watched = end;
                    job.batch = OutputBatch::new(end);
                    job.finished = Some(JobFinish {
                        exit: outcome.exit_code,
                        elapsed: outcome.elapsed,
                    });
                    job.model_reported = true;
                    job.ui_noticed = true;
                }
                let full_path = buffer.lost().then_some(log);
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail: "[killed by the user]".to_string(),
                        exit: outcome.exit_code,
                        cancelled: true,
                        elapsed: outcome.elapsed,
                        job: None,
                        full_path,
                    },
                );
            }

            if !self.cfg.watch {
                self.reset_job_monitor(job_id, end, Instant::now());
                let full_path = buffer.lost().then_some(log);
                let tail = running_line(job_id, pty.pid, outcome.elapsed);
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail,
                        exit: None,
                        cancelled: false,
                        elapsed: outcome.elapsed,
                        job: Some(job_id),
                        full_path,
                    },
                );
            }

            if let Some(tracker) = &tracker {
                let now = Instant::now();
                self.emit(Event::Watch {
                    n,
                    quiet: tracker.quiet(now),
                    armed: tracker.armed(now),
                });
            }
            let wake = tracker.as_ref().and_then(|tracker| tracker.check(now));
            if let Some(reason) = wake {
                self.reset_job_monitor(job_id, end, Instant::now());
                let full_path = buffer.lost().then_some(log);
                let tail = format!(
                    "{}\n[watch: {}]",
                    running_line(job_id, pty.pid, outcome.elapsed),
                    reason.reason()
                );
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail,
                        exit: None,
                        cancelled: false,
                        elapsed: outcome.elapsed,
                        job: Some(job_id),
                        full_path,
                    },
                );
            }
            from = end;
        }
    }

    fn tool_result_from_output(
        &mut self,
        id: &str,
        n: u32,
        output: ToolOutput,
    ) -> (Block, Option<ToolResult>) {
        let ToolOutput {
            text: full_text,
            tail,
            exit,
            cancelled,
            elapsed,
            job,
            full_path,
        } = output;
        let limit = self.cfg.output_limit;
        let output_path = self.session.output_path(n);
        // A bounded accumulator points at the job log, which already holds the
        // complete output; a short-lived command still writes its full output.
        let reported_path = full_path.clone().unwrap_or_else(|| output_path.clone());
        let (shown, dropped) = text::truncate_middle(
            &full_text,
            limit,
            Some(&reported_path.display().to_string()),
        );
        let truncated = dropped > 0;
        let mut full = None;
        if truncated {
            if full_path.is_none()
                && let Err(e) = session::write_full(&output_path, &full_text)
            {
                self.emit(Event::Notice(format!("warning: {e:#}")));
            }
            full = Some(reported_path);
        }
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
        let tool = ToolResult {
            n,
            head: tail,
            exit,
            timed_out: false,
            cancelled,
            elapsed,
            output: display_output,
            full,
            error: None,
            forget: None,
            job,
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

    fn next_job_id(&self) -> u32 {
        self.jobs.iter().map(|job| job.id).max().unwrap_or(0) + 1
    }

    /// Polls every job, emits one Notice per completion and queues one
    /// `[harness] job ...` note per completion the model did not wait for.
    fn detect_job_finishes(&mut self, exclude_model: Option<u32>) {
        self.poll_at(Instant::now(), exclude_model);
    }

    fn poll_at(&mut self, now: Instant, exclude_job: Option<u32>) {
        let react = Duration::from_secs(self.cfg.react);
        let stall = Duration::from_secs(self.cfg.stall);
        let watch_max = Duration::from_secs(self.cfg.watch_max);
        let mut notices = Vec::new();
        let mut model_notes = Vec::new();
        for job in &mut self.jobs {
            if let Some(finish) = job.poll_finish() {
                let legacy = matches!(job.kind, JobKind::Legacy(_));
                if !job.ui_noticed {
                    job.ui_noticed = true;
                    notices.push(if legacy {
                        format!(
                            "job {} finished with exit {}",
                            job.id,
                            finish.exit.unwrap_or(0)
                        )
                    } else {
                        job_notice(job.id, &finish)
                    });
                }
                if !job.model_reported && Some(job.id) != exclude_job {
                    job.model_reported = true;
                    if !legacy {
                        model_notes.push(harness_job_note(job.id, &finish, &job.log));
                    }
                }
                continue;
            }
            if !job.background || Some(job.id) == exclude_job {
                continue;
            }
            let JobKind::Pty(pty) = &job.kind else {
                continue;
            };
            let pty = pty.clone();
            background_events(job, &pty, now, react, stall, watch_max, &mut model_notes);
        }
        for text in notices {
            self.emit(Event::Notice(text));
        }
        self.job_notices.extend(model_notes);
    }

    /// Resets a background job's output watcher after a wait returned control:
    /// the output up to `end` was already handed to the model.
    fn reset_job_monitor(&mut self, job_id: u32, end: usize, now: Instant) {
        let watch = self.cfg.watch;
        let react = Duration::from_secs(self.cfg.react);
        let stall = Duration::from_secs(self.cfg.stall);
        let watch_max = Duration::from_secs(self.cfg.watch_max);
        if let Some(job) = self.jobs.iter_mut().find(|job| job.id == job_id) {
            job.offset = end;
            job.watched = end;
            job.batch = OutputBatch::new(end);
            if job.background {
                job.watch = watch.then(|| watch::Watch::new(react, stall, watch_max, now));
            }
        }
    }

    fn prepend_job_notices(&mut self, content: &mut String) {
        if self.job_notices.is_empty() {
            return;
        }
        let notes = std::mem::take(&mut self.job_notices).join("\n");
        if content.is_empty() {
            *content = notes;
        } else {
            *content = format!("{notes}\n{content}");
        }
    }

    /// Status blocks for every still-running background job, with the last
    /// three lines of its log. Used for ordinary bash results while other
    /// jobs keep running; a `job=N` wait result does not get these blocks.
    fn running_job_blocks(&mut self, exclude: Option<u32>) -> Option<String> {
        let mut blocks = Vec::new();
        for job in &mut self.jobs {
            if Some(job.id) == exclude {
                continue;
            }
            if job.poll_finish().is_some() {
                continue;
            }
            if !matches!(job.kind, JobKind::Pty(_)) {
                continue;
            }
            let mut block = job_block_header(job.id, job.started.elapsed());
            let tail = job_log_tail(&job.log, 3);
            if !tail.is_empty() {
                block.push('\n');
                block.push_str(&tail);
            }
            blocks.push(block);
        }
        (!blocks.is_empty()).then(|| blocks.join("\n"))
    }

    /// Kills every still-running background job of this session and returns
    /// how many were killed. Legacy detached jobs are left alone as before.
    fn kill_old_jobs(&mut self, label: &str) -> usize {
        let mut killed = 0;
        for job in &mut self.jobs {
            if job.poll_finish().is_some() {
                continue;
            }
            if matches!(job.kind, JobKind::Pty(_)) {
                job.kill();
                killed += 1;
            }
        }
        if killed > 0 {
            self.emit(Event::Notice(format!(
                "killed {killed} background job{} of the {label}",
                if killed == 1 { "" } else { "s" }
            )));
        }
        self.jobs.clear();
        self.job_notices.clear();
        killed
    }

    /// Called when rh exits: kill background jobs and show how many were killed.
    pub fn shutdown_jobs(&mut self) -> usize {
        let mut killed = 0;
        for job in &mut self.jobs {
            if job.poll_finish().is_some() {
                continue;
            }
            if matches!(job.kind, JobKind::Pty(_)) {
                job.kill();
                killed += 1;
            }
        }
        if killed > 0 {
            self.emit(Event::Notice(format!(
                "killed {killed} background job{}",
                if killed == 1 { "" } else { "s" }
            )));
        }
        self.jobs.clear();
        self.job_notices.clear();
        killed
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
                self.cfg.check_interval,
                self.cfg.watch,
                self.cfg.react,
                self.cfg.stall,
                self.cfg.watch_max,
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

    /// Context size above which a new task compacts, or `None` when disabled.
    fn on_task_compact_limit(&self) -> Option<f64> {
        let settings = self.compaction_settings();
        if !settings.enabled {
            return None;
        }
        let window = (self.cfg.context_window > 0).then_some(self.cfg.context_window);
        let limit = compaction::threshold(window, &settings)?;
        Some(limit as f64 * self.cfg.compact_on_task_at)
    }

    /// Whether the last substantive message is an assistant answer with no tool call.
    fn previous_work_finished(&self) -> bool {
        if self.meta.unfinished_turn {
            return false;
        }
        for msg in self.history.iter().rev() {
            match msg.role {
                Role::Assistant => {
                    return !msg
                        .blocks
                        .iter()
                        .any(|block| matches!(block, Block::ToolUse { .. }));
                }
                Role::User => {
                    let content = compaction::text(msg);
                    if content.starts_with("[harness] ") || content.starts_with("[meter] ") {
                        continue;
                    }
                    return false;
                }
            }
        }
        false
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
        let bytes = session::serialize_transcript(&self.session.dir, &self.history)?;
        std::fs::write(&path, bytes).with_context(|| format!("writing {}", path.display()))?;
        Ok(path)
    }

    async fn compact_context(&mut self, force: bool) -> Result<bool> {
        self.compact_context_with_task(force, None).await
    }

    async fn compact_context_with_task(
        &mut self,
        force: bool,
        next_task: Option<&str>,
    ) -> Result<bool> {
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
        let original_sha = self.transcript_sha.clone();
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
            let content = compaction::prompt(&messages, &previous, split, next_task);
            let user = Msg::user_text(content);
            let request_tokens = est_tokens(compaction::SYSTEM) + est_msg_tokens(&user);
            let Some(cap) = compaction::summary_cap(self.cfg.max_tokens, window, request_tokens)
            else {
                self.compaction_failed("not enough context space to generate a summary");
                return Ok(false);
            };
            let sink = Arc::clone(&self.sink);
            let started = Instant::now();
            let mut recorder = telemetry::Recorder::new(started);
            let reply = self
                .provider
                .complete(
                    compaction::SYSTEM,
                    "",
                    std::slice::from_ref(&user),
                    RequestOptions::summary(cap).with_effort(self.cfg.compact_effort.as_deref()),
                    &mut |event: Progress<'_>| {
                        let mut sink = match sink.lock() {
                            Ok(sink) => sink,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        // The summary itself is not streamed into the feed.
                        match event {
                            Progress::Text(_) => {
                                recorder.observe(DeltaKind::Output, Instant::now());
                            }
                            Progress::Reasoning(piece) => {
                                if !piece.is_empty() {
                                    recorder.observe(DeltaKind::Reasoning, Instant::now());
                                }
                            }
                            Progress::ToolCall => {
                                recorder.observe(DeltaKind::Output, Instant::now());
                            }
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
            let metrics = recorder.finish(Instant::now());
            match &reply {
                Ok(reply) => self.record_telemetry(
                    "compaction",
                    self.turns_done,
                    &metrics,
                    reply.usage,
                    true,
                    None,
                    0,
                    None,
                ),
                Err(e) => self.record_telemetry(
                    "compaction",
                    self.turns_done,
                    &metrics,
                    Usage::default(),
                    false,
                    None,
                    0,
                    Some(short_error(e)),
                ),
            }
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
                        self.save_meta_only();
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
                    self.save_meta_only();
                    self.compaction_failed(format!("{e:#}"));
                    return Ok(false);
                }
            }
        }

        let summary = parts.join("\n\n");
        // A transcript edit made while the summary was being generated wins over it.
        self.load_transcript_if_edited("while compacting");
        if self.transcript_sha != original_sha {
            self.compaction_failed("the transcript changed while summarizing; kept the edit");
            return Ok(false);
        }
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
        self.edited_pending = true;
        let after = self.context_tokens();
        self.persist();
        self.emit(Event::Compacted { before, after });
        Ok(true)
    }

    /// Tells the user which legacy detached jobs are still alive. They are not
    /// killed; regular background jobs are reported by their completion Notice.
    pub fn report_jobs(&mut self) {
        let mut notices = Vec::new();
        for job in &mut self.jobs {
            if job.finished.is_none()
                && let Some(finish) = job.poll_finish()
            {
                job.finished = Some(finish);
            }
            if job.finished.is_some() {
                continue;
            }
            if let JobKind::Legacy(det) = &job.kind {
                notices.push(format!(
                    "job {} is still running: pid {} log {}",
                    job.id,
                    det.pid,
                    det.log.display()
                ));
            }
        }
        for text in notices {
            self.emit(Event::Notice(text));
        }
        self.detect_job_finishes(None);
    }

    /// Polls background jobs without printing legacy "still running" lines.
    pub fn poll_jobs(&mut self) {
        self.detect_job_finishes(None);
    }

    #[cfg(test)]
    pub(crate) fn queue_test_notice(&mut self, note: &str) {
        self.job_notices.push(note.to_string());
    }

    #[cfg(test)]
    pub(crate) fn queue_test_events(&mut self, count: u32) {
        if count > 0 {
            self.job_notices
                .push("[harness] test background event".into());
            self.test_events_after_turn = count - 1;
        }
    }

    #[cfg(test)]
    pub(crate) fn test_history_has_text(&self, text: &str) -> bool {
        self.history.iter().any(|msg| {
            msg.blocks
                .iter()
                .any(|block| matches!(block, Block::Text(t) if t == text))
        })
    }

    /// Whether a background job event is waiting for the model.
    pub fn has_pending_events(&self) -> bool {
        !self.job_notices.is_empty()
    }

    /// Whether any PTY background job is still alive.
    pub fn has_running_jobs(&self) -> bool {
        self.jobs.iter().any(|job| match &job.kind {
            JobKind::Pty(pty) => pty.finish_info().is_none(),
            JobKind::Legacy(_) => false,
        })
    }

    /// How many PTY background jobs are still alive.
    pub fn running_job_count(&self) -> usize {
        self.jobs
            .iter()
            .filter(|job| match &job.kind {
                JobKind::Pty(pty) => pty.finish_info().is_none(),
                JobKind::Legacy(_) => false,
            })
            .count()
    }

    /// How long headless waits for background events without any.
    pub fn background_timeout(&self) -> Duration {
        Duration::from_secs(self.cfg.watch_max)
    }

    /// Takes the waiting harness events as the next turn; `user` joins them.
    pub fn take_harness_turn(&mut self, user: Option<UserMessage>) -> Option<HarnessTurn> {
        if self.job_notices.is_empty() {
            return None;
        }
        let notes = std::mem::take(&mut self.job_notices).join("\n");
        let notes = if notes.starts_with("[harness]") {
            notes
        } else {
            format!("[harness] {notes}")
        };
        let user = user.filter(|user| {
            !user.label.trim().is_empty()
                || user
                    .blocks
                    .iter()
                    .any(|block| matches!(block, Block::Image { .. }))
        });
        Some(HarnessTurn { notes, user })
    }

    /// Waits for a background event (polling `timeout` at most). Returns false
    /// when there are no events and either no jobs remain or the time is up.
    pub async fn wait_for_job_event(&mut self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            self.poll_jobs();
            if self.has_pending_events() {
                return true;
            }
            if !self.has_running_jobs() {
                return false;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            tokio::time::sleep((deadline - now).min(Duration::from_millis(100))).await;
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

    /// The full id of the session the agent is in now.
    pub fn session_id(&self) -> String {
        self.session.id()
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
        if let Some(source) = &mut self.source {
            source.remembered.model = Some(self.cfg.model.clone());
        }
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
        if let Some(source) = &mut self.source {
            source.remembered.effort = self.cfg.effort.clone();
        }
        self.persist();
        Ok(())
    }

    /// Sets the rolling compaction threshold (`None` disables it).
    pub fn set_autocompact(&mut self, threshold: Option<u64>) {
        self.cfg.autocompact = threshold;
        if let Some(source) = &mut self.source {
            source.remembered.autocompact = Some(match threshold {
                Some(tokens) => Autocompact::Limit(tokens),
                None => Autocompact::Off,
            });
        }
        self.save_meta_only();
    }

    /// Lets `/resume` configure a session from another folder for that folder.
    pub fn set_config_source(&mut self, source: config::Source) {
        self.source = Some(source);
    }

    /// The model, effort and autocompact the session runs with go to `session.json`.
    fn record_choices(&mut self) {
        self.meta.model = self.cfg.model.clone();
        self.meta.effort = self.cfg.effort.clone();
        self.meta.autocompact = Some(match self.cfg.autocompact {
            Some(tokens) => Autocompact::Limit(tokens),
            None => Autocompact::Off,
        });
    }

    /// The configuration of an opened session: its folder's layers and its own choices.
    fn configure_for(&mut self, cwd: &std::path::Path, meta: &Meta) -> Result<()> {
        let cfg = match &self.source {
            Some(source) => source.resolve(cwd, &meta.choices())?,
            None => {
                let mut cfg = self.cfg.clone();
                if !meta.model.trim().is_empty() {
                    cfg.model = meta.model.trim().to_string();
                }
                if let Some(effort) = meta.effort.as_deref().filter(|e| EFFORTS.contains(e)) {
                    cfg.effort = Some(effort.to_string());
                }
                if let Some(choice) = meta.autocompact {
                    cfg.autocompact = choice.threshold();
                }
                cfg
            }
        };
        self.cfg = cfg;
        self.provider = providers::build(&self.cfg, self.client.clone());
        Ok(())
    }

    /// Model, effort and autocompact in use, for the interface after `/resume`.
    pub fn choices(&self) -> (String, Option<String>, Option<u64>) {
        (
            self.cfg.model.clone(),
            self.cfg.effort.clone(),
            self.cfg.autocompact,
        )
    }

    /// Queues a harness note for the model; it goes before the next user message.
    pub fn note(&mut self, text: impl Into<String>) {
        self.notes.push(text.into());
    }

    /// Makes sure the session's files on disk match what the agent holds.
    pub fn save_now(&mut self) {
        self.persist();
    }

    /// Queues a note for the model; it is moved into the history before the next request.
    fn flush_notes(&mut self) {
        if self.notes.is_empty() {
            return;
        }
        let notes = std::mem::take(&mut self.notes).join("\n");
        self.history.push(Msg::user_text(notes));
    }

    /// Adopts an edited `transcript.json`; its reasoning is left exactly as written.
    pub fn load_transcript_if_edited(&mut self, when: &str) -> TranscriptLoad {
        self.load_transcript_impl(when, false)
    }

    /// `/context`: the same mechanism, but signed thinking blocks are reset as before.
    pub fn reload_context(&mut self) -> TranscriptLoad {
        let out = self.load_transcript_impl("in /context", true);
        if !matches!(out, TranscriptLoad::Unchanged) {
            self.flush_notes();
            self.persist();
        }
        out
    }

    fn load_transcript_impl(&mut self, _when: &str, strip_signed: bool) -> TranscriptLoad {
        let path = self.session.transcript_path();
        let raw = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return TranscriptLoad::Unchanged;
            }
            Err(e) => {
                let error = format!("{e}");
                self.notes.push(format!(
                    "[harness] transcript.json was edited but could not be loaded ({error}); the previous transcript is used."
                ));
                return TranscriptLoad::Invalid(error);
            }
        };
        let sha = session::sha256_hex(&raw);
        if sha == self.transcript_sha {
            return TranscriptLoad::Unchanged;
        }
        let tail = self
            .history
            .get(self.saved_len..)
            .map(<[Msg]>::to_vec)
            .unwrap_or_default();
        let mut edited = match session::parse_transcript(&self.session.dir, &raw) {
            Ok(items) => items,
            Err(e) => {
                let error = format!("{e:#}");
                self.notes.push(format!(
                    "[harness] transcript.json was edited but could not be loaded ({error}); the previous transcript is used."
                ));
                self.transcript_sha = sha;
                return TranscriptLoad::Invalid(error);
            }
        };
        let mut thinking_dropped = 0;
        if strip_signed {
            let (cleaned, dropped) = strip_thinking(edited);
            edited = cleaned;
            thinking_dropped = dropped;
        }
        let before = self.saved_len;
        let after = edited.len();
        let tail_len = tail.len();
        let kept = if tail_len > 0 {
            format!("; the {tail_len} items of the current turn were appended after them")
        } else {
            String::new()
        };
        self.history = edited;
        self.history.extend(tail);
        self.transcript_sha = sha;
        self.edited_pending = true;
        self.last_context = 0;
        self.measured_at = 0;
        self.calls = max_call(&self.history);
        self.task = first_task(&self.history);
        self.notes.push(format!(
            "[harness] loaded your edited transcript.json ({before} -> {after} items{kept})."
        ));
        TranscriptLoad::Loaded {
            before,
            after,
            tail: tail_len,
            thinking_dropped,
        }
    }

    /// Restores `transcript.last_good.json` after the API rejects a pending edit.
    fn restore_last_good(&mut self, error: &anyhow::Error) -> bool {
        let path = session::last_good_path(&self.session.dir);
        let Ok(raw) = std::fs::read(&path) else {
            return false;
        };
        let Ok(history) = session::parse_transcript(&self.session.dir, &raw) else {
            return false;
        };
        let Some((reason, detail)) = provider::transcript_rejection(error) else {
            return false;
        };
        let detail: String = detail.chars().take(1500).collect();
        self.history = history;
        self.edited_pending = false;
        self.last_context = 0;
        self.measured_at = 0;
        self.calls = max_call(&self.history);
        self.task = first_task(&self.history);
        self.notes.push(format!(
            "[harness] the API rejected your edited transcript ({reason}); the last accepted transcript was restored. Error: {detail}"
        ));
        self.flush_notes();
        self.persist();
        true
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
        session::release_pid(&self.session.dir);
        self.session = session;
        self.meta = meta;
        self.telemetry_seq = telemetry::count(&self.session.dir);
        self.history.clear();
        self.calls = 0;
        self.turns_done = 0;
        self.last_context = 0;
        self.measured_at = 0;
        self.total = Usage::default();
        self.task.clear();
        self.kill_old_jobs("previous session");
        self.notes.clear();
        self.snap_warned = false;
        self.transcript_sha.clear();
        self.saved_len = 0;
        self.edited_pending = false;
        self.system = system_prompt(&self.session);
        session::write_pid(&self.session.dir)?;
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
        meta.transcript_edit_pending = self.edited_pending;
        meta.unfinished_turn = self.meta.unfinished_turn;
        let sha = session::save_transcript(&session.dir, &self.history)?;
        meta.transcript_sha = sha.clone();
        session::save_meta(&session.dir, &meta)?;
        if !self.edited_pending {
            session::copy_last_good(&session.dir)?;
        }
        session::release_pid(&self.session.dir);
        self.session = session;
        self.meta = meta;
        self.telemetry_seq = telemetry::count(&self.session.dir);
        self.transcript_sha = sha;
        self.saved_len = self.history.len();
        self.kill_old_jobs("previous session");
        self.notes.clear();
        self.system = system_prompt(&self.session);
        session::write_pid(&self.session.dir)?;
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
                    && !session::is_prefetch_block(text)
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
        self.meta.unfinished_turn = false;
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
        let cwd = if meta.cwd.is_dir() {
            meta.cwd.clone()
        } else {
            self.cwd.clone()
        };
        self.configure_for(&cwd, &meta)?;
        if cwd != self.cwd {
            self.cwd = cwd;
            self.emit(Event::Notice(format!("working in {}", self.cwd.display())));
        }
        session::release_pid(&self.session.dir);
        self.session = Session {
            dir: dir.to_path_buf(),
        };
        self.telemetry_seq = telemetry::count(&self.session.dir);
        self.system = system_prompt(&self.session);
        self.turns_done = meta.turns;
        self.last_context = meta.context;
        self.measured_at = history.len();
        self.calls = max_call(&history);
        self.task = first_task(&history);
        self.transcript_sha = if !meta.transcript_sha.is_empty() {
            meta.transcript_sha.clone()
        } else {
            std::fs::read(self.session.transcript_path())
                .ok()
                .map(|bytes| session::sha256_hex(&bytes))
                .unwrap_or_default()
        };
        self.saved_len = history.len();
        self.edited_pending = meta.transcript_edit_pending;
        self.history = history;
        meta.updated = session::now();
        self.total = meta.usage;
        self.meta = meta;
        self.kill_old_jobs("previous session");
        self.notes.clear();
        session::write_pid(&self.session.dir)?;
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

    /// Saves the session; like freehand, every save without a pending edit also
    /// refreshes `transcript.last_good.json`, so a revert keeps the current task.
    fn persist(&mut self) {
        self.load_transcript_if_edited("before saving");
        self.meta.context = self.last_context;
        self.meta.turns = self.turns_done;
        self.meta.usage = self.total;
        self.record_choices();
        self.meta.updated = session::now();
        self.meta.transcript_edit_pending = self.edited_pending;
        let saved = session::save_transcript(&self.session.dir, &self.history).and_then(|sha| {
            self.transcript_sha = sha.clone();
            self.saved_len = self.history.len();
            self.meta.transcript_sha = sha;
            if !self.edited_pending {
                session::copy_last_good(&self.session.dir)?;
            }
            session::save_meta(&self.session.dir, &self.meta)
        });
        if let Err(e) = saved {
            self.emit(Event::Notice(format!("session not saved: {e:#}")));
        }
    }

    fn save_meta_only(&mut self) {
        self.meta.context = self.last_context;
        self.meta.turns = self.turns_done;
        self.meta.usage = self.total;
        self.record_choices();
        self.meta.updated = session::now();
        self.meta.transcript_sha = self.transcript_sha.clone();
        self.meta.transcript_edit_pending = self.edited_pending;
        if let Err(e) = session::save_meta(&self.session.dir, &self.meta) {
            self.emit(Event::Notice(format!("session not saved: {e:#}")));
        }
    }
}

impl Drop for Agent {
    fn drop(&mut self) {
        for job in &mut self.jobs {
            if matches!(job.kind, JobKind::Pty(_)) && job.poll_finish().is_none() {
                job.kill();
            }
        }
        session::release_pid(&self.session.dir);
    }
}

/// What happened when checking `transcript.json` for an edit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TranscriptLoad {
    Unchanged,
    Loaded {
        before: usize,
        after: usize,
        tail: usize,
        thinking_dropped: usize,
    },
    Invalid(String),
}

/// A session as the interface sees it.
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub dir: std::path::PathBuf,
    pub cwd: std::path::PathBuf,
    pub meta: Meta,
    pub history: Vec<Msg>,
}

fn format_elapsed(d: Duration) -> String {
    let s = d.as_secs();
    if s < 60 {
        format!("{s}s")
    } else if s < 3600 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{}h{:02}m{:02}s", s / 3600, (s % 3600) / 60, s % 60)
    }
}

fn output_batch_note(id: u32, text: &str, log: &std::path::Path) -> String {
    let (shown, truncated) = truncate_batch(text, OUTPUT_BATCH_LIMIT);
    let mut note = format!("[harness] job {id} output:\n{shown}");
    if truncated {
        if !note.ends_with('\n') {
            note.push('\n');
        }
        note.push_str(&format!("… [truncated; the rest is in {}]", log.display()));
    }
    note
}

fn truncate_batch(text: &str, limit: usize) -> (&str, bool) {
    if text.len() <= limit {
        return (text, false);
    }
    let mut cut = limit;
    while cut > 0 && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    if let Some(pos) = text[..cut].rfind('\n')
        && pos + 1 >= limit / 2
    {
        cut = pos + 1;
    }
    (&text[..cut], true)
}

/// Turns new output of a background job into harness events: rule matches
/// (`input`/`failure`) always, output batches only with `wake_on_output`.
fn background_events(
    job: &mut Job,
    pty: &bash::PtyRun,
    now: Instant,
    react: Duration,
    stall: Duration,
    watch_max: Duration,
    notes: &mut Vec<String>,
) {
    let id = job.id;
    let log = job.log.clone();
    let (fresh, end) = pty.output_since(job.watched);
    if end > job.watched {
        job.watched = end;
        if let Some(watch) = &mut job.watch {
            watch.feed(&fresh, now);
        }
        job.batch.observe(end, now);
    }

    let matched = job
        .watch
        .as_ref()
        .and_then(|watch| watch.check(now))
        .and_then(|break_| match break_ {
            watch::Break::Match {
                kind: kind @ (watch::WatchKind::Input | watch::WatchKind::Failure),
                line,
            } => Some((kind, line)),
            _ => None,
        });
    if let Some((kind, line)) = matched {
        if job.wake_on_output && job.offset < job.watched {
            let (text, end) = pty.output_since(job.offset);
            job.offset = end;
            if !text.trim().is_empty() {
                notes.push(output_batch_note(id, &text, &log));
            }
        } else {
            job.offset = job.offset.max(job.watched);
        }
        job.watched = job.watched.max(job.offset);
        job.batch = OutputBatch::new(job.offset);
        job.watch = Some(watch::Watch::new(react, stall, watch_max, now));
        notes.push(format!(
            "[harness] job {id} watch: {}",
            watch::Break::Match { kind, line }.reason()
        ));
        return;
    }

    if job.wake_on_output && job.batch.ready(job.offset, now) {
        let (text, end) = pty.output_since(job.offset);
        if end > job.watched {
            let (newer, end2) = pty.output_since(job.watched);
            if let Some(watch) = &mut job.watch {
                watch.feed(&newer, now);
            }
            job.watched = end2;
        }
        job.offset = end;
        job.batch = OutputBatch::new(end);
        if !text.trim().is_empty() {
            notes.push(output_batch_note(id, &text, &log));
        }
    }
}

fn running_line(job: u32, pid: u32, elapsed: Duration) -> String {
    format!(
        "[running {}; job {job}, pgid {pid}; call bash with job={job} to wait, or kill -- -{pid}]",
        format_elapsed(elapsed)
    )
}

fn job_block_header(job: u32, elapsed: Duration) -> String {
    format!("[job {job} running {}]", format_elapsed(elapsed))
}

fn job_notice(id: u32, finish: &JobFinish) -> String {
    let code = finish
        .exit
        .map(|code| code.to_string())
        .unwrap_or_else(|| "?".to_string());
    format!(
        "job {id} exit {code} after {}",
        format_elapsed(finish.elapsed)
    )
}

fn harness_job_note(id: u32, finish: &JobFinish, log: &std::path::Path) -> String {
    let code = finish
        .exit
        .map(|code| code.to_string())
        .unwrap_or_else(|| "?".to_string());
    let mut text = format!(
        "[harness] job {id} exit {code} after {}",
        format_elapsed(finish.elapsed)
    );
    let tail = job_log_tail(log, 20);
    if !tail.is_empty() {
        text.push('\n');
        text.push_str(&tail);
    }
    text
}

/// Last ~`lines` of a job log with each line cut short for the model.
fn job_log_tail(path: &std::path::Path, lines: usize) -> String {
    let Ok(raw) = std::fs::read(path) else {
        return String::new();
    };
    let text = text::strip_ansi(&String::from_utf8_lossy(&raw));
    let all: Vec<&str> = text.lines().collect();
    let start = all.len().saturating_sub(lines);
    let mut out = Vec::new();
    for line in &all[start..] {
        let mut cut: String = line.chars().take(200).collect();
        if line.chars().count() > 200 {
            cut.push('…');
        }
        out.push(cut);
    }
    out.join("\n").trim_end().to_string()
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

fn short_error(error: &anyhow::Error) -> String {
    let text = format!("{error:#}");
    let mut out: String = text.chars().take(240).collect();
    if text.chars().count() > 240 {
        out.push('…');
    }
    out
}

/// The user's own text blocks, skipping images and any harness additions.
fn user_task_text(blocks: &[Block]) -> String {
    let mut out = String::new();
    for block in blocks {
        if let Block::Text(text) = block {
            out.push_str(text);
        }
    }
    out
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
                && !session::is_prefetch_block(text)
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
pub(crate) mod tests {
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
            source: None,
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
            job_notices: Vec::new(),
            last_context: 0,
            measured_at: 0,
            total: Usage::default(),
            started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
            sink: Arc::new(Mutex::new(Box::new(crate::events::Null))),
            notes: Vec::new(),
            snap_warned: false,
            transcript_sha: String::new(),
            saved_len: 0,
            edited_pending: false,
            telemetry_seq: 0,
            test_events_after_turn: 0,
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
        a.cfg.watch = false;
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
        meta.effort = Some("low".into());
        meta.autocompact = Some(Autocompact::Limit(400_000));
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
        // The session's own choices come back with it and stay recorded.
        assert_eq!(
            a.choices(),
            ("test-model".into(), Some("low".into()), Some(400_000))
        );
        let saved = session::load_meta(&session.dir).unwrap();
        assert_eq!(saved.effort.as_deref(), Some("low"));
        assert_eq!(saved.autocompact, Some(Autocompact::Limit(400_000)));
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
    fn edited_transcript_is_loaded_from_the_file_and_keeps_reasoning() {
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
        std::fs::write(
            a.session.transcript_path(),
            serde_json::to_vec(&serde_json::json!({"items": edited})).unwrap(),
        )
        .unwrap();
        let outcome = a.load_transcript_if_edited("between turns");
        assert!(matches!(
            outcome,
            TranscriptLoad::Loaded {
                before: 1,
                after: 2,
                tail: 0,
                thinking_dropped: 0,
            }
        ));
        assert_eq!(a.history.len(), 2);
        assert!(
            a.history
                .iter()
                .any(|m| m.blocks.iter().any(|b| matches!(b, Block::Thinking(_))))
        );
        assert!(
            a.notes
                .iter()
                .any(|note| note.contains("edited transcript.json (1 -> 2 items)"))
        );
        a.flush_notes();
        a.persist();
        assert_eq!(session::load_transcript(&a.session.dir).unwrap().len(), 3);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn context_edit_resets_signed_thinking() {
        let (mut a, root) = temp_agent("context-thinking");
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
        std::fs::write(
            a.session.transcript_path(),
            serde_json::to_vec(&serde_json::json!({"items": edited})).unwrap(),
        )
        .unwrap();
        let outcome = a.reload_context();
        assert!(matches!(
            outcome,
            TranscriptLoad::Loaded {
                before: 1,
                after: 2,
                tail: 0,
                thinking_dropped: 1,
            }
        ));
        assert!(
            a.history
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
        let telemetry = telemetry::load(&a.session.dir);
        assert!(
            telemetry
                .iter()
                .any(|step| step.kind == "compaction" && step.ok),
            "{telemetry:?}"
        );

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
    async fn truncated_reply_text_is_joined_with_the_final_chunk() {
        let (mut a, root) = temp_agent("truncated-joined");
        let (provider, _calls) = ScriptedProvider::new(vec![
            reply(vec![Block::Text("first ".into())], "max_tokens"),
            text_reply("second"),
        ]);
        a.provider = Box::new(provider);
        assert_eq!(a.run("task".into()).await.unwrap(), "first second");
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn tool_call_discards_truncated_reply_text() {
        let (mut a, root) = temp_agent("truncated-tool");
        let (provider, _calls) = ScriptedProvider::new(vec![
            reply(vec![Block::Text("discarded".into())], "max_tokens"),
            reply(
                vec![
                    Block::Text("calling".into()),
                    Block::ToolUse {
                        id: "tu_1".into(),
                        name: "bash".into(),
                        input: serde_json::json!({"command": "true"}),
                    },
                ],
                "tool_use",
            ),
            text_reply("final"),
        ]);
        a.provider = Box::new(provider);
        assert_eq!(a.run("task".into()).await.unwrap(), "final");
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
    fn write_items(path: &std::path::Path, items: &[Msg]) {
        std::fs::write(
            path,
            serde_json::to_vec(&serde_json::json!({"items": items})).unwrap(),
        )
        .unwrap();
    }

    type ReplyStep = Result<Reply, String>;
    type CallHook = Box<dyn FnMut(usize) + Send>;

    struct ScriptedProvider {
        steps: Mutex<std::collections::VecDeque<ReplyStep>>,
        calls: Arc<Mutex<Vec<Vec<Msg>>>>,
        hook: Mutex<Option<CallHook>>,
    }

    impl ScriptedProvider {
        fn new(steps: Vec<ReplyStep>) -> (Self, Arc<Mutex<Vec<Vec<Msg>>>>) {
            Self::with_hook(steps, None)
        }

        fn with_hook(
            steps: Vec<ReplyStep>,
            hook: Option<CallHook>,
        ) -> (Self, Arc<Mutex<Vec<Vec<Msg>>>>) {
            let calls = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    steps: Mutex::new(steps.into_iter().collect()),
                    calls: Arc::clone(&calls),
                    hook: Mutex::new(hook),
                },
                calls,
            )
        }
    }

    impl Provider for ScriptedProvider {
        fn complete<'a>(
            &'a self,
            _system: &'a str,
            _tool_description: &'a str,
            history: &'a [Msg],
            _options: RequestOptions,
            _progress: &'a mut dyn FnMut(Progress<'_>),
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Reply>> + 'a>> {
            let index = {
                let mut calls = self.calls.lock().unwrap();
                calls.push(history.to_vec());
                calls.len() - 1
            };
            if let Some(hook) = self.hook.lock().unwrap().as_mut() {
                hook(index);
            }
            let step = self
                .steps
                .lock()
                .unwrap()
                .pop_front()
                .expect("scripted provider ran out of replies");
            Box::pin(async move {
                match step {
                    Ok(reply) => Ok(reply),
                    Err(message) => Err(anyhow::anyhow!(message)),
                }
            })
        }
    }

    fn reply(blocks: Vec<Block>, stop_reason: &str) -> ReplyStep {
        Ok(Reply {
            blocks,
            stop_reason: Some(stop_reason.into()),
            usage: Usage {
                input: 10,
                output: 20,
                ..Usage::default()
            },
        })
    }

    fn text_reply(text: &str) -> ReplyStep {
        reply(vec![Block::Text(text.into())], "end_turn")
    }

    fn all_text(history: &[Msg]) -> String {
        let mut out = String::new();
        for msg in history {
            for block in &msg.blocks {
                if let Block::Text(text) = block {
                    out.push_str(text);
                    out.push('\n');
                }
            }
        }
        out
    }

    #[test]
    fn sha_in_meta_survives_restart_without_a_false_edit() {
        let (mut a, root) = temp_agent("sha-resume");
        a.history = vec![Msg::user_text("hello")];
        a.persist();
        let file = std::fs::read(a.session.transcript_path()).unwrap();
        let sha = session::sha256_hex(&file);
        let meta = session::load_meta(&a.session.dir).unwrap();
        assert_eq!(meta.transcript_sha, sha);
        assert!(!meta.transcript_sha.is_empty());

        let loaded = session::load_transcript(&a.session.dir).unwrap();
        let cfg = a.cfg.clone();
        let session = Session {
            dir: a.session.dir.clone(),
        };
        let cwd = a.cwd.clone();
        let mut b = Agent::resume(
            cfg,
            reqwest::Client::new(),
            session,
            cwd,
            session::load_meta(&a.session.dir).unwrap(),
            loaded,
            Box::new(crate::events::Null),
        )
        .unwrap();
        assert_eq!(
            b.load_transcript_if_edited("between turns"),
            TranscriptLoad::Unchanged
        );
        assert!(b.notes.is_empty(), "{:?}", b.notes);
        assert_eq!(b.transcript_sha, sha);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn old_bare_array_transcript_is_accepted_and_rewritten_as_items() {
        let (mut a, root) = temp_agent("old-array");
        let legacy = vec![Msg::user_text("legacy")];
        std::fs::write(
            a.session.transcript_path(),
            serde_json::to_vec(&legacy).unwrap(),
        )
        .unwrap();
        let out = a.load_transcript_if_edited("between turns");
        assert_eq!(
            out,
            TranscriptLoad::Loaded {
                before: 0,
                after: 1,
                tail: 0,
                thinking_dropped: 0,
            }
        );
        assert_eq!(a.history.len(), 1);
        assert_eq!(compaction::text(&a.history[0]), "legacy");
        a.flush_notes();
        a.persist();
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(a.session.transcript_path()).unwrap()).unwrap();
        let items = raw["items"].as_array().unwrap();
        assert_eq!(items.len(), 2, "legacy item plus the harness note");
        assert_eq!(items[0]["role"], "user");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn broken_transcript_keeps_previous_history_and_remembers_its_sha() {
        let (mut a, root) = temp_agent("broken-json");
        a.history = vec![Msg::user_text("old")];
        a.persist();
        std::fs::write(a.session.transcript_path(), b"{not json").unwrap();
        let broken_sha = session::sha256_hex(b"{not json");
        let first = a.load_transcript_if_edited("between turns");
        assert!(matches!(first, TranscriptLoad::Invalid(_)), "{first:?}");
        assert_eq!(a.history.len(), 1);
        assert_eq!(compaction::text(&a.history[0]), "old");
        assert_eq!(a.transcript_sha, broken_sha);
        assert!(
            a.notes.iter().any(|n| n
                .contains("transcript.json was edited but could not be loaded")
                && n.contains("previous transcript is used")),
            "{:?}",
            a.notes
        );
        let notes = a.notes.len();
        assert_eq!(
            a.load_transcript_if_edited("between turns"),
            TranscriptLoad::Unchanged
        );
        assert_eq!(a.notes.len(), notes);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn session_load_falls_back_to_last_good_when_transcript_is_broken() {
        let (mut a, root) = temp_agent("last-good-load");
        a.history = vec![Msg::user_text("accepted")];
        a.persist();
        assert!(session::last_good_path(&a.session.dir).is_file());
        std::fs::write(a.session.transcript_path(), b"]broken[").unwrap();
        let loaded = session::load_transcript(&a.session.dir).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(compaction::text(&loaded[0]), "accepted");
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn edit_between_turns_is_adopted_before_the_request() {
        let (mut a, root) = temp_agent("between-turns");
        a.history = vec![Msg::user_text("old"), Msg::assistant_text("old answer")];
        a.persist();
        write_items(&a.session.transcript_path(), &[Msg::user_text("edited")]);
        let (provider, calls) = ScriptedProvider::new(vec![text_reply("done")]);
        a.provider = Box::new(provider);

        assert_eq!(a.run("next task".into()).await.unwrap(), "done");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        let text = all_text(&calls[0]);
        assert!(text.contains("edited"), "{text}");
        assert!(text.contains("next task"), "{text}");
        assert!(!text.contains("old answer"), "{text}");
        assert!(
            text.contains("loaded your edited transcript.json"),
            "{text}"
        );
        assert!(session::last_good_path(&a.session.dir).is_file());
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn mid_turn_edit_keeps_the_assistant_and_tool_result_tail() {
        let (mut a, root) = temp_agent("mid-turn-tail");
        a.history = vec![Msg::user_text("old"), Msg::assistant_text("old answer")];
        a.persist();
        let replacement = root.join("edited.json");
        write_items(&replacement, &[Msg::user_text("kept by edit")]);
        let command = format!("cp -- {:?} {:?}", replacement, a.session.transcript_path());
        let (provider, calls) = ScriptedProvider::new(vec![
            reply(
                vec![Block::ToolUse {
                    id: "tu_1".into(),
                    name: "bash".into(),
                    input: serde_json::json!({
                        "command": command,
                        "description": "replace transcript"
                    }),
                }],
                "tool_use",
            ),
            text_reply("done"),
        ]);
        a.provider = Box::new(provider);

        assert_eq!(a.run("next task".into()).await.unwrap(), "done");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        let second = &calls[1];
        assert!(all_text(second).contains("kept by edit"));
        assert!(!all_text(second).contains("old answer"));
        assert!(
            second.iter().any(|m| m
                .blocks
                .iter()
                .any(|b| matches!(b, Block::ToolResult { id, .. } if id == "tu_1"))),
            "the tool result of this turn must be appended after the edit"
        );
        assert!(
            all_text(second).contains("1 items of the current turn were appended")
                || all_text(second).contains("2 items of the current turn were appended"),
            "{}",
            all_text(second)
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn api_400_with_pending_edit_restores_last_good_and_retries() {
        let (mut a, root) = temp_agent("rollback-400");
        a.history = vec![
            Msg::user_text("accepted one"),
            Msg::assistant_text("accepted two"),
        ];
        a.persist();
        write_items(
            &a.session.transcript_path(),
            &[Msg::user_text("edited but rejected")],
        );
        let (provider, calls) = ScriptedProvider::new(vec![
            Err("OpenAI returned 400 Bad Request: invalid transcript".into()),
            text_reply("done after rollback"),
        ]);
        a.provider = Box::new(provider);

        assert_eq!(a.run("task".into()).await.unwrap(), "done after rollback");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        let second = all_text(&calls[1]);
        assert!(second.contains("accepted one"), "{second}");
        assert!(second.contains("accepted two"), "{second}");
        assert!(!second.contains("edited but rejected"), "{second}");
        assert!(
            second.contains("the API rejected your edited transcript (HTTP 400); the last accepted transcript was restored. Error:"),
            "{second}"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn rejected_mid_turn_edit_restores_a_transcript_with_the_current_task() {
        let (mut a, root) = temp_agent("rollback-mid-turn");
        a.history = vec![Msg::user_text("old"), Msg::assistant_text("old answer")];
        a.persist();
        let replacement = root.join("edited.json");
        write_items(&replacement, &[Msg::user_text("edited but rejected")]);
        let command = format!("cp -- {:?} {:?}", replacement, a.session.transcript_path());
        let (provider, calls) = ScriptedProvider::new(vec![
            reply(
                vec![Block::ToolUse {
                    id: "tu_1".into(),
                    name: "bash".into(),
                    input: serde_json::json!({
                        "command": command,
                        "description": "replace transcript"
                    }),
                }],
                "tool_use",
            ),
            Err("OpenAI returned 400 Bad Request: invalid transcript".into()),
            text_reply("done after rollback"),
        ]);
        a.provider = Box::new(provider);

        assert_eq!(
            a.run("current task".into()).await.unwrap(),
            "done after rollback"
        );
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 3);
        let third = all_text(&calls[2]);
        assert!(third.contains("current task"), "{third}");
        assert!(third.contains("old answer"), "{third}");
        assert!(!third.contains("edited but rejected"), "{third}");
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn thinking_signature_retry_drops_thinking_after_a_file_edit() {
        let (mut a, root) = temp_agent("thinking-file-edit");
        let thinking = Block::Thinking(serde_json::json!({
            "type": "thinking",
            "thinking": "hm",
            "signature": "sig"
        }));
        a.history = vec![
            Msg::user_text("old"),
            Msg {
                role: Role::Assistant,
                blocks: vec![thinking.clone(), Block::Text("old answer".into())],
            },
        ];
        a.save_now();
        // Without last_good the 400 follows the thinking retry path, not the revert.
        std::fs::remove_file(session::last_good_path(&a.session.dir)).unwrap();
        write_items(
            &a.session.transcript_path(),
            &[
                Msg::user_text("edited"),
                Msg {
                    role: Role::Assistant,
                    blocks: vec![thinking, Block::Text("kept".into())],
                },
            ],
        );
        let (provider, calls) = ScriptedProvider::new(vec![
            Err(
                "Anthropic returned 400 Bad Request: invalid `signature` in `thinking` block"
                    .into(),
            ),
            text_reply("done without thinking"),
        ]);
        a.provider = Box::new(provider);

        assert_eq!(a.run("task".into()).await.unwrap(), "done without thinking");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert!(
            all_text(&calls[1]).contains("edited"),
            "{}",
            all_text(&calls[1])
        );
        assert!(
            all_text(&calls[1]).contains("kept"),
            "{}",
            all_text(&calls[1])
        );
        assert!(
            calls[1]
                .iter()
                .all(|m| m.blocks.iter().all(|b| !b.is_signed_thinking())),
            "the retried request must drop signed thinking"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn compaction_discards_summary_when_transcript_changed_while_summarizing() {
        let (mut a, root) = temp_agent("compact-edit");
        a.history = compaction_history();
        a.persist();
        a.cfg.autocompact = Some(1);
        let transcript = a.session.transcript_path();
        let (provider, _calls) = ScriptedProvider::with_hook(
            vec![
                text_reply("summary one"),
                text_reply("summary two"),
                text_reply("summary three"),
            ],
            Some(Box::new(move |_| {
                write_items(&transcript, &[Msg::user_text("user edit wins")]);
            })),
        );
        a.provider = Box::new(provider);

        assert!(!a.compact_context(false).await.unwrap());
        assert_eq!(a.history.len(), 1);
        assert_eq!(compaction::text(&a.history[0]), "user edit wins");
        let _ = std::fs::remove_dir_all(root);
    }

    struct RecordSink(Arc<Mutex<Vec<String>>>);

    impl Sink for RecordSink {
        fn emit(&mut self, event: Event) {
            if let Event::Notice(text) = event {
                self.0.lock().unwrap().push(text);
            }
        }
    }

    async fn bash_call(a: &mut Agent, n: u32, input: Value) -> (String, bool) {
        match a.run_tool(&format!("tu_{n}"), input).await {
            Block::ToolResult {
                content, is_error, ..
            } => (content, is_error),
            other => panic!("unexpected block: {other:?}"),
        }
    }

    fn digits_after(text: &str, needle: &str) -> Option<u32> {
        let rest = text.split(needle).nth(1)?;
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        digits.parse().ok()
    }

    async fn gone(pid: u32) -> bool {
        let proc = std::path::PathBuf::from(format!("/proc/{pid}"));
        for _ in 0..40 {
            if !proc.exists() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        false
    }

    #[tokio::test]
    async fn check_interval_backgrounds_a_command_and_job_waits_for_its_exit() {
        let (mut a, root) = temp_agent("bg-wait");
        a.cfg.check_interval = 1;
        let started = Instant::now();
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "echo first; sleep 1.2; echo second; sleep 1.2; echo third",
                "description": "run a slow command"
            }),
        )
        .await;
        assert!(!err, "{content}");
        assert!(content.contains("[running "), "{content}");
        assert!(content.contains("job 1"), "{content}");
        assert!(content.contains("pgid "), "{content}");
        assert!(
            started.elapsed() >= Duration::from_secs(1),
            "returned too early: {:?}",
            started.elapsed()
        );
        assert!(
            started.elapsed() < Duration::from_millis(2500),
            "returned too late: {:?}",
            started.elapsed()
        );
        let log = a.session.job_log(1);
        assert!(log.is_file(), "job log must exist");
        a.cfg.check_interval = 10;

        let (content2, err2) = bash_call(
            &mut a,
            2,
            serde_json::json!({"job": 1, "description": "wait for the job"}),
        )
        .await;
        assert!(!err2, "{content2}");
        assert!(content2.contains("third"), "{content2}");
        assert!(content2.contains("[exit 0,"), "{content2}");
        assert!(
            !content2.contains("first"),
            "wait returns new output since the last report: {content2}"
        );
        let log_text = std::fs::read_to_string(&log).unwrap();
        assert!(
            log_text.contains("first") && log_text.contains("second") && log_text.contains("third"),
            "{log_text}"
        );
        assert!(started.elapsed() < Duration::from_secs(6));
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn waiting_a_job_returns_new_output_and_running_again_at_check_interval() {
        let (mut a, root) = temp_agent("bg-wait-again");
        a.cfg.check_interval = 1;
        let (content, _) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "echo one; sleep 1.1; echo two; sleep 1.1; echo three",
                "description": "run a slow command"
            }),
        )
        .await;
        assert!(content.contains("[running "), "{content}");
        let (content2, err2) = bash_call(
            &mut a,
            2,
            serde_json::json!({"job": 1, "description": "wait briefly"}),
        )
        .await;
        assert!(!err2, "{content2}");
        assert!(content2.contains("two"), "{content2}");
        assert!(content2.contains("[running "), "{content2}");
        assert!(content2.contains("job 1"), "{content2}");
        assert!(!content2.contains("one"), "{content2}");
        let (content3, err3) = bash_call(
            &mut a,
            3,
            serde_json::json!({"job": 1, "description": "wait for exit"}),
        )
        .await;
        assert!(!err3, "{content3}");
        assert!(content3.contains("three"), "{content3}");
        assert!(content3.contains("[exit 0,"), "{content3}");
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn finished_job_is_reported_once_in_the_next_bash_result() {
        let (mut a, root) = temp_agent("bg-notify");
        a.cfg.check_interval = 1;
        let notices = Arc::new(Mutex::new(Vec::new()));
        a.sink = Arc::new(Mutex::new(Box::new(RecordSink(Arc::clone(&notices)))));
        let (content, _) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "echo job-done; sleep 1.4",
                "description": "run in background"
            }),
        )
        .await;
        assert!(content.contains("[running "), "{content}");
        tokio::time::sleep(Duration::from_millis(1600)).await;
        let (content2, _) = bash_call(
            &mut a,
            2,
            serde_json::json!({"command": "echo next", "description": "next"}),
        )
        .await;
        assert!(
            content2.starts_with("[harness] job 1 exit 0 after "),
            "{content2}"
        );
        assert!(content2.contains("job-done"), "{content2}");
        assert!(content2.contains("next"), "{content2}");

        let (content3, _) = bash_call(
            &mut a,
            3,
            serde_json::json!({"command": "echo again", "description": "again"}),
        )
        .await;
        assert!(!content3.contains("[harness] job 1"), "{content3}");
        assert!(content3.contains("again"), "{content3}");
        let notices = notices.lock().unwrap();
        let count = notices
            .iter()
            .filter(|text| text.contains("job 1 exit 0 after "))
            .count();
        assert_eq!(count, 1, "completion must be noticed once: {notices:?}");
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn timeout_s_and_check_s_are_ignored() {
        let (mut a, root) = temp_agent("bg-no-kill");
        a.cfg.check_interval = 1;
        let started = Instant::now();
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "echo start; sleep 2; echo done",
                "timeout_s": 1,
                "check_s": 100,
                "description": "run in background"
            }),
        )
        .await;
        assert!(!err, "{content}");
        assert!(content.contains("[running "), "{content}");
        assert!(content.contains("job 1"), "{content}");
        assert!(!content.contains("expected"), "{content}");
        assert!(!content.contains(" over"), "{content}");
        assert!(
            started.elapsed() < Duration::from_millis(2500),
            "check_s must be ignored: {:?}",
            started.elapsed()
        );
        a.cfg.check_interval = 10;
        let (content2, err2) = bash_call(
            &mut a,
            2,
            serde_json::json!({"job": 1, "description": "wait for completion"}),
        )
        .await;
        assert!(!err2, "{content2}");
        assert!(content2.contains("done"), "{content2}");
        assert!(content2.contains("[exit 0,"), "{content2}");
        assert!(started.elapsed() >= Duration::from_secs(2));
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn output_batch_waits_for_one_second_of_silence_and_offset_advances() {
        let t0 = Instant::now();
        let mut batch = OutputBatch::new(0);
        batch.observe(5, t0);
        assert!(!batch.ready(0, t0 + Duration::from_millis(999)));
        assert!(batch.ready(0, t0 + Duration::from_secs(1)));
        // The delivery offset advanced past these bytes.
        assert!(!batch.ready(5, t0 + Duration::from_secs(2)));
        // New output restarts the quiet timer.
        batch.observe(12, t0 + Duration::from_secs(3));
        assert!(!batch.ready(5, t0 + Duration::from_millis(3999)));
        assert!(batch.ready(5, t0 + Duration::from_secs(4)));
    }

    #[test]
    fn output_batch_is_capped_at_two_kb_with_a_log_marker() {
        let log = std::path::Path::new("/tmp/session/jobs/job2.log");
        let text = "line\n".repeat(600);
        let note = output_batch_note(2, &text, log);
        assert!(note.starts_with("[harness] job 2 output:\n"), "{note}");
        assert!(note.contains("truncated; the rest is in"), "{note}");
        assert!(note.contains(log.to_str().unwrap()), "{note}");
        let body = note
            .strip_prefix("[harness] job 2 output:\n")
            .unwrap()
            .split("\n… [truncated")
            .next()
            .unwrap();
        assert!(body.len() <= OUTPUT_BATCH_LIMIT, "{}", body.len());
        assert!(!body.contains("truncated"), "{body}");

        let small = output_batch_note(3, "hi\n", log);
        assert_eq!(small, "[harness] job 3 output:\nhi\n");
    }

    #[tokio::test]
    async fn background_output_wakes_once_and_advances_the_offset() {
        let (mut a, root) = temp_agent("bg-wake-output");
        a.cfg.watch = false;
        a.cfg.check_interval = 60;
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "echo hello-bg; sleep 1.5",
                "description": "background printer",
                "background": true,
                "wake_on_output": true
            }),
        )
        .await;
        assert!(!err, "{content}");
        assert!(content.contains("job 1"), "{content}");

        let deadline = Instant::now() + Duration::from_secs(4);
        while a.job_notices.is_empty() {
            assert!(
                Instant::now() < deadline,
                "no background output event arrived"
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
            a.poll_jobs();
        }
        let notes = std::mem::take(&mut a.job_notices).join("\n");
        assert!(notes.starts_with("[harness] job 1 output:\n"), "{notes}");
        assert!(notes.contains("hello-bg"), "{notes}");

        a.cfg.check_interval = 1;
        let (waited, err) = bash_call(
            &mut a,
            2,
            serde_json::json!({"job": 1, "description": "wait for the job"}),
        )
        .await;
        assert!(!err, "{waited}");
        assert!(
            !waited.contains("hello-bg"),
            "the output event must move the job offset: {waited}"
        );
        a.shutdown_jobs();
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn background_input_rule_wakes_without_wake_on_output() {
        let (mut a, root) = temp_agent("bg-watch-input");
        a.cfg.watch = true;
        a.cfg.react = 1;
        a.cfg.stall = 60;
        a.cfg.watch_max = 120;
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "printf 'Password: '; sleep 30",
                "description": "background prompt",
                "background": true
            }),
        )
        .await;
        assert!(!err, "{content}");
        let deadline = Instant::now() + Duration::from_secs(4);
        loop {
            a.poll_jobs();
            if !a.job_notices.is_empty() {
                break;
            }
            assert!(Instant::now() < deadline, "no background watch event");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let notes = std::mem::take(&mut a.job_notices).join("\n");
        assert!(
            notes.contains("[harness] job 1 watch: waiting for input: \"Password:\""),
            "{notes}"
        );
        a.shutdown_jobs();
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn background_stall_and_watch_max_do_not_wake() {
        let (mut a, root) = temp_agent("bg-no-stall");
        a.cfg.watch = true;
        a.cfg.react = 1;
        a.cfg.stall = 1;
        a.cfg.watch_max = 1;
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "sleep 30",
                "description": "quiet background job",
                "background": true
            }),
        )
        .await;
        assert!(!err, "{content}");
        for _ in 0..15 {
            tokio::time::sleep(Duration::from_millis(100)).await;
            a.poll_jobs();
        }
        assert!(
            a.job_notices.is_empty(),
            "stall/watch_max must not wake a background job: {:?}",
            a.job_notices
        );
        a.shutdown_jobs();
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn running_line_and_job_block_show_only_elapsed() {
        let line = running_line(3, 12345, Duration::from_secs(12 * 60 + 3));
        assert_eq!(
            line,
            "[running 12m03s; job 3, pgid 12345; call bash with job=3 to wait, or kill -- -12345]"
        );
        assert_eq!(
            job_block_header(3, Duration::from_secs(12 * 60 + 3)),
            "[job 3 running 12m03s]"
        );
    }

    #[test]
    fn job_log_tail_keeps_three_lines_and_cuts_long_ones() {
        let path = std::env::temp_dir().join(format!("rh-job-tail-{}", std::process::id()));
        let long = "y".repeat(300);
        std::fs::write(&path, format!("l1\nl2\nl3\n<{long}>\n")).unwrap();
        let tail = job_log_tail(&path, 3);
        let lines: Vec<&str> = tail.lines().collect();
        assert_eq!(lines.len(), 3, "{tail}");
        assert_eq!(lines[0], "l2");
        assert_eq!(lines[1], "l3");
        assert!(lines[2].starts_with("<yyy"), "{}", lines[2]);
        assert_eq!(lines[2].chars().count(), 201, "{}", lines[2]);
        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn ordinary_bash_result_lists_running_jobs_with_log_tail() {
        let (mut a, root) = temp_agent("bg-step-blocks");
        a.cfg.check_interval = 1;
        let (content, _) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "printf 'l1\nl2\nl3\nl4\n'; sleep 30",
                "description": "background job with lines"
            }),
        )
        .await;
        assert!(content.contains("[running "), "{content}");
        let (content2, err2) = bash_call(
            &mut a,
            2,
            serde_json::json!({"command": "echo next", "description": "ordinary step"}),
        )
        .await;
        assert!(!err2, "{content2}");
        assert!(content2.contains("next"), "{content2}");
        let pos = content2
            .find("[job 1 running ")
            .unwrap_or_else(|| panic!("no job block in {content2}"));
        let block = &content2[pos..];
        assert!(block.starts_with("[job 1 running "), "{block}");
        assert!(!block.contains("expected"), "{block}");
        assert!(!block.contains(" over"), "{block}");
        assert!(block.contains("l2\nl3\nl4"), "{block}");
        assert!(!block.contains("l1"), "{block}");

        let (content3, err3) = bash_call(
            &mut a,
            3,
            serde_json::json!({"job": 1, "description": "wait briefly"}),
        )
        .await;
        assert!(!err3, "{content3}");
        assert!(content3.contains("[running "), "{content3}");
        assert!(
            !content3.contains("[job 1 running "),
            "wait results must not carry job blocks: {content3}"
        );
        a.shutdown_jobs();
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn turn_cancellation_leaves_background_jobs_running() {
        let (mut a, root) = temp_agent("bg-cancel");
        a.cfg.check_interval = 1;
        let (content, _) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "echo up; sleep 30 & echo child=$!; wait",
                "description": "run in background"
            }),
        )
        .await;
        assert!(content.contains("[running "), "{content}");
        let pgid = digits_after(&content, "pgid ").expect("pgid");
        let child = digits_after(&content, "child=").expect("child pid");
        a.interrupt_turn();
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(
            std::path::Path::new(&format!("/proc/{child}")).exists(),
            "cancellation must not kill background job child"
        );
        assert!(std::path::Path::new(&format!("/proc/{pgid}")).exists());
        let (content2, err2) = bash_call(
            &mut a,
            2,
            serde_json::json!({"job": 1, "description": "check job"}),
        )
        .await;
        assert!(!err2, "{content2}");
        assert!(content2.contains("[running "), "{content2}");
        assert!(content2.contains("job 1"), "{content2}");
        assert_eq!(a.shutdown_jobs(), 1);
        assert!(gone(child).await);
        assert!(gone(pgid).await);
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn dropping_the_agent_kills_background_jobs() {
        let (mut a, root) = temp_agent("bg-drop");
        a.cfg.check_interval = 1;
        let (content, _) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "echo up; sleep 30 & echo child=$!; wait",
                "description": "run in background"
            }),
        )
        .await;
        assert!(content.contains("[running "), "{content}");
        let pgid = digits_after(&content, "pgid ").expect("pgid");
        let child = digits_after(&content, "child=").expect("child pid");
        drop(a);
        assert!(gone(child).await, "drop must kill background child");
        assert!(gone(pgid).await, "drop must kill background leader");
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn shutdown_jobs_kills_all_and_reports_the_count() {
        let (mut a, root) = temp_agent("bg-shutdown");
        a.cfg.check_interval = 1;
        let notices = Arc::new(Mutex::new(Vec::new()));
        a.sink = Arc::new(Mutex::new(Box::new(RecordSink(Arc::clone(&notices)))));
        let (c1, _) = bash_call(
            &mut a,
            1,
            serde_json::json!({"command": "sleep 30", "description": "one"}),
        )
        .await;
        let (c2, _) = bash_call(
            &mut a,
            2,
            serde_json::json!({"command": "sleep 30", "description": "two"}),
        )
        .await;
        assert!(c1.contains("job 1"), "{c1}");
        assert!(c2.contains("job 2"), "{c2}");
        let pid1 = digits_after(&c1, "pgid ").expect("pgid one");
        let pid2 = digits_after(&c2, "pgid ").expect("pgid two");
        assert_eq!(a.shutdown_jobs(), 2);
        assert!(gone(pid1).await);
        assert!(gone(pid2).await);
        let notices = notices.lock().unwrap();
        assert!(
            notices
                .iter()
                .any(|text| text.contains("killed 2 background jobs")),
            "{notices:?}"
        );
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn running_job_count_tracks_live_background_jobs() {
        let (mut a, root) = temp_agent("bg-count");
        a.cfg.check_interval = 60;
        assert_eq!(a.running_job_count(), 0);
        assert!(!a.has_running_jobs());
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "sleep 30",
                "description": "counted job",
                "background": true
            }),
        )
        .await;
        assert!(!err, "{content}");
        assert_eq!(a.running_job_count(), 1);
        assert!(a.has_running_jobs());
        assert_eq!(a.shutdown_jobs(), 1);
        assert_eq!(a.running_job_count(), 0);
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn background_true_returns_immediately_with_job_id() {
        let (mut a, root) = temp_agent("bg-direct");
        a.cfg.check_interval = 60;
        let started = Instant::now();
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "printf 'started\\n'; sleep 30",
                "description": "run in background",
                "background": true,
                "wake_on_output": true
            }),
        )
        .await;
        assert!(!err, "{content}");
        assert!(content.starts_with("[started job 1 pgid "), "{content}");
        assert!(content.contains("; log "), "{content}");
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "background must return at once: {:?}",
            started.elapsed()
        );
        assert_eq!(a.jobs.len(), 1);
        assert!(a.jobs[0].background);
        assert!(a.jobs[0].wake_on_output);
        assert!(a.jobs[0].log.is_file(), "the job log must exist");
        a.shutdown_jobs();
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn bash_input_requires_command_or_job() {
        let (mut a, root) = temp_agent("bg-validation");
        let (neither, err) =
            bash_call(&mut a, 1, serde_json::json!({"description": "nothing"})).await;
        assert!(err, "{neither}");
        assert!(neither.contains("either command or job"), "{neither}");

        let (unknown, err) = bash_call(
            &mut a,
            2,
            serde_json::json!({"job": 99, "description": "missing job"}),
        )
        .await;
        assert!(err, "{unknown}");
        assert!(unknown.contains("job 99 not found"), "{unknown}");
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn wait_job_ignores_a_given_command() {
        let (mut a, root) = temp_agent("bg-ignore-command");
        a.cfg.check_interval = 1;
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "sleep 1.2; echo finished",
                "description": "run in background"
            }),
        )
        .await;
        assert!(!err, "{content}");
        assert!(content.contains("[running "), "{content}");
        a.cfg.check_interval = 10;
        let (waited, err) = bash_call(
            &mut a,
            2,
            serde_json::json!({
                "command": "true",
                "job": 1,
                "description": "wait with a dummy command"
            }),
        )
        .await;
        assert!(!err, "{waited}");
        assert!(waited.contains("command ignored"), "{waited}");
        assert!(waited.contains("finished"), "{waited}");
        assert!(waited.contains("[exit 0,"), "{waited}");
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn input_wakes_after_react() {
        let (mut a, root) = temp_agent("watch-input");
        a.cfg.watch = true;
        a.cfg.check_interval = 60;
        a.cfg.react = 1;
        a.cfg.stall = 60;
        a.cfg.watch_max = 120;
        let started = Instant::now();
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({"command": "printf 'Password: '; sleep 30", "description": "prompt"}),
        )
        .await;
        assert!(!err, "{content}");
        assert!(content.contains("Password:"), "{content}");
        assert!(
            content.contains("[watch: waiting for input: \"Password:\"]"),
            "{content}"
        );
        assert!(content.contains("[running "), "{content}");
        assert!(content.contains("job 1"), "{content}");
        assert!(started.elapsed() < Duration::from_secs(5));
        a.shutdown_jobs();
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn failure_without_continuation_wakes() {
        let (mut a, root) = temp_agent("watch-failure");
        a.cfg.watch = true;
        a.cfg.check_interval = 60;
        a.cfg.react = 1;
        a.cfg.stall = 60;
        a.cfg.watch_max = 120;
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({"command": "printf 'FATAL: boom\\n'; sleep 30", "description": "crash"}),
        )
        .await;
        assert!(!err, "{content}");
        assert!(
            content.contains("[watch: failure: FATAL: boom]"),
            "{content}"
        );
        assert!(content.contains("[running "), "{content}");
        a.shutdown_jobs();
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn continued_output_cancels_a_failure_match() {
        let (mut a, root) = temp_agent("watch-continued");
        a.cfg.watch = true;
        a.cfg.check_interval = 60;
        a.cfg.react = 2;
        a.cfg.stall = 60;
        a.cfg.watch_max = 120;
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "printf 'FATAL: boom\\n'; sleep 1.4; echo finished",
                "description": "crash then continue"
            }),
        )
        .await;
        assert!(!err, "{content}");
        assert!(content.contains("finished"), "{content}");
        assert!(content.contains("[exit 0,"), "{content}");
        assert!(!content.contains("[watch:"), "{content}");
        assert!(!content.contains("[running "), "{content}");
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn ready_wakes() {
        let (mut a, root) = temp_agent("watch-ready");
        a.cfg.watch = true;
        a.cfg.check_interval = 60;
        a.cfg.react = 1;
        a.cfg.stall = 60;
        a.cfg.watch_max = 120;
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "printf 'Listening on 8080\\n'; sleep 30",
                "description": "server"
            }),
        )
        .await;
        assert!(!err, "{content}");
        assert!(
            content.contains("[watch: ready: Listening on 8080]"),
            "{content}"
        );
        assert!(content.contains("[running "), "{content}");
        a.shutdown_jobs();
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn stall_wakes_after_no_output() {
        let (mut a, root) = temp_agent("watch-stall");
        a.cfg.watch = true;
        a.cfg.check_interval = 60;
        a.cfg.react = 10;
        a.cfg.stall = 1;
        a.cfg.watch_max = 60;
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({"command": "sleep 30", "description": "quiet"}),
        )
        .await;
        assert!(!err, "{content}");
        assert!(content.contains("[watch: no output for"), "{content}");
        assert!(content.contains("[running "), "{content}");
        a.shutdown_jobs();
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn watch_max_wakes_even_with_output() {
        let (mut a, root) = temp_agent("watch-max");
        a.cfg.watch = true;
        a.cfg.check_interval = 60;
        a.cfg.react = 60;
        a.cfg.stall = 60;
        a.cfg.watch_max = 1;
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "while true; do echo tick; sleep 0.2; done",
                "description": "chatty"
            }),
        )
        .await;
        assert!(!err, "{content}");
        assert!(content.contains("tick"), "{content}");
        assert!(content.contains("[watch: running for"), "{content}");
        assert!(content.contains("[running "), "{content}");
        a.shutdown_jobs();
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn shown_line_does_not_trigger_again_after_job_wait() {
        let (mut a, root) = temp_agent("watch-repeat");
        a.cfg.watch = true;
        a.cfg.check_interval = 60;
        a.cfg.react = 1;
        a.cfg.stall = 2;
        a.cfg.watch_max = 60;
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({"command": "printf 'Password: '; sleep 30", "description": "prompt"}),
        )
        .await;
        assert!(!err, "{content}");
        assert!(content.contains("waiting for input"), "{content}");
        let (content2, err2) = bash_call(
            &mut a,
            2,
            serde_json::json!({"job": 1, "description": "wait again"}),
        )
        .await;
        assert!(!err2, "{content2}");
        assert!(!content2.contains("waiting for input"), "{content2}");
        assert!(!content2.contains("Password:"), "{content2}");
        assert!(content2.contains("[watch: no output for"), "{content2}");
        a.shutdown_jobs();
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn esc_kills_the_command_during_watch() {
        let (mut a, root) = temp_agent("watch-esc");
        a.cfg.watch = true;
        a.cfg.check_interval = 1;
        a.cfg.react = 60;
        a.cfg.stall = 60;
        a.cfg.watch_max = 60;
        let cancel = a.cancel.clone();
        let trigger = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(1500)).await;
            cancel.store(true, Ordering::SeqCst);
        });
        let started = Instant::now();
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({"command": "echo pid=$$; sleep 30", "description": "waiting"}),
        )
        .await;
        trigger.await.unwrap();
        assert!(!err, "{content}");
        assert!(content.contains("[killed by the user]"), "{content}");
        assert!(started.elapsed() >= Duration::from_secs(1));
        assert!(started.elapsed() < Duration::from_secs(6));
        let pid = digits_after(&content, "pid=").expect("pid in output");
        assert!(gone(pid).await, "command must be killed");
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn esc_kills_the_command_during_job_wait() {
        let (mut a, root) = temp_agent("watch-job-esc");
        a.cfg.check_interval = 1;
        a.cfg.watch = false;
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({"command": "echo pid=$$; sleep 30", "description": "job"}),
        )
        .await;
        assert!(!err, "{content}");
        assert!(content.contains("[running "), "{content}");
        let pid = digits_after(&content, "pid=").expect("pid in output");
        a.cfg.watch = true;
        a.cfg.react = 60;
        a.cfg.stall = 60;
        a.cfg.watch_max = 60;
        let cancel = a.cancel.clone();
        let trigger = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(400)).await;
            cancel.store(true, Ordering::SeqCst);
        });
        let (content2, err2) = bash_call(
            &mut a,
            2,
            serde_json::json!({"job": 1, "description": "wait for job"}),
        )
        .await;
        trigger.await.unwrap();
        assert!(!err2, "{content2}");
        assert!(content2.contains("[killed by the user]"), "{content2}");
        assert!(gone(pid).await, "job must be killed");
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn watch_false_returns_at_every_check_interval() {
        let (mut a, root) = temp_agent("watch-off");
        a.cfg.check_interval = 1;
        a.cfg.watch = false;
        let started = Instant::now();
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({"command": "sleep 10", "description": "wait quietly"}),
        )
        .await;
        assert!(!err, "{content}");
        assert!(content.contains("[running "), "{content}");
        assert!(content.contains("job 1"), "{content}");
        assert!(!content.contains("[watch:"), "{content}");
        assert!(started.elapsed() < Duration::from_secs(4));
        a.shutdown_jobs();
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn idle_event_starts_a_harness_turn() {
        let (mut a, root) = temp_agent("wake-turn");
        a.cfg.watch = false;
        a.cfg.check_interval = 60;
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({
                "command": "echo idle-hi; sleep 30",
                "description": "background watcher",
                "background": true,
                "wake_on_output": true
            }),
        )
        .await;
        assert!(!err, "{content}");
        let deadline = Instant::now() + Duration::from_secs(4);
        let turn = loop {
            a.poll_jobs();
            if let Some(turn) = a.take_harness_turn(None) {
                break turn;
            }
            assert!(Instant::now() < deadline, "no idle harness event");
            tokio::time::sleep(Duration::from_millis(100)).await;
        };
        assert!(
            turn.notes.starts_with("[harness] job 1 output:\n"),
            "{}",
            turn.notes
        );
        assert!(turn.notes.contains("idle-hi"), "{}", turn.notes);
        assert!(turn.user.is_none());
        assert!(a.take_harness_turn(None).is_none());

        let (provider, calls) = ScriptedProvider::new(vec![text_reply("resumed by event")]);
        a.provider = Box::new(provider);
        let answer = a.run_harness(turn).await.unwrap();
        assert_eq!(answer, "resumed by event");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        let text = all_text(&calls[0]);
        assert!(text.contains("[harness] job 1 output:"), "{text}");
        assert!(text.contains("idle-hi"), "{text}");
        a.shutdown_jobs();
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn harness_turn_carries_the_user_message_in_the_same_turn() {
        let mut a = agent();
        a.job_notices.push("[harness] job 1 exit 0 after 1s".into());
        let turn = a
            .take_harness_turn(Some("please check it".into()))
            .expect("a harness turn");
        assert_eq!(turn.notes, "[harness] job 1 exit 0 after 1s");
        assert_eq!(
            turn.user.as_ref().map(|user| user.label.as_str()),
            Some("please check it")
        );
        assert!(!a.has_pending_events());
        assert!(a.take_harness_turn(Some("later".into())).is_none());
    }

    #[tokio::test]
    async fn silent_command_finishes_without_a_watch_wake() {
        let (mut a, root) = temp_agent("watch-finish");
        a.cfg.watch = true;
        a.cfg.check_interval = 60;
        a.cfg.react = 1;
        a.cfg.stall = 60;
        a.cfg.watch_max = 60;
        let (content, err) = bash_call(
            &mut a,
            1,
            serde_json::json!({"command": "echo started; sleep 1.5; echo done", "description": "short"}),
        )
        .await;
        assert!(!err, "{content}");
        assert!(content.contains("started"), "{content}");
        assert!(content.contains("done"), "{content}");
        assert!(content.contains("[exit 0,"), "{content}");
        assert!(!content.contains("[watch:"), "{content}");
        assert!(!content.contains("[running "), "{content}");
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn prefetch_is_added_to_new_tasks_but_not_to_harness_wakes() {
        let (mut a, root) = temp_agent("prefetch-turns");
        a.cfg.prefetch = true;
        std::fs::write(a.cwd.join("note.txt"), "hello note\n").unwrap();
        let system_before = a.system.clone();
        let (provider, calls) = ScriptedProvider::new(vec![
            text_reply("one"),
            text_reply("two"),
            text_reply("three"),
            text_reply("four"),
            text_reply("five"),
        ]);
        a.provider = Box::new(provider);

        assert_eq!(a.run("read note.txt".into()).await.unwrap(), "one");
        {
            let calls = calls.lock().unwrap();
            let text = all_text(&calls[0]);
            assert!(text.contains("<context>\n"), "{text}");
            assert!(text.contains("<project_context>"), "{text}");
            assert!(text.contains("root:"), "{text}");
            assert!(text.contains("top level:"), "{text}");
            assert!(text.contains("hello note"), "{text}");
            assert!(text.contains("read note.txt"), "{text}");
        }
        assert_eq!(
            a.system, system_before,
            "the system prompt must stay intact"
        );

        assert_eq!(a.run("next task".into()).await.unwrap(), "two");
        {
            let calls = calls.lock().unwrap();
            let text = all_text(&calls[1]);
            assert!(text.contains("read note.txt"), "history is kept: {text}");
            assert_eq!(
                text.matches("<project_context>").count(),
                1,
                "no mentioned files means no new block: {text}"
            );
            assert!(text.contains("next task"), "{text}");
        }

        assert_eq!(a.run("check note.txt".into()).await.unwrap(), "three");
        {
            let calls = calls.lock().unwrap();
            let text = all_text(&calls[2]);
            assert_eq!(
                text.matches("<project_context>").count(),
                2,
                "mentioned file in a later task adds a block: {text}"
            );
            let last = text.rsplit("<project_context>").next().unwrap();
            assert!(last.contains("hello note"), "{last}");
            assert!(!last.contains("root:"), "{last}");
            assert!(!last.contains("top level:"), "{last}");
        }

        let turn = HarnessTurn {
            notes: "[harness] job 1 exit 0".into(),
            user: None,
        };
        a.run_harness(turn).await.unwrap();
        {
            let calls = calls.lock().unwrap();
            let text = all_text(&calls[3]);
            assert_eq!(text.matches("<project_context>").count(), 2, "{text}");
            assert!(text.contains("[harness] job 1 exit 0"), "{text}");
        }

        a.cfg.prefetch = false;
        a.run("third task".into()).await.unwrap();
        {
            let calls = calls.lock().unwrap();
            let text = all_text(&calls[4]);
            assert_eq!(text.matches("<project_context>").count(), 2, "{text}");
            assert!(text.contains("third task"), "{text}");
        }
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn telemetry_records_each_model_step_and_bash_time() {
        let (mut a, root) = temp_agent("telemetry-steps");
        a.cfg.prefetch = true;
        let (provider, _calls) = ScriptedProvider::new(vec![
            reply(
                vec![Block::ToolUse {
                    id: "tu_1".into(),
                    name: "bash".into(),
                    input: serde_json::json!({"command": "true", "description": "run true"}),
                }],
                "tool_use",
            ),
            text_reply("done"),
        ]);
        a.provider = Box::new(provider);
        assert_eq!(a.run("task".into()).await.unwrap(), "done");

        let records = telemetry::load(&a.session.dir);
        assert_eq!(records.len(), 2);
        assert_eq!((records[0].seq, records[0].turn), (1, 1));
        assert_eq!(records[0].kind, "step");
        assert!(records[0].ok);
        assert!(records[0].prefetch);
        assert_eq!(records[0].tool_calls, 1);
        assert!(records[0].bash_ms.is_some());
        assert_eq!(
            records[0].total_ms,
            records[0].request_ms + records[0].bash_ms.unwrap()
        );
        assert_eq!(records[0].first_delta_ms, None);
        assert_eq!(records[0].reasoning_ms, None);
        assert_eq!(records[0].generation_ms, None);
        assert_eq!(records[0].cache_share, Some(0.0));
        assert_eq!((records[1].seq, records[1].turn), (2, 2));
        assert_eq!(records[1].tool_calls, 0);
        assert_eq!(records[1].bash_ms, None);
        assert_eq!(records[1].total_ms, records[1].request_ms);
        assert!(
            a.session.dir.join(telemetry::FILE).is_file(),
            "telemetry is kept in the session directory"
        );
        assert!(
            !std::fs::read_to_string(a.session.transcript_path())
                .unwrap()
                .contains("total_ms"),
            "telemetry must not enter the model context"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    struct StreamingStub;

    impl Provider for StreamingStub {
        fn complete<'a>(
            &'a self,
            _system: &'a str,
            _tool_description: &'a str,
            _history: &'a [Msg],
            _options: RequestOptions,
            progress: &'a mut dyn FnMut(Progress<'_>),
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Reply>> + 'a>> {
            Box::pin(async move {
                tokio::time::sleep(Duration::from_millis(20)).await;
                progress(Progress::Reasoning("thinking"));
                tokio::time::sleep(Duration::from_millis(20)).await;
                progress(Progress::Reasoning(" more"));
                tokio::time::sleep(Duration::from_millis(20)).await;
                progress(Progress::Text("done"));
                Ok(Reply {
                    blocks: vec![Block::Text("done".into())],
                    stop_reason: Some("end_turn".into()),
                    usage: Usage {
                        input: 30,
                        output: 5,
                        cache_read: 70,
                        cache_write: 0,
                    },
                })
            })
        }
    }

    #[tokio::test]
    async fn telemetry_measures_first_delta_reasoning_and_generation() {
        let (mut a, root) = temp_agent("telemetry-stream");
        a.provider = Box::new(StreamingStub);
        assert_eq!(a.run("task".into()).await.unwrap(), "done");
        let records = telemetry::load(&a.session.dir);
        assert_eq!(records.len(), 1);
        let step = &records[0];
        assert!(step.first_delta_ms.is_some());
        assert!(step.reasoning_ms.is_some());
        assert_eq!(
            step.generation_ms,
            Some(0),
            "one output delta is a real zero"
        );
        assert_eq!(step.cache_share, Some(70.0 / 100.0));
        assert!(step.request_ms >= step.first_delta_ms.unwrap());
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn telemetry_seq_follows_the_current_session_after_switches() {
        let (mut a, root) = temp_agent("telemetry-seq-switch");
        let existing = Session::create_in(&root.join("base"), &a.cwd, "test-model")
            .unwrap()
            .0;
        for seq in 1..=2 {
            telemetry::append(
                &existing.dir,
                &telemetry::Step {
                    seq,
                    kind: "step".into(),
                    ok: true,
                    ..telemetry::Step::default()
                },
            )
            .unwrap();
        }
        let (provider, _calls) = ScriptedProvider::new(vec![
            text_reply("first"),
            text_reply("fresh"),
            text_reply("forked"),
            text_reply("opened"),
        ]);
        a.provider = Box::new(provider);

        assert_eq!(a.run("first".into()).await.unwrap(), "first");
        let original = a.session.dir.clone();
        assert_eq!(telemetry::load(&original).last().unwrap().seq, 1);

        a.new_session().unwrap();
        let fresh = a.session.dir.clone();
        assert_eq!(a.run("fresh".into()).await.unwrap(), "fresh");
        let fresh_records = telemetry::load(&fresh);
        assert_eq!(fresh_records.len(), 1);
        assert_eq!(fresh_records[0].seq, 1, "a new session starts at 1");
        assert_eq!(telemetry::load(&original)[0].seq, 1);

        let forked = a.fork_session().unwrap();
        assert_eq!(a.run("forked".into()).await.unwrap(), "forked");
        let fork_records = telemetry::load(&forked);
        assert_eq!(fork_records.len(), 1);
        assert_eq!(fork_records[0].seq, 1, "a fork starts at 1");

        a.open_session(&existing.dir).unwrap();
        let (provider, _calls) = ScriptedProvider::new(vec![text_reply("opened")]);
        a.provider = Box::new(provider);
        assert_eq!(a.run("opened".into()).await.unwrap(), "opened");
        let opened = telemetry::load(&existing.dir);
        assert_eq!(opened.len(), 3, "open continues the file of the session");
        assert_eq!(opened.last().unwrap().seq, 3);

        let _ = std::fs::remove_dir_all(&original);
        let _ = std::fs::remove_dir_all(&fresh);
        let _ = std::fs::remove_dir_all(&forked);
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn cancelled_request_is_not_recorded_in_telemetry() {
        let (mut a, root) = temp_agent("telemetry-cancel");
        struct SlowProvider;
        impl Provider for SlowProvider {
            fn complete<'a>(
                &'a self,
                _system: &'a str,
                _tool_description: &'a str,
                _history: &'a [Msg],
                _options: RequestOptions,
                _progress: &'a mut dyn FnMut(Progress<'_>),
            ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Reply>> + 'a>>
            {
                Box::pin(async move {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    unreachable!()
                })
            }
        }
        a.provider = Box::new(SlowProvider);
        let outcome = tokio::time::timeout(Duration::from_millis(20), a.run("task".into())).await;
        assert!(outcome.is_err(), "the future must be cancelled");
        assert!(
            telemetry::load(&a.session.dir).is_empty(),
            "a cancelled step is not written"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    fn on_task_history() -> Vec<Msg> {
        vec![
            Msg::user_text(format!("OLD_MARKER {}", "a".repeat(120_000))),
            Msg {
                role: Role::Assistant,
                blocks: vec![Block::Text("old answer".into())],
            },
            Msg::user_text(format!("TAIL_MARKER {}", "b".repeat(120_000))),
            Msg {
                role: Role::Assistant,
                blocks: vec![Block::Text("recent answer".into())],
            },
        ]
    }

    fn set_on_task_context(a: &mut Agent, context: u64, threshold: u64) {
        a.history = on_task_history();
        a.last_context = context;
        a.measured_at = a.history.len();
        a.cfg.autocompact = Some(threshold);
        a.cfg.context_window = 1_000_000;
        a.cfg.compact_on_task_at = 0.75;
    }

    #[tokio::test]
    async fn compact_on_task_is_below_or_equal_at_75_percent_and_runs_above() {
        for (name, context, expected) in
            [("on-task-below", 70_000, 1), ("on-task-exact", 75_000, 1)]
        {
            let (mut a, root) = temp_agent(name);
            set_on_task_context(&mut a, context, 100_000);
            let (provider, calls) = ScriptedProvider::new(vec![text_reply("done")]);
            a.provider = Box::new(provider);
            assert_eq!(a.run("BOUNDARY_TASK".into()).await.unwrap(), "done");
            let calls = calls.lock().unwrap();
            assert_eq!(calls.len(), expected, "{name}");
            assert!(!all_text(&calls[0]).contains("<next-task>"), "{name}");
            drop(calls);
            let _ = std::fs::remove_dir_all(root);
        }

        let (mut a, root) = temp_agent("on-task-above");
        set_on_task_context(&mut a, 75_001, 100_000);
        let (provider, calls) =
            ScriptedProvider::new(vec![text_reply("short summary"), text_reply("done")]);
        a.provider = Box::new(provider);
        assert_eq!(a.run("NEW_TASK_MARKER".into()).await.unwrap(), "done");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 2, "one summary request, then the main one");
        let summary = all_text(&calls[0]);
        assert!(
            summary.contains("<next-task>\nNEW_TASK_MARKER\n</next-task>"),
            "{summary}"
        );
        assert!(summary.contains("OLD_MARKER"), "old history is summarized");
        let main = all_text(&calls[1]);
        assert!(main.contains("short summary"), "{main}");
        assert!(main.contains("TAIL_MARKER"), "{main}");
        assert!(
            !main.contains("OLD_MARKER"),
            "old history was summarized away"
        );
        assert_eq!(main.matches("NEW_TASK_MARKER").count(), 1, "{main}");
        assert_eq!(
            compaction::text(calls[1].last().unwrap()),
            "NEW_TASK_MARKER"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn compact_on_task_needs_user_finished_work_and_autocompact() {
        // Harness wake without a user message does not compact.
        let (mut a, root) = temp_agent("on-task-harness-no-user");
        set_on_task_context(&mut a, 80_000, 100_000);
        let (provider, calls) = ScriptedProvider::new(vec![text_reply("done")]);
        a.provider = Box::new(provider);
        let turn = HarnessTurn {
            notes: "[harness] job 1 exit 0".into(),
            user: None,
        };
        assert_eq!(a.run_harness(turn).await.unwrap(), "done");
        {
            let calls = calls.lock().unwrap();
            assert_eq!(calls.len(), 1);
            assert!(!all_text(&calls[0]).contains("<next-task>"));
        }
        let _ = std::fs::remove_dir_all(root);

        // Harness wake carrying a user message does compact.
        let (mut a, root) = temp_agent("on-task-harness-user");
        set_on_task_context(&mut a, 80_000, 100_000);
        let (provider, calls) =
            ScriptedProvider::new(vec![text_reply("short summary"), text_reply("done")]);
        a.provider = Box::new(provider);
        let turn = HarnessTurn {
            notes: "[harness] job 1 exit 0".into(),
            user: Some(UserMessage::text("HARNESS_USER_TASK")),
        };
        assert_eq!(a.run_harness(turn).await.unwrap(), "done");
        {
            let calls = calls.lock().unwrap();
            assert_eq!(calls.len(), 2);
            let summary = all_text(&calls[0]);
            let start = summary.find("<next-task>\n").unwrap() + "<next-task>\n".len();
            let end = summary[start..].find("\n</next-task>").unwrap() + start;
            assert_eq!(&summary[start..end], "HARNESS_USER_TASK");
            assert_eq!(all_text(&calls[1]).matches("HARNESS_USER_TASK").count(), 1);
        }
        let _ = std::fs::remove_dir_all(root);

        // An interrupted previous turn does not count as finished work.
        let (mut a, root) = temp_agent("on-task-interrupted");
        set_on_task_context(&mut a, 80_000, 100_000);
        a.history.push(Msg {
            role: Role::Assistant,
            blocks: vec![Block::ToolUse {
                id: "tu_1".into(),
                name: "bash".into(),
                input: serde_json::json!({"command": "sleep 100"}),
            }],
        });
        a.measured_at = a.history.len();
        a.interrupt_turn();
        let (provider, calls) = ScriptedProvider::new(vec![text_reply("done")]);
        a.provider = Box::new(provider);
        assert_eq!(a.run("AFTER_INTERRUPT".into()).await.unwrap(), "done");
        {
            let calls = calls.lock().unwrap();
            assert_eq!(calls.len(), 1);
            assert!(!all_text(&calls[0]).contains("<next-task>"));
        }
        let _ = std::fs::remove_dir_all(root);

        // Empty history does not compact.
        let (mut a, root) = temp_agent("on-task-empty");
        a.last_context = 80_000;
        a.measured_at = 0;
        a.cfg.autocompact = Some(100_000);
        a.cfg.context_window = 1_000_000;
        let (provider, calls) = ScriptedProvider::new(vec![text_reply("done")]);
        a.provider = Box::new(provider);
        assert_eq!(a.run("EMPTY_HISTORY_TASK".into()).await.unwrap(), "done");
        {
            let calls = calls.lock().unwrap();
            assert_eq!(calls.len(), 1);
            assert!(!all_text(&calls[0]).contains("<next-task>"));
        }
        let _ = std::fs::remove_dir_all(root);

        // autocompact = off disables the on-task rule too.
        let (mut a, root) = temp_agent("on-task-autocompact-off");
        set_on_task_context(&mut a, 150_000, 100_000);
        a.cfg.autocompact = None;
        a.cfg.context_window = 1_000_000;
        let (provider, calls) = ScriptedProvider::new(vec![text_reply("done")]);
        a.provider = Box::new(provider);
        assert_eq!(a.run("OFF_TASK".into()).await.unwrap(), "done");
        {
            let calls = calls.lock().unwrap();
            assert_eq!(calls.len(), 1);
            assert!(!all_text(&calls[0]).contains("<next-task>"));
        }
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn compact_on_task_puts_the_task_in_the_history_and_split_parts() {
        let (mut a, root) = temp_agent("on-task-split");
        a.history = vec![
            Msg::user_text(format!("OLD_TASK_MARKER {}", "o".repeat(1000))),
            Msg {
                role: Role::Assistant,
                blocks: vec![Block::Text("old answer".into())],
            },
            Msg::user_text(format!("CURRENT_TASK_MARKER {}", "c".repeat(1000))),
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
                    n: 1,
                    content: "result ".repeat(200),
                    is_error: false,
                }],
            },
            Msg {
                role: Role::Assistant,
                blocks: vec![Block::Text(format!(
                    "CURRENT_ANSWER {}",
                    "x".repeat(120_000)
                ))],
            },
        ];
        a.last_context = 80_000;
        a.measured_at = a.history.len();
        a.cfg.autocompact = Some(100_000);
        a.cfg.context_window = 1_000_000;
        let (provider, calls) = ScriptedProvider::new(vec![
            text_reply("history summary"),
            text_reply("prefix summary"),
            text_reply("done"),
        ]);
        a.provider = Box::new(provider);
        assert_eq!(a.run("SPLIT_NEW_TASK".into()).await.unwrap(), "done");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 3, "history summary, split summary, main");
        let first = compaction::text(&calls[0][0]);
        let second = compaction::text(&calls[1][0]);
        assert!(
            first.contains("<conversation>\n[User]: OLD_TASK_MARKER"),
            "{first}"
        );
        assert!(second.contains("CURRENT_TASK_MARKER"), "{second}");
        assert!(
            first.contains("<next-task>\nSPLIT_NEW_TASK\n</next-task>"),
            "{first}"
        );
        assert!(
            second.contains("<next-task>\nSPLIT_NEW_TASK\n</next-task>"),
            "{second}"
        );
        assert!(first.ends_with(compaction::FORMAT), "{first}");
        assert!(second.ends_with(compaction::SPLIT_FORMAT), "{second}");
        let main = all_text(&calls[2]);
        assert!(main.contains("history summary") && main.contains("prefix summary"));
        assert_eq!(main.matches("SPLIT_NEW_TASK").count(), 1, "{main}");
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn compact_on_task_error_keeps_full_history_and_does_not_repeat() {
        let (mut a, root) = temp_agent("on-task-error");
        set_on_task_context(&mut a, 80_000, 100_000);
        let (provider, calls) = ScriptedProvider::new(vec![
            Err("OpenAI returned 400: bad request".into()),
            text_reply("done"),
        ]);
        a.provider = Box::new(provider);
        assert_eq!(a.run("ERROR_TASK".into()).await.unwrap(), "done");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 2, "the failed summary is not retried");
        let main = all_text(&calls[1]);
        assert!(
            main.contains("OLD_MARKER") && main.contains("TAIL_MARKER"),
            "{main}"
        );
        assert!(main.contains("ERROR_TASK"), "{main}");
        assert!(!main.contains("<summary>"), "{main}");
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn failed_on_task_compact_still_runs_standard_compact_above_the_full_threshold() {
        let (mut a, root) = temp_agent("on-task-error-over");
        set_on_task_context(&mut a, 120_000, 100_000);
        let (provider, calls) = ScriptedProvider::new(vec![
            Err("network down".into()),
            text_reply("standard summary"),
            text_reply("done"),
        ]);
        a.provider = Box::new(provider);
        assert_eq!(a.run("OVER_TASK".into()).await.unwrap(), "done");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 3);
        assert!(all_text(&calls[0]).contains("<next-task>\nOVER_TASK\n</next-task>"));
        let standard = all_text(&calls[1]);
        assert!(!standard.contains("<next-task>"), "{standard}");
        assert!(standard.contains("OLD_MARKER"), "{standard}");
        assert!(all_text(&calls[2]).contains("standard summary"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn compact_on_task_uses_only_the_users_text() {
        let (mut a, root) = temp_agent("on-task-text");
        set_on_task_context(&mut a, 80_000, 100_000);
        a.cfg.prefetch = true;
        std::fs::write(a.cwd.join("note.txt"), "hello note\n").unwrap();
        let (provider, calls) =
            ScriptedProvider::new(vec![text_reply("short summary"), text_reply("done")]);
        a.provider = Box::new(provider);
        let message = UserMessage {
            label: "inspect note.txt TASK_TEXT".into(),
            blocks: vec![
                Block::Text("inspect note.txt TASK_TEXT".into()),
                Block::Image {
                    media_type: "image/png".into(),
                    data: "SECRET_IMAGE_DATA".into(),
                },
            ],
        };
        assert_eq!(a.run_user(message).await.unwrap(), "done");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        let summary = all_text(&calls[0]);
        assert!(!summary.contains("<project_context>"), "{summary}");
        assert!(!summary.contains("<context>"), "{summary}");
        assert!(!summary.contains("SECRET_IMAGE_DATA"));
        let start = summary.find("<next-task>\n").unwrap() + "<next-task>\n".len();
        let end = summary[start..].find("\n</next-task>").unwrap() + start;
        assert_eq!(&summary[start..end], "inspect note.txt TASK_TEXT");
        let main = all_text(&calls[1]);
        assert!(main.contains("<project_context>"), "{main}");
        assert!(main.contains("hello note"), "{main}");
        let last = calls[1].last().unwrap();
        let last_text = compaction::text(last);
        assert!(
            last_text.ends_with("inspect note.txt TASK_TEXT"),
            "{last_text}"
        );
        assert!(last.blocks.iter().any(
            |block| matches!(block, Block::Image { data, .. } if data == "SECRET_IMAGE_DATA")
        ));
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn escaping_compact_on_task_keeps_the_message_and_history() {
        let (mut a, root) = temp_agent("on-task-escape");
        set_on_task_context(&mut a, 80_000, 100_000);
        struct PendingProvider;
        impl Provider for PendingProvider {
            fn complete<'a>(
                &'a self,
                _system: &'a str,
                _tool_description: &'a str,
                _history: &'a [Msg],
                _options: RequestOptions,
                _progress: &'a mut dyn FnMut(Progress<'_>),
            ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Reply>> + 'a>>
            {
                Box::pin(async {
                    std::future::pending::<()>().await;
                    unreachable!()
                })
            }
        }
        a.provider = Box::new(PendingProvider);
        let outcome =
            tokio::time::timeout(Duration::from_millis(50), a.run("ESCAPED_TASK".into())).await;
        assert!(outcome.is_err(), "the turn was interrupted");
        let len = a.history.len();
        let last = a.history.last().unwrap();
        assert_eq!(last.role, Role::User);
        assert_eq!(compaction::text(last), "ESCAPED_TASK");
        assert!(
            !a.history
                .iter()
                .any(|m| compaction::is_summary_message(&compaction::text(m)))
        );
        a.interrupt_turn();
        assert_eq!(
            a.history.len(),
            len,
            "interrupting leaves the message in place"
        );
        let saved = session::load_transcript(&a.session.dir).unwrap();
        assert_eq!(saved.len(), len);
        assert_eq!(compaction::text(saved.last().unwrap()), "ESCAPED_TASK");
        let _ = std::fs::remove_dir_all(root);
    }

    fn set_on_task_limit(a: &mut Agent, context: u64, threshold: u64) {
        a.last_context = context;
        a.measured_at = a.history.len();
        a.cfg.autocompact = Some(threshold);
        a.cfg.context_window = 1_000_000;
        a.cfg.compact_on_task_at = 0.75;
    }

    struct HangingProvider;

    impl Provider for HangingProvider {
        fn complete<'a>(
            &'a self,
            _system: &'a str,
            _tool_description: &'a str,
            _history: &'a [Msg],
            _options: RequestOptions,
            _progress: &'a mut dyn FnMut(Progress<'_>),
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Reply>> + 'a>> {
            Box::pin(async {
                std::future::pending::<()>().await;
                unreachable!()
            })
        }
    }

    fn reload_agent(a: &Agent) -> Agent {
        let loaded = session::load_transcript(&a.session.dir).unwrap();
        let meta = session::load_meta(&a.session.dir).unwrap();
        let cfg = a.cfg.clone();
        let session = Session {
            dir: a.session.dir.clone(),
        };
        let cwd = a.cwd.clone();
        Agent::resume(
            cfg,
            reqwest::Client::new(),
            session,
            cwd,
            meta,
            loaded,
            Box::new(crate::events::Null),
        )
        .unwrap()
    }

    async fn completed_run(a: &mut Agent) {
        let answer = format!("old answer {}", "a".repeat(100_000));
        let (provider, _calls) = ScriptedProvider::new(vec![text_reply(&answer)]);
        a.provider = Box::new(provider);
        assert_eq!(a.run("OLD_TASK".into()).await.unwrap(), answer);
    }

    async fn cancelled_harness_turn(a: &mut Agent, turn: HarnessTurn) {
        a.provider = Box::new(HangingProvider);
        let outcome = tokio::time::timeout(Duration::from_millis(30), a.run_harness(turn)).await;
        assert!(outcome.is_err(), "the harness turn was cancelled");
        a.interrupt_turn();
    }

    async fn assert_next_task_does_not_compact(a: &mut Agent, task: &str, name: &str) {
        let (provider, calls) = ScriptedProvider::new(vec![
            text_reply("next answer"),
            text_reply("SUMMARY_MUST_NOT_RUN"),
        ]);
        a.provider = Box::new(provider);
        assert_eq!(a.run(task.into()).await.unwrap(), "next answer", "{name}");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1, "{name}: the unfinished work was compacted");
        assert!(!all_text(&calls[0]).contains("<next-task>"), "{name}");
    }

    #[tokio::test]
    async fn interrupted_harness_turn_is_not_finished_work_even_after_reload() {
        for (name, user) in [
            (
                "fix-harness-user",
                Some(UserMessage::text("INTERRUPTED_USER_TASK")),
            ),
            ("fix-harness-no-user", None),
        ] {
            let (mut a, root) = temp_agent(name);
            completed_run(&mut a).await;
            cancelled_harness_turn(
                &mut a,
                HarnessTurn {
                    notes: "[harness] job 1 exit 0".into(),
                    user,
                },
            )
            .await;
            set_on_task_limit(&mut a, 80_000, 100_000);
            a.save_meta_only();
            let mut reloaded = reload_agent(&a);
            assert_next_task_does_not_compact(&mut a, "AFTER_INTERRUPT", name).await;
            assert_next_task_does_not_compact(
                &mut reloaded,
                "AFTER_RELOAD",
                &format!("{name}-reload"),
            )
            .await;
            let _ = std::fs::remove_dir_all(root);
        }
    }

    #[tokio::test]
    async fn harness_provider_error_is_not_finished_work_even_after_reload() {
        for (name, user) in [
            (
                "fix-harness-error-user",
                Some(UserMessage::text("ERROR_USER_TASK")),
            ),
            ("fix-harness-error-no-user", None),
        ] {
            let (mut a, root) = temp_agent(name);
            completed_run(&mut a).await;
            let (provider, _calls) = ScriptedProvider::new(vec![Err("provider is down".into())]);
            a.provider = Box::new(provider);
            let turn = HarnessTurn {
                notes: "[harness] job 1 exit 0".into(),
                user,
            };
            let error = a.run_harness(turn).await.unwrap_err();
            assert!(format!("{error:#}").contains("provider is down"), "{name}");
            set_on_task_limit(&mut a, 80_000, 100_000);
            a.save_meta_only();
            let mut reloaded = reload_agent(&a);
            assert_next_task_does_not_compact(&mut a, "AFTER_ERROR", name).await;
            assert_next_task_does_not_compact(
                &mut reloaded,
                "AFTER_RELOAD",
                &format!("{name}-reload"),
            )
            .await;
            let _ = std::fs::remove_dir_all(root);
        }
    }

    #[tokio::test]
    async fn finished_turn_with_meter_and_note_still_compacts() {
        let (mut a, root) = temp_agent("fix-finished-meter-note");
        let answer = format!("old answer {}", "a".repeat(100_000));
        let (provider, _calls) = ScriptedProvider::new(vec![text_reply(&answer)]);
        a.provider = Box::new(provider);
        let turn = HarnessTurn {
            notes: "[harness] job 1 exit 0".into(),
            user: Some(UserMessage::text("OLD_HARNESS_TASK")),
        };
        assert_eq!(a.run_harness(turn).await.unwrap(), answer);
        assert!(
            a.history
                .iter()
                .any(|msg| compaction::text(msg).starts_with("[harness] turn "))
        );
        set_on_task_limit(&mut a, 80_000, 100_000);
        a.note("[harness] job 2 exit 0");
        a.flush_notes();
        let (provider, calls) =
            ScriptedProvider::new(vec![text_reply("short summary"), text_reply("done")]);
        a.provider = Box::new(provider);
        assert_eq!(a.run("NEXT_TASK".into()).await.unwrap(), "done");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 2, "the finished work must be compacted");
        assert!(
            all_text(&calls[0]).contains("<next-task>\nNEXT_TASK\n</next-task>"),
            "{}",
            all_text(&calls[0])
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn standard_compact_prompt_has_no_next_task_block() {
        let (mut a, root) = temp_agent("standard-compact-prompt");
        a.history = on_task_history();
        a.cfg.autocompact = Some(1);
        let (provider, calls) = ScriptedProvider::new(vec![text_reply("short summary")]);
        a.provider = Box::new(provider);
        assert!(a.compact_context(false).await.unwrap());
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        let prompt = compaction::text(&calls[0][0]);
        assert!(!prompt.contains("<next-task>"), "{prompt}");
        assert!(prompt.ends_with(compaction::FORMAT), "{prompt}");
        let _ = std::fs::remove_dir_all(root);
    }

    pub(crate) fn agent_with_replies(name: &str, replies: &[&str]) -> (Agent, PathBuf) {
        let (mut a, root) = temp_agent(name);
        let steps = replies.iter().map(|text| text_reply(text)).collect();
        let (provider, _calls) = ScriptedProvider::new(steps);
        a.provider = Box::new(provider);
        (a, root)
    }
}
