//! The headless agent loop: model ↔ one bash tool.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::Value;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::compaction::{self, Pinned, Prepared, Settings};
use crate::config::{self, Autocompact, Config, EFFORTS, ProviderKind};
use crate::history::{Block, Msg, Role, est_msg_tokens, est_tokens};
use crate::llm::provider::{self, Progress, Provider, Reply, RequestOptions, ToolChoice, Usage};
use crate::llm::providers;
use crate::prefetch;
use crate::runtime::bash::{self, Detached};
use crate::runtime::events::{Event, Meter, Sink, ToolResult};
use crate::runtime::watch;
use crate::session::{self, Meta, Session};
use crate::snapshots::Snapshots;
use crate::telemetry::{self, DeltaKind, StreamMetrics};
use crate::util::text;

mod inference;
mod jobs;
mod sessions;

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
    /// Local image path to show in the interface with this result.
    image: Option<String>,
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

/// The agent's effective settings for the interface: what `/model`, `/effort`,
/// `/autocompact` and the config layers resolved for the current session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeSettings {
    pub model: String,
    pub effort: Option<String>,
    pub autocompact: Option<u64>,
    pub window: u64,
    pub check_interval: u64,
    pub watch: bool,
    pub react: u64,
    pub stall: u64,
}

/// The signal behind Ctrl+Enter steering: the terminal loop raises it while
/// the agent's turn future is running, and the agent notices it at its next
/// await point (provider stream, bash wait, or between steps).
#[derive(Default)]
pub struct SteerSignal {
    requested: AtomicBool,
    notify: tokio::sync::Notify,
}

impl SteerSignal {
    pub fn requested(&self) -> bool {
        self.requested.load(Ordering::SeqCst)
    }

    pub fn reset(&self) {
        self.requested.store(false, Ordering::SeqCst);
    }
}

/// A cheap handle the interface keeps to raise and reset the steer signal.
#[derive(Clone)]
pub struct SteerHandle(Arc<SteerSignal>);

impl SteerHandle {
    pub fn request(&self) {
        self.0.requested.store(true, Ordering::SeqCst);
        self.0.notify.notify_one();
    }

    pub fn reset(&self) {
        self.0.requested.store(false, Ordering::SeqCst);
    }

    pub fn requested(&self) -> bool {
        self.0.requested()
    }

    async fn wait(&self) {
        loop {
            if self.requested() {
                return;
            }
            self.0.notify.notified().await;
        }
    }
}

/// How long a running command may still hold back a message that is waiting.
const DELIVERY_GRACE: Duration = Duration::from_secs(5);

/// Messages typed while the model works, shared by the interface and the agent.
/// The agent takes them before its next request; what is left when the turn ends
/// starts the next one.
#[derive(Clone, Default)]
pub struct Inbox(Arc<Mutex<VecDeque<(UserMessage, Instant)>>>);

impl Inbox {
    fn lock(&self) -> std::sync::MutexGuard<'_, VecDeque<(UserMessage, Instant)>> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn push_back(&self, message: UserMessage) {
        self.lock().push_back((message, Instant::now()));
    }

    pub fn pop_front(&self) -> Option<UserMessage> {
        self.lock().pop_front().map(|(message, _)| message)
    }

    pub fn pop_back(&self) -> Option<UserMessage> {
        self.lock().pop_back().map(|(message, _)| message)
    }

    pub fn clear(&self) {
        self.lock().clear();
    }

    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// The first `count` messages as the interface shows them.
    pub fn labels(&self, count: usize) -> Vec<String> {
        let queue = self.lock();
        queue
            .iter()
            .take(count)
            .map(|(message, _)| message.label.clone())
            .collect()
    }

    fn take_all(&self) -> Vec<UserMessage> {
        self.lock().drain(..).map(|(message, _)| message).collect()
    }

    /// A message is waiting and the wait that began at `since` had its grace.
    fn overdue(&self, since: Instant) -> bool {
        self.lock()
            .front()
            .is_some_and(|(_, at)| since.max(*at).elapsed() >= DELIVERY_GRACE)
    }
}

/// A turn started by harness events, optionally together with a user message.
#[derive(Clone, Debug)]
pub struct HarnessTurn {
    pub notes: String,
    pub user: Option<UserMessage>,
}

/// How a turn ended: with its final answer or interrupted by steering.
#[derive(Debug, PartialEq, Eq)]
pub enum TurnResult {
    Answer(String),
    Steered,
}

impl TurnResult {
    fn into_answer(self) -> Result<String> {
        match self {
            Self::Answer(answer) => Ok(answer),
            Self::Steered => Err(anyhow::anyhow!(
                "the turn was interrupted by Ctrl+Enter steering"
            )),
        }
    }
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
    /// Set by Ctrl+Enter to interrupt the turn and hand over one queued message.
    steer: Arc<SteerSignal>,
    /// Messages waiting for the next request of the running turn.
    inbox: Inbox,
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
    /// After a failed compaction, the context size at which to try again.
    compact_retry_at: Option<u64>,
    /// Last sequence number written to `telemetry.jsonl`.
    telemetry_seq: u32,
    /// Prefix hashes and seq of the last recorded request, for local comparison.
    last_prefix: Option<(u32, telemetry::Prefix)>,
    /// Full prompt tokens of the previous request, for the reuse share.
    last_request_prompt: Option<u64>,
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

    /// Resets the in-memory comparison baseline after a session switch.
    pub(super) fn reset_telemetry_baseline(&mut self) {
        self.last_prefix = None;
        self.last_request_prompt = previous_request_prompt(&self.session.dir);
    }

    pub fn new(
        cfg: Config,
        source: Option<config::Source>,
        client: reqwest::Client,
        session: Session,
        cwd: PathBuf,
        sink: Box<dyn Sink>,
    ) -> Result<Self> {
        let meta = Meta::fresh(session.id(), &cwd, &cfg.model);
        Self::build(cfg, source, client, session, cwd, meta, Vec::new(), sink)
    }

    /// A session read from disk: its history, title and counters carry over.
    pub fn resume(
        cfg: Config,
        source: Option<config::Source>,
        client: reqwest::Client,
        session: Session,
        cwd: PathBuf,
        meta: Meta,
        history: Vec<Msg>,
        sink: Box<dyn Sink>,
    ) -> Result<Self> {
        Self::build(cfg, source, client, session, cwd, meta, history, sink)
    }

    fn build(
        cfg: Config,
        source: Option<config::Source>,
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
        let last_request_prompt = previous_request_prompt(&session.dir);
        let mut agent = Self {
            cfg,
            source,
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
            steer: Arc::new(SteerSignal::default()),
            inbox: Inbox::default(),
            sink: Arc::new(Mutex::new(sink)),
            notes: Vec::new(),
            snap_warned: false,
            transcript_sha,
            saved_len,
            edited_pending,
            compact_retry_at: None,
            telemetry_seq,
            last_prefix: None,
            last_request_prompt,
            #[cfg(test)]
            test_events_after_turn: 0,
        };
        // Resuming marks the session as the newest and records the model in use.
        agent.persist();
        Ok(agent)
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

    /// Context size at which batch archival pruning runs inside a task.
    fn prune_trigger_limit(&self) -> Option<f64> {
        let settings = self.compaction_settings();
        if !settings.enabled {
            return None;
        }
        let window = (self.cfg.context_window > 0).then_some(self.cfg.context_window);
        let limit = compaction::threshold(window, &settings)?;
        Some(limit as f64 * compaction::PRUNE_TRIGGER_RATIO)
    }

    /// Durably writes a tool result's original content to `<session>/output/`
    /// without ever overwriting an existing full log.
    fn archive_tool_output(&self, n: u32, content: &str) -> Result<PathBuf> {
        use std::io::Write;
        let dir = self.session.dir.join("output");
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        let primary = dir.join(format!("{n:03}.txt"));
        let mut attempt = 0u32;
        loop {
            let candidate = if attempt == 0 {
                primary.clone()
            } else {
                dir.join(format!("{n:03}.archived-{attempt}.txt"))
            };
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(mut file) => {
                    file.write_all(content.as_bytes())
                        .with_context(|| format!("writing {}", candidate.display()))?;
                    file.sync_all()
                        .with_context(|| format!("syncing {}", candidate.display()))?;
                    return Ok(candidate);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    attempt += 1;
                }
                Err(e) => {
                    return Err(e).with_context(|| format!("creating {}", candidate.display()));
                }
            }
        }
    }

    /// Batch-archives old successful `ToolResult` blocks when context reaches 65%
    /// of the effective autocompact budget and net savings are at least 25%.
    /// Leaves `self.history` completely untouched if savings are too small or any
    /// archive write fails.
    pub(super) fn prune_tool_results(&mut self) -> bool {
        let Some(trigger) = self.prune_trigger_limit() else {
            return false;
        };
        let before = self.context_tokens();
        if (before as f64) < trigger {
            return false;
        }
        let candidates = compaction::prune_candidates(
            &self.history,
            compaction::PRUNE_TAIL_TOKENS,
            compaction::PRUNE_MIN_RESULT_TOKENS,
        );
        if candidates.is_empty() {
            return false;
        }
        // Estimate net savings before touching disk.
        let estimated_stub_tokens = 200u64;
        let est_saved: u64 = candidates
            .iter()
            .map(|c| c.tokens.saturating_sub(estimated_stub_tokens))
            .sum();
        if (est_saved as f64) < (before as f64) * compaction::PRUNE_MIN_SAVINGS_RATIO {
            return false;
        }

        // Durably archive all originals first.
        let mut replacements: Vec<(usize, usize, String)> = Vec::with_capacity(candidates.len());
        let mut saved: u64 = 0;
        for cand in &candidates {
            let content = match &self.history[cand.msg_index].blocks[cand.block_index] {
                Block::ToolResult { content, .. } => content.clone(),
                _ => continue,
            };
            let path = match self.archive_tool_output(cand.n, &content) {
                Ok(path) => path,
                Err(e) => {
                    self.emit(Event::Notice(format!(
                        "tool-output archival failed; history unchanged: {e:#}"
                    )));
                    return false;
                }
            };
            let stub = compaction::archived_stub(&path, &content, cand.tokens);
            let new_tokens = est_tokens(&stub);
            saved = saved.saturating_add(cand.tokens.saturating_sub(new_tokens));
            replacements.push((cand.msg_index, cand.block_index, stub));
        }

        if (saved as f64) < (before as f64) * compaction::PRUNE_MIN_SAVINGS_RATIO {
            return false;
        }

        let count = replacements.len() as u32;
        for (msg_index, block_index, stub) in replacements {
            if let Block::ToolResult { content, .. } =
                &mut self.history[msg_index].blocks[block_index]
            {
                *content = stub;
            }
        }
        self.last_context = 0;
        self.measured_at = 0;
        let after = self.context_tokens();
        self.persist();
        self.record_rewrite("prune", before, after, count);
        self.emit(Event::Notice(format!(
            "archived {count} old tool outputs: {before} → {after} tokens ({saved} saved)"
        )));
        true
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

    /// The first unused `compaction-NNNN.json` of the session.
    fn next_archive_path(&self) -> PathBuf {
        let mut n = 1u32;
        loop {
            let candidate = self.session.dir.join(format!("compaction-{n:04}.json"));
            if !candidate.exists() {
                return candidate;
            }
            n += 1;
        }
    }

    fn archive_history(&self, path: &std::path::Path) -> Result<()> {
        let bytes = session::serialize_transcript(&self.session.dir, &self.history)?;
        std::fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))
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
        if !force {
            let Some(limit) = limit.filter(|limit| before > *limit) else {
                self.compact_retry_at = None;
                return Ok(false);
            };
            if self.compact_retry_at.is_some_and(|at| before < at) {
                return Ok(false);
            }
            // Until this attempt succeeds, wait for the context to grow before another.
            self.compact_retry_at = Some(before + limit / compaction::RETRY_GROWTH_DIVISOR);
        }
        let prepared = if next_task.is_some() {
            compaction::prepare_on_task(&self.history, compaction::ON_TASK_KEEP_TOKENS)
        } else {
            compaction::prepare(&self.history, settings.keep_recent_tokens)
        };
        let Some(prepared) = prepared else {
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
        let docs = compaction::task_docs(&self.history);
        let (mut pinned, previous) = Pinned::split(&previous);
        pinned.collect(&history);
        pinned.collect(&prefix);
        let (kept_summary, requests) = compaction::plan(previous, history, prefix);
        let mut parts: Vec<String> = kept_summary.into_iter().collect();

        for (messages, previous, part) in requests {
            let content = compaction::prompt(&messages, &previous, part, next_task, &docs);
            let user = Msg::user_text(content);
            let request_tokens = est_tokens(compaction::SYSTEM) + est_msg_tokens(&user);
            let Some(cap) = compaction::summary_cap(self.cfg.max_tokens, window, request_tokens)
            else {
                self.compaction_failed("not enough context space to generate a summary");
                return Ok(false);
            };
            let sink = Arc::clone(&self.sink);
            let started = Instant::now();
            let mut recorder = telemetry::Recorder::new();
            let options =
                RequestOptions::summary(cap).with_effort(self.cfg.compact_effort.as_deref());
            let prefix = self.provider.request_prefix(
                compaction::SYSTEM,
                "",
                std::slice::from_ref(&user),
                &options,
            );
            let reply = self
                .provider
                .complete(
                    compaction::SYSTEM,
                    "",
                    std::slice::from_ref(&user),
                    options,
                    &mut |event: Progress<'_>| {
                        let mut sink = match sink.lock() {
                            Ok(sink) => sink,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        // The summary itself is not streamed into the feed.
                        match event {
                            Progress::Text(_) => {
                                recorder.observe(DeltaKind::Output, started.elapsed());
                            }
                            Progress::Reasoning(piece) => {
                                if !piece.is_empty() {
                                    recorder.observe(DeltaKind::Reasoning, started.elapsed());
                                }
                            }
                            Progress::ToolCall => {
                                recorder.observe(DeltaKind::Output, started.elapsed());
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
            let metrics = recorder.finish(started.elapsed());
            match &reply {
                Ok(reply) => self.record_telemetry(
                    "compaction",
                    self.turns_done,
                    &metrics,
                    reply.usage,
                    true,
                    None,
                    0,
                    Some(&prefix),
                    match reply.stop_reason.as_deref() {
                        Some("refusal") => Some("model refused".into()),
                        Some("content_filter") => Some("content filter".into()),
                        _ => None,
                    },
                ),
                Err(e) => self.record_telemetry(
                    "compaction",
                    self.turns_done,
                    &metrics,
                    Usage::default(),
                    false,
                    None,
                    0,
                    Some(&prefix),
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
                        Some(
                            "max_tokens"
                                | "refusal"
                                | "content_filter"
                                | "model_context_window_exceeded"
                        )
                    );
                    if summary.is_empty() || calls || incomplete {
                        self.save_meta_only();
                        self.compaction_failed(
                            "the summary was empty, incomplete, refused, filtered, or contained tool calls",
                        );
                        return Ok(false);
                    }
                    parts.push(format!("{}{summary}", part.heading()));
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
            self.compact_retry_at = None;
            self.compaction_failed("the transcript changed while summarizing; kept the edit");
            return Ok(false);
        }
        let archive = self.next_archive_path();
        let replacement: Vec<Msg> = std::iter::once(Msg::user_text(format!(
            "{}{}{}{}",
            compaction::PREFIX,
            pinned.render(&archive),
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
        if let Err(e) = self.archive_history(&archive) {
            self.compaction_failed(format!("could not archive the old history: {e:#}"));
            return Ok(false);
        }
        self.history = replacement;
        self.compact_retry_at = None;
        self.last_context = 0;
        self.measured_at = 0;
        self.edited_pending = true;
        let after = self.context_tokens();
        self.persist();
        self.record_rewrite("compacted", before, after, 0);
        self.emit(Event::Compacted { before, after });
        Ok(true)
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

/// Full prompt size of the last recorded request, so reuse works across resumes.
/// The per-message prefix array is not persisted, so local comparison starts
/// fresh in memory after a resume/session switch.
fn previous_request_prompt(dir: &std::path::Path) -> Option<u64> {
    let last = telemetry::load(dir).into_iter().last()?;
    let prompt = last.usage.prompt();
    (prompt > 0).then_some(prompt)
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
pub(crate) mod tests;
