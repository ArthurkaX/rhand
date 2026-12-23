use super::*;

fn agent() -> Agent {
    use crate::runtime::clock::{Clock, ManualClock};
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
        started: ManualClock::new().now(),
        cancel: Arc::new(AtomicBool::new(false)),
        steer: Arc::new(SteerSignal::default()),
        inbox: Inbox::default(),
        sink: Arc::new(Mutex::new(Box::new(crate::runtime::events::Null))),
        notes: Vec::new(),
        snap_warned: false,
        transcript_sha: String::new(),
        saved_len: 0,
        edited_pending: false,
        compact_retry_at: None,
        telemetry_seq: 0,
        last_prefix: None,
        last_request_prompt: None,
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
                cache_read_known: true,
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
    let root = std::env::temp_dir()
        .join("rhand-tests/agent-tests")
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
            cache_read_known: true,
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
    tokio::task::spawn_blocking(move || crate::runtime::bash::wait_pid_gone(pid))
        .await
        .unwrap_or(false)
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
            tokio::task::yield_now().await;
            progress(Progress::Reasoning("thinking"));
            tokio::task::yield_now().await;
            progress(Progress::Reasoning(" more"));
            tokio::task::yield_now().await;
            progress(Progress::Text("done"));
            Ok(Reply {
                blocks: vec![Block::Text("done".into())],
                stop_reason: Some("end_turn".into()),
                usage: Usage {
                    input: 30,
                    output: 5,
                    cache_read: 70,
                    cache_write: 0,
                    cache_read_known: true,
                },
            })
        })
    }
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
        None,
        reqwest::Client::new(),
        session,
        cwd,
        meta,
        loaded,
        Box::new(crate::runtime::events::Null),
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
    let mut running = Box::pin(a.run_harness(turn));
    let outcome = tokio::select! {
        biased;
        out = &mut running => Some(out),
        _ = tokio::task::yield_now() => None,
    };
    assert!(outcome.is_none(), "the harness turn was cancelled");
    drop(running);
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

pub(crate) fn agent_with_replies(name: &str, replies: &[&str]) -> (Agent, PathBuf) {
    let (mut a, root) = temp_agent(name);
    let steps = replies.iter().map(|text| text_reply(text)).collect();
    let (provider, _calls) = ScriptedProvider::new(steps);
    a.provider = Box::new(provider);
    (a, root)
}

mod compaction;
mod history;
mod jobs;
mod sessions;
mod steer;
mod telemetry;
mod turns;
