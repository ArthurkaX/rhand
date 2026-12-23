//! `rh-viz` — a small read-only web monitor for the context of `rh` sessions.
//!
//! Serves one embedded page and a few JSON/SSE endpoints on 127.0.0.1. A
//! session is active when its `rh.pid` names a live process whose
//! `/proc/<pid>/comm` is `rh` or `rhand`; the page also has a switch to show recent
//! sessions by `updated` from `session.json`.

#[allow(dead_code)]
#[path = "../history.rs"]
mod history;

use anyhow::{Context, Result, bail};
use history::{Block, Msg, Role, est_tokens};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const PAGE: &str = include_str!("../viz/index.html");
const DEFAULT_PORT: u16 = 7717;
const MAX_HEADER: usize = 16 * 1024;
const CONTENT_CHARS: usize = 6000;
const PID_FILE: &str = "rh.pid";
const SUMMARY_PREFIX: &str = "The conversation history before this point was compacted into the following summary:\n\n<summary>\n";

const CATEGORIES: [(&str, &str); 10] = [
    ("system", "system + tools + other"),
    ("context", "<context> preamble"),
    ("prefetch", "project prefetch"),
    ("user", "user text"),
    ("assistant", "model text"),
    ("thinking", "thinking"),
    ("tool_use", "bash commands (ToolUse)"),
    ("tool_result", "command output (ToolResult)"),
    ("image", "images"),
    ("summary", "compaction summary"),
];

const USAGE: &str = "usage: rh-viz [--port <port>]\n\n\
     options:\n\
     \x20 --port <port>   listen on 127.0.0.1:<port> (default 7717)\n\
     \x20 -h, --help      show this help";

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
struct Usage {
    input: u64,
    output: u64,
    cache_read: u64,
    cache_write: u64,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct Meta {
    id: String,
    cwd: PathBuf,
    title: String,
    model: String,
    created: u64,
    updated: u64,
    turns: u32,
    context: u64,
    usage: Usage,
    autocompact: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Prefs {
    autocompact: Option<Value>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Auto {
    Unknown,
    Off,
    Limit(u64),
}

impl Auto {
    fn threshold(self) -> Option<u64> {
        match self {
            Self::Limit(tokens) => Some(tokens),
            Self::Off | Self::Unknown => None,
        }
    }

    fn state(self) -> &'static str {
        match self {
            Self::Limit(_) => "limit",
            Self::Off => "off",
            Self::Unknown => "unknown",
        }
    }
}

fn parse_auto(value: Option<&Value>) -> Auto {
    match value {
        Some(Value::Number(n)) => n
            .as_u64()
            .filter(|tokens| *tokens > 0)
            .map(Auto::Limit)
            .unwrap_or(Auto::Unknown),
        Some(Value::String(s)) if s.eq_ignore_ascii_case("off") => Auto::Off,
        _ => Auto::Unknown,
    }
}

fn resolve_auto(meta: &Meta, remembered: Auto) -> Auto {
    match meta.autocompact.as_ref() {
        Some(value) => parse_auto(Some(value)),
        None => remembered,
    }
}

#[derive(Clone, Debug, Serialize)]
struct SessionCard {
    id: String,
    title: String,
    cwd: String,
    model: String,
    created: u64,
    updated: u64,
    turns: u32,
    context: u64,
    usage: Usage,
    active: bool,
    pid: Option<u32>,
    threshold: Option<u64>,
    autocompact_state: &'static str,
}

#[derive(Clone, Debug, Serialize)]
struct SessionsPayload {
    sessions: Vec<SessionCard>,
    now: u64,
}

#[derive(Clone, Debug, Serialize)]
struct Category {
    key: &'static str,
    label: &'static str,
    tokens: u64,
    pct: f64,
}

#[derive(Clone, Debug, Serialize)]
struct Breakdown {
    /// Context size measured by the provider API (`context` in session.json).
    context: u64,
    /// Sum of the transcript block estimates.
    block_sum: u64,
    /// `max(context, block_sum)`: the denominator of the percentages.
    total: u64,
    categories: Vec<Category>,
}

#[derive(Clone, Debug, Serialize)]
struct BlockView {
    /// 1-based message number.
    msg: usize,
    role: &'static str,
    index: usize,
    category: &'static str,
    label: &'static str,
    tokens: u64,
    content: String,
    truncated: bool,
}

#[derive(Clone, Debug, Serialize)]
struct MessageView {
    n: usize,
    role: &'static str,
    blocks: Vec<BlockView>,
}

#[derive(Clone, Debug, Serialize)]
struct SessionDetail {
    #[serde(flatten)]
    card: SessionCard,
    breakdown: Breakdown,
    messages: Vec<MessageView>,
    timeline: Vec<ContextPoint>,
}

#[derive(Clone, Debug, Serialize)]
struct ContextPoint {
    turn: u32,
    context: u64,
    compact: bool,
    prune: bool,
}

#[derive(Deserialize)]
struct Record {
    turn: u32,
    kind: String,
    ok: bool,
    usage: Usage,
}

// Mark the first measured reply after maintenance. A split summary can
// generate multiple telemetry rows, none of which measure the main context.
fn timeline(reader: impl std::io::BufRead) -> Vec<ContextPoint> {
    let mut points = Vec::new();
    let (mut compact, mut prune) = (false, false);
    for line in reader.lines().map_while(Result::ok) {
        let Ok(row) = serde_json::from_str::<Record>(&line) else {
            continue;
        };
        if !row.ok {
            continue;
        }
        match row.kind.as_str() {
            "compaction" => compact = true,
            "prune" => prune = true,
            "step" => {
                let u = row.usage;
                let context = u.input + u.cache_read + u.cache_write + u.output;
                if context > 0 {
                    points.push(ContextPoint {
                        turn: row.turn,
                        context,
                        compact,
                        prune,
                    });
                    (compact, prune) = (false, false);
                }
            }
            _ => {}
        }
    }
    points
}

fn state_home() -> PathBuf {
    std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."))
                .join(".local/state")
        })
}

fn sessions_base() -> PathBuf {
    state_home().join("rhand/sessions")
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn load_meta(dir: &Path) -> Result<Meta> {
    let path = dir.join("session.json");
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

fn load_prefs(base: &Path) -> Auto {
    let path = base
        .parent()
        .map(|p| p.join("preferences.json"))
        .unwrap_or_else(|| base.join("preferences.json"));
    let Ok(text) = std::fs::read_to_string(path) else {
        return Auto::Unknown;
    };
    let Ok(prefs) = serde_json::from_str::<Prefs>(&text) else {
        return Auto::Unknown;
    };
    parse_auto(prefs.autocompact.as_ref())
}

fn parse_transcript(bytes: &[u8]) -> Result<Vec<Msg>> {
    let value: Value = serde_json::from_slice(bytes).context("parsing transcript.json")?;
    let mut items = match value {
        Value::Object(mut object) => object
            .remove("items")
            .context("expected {\"items\": [ ... ]}")?,
        Value::Array(items) => Value::Array(items),
        _ => bail!("expected {{\"items\": [ ... ]}}"),
    };
    if let Some(array) = items.as_array_mut() {
        for msg in array {
            let Some(blocks) = msg.get_mut("blocks").and_then(Value::as_array_mut) else {
                continue;
            };
            for block in blocks {
                if let Some(image) = block.get_mut("Image").and_then(Value::as_object_mut)
                    && !image.contains_key("data")
                {
                    image.insert("data".into(), Value::String(String::new()));
                }
            }
        }
    }
    if !items.is_array() {
        bail!("expected {{\"items\": [ ... ]}}");
    }
    serde_json::from_value(items).context("parsing transcript.json items")
}

fn load_history(dir: &Path) -> Result<Vec<Msg>> {
    let path = dir.join("transcript.json");
    let first = match std::fs::read(&path) {
        Ok(bytes) => match parse_transcript(&bytes) {
            Ok(history) => return Ok(history),
            Err(e) => e,
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let good = dir.join("transcript.last_good.json");
    if let Ok(bytes) = std::fs::read(&good)
        && let Ok(history) = parse_transcript(&bytes)
    {
        return Ok(history);
    }
    Err(first)
}

fn read_pid(dir: &Path) -> Option<u32> {
    std::fs::read_to_string(dir.join(PID_FILE))
        .ok()?
        .trim()
        .parse()
        .ok()
}

fn is_zombie(pid: u32, proc_root: &Path) -> bool {
    let path = proc_root.join(pid.to_string()).join("stat");
    let Ok(stat) = std::fs::read_to_string(path) else {
        return false;
    };
    let Some(end) = stat.rfind(')') else {
        return false;
    };
    let state = stat[end + 1..].trim_start();
    state.starts_with('Z') || state.starts_with('X')
}

fn pid_is_rh_in(pid: u32, proc_root: &Path) -> bool {
    if pid == 0 {
        return false;
    }
    let comm = proc_root.join(pid.to_string()).join("comm");
    match std::fs::read_to_string(comm) {
        Ok(text) => matches!(text.trim(), "rh" | "rhand") && !is_zombie(pid, proc_root),
        Err(_) => false,
    }
}

fn active_pid_in(dir: &Path, proc_root: &Path) -> Option<u32> {
    let pid = read_pid(dir)?;
    pid_is_rh_in(pid, proc_root).then_some(pid)
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::User => "user",
        Role::Assistant => "assistant",
    }
}

fn category_label(key: &str) -> &'static str {
    CATEGORIES
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, label)| *label)
        .unwrap_or("other")
}

fn is_summary(text: &str) -> bool {
    text.starts_with(SUMMARY_PREFIX)
}

fn category(role: Role, block: &Block) -> &'static str {
    match block {
        Block::Text(text) if is_summary(text) => "summary",
        Block::Text(text) if role == Role::User && text.starts_with("<context>\n") => "context",
        Block::Text(text) if role == Role::User && text.starts_with("<project_context>\n") => {
            "prefetch"
        }
        Block::Text(_) if role == Role::User => "user",
        Block::Text(_) => "assistant",
        Block::Thinking(_) => "thinking",
        Block::ToolUse { .. } => "tool_use",
        Block::ToolResult { .. } => "tool_result",
        Block::Image { .. } => "image",
    }
}

/// The same ≈4 chars/token heuristic as `history::est_tokens` in rh.
fn block_tokens(block: &Block) -> u64 {
    match block {
        Block::Text(text) => est_tokens(text),
        Block::Thinking(value) => est_tokens(&value.to_string()),
        Block::ToolUse { input, .. } => est_tokens(&input.to_string()),
        Block::ToolResult { content, .. } => est_tokens(content),
        Block::Image { .. } => history::IMAGE_TOKENS,
    }
}

fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
}

fn block_content(block: &Block) -> String {
    match block {
        Block::Text(text) => text.clone(),
        Block::Thinking(value) => value
            .get("thinking")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| pretty(value)),
        Block::ToolUse { name, input, .. } => {
            let mut out = String::new();
            if let Some(command) = input.get("command").and_then(Value::as_str) {
                out.push_str("$ ");
                out.push_str(command);
                out.push('\n');
            } else if !name.is_empty() {
                out.push_str(name);
                out.push('\n');
            }
            out.push_str(&pretty(input));
            out
        }
        Block::ToolResult { content, .. } => content.clone(),
        Block::Image { media_type, .. } => format!("[image: {media_type}]"),
    }
}

fn truncate_chars(text: &str, max: usize) -> (String, bool) {
    let mut chars = text.chars();
    let mut out: String = chars.by_ref().take(max).collect();
    if chars.next().is_some() {
        out.push('…');
        (out, true)
    } else {
        (out, false)
    }
}

fn analyze_history(history: &[Msg], api_context: u64) -> (Breakdown, Vec<MessageView>) {
    let mut counts = [0u64; CATEGORIES.len()];
    let mut messages = Vec::with_capacity(history.len());
    for (message_index, msg) in history.iter().enumerate() {
        let mut blocks = Vec::with_capacity(msg.blocks.len());
        for (block_index, block) in msg.blocks.iter().enumerate() {
            let key = category(msg.role, block);
            let tokens = block_tokens(block);
            if let Some(index) = CATEGORIES.iter().position(|(k, _)| *k == key) {
                counts[index] += tokens;
            }
            let (content, truncated) = truncate_chars(&block_content(block), CONTENT_CHARS);
            blocks.push(BlockView {
                msg: message_index + 1,
                role: role_name(msg.role),
                index: block_index,
                category: key,
                label: category_label(key),
                tokens,
                content,
                truncated,
            });
        }
        messages.push(MessageView {
            n: message_index + 1,
            role: role_name(msg.role),
            blocks,
        });
    }
    let block_sum: u64 = counts.iter().sum();
    counts[0] = api_context.saturating_sub(block_sum);
    let total = api_context.max(block_sum);
    let categories = CATEGORIES
        .iter()
        .zip(counts.iter())
        .map(|((key, label), &tokens)| Category {
            key,
            label,
            tokens,
            pct: if total == 0 {
                0.0
            } else {
                ((tokens as f64) * 10_000.0 / total as f64).round() / 100.0
            },
        })
        .collect();
    (
        Breakdown {
            context: api_context,
            block_sum,
            total,
            categories,
        },
        messages,
    )
}

fn card_from(dir: &Path, meta: &Meta, remembered: Auto, pid: Option<u32>) -> SessionCard {
    let id = dir
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| meta.id.clone());
    let auto = resolve_auto(meta, remembered);
    SessionCard {
        id,
        title: meta.title.clone(),
        cwd: meta.cwd.display().to_string(),
        model: meta.model.clone(),
        created: meta.created,
        updated: meta.updated,
        turns: meta.turns,
        context: meta.context,
        usage: meta.usage.clone(),
        active: pid.is_some(),
        pid,
        threshold: auto.threshold(),
        autocompact_state: auto.state(),
    }
}

fn list_sessions_in(base: &Path, remembered: Auto, proc_root: &Path) -> Vec<SessionCard> {
    let Ok(entries) = std::fs::read_dir(base) else {
        return Vec::new();
    };
    let mut cards = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        let Some(name) = dir.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if name.starts_with('.') || !dir.is_dir() {
            continue;
        }
        let Ok(meta) = load_meta(&dir) else {
            continue;
        };
        let pid = active_pid_in(&dir, proc_root);
        if pid.is_none() && meta.title.is_empty() && meta.turns == 0 {
            continue;
        }
        cards.push(card_from(&dir, &meta, remembered, pid));
    }
    cards.sort_by(|a, b| {
        b.active
            .cmp(&a.active)
            .then_with(|| b.updated.cmp(&a.updated))
            .then_with(|| b.id.cmp(&a.id))
    });
    cards
}

fn build_detail_in(dir: &Path, remembered: Auto, proc_root: &Path) -> Result<SessionDetail> {
    let meta = load_meta(dir)?;
    let pid = active_pid_in(dir, proc_root);
    let card = card_from(dir, &meta, remembered, pid);
    let history = load_history(dir)?;
    let (breakdown, messages) = analyze_history(&history, meta.context);
    Ok(SessionDetail {
        card,
        breakdown,
        messages,
        timeline: std::fs::File::open(dir.join("telemetry.jsonl"))
            .map(|file| timeline(std::io::BufReader::new(file)))
            .unwrap_or_default(),
    })
}

fn mtime_nanos(path: &Path) -> Option<u128> {
    std::fs::metadata(path)
        .ok()?
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|d| d.as_nanos())
}

/// Mtimes of telemetry, `session.json` and `transcript.json` (plus `rh.pid` and the
/// active flag), so the SSE loop re-reads a session only when something moved.
fn detail_key(dir: &Path, proc_root: &Path) -> String {
    format!(
        "{:?}|{:?}|{:?}|{:?}|{}",
        mtime_nanos(&dir.join("telemetry.jsonl")),
        mtime_nanos(&dir.join("session.json")),
        mtime_nanos(&dir.join("transcript.json")),
        mtime_nanos(&dir.join(PID_FILE)),
        active_pid_in(dir, proc_root).is_some()
    )
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id != "."
        && id != ".."
        && !id.contains('/')
        && !id.contains('\\')
        && !id.contains('\0')
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(hi), Some(lo)) = (hi, lo) {
                out.push((hi * 16 + lo) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_param(query: &str, name: &str) -> Option<String> {
    for pair in query.split('&') {
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        if key == name {
            return Some(percent_decode(&value.replace('+', " ")));
        }
    }
    None
}

fn sse_event(name: &str, data: &str) -> String {
    format!("event: {name}\ndata: {data}\n\n")
}

async fn respond(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
) -> Result<()> {
    let reason = match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(body.as_bytes()).await?;
    stream.flush().await?;
    Ok(())
}

async fn handle_sse(mut stream: TcpStream, base: PathBuf, session: Option<String>) -> Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
        Content-Type: text/event-stream; charset=utf-8\r\n\
        Cache-Control: no-cache\r\n\
        Connection: keep-alive\r\n\
        X-Accel-Buffering: no\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await?;

    let proc_root = Path::new("/proc");
    let mut last_list = String::new();
    let mut last_key: Option<String> = None;
    let mut last_detail = String::new();
    let mut ticker = tokio::time::interval(Duration::from_millis(1000));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut ticks: u32 = 0;
    loop {
        ticker.tick().await;
        ticks = ticks.wrapping_add(1);
        let remembered = load_prefs(&base);
        let cards = list_sessions_in(&base, remembered, proc_root);
        let list_json = serde_json::to_string(&cards)?;
        if list_json != last_list {
            let payload = SessionsPayload {
                sessions: cards,
                now: now(),
            };
            let data = serde_json::to_string(&payload)?;
            stream
                .write_all(sse_event("sessions", &data).as_bytes())
                .await?;
            stream.flush().await?;
            last_list = list_json;
        }
        if let Some(id) = &session {
            let dir = base.join(id);
            let key = detail_key(&dir, proc_root);
            if last_key.as_deref() != Some(key.as_str()) {
                if let Ok(detail) = build_detail_in(&dir, remembered, proc_root) {
                    let data = serde_json::to_string(&detail)?;
                    if data != last_detail {
                        stream
                            .write_all(sse_event("session", &data).as_bytes())
                            .await?;
                        stream.flush().await?;
                        last_detail = data;
                    }
                }
                last_key = Some(key);
            }
        }
        if ticks.is_multiple_of(15) {
            stream.write_all(b": ping\n\n").await?;
            stream.flush().await?;
        }
    }
}

async fn handle_conn(mut stream: TcpStream, base: PathBuf) -> Result<()> {
    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0u8; 1024];
    loop {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") || buf.len() >= MAX_HEADER {
            break;
        }
    }
    let head = String::from_utf8_lossy(&buf);
    let line = head.lines().next().unwrap_or("");
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("/");
    if method != "GET" {
        return respond(
            &mut stream,
            405,
            "text/plain; charset=utf-8",
            "method not allowed\n",
        )
        .await;
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let proc_root = Path::new("/proc");
    match path {
        "/" | "/index.html" => {
            respond(&mut stream, 200, "text/html; charset=utf-8", PAGE).await?;
        }
        "/api/sessions" => {
            let remembered = load_prefs(&base);
            let payload = SessionsPayload {
                sessions: list_sessions_in(&base, remembered, proc_root),
                now: now(),
            };
            let json = serde_json::to_string(&payload)?;
            respond(&mut stream, 200, "application/json; charset=utf-8", &json).await?;
        }
        "/events" => {
            let session = query_param(query, "session").filter(|id| valid_id(id));
            handle_sse(stream, base, session).await?;
        }
        "/favicon.ico" => {
            respond(&mut stream, 204, "text/plain; charset=utf-8", "").await?;
        }
        _ if path.starts_with("/api/session/") => {
            let raw = &path["/api/session/".len()..];
            let id = percent_decode(raw);
            if !valid_id(&id) {
                let body = serde_json::json!({"error": "bad session id"}).to_string();
                respond(&mut stream, 400, "application/json; charset=utf-8", &body).await?;
            } else {
                let remembered = load_prefs(&base);
                match build_detail_in(&base.join(&id), remembered, proc_root) {
                    Ok(detail) => {
                        let body = serde_json::to_string(&detail)?;
                        respond(&mut stream, 200, "application/json; charset=utf-8", &body).await?;
                    }
                    Err(e) => {
                        let body = serde_json::json!({"error": format!("{e:#}")}).to_string();
                        respond(&mut stream, 404, "application/json; charset=utf-8", &body).await?;
                    }
                }
            }
        }
        _ => {
            respond(&mut stream, 404, "text/plain; charset=utf-8", "not found\n").await?;
        }
    }
    Ok(())
}

/// A browser closing the socket while the server is writing (SSE reconnect,
/// tab reload, cancelled fetch) is a normal disconnect, not a server error.
fn is_client_disconnect(error: &anyhow::Error) -> bool {
    error
        .chain()
        .filter_map(|cause| cause.downcast_ref::<std::io::Error>())
        .any(|e| {
            matches!(
                e.kind(),
                std::io::ErrorKind::BrokenPipe
                    | std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::ConnectionAborted
            )
        })
}

struct Args {
    port: u16,
}

enum Parsed {
    Help,
    Run(Args),
}

fn parse_args_from<I>(argv: I) -> Result<Parsed>
where
    I: IntoIterator,
    I::Item: Into<String>,
{
    let mut args = argv.into_iter().map(Into::into);
    let mut port = DEFAULT_PORT;
    while let Some(arg) = args.next() {
        let arg: String = arg;
        match arg.as_str() {
            "-h" | "--help" => return Ok(Parsed::Help),
            "--port" => {
                let value: String = args.next().context("--port needs a value")?;
                port = value
                    .parse()
                    .with_context(|| format!("bad port: {value}"))?;
            }
            other if other.starts_with("--port=") => {
                let value = &other["--port=".len()..];
                port = value
                    .parse()
                    .with_context(|| format!("bad port: {value}"))?;
            }
            other => bail!("unexpected argument: {other}\n\n{USAGE}"),
        }
    }
    Ok(Parsed::Run(Args { port }))
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("rh-viz: {e:#}");
        std::process::exit(1);
    }
}

#[tokio::main]
async fn real_main() -> Result<()> {
    let args = match parse_args_from(std::env::args().skip(1))? {
        Parsed::Help => {
            println!("{USAGE}");
            return Ok(());
        }
        Parsed::Run(args) => args,
    };
    let listener = TcpListener::bind(("127.0.0.1", args.port))
        .await
        .with_context(|| format!("binding 127.0.0.1:{}", args.port))?;
    let port = listener
        .local_addr()
        .map(|addr| addr.port())
        .unwrap_or(args.port);
    eprintln!(
        "rh-viz: http://127.0.0.1:{port}/ (sessions in {})",
        sessions_base().display()
    );
    loop {
        let (stream, _) = listener.accept().await?;
        let base = sessions_base();
        tokio::spawn(async move {
            if let Err(e) = handle_conn(stream, base).await
                && !is_client_disconnect(&e)
            {
                eprintln!("rh-viz: connection: {e:#}");
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicU32, Ordering};

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    fn temp_dir(name: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("rh-viz-{}-{n}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn timeline_uses_main_usage_and_groups_maintenance() {
        let mut log = String::new();
        for (kind, ok) in [
            ("step", true),
            ("compaction", true),
            ("compaction", true),
            ("step", false),
            ("step", true),
            ("prune", true),
            ("step", true),
        ] {
            log.push_str(
                &json!({"turn":1,"kind":kind,"ok":ok,
                "usage":{"input":1,"cache_read":2,"cache_write":4,"output":8}})
                .to_string(),
            );
            log.push('\n');
        }
        log.push_str("{");
        let points = timeline(log.as_bytes());
        assert_eq!(points.len(), 3);
        assert_eq!(points[0].context, 15);
        assert!(!points[0].compact && points[1].compact);
        assert!(!points[1].prune && points[2].prune && !points[2].compact);
    }

    #[test]
    fn classifies_blocks_and_estimates_tokens_like_est_tokens() {
        let context_text = "<context>\nhello\n</context>\n\n";
        let task = "do the task";
        let answer = "model text";
        let thinking = json!({"type": "thinking", "thinking": "hmm", "signature": "s"});
        let input = json!({"command": "ls"});
        let output = "x".repeat(400);
        let summary = format!("{SUMMARY_PREFIX}old\n</summary>");
        let history = vec![
            Msg {
                role: Role::User,
                blocks: vec![Block::Text(context_text.into()), Block::Text(task.into())],
            },
            Msg {
                role: Role::Assistant,
                blocks: vec![
                    Block::Thinking(thinking.clone()),
                    Block::Text(answer.into()),
                    Block::ToolUse {
                        id: "tu_1".into(),
                        name: "bash".into(),
                        input: input.clone(),
                    },
                ],
            },
            Msg {
                role: Role::User,
                blocks: vec![
                    Block::ToolResult {
                        id: "tu_1".into(),
                        n: 1,
                        content: output.clone(),
                        is_error: false,
                    },
                    Block::Text(summary.clone()),
                ],
            },
        ];
        let api_context = 10_000u64;
        let (breakdown, messages) = analyze_history(&history, api_context);
        let tokens = |key: &str| {
            breakdown
                .categories
                .iter()
                .find(|c| c.key == key)
                .unwrap()
                .tokens
        };
        assert_eq!(tokens("context"), est_tokens(context_text));
        assert_eq!(tokens("user"), est_tokens(task));
        assert_eq!(tokens("assistant"), est_tokens(answer));
        assert_eq!(tokens("thinking"), est_tokens(&thinking.to_string()));
        assert_eq!(tokens("tool_use"), est_tokens(&input.to_string()));
        assert_eq!(tokens("tool_result"), est_tokens(&output));
        assert_eq!(tokens("summary"), est_tokens(&summary));
        assert_eq!(
            breakdown.block_sum,
            tokens("context")
                + tokens("user")
                + tokens("assistant")
                + tokens("thinking")
                + tokens("tool_use")
                + tokens("tool_result")
                + tokens("summary")
        );
        assert_eq!(tokens("system"), api_context - breakdown.block_sum);
        assert_eq!(breakdown.total, api_context);
        assert_eq!(
            breakdown.categories.iter().map(|c| c.tokens).sum::<u64>(),
            breakdown.total
        );
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].n, 1);
        assert_eq!(messages[0].blocks[0].category, "context");
        assert_eq!(messages[0].blocks[1].category, "user");
        assert_eq!(messages[1].blocks[0].category, "thinking");
        assert_eq!(messages[1].blocks[1].category, "assistant");
        assert_eq!(messages[1].blocks[2].category, "tool_use");
        assert_eq!(messages[2].blocks[0].category, "tool_result");
        assert_eq!(messages[2].blocks[1].category, "summary");
        assert_eq!(messages[1].blocks[2].msg, 2);
        assert!(messages[1].blocks[2].content.contains("$ ls"));
        assert!(!messages[1].blocks[2].truncated);
    }

    #[test]
    fn system_plus_other_is_zero_when_blocks_exceed_api_context() {
        let history = vec![Msg::user_text("a".repeat(400))];
        let (breakdown, _) = analyze_history(&history, 10);
        assert_eq!(breakdown.context, 10);
        assert_eq!(breakdown.block_sum, 100);
        assert_eq!(breakdown.total, 100);
        assert_eq!(breakdown.categories[0].tokens, 0);
        assert_eq!(breakdown.categories[0].pct, 0.0);
    }

    #[test]
    fn truncates_long_block_content_for_the_detail_panel() {
        let (text, truncated) = truncate_chars(&"я".repeat(10), 4);
        assert_eq!(text, "яяяя…");
        assert!(truncated);
        let (text, truncated) = truncate_chars("ok", 4);
        assert_eq!(text, "ok");
        assert!(!truncated);
    }

    #[test]
    fn parses_items_and_legacy_array_transcripts() {
        let history = vec![Msg::user_text("hello"), Msg::assistant_text("hi")];
        let wrapped = serde_json::to_vec(&json!({"items": history})).unwrap();
        assert_eq!(parse_transcript(&wrapped).unwrap().len(), 2);
        let bare = serde_json::to_vec(&history).unwrap();
        assert_eq!(parse_transcript(&bare).unwrap().len(), 2);
        assert!(parse_transcript(b"not json").is_err());
    }

    #[test]
    fn reads_autocompact_threshold_and_off() {
        assert_eq!(parse_auto(Some(&json!(300_000))), Auto::Limit(300_000));
        assert_eq!(parse_auto(Some(&json!("off"))), Auto::Off);
        assert_eq!(parse_auto(Some(&json!(0))), Auto::Unknown);
        assert_eq!(parse_auto(None), Auto::Unknown);
        let meta = Meta {
            autocompact: Some(json!(500_000)),
            ..Meta::default()
        };
        assert_eq!(resolve_auto(&meta, Auto::Off), Auto::Limit(500_000));
        let meta = Meta::default();
        assert_eq!(resolve_auto(&meta, Auto::Off), Auto::Off);
    }

    #[test]
    fn active_only_when_pid_is_alive_and_comm_is_rh() {
        let root = temp_dir("proc");
        let pid = 4242;
        let dir = root.join(pid.to_string());
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("comm"), "rh\n").unwrap();
        assert!(pid_is_rh_in(pid, &root));
        std::fs::write(dir.join("comm"), "rhand\n").unwrap();
        assert!(pid_is_rh_in(pid, &root));
        std::fs::write(dir.join("comm"), "other\n").unwrap();
        assert!(!pid_is_rh_in(pid, &root));
        std::fs::write(dir.join("comm"), "rh\n").unwrap();
        std::fs::write(dir.join("stat"), format!("{pid} (rh) Z 1 2 3 4 5 6\n")).unwrap();
        assert!(!pid_is_rh_in(pid, &root), "a zombie is not running");
        std::fs::remove_file(dir.join("stat")).unwrap();
        assert!(pid_is_rh_in(pid, &root));
        assert!(!pid_is_rh_in(0, &root));
        assert!(!pid_is_rh_in(9999, &root));

        let session = temp_dir("session-pid");
        std::fs::write(session.join(PID_FILE), format!("{pid}\n")).unwrap();
        assert_eq!(active_pid_in(&session, &root), Some(pid));
        std::fs::write(session.join(PID_FILE), "9999\n").unwrap();
        assert_eq!(active_pid_in(&session, &root), None);
        let _ = std::fs::remove_dir_all(root);
        let _ = std::fs::remove_dir_all(session);
    }

    #[test]
    fn lists_active_and_recent_sessions_and_builds_details() {
        let root = temp_dir("state");
        let base = root.join("sessions");
        std::fs::create_dir_all(&base).unwrap();
        let proc_root = root.join("proc");
        let pid_dir = proc_root.join("77");
        std::fs::create_dir_all(&pid_dir).unwrap();
        std::fs::write(pid_dir.join("comm"), "rh\n").unwrap();

        let active = base.join("20260101-100000");
        std::fs::create_dir_all(&active).unwrap();
        write_meta(&active, "fresh", 10, 0, 0, None);
        std::fs::write(active.join(PID_FILE), "77\n").unwrap();
        let recent = base.join("20260101-110000");
        std::fs::create_dir_all(&recent).unwrap();
        write_meta(&recent, "earlier", 20, 3, 1000, Some(json!(300_000)));
        let transcript = vec![
            Msg::user_text("<context>\nwork\n</context>\n\n"),
            Msg::user_text("the task"),
            Msg::assistant_text("the answer"),
        ];
        std::fs::write(
            recent.join("transcript.json"),
            serde_json::to_vec(&json!({"items": transcript})).unwrap(),
        )
        .unwrap();
        let abandoned = base.join("20260101-120000");
        std::fs::create_dir_all(&abandoned).unwrap();
        write_meta(&abandoned, "", 30, 0, 0, None);
        std::fs::create_dir_all(base.join(".trash")).unwrap();

        let cards = list_sessions_in(&base, Auto::Off, &proc_root);
        assert_eq!(cards.len(), 2);
        assert_eq!(cards[0].id, "20260101-100000");
        assert!(cards[0].active);
        assert_eq!(cards[0].pid, Some(77));
        assert_eq!(cards[1].id, "20260101-110000");
        assert!(!cards[1].active);
        assert_eq!(cards[1].threshold, Some(300_000));
        assert_eq!(cards[1].title, "earlier");

        let detail = build_detail_in(&recent, Auto::Off, &proc_root).unwrap();
        assert_eq!(detail.card.id, "20260101-110000");
        assert_eq!(detail.breakdown.context, 1000);
        assert_eq!(detail.messages.len(), 3);
        assert_eq!(detail.messages[0].blocks[0].category, "context");
        assert_eq!(detail.messages[1].blocks[0].category, "user");
        assert_eq!(detail.messages[2].blocks[0].category, "assistant");
        assert_eq!(detail.card.autocompact_state, "limit");
        let _ = std::fs::remove_dir_all(root);
    }

    fn write_meta(
        dir: &Path,
        title: &str,
        updated: u64,
        turns: u32,
        context: u64,
        autocompact: Option<Value>,
    ) {
        let meta = json!({
            "id": dir.file_name().unwrap().to_string_lossy(),
            "cwd": "/work",
            "title": title,
            "model": "test-model",
            "created": 1,
            "updated": updated,
            "turns": turns,
            "context": context,
            "usage": {"input": 10, "output": 20, "cache_read": 3, "cache_write": 4},
            "autocompact": autocompact,
        });
        std::fs::write(dir.join("session.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
    }

    #[test]
    fn client_disconnects_are_not_reported_as_errors() {
        use std::io::{Error, ErrorKind};
        for kind in [
            ErrorKind::BrokenPipe,
            ErrorKind::ConnectionReset,
            ErrorKind::ConnectionAborted,
        ] {
            let err = anyhow::Error::new(Error::new(kind, "client went away"));
            assert!(is_client_disconnect(&err), "{kind:?}");
            let err = err.context("connection");
            assert!(is_client_disconnect(&err), "{kind:?} with context");
        }
        let err = anyhow::Error::new(Error::new(ErrorKind::PermissionDenied, "denied"));
        assert!(!is_client_disconnect(&err));
        let err = anyhow::anyhow!("something else");
        assert!(!is_client_disconnect(&err));
    }

    #[test]
    fn parses_the_port_flag_and_rejects_unknown_arguments() {
        let Parsed::Run(args) =
            parse_args_from(["--port".to_string(), "9000".to_string()]).unwrap()
        else {
            panic!("expected run");
        };
        assert_eq!(args.port, 9000);
        let Parsed::Run(args) = parse_args_from(["--port=9001".to_string()]).unwrap() else {
            panic!("expected run");
        };
        assert_eq!(args.port, 9001);
        assert!(matches!(
            parse_args_from(["--help".to_string()]).unwrap(),
            Parsed::Help
        ));
        assert!(parse_args_from(["--nope".to_string()]).is_err());
        assert!(parse_args_from(["--port".to_string()]).is_err());
        assert!(parse_args_from(["--port".to_string(), "x".to_string()]).is_err());
    }
}
