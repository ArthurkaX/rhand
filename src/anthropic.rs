//! Anthropic Messages API over raw HTTP with SSE streaming.

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use serde_json::{Value, json};
use std::time::Duration;

use crate::config::Config;
use crate::history::{Block, Msg};
use crate::sse::SseParser;

#[derive(Clone, Copy, Debug, Default)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
}

impl Usage {
    pub fn add(&mut self, other: Usage) {
        // Fields the API repeats are overwritten; missing ones stay as they were.
        if other.input > 0 {
            self.input = other.input;
        }
        if other.output > 0 {
            self.output = other.output;
        }
        if other.cache_read > 0 {
            self.cache_read = other.cache_read;
        }
        if other.cache_write > 0 {
            self.cache_write = other.cache_write;
        }
    }
}

pub struct Reply {
    pub blocks: Vec<Block>,
    pub stop_reason: Option<String>,
    pub usage: Usage,
}

impl Reply {
    pub fn text(&self) -> String {
        let mut out = String::new();
        for b in &self.blocks {
            if let Block::Text(t) = b {
                out.push_str(t);
            }
        }
        out
    }
}

pub fn tool_schema() -> Value {
    json!({
        "name": "bash",
        "description": "Run a bash command in a fresh PTY. The shell state does not persist between calls.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Command line passed to `bash -c`."
                },
                "timeout": {
                    "type": "integer",
                    "description": "Seconds before the process group is killed with SIGKILL. Defaults to the configured 120."
                },
                "detach": {
                    "type": "boolean",
                    "description": "Start the command in its own session with output in a log file and return immediately (jobs, servers, long builds)."
                }
            },
            "required": ["command"]
        }
    })
}

pub fn system_prompt(cwd: &str, os: &str) -> String {
    format!(
        "You are rh, a coding agent working in {cwd} on {os}.\n\
         \n\
         You act on the machine through one tool, bash. Every call is a fresh bash in a PTY whose \
         working directory is {cwd}: the shell state (environment changes, cd, functions) does not \
         carry over between calls.\n\
         \n\
         You choose the timeout for every command. When it expires the process group is killed with \
         SIGKILL and you get whatever had been printed. For servers and long builds use detach=true: \
         the command starts in its own session with output in a log file, and you get back a job id, \
         a pid and the log path, which you can follow with ordinary commands such as tail, ps or kill.\n\
         \n\
         Every result starts with a header like `#3 exit=0 1.2s`, where #3 is the call id. Long output \
         is cut in the middle (head and tail kept) and the full text is saved in a file whose path is shown.\n\
         \n\
         When the task is done, answer without calling the tool. That answer is the final reply the user sees."
    )
}

fn is_official(base_url: &str) -> bool {
    reqwest::Url::parse(base_url)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.eq_ignore_ascii_case("api.anthropic.com")))
        .unwrap_or(false)
}

fn headers(cfg: &Config) -> Result<HeaderMap> {
    let mut h = HeaderMap::new();
    if cfg.auth_bearer {
        let v = HeaderValue::from_str(&format!("Bearer {}", cfg.api_key))
            .context("API key is not a valid header value")?;
        h.insert(AUTHORIZATION, v);
    } else {
        let key = HeaderValue::from_str(&cfg.api_key)
            .context("API key is not a valid header value")?;
        h.insert("x-api-key", key);
    }
    h.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    h.insert("content-type", HeaderValue::from_static("application/json"));
    if is_official(&cfg.base_url) {
        h.insert(
            "anthropic-beta",
            HeaderValue::from_static("server-side-fallback-2026-07-01"),
        );
    }
    Ok(h)
}

fn messages_json(history: &[Msg]) -> Vec<Value> {
    let mut out = Vec::new();
    for msg in history {
        let mut content = Vec::new();
        for b in &msg.blocks {
            match b {
                Block::Text(t) => {
                    if !t.is_empty() {
                        content.push(json!({"type": "text", "text": t}));
                    }
                }
                Block::Thinking(v) => content.push(v.clone()),
                Block::ToolUse { id, name, input } => {
                    content.push(json!({"type": "tool_use", "id": id, "name": name, "input": input}));
                }
                Block::ToolResult { id, content: c, is_error, .. } => {
                    content.push(json!({
                        "type": "tool_result",
                        "tool_use_id": id,
                        "content": c,
                        "is_error": is_error,
                    }));
                }
            }
        }
        if content.is_empty() {
            continue;
        }
        let role = match msg.role {
            crate::history::Role::User => "user",
            crate::history::Role::Assistant => "assistant",
        };
        out.push(json!({"role": role, "content": content}));
    }

    // Cache breakpoint on the last non-thinking block of the last message.
    if let Some(last) = out.last_mut()
        && let Some(content) = last.get_mut("content").and_then(Value::as_array_mut)
    {
        for block in content.iter_mut().rev() {
                let ty = block.get("type").and_then(Value::as_str).unwrap_or("");
                if ty == "thinking" || ty == "redacted_thinking" {
                    continue;
                }
            if let Some(obj) = block.as_object_mut() {
                obj.insert("cache_control".into(), json!({"type": "ephemeral"}));
            }
            break;
        }
    }
    out
}

pub fn build_body(cfg: &Config, system: &str, history: &[Msg]) -> Value {
    let mut body = json!({
        "model": cfg.model,
        "max_tokens": cfg.max_tokens,
        "system": [{
            "type": "text",
            "text": system,
            "cache_control": {"type": "ephemeral"},
        }],
        "messages": messages_json(history),
        "tools": [tool_schema()],
        "stream": true,
        "thinking": {"type": "adaptive"},
    });
    if let Some(effort) = &cfg.effort {
        body["output_config"] = json!({"effort": effort});
    }
    if is_official(&cfg.base_url) {
        body["fallbacks"] = json!("default");
    }
    body
}

fn usage_of(v: &Value) -> Usage {
    let n = |k: &str| v.get(k).and_then(Value::as_u64).unwrap_or(0);
    Usage {
        input: n("input_tokens"),
        output: n("output_tokens"),
        cache_read: n("cache_read_input_tokens"),
        cache_write: n("cache_creation_input_tokens"),
    }
}

/// Sends the history and streams the reply, calling `on_text` for every text delta.
pub async fn complete(
    client: &reqwest::Client,
    cfg: &Config,
    system: &str,
    history: &[Msg],
    on_text: &mut dyn FnMut(&str),
) -> Result<Reply> {
    let url = format!("{}/v1/messages", cfg.base_url);
    let body = build_body(cfg, system, history);
    let payload = serde_json::to_vec(&body).context("serializing request")?;
    let hdrs = headers(cfg)?;

    let mut attempt = 0u32;
    loop {
        attempt += 1;
        let resp = client
            .post(&url)
            .headers(hdrs.clone())
            .body(payload.clone())
            .send()
            .await
            .context("sending request to Anthropic")?;
        let status = resp.status();
        if status.is_success() {
            return read_stream(resp, on_text).await;
        }

        let retry_after = resp
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.trim().parse::<u64>().ok());
        let text = resp.text().await.unwrap_or_default();
        let retryable = status.as_u16() == 429 || status.is_server_error() || status.as_u16() == 529;
        if retryable && attempt < 5 {
            let backoff = Duration::from_secs(retry_after.unwrap_or(2u64.pow(attempt)).min(60));
            eprintln!("[rh] {status}, retry {attempt}/5 in {}s", backoff.as_secs());
            tokio::time::sleep(backoff).await;
            continue;
        }
        let short: String = text.chars().take(800).collect();
        bail!("Anthropic returned {status}: {short}");
    }
}

enum Acc {
    Thinking(Value),
    Text(String),
    ToolUse { id: String, name: String, json: String },
}

async fn read_stream(resp: reqwest::Response, on_text: &mut dyn FnMut(&str)) -> Result<Reply> {
    let mut stream = resp.bytes_stream();
    let mut parser = SseParser::new();
    let mut accs: Vec<Option<Acc>> = Vec::new();
    let mut usage = Usage::default();
    let mut stop_reason: Option<String> = None;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("reading response stream")?;
        for ev in parser.push(&chunk) {
            handle_event(&ev.event, &ev.data, &mut accs, &mut usage, &mut stop_reason, on_text)?;
        }
    }
    for ev in parser.finish() {
        handle_event(&ev.event, &ev.data, &mut accs, &mut usage, &mut stop_reason, on_text)?;
    }

    let blocks = accs.into_iter().flatten().filter_map(finish_block).collect::<Vec<_>>();
    Ok(Reply { blocks, stop_reason, usage })
}

fn finish_block(acc: Acc) -> Option<Block> {
    match acc {
        Acc::Text(t) => {
            if t.is_empty() {
                None
            } else {
                Some(Block::Text(t))
            }
        }
        Acc::Thinking(v) => Some(Block::Thinking(v)),
        Acc::ToolUse { id, name, json } => {
            let input = if json.trim().is_empty() {
                json!({})
            } else {
                serde_json::from_str(&json).unwrap_or_else(|_| json!({}))
            };
            Some(Block::ToolUse { id, name, input })
        }
    }
}

fn handle_event(
    event: &str,
    data: &str,
    accs: &mut Vec<Option<Acc>>,
    usage: &mut Usage,
    stop_reason: &mut Option<String>,
    on_text: &mut dyn FnMut(&str),
) -> Result<()> {
    let v: Value = match serde_json::from_str(data) {
        Ok(v) => v,
        Err(_) => return Ok(()),
    };
    // Some proxies omit the SSE `event:` line; the payload type is authoritative then.
    let event = if event.is_empty() {
        v.get("type").and_then(Value::as_str).unwrap_or("")
    } else {
        event
    };
    match event {
        "message_start" => {
            if let Some(u) = v.pointer("/message/usage") {
                usage.add(usage_of(u));
            }
        }
        "content_block_start" => {
            let idx = v.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            let block = &v["content_block"];
            let acc = match block.get("type").and_then(Value::as_str).unwrap_or("") {
                "text" => {
                    let t = block.get("text").and_then(Value::as_str).unwrap_or("");
                    if !t.is_empty() {
                        on_text(t);
                    }
                    Acc::Text(t.to_string())
                }
                "thinking" | "redacted_thinking" => Acc::Thinking(block.clone()),
                "tool_use" => Acc::ToolUse {
                    id: block.get("id").and_then(Value::as_str).unwrap_or_default().to_string(),
                    name: block.get("name").and_then(Value::as_str).unwrap_or_default().to_string(),
                    json: String::new(),
                },
                other => {
                    eprintln!("[rh] ignoring content block type {other:?}");
                    if accs.len() <= idx {
                        accs.resize_with(idx + 1, || None);
                    }
                    return Ok(());
                }
            };
            if accs.len() <= idx {
                accs.resize_with(idx + 1, || None);
            }
            accs[idx] = Some(acc);
        }
        "content_block_delta" => {
            let idx = v.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            let delta = &v["delta"];
            let ty = delta.get("type").and_then(Value::as_str).unwrap_or("");
            match accs.get_mut(idx).and_then(Option::as_mut) {
                Some(Acc::Text(t)) if ty == "text_delta" => {
                    let piece = delta.get("text").and_then(Value::as_str).unwrap_or("");
                    on_text(piece);
                    t.push_str(piece);
                }
                Some(Acc::Thinking(val)) => {
                    let obj = val.as_object_mut();
                    match ty {
                        "thinking_delta" => {
                            let piece = delta.get("thinking").and_then(Value::as_str).unwrap_or("");
                            if let Some(obj) = obj {
                                let cur = obj.get("thinking").and_then(Value::as_str).unwrap_or("");
                                obj.insert("thinking".into(), Value::String(format!("{cur}{piece}")));
                            }
                        }
                        "signature_delta" => {
                            let sig = delta.get("signature").and_then(Value::as_str).unwrap_or("");
                            if let Some(obj) = obj {
                                obj.insert("signature".into(), Value::String(sig.to_string()));
                            }
                        }
                        _ => {}
                    }
                }
                Some(Acc::ToolUse { json, .. }) if ty == "input_json_delta" => {
                    json.push_str(delta.get("partial_json").and_then(Value::as_str).unwrap_or(""));
                }
                _ => {}
            }
        }
        "message_delta" => {
            if let Some(sr) = v.pointer("/delta/stop_reason").and_then(Value::as_str) {
                *stop_reason = Some(sr.to_string());
            }
            if let Some(u) = v.get("usage") {
                usage.add(usage_of(u));
            }
        }
        "error" => {
            let msg = v
                .pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("unknown streaming error");
            bail!("Anthropic stream error: {msg}");
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::Role;

    #[test]
    fn converts_history_with_tool_results_and_keeps_thinking() {
        let history = vec![
            Msg::user_text("do it"),
            Msg {
                role: Role::Assistant,
                blocks: vec![
                    Block::Thinking(json!({"type": "thinking", "thinking": "hmm", "signature": "sig"})),
                    Block::Text("running".into()),
                    Block::ToolUse { id: "tu_1".into(), name: "bash".into(), input: json!({"command": "ls"}) },
                ],
            },
            Msg {
                role: Role::User,
                blocks: vec![Block::ToolResult {
                    id: "tu_1".into(),
                    n: 1,
                    content: "#1 exit=0 0.1s\nfile".into(),
                    is_error: false,
                }],
            },
        ];
        let json = messages_json(&history);
        assert_eq!(json.len(), 3);
        assert_eq!(json[1]["content"][0]["type"], "thinking");
        assert_eq!(json[1]["content"][0]["signature"], "sig");
        assert_eq!(json[2]["content"][0]["type"], "tool_result");
        assert_eq!(json[2]["content"][0]["tool_use_id"], "tu_1");
        assert_eq!(json[2]["content"][0]["cache_control"]["type"], "ephemeral");
    }

    #[test]
    fn cache_breakpoint_skips_thinking() {
        let history = vec![Msg {
            role: Role::Assistant,
            blocks: vec![
                Block::Text("hi".into()),
                Block::Thinking(json!({"type": "thinking", "thinking": "", "signature": ""})),
            ],
        }];
        let json = messages_json(&history);
        assert_eq!(json[0]["content"][0]["cache_control"]["type"], "ephemeral");
        assert!(json[0]["content"][1].get("cache_control").is_none());
    }

    #[test]
    fn official_url_detection() {
        assert!(is_official("https://api.anthropic.com"));
        assert!(!is_official("https://proxy.example.com/anthropic"));
    }

    #[test]
    fn body_has_no_sampling_params_and_has_fallbacks_only_for_official() {
        let mut cfg = crate::config::test_config();
        cfg.base_url = "https://api.anthropic.com".into();
        let body = build_body(&cfg, "sys", &[Msg::user_text("hi")]);
        assert!(body.get("temperature").is_none());
        assert!(body.get("top_p").is_none());
        assert_eq!(body["fallbacks"], "default");
        assert_eq!(body["thinking"]["type"], "adaptive");
        assert_eq!(body["output_config"]["effort"], "high");
        assert_eq!(body["max_tokens"], 32_000);

        cfg.base_url = "https://proxy.example.com".into();
        let body = build_body(&cfg, "sys", &[Msg::user_text("hi")]);
        assert!(body.get("fallbacks").is_none());
    }

    #[test]
    fn stream_assembly_collects_text_thinking_and_tool_use() {
        let mut accs: Vec<Option<Acc>> = Vec::new();
        let mut usage = Usage::default();
        let mut stop = None;
        let mut text = String::new();
        let mut on_text = |t: &str| text.push_str(t);
        let evs = [
            ("message_start", r#"{"message":{"usage":{"input_tokens":10,"cache_read_input_tokens":4}}}"#),
            ("content_block_start", r#"{"index":0,"content_block":{"type":"thinking","thinking":""}}"#),
            ("content_block_delta", r#"{"index":0,"delta":{"type":"thinking_delta","thinking":"pondering"}}"#),
            ("content_block_delta", r#"{"index":0,"delta":{"type":"signature_delta","signature":"abc"}}"#),
            ("content_block_stop", r#"{"index":0}"#),
            ("content_block_start", r#"{"index":1,"content_block":{"type":"text","text":""}}"#),
            ("content_block_delta", r#"{"index":1,"delta":{"type":"text_delta","text":"hi"}}"#),
            ("content_block_stop", r#"{"index":1}"#),
            ("content_block_start", r#"{"index":2,"content_block":{"type":"tool_use","id":"tu_9","name":"bash","input":{}}}"#),
            ("content_block_delta", r#"{"index":2,"delta":{"type":"input_json_delta","partial_json":"{\"command\":"}}"#),
            ("content_block_delta", r#"{"index":2,"delta":{"type":"input_json_delta","partial_json":"\"ls\"}"}}"#),
            ("content_block_stop", r#"{"index":2}"#),
            ("message_delta", r#"{"delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":7}}"#),
        ];
        for (e, d) in evs {
            handle_event(e, d, &mut accs, &mut usage, &mut stop, &mut on_text).unwrap();
        }
        let reply = Reply {
            blocks: accs.into_iter().flatten().filter_map(finish_block).collect(),
            stop_reason: stop,
            usage,
        };
        assert_eq!(text, "hi");
        assert_eq!(reply.text(), "hi");
        assert_eq!(reply.stop_reason.as_deref(), Some("tool_use"));
        assert_eq!(reply.usage.input, 10);
        assert_eq!(reply.usage.cache_read, 4);
        assert_eq!(reply.usage.output, 7);
        match &reply.blocks[0] {
            Block::Thinking(v) => {
                assert_eq!(v["thinking"], "pondering");
                assert_eq!(v["signature"], "abc");
            }
            other => panic!("unexpected first block: {other:?}"),
        }
        match &reply.blocks[2] {
            Block::ToolUse { id, name, input } => {
                assert_eq!((id.as_str(), name.as_str()), ("tu_9", "bash"));
                assert_eq!(input["command"], "ls");
            }
            other => panic!("unexpected third block: {other:?}"),
        }
    }
}
