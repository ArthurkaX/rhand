//! Anthropic Messages API over raw HTTP with SSE streaming.

use anyhow::{Context, Result};
use futures_util::StreamExt;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use serde_json::{Value, json};

use crate::config::Config;
use crate::history::{Block, Msg};
use crate::llm::provider::{self, ApiError, Provider, Reply, RequestOptions, ToolChoice, Usage};
use crate::llm::sse::SseParser;

pub struct Anthropic {
    client: reqwest::Client,
    cfg: Config,
}

impl Anthropic {
    pub fn new(client: reqwest::Client, cfg: Config) -> Self {
        Self { client, cfg }
    }
}

impl Provider for Anthropic {
    fn request_prefix(
        &self,
        system: &str,
        tool_description: &str,
        history: &[Msg],
        options: &RequestOptions,
    ) -> super::prefix::Prefix {
        let body = build_body(
            &self.cfg,
            system,
            tool_description,
            history,
            options.clone(),
        );
        super::prefix::prefix_from_body(&body)
    }

    fn complete<'a>(
        &'a self,
        system: &'a str,
        tool_description: &'a str,
        history: &'a [Msg],
        options: RequestOptions,
        progress: &'a mut dyn FnMut(provider::Progress<'_>),
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Reply>> + 'a>> {
        Box::pin(self.complete_inner(system, tool_description, history, options, progress))
    }
}

impl Anthropic {
    async fn complete_inner(
        &self,
        system: &str,
        tool_description: &str,
        history: &[Msg],
        options: RequestOptions,
        progress: &mut dyn FnMut(provider::Progress<'_>),
    ) -> Result<Reply> {
        let url = format!("{}/v1/messages", self.cfg.base_url);
        let body = build_body(&self.cfg, system, tool_description, history, options);
        let payload = serde_json::to_vec(&body).context("serializing request")?;
        let hdrs = headers(&self.cfg)?;
        let resp =
            provider::send_with_retries(&self.client, &url, hdrs, &payload, "Anthropic", progress)
                .await?;
        read_stream(resp, progress).await
    }
}

fn is_official(base_url: &str) -> bool {
    reqwest::Url::parse(base_url)
        .ok()
        .and_then(|u| {
            u.host_str()
                .map(|h| h.eq_ignore_ascii_case("api.anthropic.com"))
        })
        .unwrap_or(false)
}

fn headers(cfg: &Config) -> Result<HeaderMap> {
    let mut h = HeaderMap::new();
    if cfg.auth_bearer {
        let v = HeaderValue::from_str(&format!("Bearer {}", cfg.api_key))
            .context("API key is not a valid header value")?;
        h.insert(AUTHORIZATION, v);
    } else {
        let key =
            HeaderValue::from_str(&cfg.api_key).context("API key is not a valid header value")?;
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
    provider::apply_custom_headers(&mut h, &cfg.headers);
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
                // Reasoning from an OpenAI-compatible API means nothing to Anthropic.
                b @ Block::Thinking(v) if b.is_signed_thinking() => content.push(v.clone()),
                Block::Thinking(_) => {}
                Block::ToolUse { id, name, input } => {
                    content
                        .push(json!({"type": "tool_use", "id": id, "name": name, "input": input}));
                }
                Block::ToolResult {
                    id,
                    content: c,
                    is_error,
                    ..
                } => {
                    content.push(json!({
                        "type": "tool_result",
                        "tool_use_id": id,
                        "content": c,
                        "is_error": is_error,
                    }));
                }
                Block::Image { media_type, data } => {
                    content.push(json!({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": data,
                        },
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

pub fn build_body(
    cfg: &Config,
    system: &str,
    tool_description: &str,
    history: &[Msg],
    options: RequestOptions,
) -> Value {
    let tools = if options.include_tools {
        json!([{
            "name": "bash",
            "description": tool_description,
            "input_schema": provider::tool_parameters(),
        }])
    } else {
        json!([])
    };
    let mut body = json!({
        "model": cfg.model,
        "max_tokens": options.max_tokens.unwrap_or(cfg.max_tokens),
        "system": [{
            "type": "text",
            "text": system,
            "cache_control": {"type": "ephemeral"},
        }],
        "messages": messages_json(history),
        "tools": tools,
        "stream": true,
        "thinking": {"type": "adaptive"},
    });
    if let Some(effort) = options.effort.as_deref().or(cfg.effort.as_deref()) {
        body["output_config"] = json!({"effort": effort});
    }
    if is_official(&cfg.base_url) {
        body["fallbacks"] = json!("default");
    }
    if options.include_tools && options.tools == ToolChoice::None {
        body["tool_choice"] = json!({"type": "none"});
    }
    body
}

/// Anthropic reports `input_tokens` **without** the cached prompt, so the
/// buckets are already disjoint here.
fn usage_of(v: &Value) -> Usage {
    let n = |k: &str| v.get(k).and_then(Value::as_u64).unwrap_or(0);
    let cache_read = v.get("cache_read_input_tokens").and_then(Value::as_u64);
    Usage {
        input: n("input_tokens"),
        output: n("output_tokens"),
        cache_read: cache_read.unwrap_or(0),
        cache_write: n("cache_creation_input_tokens"),
        cache_read_known: cache_read.is_some(),
    }
}

enum Acc {
    Thinking(Value),
    Text(String),
    ToolUse {
        id: String,
        name: String,
        json: String,
    },
}

async fn read_stream(
    resp: reqwest::Response,
    progress: &mut dyn FnMut(provider::Progress<'_>),
) -> Result<Reply> {
    let mut stream = resp.bytes_stream();
    let mut parser = SseParser::new();
    let mut accs: Vec<Option<Acc>> = Vec::new();
    let mut usage = Usage::default();
    let mut stop_reason: Option<String> = None;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("reading response stream")?;
        for ev in parser.push(&chunk) {
            handle_event(
                &ev.event,
                &ev.data,
                &mut accs,
                &mut usage,
                &mut stop_reason,
                progress,
            )?;
        }
    }
    for ev in parser.finish() {
        handle_event(
            &ev.event,
            &ev.data,
            &mut accs,
            &mut usage,
            &mut stop_reason,
            progress,
        )?;
    }

    let blocks = accs
        .into_iter()
        .flatten()
        .filter_map(finish_block)
        .collect::<Vec<_>>();
    Ok(Reply {
        blocks,
        stop_reason,
        usage,
    })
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
    progress: &mut dyn FnMut(provider::Progress<'_>),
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
                        progress(provider::Progress::Text(t));
                    }
                    Acc::Text(t.to_string())
                }
                "thinking" | "redacted_thinking" => {
                    let piece = block
                        .get("thinking")
                        .or_else(|| block.get("data"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if !piece.is_empty() {
                        progress(provider::Progress::Reasoning(piece));
                    }
                    Acc::Thinking(block.clone())
                }
                "tool_use" => {
                    let name = block.get("name").and_then(Value::as_str).unwrap_or("");
                    let id = block.get("id").and_then(Value::as_str).unwrap_or("");
                    if !name.is_empty() || !id.is_empty() {
                        progress(provider::Progress::ToolCall);
                    }
                    Acc::ToolUse {
                        id: id.to_string(),
                        name: name.to_string(),
                        json: String::new(),
                    }
                }
                other => {
                    progress(provider::Progress::Notice(&format!(
                        "ignoring content block type {other:?}"
                    )));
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
                    progress(provider::Progress::Text(piece));
                    t.push_str(piece);
                }
                Some(Acc::Thinking(val)) => {
                    let obj = val.as_object_mut();
                    match ty {
                        "thinking_delta" => {
                            let piece = delta.get("thinking").and_then(Value::as_str).unwrap_or("");
                            if !piece.is_empty() {
                                progress(provider::Progress::Reasoning(piece));
                            }
                            if let Some(obj) = obj {
                                let cur = obj.get("thinking").and_then(Value::as_str).unwrap_or("");
                                obj.insert(
                                    "thinking".into(),
                                    Value::String(format!("{cur}{piece}")),
                                );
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
                    let piece = delta
                        .get("partial_json")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if !piece.is_empty() {
                        progress(provider::Progress::ToolCall);
                    }
                    json.push_str(piece);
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
            let err = &v["error"];
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("unknown streaming error");
            let code = err
                .get("type")
                .or_else(|| err.get("code"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            return Err(ApiError::stream("Anthropic", code, msg).into());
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
                    Block::Thinking(
                        json!({"type": "thinking", "thinking": "hmm", "signature": "sig"}),
                    ),
                    Block::Text("running".into()),
                    Block::ToolUse {
                        id: "tu_1".into(),
                        name: "bash".into(),
                        input: json!({"command": "ls"}),
                    },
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
    fn serializes_an_image_block() {
        let history = vec![Msg {
            role: Role::User,
            blocks: vec![
                Block::Text("look: ".into()),
                Block::Image {
                    media_type: "image/png".into(),
                    data: "iVBORw0KGgo=".into(),
                },
                Block::Text(" compare".into()),
            ],
        }];
        let json = messages_json(&history);
        assert_eq!(
            json[0]["content"][0],
            json!({"type": "text", "text": "look: "})
        );
        assert_eq!(
            json[0]["content"][1],
            json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": "iVBORw0KGgo=",
                },
            })
        );
        assert_eq!(
            json[0]["content"][2],
            json!({
                "type": "text",
                "text": " compare",
                "cache_control": {"type": "ephemeral"},
            })
        );
    }

    #[test]
    fn configured_headers_are_sent() {
        let mut cfg = crate::config::test_config();
        cfg.headers
            .insert("x-custom-session", HeaderValue::from_static("ses_1"));
        cfg.headers
            .insert("anthropic-version", HeaderValue::from_static("custom"));
        let hdrs = headers(&cfg).unwrap();
        assert_eq!(
            hdrs.get("x-custom-session").unwrap().to_str().unwrap(),
            "ses_1"
        );
        assert_eq!(
            hdrs.get("anthropic-version").unwrap().to_str().unwrap(),
            "custom"
        );
    }

    #[test]
    fn summary_effort_overrides_the_main_model_only_for_that_request() {
        let cfg = crate::config::test_config();
        let body = build_body(
            &cfg,
            crate::compaction::SYSTEM,
            "",
            &[Msg::user_text("hi")],
            RequestOptions::summary(1024).with_effort(Some("low")),
        );
        assert_eq!(body["output_config"]["effort"], "low");
        let main = build_body(
            &cfg,
            "sys",
            "bash tool",
            &[Msg::user_text("hi")],
            RequestOptions::normal(ToolChoice::Auto),
        );
        assert_eq!(main["output_config"]["effort"], "high");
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
        let body = build_body(
            &cfg,
            "sys",
            "bash tool",
            &[Msg::user_text("hi")],
            RequestOptions::normal(ToolChoice::Auto),
        );
        assert!(body.get("temperature").is_none());
        assert!(body.get("top_p").is_none());
        assert_eq!(body["fallbacks"], "default");
        assert_eq!(body["thinking"]["type"], "adaptive");
        assert_eq!(body["output_config"]["effort"], "high");
        assert_eq!(body["max_tokens"], 32_000);
        assert_eq!(body["tools"][0]["name"], "bash");
        assert_eq!(
            body["tools"][0]["input_schema"]["required"][0],
            "description"
        );
        assert!(body["tools"][0]["input_schema"]["properties"]["command"].is_object());

        cfg.base_url = "https://proxy.example.com".into();
        let body = build_body(
            &cfg,
            "sys",
            "bash tool",
            &[Msg::user_text("hi")],
            RequestOptions::normal(ToolChoice::Auto),
        );
        assert!(body.get("fallbacks").is_none());
    }

    #[test]
    fn normalizes_usage_without_counting_cache_twice() {
        // Anthropic reports input_tokens *without* the cached prompt.
        let u = usage_of(&json!({
            "input_tokens": 100,
            "cache_read_input_tokens": 900,
            "cache_creation_input_tokens": 0,
            "output_tokens": 50,
        }));
        assert_eq!((u.input, u.cache_read, u.output), (100, 900, 50));
        assert!(u.cache_reported());
        assert_eq!(u.prompt(), 1000);
        // Cached tokens are counted once: 100 + 900 + 50, not 1000 + 900 + 50.
        assert_eq!(u.context(), 1050);
        let price = crate::config::Price {
            input: 4.0,
            output: 20.0,
            cache_read: 0.2,
            cache_write: 5.0,
        };
        let expected = (100.0 * 4.0 + 900.0 * 0.2 + 50.0 * 20.0) / 1_000_000.0;
        assert!((u.cost(&price) - expected).abs() < 1e-12);
    }

    #[test]
    fn cache_creation_is_part_of_the_prompt() {
        let u = usage_of(&json!({
            "input_tokens": 10,
            "cache_creation_input_tokens": 500,
            "output_tokens": 1,
        }));
        assert_eq!(u.prompt(), 510);
        assert_eq!(u.context(), 511);
        assert!(
            !u.cache_reported(),
            "missing cache_read_input_tokens is unknown"
        );
        let zero = usage_of(&json!({
            "input_tokens": 10,
            "cache_read_input_tokens": 0,
            "output_tokens": 1,
        }));
        assert!(zero.cache_reported(), "reported zero is a real zero");
    }

    #[test]
    fn stream_assembly_collects_text_thinking_and_tool_use() {
        let mut accs: Vec<Option<Acc>> = Vec::new();
        let mut usage = Usage::default();
        let mut stop = None;
        let mut text = String::new();
        let mut saw_reasoning = false;
        let mut saw_tool = false;
        let mut progress = |event: provider::Progress<'_>| match event {
            provider::Progress::Text(t) => text.push_str(t),
            provider::Progress::Reasoning(_) => saw_reasoning = true,
            provider::Progress::ToolCall => saw_tool = true,
            _ => {}
        };
        let evs = [
            (
                "message_start",
                r#"{"message":{"usage":{"input_tokens":10,"cache_read_input_tokens":4}}}"#,
            ),
            (
                "content_block_start",
                r#"{"index":0,"content_block":{"type":"thinking","thinking":""}}"#,
            ),
            (
                "content_block_delta",
                r#"{"index":0,"delta":{"type":"thinking_delta","thinking":"pondering"}}"#,
            ),
            (
                "content_block_delta",
                r#"{"index":0,"delta":{"type":"signature_delta","signature":"abc"}}"#,
            ),
            ("content_block_stop", r#"{"index":0}"#),
            (
                "content_block_start",
                r#"{"index":1,"content_block":{"type":"text","text":""}}"#,
            ),
            (
                "content_block_delta",
                r#"{"index":1,"delta":{"type":"text_delta","text":"hi"}}"#,
            ),
            ("content_block_stop", r#"{"index":1}"#),
            (
                "content_block_start",
                r#"{"index":2,"content_block":{"type":"tool_use","id":"tu_9","name":"bash","input":{}}}"#,
            ),
            (
                "content_block_delta",
                r#"{"index":2,"delta":{"type":"input_json_delta","partial_json":"{\"command\":"}}"#,
            ),
            (
                "content_block_delta",
                r#"{"index":2,"delta":{"type":"input_json_delta","partial_json":"\"ls\"}"}}"#,
            ),
            ("content_block_stop", r#"{"index":2}"#),
            (
                "message_delta",
                r#"{"delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":7}}"#,
            ),
        ];
        for (e, d) in evs {
            handle_event(e, d, &mut accs, &mut usage, &mut stop, &mut progress).unwrap();
        }
        let reply = Reply {
            blocks: accs
                .into_iter()
                .flatten()
                .filter_map(finish_block)
                .collect(),
            stop_reason: stop,
            usage,
        };
        assert_eq!(text, "hi");
        assert!(saw_reasoning, "thinking deltas must be observed");
        assert!(saw_tool, "tool-call deltas must be observed");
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

    #[test]
    fn summary_body_has_no_bash_tool_and_uses_the_summary_cap() {
        let cfg = crate::config::test_config();
        let prompt = "<conversation>\n[User]: hi\n</conversation>\n\nFORMAT";
        let body = build_body(
            &cfg,
            crate::compaction::SYSTEM,
            "",
            &[Msg::user_text(prompt)],
            RequestOptions::summary(16_384),
        );
        assert_eq!(body["max_tokens"], 16_384);
        assert_eq!(body["tools"], json!([]));
        assert!(body.get("tool_choice").is_none());
        assert_eq!(body["system"][0]["text"], crate::compaction::SYSTEM);
        assert_eq!(body["messages"][0]["content"][0]["text"], prompt);
        assert_eq!(body["thinking"]["type"], "adaptive");
    }
}
