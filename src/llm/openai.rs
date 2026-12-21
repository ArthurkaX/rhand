//! OpenAI-compatible Chat Completions API (OpenAI, custom gateways/proxies, local servers).

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use serde_json::{Value, json};

use crate::config::Config;
use crate::history::{self, Block, Msg, Role};
use crate::llm::provider::{self, ApiError, Provider, Reply, RequestOptions, ToolChoice, Usage};
use crate::llm::sse::SseParser;

pub struct OpenAi {
    client: reqwest::Client,
    cfg: Config,
}

impl OpenAi {
    pub fn new(client: reqwest::Client, cfg: Config) -> Self {
        Self { client, cfg }
    }
}

impl Provider for OpenAi {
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

impl OpenAi {
    async fn complete_inner(
        &self,
        system: &str,
        tool_description: &str,
        history: &[Msg],
        options: RequestOptions,
        progress: &mut dyn FnMut(provider::Progress<'_>),
    ) -> Result<Reply> {
        let url = format!("{}/chat/completions", self.cfg.base_url);
        let body = build_body(&self.cfg, system, tool_description, history, options);
        let payload = serde_json::to_vec(&body).context("serializing request")?;
        let hdrs = headers(&self.cfg)?;
        let resp =
            provider::send_with_retries(&self.client, &url, hdrs, &payload, "OpenAI", progress)
                .await?;
        read_stream(resp, progress).await
    }
}

fn headers(cfg: &Config) -> Result<HeaderMap> {
    let mut hdrs = HeaderMap::new();
    let key = HeaderValue::from_str(&format!("Bearer {}", cfg.api_key))
        .context("API key is not a valid header value")?;
    hdrs.insert(AUTHORIZATION, key);
    hdrs.insert("content-type", HeaderValue::from_static("application/json"));
    provider::apply_custom_headers(&mut hdrs, &cfg.headers);
    Ok(hdrs)
}

fn join_text(blocks: &[Block]) -> String {
    let mut out = String::new();
    for b in blocks {
        if let Block::Text(t) = b
            && !t.is_empty()
        {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(t);
        }
    }
    out
}

/// Whether earlier `reasoning_content` goes back to the model, and whether an assistant
/// tool-call message without any gets an empty one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Reasoning {
    send: bool,
    fill_empty: bool,
}

/// The model name without a gateway prefix or account suffix, lowercased:
/// `ollama/deepseek-v4.1-flash:1214` -> `deepseek-v4.1-flash:1214`.
fn model_slug(model: &str) -> String {
    let lower = model.to_lowercase();
    let last = lower.rsplit('/').next().unwrap_or("");
    last.split('@').next().unwrap_or("").to_string()
}

fn host(base_url: &str) -> String {
    let rest = base_url.split("://").nth(1).unwrap_or(base_url);
    let authority = rest.split('/').next().unwrap_or("");
    authority.split(':').next().unwrap_or("").to_lowercase()
}

/// `prefix` followed by a digit in `lo..=hi`.
fn starts_with_digit(slug: &str, prefix: &str, lo: char, hi: char) -> bool {
    slug.strip_prefix(prefix)
        .and_then(|rest| rest.chars().next())
        .is_some_and(|c| (lo..=hi).contains(&c))
}

/// DeepSeek, Kimi, GLM, MiniMax and Qwen think between tool calls and expect their earlier
/// `reasoning_content` back during a tool-call turn; without it they plan from scratch on
/// every call. DeepSeek and Kimi also reject a tool-call message that lacks the field.
fn reasoning_policy(base_url: &str, model: &str) -> Reasoning {
    let host = host(base_url);
    let slug = model_slug(model);
    let s = slug.as_str();
    let on_host = |hosts: &[&str]| hosts.iter().any(|h| host.ends_with(h));
    let strict_host = on_host(&[
        "deepseek.com",
        "moonshot.ai",
        "moonshot.cn",
        "kimi.ai",
        "kimi.com",
        "bigmodel.cn",
        "z.ai",
    ]);
    let deepseek = s.starts_with("deepseek-reasoner")
        || starts_with_digit(s, "deepseek-r", '0', '9')
        || starts_with_digit(s, "deepseek-v", '4', '9');
    let kimi = starts_with_digit(s, "kimi-k", '2', '9');
    let interleaved = strict_host
        || on_host(&[
            "minimax.io",
            "minimax.cn",
            "minimaxi.com",
            "aliyuncs.com",
            "qwencloud.com",
        ])
        || deepseek
        || kimi
        || s.starts_with("deepseek-v3.2")
        || s.starts_with("deepseek-flash")
        || starts_with_digit(s, "glm-4.", '5', '9')
        || starts_with_digit(s, "glm-", '5', '9')
        || starts_with_digit(s, "minimax-m", '2', '9')
        || starts_with_digit(s, "qwen", '3', '9')
        || s.starts_with("qwq");
    Reasoning {
        send: interleaved,
        fill_empty: interleaved && (strict_host || deepseek || kimi || s.starts_with("glm-")),
    }
}

/// Request fields for the reasoning effort. DeepSeek models switch thinking on with
/// `thinking`; V4 also takes `reasoning_effort`. `none`/`off` turns thinking off.
fn effort_fields(base_url: &str, model: &str, effort: &str) -> Value {
    let slug = model_slug(model);
    let off = matches!(effort, "none" | "off");
    let deepseek = host(base_url).ends_with("deepseek.com")
        || [
            "deepseek-reasoner",
            "deepseek-v3.2",
            "deepseek-v4",
            "deepseek-flash",
        ]
        .iter()
        .any(|p| slug.starts_with(p));
    if deepseek {
        if off {
            return json!({"thinking": {"type": "disabled"}});
        }
        let mut out = json!({"thinking": {"type": "enabled"}});
        if slug.starts_with("deepseek-v4") || slug.starts_with("deepseek-flash") {
            out["reasoning_effort"] = json!(effort);
        }
        return out;
    }
    json!({"reasoning_effort": effort})
}

/// The text of the message's `reasoning_content` blocks.
fn reasoning_text(blocks: &[Block]) -> Option<String> {
    let parts: Vec<&str> = blocks
        .iter()
        .filter_map(|b| match b {
            Block::Thinking(v)
                if v.get("type").and_then(Value::as_str) == Some(history::REASONING_CONTENT) =>
            {
                v.get("thinking").and_then(Value::as_str)
            }
            _ => None,
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("\n"))
}

/// Converts neutral history into OpenAI `messages`.
/// Tool results become `role: "tool"` messages; user text follows them as a separate message.
fn messages_json(history: &[Msg], reasoning: Reasoning) -> Vec<Value> {
    let mut out = Vec::new();
    for msg in history {
        match msg.role {
            Role::User => {
                for b in &msg.blocks {
                    if let Block::ToolResult { id, content, .. } = b {
                        out.push(json!({"role": "tool", "tool_call_id": id, "content": content}));
                    }
                }
                let has_images = msg.blocks.iter().any(|b| matches!(b, Block::Image { .. }));
                if has_images {
                    let mut parts = Vec::new();
                    for b in &msg.blocks {
                        match b {
                            Block::Text(t) if !t.is_empty() => {
                                parts.push(json!({"type": "text", "text": t}));
                            }
                            Block::Image { media_type, data } => {
                                let url = format!("data:{media_type};base64,{data}");
                                parts.push(json!({
                                    "type": "image_url",
                                    "image_url": {"url": url},
                                }));
                            }
                            _ => {}
                        }
                    }
                    if !parts.is_empty() {
                        out.push(json!({"role": "user", "content": parts}));
                    }
                } else {
                    let text = join_text(&msg.blocks);
                    if !text.is_empty() {
                        out.push(json!({"role": "user", "content": text}));
                    }
                }
            }
            Role::Assistant => {
                let tool_calls: Vec<Value> = msg
                    .blocks
                    .iter()
                    .filter_map(|b| match b {
                        Block::ToolUse { id, name, input } => Some(json!({
                            "id": id,
                            "type": "function",
                            "function": {"name": name, "arguments": input.to_string()},
                        })),
                        _ => None,
                    })
                    .collect();
                let text = join_text(&msg.blocks);
                let thought = reasoning
                    .send
                    .then(|| reasoning_text(&msg.blocks))
                    .flatten();
                let mut m = if !tool_calls.is_empty() {
                    json!({
                        "role": "assistant",
                        "content": text,
                        "tool_calls": tool_calls,
                    })
                } else if !text.is_empty() {
                    json!({"role": "assistant", "content": text})
                } else {
                    continue;
                };
                match thought {
                    Some(t) => m["reasoning_content"] = json!(t),
                    None if reasoning.fill_empty && m.get("tool_calls").is_some() => {
                        m["reasoning_content"] = json!("");
                    }
                    None => {}
                }
                out.push(m);
            }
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
    let mut messages = vec![json!({"role": "system", "content": system})];
    messages.extend(messages_json(
        history,
        reasoning_policy(&cfg.base_url, &cfg.model),
    ));
    let tools = if options.include_tools {
        json!([{
            "type": "function",
            "function": {
                "name": "bash",
                "description": tool_description,
                "parameters": provider::tool_parameters(),
            },
        }])
    } else {
        json!([])
    };
    let mut body = json!({
        "model": cfg.model,
        "messages": messages,
        "tools": tools,
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    if let Some(max_tokens) = options.max_tokens {
        let slug = model_slug(&cfg.model);
        let key = if ["o1", "o3", "o4", "gpt-5", "gpt-6"]
            .iter()
            .any(|prefix| slug.starts_with(prefix))
        {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        body[key] = json!(max_tokens);
    }
    if let Some(effort) = options.effort.as_deref().or(cfg.effort.as_deref())
        && !effort.is_empty()
        && let Value::Object(fields) = effort_fields(&cfg.base_url, &cfg.model, effort)
    {
        for (k, v) in fields {
            body[k] = v;
        }
    }
    if options.include_tools && options.tools == ToolChoice::None {
        body["tool_choice"] = json!("none");
    }
    body
}

/// OpenAI's `prompt_tokens` **includes** `prompt_tokens_details.cached_tokens`,
/// so the cached part is subtracted to keep the buckets disjoint.
fn openai_usage(u: &Value) -> Usage {
    let prompt = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
    let cached = u
        .pointer("/prompt_tokens_details/cached_tokens")
        .and_then(Value::as_u64);
    let cache_read = cached.unwrap_or(0);
    Usage {
        input: prompt.saturating_sub(cache_read),
        output: u
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_read,
        cache_write: 0,
        cache_read_known: cached.is_some(),
    }
}

fn map_finish(reason: &str) -> &'static str {
    match reason {
        "tool_calls" | "function_call" => "tool_use",
        "length" => "max_tokens",
        "content_filter" => "content_filter",
        "refusal" => "refusal",
        _ => "end_turn",
    }
}

struct ToolAcc {
    id: String,
    name: String,
    args: String,
}

async fn read_stream(
    resp: reqwest::Response,
    progress: &mut dyn FnMut(provider::Progress<'_>),
) -> Result<Reply> {
    let mut stream = resp.bytes_stream();
    let mut parser = SseParser::new();
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tools: Vec<Option<ToolAcc>> = Vec::new();
    let mut usage = Usage::default();
    let mut finish: Option<String> = None;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("reading response stream")?;
        for ev in parser.push(&chunk) {
            handle_chunk(
                &ev.data,
                &mut text,
                &mut reasoning,
                &mut tools,
                &mut usage,
                &mut finish,
                progress,
            )?;
        }
    }
    for ev in parser.finish() {
        handle_chunk(
            &ev.data,
            &mut text,
            &mut reasoning,
            &mut tools,
            &mut usage,
            &mut finish,
            progress,
        )?;
    }

    let mut blocks = Vec::new();
    if !reasoning.is_empty() {
        blocks.push(history::reasoning_block(reasoning));
    }
    if !text.is_empty() {
        blocks.push(Block::Text(text));
    }
    for tool in tools.into_iter().flatten() {
        if tool.name.is_empty() {
            continue;
        }
        let input = if tool.args.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str(&tool.args).unwrap_or_else(|_| json!({}))
        };
        blocks.push(Block::ToolUse {
            id: tool.id,
            name: tool.name,
            input,
        });
    }
    Ok(Reply {
        blocks,
        stop_reason: finish.as_deref().map(map_finish).map(str::to_string),
        usage,
    })
}

fn handle_chunk(
    data: &str,
    text: &mut String,
    reasoning: &mut String,
    tools: &mut Vec<Option<ToolAcc>>,
    usage: &mut Usage,
    finish: &mut Option<String>,
    progress: &mut dyn FnMut(provider::Progress<'_>),
) -> Result<()> {
    let data = data.trim();
    if data.is_empty() || data == "[DONE]" {
        return Ok(());
    }
    let v: Value = match serde_json::from_str(data) {
        Ok(v) => v,
        Err(_) => return Ok(()),
    };
    if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("unknown streaming error");
        let code = err
            .get("code")
            .or_else(|| err.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        return Err(ApiError::stream("OpenAI", code, msg).into());
    }
    if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
        usage.add(openai_usage(u));
    }
    let Some(choice) = v.get("choices").and_then(|c| c.get(0)) else {
        return Ok(());
    };
    if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
        *finish = Some(reason.to_string());
    }
    let delta = &choice["delta"];
    if let Some(piece) = delta
        .get("reasoning_content")
        .or_else(|| delta.get("reasoning"))
        .and_then(Value::as_str)
    {
        if !piece.is_empty() {
            progress(provider::Progress::Reasoning(piece));
        }
        reasoning.push_str(piece);
    }
    if let Some(piece) = delta.get("content").and_then(Value::as_str)
        && !piece.is_empty()
    {
        progress(provider::Progress::Text(piece));
        text.push_str(piece);
    }
    if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
        let mut substantive = false;
        for call in calls {
            let idx = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            if tools.len() <= idx {
                tools.resize_with(idx + 1, || None);
            }
            let acc = tools[idx].get_or_insert_with(|| ToolAcc {
                id: String::new(),
                name: String::new(),
                args: String::new(),
            });
            if let Some(id) = call.get("id").and_then(Value::as_str)
                && !id.is_empty()
            {
                acc.id = id.to_string();
                substantive = true;
            }
            if let Some(name) = call.pointer("/function/name").and_then(Value::as_str)
                && !name.is_empty()
            {
                acc.name = name.to_string();
                substantive = true;
            }
            if let Some(args) = call.pointer("/function/arguments").and_then(Value::as_str)
                && !args.is_empty()
            {
                acc.args.push_str(args);
                substantive = true;
            }
        }
        if substantive {
            progress(provider::Progress::ToolCall);
        }
    }
    Ok(())
}

/// Lists the models an OpenAI-compatible service advertises at `GET /models`.
pub async fn list_models(
    client: &reqwest::Client,
    base_url: &str,
    api_key: &str,
    extra: &HeaderMap,
) -> Result<Vec<String>> {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let mut hdrs = HeaderMap::new();
    if !api_key.is_empty() {
        let key = HeaderValue::from_str(&format!("Bearer {api_key}"))
            .context("API key is not a valid header value")?;
        hdrs.insert(AUTHORIZATION, key);
    }
    provider::apply_custom_headers(&mut hdrs, extra);
    let request = client
        .get(&url)
        .timeout(std::time::Duration::from_secs(10))
        .headers(hdrs);
    let response = request.send().await.with_context(|| format!("GET {url}"))?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        let detail = body.trim();
        if detail.is_empty() {
            bail!("GET {url}: HTTP {status}");
        }
        bail!("GET {url}: HTTP {status}: {detail}");
    }
    let value: Value = response
        .json()
        .await
        .context("parsing the /models response")?;
    parse_models(&value)
}

fn parse_models(value: &Value) -> Result<Vec<String>> {
    if let Some(data) = value.get("data").and_then(Value::as_array) {
        return Ok(data
            .iter()
            .filter_map(|model| model.get("id").and_then(Value::as_str))
            .filter(|id| !id.is_empty())
            .map(str::to_string)
            .collect());
    }
    if let Some(models) = value.get("models").and_then(Value::as_array) {
        return Ok(models
            .iter()
            .filter(|model| {
                model
                    .get("visibility")
                    .and_then(Value::as_str)
                    .unwrap_or("list")
                    == "list"
            })
            .filter_map(|model| {
                model
                    .get("slug")
                    .or_else(|| model.get("id"))
                    .and_then(Value::as_str)
            })
            .filter(|id| !id.is_empty())
            .map(str::to_string)
            .collect());
    }
    bail!("unexpected /models response: expected a `data` array")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_history() -> Vec<Msg> {
        vec![
            Msg::user_text("do it"),
            Msg {
                role: Role::Assistant,
                blocks: vec![
                    Block::Thinking(json!({"type": "thinking", "thinking": "secret"})),
                    Block::Text("running".into()),
                    Block::ToolUse {
                        id: "call_1".into(),
                        name: "bash".into(),
                        input: json!({"command": "ls"}),
                    },
                ],
            },
            Msg {
                role: Role::User,
                blocks: vec![
                    Block::ToolResult {
                        id: "call_1".into(),
                        n: 1,
                        content: "#1 exit=0 0.1s\nfile".into(),
                        is_error: false,
                    },
                    Block::Text("and then continue".into()),
                ],
            },
        ]
    }

    #[test]
    fn context_block_and_task_keep_the_freehand_spacing() {
        let blocks = vec![
            Block::Text("<context>\n<environment>\n</environment>\n</context>\n\n".into()),
            Block::Text("do it".into()),
        ];
        assert_eq!(
            join_text(&blocks),
            "<context>\n<environment>\n</environment>\n</context>\n\ndo it"
        );
        assert_eq!(
            join_text(&[Block::Text("a".into()), Block::Text("b".into())]),
            "a\nb"
        );
    }

    #[test]
    fn converts_history_to_openai_messages() {
        let msgs = messages_json(&sample_history(), Reasoning::default());
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0], json!({"role": "user", "content": "do it"}));
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[1]["content"], "running");
        assert_eq!(msgs[1]["tool_calls"][0]["id"], "call_1");
        assert_eq!(msgs[1]["tool_calls"][0]["type"], "function");
        assert_eq!(msgs[1]["tool_calls"][0]["function"]["name"], "bash");
        assert_eq!(
            msgs[1]["tool_calls"][0]["function"]["arguments"],
            "{\"command\":\"ls\"}"
        );
        assert!(
            msgs[1].to_string().find("secret").is_none(),
            "thinking must not be sent"
        );
        assert!(msgs[1].get("reasoning_content").is_none());
        assert_eq!(msgs[2]["role"], "tool");
        assert_eq!(msgs[2]["tool_call_id"], "call_1");
        assert_eq!(
            msgs[3],
            json!({"role": "user", "content": "and then continue"})
        );
    }

    #[test]
    fn serializes_an_image_block_as_a_data_url() {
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
        let msgs = messages_json(&history, Reasoning::default());
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(
            msgs[0]["content"],
            json!([
                {"type": "text", "text": "look: "},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                },
                {"type": "text", "text": " compare"},
            ])
        );
    }

    #[test]
    fn body_uses_function_tools_and_include_usage() {
        let cfg = crate::config::test_config();
        let body = build_body(
            &cfg,
            "sys",
            "bash tool",
            &[Msg::user_text("hi")],
            RequestOptions::normal(ToolChoice::Auto),
        );
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][0]["content"], "sys");
        assert_eq!(body["messages"][1]["content"], "hi");
        assert_eq!(body["tools"][0]["type"], "function");
        assert_eq!(body["tools"][0]["function"]["name"], "bash");
        assert_eq!(
            body["tools"][0]["function"]["parameters"]["required"][0],
            "description"
        );
        assert!(body["tools"][0]["function"]["parameters"]["properties"]["command"].is_object());
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_options"]["include_usage"], true);
        assert!(body.get("temperature").is_none());
        assert_eq!(body["reasoning_effort"], "high");
        let mut no_effort = cfg.clone();
        no_effort.effort = None;
        let body = build_body(
            &no_effort,
            "sys",
            "bash tool",
            &[Msg::user_text("hi")],
            RequestOptions::normal(ToolChoice::Auto),
        );
        assert!(body.get("reasoning_effort").is_none());
    }

    #[test]
    fn per_request_effort_overrides_the_main_model_and_deepseek_none_disables_thinking() {
        let mut cfg = crate::config::test_config();
        cfg.model = "gpt-5".into();
        let body = build_body(
            &cfg,
            "sys",
            "bash tool",
            &[Msg::user_text("hi")],
            RequestOptions::summary(1024).with_effort(Some("none")),
        );
        assert_eq!(body["reasoning_effort"], "none");

        cfg.model = "deepseek-v4.1-flash:1214".into();
        cfg.base_url = "https://api.deepseek.com".into();
        let body = build_body(
            &cfg,
            crate::compaction::SYSTEM,
            "",
            &[Msg::user_text("hi")],
            RequestOptions::summary(1024).with_effort(Some("none")),
        );
        assert_eq!(body["thinking"]["type"], "disabled");
        assert!(body.get("reasoning_effort").is_none());

        // The main model config was not changed by the per-request override.
        let main = build_body(
            &cfg,
            "sys",
            "bash tool",
            &[Msg::user_text("hi")],
            RequestOptions::normal(ToolChoice::Auto),
        );
        assert_eq!(main["thinking"]["type"], "enabled");
        assert_eq!(main["reasoning_effort"], "high");
    }

    #[test]
    fn configured_headers_are_sent() {
        let mut cfg = crate::config::test_config();
        cfg.headers
            .insert("x-custom-session", HeaderValue::from_static("ses_1"));
        cfg.headers
            .insert("content-type", HeaderValue::from_static("custom/type"));
        let hdrs = headers(&cfg).unwrap();
        assert_eq!(
            hdrs.get("x-custom-session").unwrap().to_str().unwrap(),
            "ses_1"
        );
        assert_eq!(
            hdrs.get("content-type").unwrap().to_str().unwrap(),
            "custom/type"
        );
    }

    #[test]
    fn finish_reasons_map_to_neutral_ones() {
        assert_eq!(map_finish("tool_calls"), "tool_use");
        assert_eq!(map_finish("length"), "max_tokens");
        assert_eq!(map_finish("content_filter"), "content_filter");
        assert_eq!(map_finish("refusal"), "refusal");
        assert_eq!(map_finish("stop"), "end_turn");
    }

    #[test]
    fn assembles_streamed_text_tool_calls_and_usage() {
        let chunks = [
            r#"{"choices":[{"index":0,"delta":{"reasoning_content":"think "}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"role":"assistant","content":"I will "}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":"run ls."}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_7","type":"function","function":{"name":"bash","arguments":"{\"comm"}}]}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"and\":\"ls -la\"}"}}]}}]}"#,
            r#"{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
            r#"{"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":30,"prompt_tokens_details":{"cached_tokens":90}}}"#,
            "[DONE]",
        ];
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut tools: Vec<Option<ToolAcc>> = Vec::new();
        let mut usage = Usage::default();
        let mut finish = None;
        let mut streamed = String::new();
        let mut saw_reasoning = false;
        let mut saw_tool = false;
        let mut progress = |event: provider::Progress<'_>| match event {
            provider::Progress::Text(t) => streamed.push_str(t),
            provider::Progress::Reasoning(_) => saw_reasoning = true,
            provider::Progress::ToolCall => saw_tool = true,
            _ => {}
        };
        for c in chunks {
            handle_chunk(
                c,
                &mut text,
                &mut reasoning,
                &mut tools,
                &mut usage,
                &mut finish,
                &mut progress,
            )
            .unwrap();
        }
        let mut blocks = Vec::new();
        if !text.is_empty() {
            blocks.push(Block::Text(text.clone()));
        }
        for t in tools.into_iter().flatten() {
            let input = serde_json::from_str(&t.args).unwrap_or_default();
            blocks.push(Block::ToolUse {
                id: t.id,
                name: t.name,
                input,
            });
        }
        assert_eq!(streamed, "I will run ls.");
        assert!(saw_reasoning, "reasoning deltas must be observed");
        assert!(saw_tool, "tool-call deltas must be observed");
        assert_eq!(reasoning, "think ");
        assert_eq!(text, "I will run ls.");
        assert_eq!(finish.as_deref(), Some("tool_calls"));
        // prompt_tokens (120) includes cached (90): input must stay disjoint.
        assert_eq!((usage.input, usage.cache_read, usage.output), (30, 90, 30));
        assert_eq!(usage.prompt(), 120);
        assert_eq!(usage.context(), 150);
        match &blocks[1] {
            Block::ToolUse { id, name, input } => {
                assert_eq!(id, "call_7");
                assert_eq!(name, "bash");
                assert_eq!(input["command"], "ls -la");
            }
            other => panic!("unexpected block: {other:?}"),
        }
    }

    #[test]
    fn normalizes_usage_without_counting_cache_twice() {
        let u = openai_usage(&json!({
            "prompt_tokens": 1000,
            "completion_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": 900},
        }));
        assert_eq!((u.input, u.cache_read, u.output), (100, 900, 50));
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
    fn handles_usage_without_cache_details() {
        let u = openai_usage(&json!({"prompt_tokens": 100, "completion_tokens": 7}));
        assert_eq!((u.input, u.cache_read, u.output), (100, 0, 7));
        assert!(
            !u.cache_reported(),
            "missing cached_tokens is unknown, not zero"
        );
        let zero = openai_usage(&json!({
            "prompt_tokens": 100,
            "completion_tokens": 7,
            "prompt_tokens_details": {"cached_tokens": 0},
        }));
        assert!(zero.cache_reported(), "reported zero is a real zero");
    }

    #[test]
    fn ignores_done_and_empty_chunks() {
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut tools: Vec<Option<ToolAcc>> = Vec::new();
        let mut usage = Usage::default();
        let mut finish = None;
        let mut progress = |_: provider::Progress<'_>| {};
        handle_chunk(
            "[DONE]",
            &mut text,
            &mut reasoning,
            &mut tools,
            &mut usage,
            &mut finish,
            &mut progress,
        )
        .unwrap();
        handle_chunk(
            "",
            &mut text,
            &mut reasoning,
            &mut tools,
            &mut usage,
            &mut finish,
            &mut progress,
        )
        .unwrap();
        handle_chunk(
            "{}",
            &mut text,
            &mut reasoning,
            &mut tools,
            &mut usage,
            &mut finish,
            &mut progress,
        )
        .unwrap();
        assert!(text.is_empty() && tools.is_empty() && finish.is_none());
    }

    fn one_http_response(status: &str, body: &str) -> (String, std::thread::JoinHandle<String>) {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let response = format!(
            "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut head = Vec::new();
            let mut buf = [0u8; 1024];
            while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = stream.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                head.extend_from_slice(&buf[..n]);
            }
            stream.write_all(response.as_bytes()).unwrap();
            String::from_utf8_lossy(&head).into_owned()
        });
        (format!("http://{addr}/v1"), server)
    }

    #[test]
    fn parses_openai_and_plan_model_lists() {
        let list = parse_models(&json!({
            "object": "list",
            "data": [{"id": "gpt-b"}, {"id": ""}, {"missing": true}, {"id": "gpt-a"}]
        }))
        .unwrap();
        assert_eq!(list, ["gpt-b", "gpt-a"]);
        let list = parse_models(&json!({
            "models": [
                {"slug": "m1", "visibility": "list"},
                {"slug": "hidden", "visibility": "hidden"},
                {"id": "m2"}
            ]
        }))
        .unwrap();
        assert_eq!(list, ["m1", "m2"]);
        assert!(parse_models(&json!({"error": "no models"})).is_err());
    }

    #[tokio::test]
    async fn lists_models_from_the_service() {
        let (base, server) = one_http_response(
            "200 OK",
            r#"{"object":"list","data":[{"id":"gpt-a"},{"id":"gpt-b"}]}"#,
        );
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let mut extra = HeaderMap::new();
        extra.insert("x-custom-session", HeaderValue::from_static("ses_1"));
        let models = list_models(&client, &base, "sk-test", &extra)
            .await
            .unwrap();
        assert_eq!(models, ["gpt-a", "gpt-b"]);
        let request = server.join().unwrap();
        assert!(request.starts_with("GET /v1/models HTTP/1.1"), "{request}");
        assert!(
            request
                .to_ascii_lowercase()
                .contains("authorization: bearer sk-test"),
            "{request}"
        );
        assert!(
            request
                .to_ascii_lowercase()
                .contains("x-custom-session: ses_1"),
            "{request}"
        );
    }

    #[tokio::test]
    async fn reports_http_errors_from_models() {
        let (base, server) =
            one_http_response("401 Unauthorized", r#"{"error":{"message":"bad key"}}"#);
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let err = list_models(&client, &base, "wrong", &HeaderMap::new())
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("401") && err.contains("bad key"), "{err}");
        let _ = server.join().unwrap();
    }

    fn deepseek_history() -> Vec<Msg> {
        vec![
            Msg::user_text("do it"),
            Msg {
                role: Role::Assistant,
                blocks: vec![
                    history::reasoning_block("plan: run ls"),
                    Block::ToolUse {
                        id: "call_1".into(),
                        name: "bash".into(),
                        input: json!({"command": "ls"}),
                    },
                ],
            },
            Msg {
                role: Role::User,
                blocks: vec![Block::ToolResult {
                    id: "call_1".into(),
                    n: 1,
                    content: "file".into(),
                    is_error: false,
                }],
            },
            Msg {
                role: Role::Assistant,
                blocks: vec![Block::ToolUse {
                    id: "call_2".into(),
                    name: "bash".into(),
                    input: json!({"command": "pwd"}),
                }],
            },
        ]
    }

    #[test]
    fn deepseek_gets_its_reasoning_back() {
        let policy = reasoning_policy(
            "http://127.0.0.1:8080/v1",
            "ollama/deepseek-v4.1-flash:1214",
        );
        assert_eq!(
            policy,
            Reasoning {
                send: true,
                fill_empty: true
            }
        );
        let msgs = messages_json(&deepseek_history(), policy);
        assert_eq!(msgs[1]["reasoning_content"], "plan: run ls");
        // A tool-call message without reasoning still carries the field.
        assert_eq!(msgs[3]["reasoning_content"], "");
    }

    #[test]
    fn other_models_get_no_reasoning_fields() {
        let policy = reasoning_policy("https://api.openai.com/v1", "gpt-5");
        assert_eq!(policy, Reasoning::default());
        let msgs = messages_json(&deepseek_history(), policy);
        assert!(msgs.iter().all(|m| m.get("reasoning_content").is_none()));
    }

    #[test]
    fn deepseek_effort_turns_thinking_on() {
        let url = "http://h:8080/v1";
        assert_eq!(
            effort_fields(url, "ollama/deepseek-v4.1-flash", "medium"),
            json!({"thinking": {"type": "enabled"}, "reasoning_effort": "medium"})
        );
        assert_eq!(
            effort_fields(url, "deepseek-v4.1-flash", "none"),
            json!({"thinking": {"type": "disabled"}})
        );
        assert_eq!(
            effort_fields(url, "deepseek-reasoner", "high"),
            json!({"thinking": {"type": "enabled"}})
        );
        assert_eq!(
            effort_fields(url, "gpt-5", "low"),
            json!({"reasoning_effort": "low"})
        );
    }

    #[test]
    fn streamed_reasoning_becomes_a_thinking_block() {
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut tools: Vec<Option<ToolAcc>> = Vec::new();
        let mut usage = Usage::default();
        let mut finish = None;
        let mut progress = |_: provider::Progress<'_>| {};
        for c in [
            r#"{"choices":[{"delta":{"reasoning_content":"think "}}]}"#,
            r#"{"choices":[{"delta":{"reasoning_content":"more"}}]}"#,
        ] {
            handle_chunk(
                c,
                &mut text,
                &mut reasoning,
                &mut tools,
                &mut usage,
                &mut finish,
                &mut progress,
            )
            .unwrap();
        }
        assert_eq!(reasoning, "think more");
        assert!(text.is_empty());
    }

    #[test]
    fn summary_body_matches_the_freehand_reference_shape() {
        let mut cfg = crate::config::test_config();
        cfg.model = "ollama/deepseek-v4.1-flash:1214".into();
        cfg.effort = Some("medium".into());
        let prompt = "<conversation>\n[User]: hi\n</conversation>\n\nFORMAT";
        let body = build_body(
            &cfg,
            crate::compaction::SYSTEM,
            "",
            &[Msg::user_text(prompt)],
            RequestOptions::summary(16_384),
        );
        let mut keys: Vec<&str> = body
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "max_tokens",
                "messages",
                "model",
                "reasoning_effort",
                "stream",
                "stream_options",
                "thinking",
                "tools",
            ]
        );
        assert_eq!(body["max_tokens"], 16_384);
        assert_eq!(body["tools"], json!([]));
        assert!(body.get("tool_choice").is_none());
        assert_eq!(
            body["messages"][0],
            json!({"role": "system", "content": crate::compaction::SYSTEM})
        );
        assert_eq!(
            body["messages"][1],
            json!({"role": "user", "content": prompt})
        );
        assert_eq!(body["thinking"], json!({"type": "enabled"}));
        assert_eq!(body["reasoning_effort"], "medium");
    }
}
