//! Provider-neutral pieces: the `Provider` trait, reply types, the tool schema
//! and shared HTTP retry handling.

use anyhow::{Context, Result};
use reqwest::header::HeaderMap;
use serde_json::{Value, json};
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use crate::config::Price;
use crate::history::{Block, Msg};

/// Token usage normalized to disjoint buckets: `input` never includes cached tokens,
/// so adding the fields never counts a cached token twice.
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    /// Whether the provider actually reported cached prompt tokens. A reported
    /// zero is known; a missing field leaves this false and `cache_read` is not
    /// a real zero for cache/reuse diagnostics.
    pub cache_read_known: bool,
}

impl Usage {
    /// Whether cached prompt tokens were reported (a nonzero legacy value also counts).
    pub fn cache_reported(&self) -> bool {
        self.cache_read_known || self.cache_read > 0
    }

    /// Applies a partial usage report (streaming events repeat fields).
    pub fn add(&mut self, other: Usage) {
        // Fields the API repeats are overwritten; missing ones stay as they were.
        if other.input > 0 {
            self.input = other.input;
        }
        if other.output > 0 {
            self.output = other.output;
        }
        if other.cache_reported() {
            self.cache_read = other.cache_read;
            self.cache_read_known = true;
        }
        if other.cache_write > 0 {
            self.cache_write = other.cache_write;
        }
    }

    /// Accumulates a finished reply into a running total.
    pub fn plus(&mut self, other: Usage) {
        self.input += other.input;
        self.output += other.output;
        self.cache_read += other.cache_read;
        self.cache_write += other.cache_write;
    }

    /// All prompt tokens of one request, cached ones included.
    pub fn prompt(&self) -> u64 {
        self.input + self.cache_read + self.cache_write
    }

    /// Size of the context after a reply: everything sent plus everything produced.
    pub fn context(&self) -> u64 {
        self.prompt() + self.output
    }

    /// USD cost of this usage at `price` (USD per million tokens).
    pub fn cost(&self, price: &Price) -> f64 {
        (self.input as f64 * price.input
            + self.cache_read as f64 * price.cache_read
            + self.cache_write as f64 * price.cache_write
            + self.output as f64 * price.output)
            / 1_000_000.0
    }
}

/// What a request tells the user while it runs: streamed text and notices
/// (retries, protocol surprises) that both consumers show in their own way.
pub enum Progress<'a> {
    Text(&'a str),
    /// A non-empty reasoning delta; the feed does not show it while streaming.
    Reasoning(&'a str),
    /// A non-empty tool-call start or argument delta; used for timing only.
    ToolCall,
    Notice(&'a str),
    /// Waiting before a retry: how long and what happened.
    Retry {
        seconds: u64,
        text: &'a str,
    },
}

/// Whether the model may call tools on this request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
}

/// Per-request knobs. A summary request has an empty tool list and its own output cap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestOptions {
    pub tools: ToolChoice,
    pub include_tools: bool,
    pub max_tokens: Option<u32>,
    /// Per-request effort override; `None` uses the configured effort.
    pub effort: Option<String>,
}

impl RequestOptions {
    pub fn normal(tools: ToolChoice) -> Self {
        Self {
            tools,
            include_tools: true,
            max_tokens: None,
            effort: None,
        }
    }

    pub fn summary(max_tokens: u32) -> Self {
        Self {
            tools: ToolChoice::None,
            include_tools: false,
            max_tokens: Some(max_tokens),
            effort: None,
        }
    }

    /// Overrides the configured effort for this request only.
    pub fn with_effort(mut self, effort: Option<&str>) -> Self {
        self.effort = effort.map(str::to_string);
        self
    }
}

/// An API failure that preserves the HTTP status, response body and error code
/// so the agent can recognise a rejected transcript edit.
#[derive(Debug)]
pub struct ApiError {
    pub status: u16,
    pub body: String,
    pub code: String,
    message: String,
}

impl ApiError {
    pub fn stream(label: &str, code: String, message: &str) -> Self {
        Self {
            status: 200,
            body: message.to_string(),
            code,
            message: format!("{label} stream error: {message}"),
        }
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ApiError {}

fn api_parts(error: &anyhow::Error) -> (u16, String, String) {
    for cause in error.chain() {
        if let Some(api) = cause.downcast_ref::<ApiError>() {
            return (api.status, api.body.clone(), api.code.clone());
        }
    }
    let text = format!("{error:#}");
    let lower = text.to_lowercase();
    let status = text_status(&lower).unwrap_or_else(|| {
        if lower.contains("stream error")
            || lower.contains("invalid_request_error")
            || lower.contains("validation_error")
        {
            200
        } else {
            0
        }
    });
    let code = if lower.contains("validation_error") {
        "validation_error".to_string()
    } else if lower.contains("invalid_request_error") {
        "invalid_request_error".to_string()
    } else if status == 200 {
        "stream".to_string()
    } else {
        String::new()
    };
    (status, text, code)
}

fn text_status(lower: &str) -> Option<u16> {
    for needle in [" returned ", "http ", "status "] {
        if let Some(pos) = lower.find(needle) {
            let rest = &lower[pos + needle.len()..];
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            if let Ok(status) = digits.parse::<u16>() {
                return Some(status);
            }
        }
    }
    None
}

fn content_schema_rejection(body: &str) -> bool {
    let lower = body.to_lowercase();
    let mentions_content = (lower.contains("messages[")
        || lower.contains("messages.")
        || lower.contains("input[")
        || lower.contains("input."))
        && lower.contains(".content");
    let schema = lower.contains("missing field")
        || lower.contains("invalid type")
        || lower.contains("unknown variant")
        || lower.contains("unknown field");
    mentions_content && schema
}

fn tool_history_rejection(body: &str) -> bool {
    let lower = body.to_lowercase();
    lower.contains("no tool call found for function call output")
        || lower.contains("`tool_use` ids were found without `tool_result` blocks")
        || lower.contains("no tool output found for function call")
        || lower.contains("must be followed by tool messages responding to each")
        || lower.contains("number of function response parts")
        || lower.contains("not the same number of function calls and responses")
}

/// Why the API rejected an edited transcript, with the error text for the note.
pub fn transcript_rejection(error: &anyhow::Error) -> Option<(String, String)> {
    let (status, body, code) = api_parts(error);
    let rejected = if status == 400 {
        true
    } else if status == 422 {
        content_schema_rejection(&body)
    } else if status == 200 {
        let code_ok = code.is_empty()
            || code == "validation_error"
            || code == "invalid_request_error"
            || code == "stream";
        code_ok && tool_history_rejection(&body)
    } else {
        false
    };
    if !rejected {
        return None;
    }
    let reason = if status == 400 || status == 422 {
        format!("HTTP {status}")
    } else {
        "stream validation".to_string()
    };
    let detail = if body.trim().is_empty() {
        format!("{error:#}")
    } else {
        body
    };
    Some((reason, detail))
}

pub fn rejects_transcript_edit(error: &anyhow::Error) -> bool {
    transcript_rejection(error).is_some()
}

/// Whether the endpoint or model rejected an image part of the request.
pub fn image_rejection(error: &anyhow::Error) -> bool {
    let (status, body, _) = api_parts(error);
    let lower = body.to_lowercase();
    let mentions_image =
        lower.contains("image") || lower.contains("vision") || lower.contains("multimodal");
    mentions_image && matches!(status, 200 | 400 | 413 | 415 | 422)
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

/// Streams one assistant reply from a provider.
pub trait Provider: Send + Sync {
    /// Local hashes of the request components and message prefixes. Production
    /// providers override this to hash the exact body they build; the default
    /// hashes the provider-neutral inputs for stubs and custom providers.
    /// It never mutates or replaces the request.
    fn request_prefix(
        &self,
        system: &str,
        tool_description: &str,
        history: &[Msg],
        options: &RequestOptions,
    ) -> super::prefix::Prefix {
        let messages: Vec<Value> = history
            .iter()
            .map(|msg| serde_json::to_value(msg).unwrap_or(Value::Null))
            .collect();
        let body = json!({
            "system": system,
            "tools": {
                "description": tool_description,
                "schema": tool_parameters(),
            },
            "messages": messages,
            "options": {
                "include_tools": options.include_tools,
                "tool_choice": match options.tools {
                    ToolChoice::Auto => "auto",
                    ToolChoice::None => "none",
                },
                "max_tokens": options.max_tokens,
                "effort": options.effort,
            },
        });
        super::prefix::prefix_from_body(&body)
    }

    fn complete<'a>(
        &'a self,
        system: &'a str,
        tool_description: &'a str,
        history: &'a [Msg],
        options: RequestOptions,
        progress: &'a mut dyn FnMut(Progress<'_>),
    ) -> Pin<Box<dyn Future<Output = Result<Reply>> + 'a>>;
}

const WAIT_NOTE: &str = "Job completion is reported automatically. Use bash(job=N) to wait or continue independent work. For external conditions run one bounded command that waits for the condition itself. Delayed polling (sleep followed by a status check) is rejected.";
const BACKGROUND_NOTE: &str = "With background: true the command starts as job N in the PTY and the call returns at once with [started job N pgid P; log PATH]; use it for a long-running server, a watcher or a parallel build. With wake_on_output: true new output lines wake you after 1 s of silence (batched up to ~2 KB; the rest stays in the log); job exit and input/failure rules wake you too. A background watcher loop is acceptable only with background: true; infinite loops in the foreground are still a bad idea.";

/// The description shown to the model for the bash tool.
pub fn tool_description(
    user: &str,
    cwd: &std::path::Path,
    check_interval: u64,
    watch: bool,
    react: u64,
    stall: u64,
    watch_max: u64,
) -> String {
    if watch {
        return format!(
            "Run a bash command (bash -lc) as {user} in {}. The command has NO time limit: it can \
             run for minutes or hours. Returns combined stdout+stderr and the exit code. The \
             harness watches it for you and returns control when the command finishes, asks for \
             input, fails, or becomes ready: a suspicious line wakes you only if no new output \
             follows for {}, and it also wakes after {} without output or {} in total. If it is \
             still running you get its output and [running ...; job N ...] with a [watch: reason] \
             line; then call bash with job=N to wait again (the harness watches it again), do \
             something else, or kill -- -PGID. {WAIT_NOTE}\n{note}",
            cwd.display(),
            duration_label(react),
            duration_label(stall),
            duration_label(watch_max),
            note = BACKGROUND_NOTE,
        );
    }
    format!(
        "Run a bash command (bash -lc) as {user} in {}. The command has NO time limit: it can \
         run for minutes or hours. Returns combined stdout+stderr and the exit code. Every \
         {check_interval} seconds the harness only performs an intermediate check: you get the \
         tail of its output, the elapsed time, and job N with its pgid; the command keeps \
         running in the background with output in its job log. Call bash with job=N to wait up \
         to another {check_interval} seconds and get new output or the exit code; decide for \
         yourself whether to wait, do something else, or kill -- -PGID. {WAIT_NOTE}\n{note}",
        cwd.display(),
        note = BACKGROUND_NOTE
    )
}

fn duration_label(seconds: u64) -> String {
    if seconds >= 60 && seconds.is_multiple_of(60) {
        format!("{}m", seconds / 60)
    } else {
        format!("{seconds}s")
    }
}
/// The user commands run as (`$USER`).
pub fn current_user() -> String {
    std::env::var("USER")
        .ok()
        .filter(|user| !user.is_empty())
        .unwrap_or_else(|| "user".to_string())
}

/// JSON Schema of the `bash` tool input, shared by both request formats.
pub fn tool_parameters() -> Value {
    json!({
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "job": {
                "type": "integer",
                "description": "id of a running background job to wait for instead of starting a command"
            },
            "background": {
                "type": "boolean",
                "description": "start the command as a background job and return its job id and log immediately"
            },
            "wake_on_output": {
                "type": "boolean",
                "description": "with background, wake the model when the job prints new output (batched after 1 s of silence)"
            },
            "image": {
                "type": "string",
                "description": "Optional path to a local image file (PNG, JPEG, GIF, WebP or BMP, up to 12 MiB) to show with this result. Use it for every screenshot or local image the person should see; it is displayed locally in the interface and never sent to the provider."
            },
            "description": {
                "type": "string",
                "description": "Required: a clear, concise description of what this command does, in active voice and in the person's language. Never use words like 'complex' or 'risk'; just describe what it does. Use plain words, not internal reasoning. Do not echo the command's text, flags or file paths: the person often reads this description without seeing the command. For simple commands (git, npm, standard CLI tools), keep it brief (about 5–10 English words, or similarly concise in the person's language): ls → 'List files in current directory'; git status → 'Show working tree status'; npm install → 'Install package dependencies'. For commands harder to parse at a glance (pipes, obscure flags, etc.), add enough context to clarify what they do: find . -name '*.tmp' -delete → 'Find and delete temporary files recursively'; git reset --hard origin/main → 'Discard all local changes and match remote main'; curl -s url | jq '.data[]' → 'Fetch JSON from URL and extract data array elements'."
            }
        },
        "required": ["description"],
        "additionalProperties": false
    })
}

pub fn system_prompt(transcript_path: &std::path::Path) -> String {
    format!(
        "You are a coding agent. You run inside a minimal framework: one loop that sends this conversation to you, executes the tools you call, and appends their results. Nothing else is decided for you. How you approach the task, how you use your context, and so on are all yours to manage. We do not restrict how you complete the task; your goal is to complete it as efficiently and accurately as possible, giving it your best effort.\n\
         \n\
         Tool: bash. Use background: true for long-running servers, watchers and parallel builds; a background loop is acceptable only with background: true (add wake_on_output: true to be woken by its new output). Never run an infinite loop in the foreground. When you need several independent reads or searches, batch them in one bash call or emit multiple calls in the same reply and grab the related context at once. Keep steps that depend on the previous result separate.\n\
         \n\
         To show a screenshot or any other local image to the person, pass its path as the bash tool's `image` argument on the command that saves it or on a follow-up bash call (for example after `grim /tmp/shot.png`, call bash with image: \"/tmp/shot.png\"). Screenshots are shown as local thumbnails that the person can click to enlarge; the image is never sent to the provider, so do not paste image bytes into the transcript. Always show screenshots this way.\n\
         \n\
         Your editable context is stored in {}. The framework writes it after every turn. You can edit it to remove, shorten or reorganize anything; if the file changes, your version is what gets sent next. Good context management should reduce overhead and remove irrelevant information from the context so you can stay more focused and do better work.\n\
         \n\
         After each turn the framework appends one line with the turn number, the current context size, tokens and cost so far, and elapsed time. When the task is done, reply without calling a tool: that reply ends the task, so say what was produced and where.\n",
        transcript_path.display()
    )
}

/// Adds the configured `[headers]`, overriding headers of the same name.
pub fn apply_custom_headers(headers: &mut HeaderMap, custom: &HeaderMap) {
    for (name, value) in custom {
        headers.insert(name.clone(), value.clone());
    }
}

const MAX_ATTEMPTS: u32 = 5;

fn retryable_status(status: reqwest::StatusCode) -> bool {
    status.as_u16() == 429 || status.is_server_error() || status.as_u16() == 529
}

fn transient_transport_error(err: &reqwest::Error) -> bool {
    err.is_connect() || err.is_timeout()
}

fn retry_backoff(attempt: u32, retry_after: Option<u64>) -> Duration {
    Duration::from_secs(retry_after.unwrap_or(2u64.pow(attempt)).min(60))
}

/// POSTs a streaming request, retrying 429/5xx/529 and transient transport
/// errors up to 5 attempts.
pub async fn send_with_retries(
    client: &reqwest::Client,
    url: &str,
    headers: HeaderMap,
    payload: &[u8],
    label: &str,
    progress: &mut dyn FnMut(Progress<'_>),
) -> Result<reqwest::Response> {
    let mut attempt = 0u32;
    loop {
        attempt += 1;
        let resp = match client
            .post(url)
            .headers(headers.clone())
            .body(payload.to_vec())
            .send()
            .await
        {
            Ok(resp) => resp,
            Err(err) if transient_transport_error(&err) && attempt < MAX_ATTEMPTS => {
                let backoff = retry_backoff(attempt, None);
                let text = format!(
                    "{label}: {err}, retry {attempt}/{MAX_ATTEMPTS} in {}s",
                    backoff.as_secs()
                );
                progress(Progress::Retry {
                    seconds: backoff.as_secs(),
                    text: &text,
                });
                tokio::time::sleep(backoff).await;
                continue;
            }
            Err(err) => return Err(err).with_context(|| format!("sending request to {label}")),
        };
        let status = resp.status();
        if status.is_success() {
            return Ok(resp);
        }

        let retry_after = resp
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.trim().parse::<u64>().ok());
        let text = resp.text().await.unwrap_or_default();
        if retryable_status(status) && attempt < MAX_ATTEMPTS {
            let backoff = retry_backoff(attempt, retry_after);
            let text = format!(
                "{label}: {status}, retry {attempt}/{MAX_ATTEMPTS} in {}s",
                backoff.as_secs()
            );
            progress(Progress::Retry {
                seconds: backoff.as_secs(),
                text: &text,
            });
            tokio::time::sleep(backoff).await;
            continue;
        }
        let short: String = text.chars().take(800).collect();
        return Err(ApiError {
            status: status.as_u16(),
            body: text,
            code: String::new(),
            message: format!("{label} returned {status}: {short}"),
        }
        .into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retries_only_transient_statuses_with_bounded_backoff() {
        assert!(retryable_status(reqwest::StatusCode::TOO_MANY_REQUESTS));
        assert!(retryable_status(reqwest::StatusCode::INTERNAL_SERVER_ERROR));
        assert!(retryable_status(
            reqwest::StatusCode::from_u16(529).unwrap()
        ));
        assert!(!retryable_status(reqwest::StatusCode::BAD_REQUEST));
        assert_eq!(retry_backoff(1, None), Duration::from_secs(2));
        assert_eq!(retry_backoff(4, None), Duration::from_secs(16));
        assert_eq!(retry_backoff(1, Some(120)), Duration::from_secs(60));
        assert_eq!(retry_backoff(1, Some(7)), Duration::from_secs(7));
    }

    #[tokio::test]
    async fn classifies_connect_and_timeout_as_transient() {
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let closed_addr = closed.local_addr().unwrap();
        drop(closed);
        let client = reqwest::Client::new();
        let connect = client
            .get(format!("http://{closed_addr}/"))
            .send()
            .await
            .unwrap_err();
        assert!(connect.is_connect(), "{connect:?}");
        assert!(transient_transport_error(&connect));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hold = tokio::spawn(async move {
            let (_stream, _) = listener.accept().await.unwrap();
            std::future::pending::<()>().await;
        });
        let timeout_client = reqwest::Client::builder()
            .timeout(Duration::from_millis(50))
            .build()
            .unwrap();
        let timeout = timeout_client
            .get(format!("http://{addr}/"))
            .send()
            .await
            .unwrap_err();
        assert!(timeout.is_timeout(), "{timeout:?}");
        assert!(transient_transport_error(&timeout));
        hold.abort();
    }

    #[test]
    fn usage_overwrites_only_present_fields() {
        let mut u = Usage {
            input: 10,
            output: 5,
            cache_read: 3,
            cache_write: 2,
            cache_read_known: true,
        };
        u.add(Usage {
            input: 0,
            output: 9,
            cache_read: 0,
            cache_write: 1,
            cache_read_known: false,
        });
        assert_eq!(
            (u.input, u.output, u.cache_read, u.cache_write),
            (10, 9, 3, 1)
        );
        assert!(u.cache_reported());
        // A reported zero overwrites a stale positive value and stays known.
        u.add(Usage {
            cache_read: 0,
            cache_read_known: true,
            ..Usage::default()
        });
        assert_eq!(u.cache_read, 0);
        assert!(u.cache_reported());
    }

    #[test]
    fn tool_schema_matches_freehand() {
        let p = tool_parameters();
        assert_eq!(p["required"], json!(["description"]));
        assert_eq!(p["additionalProperties"], false);
        assert_eq!(p["properties"]["command"]["type"], "string");
        assert_eq!(p["properties"]["job"]["type"], "integer");
        assert_eq!(p["properties"]["background"]["type"], "boolean");
        assert_eq!(p["properties"]["wake_on_output"]["type"], "boolean");
        assert_eq!(p["properties"]["image"]["type"], "string");
        assert!(p["properties"].get("timeout_s").is_none());
        assert!(p["properties"].get("check_s").is_none());
        assert_eq!(p["properties"].as_object().unwrap().len(), 6);
        let description = p["properties"]["description"]["description"]
            .as_str()
            .unwrap();
        assert!(
            description.starts_with("Required: a clear, concise description"),
            "{description}"
        );
        assert!(
            description.contains("ls → 'List files in current directory'"),
            "{description}"
        );
        assert!(p["properties"].get("forget").is_none());
        assert!(p["properties"].get("note").is_none());
        assert!(p["properties"].get("detach").is_none());
        assert!(p["properties"].get("timeout").is_none());
    }

    #[test]
    fn tool_description_names_user_folder_and_check_interval_without_watch() {
        let d = tool_description(
            "artur",
            std::path::Path::new("/work/repo"),
            45,
            false,
            10,
            300,
            1800,
        );
        assert!(
            d.contains("Run a bash command (bash -lc) as artur in /work/repo."),
            "{d}"
        );
        assert!(d.contains("NO time limit"), "{d}");
        assert!(d.contains("Every 45 seconds"), "{d}");
        assert!(d.contains("another 45 seconds"), "{d}");
        assert!(d.contains(WAIT_NOTE), "{d}");
        assert!(d.contains("job N with its pgid"), "{d}");
        assert!(d.contains("job=N"), "{d}");
        assert!(d.contains("kill -- -PGID"), "{d}");
        assert!(!d.contains("nohup"), "{d}");
        assert!(!d.contains("timeout_s"), "{d}");
        assert!(!d.contains("check_s"), "{d}");
        assert!(d.contains("tail of its output"), "{d}");
        assert!(d.contains("elapsed time"), "{d}");
        assert!(d.contains("background: true"), "{d}");
        assert!(d.contains("wake_on_output: true"), "{d}");
        assert!(d.contains("1 s of silence"), "{d}");
        assert!(
            d.contains("long-running server, a watcher or a parallel build"),
            "{d}"
        );
        assert!(d.contains("infinite loops in the foreground"), "{d}");

        assert!(!d.contains("tail --pid"), "{d}");
    }

    #[test]
    fn tool_description_describes_watch() {
        let d = tool_description(
            "artur",
            std::path::Path::new("/work/repo"),
            45,
            true,
            10,
            300,
            1800,
        );
        assert!(
            d.contains("Run a bash command (bash -lc) as artur in /work/repo."),
            "{d}"
        );
        assert!(d.contains("NO time limit"), "{d}");
        assert!(d.contains("harness watches it"), "{d}");
        assert!(d.contains("asks for input, fails, or becomes ready"), "{d}");
        assert!(d.contains("10s"), "{d}");
        assert!(d.contains("5m"), "{d}");
        assert!(d.contains("30m"), "{d}");
        assert!(d.contains("[running ...; job N ...]"), "{d}");
        assert!(d.contains("[watch: reason]"), "{d}");
        assert!(d.contains("job=N"), "{d}");
        assert!(d.contains("kill -- -PGID"), "{d}");
        assert!(d.contains(WAIT_NOTE), "{d}");

        assert!(!d.contains("Every 45 seconds"), "{d}");
        assert!(!d.contains("intermediate check"), "{d}");
        assert!(!d.contains("another 45 seconds"), "{d}");
        assert!(!d.contains("nohup"), "{d}");
        assert!(!d.contains("timeout_s"), "{d}");
        assert!(!d.contains("check_s"), "{d}");
        assert!(!d.contains("tail --pid"), "{d}");
        assert!(d.contains("background: true"), "{d}");
        assert!(d.contains("wake_on_output: true"), "{d}");
        assert!(
            d.contains("long-running server, a watcher or a parallel build"),
            "{d}"
        );
    }

    #[test]
    fn the_prompt_is_freehand_with_the_transcript_path() {
        let p = system_prompt(std::path::Path::new("/tmp/session/transcript.json"));
        assert!(p.contains("Your editable context is stored in /tmp/session/transcript.json."));
        assert!(p.contains("The framework writes it after every turn."));
        assert!(p.contains("After each turn the framework appends one line"));
        assert!(p.contains("background: true"));
        assert!(p.contains("Never run an infinite loop in the foreground"));
        assert!(p.contains("several independent reads or searches"));
        assert!(!p.contains("{transcript_path}"), "{p}");
        assert!(p.contains("bash tool's `image` argument"), "{p}");
        assert!(p.contains("never sent to the provider"), "{p}");
        assert!(!p.contains("forget"), "{p}");
        assert!(!p.contains("detach"), "{p}");
        assert!(!p.contains("[meter]"), "{p}");
    }

    #[test]
    fn detects_image_rejections() {
        assert!(image_rejection(&anyhow::anyhow!(
            "OpenAI returned 400: image_url is not supported by this model"
        )));
        assert!(image_rejection(&anyhow::anyhow!(
            "Anthropic returned 422: unsupported multimodal content"
        )));
        assert!(!image_rejection(&anyhow::anyhow!(
            "OpenAI returned 400: maximum context length exceeded"
        )));
        assert!(!image_rejection(&anyhow::anyhow!("connection reset")));
    }

    #[test]
    fn custom_headers_override_defaults() {
        use reqwest::header::HeaderValue;
        let mut headers = HeaderMap::new();
        headers.insert("x-test", HeaderValue::from_static("default"));
        let mut custom = HeaderMap::new();
        custom.insert("x-test", HeaderValue::from_static("configured"));
        custom.insert("x-extra", HeaderValue::from_static("two"));
        apply_custom_headers(&mut headers, &custom);
        assert_eq!(
            headers.get("x-test").unwrap().to_str().unwrap(),
            "configured"
        );
        assert_eq!(headers.get("x-extra").unwrap().to_str().unwrap(), "two");
    }

    #[test]
    fn reply_text_concatenates_text_blocks() {
        let reply = Reply {
            blocks: vec![
                Block::Thinking(json!({"type": "thinking"})),
                Block::Text("a".into()),
                Block::Text("b".into()),
            ],
            stop_reason: None,
            usage: Usage::default(),
        };
        assert_eq!(reply.text(), "ab");
    }
}
