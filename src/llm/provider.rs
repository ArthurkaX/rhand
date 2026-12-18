//! Provider-neutral pieces: the `Provider` trait, reply types, the tool schema
//! and shared HTTP retry handling.

use anyhow::{Context, Result, bail};
use reqwest::header::HeaderMap;
use serde_json::{Value, json};
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use crate::config::Price;
use crate::history::{Block, Msg};

/// Token usage normalized to disjoint buckets: `input` never includes cached tokens,
/// so adding the fields never counts a cached token twice.
#[derive(Clone, Copy, Debug, Default)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
}

impl Usage {
    /// Applies a partial usage report (streaming events repeat fields).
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
    fn complete<'a>(
        &'a self,
        system: &'a str,
        history: &'a [Msg],
        tools: ToolChoice,
        progress: &'a mut dyn FnMut(Progress<'_>),
    ) -> Pin<Box<dyn Future<Output = Result<Reply>> + 'a>>;
}

pub fn tool_description() -> &'static str {
    "Run a bash command in a fresh PTY. The shell state does not persist between calls."
}

/// JSON Schema of the `bash` tool input, shared by both request formats.
pub fn tool_parameters() -> Value {
    json!({
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "Command line passed to `bash -c`. May be empty when the call only prunes history with forget or note."
            },
            "forget": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Call ids whose results are replaced with `[#N forgotten]`."
            },
            "note": {
                "type": "string",
                "description": "A short line kept in place of the first forgotten result; on its own it becomes this call's result."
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
         After every turn a line beginning with `[meter]` is appended to the history: the context size \
         against the window, the tokens of the last reply, the cost so far, the time elapsed and the turn \
         number. It tells you how much room is left before the window fills.\n\
         \n\
         The history is yours to manage, and the meter is your gauge. Calling bash with `forget: [3, 7]` \
         replaces the output of those calls with `[#N forgotten]`, and `note` puts a short line in place of \
         the first forgotten output so that the conclusion outlives the raw text. `command` may be empty \
         when the call only prunes. Prune as you go — investigations that are over, build logs you have \
         already read — instead of waiting for the window to fill; compaction near the limit is the fallback, \
         not the plan.\n\
         \n\
         When the task is done, answer without calling the tool. That answer is the final reply the user sees."
    )
}

/// Adds the configured `[headers]`, overriding headers of the same name.
pub fn apply_custom_headers(headers: &mut HeaderMap, custom: &HeaderMap) {
    for (name, value) in custom {
        headers.insert(name.clone(), value.clone());
    }
}

/// POSTs a streaming request, retrying 429/5xx/529 up to 5 attempts.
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
        let resp = client
            .post(url)
            .headers(headers.clone())
            .body(payload.to_vec())
            .send()
            .await
            .with_context(|| format!("sending request to {label}"))?;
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
        let retryable =
            status.as_u16() == 429 || status.is_server_error() || status.as_u16() == 529;
        if retryable && attempt < 5 {
            let backoff = Duration::from_secs(retry_after.unwrap_or(2u64.pow(attempt)).min(60));
            let text = format!(
                "{label}: {status}, retry {attempt}/5 in {}s",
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
        bail!("{label} returned {status}: {short}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_overwrites_only_present_fields() {
        let mut u = Usage {
            input: 10,
            output: 5,
            cache_read: 3,
            cache_write: 2,
        };
        u.add(Usage {
            input: 0,
            output: 9,
            cache_read: 0,
            cache_write: 1,
        });
        assert_eq!(
            (u.input, u.output, u.cache_read, u.cache_write),
            (10, 9, 3, 1)
        );
    }

    #[test]
    fn tool_parameters_require_command() {
        let p = tool_parameters();
        assert_eq!(p["required"][0], "command");
        assert_eq!(p["properties"]["timeout"]["type"], "integer");
        assert_eq!(p["properties"]["detach"]["type"], "boolean");
        assert_eq!(p["properties"]["forget"]["type"], "array");
        assert_eq!(p["properties"]["forget"]["items"]["type"], "integer");
        assert_eq!(p["properties"]["note"]["type"], "string");
    }

    #[test]
    fn the_prompt_explains_the_meter_and_pruning() {
        let p = system_prompt("/work", "linux");
        assert!(p.contains("`[meter]`"), "{p}");
        assert!(p.contains("forget: [3, 7]"), "{p}");
        assert!(p.contains("`[#N forgotten]`"), "{p}");
        assert!(p.contains("`note`"), "{p}");
        assert!(p.contains("`command` may be empty"), "{p}");
        assert!(p.contains("compaction"), "{p}");
        assert!(p.contains("/work"), "{p}");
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
