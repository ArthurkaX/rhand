//! The headless agent loop: model ↔ one bash tool.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::Value;
use std::path::PathBuf;
use std::time::Duration;

use crate::bash::{self, Detached, RunOutcome};
use crate::config::Config;
use crate::history::{Block, Msg, Role, est_tokens};
use crate::provider::{self, Provider, Usage};
use crate::session::{self, Session};

#[derive(Deserialize)]
struct BashInput {
    #[serde(default)]
    command: String,
    timeout: Option<u64>,
    detach: Option<bool>,
}

struct Job {
    id: u32,
    det: Detached,
    /// Exit code once it has been reported.
    finished: Option<i32>,
}

pub struct Agent {
    cfg: Config,
    provider: Box<dyn Provider>,
    session: Session,
    system: String,
    cwd: PathBuf,
    history: Vec<Msg>,
    calls: u32,
    jobs: Vec<Job>,
}

impl Agent {
    pub fn new(cfg: Config, client: reqwest::Client, session: Session, cwd: PathBuf) -> Result<Self> {
        bash::ensure_cwd(&cwd)?;
        let system = provider::system_prompt(&cwd.display().to_string(), std::env::consts::OS);
        let schema = format!("{}{}", provider::tool_description(), provider::tool_parameters());
        let size = est_tokens(&system) + est_tokens(&schema);
        eprintln!(
            "[rh] prompt + tool schema ≈ {size} tokens · model {} · session {}",
            cfg.model,
            session.dir.display()
        );
        let provider = provider::build(&cfg, client);
        Ok(Self {
            cfg,
            provider,
            session,
            system,
            cwd,
            history: Vec::new(),
            calls: 0,
            jobs: Vec::new(),
        })
    }

    pub async fn run(&mut self, task: String) -> Result<String> {
        self.history.push(Msg::user_text(task));
        let mut total = Usage::default();

        for turn in 1..=self.cfg.max_turns {
            let mut printed = false;
            let mut on_text = |t: &str| {
                printed = true;
                eprint!("{t}");
            };
            let reply = self
                .provider
                .complete(&self.system, &self.history, &mut on_text)
                .await?;
            if printed {
                eprintln!();
            }
            total.add(reply.usage);
            eprintln!(
                "[rh] turn {turn}: in {} (cached {}) cache_write {} out {}",
                reply.usage.input, reply.usage.cache_read, reply.usage.cache_write, reply.usage.output
            );

            if reply.stop_reason.as_deref() == Some("refusal") {
                let text = reply.text();
                bail!(
                    "model refused to continue{}",
                    if text.is_empty() { String::new() } else { format!(": {text}") }
                );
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

            self.history.push(Msg { role: Role::Assistant, blocks: reply.blocks.clone() });

            if tool_uses.is_empty() {
                if truncated {
                    self.history.push(Msg::user_text(
                        "Your last reply was cut off by max_tokens. Continue from where it stopped.",
                    ));
                    continue;
                }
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
            self.history.push(Msg { role: Role::User, blocks: results });
        }

        bail!("no final answer after {} turns", self.cfg.max_turns)
    }

    async fn run_tool(&mut self, id: &str, input: Value) -> Block {
        let parsed: BashInput = match serde_json::from_value(input) {
            Ok(p) => p,
            Err(e) => {
                return Block::ToolResult {
                    id: id.to_string(),
                    n: self.calls + 1,
                    content: format!("invalid bash input: {e}"),
                    is_error: true,
                };
            }
        };
        if parsed.command.trim().is_empty() {
            return Block::ToolResult {
                id: id.to_string(),
                n: self.calls + 1,
                content: "command is empty".into(),
                is_error: true,
            };
        }
        self.calls += 1;
        let n = self.calls;

        if parsed.detach.unwrap_or(false) {
            eprintln!("#{n} $ {} [detach]", parsed.command);
            let job_id = self.jobs.len() as u32 + 1;
            let log = self.session.job_log(job_id);
            let command = parsed.command.clone();
            let cwd = self.cwd.clone();
            let spawned = tokio::task::spawn_blocking(move || bash::spawn_detached(&command, &cwd, &log))
                .await
                .context("join error");
            let det = match spawned {
                Ok(Ok(d)) => d,
                Ok(Err(e)) => {
                    return Block::ToolResult {
                        id: id.to_string(),
                        n,
                        content: format!("#{n} detach failed: {e:#}"),
                        is_error: true,
                    };
                }
                Err(e) => {
                    return Block::ToolResult {
                        id: id.to_string(),
                        n,
                        content: format!("#{n} detach failed: {e}"),
                        is_error: true,
                    };
                }
            };
            eprintln!("#{n} detached job {job_id} pid {} log {}", det.pid, det.log.display());
            let content = format!(
                "#{n} detached job={job_id} pid={} log={}",
                det.pid,
                det.log.display()
            );
            self.jobs.push(Job { id: job_id, det, finished: None });
            return Block::ToolResult { id: id.to_string(), n, content, is_error: false };
        }

        let timeout = match parsed.timeout {
            Some(0) | None => self.cfg.default_timeout,
            Some(t) => t,
        };
        eprintln!("#{n} $ {}", parsed.command);
        let command = parsed.command.clone();
        let cwd = self.cwd.clone();
        let limit = self.cfg.output_limit;
        let full_path = self.session.output_path(n);
        let outcome: RunOutcome = match tokio::task::spawn_blocking(move || {
            bash::run_in_pty(&command, &cwd, Duration::from_secs(timeout), limit)
        })
        .await
        {
            Ok(Ok(o)) => o,
            Ok(Err(e)) => {
                return Block::ToolResult {
                    id: id.to_string(),
                    n,
                    content: format!("#{n} failed to run: {e:#}"),
                    is_error: true,
                };
            }
            Err(e) => {
                return Block::ToolResult {
                    id: id.to_string(),
                    n,
                    content: format!("#{n} failed to run: {e}"),
                    is_error: true,
                };
            }
        };

        let head = bash::header(n, &outcome);
        let mut content = String::new();
        content.push_str(&head);
        content.push('\n');
        let truncated = outcome.output.chars().count() < outcome.full_chars;
        if truncated {
            // The full text is kept for the session; history only sees head+tail.
            content.push_str(&outcome.output);
            content.push('\n');
            content.push_str(&format!("full output: {}", full_path.display()));
            if let Err(e) = session::write_full(&full_path, &outcome.full) {
                eprintln!("[rh] warning: {e:#}");
            }
        } else {
            content.push_str(&outcome.output);
        }
        if outcome.timed_out {
            content.push_str(&format!("\n[killed by timeout after {timeout}s]"));
        }

        preview(&head, &outcome.output);
        self.reap_jobs();

        Block::ToolResult { id: id.to_string(), n, content, is_error: false }
    }

    fn reap_jobs(&mut self) {
        for job in &mut self.jobs {
            if job.finished.is_some() {
                continue;
            }
            if let Some(code) = job.det.try_finish() {
                job.finished = Some(code);
                eprintln!("[rh] job {} finished with exit {code}", job.id);
            }
        }
    }

    /// Tells the user which detached jobs are still alive. They are not killed.
    pub fn report_jobs(&mut self) {
        for job in &mut self.jobs {
            if job.finished.is_some() {
                continue;
            }
            if job.det.try_finish().is_none() {
                eprintln!(
                    "[rh] job {} is still running: pid {} log {}",
                    job.id,
                    job.det.pid,
                    job.det.log.display()
                );
            }
        }
    }
}

fn preview(head: &str, output: &str) {
    eprintln!("{head}");
    for (shown, line) in output.lines().enumerate() {
        if shown == 3 {
            eprintln!("  …");
            break;
        }
        let short: String = line.chars().take(160).collect();
        eprintln!("  {short}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tool_input() {
        let input = serde_json::json!({"command": "ls", "timeout": 5, "detach": false});
        let parsed: BashInput = serde_json::from_value(input).unwrap();
        assert_eq!(parsed.command, "ls");
        assert_eq!(parsed.timeout, Some(5));
        assert_eq!(parsed.detach, Some(false));
    }

    #[test]
    fn accepts_input_without_optional_fields() {
        let parsed: BashInput = serde_json::from_value(serde_json::json!({"command": "ls"})).unwrap();
        assert_eq!(parsed.timeout, None);
    }

    #[test]
    fn timeout_zero_falls_back_to_config() {
        let cfg = crate::config::test_config();
        let t = match Some(0u64) {
            Some(0) | None => cfg.default_timeout,
            Some(t) => t,
        };
        assert_eq!(t, 120);
    }
}
