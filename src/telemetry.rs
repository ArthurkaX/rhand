//! Per-model-step telemetry written to `<session>/telemetry.jsonl`.
//!
//! Everything here is observed on the client side. A step is one provider
//! request plus the tool calls it caused (main loop), or a compaction summary
//! request (`kind = "compaction"`). Optional fields are `null` when the
//! provider or the stream did not give us that observation; a real zero is
//! stored as `0` / `0.0`.
//!
//! Approximations:
//! - `first_delta_ms`: from the start of the request call (including HTTP
//!   connect and any automatic retry backoff) to the first non-empty text,
//!   reasoning or tool-call delta. `null` means no such delta was observed.
//! - `reasoning_ms`: span from the first to the last reasoning delta seen on
//!   the stream. One delta gives `0`; no reasoning deltas give `null`.
//! - `generation_ms`: span from the first to the last text/tool-call delta
//!   seen on the stream. One delta gives `0`; no output deltas give `null`.
//! - `bash_ms`: wall time of the tool calls executed after this reply;
//!   `null` when the step had no tool calls.
//! - `total_ms`: `request_ms + bash_ms` (or just `request_ms` without tools).
//! - `cache_share`: `cache_read / (input + cache_read + cache_write)` from the
//!   provider's usage report; `null` when the prompt usage is unavailable,
//!   `0.0` when the provider reported no cached tokens.
//!
//! Stream event times include network and client processing delays; phases
//! may interleave, so spans are not server-side compute times.
//! A step interrupted by the user (its future is dropped during the request
//! or bash) is not recorded.

use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::llm::provider::Usage;

pub const FILE: &str = "telemetry.jsonl";

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Step {
    /// 1-based record number within the session (failed attempts count too).
    pub seq: u32,
    /// Model reply number this record belongs to.
    pub turn: u32,
    /// `"step"` for a main-loop request, `"compaction"` for a summary request.
    pub kind: String,
    /// Unix time when the record was written.
    pub time: u64,
    /// Wall time of the whole step (`request_ms + bash_ms` when bash ran).
    pub total_ms: u64,
    /// Wall time of the provider call, retries included.
    pub request_ms: u64,
    /// Time to the first substantive stream delta (reasoning, text or tool call).
    pub first_delta_ms: Option<u64>,
    /// Observed streaming span of reasoning deltas.
    pub reasoning_ms: Option<u64>,
    /// Observed streaming span of text and tool-call deltas.
    pub generation_ms: Option<u64>,
    /// Wall time spent in bash tool calls after this reply.
    pub bash_ms: Option<u64>,
    /// Cached share of the prompt tokens, 0.0..=1.0.
    pub cache_share: Option<f64>,
    pub usage: Usage,
    /// Number of bash tool calls made by this reply.
    pub tool_calls: u32,
    /// Whether the provider request succeeded.
    pub ok: bool,
    /// Whether project prefetch was enabled for this session (A/B comparisons).
    pub prefetch: bool,
    /// Short failure summary when `ok` is false.
    pub error: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeltaKind {
    Reasoning,
    Output,
}

#[derive(Clone, Debug, Default)]
pub struct StreamMetrics {
    pub request_ms: u64,
    pub first_delta_ms: Option<u64>,
    pub reasoning_ms: Option<u64>,
    pub generation_ms: Option<u64>,
}

/// Records substantive stream events and derives the per-step timings.
#[derive(Debug)]
pub struct Recorder {
    started: Instant,
    first_delta: Option<Instant>,
    first_reasoning: Option<Instant>,
    last_reasoning: Option<Instant>,
    first_output: Option<Instant>,
    last_output: Option<Instant>,
}

impl Recorder {
    pub fn new(started: Instant) -> Self {
        Self {
            started,
            first_delta: None,
            first_reasoning: None,
            last_reasoning: None,
            first_output: None,
            last_output: None,
        }
    }

    pub fn observe(&mut self, kind: DeltaKind, now: Instant) {
        if self.first_delta.is_none() {
            self.first_delta = Some(now);
        }
        match kind {
            DeltaKind::Reasoning => {
                self.first_reasoning.get_or_insert(now);
                self.last_reasoning = Some(now);
            }
            DeltaKind::Output => {
                self.first_output.get_or_insert(now);
                self.last_output = Some(now);
            }
        }
    }

    pub fn finish(&self, ended: Instant) -> StreamMetrics {
        let ms = |from: Instant, to: Instant| -> u64 {
            to.saturating_duration_since(from).as_millis() as u64
        };
        StreamMetrics {
            request_ms: ms(self.started, ended),
            first_delta_ms: self.first_delta.map(|at| ms(self.started, at)),
            reasoning_ms: self
                .first_reasoning
                .zip(self.last_reasoning)
                .map(|(first, last)| ms(first, last)),
            generation_ms: self
                .first_output
                .zip(self.last_output)
                .map(|(first, last)| ms(first, last)),
        }
    }
}

/// Cached share of prompt tokens; `None` when the prompt usage is zero/unknown.
pub fn cache_share(usage: &Usage) -> Option<f64> {
    let prompt = usage.prompt();
    (prompt > 0).then(|| usage.cache_read as f64 / prompt as f64)
}

pub fn path(session_dir: &Path) -> PathBuf {
    session_dir.join(FILE)
}

/// Appends one JSON line; writes are flushed per record so a crash keeps prior steps.
pub fn append(session_dir: &Path, step: &Step) -> anyhow::Result<()> {
    let file_path = path(session_dir);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&file_path)
        .map_err(|e| anyhow::anyhow!("opening {}: {e}", file_path.display()))?;
    let line = serde_json::to_string(step)?;
    writeln!(file, "{line}")
        .map_err(|e| anyhow::anyhow!("writing {}: {e}", file_path.display()))?;
    Ok(())
}

/// Number of records already in a session's telemetry file.
pub fn count(session_dir: &Path) -> u32 {
    let Ok(text) = std::fs::read_to_string(path(session_dir)) else {
        return 0;
    };
    text.lines().filter(|line| !line.trim().is_empty()).count() as u32
}

/// Loads records, skipping malformed lines.
pub fn load(session_dir: &Path) -> Vec<Step> {
    let Ok(text) = std::fs::read_to_string(path(session_dir)) else {
        return Vec::new();
    };
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .filter_map(|line| serde_json::from_str::<Step>(line).ok())
        .collect()
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Summary {
    pub steps: usize,
    pub attempts: usize,
    pub failed: usize,
    pub total_ms: u64,
    pub model_ms: u64,
    pub bash_ms: u64,
    pub first_delta_avg_ms: Option<f64>,
    pub reasoning_avg_ms: Option<f64>,
    pub generation_avg_ms: Option<f64>,
    pub cache_share: Option<f64>,
    pub prompt: u64,
    pub cached: u64,
    pub cache_write: u64,
    pub output: u64,
    pub prefetch: Option<bool>,
}

pub fn summarize(records: &[Step]) -> Summary {
    let mut s = Summary::default();
    let mut first_n = 0usize;
    let mut first_sum = 0u64;
    let mut reasoning_n = 0usize;
    let mut reasoning_sum = 0u64;
    let mut generation_n = 0usize;
    let mut generation_sum = 0u64;
    for step in records {
        if step.kind == "step" {
            s.attempts += 1;
            if step.ok {
                s.steps += 1;
            }
        }
        if !step.ok {
            s.failed += 1;
        }
        s.total_ms += step.total_ms;
        s.model_ms += step.request_ms;
        s.bash_ms += step.bash_ms.unwrap_or(0);
        if let Some(value) = step.first_delta_ms {
            first_n += 1;
            first_sum += value;
        }
        if let Some(value) = step.reasoning_ms {
            reasoning_n += 1;
            reasoning_sum += value;
        }
        if let Some(value) = step.generation_ms {
            generation_n += 1;
            generation_sum += value;
        }
        s.prompt += step.usage.prompt();
        s.cached += step.usage.cache_read;
        s.cache_write += step.usage.cache_write;
        s.output += step.usage.output;
        if step.kind == "step" {
            s.prefetch = Some(step.prefetch);
        }
    }
    if first_n > 0 {
        s.first_delta_avg_ms = Some(first_sum as f64 / first_n as f64);
    }
    if reasoning_n > 0 {
        s.reasoning_avg_ms = Some(reasoning_sum as f64 / reasoning_n as f64);
    }
    if generation_n > 0 {
        s.generation_avg_ms = Some(generation_sum as f64 / generation_n as f64);
    }
    if s.prompt > 0 {
        s.cache_share = Some(s.cached as f64 / s.prompt as f64);
    }
    s
}

fn opt_ms(value: Option<f64>) -> String {
    match value {
        Some(v) => format!("{:.2}s", v / 1000.0),
        None => "-".to_string(),
    }
}

fn ms(value: u64) -> String {
    format!("{:.2}s", value as f64 / 1000.0)
}

fn opt_cache(value: Option<f64>) -> String {
    match value {
        Some(v) => format!("{:.1}%", v * 100.0),
        None => "-".to_string(),
    }
}

fn opt_u64(value: Option<u64>) -> String {
    match value {
        Some(v) => ms(v),
        None => "-".to_string(),
    }
}

pub fn summary_text(id: &str, meta_title: &str, model: &str, records: &[Step]) -> String {
    let s = summarize(records);
    let prefetch = match s.prefetch {
        Some(true) => "on",
        Some(false) => "off",
        None => "-",
    };
    let title = if meta_title.trim().is_empty() {
        String::new()
    } else {
        format!(" \"{}\"", meta_title.trim())
    };
    let mut out = format!(
        "session {id}{title} · model {model} · prefetch {prefetch}\n\
         \x20 steps {}/{} ok · failed {} · total {} (model {}, bash {}) · first delta avg {} · reasoning avg {} · generation avg {} · cache {}\n\
         \x20 tokens in {} (cached {}, cache write {}) out {}\n",
        s.steps,
        s.attempts,
        s.failed,
        ms(s.total_ms),
        ms(s.model_ms),
        ms(s.bash_ms),
        opt_ms(s.first_delta_avg_ms),
        opt_ms(s.reasoning_avg_ms),
        opt_ms(s.generation_avg_ms),
        opt_cache(s.cache_share),
        crate::meter::commas(s.prompt),
        crate::meter::commas(s.cached),
        crate::meter::commas(s.cache_write),
        crate::meter::commas(s.output),
    );
    for step in records {
        out.push_str(&format!(
            "  #{:<3} {:<10} total {} (model {}, bash {}) first-delta {} reasoning {} generation {} cache {} tools {} {}{}\n",
            step.seq,
            step.kind,
            ms(step.total_ms),
            ms(step.request_ms),
            opt_u64(step.bash_ms),
            opt_u64(step.first_delta_ms),
            opt_u64(step.reasoning_ms),
            opt_u64(step.generation_ms),
            opt_cache(step.cache_share),
            step.tool_calls,
            if step.ok { "ok" } else { "failed" },
            step.error
                .as_ref()
                .map(|e| format!(" · {e}"))
                .unwrap_or_default(),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn recorder_distinguishes_zero_from_unavailable() {
        let start = Instant::now();
        let mut r = Recorder::new(start);
        // Only one output delta: both first-delta and generation are present,
        // generation is a genuine zero, reasoning is unavailable.
        r.observe(DeltaKind::Output, start + Duration::from_millis(120));
        let m = r.finish(start + Duration::from_millis(500));
        assert_eq!(m.request_ms, 500);
        assert_eq!(m.first_delta_ms, Some(120));
        assert_eq!(m.generation_ms, Some(0));
        assert_eq!(m.reasoning_ms, None);

        // No substantive delta at all.
        let r = Recorder::new(start);
        let m = r.finish(start + Duration::from_millis(300));
        assert_eq!(m.request_ms, 300);
        assert_eq!(m.first_delta_ms, None);
        assert_eq!(m.reasoning_ms, None);
        assert_eq!(m.generation_ms, None);
    }

    #[test]
    fn recorder_measures_stream_spans() {
        let start = Instant::now();
        let mut r = Recorder::new(start);
        r.observe(DeltaKind::Reasoning, start + Duration::from_millis(100));
        r.observe(DeltaKind::Reasoning, start + Duration::from_millis(400));
        r.observe(DeltaKind::Output, start + Duration::from_millis(500));
        r.observe(DeltaKind::Output, start + Duration::from_millis(900));
        let m = r.finish(start + Duration::from_millis(1000));
        assert_eq!(m.first_delta_ms, Some(100));
        assert_eq!(m.reasoning_ms, Some(300));
        assert_eq!(m.generation_ms, Some(400));
        assert_eq!(m.request_ms, 1000);
    }

    #[test]
    fn cache_share_is_optional_zero_or_fraction() {
        assert_eq!(
            cache_share(&Usage::default()),
            None,
            "unknown usage is not zero"
        );
        assert_eq!(
            cache_share(&Usage {
                input: 50,
                cache_read: 0,
                cache_write: 50,
                output: 0,
            }),
            Some(0.0)
        );
        assert_eq!(
            cache_share(&Usage {
                input: 30,
                cache_read: 70,
                cache_write: 0,
                output: 0,
            }),
            Some(0.7)
        );
    }

    #[test]
    fn append_load_and_summarize_round_trip() {
        let dir = std::env::temp_dir().join(format!("rh-telemetry-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let step = Step {
            seq: 1,
            turn: 1,
            kind: "step".into(),
            total_ms: 1500,
            request_ms: 1000,
            first_delta_ms: Some(200),
            reasoning_ms: Some(100),
            generation_ms: Some(0),
            bash_ms: Some(500),
            cache_share: Some(0.5),
            usage: Usage {
                input: 50,
                output: 10,
                cache_read: 50,
                cache_write: 0,
            },
            tool_calls: 1,
            ok: true,
            prefetch: true,
            ..Step::default()
        };
        append(&dir, &step).unwrap();
        assert_eq!(count(&dir), 1);
        let loaded = load(&dir);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].generation_ms, Some(0));
        let summary = summarize(&loaded);
        assert_eq!(summary.steps, 1);
        assert_eq!(summary.attempts, 1);
        assert_eq!(summary.total_ms, 1500);
        assert_eq!(summary.model_ms, 1000);
        assert_eq!(summary.bash_ms, 500);
        assert_eq!(summary.cache_share, Some(0.5));
        assert_eq!(summary.prefetch, Some(true));
        let text = summary_text("id", "title", "model", &loaded);
        assert!(text.contains("first delta avg 0.20s"), "{text}");
        assert!(text.contains("generation avg 0.00s"), "{text}");
        assert!(text.contains("reasoning avg 0.10s"), "{text}");
        assert!(text.contains("cache 50.0%"), "{text}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn unavailable_fields_show_dash() {
        let dir = std::env::temp_dir().join(format!("rh-telemetry-dash-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let step = Step {
            seq: 1,
            turn: 1,
            kind: "step".into(),
            prefetch: false,
            ..Step::default()
        };
        let text = summary_text("id", "", "model", std::slice::from_ref(&step));
        assert!(text.contains("first-delta -"), "{text}");
        assert!(text.contains("reasoning -"), "{text}");
        assert!(text.contains("generation -"), "{text}");
        assert!(text.contains("bash -"), "{text}");
        assert!(text.contains("cache -"), "{text}");
        assert!(text.contains("prefetch off"), "{text}");
        let _ = std::fs::remove_dir_all(dir);
    }
}
