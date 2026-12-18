//! The per-turn meter: shown in stderr and appended to the tool-result message.

use crate::llm::provider::Usage;
use std::time::Duration;

/// `[meter] context 23.4k/1M (2%) · last: in 1.2k (cached 95%) out 340 · total $0.0123 · 1m12s · turn 5`
pub fn line(
    context: u64,
    window: u64,
    last: Usage,
    total_cost: Option<f64>,
    elapsed: Duration,
    turn: u32,
) -> String {
    let pct = if window > 0 {
        (context as f64 / window as f64 * 100.0).round() as u64
    } else {
        0
    };
    let prompt = last.prompt();
    let cached = if prompt > 0 {
        (last.cache_read as f64 / prompt as f64 * 100.0).round() as u64
    } else {
        0
    };
    let cost = match total_cost {
        Some(c) => format!("${c:.4}"),
        None => "$?".to_string(),
    };
    format!(
        "[meter] context {}/{} ({}%) · last: in {} (cached {}%) out {} · total {} · {} · turn {}",
        human(context),
        human(window),
        pct,
        human(prompt),
        cached,
        human(last.output),
        cost,
        duration(elapsed),
        turn
    )
}

pub fn human(n: u64) -> String {
    if n >= 1_000_000 {
        compact(n as f64 / 1_000_000.0, "M")
    } else if n >= 1000 {
        compact(n as f64 / 1000.0, "k")
    } else {
        n.to_string()
    }
}

fn compact(v: f64, suffix: &str) -> String {
    let s = format!("{v:.1}");
    let s = s.strip_suffix(".0").unwrap_or(&s);
    format!("{s}{suffix}")
}

fn duration(d: Duration) -> String {
    let s = d.as_secs();
    if s >= 3600 {
        format!("{}h{:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usage(input: u64, cache_read: u64, output: u64) -> Usage {
        Usage {
            input,
            cache_read,
            output,
            cache_write: 0,
        }
    }

    #[test]
    fn humanizes_token_counts() {
        assert_eq!(human(999), "999");
        assert_eq!(human(1_200), "1.2k");
        assert_eq!(human(23_400), "23.4k");
        assert_eq!(human(1_000_000), "1M");
        assert_eq!(human(1_250_000), "1.2M");
    }

    #[test]
    fn formats_duration() {
        assert_eq!(duration(Duration::from_secs(12)), "12s");
        assert_eq!(duration(Duration::from_secs(72)), "1m12s");
        assert_eq!(duration(Duration::from_secs(3_720)), "1h02m");
    }

    #[test]
    fn matches_the_spec_example() {
        let text = line(
            23_400,
            1_000_000,
            usage(60, 1_140, 340),
            Some(0.0123),
            Duration::from_secs(72),
            5,
        );
        assert_eq!(
            text,
            "[meter] context 23.4k/1M (2%) · last: in 1.2k (cached 95%) out 340 · total $0.0123 · 1m12s · turn 5"
        );
    }

    #[test]
    fn unknown_price_and_zero_usage() {
        let text = line(
            0,
            1_000_000,
            Usage::default(),
            None,
            Duration::from_secs(1),
            1,
        );
        assert!(text.contains("in 0 (cached 0%) out 0"));
        assert!(text.contains("total $?"));
        assert!(text.contains("context 0/1M (0%)"));
    }
}
