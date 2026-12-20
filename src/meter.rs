//! The per-turn status line: echoed to stderr and appended to the tool-result message.

use crate::llm::provider::Usage;
use std::time::Duration;

/// `[harness] turn 5 | context 23,400 / 1,000,000 tokens | total in 1,200 (cached 0) out 340 | $0.01 | 1.2 min elapsed`
pub fn line(
    context: u64,
    window: u64,
    total: Usage,
    total_cost: Option<f64>,
    elapsed: Duration,
    turn: u32,
) -> String {
    let window_part = if window > 0 {
        format!(" / {}", commas(window))
    } else {
        String::new()
    };
    let cost = match total_cost {
        Some(cost) => format!(" | ${cost:.2}"),
        None => String::new(),
    };
    format!(
        "[harness] turn {turn} | context {}{} tokens | total in {} (cached {}) out {}{} | {:.1} min elapsed",
        commas(context),
        window_part,
        commas(total.prompt()),
        commas(total.cache_read),
        commas(total.output),
        cost,
        elapsed.as_secs_f64() / 60.0
    )
}

/// Groups thousands: `1048576` -> `1,048,576`.
pub fn commas(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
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
            cache_read_known: true,
        }
    }

    #[test]
    fn formats_thousands_with_commas() {
        assert_eq!(commas(0), "0");
        assert_eq!(commas(999), "999");
        assert_eq!(commas(1_000), "1,000");
        assert_eq!(commas(1_251), "1,251");
        assert_eq!(commas(1_048_576), "1,048,576");
    }

    #[test]
    fn matches_the_spec_example() {
        let text = line(
            1_251,
            1_048_576,
            usage(1_251, 0, 177),
            Some(0.0),
            Duration::from_secs(3),
            1,
        );
        assert_eq!(
            text,
            "[harness] turn 1 | context 1,251 / 1,048,576 tokens | total in 1,251 (cached 0) out 177 | $0.00 | 0.1 min elapsed"
        );
    }

    #[test]
    fn total_includes_cache_and_optional_parts_are_omitted() {
        let total = Usage {
            input: 100,
            cache_read: 50,
            cache_write: 25,
            output: 10,
            cache_read_known: true,
        };
        let text = line(175, 0, total, None, Duration::from_secs(72), 7);
        assert_eq!(
            text,
            "[harness] turn 7 | context 175 tokens | total in 175 (cached 50) out 10 | 1.2 min elapsed"
        );
        assert!(!text.contains("$"));
        assert!(!text.contains(" / "));
    }
}
