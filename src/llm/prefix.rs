//! Local request-prefix hashing and comparison for telemetry diagnostics.
//!
//! Kept in its own module so providers and telemetry can both use it without a
//! module cycle. Only SHA-256 digests and component names are produced: no
//! request text, tool arguments, image bytes, headers or secrets.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Top-level request component digests. Each is the SHA-256 of the component
/// as actually sent to the provider, truncated to 16 hex characters.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Components {
    pub system: String,
    pub tools: String,
    /// Model, limits, effort and other request options (not system/tools/messages).
    pub options: String,
}

/// Hashes of an actual provider request, kept in memory between requests for
/// local comparison. Only digests are held: no text, tool arguments, image
/// bytes, headers or API keys.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Prefix {
    pub components: Components,
    /// Cumulative hash after each sent message, in send order. Comparing these
    /// lists between requests shows the first message where the prefix diverges;
    /// appending messages leaves all earlier hashes unchanged.
    pub messages: Vec<String>,
    /// Digest of the components plus the final message prefix.
    pub total: String,
}

impl Prefix {
    /// The small on-disk representation: components and total hash, no message array.
    pub fn digest(&self) -> PrefixDigest {
        PrefixDigest {
            components: self.components.clone(),
            total: self.total.clone(),
        }
    }
}

/// On-disk request fingerprint. The per-message prefix array is intentionally
/// omitted so telemetry stays linear in the number of steps.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PrefixDigest {
    pub components: Components,
    /// Digest of the components plus the final message prefix.
    pub total: String,
}

/// Local diff of one request prefix against the previous recorded request.
/// This is not a provider cache observation.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PrefixChange {
    /// Telemetry `seq` of the previous request, `None` when there was no baseline.
    pub previous_seq: Option<u32>,
    /// Names of changed top-level components (`system`, `tools`, `options`).
    pub components_changed: Vec<String>,
    /// Leading message prefix hashes that are identical to the previous request.
    pub common_messages: usize,
    /// Number of messages in the previous request.
    pub previous_messages: usize,
    /// Number of messages in the current request.
    pub current_messages: usize,
    /// First same-index message whose prefix hash differs; `None` when the common
    /// range matches and only appends/truncations (if any) differ.
    pub first_changed_message: Option<usize>,
    /// All shared message positions have identical prefix hashes.
    pub messages_prefix_unchanged: bool,
    /// Components unchanged and the current messages strictly extend the previous prefix.
    pub append_only: bool,
    /// Components and the complete message list match the previous request.
    pub identical: bool,
}

fn short_hash(domain: &str, bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(domain.as_bytes());
    hasher.update([0]);
    hasher.update(bytes);
    let digest = hasher.finalize();
    digest[..8].iter().map(|b| format!("{b:02x}")).collect()
}

fn hash_json(domain: &str, value: &serde_json::Value) -> String {
    let bytes = serde_json::to_vec(value).unwrap_or_default();
    short_hash(domain, &bytes)
}

fn hash_bytes(domain: &str, bytes: &[u8]) -> String {
    short_hash(domain, bytes)
}

/// Hashes the components and messages of an actual provider request body.
/// Bodies are already provider-specific and serialized by the provider; only
/// digests leave this function.
pub fn prefix_from_body(body: &serde_json::Value) -> Prefix {
    let empty = serde_json::json!([]);
    let raw_messages = body
        .get("messages")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut message_start = 0usize;
    let system = if let Some(system) = body.get("system") {
        system.clone()
    } else if raw_messages
        .first()
        .and_then(|m| m.get("role"))
        .and_then(serde_json::Value::as_str)
        == Some("system")
    {
        message_start = 1;
        raw_messages[0].clone()
    } else {
        serde_json::Value::Null
    };
    let messages = &raw_messages[message_start..];
    let tools = body.get("tools").cloned().unwrap_or_else(|| empty.clone());

    let mut options = BTreeMap::new();
    if let Some(obj) = body.as_object() {
        for (key, value) in obj {
            if !matches!(key.as_str(), "system" | "tools" | "messages") {
                let text = serde_json::to_string(value).unwrap_or_default();
                options.insert(key.clone(), text);
            }
        }
    }
    let options_value: serde_json::Value = options
        .into_iter()
        .map(|(key, value)| (key, serde_json::Value::String(value)))
        .collect::<serde_json::Map<String, serde_json::Value>>()
        .into();

    let components = Components {
        system: hash_json("system", &system),
        tools: hash_json("tools", &tools),
        options: hash_json("options", &options_value),
    };

    // Chain each message onto the preceding cumulative digest. The chain starts
    // from a fixed domain, so component changes stay visible separately.
    let mut chain = short_hash("messages", b"");
    let mut prefixes = Vec::with_capacity(messages.len());
    for message in messages {
        let bytes = serde_json::to_vec(message).unwrap_or_default();
        let mut hasher = Sha256::new();
        hasher.update(chain.as_bytes());
        hasher.update([0]);
        hasher.update(&bytes);
        let digest = hasher.finalize();
        let full = digest[..]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        prefixes.push(full[..16].to_string());
        chain = full;
    }

    let total = {
        let mut text = String::new();
        text.push_str(&components.system);
        text.push_str(&components.tools);
        text.push_str(&components.options);
        if let Some(last) = prefixes.last() {
            text.push_str(last);
        } else {
            text.push_str(&chain);
        }
        hash_bytes("total", text.as_bytes())
    };
    Prefix {
        components,
        messages: prefixes,
        total,
    }
}

/// Compares `current` with the previous recorded request prefix, locating the
/// first component or message where the history stopped matching.
pub fn compare_prefix(previous: Option<(u32, &Prefix)>, current: &Prefix) -> PrefixChange {
    let Some((previous_seq, previous)) = previous else {
        return PrefixChange {
            previous_seq: None,
            current_messages: current.messages.len(),
            ..PrefixChange::default()
        };
    };
    let mut components_changed = Vec::new();
    if previous.components.system != current.components.system {
        components_changed.push("system".to_string());
    }
    if previous.components.tools != current.components.tools {
        components_changed.push("tools".to_string());
    }
    if previous.components.options != current.components.options {
        components_changed.push("options".to_string());
    }
    let common = previous
        .messages
        .iter()
        .zip(&current.messages)
        .take_while(|(a, b)| a == b)
        .count();
    let shared = previous.messages.len().min(current.messages.len());
    let first_changed_message = (common < shared).then_some(common);
    let messages_prefix_unchanged = common == shared;
    let identical = components_changed.is_empty()
        && previous.messages.len() == current.messages.len()
        && common == previous.messages.len()
        && previous.total == current.total;
    let append_only = components_changed.is_empty()
        && common == previous.messages.len()
        && current.messages.len() > previous.messages.len();
    PrefixChange {
        previous_seq: Some(previous_seq),
        components_changed,
        common_messages: common,
        previous_messages: previous.messages.len(),
        current_messages: current.messages.len(),
        first_changed_message,
        messages_prefix_unchanged,
        append_only,
        identical,
    }
}
