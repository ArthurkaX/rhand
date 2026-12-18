//! Provider-neutral conversation history.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Block {
    Text(String),
    /// A provider reasoning block kept verbatim (Anthropic `thinking` / `redacted_thinking`).
    Thinking(Value),
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        id: String,
        n: u32,
        content: String,
        is_error: bool,
    },
    /// An image in a user message; `data` is base64 of the image bytes.
    Image {
        media_type: String,
        data: String,
    },
}

/// `type` of a thinking block holding `reasoning_content` from an OpenAI-compatible API.
/// It carries no signature, so editing the history around it does not invalidate it.
pub const REASONING_CONTENT: &str = "reasoning_content";

/// A thinking block from an OpenAI-compatible API: `{"type": "reasoning_content", "thinking": text}`.
pub fn reasoning_block(text: impl Into<String>) -> Block {
    Block::Thinking(serde_json::json!({"type": REASONING_CONTENT, "thinking": text.into()}))
}

impl Block {
    /// A thinking block that only verifies with the provider that signed it (Anthropic).
    pub fn is_signed_thinking(&self) -> bool {
        matches!(self, Block::Thinking(v)
            if v.get("type").and_then(Value::as_str) != Some(REASONING_CONTENT))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Msg {
    pub role: Role,
    pub blocks: Vec<Block>,
}

impl Msg {
    pub fn user_text(s: impl Into<String>) -> Self {
        Msg {
            role: Role::User,
            blocks: vec![Block::Text(s.into())],
        }
    }

    #[cfg(test)]
    pub fn assistant_text(s: impl Into<String>) -> Self {
        Msg {
            role: Role::Assistant,
            blocks: vec![Block::Text(s.into())],
        }
    }
}

/// Rough token cost of one image, standing in for its real pixel-based count.
pub const IMAGE_TOKENS: u64 = 1_000;

/// Rough token estimate (≈4 chars per token) for text not yet measured by the provider.
pub fn est_tokens(s: &str) -> u64 {
    (s.len() as u64).div_ceil(4)
}

pub fn est_msg_tokens(m: &Msg) -> u64 {
    m.blocks
        .iter()
        .map(|b| match b {
            Block::Text(t) => est_tokens(t),
            Block::Thinking(v) => est_tokens(&v.to_string()),
            Block::ToolUse { input, .. } => est_tokens(&input.to_string()) + 10,
            Block::ToolResult { content, .. } => est_tokens(content) + 10,
            Block::Image { .. } => IMAGE_TOKENS,
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_image_costs_a_constant_number_of_tokens() {
        let msg = Msg {
            role: Role::User,
            blocks: vec![Block::Image {
                media_type: "image/png".into(),
                data: "x".repeat(100_000),
            }],
        };
        assert_eq!(est_msg_tokens(&msg), IMAGE_TOKENS);
    }
}
