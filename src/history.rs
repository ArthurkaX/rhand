//! Provider-neutral conversation history.

use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

#[derive(Clone, Debug)]
pub enum Block {
    Text(String),
    /// A provider reasoning block kept verbatim (Anthropic `thinking` / `redacted_thinking`).
    Thinking(Value),
    ToolUse { id: String, name: String, input: Value },
    ToolResult { id: String, #[allow(dead_code)] n: u32, content: String, is_error: bool },
}

#[derive(Clone, Debug)]
pub struct Msg {
    pub role: Role,
    pub blocks: Vec<Block>,
}

impl Msg {
    pub fn user_text(s: impl Into<String>) -> Self {
        Msg { role: Role::User, blocks: vec![Block::Text(s.into())] }
    }
}

/// Rough token estimate (≈4 chars per token) for text not yet measured by the provider.
pub fn est_tokens(s: &str) -> u64 {
    (s.len() as u64).div_ceil(4)
}

#[allow(dead_code)]
pub fn est_msg_tokens(m: &Msg) -> u64 {
    m.blocks
        .iter()
        .map(|b| match b {
            Block::Text(t) => est_tokens(t),
            Block::Thinking(v) => est_tokens(&v.to_string()),
            Block::ToolUse { input, .. } => est_tokens(&input.to_string()) + 10,
            Block::ToolResult { content, .. } => est_tokens(content) + 10,
        })
        .sum()
}
