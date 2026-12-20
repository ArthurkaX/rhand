//! Replaying a stored session into the feed without touching the provider history.

use super::*;

impl App {
    /// Draws a provider history the way it happened: tasks, answers, tools.
    pub(in crate::ui) fn replay(&mut self, history: &[Msg]) {
        self.replies.clear();
        self.current_reply.clear();
        let mut pending: HashMap<String, (String, Option<String>, bool, Option<String>)> =
            HashMap::new();
        let mut in_turn = false;
        let mut image_no = 0u32;
        for msg in history {
            match msg.role {
                Role::User => {
                    let mut display = String::new();
                    let mut compacted = false;
                    let mut images = Vec::new();
                    for block in &msg.blocks {
                        match block {
                            MsgBlock::Text(text) => {
                                if crate::session::is_context_block(text)
                                    || crate::session::is_prefetch_block(text)
                                    || text.starts_with("[meter] ")
                                    || text.starts_with("[harness] ")
                                    || text.starts_with("Your last reply was cut off")
                                {
                                    continue;
                                }
                                if compaction::is_summary_message(text)
                                    || text.starts_with("Summary of the work so far:")
                                {
                                    compacted = true;
                                    continue;
                                }
                                display.push_str(text);
                            }
                            MsgBlock::Image { media_type, data } => {
                                image_no += 1;
                                display.push_str(&format!("[Image #{image_no}]"));
                                images.push(ImageRef::from_base64(media_type.clone(), data));
                            }
                            MsgBlock::ToolResult {
                                id,
                                n,
                                content,
                                is_error,
                            } => {
                                let (command, description, detach, image) =
                                    pending.remove(id).unwrap_or_default();
                                let result = tool_result(content, *n, *is_error);
                                let succeeded = images::tool_result_succeeded(&result);
                                self.feed.start_tool_with_image(
                                    *n,
                                    command.clone(),
                                    description,
                                    detach,
                                    image.clone(),
                                );
                                self.feed.finish_tool(*n, result);
                                self.attach_tool_images(*n, &command, image.as_deref(), succeeded);
                            }
                            _ => {}
                        }
                    }
                    if compacted {
                        self.notice("context compacted");
                    }
                    if !display.is_empty() {
                        if in_turn {
                            self.feed.push(Item::Receipt {
                                receipt: Receipt::Done,
                                elapsed: Duration::ZERO,
                            });
                        }
                        self.feed.push(Item::User(display));
                        if !images.is_empty() {
                            self.feed.push(Item::Images(images));
                        }
                        in_turn = true;
                    }
                }
                Role::Assistant => {
                    let mut images = Vec::new();
                    for block in &msg.blocks {
                        match block {
                            MsgBlock::Text(text) => {
                                if !text.trim().is_empty() {
                                    self.replies.push(text.clone());
                                    self.feed.push(Item::Assistant {
                                        text: text.clone(),
                                        done: true,
                                    });
                                }
                            }
                            MsgBlock::Thinking(value) => {
                                if let Some(text) = value.get("thinking").and_then(|v| v.as_str()) {
                                    self.add_thinking(text);
                                }
                            }
                            MsgBlock::ToolUse { id, input, .. } => {
                                let command = input
                                    .get("command")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let description = input
                                    .get("description")
                                    .and_then(|v| v.as_str())
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty())
                                    .map(str::to_string);
                                let detach = input
                                    .get("detach")
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(false);
                                let image = input
                                    .get("image")
                                    .and_then(|v| v.as_str())
                                    .map(str::trim)
                                    .filter(|path| !path.is_empty())
                                    .map(str::to_string);
                                pending.insert(id.clone(), (command, description, detach, image));
                            }
                            MsgBlock::ToolResult {
                                id,
                                n,
                                content,
                                is_error,
                            } => {
                                let (command, description, detach, image) =
                                    pending.remove(id).unwrap_or_default();
                                let result = tool_result(content, *n, *is_error);
                                let succeeded = images::tool_result_succeeded(&result);
                                self.feed.start_tool_with_image(
                                    *n,
                                    command.clone(),
                                    description,
                                    detach,
                                    image.clone(),
                                );
                                self.feed.finish_tool(*n, result);
                                self.attach_tool_images(*n, &command, image.as_deref(), succeeded);
                            }
                            MsgBlock::Image { media_type, data } => {
                                images.push(ImageRef::from_base64(media_type.clone(), data));
                            }
                        }
                    }
                    if !images.is_empty() {
                        self.feed.push(Item::Images(images));
                    }
                }
            }
        }
        if in_turn {
            self.feed.push(Item::Receipt {
                receipt: Receipt::Done,
                elapsed: Duration::ZERO,
            });
        }
        self.next_image = image_no;
    }
}
