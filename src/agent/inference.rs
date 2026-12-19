use super::*;

impl Agent {
    pub async fn run(&mut self, task: String) -> Result<String> {
        let blocks = vec![Block::Text(task.clone())];
        self.run_input(task.clone(), blocks, true, Some(task)).await
    }

    /// Runs a user turn whose blocks may include pasted images.
    pub async fn run_user(&mut self, message: UserMessage) -> Result<String> {
        let task = user_task_text(&message.blocks);
        self.run_input(message.label, message.blocks, true, Some(task))
            .await
    }

    /// Runs a new turn with harness notes (and an optional queued user message).
    pub async fn run_harness(&mut self, turn: HarnessTurn) -> Result<String> {
        let task = turn.user.as_ref().map(|user| user_task_text(&user.blocks));
        let label = turn
            .user
            .as_ref()
            .map(|user| user.label.clone())
            .unwrap_or_else(|| turn.notes.clone());
        let mut blocks = Vec::new();
        if !turn.notes.is_empty() {
            blocks.push(Block::Text(turn.notes));
        }
        if let Some(user) = turn.user {
            blocks.extend(user.blocks);
        }
        if blocks.is_empty() {
            blocks.push(Block::Text(String::new()));
        }
        let answer = self.run_input(label, blocks, false, task).await;
        #[cfg(test)]
        if answer.is_ok() && self.test_events_after_turn > 0 {
            self.test_events_after_turn -= 1;
            self.job_notices
                .push("[harness] test background event".into());
        }
        answer
    }

    pub(super) async fn run_input(
        &mut self,
        label: String,
        mut blocks: Vec<Block>,
        add_prefetch: bool,
        new_task: Option<String>,
    ) -> Result<String> {
        self.load_transcript_if_edited("between turns");
        self.checkpoint_turn(&label);
        self.task = label.clone();
        if self.meta.title.is_empty() {
            self.meta.title = session::title_from(&label);
        }
        let first_message = self.history.is_empty();
        if !self.notes.is_empty() {
            self.flush_notes();
        }
        let on_task_compact = new_task.filter(|_| {
            self.previous_work_finished()
                && self
                    .on_task_compact_limit()
                    .is_some_and(|limit| self.context_tokens() as f64 > limit)
        });
        if first_message {
            blocks.insert(0, Block::Text(session::context_block(&self.cwd)));
        }
        if add_prefetch
            && self.cfg.prefetch
            && let Some(block) = prefetch::project_block(&self.cwd, &label, first_message).await
        {
            let at = if first_message { 1 } else { 0 };
            blocks.insert(at, Block::Text(block));
        }
        self.history.push(Msg {
            role: Role::User,
            blocks,
        });
        self.meta.unfinished_turn = true;
        self.persist();

        let mut on_task_compact = on_task_compact;
        let mut overflow_compacted = false;
        let mut accumulated = String::new();
        for _ in 1..=self.cfg.max_turns {
            if !overflow_compacted {
                self.prepare_request();
                if let Some(task) = on_task_compact.take() {
                    self.compact_context_with_task(true, Some(&task)).await?;
                }
                self.compact_context(false).await?;
            }

            let mut retried_thinking = false;
            let (reply, metrics) = loop {
                self.prepare_request();
                let (result, metrics) = self
                    .complete(RequestOptions::normal(ToolChoice::Auto))
                    .await;
                match result {
                    Ok(r) => {
                        self.edited_pending = false;
                        break (r, metrics);
                    }
                    Err(e) => {
                        self.record_telemetry(
                            "step",
                            self.turns_done + 1,
                            &metrics,
                            Usage::default(),
                            false,
                            None,
                            0,
                            Some(short_error(&e)),
                        );
                        if self.edited_pending
                            && provider::rejects_transcript_edit(&e)
                            && self.restore_last_good(&e)
                        {
                            continue;
                        }
                        if !retried_thinking && is_thinking_error(&e) {
                            self.emit(Event::Notice(
                                "thinking signature rejected: dropping all thinking blocks and retrying"
                                    .into(),
                            ));
                            self.drop_thinking();
                            retried_thinking = true;
                            self.persist();
                            continue;
                        }
                        if provider::image_rejection(&e) {
                            return Err(e.context(
                                "the model or endpoint rejected an image; edit transcript.json with /context or rewind to a message without images (nothing was removed automatically)",
                            ));
                        }
                        if compaction::overflow(&e) {
                            if !overflow_compacted && self.compact_context(true).await? {
                                overflow_compacted = true;
                                continue;
                            }
                            let window = if self.cfg.context_window > 0 {
                                format!(" of {} tokens", self.cfg.context_window)
                            } else {
                                String::new()
                            };
                            return Err(e.context(format!(
                                "the context no longer fits the model's window{window}"
                            )));
                        }
                        return Err(e);
                    }
                }
            };
            overflow_compacted = false;

            if reply.stop_reason.as_deref() == Some("refusal") {
                self.record_telemetry(
                    "step",
                    self.turns_done + 1,
                    &metrics,
                    reply.usage,
                    true,
                    None,
                    0,
                    Some("model refused".into()),
                );
                let text = reply.text();
                bail!(
                    "model refused to continue{}",
                    if text.is_empty() {
                        String::new()
                    } else {
                        format!(": {text}")
                    }
                );
            }
            self.total.plus(reply.usage);
            self.turns_done += 1;
            if let Some(text) = thinking_text(&reply) {
                self.emit(Event::Thinking(text));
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
            let tool_calls = tool_uses.len() as u32;

            let reply_context = reply.usage.context();
            self.history.push(Msg {
                role: Role::Assistant,
                blocks: reply.blocks.clone(),
            });
            self.last_context = reply_context;
            self.measured_at = self.history.len();

            let meter = Meter {
                context: reply_context,
                prompt: reply.usage.prompt(),
                window: self.cfg.context_window,
                total: self.total,
                cost: self.cfg.price.as_ref().map(|p| self.total.cost(p)),
                elapsed: self.started.elapsed(),
                turn: self.turns_done,
            };
            let meter_line = meter.line();

            if tool_uses.is_empty() {
                // Like freehand, every reply is followed by the meter, the final one too,
                // so the next task starts after it.
                self.load_transcript_if_edited("mid-turn");
                self.flush_notes();
                let mut blocks = Vec::new();
                if truncated {
                    blocks.push(Block::Text(
                        "Your last reply was cut off by max_tokens. Continue from where it stopped."
                            .into(),
                    ));
                }
                blocks.push(Block::Text(meter_line));
                self.history.push(Msg {
                    role: Role::User,
                    blocks,
                });
                accumulated.push_str(&reply.text());
                if !truncated && !accumulated.trim().is_empty() {
                    self.meta.unfinished_turn = false;
                }
                self.persist();
                self.record_telemetry(
                    "step",
                    self.turns_done,
                    &metrics,
                    reply.usage,
                    true,
                    None,
                    0,
                    None,
                );
                if truncated {
                    continue;
                }
                self.emit(Event::Meter(meter));
                let text = accumulated;
                if text.trim().is_empty() {
                    bail!("model returned an empty reply without calling bash");
                }
                return Ok(text);
            }

            accumulated.clear();
            let tools_started = Instant::now();
            let mut results = Vec::new();
            for (id, input) in tool_uses {
                results.push(self.run_tool(&id, input).await);
            }
            let bash_ms = Some(tools_started.elapsed().as_millis() as u64);
            if truncated {
                results.push(Block::Text(
                    "Your last reply was cut off by max_tokens; part of it may be missing. Continue the task."
                        .into(),
                ));
            }
            // Keep the tool results in the current turn's tail before adopting an edit
            // made through bash, then append the meter line after the edit.
            self.history.push(Msg {
                role: Role::User,
                blocks: results,
            });
            self.load_transcript_if_edited("mid-turn");
            self.flush_notes();
            if let Some(last) = self.history.last_mut()
                && last.role == Role::User
            {
                last.blocks.push(Block::Text(meter_line));
            } else {
                self.history.push(Msg::user_text(meter_line));
            }
            self.persist();
            self.record_telemetry(
                "step",
                self.turns_done,
                &metrics,
                reply.usage,
                true,
                bash_ms,
                tool_calls,
                None,
            );
            self.emit(Event::Meter(meter));
        }

        bail!("no final answer after {} turns", self.cfg.max_turns)
    }

    /// Adopts an edited transcript, moves queued notes into the history, and
    /// writes exactly the history the next request will send.
    pub(super) fn prepare_request(&mut self) {
        self.load_transcript_if_edited("before the call");
        self.flush_notes();
        self.persist();
    }

    /// One provider request, streaming the reply's text to the sink.
    pub(super) async fn complete(
        &mut self,
        options: RequestOptions,
    ) -> (Result<Reply>, StreamMetrics) {
        let mut printed = false;
        let sink = Arc::clone(&self.sink);
        let tool_description = provider::tool_description(
            &provider::current_user(),
            &self.cwd,
            self.cfg.check_interval,
            self.cfg.watch,
            self.cfg.react,
            self.cfg.stall,
            self.cfg.watch_max,
        );
        let provider: &dyn Provider = &*self.provider;
        let started = Instant::now();
        let mut recorder = telemetry::Recorder::new(started);
        let result = provider
            .complete(
                &self.system,
                &tool_description,
                &self.history,
                options,
                &mut |event: Progress<'_>| {
                    let mut sink = match sink.lock() {
                        Ok(sink) => sink,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    match event {
                        Progress::Text(text) => {
                            if !text.is_empty() {
                                recorder.observe(DeltaKind::Output, Instant::now());
                            }
                            printed = true;
                            sink.emit(Event::Text(text.to_string()));
                        }
                        Progress::Reasoning(piece) => {
                            if !piece.is_empty() {
                                recorder.observe(DeltaKind::Reasoning, Instant::now());
                            }
                        }
                        Progress::ToolCall => {
                            recorder.observe(DeltaKind::Output, Instant::now());
                        }
                        Progress::Notice(notice) => sink.emit(Event::Notice(notice.to_string())),
                        Progress::Retry { seconds, text } => sink.emit(Event::Retry {
                            seconds,
                            text: text.to_string(),
                        }),
                    }
                },
            )
            .await;
        if printed {
            self.emit(Event::TextEnd);
        }
        let metrics = recorder.finish(Instant::now());
        (result, metrics)
    }

    /// Appends one telemetry record; a failure is reported as a notice only.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_telemetry(
        &mut self,
        kind: &str,
        turn: u32,
        metrics: &StreamMetrics,
        usage: Usage,
        ok: bool,
        bash_ms: Option<u64>,
        tool_calls: u32,
        error: Option<String>,
    ) {
        self.telemetry_seq += 1;
        let step = telemetry::Step {
            seq: self.telemetry_seq,
            turn,
            kind: kind.to_string(),
            time: session::now(),
            total_ms: metrics.request_ms + bash_ms.unwrap_or(0),
            request_ms: metrics.request_ms,
            first_delta_ms: metrics.first_delta_ms,
            reasoning_ms: metrics.reasoning_ms,
            generation_ms: metrics.generation_ms,
            bash_ms,
            cache_share: telemetry::cache_share(&usage),
            usage,
            tool_calls,
            ok,
            prefetch: self.cfg.prefetch,
            error,
        };
        if let Err(e) = telemetry::append(&self.session.dir, &step) {
            self.emit(Event::Notice(format!("telemetry not saved: {e:#}")));
        }
    }

    /// After a cancelled turn, answers every dangling `tool_use` of the last
    /// assistant message so the next request stays valid for both APIs.
    pub fn interrupt_turn(&mut self) {
        // The cancelled future dropped its join handle, but the blocking bash loop
        // is still polling: this flag makes it kill the process group and return.
        self.cancel.store(true, Ordering::SeqCst);
        let Some(last) = self.history.last() else {
            return;
        };
        if last.role != Role::Assistant {
            return;
        }
        let ids: Vec<String> = last
            .blocks
            .iter()
            .filter_map(|b| match b {
                Block::ToolUse { id, .. } => Some(id.clone()),
                _ => None,
            })
            .collect();
        if ids.is_empty() {
            return;
        }
        let blocks = ids
            .into_iter()
            .map(|id| Block::ToolResult {
                id,
                n: self.calls,
                content: "interrupted by the user (Ctrl-C); the output was discarded".into(),
                is_error: true,
            })
            .collect();
        self.history.push(Msg {
            role: Role::User,
            blocks,
        });
        self.persist();
    }

    /// The provider's name, for `/status`.
    /// Prompt and completion tokens over the whole session.
    pub fn totals(&self) -> (u64, u64) {
        (self.total.prompt(), self.total.output)
    }

    pub fn provider_name(&self) -> &'static str {
        match self.cfg.provider {
            ProviderKind::Anthropic => "anthropic",
            ProviderKind::Openai => "openai",
        }
    }

    /// The models offered by `/model`.
    pub async fn list_models(&self) -> Result<Vec<String>> {
        match self.cfg.provider {
            ProviderKind::Anthropic => Ok(anthropic_models(&self.cfg.model)),
            ProviderKind::Openai => {
                crate::llm::openai::list_models(
                    &self.client,
                    &self.cfg.base_url,
                    &self.cfg.api_key,
                    &self.cfg.headers,
                )
                .await
            }
        }
    }
}
