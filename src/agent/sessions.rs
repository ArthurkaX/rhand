use super::*;

impl Agent {
    /// What the UI needs after a session change, copied out so the agent's
    /// state stays its own.
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            dir: self.session.dir.clone(),
            cwd: self.cwd.clone(),
            meta: self.meta.clone(),
            history: self.history.clone(),
        }
    }

    /// The full id of the session the agent is in now.
    pub fn session_id(&self) -> String {
        self.session.id()
    }

    /// Switches the model of this session and of new ones made from it.
    pub fn set_model(&mut self, model: &str) -> Result<()> {
        let model = model.trim();
        if model.is_empty() {
            bail!("the model name is empty");
        }
        self.cfg.model = model.to_string();
        self.provider = providers::build(&self.cfg, self.client.clone());
        self.meta.model = self.cfg.model.clone();
        if let Some(source) = &mut self.source {
            source.remembered.model = Some(self.cfg.model.clone());
        }
        self.persist();
        Ok(())
    }

    /// Sets the reasoning effort (`None` leaves the provider default).
    pub fn set_effort(&mut self, effort: Option<&str>) -> Result<()> {
        if let Some(level) = effort
            && !EFFORTS.contains(&level)
        {
            bail!(
                "{} takes the effort {}",
                self.cfg.model,
                efforts_text(&EFFORTS)
            );
        }
        self.cfg.effort = effort.map(str::to_string);
        self.provider = providers::build(&self.cfg, self.client.clone());
        if let Some(source) = &mut self.source {
            source.remembered.effort = self.cfg.effort.clone();
        }
        self.persist();
        Ok(())
    }

    /// Sets the rolling compaction threshold (`None` disables it).
    pub fn set_autocompact(&mut self, threshold: Option<u64>) {
        self.cfg.autocompact = threshold;
        if let Some(source) = &mut self.source {
            source.remembered.autocompact = Some(match threshold {
                Some(tokens) => Autocompact::Limit(tokens),
                None => Autocompact::Off,
            });
        }
        self.save_meta_only();
    }

    /// The model, effort and autocompact the session runs with go to `session.json`.
    pub(super) fn record_choices(&mut self) {
        self.meta.model = self.cfg.model.clone();
        self.meta.effort = self.cfg.effort.clone();
        self.meta.autocompact = Some(match self.cfg.autocompact {
            Some(tokens) => Autocompact::Limit(tokens),
            None => Autocompact::Off,
        });
    }

    /// The configuration of an opened session: its folder's layers and its own choices.
    pub(super) fn configure_for(&mut self, cwd: &std::path::Path, meta: &Meta) -> Result<()> {
        let cfg = match &self.source {
            Some(source) => source.resolve(cwd, &meta.choices())?,
            None => {
                let mut cfg = self.cfg.clone();
                if !meta.model.trim().is_empty() {
                    cfg.model = meta.model.trim().to_string();
                }
                if let Some(effort) = meta.effort.as_deref().filter(|e| EFFORTS.contains(e)) {
                    cfg.effort = Some(effort.to_string());
                }
                if let Some(choice) = meta.autocompact {
                    cfg.autocompact = choice.threshold();
                }
                cfg
            }
        };
        self.cfg = cfg;
        self.provider = providers::build(&self.cfg, self.client.clone());
        Ok(())
    }

    /// Model, effort and autocompact in use, for the interface after `/resume`.
    pub fn choices(&self) -> (String, Option<String>, Option<u64>) {
        (
            self.cfg.model.clone(),
            self.cfg.effort.clone(),
            self.cfg.autocompact,
        )
    }

    /// The effective settings the interface shows and uses for this session.
    pub fn settings(&self) -> RuntimeSettings {
        let (model, effort, autocompact) = self.choices();
        RuntimeSettings {
            model,
            effort,
            autocompact,
            window: self.cfg.context_window,
            check_interval: self.cfg.check_interval,
            watch: self.cfg.watch,
            react: self.cfg.react,
            stall: self.cfg.stall,
        }
    }

    /// Queues a harness note for the model; it goes before the next user message.
    pub fn note(&mut self, text: impl Into<String>) {
        self.notes.push(text.into());
    }

    /// Makes sure the session's files on disk match what the agent holds.
    pub fn save_now(&mut self) {
        self.persist();
    }

    /// Queues a note for the model; it is moved into the history before the next request.
    pub(super) fn flush_notes(&mut self) {
        if self.notes.is_empty() {
            return;
        }
        let notes = std::mem::take(&mut self.notes).join("\n");
        self.history.push(Msg::user_text(notes));
    }

    /// Adopts an edited `transcript.json`; its reasoning is left exactly as written.
    pub fn load_transcript_if_edited(&mut self, when: &str) -> TranscriptLoad {
        self.load_transcript_impl(when, false)
    }

    /// `/context`: the same mechanism, but signed thinking blocks are reset as before.
    pub fn reload_context(&mut self) -> TranscriptLoad {
        let out = self.load_transcript_impl("in /context", true);
        if !matches!(out, TranscriptLoad::Unchanged) {
            self.flush_notes();
            self.persist();
        }
        out
    }

    pub(super) fn load_transcript_impl(
        &mut self,
        _when: &str,
        strip_signed: bool,
    ) -> TranscriptLoad {
        let path = self.session.transcript_path();
        let raw = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return TranscriptLoad::Unchanged;
            }
            Err(e) => {
                let error = format!("{e}");
                self.notes.push(format!(
                    "[harness] transcript.json was edited but could not be loaded ({error}); the previous transcript is used."
                ));
                return TranscriptLoad::Invalid(error);
            }
        };
        let sha = session::sha256_hex(&raw);
        if sha == self.transcript_sha {
            return TranscriptLoad::Unchanged;
        }
        let tail = self
            .history
            .get(self.saved_len..)
            .map(<[Msg]>::to_vec)
            .unwrap_or_default();
        let mut edited = match session::parse_transcript(&self.session.dir, &raw) {
            Ok(items) => items,
            Err(e) => {
                let error = format!("{e:#}");
                self.notes.push(format!(
                    "[harness] transcript.json was edited but could not be loaded ({error}); the previous transcript is used."
                ));
                self.transcript_sha = sha;
                return TranscriptLoad::Invalid(error);
            }
        };
        let mut thinking_dropped = 0;
        if strip_signed {
            let (cleaned, dropped) = strip_thinking(edited);
            edited = cleaned;
            thinking_dropped = dropped;
        }
        let before = self.saved_len;
        let after = edited.len();
        let tail_len = tail.len();
        let kept = if tail_len > 0 {
            format!("; the {tail_len} items of the current turn were appended after them")
        } else {
            String::new()
        };
        self.history = edited;
        self.history.extend(tail);
        self.transcript_sha = sha;
        self.edited_pending = true;
        self.last_context = 0;
        self.measured_at = 0;
        self.calls = max_call(&self.history);
        self.task = first_task(&self.history);
        self.notes.push(format!(
            "[harness] loaded your edited transcript.json ({before} -> {after} items{kept})."
        ));
        TranscriptLoad::Loaded {
            before,
            after,
            tail: tail_len,
            thinking_dropped,
        }
    }

    /// Restores `transcript.last_good.json` after the API rejects a pending edit.
    pub(super) fn restore_last_good(&mut self, error: &anyhow::Error) -> bool {
        let path = session::last_good_path(&self.session.dir);
        let Ok(raw) = std::fs::read(&path) else {
            return false;
        };
        let Ok(history) = session::parse_transcript(&self.session.dir, &raw) else {
            return false;
        };
        let Some((reason, detail)) = provider::transcript_rejection(error) else {
            return false;
        };
        let detail: String = detail.chars().take(1500).collect();
        self.history = history;
        self.edited_pending = false;
        self.last_context = 0;
        self.measured_at = 0;
        self.calls = max_call(&self.history);
        self.task = first_task(&self.history);
        self.notes.push(format!(
            "[harness] the API rejected your edited transcript ({reason}); the last accepted transcript was restored. Error: {detail}"
        ));
        self.flush_notes();
        self.persist();
        true
    }

    /// Records the folder before a turn for `/diff` and `/undo`; failures are notices, not turn errors.
    pub(super) fn checkpoint_turn(&mut self, task: &str) {
        let snaps = Snapshots::new(&self.session.dir, &self.cwd);
        if let Some(reason) = snaps.disabled() {
            if !self.snap_warned {
                self.snap_warned = true;
                self.emit(Event::Notice(reason.to_string()));
            }
            return;
        }
        if let Err(e) = snaps.checkpoint(&snapshot_label(task)) {
            self.emit(Event::Notice(format!(
                "/diff and /undo: snapshot failed: {e:#}"
            )));
        }
    }

    /// `/new`: a fresh directory, an empty history; the provider stays.
    pub fn new_session(&mut self) -> Result<()> {
        let (session, meta) = Session::create(&self.cwd, &self.cfg.model)?;
        session::release_pid(&self.session.dir);
        self.session = session;
        self.meta = meta;
        self.telemetry_seq = telemetry::count(&self.session.dir);
        self.reset_telemetry_baseline();
        self.history.clear();
        self.calls = 0;
        self.turns_done = 0;
        self.last_context = 0;
        self.measured_at = 0;
        self.total = Usage::default();
        self.task.clear();
        self.kill_old_jobs("previous session");
        self.notes.clear();
        self.snap_warned = false;
        self.transcript_sha.clear();
        self.saved_len = 0;
        self.edited_pending = false;
        self.system = system_prompt(&self.session);
        session::write_pid(&self.session.dir)?;
        self.persist();
        Ok(())
    }

    /// `/fork`: this history copied into a new session; the old one stays as it is.
    pub fn fork_session(&mut self) -> Result<std::path::PathBuf> {
        let (session, mut meta) = Session::create(&self.cwd, &self.cfg.model)?;
        meta.title = if self.meta.title.is_empty() {
            "branch".to_string()
        } else {
            format!("{} (branch)", self.meta.title)
        };
        meta.turns = self.turns_done;
        meta.context = self.last_context;
        meta.usage = self.total;
        meta.transcript_edit_pending = self.edited_pending;
        meta.unfinished_turn = self.meta.unfinished_turn;
        meta.pruned_since_task = self.meta.pruned_since_task;
        let sha = session::save_transcript(&session.dir, &self.history)?;
        meta.transcript_sha = sha.clone();
        session::save_meta(&session.dir, &meta)?;
        if !self.edited_pending {
            session::copy_last_good(&session.dir)?;
        }
        session::release_pid(&self.session.dir);
        self.session = session;
        self.meta = meta;
        self.telemetry_seq = telemetry::count(&self.session.dir);
        self.reset_telemetry_baseline();
        self.transcript_sha = sha;
        self.saved_len = self.history.len();
        self.kill_old_jobs("previous session");
        self.notes.clear();
        self.system = system_prompt(&self.session);
        session::write_pid(&self.session.dir)?;
        Ok(self.session.dir.clone())
    }

    /// The user's messages, oldest first, for the rewind picker.
    pub fn checkpoints(&self) -> Vec<(usize, String)> {
        let mut found = Vec::new();
        for (index, msg) in self.history.iter().enumerate() {
            if msg.role != Role::User {
                continue;
            }
            for block in &msg.blocks {
                if let Block::Text(text) = block
                    && !session::is_context_block(text)
                    && !session::is_prefetch_block(text)
                    && !text.starts_with("[meter] ")
                    && !text.starts_with("[harness] ")
                    && !compaction::is_summary_message(text)
                    && !text.starts_with("Summary of the work so far:")
                    && !text.starts_with("Your last reply was cut off")
                {
                    let first = text.lines().next().unwrap_or("").trim().to_string();
                    found.push((index, first));
                    break;
                }
            }
        }
        found
    }

    /// Drops the history from `at` on and gives back the message that started
    /// that turn, for the input. The files are left as they are.
    pub fn rewind_to(&mut self, at: usize) -> Result<String> {
        if at >= self.history.len() {
            bail!("there is no message to rewind to");
        }
        let text = self
            .checkpoints()
            .into_iter()
            .find(|(index, _)| *index == at)
            .map(|(_, text)| text);
        let Some(text) = text else {
            bail!("the message at {at} is not one you sent");
        };
        self.history.truncate(at);
        self.meta.unfinished_turn = false;
        self.meta.pruned_since_task = false;
        self.turns_done = self
            .history
            .iter()
            .filter(|m| m.role == Role::Assistant)
            .count() as u32;
        self.last_context = 0;
        self.measured_at = 0;
        self.calls = max_call(&self.history);
        self.task = first_task(&self.history);
        self.persist();
        Ok(text)
    }

    /// `/resume` and `rh -r`: switch to a session already on disk. A session
    /// made in another folder takes the agent there, prompt and all.
    pub fn open_session(&mut self, dir: &std::path::Path) -> Result<()> {
        let mut meta = session::load_meta(dir)?;
        let history = session::load_transcript(dir)?;
        let cwd = if meta.cwd.is_dir() {
            meta.cwd.clone()
        } else {
            self.cwd.clone()
        };
        self.configure_for(&cwd, &meta)?;
        if cwd != self.cwd {
            self.cwd = cwd;
            self.emit(Event::Notice(format!("working in {}", self.cwd.display())));
        }
        session::release_pid(&self.session.dir);
        self.session = Session {
            dir: dir.to_path_buf(),
        };
        self.telemetry_seq = telemetry::count(&self.session.dir);
        self.reset_telemetry_baseline();
        self.system = system_prompt(&self.session);
        self.turns_done = meta.turns;
        self.last_context = meta.context;
        self.measured_at = history.len();
        self.calls = max_call(&history);
        self.task = first_task(&history);
        self.transcript_sha = if !meta.transcript_sha.is_empty() {
            meta.transcript_sha.clone()
        } else {
            std::fs::read(self.session.transcript_path())
                .ok()
                .map(|bytes| session::sha256_hex(&bytes))
                .unwrap_or_default()
        };
        self.saved_len = history.len();
        self.edited_pending = meta.transcript_edit_pending;
        self.history = history;
        meta.updated = session::now();
        self.total = meta.usage;
        self.meta = meta;
        self.kill_old_jobs("previous session");
        self.notes.clear();
        session::write_pid(&self.session.dir)?;
        self.persist();
        Ok(())
    }

    /// Removes a session directory nothing ever happened in, so quitting a
    /// fresh `rh` or canceling the startup picker leaves no litter.
    pub fn discard_if_empty(&mut self) {
        if self.meta.title.is_empty() && self.turns_done == 0 && self.history.is_empty() {
            let _ = std::fs::remove_dir_all(&self.session.dir);
        }
    }

    pub fn rename(&mut self, title: &str) {
        self.meta.title = title.trim().to_string();
        self.persist();
    }

    /// Saves the session; like freehand, every save without a pending edit also
    /// refreshes `transcript.last_good.json`, so a revert keeps the current task.
    pub(super) fn persist(&mut self) {
        self.load_transcript_if_edited("before saving");
        self.meta.context = self.last_context;
        self.meta.turns = self.turns_done;
        self.meta.usage = self.total;
        self.record_choices();
        self.meta.updated = session::now();
        self.meta.transcript_edit_pending = self.edited_pending;
        let saved = session::save_transcript(&self.session.dir, &self.history).and_then(|sha| {
            self.transcript_sha = sha.clone();
            self.saved_len = self.history.len();
            self.meta.transcript_sha = sha;
            if !self.edited_pending {
                session::copy_last_good(&self.session.dir)?;
            }
            session::save_meta(&self.session.dir, &self.meta)
        });
        if let Err(e) = saved {
            self.emit(Event::Notice(format!("session not saved: {e:#}")));
        }
    }

    pub(super) fn save_meta_only(&mut self) {
        self.meta.context = self.last_context;
        self.meta.turns = self.turns_done;
        self.meta.usage = self.total;
        self.record_choices();
        self.meta.updated = session::now();
        self.meta.transcript_sha = self.transcript_sha.clone();
        self.meta.transcript_edit_pending = self.edited_pending;
        if let Err(e) = session::save_meta(&self.session.dir, &self.meta) {
            self.emit(Event::Notice(format!("session not saved: {e:#}")));
        }
    }
}
