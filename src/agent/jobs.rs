use super::*;

// Match a literal delay followed by a status probe. Leave shell scripts,
// condition loops and delays used as test fixtures alone.
pub(super) fn delayed_poll(command: &str) -> bool {
    let command = command.trim_start();
    let Some(pos) = command.find([';', '\n', '&']) else {
        return false;
    };
    let (delay, rest) = command.split_at(pos);
    let Some(rest) = rest
        .strip_prefix("&&")
        .or_else(|| rest.strip_prefix([';', '\n']))
    else {
        return false;
    };
    let mut words = delay.split_whitespace();
    if !matches!(
        words.next(),
        Some("sleep" | "/bin/sleep" | "/usr/bin/sleep")
    ) {
        return false;
    }
    let Some(duration) = words.next() else {
        return false;
    };
    let number = duration
        .strip_suffix(['s', 'm', 'h', 'd'])
        .unwrap_or(duration);
    if words.next().is_some() || !number.parse::<f64>().is_ok_and(|n| n > 0.0) {
        return false;
    }
    let probe = rest
        .trim_start()
        .split([' ', '\t', '\n', ';', '|', '&', '>', '<'])
        .next();
    matches!(
        probe,
        Some(
            "tail"
                | "head"
                | "cat"
                | "ps"
                | "pgrep"
                | "grep"
                | "rg"
                | "stat"
                | "ls"
                | "wc"
                | "test"
                | "["
                | "[["
        )
    )
}

impl Agent {
    /// Why a wait that began at `since` must return control now, if it must.
    fn release_reason(&self, since: Instant) -> Option<&'static str> {
        if self.steer.requested() {
            Some("steered by the user (Ctrl+Enter)")
        } else if self.inbox.overdue(since) {
            Some("returned early: the user sent a message")
        } else {
            None
        }
    }

    pub(super) async fn run_tool(&mut self, id: &str, input: Value) -> Block {
        let parsed: BashInput = match serde_json::from_value(input) {
            Ok(p) => p,
            Err(e) => return self.failed(id, self.calls + 1, format!("invalid bash input: {e}")),
        };
        let forget = parsed.forget.clone();
        let note = parsed.note.clone();
        let has_command = !parsed.command.trim().is_empty();
        let has_job = parsed.job.is_some();
        let image = parsed
            .image
            .as_deref()
            .map(str::trim)
            .filter(|path| !path.is_empty())
            .map(str::to_string);
        let has_image = image.is_some();
        let prune_only = !has_command && !has_job && (!forget.is_empty() || note.is_some());
        if !has_command && !has_job && !prune_only && !has_image {
            return self.failed(id, self.calls + 1, "give either command or job".into());
        }
        if parsed.job == Some(0) {
            return self.failed(id, self.calls + 1, "job must be positive".into());
        }
        self.calls += 1;
        let n = self.calls;
        let pruning = !forget.is_empty() || note.is_some();

        if prune_only {
            self.detect_job_finishes(None);
            let report = self.forget(&forget, note.as_deref());
            let mut content = format!("#{n} {report}");
            self.prepend_job_notices(&mut content);
            self.emit(Event::Prune {
                n,
                report: report.clone(),
            });
            return Block::ToolResult {
                id: id.to_string(),
                n,
                content,
                is_error: false,
            };
        }

        if let Some(path) = &image {
            self.emit(Event::ToolImage {
                n,
                path: path.clone(),
            });
        }
        if !has_command && !has_job {
            self.detect_job_finishes(None);
            let path = image.clone().unwrap_or_default();
            let content = format!("displayed local image: {path}");
            self.emit(Event::ToolStart {
                n,
                command: String::new(),
                description: parsed.description.clone(),
                detach: false,
            });
            self.emit(Event::ToolDone(ToolResult {
                n,
                head: content.clone(),
                exit: Some(0),
                timed_out: false,
                cancelled: false,
                elapsed: Duration::ZERO,
                output: String::new(),
                full: None,
                error: None,
                forget: None,
                job: None,
            }));
            return Block::ToolResult {
                id: id.to_string(),
                n,
                content,
                is_error: false,
            };
        }

        let job_id = parsed.job;
        let (mut block, mut result) = if let Some(job_id) = job_id {
            // A wait for this very job is the report of its completion, not an
            // unexpected finish; other finishing jobs still get harness notes.
            self.detect_job_finishes(Some(job_id));
            let out = self.wait_job(id, n, job_id, parsed).await;
            self.detect_job_finishes(None);
            out
        } else {
            self.detect_job_finishes(None);
            let out = self.run_command(id, n, parsed).await;
            self.detect_job_finishes(None);
            out
        };
        if pruning && let Block::ToolResult { content, .. } = &mut block {
            let report = self.forget(&forget, note.as_deref());
            content.push_str(&format!("\n{report}"));
            if let Some(tool) = &mut result {
                tool.forget = Some(report);
            }
        }
        if let Some(job_id) = job_id {
            let prefix = format!("[harness] job {job_id} ");
            self.job_notices.retain(|note| !note.starts_with(&prefix));
        }
        if let Block::ToolResult { content, .. } = &mut block {
            self.prepend_job_notices(content);
        }
        let exclude = job_id.or_else(|| result.as_ref().and_then(|tool| tool.job));
        if let Some(blocks) = self.running_job_blocks(exclude)
            && let Block::ToolResult { content, .. } = &mut block
        {
            if !content.is_empty() {
                content.push('\n');
            }
            content.push_str(&blocks);
        }
        if let Some(job_id) = job_id
            && has_command
            && let Block::ToolResult { content, .. } = &mut block
        {
            content.insert_str(
                0,
                &format!("[command ignored: job={job_id} given; waited for job {job_id}]\n"),
            );
        }
        if let Some(tool) = result {
            self.emit(Event::ToolDone(tool));
        }
        block
    }

    /// A call that never ran: the model gets the reason, the feed a failed tool line.
    pub(super) fn failed(&mut self, id: &str, n: u32, message: String) -> Block {
        self.emit(Event::ToolDone(ToolResult {
            n,
            head: message.clone(),
            exit: None,
            timed_out: false,
            cancelled: false,
            elapsed: Duration::ZERO,
            output: String::new(),
            full: None,
            error: Some(message.clone()),
            forget: None,
            job: None,
        }));
        Block::ToolResult {
            id: id.to_string(),
            n,
            content: message,
            is_error: true,
        }
    }

    pub(super) async fn run_command(
        &mut self,
        id: &str,
        n: u32,
        parsed: BashInput,
    ) -> (Block, Option<ToolResult>) {
        if delayed_poll(&parsed.command) {
            let message = "Delayed polling rejected before execution. For a running job use \
                bash(job=N) with its listed ID. Otherwise check now or run one bounded \
                command that waits for the condition.";
            return (self.failed(id, n, message.into()), None);
        }
        if parsed.background {
            return self.run_background(id, n, parsed).await;
        }
        if parsed.detach.unwrap_or(false) {
            self.emit(Event::ToolStart {
                n,
                command: parsed.command.clone(),
                description: parsed.description.clone(),
                detach: true,
            });
            let job_id = self.next_job_id();
            let log = self.session.job_log(job_id);
            let command = parsed.command.clone();
            let cwd = self.cwd.clone();
            let started = Instant::now();
            let spawned =
                tokio::task::spawn_blocking(move || bash::spawn_detached(&command, &cwd, &log))
                    .await
                    .context("join error");
            let det = match spawned {
                Ok(Ok(d)) => d,
                Ok(Err(e)) => {
                    return (self.failed(id, n, format!("detach failed: {e:#}")), None);
                }
                Err(e) => {
                    return (self.failed(id, n, format!("detach failed: {e}")), None);
                }
            };
            self.emit(Event::Detached {
                n,
                job: job_id,
                pid: det.pid,
                log: det.log.clone(),
            });
            let content = format!(
                "#{n} detached job={job_id} pid={} log={}",
                det.pid,
                det.log.display()
            );
            let log = det.log.clone();
            self.jobs.push(Job {
                id: job_id,
                kind: JobKind::Legacy(det),
                log,
                started,
                offset: 0,
                finished: None,
                model_reported: true,
                ui_noticed: false,
                background: false,
                wake_on_output: false,
                watched: 0,
                batch: OutputBatch::new(0),
                watch: None,
            });
            return (
                Block::ToolResult {
                    id: id.to_string(),
                    n,
                    content,
                    is_error: false,
                },
                None,
            );
        }

        self.emit(Event::ToolStart {
            n,
            command: parsed.command.clone(),
            description: parsed.description.clone(),
            detach: false,
        });
        let check_interval = Duration::from_secs(self.cfg.check_interval);
        let command = parsed.command.clone();
        let cwd = self.cwd.clone();
        // One flag per agent: a new command starts un-cancelled and an
        // interrupt can only stop the command currently waited on.
        self.cancel.store(false, Ordering::SeqCst);
        let cancel = self.cancel.clone();
        let start_command = command.clone();
        let pty =
            match tokio::task::spawn_blocking(move || bash::PtyRun::start(&start_command, &cwd))
                .await
            {
                Ok(Ok(pty)) => pty,
                Ok(Err(e)) => {
                    return (self.failed(id, n, format!("failed to run: {e:#}")), None);
                }
                Err(e) => {
                    return (self.failed(id, n, format!("failed to run: {e}")), None);
                }
            };
        let mut buffer = watch::OutputBuffer::new(self.cfg.output_limit);
        let mut tracker = self.cfg.watch.then(|| {
            watch::Watch::new(
                Duration::from_secs(self.cfg.react),
                Duration::from_secs(self.cfg.stall),
                Duration::from_secs(self.cfg.watch_max),
                Instant::now(),
            )
        });
        let wait_started = Instant::now();
        let mut from = 0usize;
        let mut job: Option<u32> = None;
        let mut first = true;
        loop {
            let now = Instant::now();
            let until = if self.cfg.watch {
                let mut until = now + Duration::from_secs(1);
                if let Some(tracker) = &tracker {
                    until = until.min(tracker.deadline());
                }
                if job.is_none() {
                    until = until.min(pty.started + check_interval);
                }
                until
            } else if first {
                pty.started + check_interval
            } else {
                now + check_interval
            };
            let live = Arc::clone(&self.sink);
            let wait_pty = pty.clone();
            let wait_cancel = Arc::clone(&cancel);
            let wait_steer = Arc::clone(&self.steer);
            let wait_inbox = self.inbox.clone();
            let outcome = match tokio::task::spawn_blocking(move || {
                let cancelled = || wait_cancel.load(Ordering::SeqCst);
                let released = || wait_steer.requested() || wait_inbox.overdue(wait_started);
                let on_output = |text: &str| {
                    if let Ok(mut sink) = live.lock() {
                        sink.emit(Event::ToolOutput {
                            n,
                            output: text.to_string(),
                        });
                    }
                };
                wait_pty.wait_releasable(from, until, &cancelled, &released, true, &on_output)
            })
            .await
            {
                Ok(o) => o,
                Err(e) => {
                    pty.kill();
                    return (self.failed(id, n, format!("failed to run: {e}")), None);
                }
            };
            let now = Instant::now();
            buffer.push(&outcome.output);
            if let Some(tracker) = &mut tracker {
                tracker.feed(&outcome.output, now);
            }
            from = outcome.end_offset;
            first = false;
            self.poll_at(now, job);

            if buffer.lost()
                && job.is_none()
                && let Err(e) = self.ensure_job(&pty, &mut job)
            {
                pty.kill();
                return (
                    self.failed(id, n, format!("failed to start the job log: {e:#}")),
                    None,
                );
            }

            if !outcome.running {
                if let Some(job_id) = job
                    && let Some(j) = self.jobs.iter_mut().find(|job| job.id == job_id)
                {
                    j.offset = from;
                    j.finished = Some(JobFinish {
                        exit: outcome.exit_code,
                        elapsed: outcome.elapsed,
                    });
                    j.model_reported = true;
                    j.ui_noticed = true;
                }
                let tail = if outcome.cancelled {
                    "[killed by the user]".to_string()
                } else {
                    let code = outcome
                        .exit_code
                        .map(|code| code.to_string())
                        .unwrap_or_else(|| "?".to_string());
                    format!("[exit {code}, {:.1}s]", outcome.elapsed.as_secs_f64())
                };
                let full_path = self.job_log_path(job, buffer.lost());
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail,
                        exit: outcome.exit_code,
                        cancelled: outcome.cancelled,
                        elapsed: outcome.elapsed,
                        job: None,
                        full_path,
                    },
                );
            }

            if outcome.cancelled {
                if let Some(job_id) = job
                    && let Some(j) = self.jobs.iter_mut().find(|job| job.id == job_id)
                {
                    j.offset = from;
                    j.finished = Some(JobFinish {
                        exit: outcome.exit_code,
                        elapsed: outcome.elapsed,
                    });
                    j.model_reported = true;
                    j.ui_noticed = true;
                }
                let full_path = self.job_log_path(job, buffer.lost());
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail: "[killed by the user]".to_string(),
                        exit: outcome.exit_code,
                        cancelled: true,
                        elapsed: outcome.elapsed,
                        job: None,
                        full_path,
                    },
                );
            }

            if let Some(reason) = self.release_reason(wait_started) {
                let job_id = match self.ensure_job(&pty, &mut job) {
                    Ok(job_id) => job_id,
                    Err(e) => {
                        pty.kill();
                        return (
                            self.failed(id, n, format!("failed to start the job log: {e:#}")),
                            None,
                        );
                    }
                };
                if let Some(j) = self.jobs.iter_mut().find(|job| job.id == job_id) {
                    j.offset = from;
                }
                let full_path = self.job_log_path(job, buffer.lost());
                let tail = format!(
                    "{}\n[{reason}; the command keeps running]",
                    running_line(job_id, pty.pid, outcome.elapsed)
                );
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail,
                        exit: None,
                        cancelled: false,
                        elapsed: outcome.elapsed,
                        job: Some(job_id),
                        full_path,
                    },
                );
            }

            if !self.cfg.watch {
                let job_id = match self.ensure_job(&pty, &mut job) {
                    Ok(job_id) => job_id,
                    Err(e) => {
                        pty.kill();
                        return (
                            self.failed(id, n, format!("failed to start the job log: {e:#}")),
                            None,
                        );
                    }
                };
                if let Some(j) = self.jobs.iter_mut().find(|job| job.id == job_id) {
                    j.offset = from;
                }
                let full_path = self.job_log_path(job, buffer.lost());
                let tail = running_line(job_id, pty.pid, outcome.elapsed);
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail,
                        exit: None,
                        cancelled: false,
                        elapsed: outcome.elapsed,
                        job: Some(job_id),
                        full_path,
                    },
                );
            }

            if job.is_none()
                && now >= pty.started + check_interval
                && let Err(e) = self.ensure_job(&pty, &mut job)
            {
                pty.kill();
                return (
                    self.failed(id, n, format!("failed to start the job log: {e:#}")),
                    None,
                );
            }

            if let Some(tracker) = &tracker {
                let now = Instant::now();
                self.emit(Event::Watch {
                    n,
                    quiet: tracker.quiet(now),
                    armed: tracker.armed(now),
                });
            }
            let wake = tracker.as_ref().and_then(|tracker| tracker.check(now));
            if let Some(reason) = wake {
                let job_id = match self.ensure_job(&pty, &mut job) {
                    Ok(job_id) => job_id,
                    Err(e) => {
                        pty.kill();
                        return (
                            self.failed(id, n, format!("failed to start the job log: {e:#}")),
                            None,
                        );
                    }
                };
                if let Some(j) = self.jobs.iter_mut().find(|job| job.id == job_id) {
                    j.offset = from;
                }
                let full_path = self.job_log_path(job, buffer.lost());
                let tail = format!(
                    "{}\n[watch: {}]",
                    running_line(job_id, pty.pid, outcome.elapsed),
                    reason.reason()
                );
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail,
                        exit: None,
                        cancelled: false,
                        elapsed: outcome.elapsed,
                        job: Some(job_id),
                        full_path,
                    },
                );
            }
        }
    }

    pub(super) async fn run_background(
        &mut self,
        id: &str,
        n: u32,
        parsed: BashInput,
    ) -> (Block, Option<ToolResult>) {
        self.emit(Event::ToolStart {
            n,
            command: parsed.command.clone(),
            description: parsed.description.clone(),
            detach: false,
        });
        let command = parsed.command.clone();
        let cwd = self.cwd.clone();
        let pty =
            match tokio::task::spawn_blocking(move || bash::PtyRun::start(&command, &cwd)).await {
                Ok(Ok(pty)) => pty,
                Ok(Err(e)) => return (self.failed(id, n, format!("failed to run: {e:#}")), None),
                Err(e) => return (self.failed(id, n, format!("failed to run: {e}")), None),
            };
        let job_id = self.next_job_id();
        let log = self.session.job_log(job_id);
        if let Err(e) = pty.enable_log(&log) {
            pty.kill();
            return (
                self.failed(id, n, format!("failed to start the job log: {e:#}")),
                None,
            );
        }
        let watch = self.cfg.watch.then(|| {
            watch::Watch::new(
                Duration::from_secs(self.cfg.react),
                Duration::from_secs(self.cfg.stall),
                Duration::from_secs(self.cfg.watch_max),
                Instant::now(),
            )
        });
        self.jobs.push(Job {
            id: job_id,
            kind: JobKind::Pty(pty.clone()),
            log: log.clone(),
            started: pty.started,
            offset: 0,
            finished: None,
            model_reported: false,
            ui_noticed: false,
            background: true,
            wake_on_output: parsed.wake_on_output,
            watched: 0,
            batch: OutputBatch::new(0),
            watch,
        });
        let content = format!(
            "[started job {job_id} pgid {}; log {}]",
            pty.pid,
            log.display()
        );
        let tool = ToolResult {
            n,
            head: content.clone(),
            exit: None,
            timed_out: false,
            cancelled: false,
            elapsed: Duration::ZERO,
            output: String::new(),
            full: None,
            error: None,
            forget: None,
            job: Some(job_id),
        };
        (
            Block::ToolResult {
                id: id.to_string(),
                n,
                content,
                is_error: false,
            },
            Some(tool),
        )
    }

    pub(super) fn ensure_job(&mut self, pty: &bash::PtyRun, job: &mut Option<u32>) -> Result<u32> {
        if let Some(id) = *job {
            return Ok(id);
        }
        let job_id = self.next_job_id();
        let log = self.session.job_log(job_id);
        pty.enable_log(&log)?;
        self.jobs.push(Job {
            id: job_id,
            kind: JobKind::Pty(pty.clone()),
            log,
            started: pty.started,
            offset: 0,
            finished: None,
            model_reported: false,
            ui_noticed: false,
            background: false,
            wake_on_output: false,
            watched: 0,
            batch: OutputBatch::new(0),
            watch: None,
        });
        *job = Some(job_id);
        Ok(job_id)
    }

    pub(super) fn job_log_path(&self, job: Option<u32>, lost: bool) -> Option<PathBuf> {
        if !lost {
            return None;
        }
        let id = job?;
        self.jobs
            .iter()
            .find(|job| job.id == id)
            .map(|job| job.log.clone())
    }

    pub(super) async fn wait_job(
        &mut self,
        id: &str,
        n: u32,
        job_id: u32,
        parsed: BashInput,
    ) -> (Block, Option<ToolResult>) {
        let Some(index) = self.jobs.iter().position(|job| job.id == job_id) else {
            return (self.failed(id, n, format!("job {job_id} not found")), None);
        };
        let (pty, original_from) = match &self.jobs[index].kind {
            JobKind::Pty(pty) => (pty.clone(), self.jobs[index].offset),
            JobKind::Legacy(_) => {
                return (
                    self.failed(
                        id,
                        n,
                        format!("job {job_id} is a detached job and cannot be waited on"),
                    ),
                    None,
                );
            }
        };
        let check_interval = Duration::from_secs(self.cfg.check_interval);
        self.cancel.store(false, Ordering::SeqCst);
        self.emit(Event::ToolStart {
            n,
            command: format!("wait job {job_id}"),
            description: parsed.description.clone(),
            detach: false,
        });
        let cancel = self.cancel.clone();
        let mut buffer = watch::OutputBuffer::new(self.cfg.output_limit);
        let mut tracker = self.cfg.watch.then(|| {
            watch::Watch::new(
                Duration::from_secs(self.cfg.react),
                Duration::from_secs(self.cfg.stall),
                Duration::from_secs(self.cfg.watch_max),
                Instant::now(),
            )
        });
        let wait_started = Instant::now();
        let mut from = original_from;
        loop {
            let now = Instant::now();
            let until = if self.cfg.watch {
                let mut until = now + Duration::from_secs(1);
                if let Some(tracker) = &tracker {
                    until = until.min(tracker.deadline());
                }
                until
            } else {
                now + check_interval
            };
            let live = Arc::clone(&self.sink);
            let wait_pty = pty.clone();
            let wait_cancel = Arc::clone(&cancel);
            let wait_steer = Arc::clone(&self.steer);
            let wait_inbox = self.inbox.clone();
            let outcome = match tokio::task::spawn_blocking(move || {
                let cancelled = || wait_cancel.load(Ordering::SeqCst);
                let released = || wait_steer.requested() || wait_inbox.overdue(wait_started);
                let on_output = |text: &str| {
                    if let Ok(mut sink) = live.lock() {
                        sink.emit(Event::ToolOutput {
                            n,
                            output: text.to_string(),
                        });
                    }
                };
                wait_pty.wait_releasable(from, until, &cancelled, &released, true, &on_output)
            })
            .await
            {
                Ok(o) => o,
                Err(e) => {
                    return (
                        self.failed(id, n, format!("failed to wait for job: {e}")),
                        None,
                    );
                }
            };
            let now = Instant::now();
            buffer.push(&outcome.output);
            if let Some(tracker) = &mut tracker {
                tracker.feed(&outcome.output, now);
            }
            let end = outcome.end_offset;
            let log = self.jobs[index].log.clone();
            self.poll_at(now, Some(job_id));

            if !outcome.running {
                let mut finish_notice = None;
                {
                    let job = &mut self.jobs[index];
                    job.offset = end;
                    job.watched = end;
                    job.batch = OutputBatch::new(end);
                    let finish = JobFinish {
                        exit: outcome.exit_code,
                        elapsed: outcome.elapsed,
                    };
                    job.finished = Some(finish);
                    job.model_reported = true;
                    if !job.ui_noticed {
                        job.ui_noticed = true;
                        finish_notice = Some(job_notice(job_id, &finish));
                    }
                }
                if let Some(text) = finish_notice {
                    self.emit(Event::Notice(text));
                }
                let tail = if outcome.cancelled {
                    "[killed by the user]".to_string()
                } else {
                    let code = outcome
                        .exit_code
                        .map(|code| code.to_string())
                        .unwrap_or_else(|| "?".to_string());
                    format!("[exit {code}, {:.1}s]", outcome.elapsed.as_secs_f64())
                };
                let full_path = buffer.lost().then_some(log);
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail,
                        exit: outcome.exit_code,
                        cancelled: outcome.cancelled,
                        elapsed: outcome.elapsed,
                        job: None,
                        full_path,
                    },
                );
            }

            if outcome.cancelled {
                {
                    let job = &mut self.jobs[index];
                    job.offset = end;
                    job.watched = end;
                    job.batch = OutputBatch::new(end);
                    job.finished = Some(JobFinish {
                        exit: outcome.exit_code,
                        elapsed: outcome.elapsed,
                    });
                    job.model_reported = true;
                    job.ui_noticed = true;
                }
                let full_path = buffer.lost().then_some(log);
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail: "[killed by the user]".to_string(),
                        exit: outcome.exit_code,
                        cancelled: true,
                        elapsed: outcome.elapsed,
                        job: None,
                        full_path,
                    },
                );
            }

            if let Some(reason) = self.release_reason(wait_started) {
                self.reset_job_monitor(job_id, end, Instant::now());
                let full_path = buffer.lost().then_some(log);
                let tail = format!(
                    "{}\n[{reason}; the job keeps running]",
                    running_line(job_id, pty.pid, outcome.elapsed)
                );
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail,
                        exit: None,
                        cancelled: false,
                        elapsed: outcome.elapsed,
                        job: Some(job_id),
                        full_path,
                    },
                );
            }

            if !self.cfg.watch {
                self.reset_job_monitor(job_id, end, Instant::now());
                let full_path = buffer.lost().then_some(log);
                let tail = running_line(job_id, pty.pid, outcome.elapsed);
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail,
                        exit: None,
                        cancelled: false,
                        elapsed: outcome.elapsed,
                        job: Some(job_id),
                        full_path,
                    },
                );
            }

            if let Some(tracker) = &tracker {
                let now = Instant::now();
                self.emit(Event::Watch {
                    n,
                    quiet: tracker.quiet(now),
                    armed: tracker.armed(now),
                });
            }
            let wake = tracker.as_ref().and_then(|tracker| tracker.check(now));
            if let Some(reason) = wake {
                self.reset_job_monitor(job_id, end, Instant::now());
                let full_path = buffer.lost().then_some(log);
                let tail = format!(
                    "{}\n[watch: {}]",
                    running_line(job_id, pty.pid, outcome.elapsed),
                    reason.reason()
                );
                return self.tool_result_from_output(
                    id,
                    n,
                    ToolOutput {
                        text: buffer.text(),
                        tail,
                        exit: None,
                        cancelled: false,
                        elapsed: outcome.elapsed,
                        job: Some(job_id),
                        full_path,
                    },
                );
            }
            from = end;
        }
    }

    pub(super) fn tool_result_from_output(
        &mut self,
        id: &str,
        n: u32,
        output: ToolOutput,
    ) -> (Block, Option<ToolResult>) {
        let ToolOutput {
            text: full_text,
            tail,
            exit,
            cancelled,
            elapsed,
            job,
            full_path,
        } = output;
        let limit = self.cfg.output_limit;
        let output_path = self.session.output_path(n);
        // A bounded accumulator points at the job log, which already holds the
        // complete output; a short-lived command still writes its full output.
        let reported_path = full_path.clone().unwrap_or_else(|| output_path.clone());
        let (shown, dropped) = text::truncate_middle(
            &full_text,
            limit,
            Some(&reported_path.display().to_string()),
        );
        let truncated = dropped > 0;
        let mut full = None;
        if truncated {
            if full_path.is_none()
                && let Err(e) = session::write_full(&output_path, &full_text)
            {
                self.emit(Event::Notice(format!("warning: {e:#}")));
            }
            full = Some(reported_path);
        }
        let mut content = String::new();
        if !shown.trim().is_empty() {
            content.push_str(shown.trim_end_matches('\n'));
            content.push('\n');
        }
        content.push_str(&tail);
        let display_output = if truncated {
            text::without_truncation_marker(&shown)
        } else {
            shown
        };
        let tool = ToolResult {
            n,
            head: tail,
            exit,
            timed_out: false,
            cancelled,
            elapsed,
            output: display_output,
            full,
            error: None,
            forget: None,
            job,
        };
        (
            Block::ToolResult {
                id: id.to_string(),
                n,
                content,
                is_error: false,
            },
            Some(tool),
        )
    }

    pub(super) fn next_job_id(&self) -> u32 {
        self.jobs.iter().map(|job| job.id).max().unwrap_or(0) + 1
    }

    /// Polls every job, emits one Notice per completion and queues one
    /// `[harness] job ...` note per completion the model did not wait for.
    pub(super) fn detect_job_finishes(&mut self, exclude_model: Option<u32>) {
        self.poll_at(Instant::now(), exclude_model);
    }

    pub(super) fn poll_at(&mut self, now: Instant, exclude_job: Option<u32>) {
        let react = Duration::from_secs(self.cfg.react);
        let stall = Duration::from_secs(self.cfg.stall);
        let watch_max = Duration::from_secs(self.cfg.watch_max);
        let mut notices = Vec::new();
        let mut model_notes = Vec::new();
        for job in &mut self.jobs {
            if let Some(finish) = job.poll_finish() {
                let legacy = matches!(job.kind, JobKind::Legacy(_));
                if !job.ui_noticed {
                    job.ui_noticed = true;
                    notices.push(if legacy {
                        format!(
                            "job {} finished with exit {}",
                            job.id,
                            finish.exit.unwrap_or(0)
                        )
                    } else {
                        job_notice(job.id, &finish)
                    });
                }
                if !job.model_reported && Some(job.id) != exclude_job {
                    job.model_reported = true;
                    if !legacy {
                        model_notes.push(harness_job_note(job.id, &finish, &job.log));
                    }
                }
                continue;
            }
            if !job.background || Some(job.id) == exclude_job {
                continue;
            }
            let JobKind::Pty(pty) = &job.kind else {
                continue;
            };
            let pty = pty.clone();
            background_events(job, &pty, now, react, stall, watch_max, &mut model_notes);
        }
        for text in notices {
            self.emit(Event::Notice(text));
        }
        self.job_notices.extend(model_notes);
    }

    /// Resets a background job's output watcher after a wait returned control:
    /// the output up to `end` was already handed to the model.
    pub(super) fn reset_job_monitor(&mut self, job_id: u32, end: usize, now: Instant) {
        let watch = self.cfg.watch;
        let react = Duration::from_secs(self.cfg.react);
        let stall = Duration::from_secs(self.cfg.stall);
        let watch_max = Duration::from_secs(self.cfg.watch_max);
        if let Some(job) = self.jobs.iter_mut().find(|job| job.id == job_id) {
            job.offset = end;
            job.watched = end;
            job.batch = OutputBatch::new(end);
            if job.background {
                job.watch = watch.then(|| watch::Watch::new(react, stall, watch_max, now));
            }
        }
    }

    pub(super) fn prepend_job_notices(&mut self, content: &mut String) {
        if self.job_notices.is_empty() {
            return;
        }
        let notes = std::mem::take(&mut self.job_notices).join("\n");
        if content.is_empty() {
            *content = notes;
        } else {
            *content = format!("{notes}\n{content}");
        }
    }

    /// Status blocks for every still-running background job, with the last
    /// three lines of its log. Exclude the job already reported by this call.
    pub(super) fn running_job_blocks(&mut self, exclude: Option<u32>) -> Option<String> {
        let mut blocks = Vec::new();
        for job in &mut self.jobs {
            if Some(job.id) == exclude {
                continue;
            }
            if job.poll_finish().is_some() {
                continue;
            }
            let JobKind::Pty(pty) = &job.kind else {
                continue;
            };
            let mut block = job_block_header(job.id, job.started.elapsed());
            block.push_str(&format!(" pgid {}", pty.pid));
            if let Ok(meta) = job.log.metadata()
                && meta.len() > 0
                && let Ok(modified) = meta.modified()
                && let Ok(age) = modified.elapsed()
            {
                block.push_str(&format!(", last output {} ago", format_elapsed(age)));
            }
            block.push_str(&format!(
                "; wait with bash(job={}) or continue other work",
                job.id
            ));
            let tail = job_log_tail(&job.log, 3);
            if !tail.is_empty() {
                block.push('\n');
                block.push_str(&tail);
            }
            blocks.push(block);
        }
        (!blocks.is_empty()).then(|| blocks.join("\n"))
    }

    /// Kills every still-running background job of this session and returns
    /// how many were killed. Legacy detached jobs are left alone as before.
    pub(super) fn kill_old_jobs(&mut self, label: &str) -> usize {
        let mut killed = 0;
        for job in &mut self.jobs {
            if job.poll_finish().is_some() {
                continue;
            }
            if matches!(job.kind, JobKind::Pty(_)) {
                job.kill();
                killed += 1;
            }
        }
        if killed > 0 {
            self.emit(Event::Notice(format!(
                "killed {killed} background job{} of the {label}",
                if killed == 1 { "" } else { "s" }
            )));
        }
        self.jobs.clear();
        self.job_notices.clear();
        killed
    }

    /// Called when rh exits: kill background jobs and show how many were killed.
    pub fn shutdown_jobs(&mut self) -> usize {
        let mut killed = 0;
        for job in &mut self.jobs {
            if job.poll_finish().is_some() {
                continue;
            }
            if matches!(job.kind, JobKind::Pty(_)) {
                job.kill();
                killed += 1;
            }
        }
        if killed > 0 {
            self.emit(Event::Notice(format!(
                "killed {killed} background job{}",
                if killed == 1 { "" } else { "s" }
            )));
        }
        self.jobs.clear();
        self.job_notices.clear();
        killed
    }

    /// Replaces the contents of the given results and drops every thinking block
    /// (editing history invalidates preserved thinking).
    pub(super) fn forget(&mut self, ids: &[u32], note: Option<&str>) -> String {
        let mut replaced = Vec::new();
        let mut first = true;
        for msg in &mut self.history {
            for b in &mut msg.blocks {
                if let Block::ToolResult { n, content, .. } = b
                    && ids.contains(n)
                    && !replaced.contains(n)
                {
                    *content = match note {
                        Some(note) if first => note.to_string(),
                        _ => format!("[#{n} forgotten]"),
                    };
                    replaced.push(*n);
                    first = false;
                }
            }
        }
        // Only a real edit to history invalidates preserved thinking.
        if !replaced.is_empty() {
            self.drop_thinking();
        }
        let missing: Vec<u32> = ids
            .iter()
            .filter(|n| !replaced.contains(n))
            .copied()
            .collect();
        let mut report = if replaced.is_empty() {
            // A note without ids has no result to land in; keep it as this call's result.
            match note {
                Some(note) if ids.is_empty() => format!("note: {note}"),
                _ => "nothing forgotten".to_string(),
            }
        } else {
            let list: Vec<String> = replaced.iter().map(|n| format!("#{n}")).collect();
            format!("forgot {}", list.join(", "))
        };
        if !missing.is_empty() {
            let list: Vec<String> = missing.iter().map(|n| format!("#{n}")).collect();
            report.push_str(&format!(" (unknown: {})", list.join(", ")));
        }
        report
    }

    /// Tells the user which legacy detached jobs are still alive. They are not
    /// killed; regular background jobs are reported by their completion Notice.
    pub fn report_jobs(&mut self) {
        let mut notices = Vec::new();
        for job in &mut self.jobs {
            if job.finished.is_none()
                && let Some(finish) = job.poll_finish()
            {
                job.finished = Some(finish);
            }
            if job.finished.is_some() {
                continue;
            }
            if let JobKind::Legacy(det) = &job.kind {
                notices.push(format!(
                    "job {} is still running: pid {} log {}",
                    job.id,
                    det.pid,
                    det.log.display()
                ));
            }
        }
        for text in notices {
            self.emit(Event::Notice(text));
        }
        self.detect_job_finishes(None);
    }

    /// Polls background jobs without printing legacy "still running" lines.
    pub fn poll_jobs(&mut self) {
        self.detect_job_finishes(None);
    }

    #[cfg(test)]
    pub(crate) fn queue_test_notice(&mut self, note: &str) {
        self.job_notices.push(note.to_string());
    }

    #[cfg(test)]
    pub(crate) fn queue_test_events(&mut self, count: u32) {
        if count > 0 {
            self.job_notices
                .push("[harness] test background event".into());
            self.test_events_after_turn = count - 1;
        }
    }

    #[cfg(test)]
    pub(crate) fn test_history_has_text(&self, text: &str) -> bool {
        self.history.iter().any(|msg| {
            msg.blocks
                .iter()
                .any(|block| matches!(block, Block::Text(t) if t == text))
        })
    }

    /// Whether a background job event is waiting for the model.
    pub fn has_pending_events(&self) -> bool {
        !self.job_notices.is_empty()
    }

    /// Whether any PTY background job is still alive.
    pub fn has_running_jobs(&self) -> bool {
        self.jobs.iter().any(|job| match &job.kind {
            JobKind::Pty(pty) => pty.finish_info().is_none(),
            JobKind::Legacy(_) => false,
        })
    }

    /// How many PTY background jobs are still alive.
    pub fn running_job_count(&self) -> usize {
        self.jobs
            .iter()
            .filter(|job| match &job.kind {
                JobKind::Pty(pty) => pty.finish_info().is_none(),
                JobKind::Legacy(_) => false,
            })
            .count()
    }

    /// How long headless waits for background events without any.
    pub fn background_timeout(&self) -> Duration {
        Duration::from_secs(self.cfg.watch_max)
    }

    /// Takes the waiting harness events as the next turn; `user` joins them.
    pub fn take_harness_turn(&mut self, user: Option<UserMessage>) -> Option<HarnessTurn> {
        if self.job_notices.is_empty() {
            return None;
        }
        let notes = std::mem::take(&mut self.job_notices).join("\n");
        let notes = if notes.starts_with("[harness]") {
            notes
        } else {
            format!("[harness] {notes}")
        };
        let user = user.filter(|user| {
            !user.label.trim().is_empty()
                || user
                    .blocks
                    .iter()
                    .any(|block| matches!(block, Block::Image { .. }))
        });
        Some(HarnessTurn { notes, user })
    }

    /// Waits for a background event (polling `timeout` at most). Returns false
    /// when there are no events and either no jobs remain or the time is up.
    pub async fn wait_for_job_event(&mut self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            self.poll_jobs();
            if self.has_pending_events() {
                return true;
            }
            if !self.has_running_jobs() {
                return false;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            tokio::time::sleep((deadline - now).min(Duration::from_millis(100))).await;
        }
    }
}
