use super::*;
use crate::compaction;
use crate::telemetry;

#[tokio::test]
async fn compaction_replaces_old_history_and_archives_it() {
    let (mut a, root) = temp_agent("compact-ok");
    a.cfg.autocompact = Some(1);
    a.history = compaction_history();
    let original = a.history.clone();
    a.provider = Box::new(StubProvider::text("short summary"));

    assert!(a.compact_context(false).await.unwrap());
    assert_eq!(a.history.len(), 3);
    assert!(compaction::is_summary_message(&compaction::text(
        &a.history[0]
    )));
    assert!(compaction::text(&a.history[0]).contains("short summary"));
    assert_eq!(compaction::text(&a.history[1]), "b".repeat(80_000));
    assert_eq!(a.total.input, 10);
    assert_eq!(a.total.output, 20);
    let telemetry = telemetry::load(&a.session.dir);
    assert!(
        telemetry
            .iter()
            .any(|step| step.kind == "compaction" && step.ok),
        "{telemetry:?}"
    );

    let archive = a.session.dir.join("compaction-0001.json");
    assert!(archive.is_file());
    let archived: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&archive).unwrap()).unwrap();
    assert_eq!(archived["items"].as_array().unwrap().len(), original.len());
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn compaction_keeps_history_when_summary_does_not_reduce_it() {
    let (mut a, root) = temp_agent("compact-too-big");
    a.cfg.autocompact = Some(1);
    a.history = compaction_history();
    let original_len = a.history.len();
    a.provider = Box::new(StubProvider::text(&"s".repeat(300_000)));

    assert!(!a.compact_context(false).await.unwrap());
    assert_eq!(a.history.len(), original_len);
    assert!(!compaction::is_summary_message(&compaction::text(
        &a.history[0]
    )));
    assert!(!a.session.dir.join("compaction-0001.json").exists());
    assert_eq!(a.total.output, 20);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn compaction_rejects_summaries_with_tool_calls() {
    let (mut a, root) = temp_agent("compact-tools");
    a.cfg.autocompact = Some(1);
    a.history = compaction_history();
    a.provider = Box::new(StubProvider {
        blocks: vec![
            Block::Text("summary".into()),
            Block::ToolUse {
                id: "c1".into(),
                name: "bash".into(),
                input: serde_json::json!({"command": "ls"}),
            },
        ],
        stop_reason: Some("tool_use".into()),
        usage: Usage::default(),
    });

    assert!(!a.compact_context(false).await.unwrap());
    assert_eq!(a.history.len(), 4);
    assert!(!compaction::is_summary_message(&compaction::text(
        &a.history[0]
    )));
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn compaction_discards_summary_when_transcript_changed_while_summarizing() {
    let (mut a, root) = temp_agent("compact-edit");
    a.history = compaction_history();
    a.persist();
    a.cfg.autocompact = Some(1);
    let transcript = a.session.transcript_path();
    let (provider, _calls) = ScriptedProvider::with_hook(
        vec![
            text_reply("summary one"),
            text_reply("summary two"),
            text_reply("summary three"),
        ],
        Some(Box::new(move |_| {
            write_items(&transcript, &[Msg::user_text("user edit wins")]);
        })),
    );
    a.provider = Box::new(provider);

    assert!(!a.compact_context(false).await.unwrap());
    assert_eq!(a.history.len(), 1);
    assert_eq!(compaction::text(&a.history[0]), "user edit wins");
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn compact_on_task_is_below_or_equal_at_75_percent_and_runs_above() {
    for (name, context, expected) in [("on-task-below", 70_000, 1), ("on-task-exact", 75_000, 1)] {
        let (mut a, root) = temp_agent(name);
        set_on_task_context(&mut a, context, 100_000);
        let (provider, calls) = ScriptedProvider::new(vec![text_reply("done")]);
        a.provider = Box::new(provider);
        assert_eq!(a.run("BOUNDARY_TASK".into()).await.unwrap(), "done");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), expected, "{name}");
        assert!(!all_text(&calls[0]).contains("<next-task>"), "{name}");
        drop(calls);
        let _ = std::fs::remove_dir_all(root);
    }

    let (mut a, root) = temp_agent("on-task-above");
    set_on_task_context(&mut a, 75_001, 100_000);
    let (provider, calls) =
        ScriptedProvider::new(vec![text_reply("short summary"), text_reply("done")]);
    a.provider = Box::new(provider);
    assert_eq!(a.run("NEW_TASK_MARKER".into()).await.unwrap(), "done");
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 2, "one summary request, then the main one");
    let summary = all_text(&calls[0]);
    assert!(
        summary.contains("<next-task>\nNEW_TASK_MARKER\n</next-task>"),
        "{summary}"
    );
    assert!(summary.contains("OLD_MARKER"), "old history is summarized");
    let main = all_text(&calls[1]);
    assert!(main.contains("short summary"), "{main}");
    assert!(main.contains("TAIL_MARKER"), "{main}");
    assert!(main.contains("<user-message>\nOLD_MARKER"), "{main}");
    assert!(
        !main.contains(&"a".repeat(20_000)),
        "a long old message keeps only its start and end"
    );
    assert_eq!(main.matches("NEW_TASK_MARKER").count(), 1, "{main}");
    assert_eq!(
        compaction::text(calls[1].last().unwrap()),
        "NEW_TASK_MARKER"
    );
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn compact_on_task_needs_user_finished_work_and_autocompact() {
    // Harness wake without a user message does not compact.
    let (mut a, root) = temp_agent("on-task-harness-no-user");
    set_on_task_context(&mut a, 80_000, 100_000);
    let (provider, calls) = ScriptedProvider::new(vec![text_reply("done")]);
    a.provider = Box::new(provider);
    let turn = HarnessTurn {
        notes: "[harness] job 1 exit 0".into(),
        user: None,
    };
    assert_eq!(a.run_harness(turn).await.unwrap(), "done");
    {
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(!all_text(&calls[0]).contains("<next-task>"));
    }
    let _ = std::fs::remove_dir_all(root);

    // Harness wake carrying a user message does compact.
    let (mut a, root) = temp_agent("on-task-harness-user");
    set_on_task_context(&mut a, 80_000, 100_000);
    let (provider, calls) =
        ScriptedProvider::new(vec![text_reply("short summary"), text_reply("done")]);
    a.provider = Box::new(provider);
    let turn = HarnessTurn {
        notes: "[harness] job 1 exit 0".into(),
        user: Some(UserMessage::text("HARNESS_USER_TASK")),
    };
    assert_eq!(a.run_harness(turn).await.unwrap(), "done");
    {
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        let summary = all_text(&calls[0]);
        let start = summary.find("<next-task>\n").unwrap() + "<next-task>\n".len();
        let end = summary[start..].find("\n</next-task>").unwrap() + start;
        assert_eq!(&summary[start..end], "HARNESS_USER_TASK");
        assert_eq!(all_text(&calls[1]).matches("HARNESS_USER_TASK").count(), 1);
    }
    let _ = std::fs::remove_dir_all(root);

    // An interrupted previous turn does not count as finished work.
    let (mut a, root) = temp_agent("on-task-interrupted");
    set_on_task_context(&mut a, 80_000, 100_000);
    a.history.push(Msg {
        role: Role::Assistant,
        blocks: vec![Block::ToolUse {
            id: "tu_1".into(),
            name: "bash".into(),
            input: serde_json::json!({"command": "sleep 100"}),
        }],
    });
    a.measured_at = a.history.len();
    a.interrupt_turn();
    let (provider, calls) = ScriptedProvider::new(vec![text_reply("done")]);
    a.provider = Box::new(provider);
    assert_eq!(a.run("AFTER_INTERRUPT".into()).await.unwrap(), "done");
    {
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(!all_text(&calls[0]).contains("<next-task>"));
    }
    let _ = std::fs::remove_dir_all(root);

    // Empty history does not compact.
    let (mut a, root) = temp_agent("on-task-empty");
    a.last_context = 80_000;
    a.measured_at = 0;
    a.cfg.autocompact = Some(100_000);
    a.cfg.context_window = 1_000_000;
    let (provider, calls) = ScriptedProvider::new(vec![text_reply("done")]);
    a.provider = Box::new(provider);
    assert_eq!(a.run("EMPTY_HISTORY_TASK".into()).await.unwrap(), "done");
    {
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(!all_text(&calls[0]).contains("<next-task>"));
    }
    let _ = std::fs::remove_dir_all(root);

    // autocompact = off disables the on-task rule too.
    let (mut a, root) = temp_agent("on-task-autocompact-off");
    set_on_task_context(&mut a, 150_000, 100_000);
    a.cfg.autocompact = None;
    a.cfg.context_window = 1_000_000;
    let (provider, calls) = ScriptedProvider::new(vec![text_reply("done")]);
    a.provider = Box::new(provider);
    assert_eq!(a.run("OFF_TASK".into()).await.unwrap(), "done");
    {
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(!all_text(&calls[0]).contains("<next-task>"));
    }
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn compact_on_task_puts_the_task_in_the_history_and_split_parts() {
    let (mut a, root) = temp_agent("on-task-split");
    a.history = vec![
        Msg::user_text(format!("OLD_TASK_MARKER {}", "o".repeat(1000))),
        Msg {
            role: Role::Assistant,
            blocks: vec![Block::Text("old answer".into())],
        },
        Msg::user_text(format!("CURRENT_TASK_MARKER {}", "c".repeat(1000))),
        Msg {
            role: Role::Assistant,
            blocks: vec![Block::ToolUse {
                id: "tu_1".into(),
                name: "bash".into(),
                input: serde_json::json!({"command": "ls"}),
            }],
        },
        Msg {
            role: Role::User,
            blocks: vec![Block::ToolResult {
                id: "tu_1".into(),
                n: 1,
                content: "result ".repeat(200),
                is_error: false,
            }],
        },
        Msg {
            role: Role::Assistant,
            blocks: vec![Block::Text(format!(
                "CURRENT_ANSWER {}",
                "x".repeat(120_000)
            ))],
        },
    ];
    a.last_context = 80_000;
    a.measured_at = a.history.len();
    a.cfg.autocompact = Some(100_000);
    a.cfg.context_window = 1_000_000;
    let (provider, calls) = ScriptedProvider::new(vec![
        text_reply("history summary"),
        text_reply("prefix summary"),
        text_reply("done"),
    ]);
    a.provider = Box::new(provider);
    assert_eq!(a.run("SPLIT_NEW_TASK".into()).await.unwrap(), "done");
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 3, "history summary, split summary, main");
    let first = compaction::text(&calls[0][0]);
    let second = compaction::text(&calls[1][0]);
    assert!(
        first.contains("<conversation>\n[User]: OLD_TASK_MARKER"),
        "{first}"
    );
    assert!(second.contains("CURRENT_TASK_MARKER"), "{second}");
    assert!(
        first.contains("<next-task>\nSPLIT_NEW_TASK\n</next-task>"),
        "{first}"
    );
    assert!(
        second.contains("<next-task>\nSPLIT_NEW_TASK\n</next-task>"),
        "{second}"
    );
    assert!(first.ends_with(compaction::FORMAT), "{first}");
    assert!(second.ends_with(compaction::SPLIT_FORMAT), "{second}");
    let main = all_text(&calls[2]);
    assert!(main.contains("history summary") && main.contains("prefix summary"));
    assert_eq!(main.matches("SPLIT_NEW_TASK").count(), 1, "{main}");
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn compact_on_task_error_keeps_full_history_and_does_not_repeat() {
    let (mut a, root) = temp_agent("on-task-error");
    set_on_task_context(&mut a, 80_000, 100_000);
    let (provider, calls) = ScriptedProvider::new(vec![
        Err("OpenAI returned 400: bad request".into()),
        text_reply("done"),
    ]);
    a.provider = Box::new(provider);
    assert_eq!(a.run("ERROR_TASK".into()).await.unwrap(), "done");
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 2, "the failed summary is not retried");
    let main = all_text(&calls[1]);
    assert!(
        main.contains("OLD_MARKER") && main.contains("TAIL_MARKER"),
        "{main}"
    );
    assert!(main.contains("ERROR_TASK"), "{main}");
    assert!(!main.contains("<summary>"), "{main}");
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn failed_on_task_compact_still_runs_standard_compact_above_the_full_threshold() {
    let (mut a, root) = temp_agent("on-task-error-over");
    set_on_task_context(&mut a, 120_000, 100_000);
    let (provider, calls) = ScriptedProvider::new(vec![
        Err("network down".into()),
        text_reply("standard summary"),
        text_reply("done"),
    ]);
    a.provider = Box::new(provider);
    assert_eq!(a.run("OVER_TASK".into()).await.unwrap(), "done");
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 3);
    assert!(all_text(&calls[0]).contains("<next-task>\nOVER_TASK\n</next-task>"));
    let standard = all_text(&calls[1]);
    assert!(!standard.contains("<next-task>"), "{standard}");
    assert!(standard.contains("OLD_MARKER"), "{standard}");
    assert!(all_text(&calls[2]).contains("standard summary"));
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn compact_on_task_uses_only_the_users_text() {
    let (mut a, root) = temp_agent("on-task-text");
    set_on_task_context(&mut a, 80_000, 100_000);
    a.cfg.prefetch = true;
    std::fs::write(a.cwd.join("note.txt"), "hello note\n").unwrap();
    let (provider, calls) =
        ScriptedProvider::new(vec![text_reply("short summary"), text_reply("done")]);
    a.provider = Box::new(provider);
    let message = UserMessage {
        label: "inspect note.txt TASK_TEXT".into(),
        blocks: vec![
            Block::Text("inspect note.txt TASK_TEXT".into()),
            Block::Image {
                media_type: "image/png".into(),
                data: "SECRET_IMAGE_DATA".into(),
            },
        ],
    };
    assert_eq!(
        a.run_user_outcome(message)
            .await
            .unwrap()
            .into_answer()
            .unwrap(),
        "done"
    );
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    let summary = all_text(&calls[0]);
    assert!(!summary.contains("<project_context>"), "{summary}");
    assert!(!summary.contains("<context>"), "{summary}");
    assert!(!summary.contains("SECRET_IMAGE_DATA"));
    let start = summary.find("<next-task>\n").unwrap() + "<next-task>\n".len();
    let end = summary[start..].find("\n</next-task>").unwrap() + start;
    assert_eq!(&summary[start..end], "inspect note.txt TASK_TEXT");
    let main = all_text(&calls[1]);
    assert!(main.contains("<project_context>"), "{main}");
    assert!(main.contains("hello note"), "{main}");
    let last = calls[1].last().unwrap();
    let last_text = compaction::text(last);
    assert!(
        last_text.ends_with("inspect note.txt TASK_TEXT"),
        "{last_text}"
    );
    assert!(
        last.blocks
            .iter()
            .any(|block| matches!(block, Block::Image { data, .. } if data == "SECRET_IMAGE_DATA"))
    );
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn escaping_compact_on_task_keeps_the_message_and_history() {
    let (mut a, root) = temp_agent("on-task-escape");
    set_on_task_context(&mut a, 80_000, 100_000);
    struct PendingProvider;
    impl Provider for PendingProvider {
        fn complete<'a>(
            &'a self,
            _system: &'a str,
            _tool_description: &'a str,
            _history: &'a [Msg],
            _options: RequestOptions,
            _progress: &'a mut dyn FnMut(Progress<'_>),
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Reply>> + 'a>> {
            Box::pin(async {
                std::future::pending::<()>().await;
                unreachable!()
            })
        }
    }
    a.provider = Box::new(PendingProvider);
    let mut running = Box::pin(a.run("ESCAPED_TASK".into()));
    let outcome = tokio::select! {
        biased;
        out = &mut running => Some(out),
        _ = tokio::task::yield_now() => None,
    };
    assert!(outcome.is_none(), "the turn was interrupted");
    drop(running);
    let len = a.history.len();
    let last = a.history.last().unwrap();
    assert_eq!(last.role, Role::User);
    assert_eq!(compaction::text(last), "ESCAPED_TASK");
    assert!(
        !a.history
            .iter()
            .any(|m| compaction::is_summary_message(&compaction::text(m)))
    );
    a.interrupt_turn();
    assert_eq!(
        a.history.len(),
        len,
        "interrupting leaves the message in place"
    );
    let saved = session::load_transcript(&a.session.dir).unwrap();
    assert_eq!(saved.len(), len);
    assert_eq!(compaction::text(saved.last().unwrap()), "ESCAPED_TASK");
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn interrupted_harness_turn_is_not_finished_work_even_after_reload() {
    for (name, user) in [
        (
            "fix-harness-user",
            Some(UserMessage::text("INTERRUPTED_USER_TASK")),
        ),
        ("fix-harness-no-user", None),
    ] {
        let (mut a, root) = temp_agent(name);
        completed_run(&mut a).await;
        cancelled_harness_turn(
            &mut a,
            HarnessTurn {
                notes: "[harness] job 1 exit 0".into(),
                user,
            },
        )
        .await;
        set_on_task_limit(&mut a, 80_000, 100_000);
        a.save_meta_only();
        let mut reloaded = reload_agent(&a);
        assert_next_task_does_not_compact(&mut a, "AFTER_INTERRUPT", name).await;
        assert_next_task_does_not_compact(&mut reloaded, "AFTER_RELOAD", &format!("{name}-reload"))
            .await;
        let _ = std::fs::remove_dir_all(root);
    }
}

#[tokio::test]
async fn harness_provider_error_is_not_finished_work_even_after_reload() {
    for (name, user) in [
        (
            "fix-harness-error-user",
            Some(UserMessage::text("ERROR_USER_TASK")),
        ),
        ("fix-harness-error-no-user", None),
    ] {
        let (mut a, root) = temp_agent(name);
        completed_run(&mut a).await;
        let (provider, _calls) = ScriptedProvider::new(vec![Err("provider is down".into())]);
        a.provider = Box::new(provider);
        let turn = HarnessTurn {
            notes: "[harness] job 1 exit 0".into(),
            user,
        };
        let error = a.run_harness(turn).await.unwrap_err();
        assert!(format!("{error:#}").contains("provider is down"), "{name}");
        set_on_task_limit(&mut a, 80_000, 100_000);
        a.save_meta_only();
        let mut reloaded = reload_agent(&a);
        assert_next_task_does_not_compact(&mut a, "AFTER_ERROR", name).await;
        assert_next_task_does_not_compact(&mut reloaded, "AFTER_RELOAD", &format!("{name}-reload"))
            .await;
        let _ = std::fs::remove_dir_all(root);
    }
}

#[tokio::test]
async fn finished_turn_with_meter_and_note_still_compacts() {
    let (mut a, root) = temp_agent("fix-finished-meter-note");
    let answer = format!("old answer {}", "a".repeat(100_000));
    let (provider, _calls) = ScriptedProvider::new(vec![text_reply(&answer)]);
    a.provider = Box::new(provider);
    let turn = HarnessTurn {
        notes: "[harness] job 1 exit 0".into(),
        user: Some(UserMessage::text("OLD_HARNESS_TASK")),
    };
    assert_eq!(a.run_harness(turn).await.unwrap(), answer);
    assert!(
        a.history
            .iter()
            .any(|msg| compaction::text(msg).starts_with("[harness] turn "))
    );
    set_on_task_limit(&mut a, 80_000, 100_000);
    a.note("[harness] job 2 exit 0");
    a.flush_notes();
    let (provider, calls) =
        ScriptedProvider::new(vec![text_reply("short summary"), text_reply("done")]);
    a.provider = Box::new(provider);
    assert_eq!(a.run("NEXT_TASK".into()).await.unwrap(), "done");
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 2, "the finished work must be compacted");
    assert!(
        all_text(&calls[0]).contains("<next-task>\nNEXT_TASK\n</next-task>"),
        "{}",
        all_text(&calls[0])
    );
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn standard_compact_prompt_has_no_next_task_block() {
    let (mut a, root) = temp_agent("standard-compact-prompt");
    a.history = on_task_history();
    a.cfg.autocompact = Some(1);
    let (provider, calls) = ScriptedProvider::new(vec![text_reply("short summary")]);
    a.provider = Box::new(provider);
    assert!(a.compact_context(false).await.unwrap());
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 1);
    let prompt = compaction::text(&calls[0][0]);
    assert!(!prompt.contains("<next-task>"), "{prompt}");
    assert!(prompt.ends_with(compaction::FORMAT), "{prompt}");
    let _ = std::fs::remove_dir_all(root);
}

fn prunable_history(result_len: usize, tail_len: usize) -> Vec<Msg> {
    let big = format!(
        "HEAD_DATA\n{}\nTAIL_DATA\n[exit 0, 0.5s]",
        "x".repeat(result_len)
    );
    vec![
        Msg::user_text("old task"),
        Msg {
            role: Role::Assistant,
            blocks: vec![Block::ToolUse {
                id: "c1".into(),
                name: "bash".into(),
                input: serde_json::json!({"command": "cat big"}),
            }],
        },
        Msg {
            role: Role::User,
            blocks: vec![Block::ToolResult {
                id: "c1".into(),
                n: 1,
                content: big,
                is_error: false,
            }],
        },
        Msg::assistant_text("t".repeat(tail_len)),
    ]
}

#[test]
fn batch_prune_archives_without_overwriting_and_records_telemetry() {
    let (mut a, root) = temp_agent("prune-ok");
    a.history = prunable_history(160_000, 160_000);
    // Pre-existing full log in output/001.txt must not be overwritten.
    let output_dir = a.session.dir.join("output");
    std::fs::create_dir_all(&output_dir).unwrap();
    let existing = output_dir.join("001.txt");
    std::fs::write(&existing, "ORIGINAL_FULL_LOG").unwrap();

    a.cfg.autocompact = Some(100_000);
    a.cfg.context_window = 1_000_000;
    assert!(a.prune_tool_results());
    assert_eq!(
        std::fs::read_to_string(&existing).unwrap(),
        "ORIGINAL_FULL_LOG"
    );
    assert!(output_dir.join("001.archived-1.txt").is_file());
    let Block::ToolResult { content, .. } = &a.history[2].blocks[0] else {
        panic!("expected ToolResult");
    };
    assert!(compaction::is_archived_tool_result(content));
    assert!(content.contains("001.archived-1.txt"));
    let steps = telemetry::load(&a.session.dir);
    let prune = steps.iter().find(|s| s.kind == "prune" && s.ok).unwrap();
    assert!(prune.context_after.unwrap() < prune.context_before.unwrap());
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn batch_prune_keeps_history_on_io_failure_and_respects_thresholds_and_off() {
    // I/O failure: make output a regular file instead of a directory.
    let (mut a, root) = temp_agent("prune-io-fail");
    a.history = prunable_history(160_000, 160_000);
    let original = a.history.clone();
    std::fs::write(a.session.dir.join("output"), "not a dir").unwrap();
    a.cfg.autocompact = Some(100_000);
    a.cfg.context_window = 1_000_000;
    assert!(!a.prune_tool_results());
    assert_eq!(a.history.len(), original.len());
    assert_eq!(a.history[2].blocks, original[2].blocks);
    let _ = std::fs::remove_dir_all(root);

    // autocompact = off disables batch pruning.
    let (mut a, root) = temp_agent("prune-off");
    a.history = prunable_history(160_000, 160_000);
    a.cfg.autocompact = None;
    assert!(!a.prune_tool_results());
    let _ = std::fs::remove_dir_all(root);

    // Below 65% threshold does not prune.
    let (mut a, root) = temp_agent("prune-below-threshold");
    a.history = prunable_history(160_000, 160_000);
    a.cfg.autocompact = Some(500_000);
    a.cfg.context_window = 1_000_000;
    assert!(!a.prune_tool_results());
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn repeated_compactions_keep_the_task_and_the_first_summary_as_written() {
    let (mut a, root) = temp_agent("compact-repeat");
    a.cfg.autocompact = Some(1);
    a.history = vec![Msg::user_text("TASK: never touch src/a.rs")];
    for round in 0..4 {
        a.history.push(Msg::assistant_text(
            "work ".repeat(20_000) + &round.to_string(),
        ));
        a.history.push(Msg::user_text("[harness] turn"));
        a.history.push(Msg::assistant_text("t".repeat(80_000)));
        a.provider = Box::new(StubProvider::text(&format!("SUMMARY_{round}")));
        assert!(a.compact_context(true).await.unwrap(), "round {round}");
        let text = compaction::text(&a.history[0]);
        assert_eq!(text.matches("TASK: never touch src/a.rs").count(), 1);
        for earlier in 0..=round {
            assert!(text.contains(&format!("SUMMARY_{earlier}")), "{round}");
        }
        assert!(text.contains(&format!("compaction-{:04}.json", round + 1)));
    }
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn a_failed_compaction_waits_for_the_context_to_grow() {
    let (mut a, root) = temp_agent("compact-cooldown");
    set_on_task_context(&mut a, 101_000, 100_000);
    let (provider, calls) = ScriptedProvider::new(vec![
        Err("network down".into()),
        text_reply("short summary"),
    ]);
    a.provider = Box::new(provider);
    assert!(!a.compact_context(false).await.unwrap());
    assert!(!a.compact_context(false).await.unwrap());
    a.last_context = 105_999;
    assert!(!a.compact_context(false).await.unwrap());
    assert_eq!(calls.lock().unwrap().len(), 1, "no retry before 5% growth");
    a.last_context = 106_000;
    assert!(a.compact_context(false).await.unwrap());
    assert_eq!(calls.lock().unwrap().len(), 2);
    let steps = telemetry::load(&a.session.dir);
    let done = steps.iter().find(|s| s.kind == "compacted").unwrap();
    assert_eq!(done.context_before, Some(106_000));
    assert!(done.context_after.unwrap() < 106_000);
    let _ = std::fs::remove_dir_all(root);
}
