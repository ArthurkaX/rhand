use super::*;
use crate::compaction;

#[test]
fn discards_a_session_nothing_happened_in() {
    let base = std::env::temp_dir().join(format!("rh-discard-{}", std::process::id()));
    let dir = base.join("empty");
    std::fs::create_dir_all(&dir).unwrap();
    let mut a = agent();
    a.session.dir = dir.clone();
    a.discard_if_empty();
    assert!(!dir.exists());

    let dir = base.join("used");
    std::fs::create_dir_all(&dir).unwrap();
    a.session.dir = dir.clone();
    a.history.push(Msg::user_text("a task"));
    a.discard_if_empty();
    assert!(dir.exists(), "a session with history stays");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn rewinds_to_before_a_message() {
    let base = std::env::temp_dir().join(format!("rh-rewind-{}", std::process::id()));
    let dir = base.join("session");
    std::fs::create_dir_all(&dir).unwrap();
    let mut a = agent();
    a.session.dir = dir;
    a.history = vec![
        Msg::user_text("first"),
        Msg {
            role: Role::Assistant,
            blocks: vec![Block::Text("one".into())],
        },
        Msg::user_text("second"),
        Msg {
            role: Role::Assistant,
            blocks: vec![Block::Text("two".into())],
        },
        Msg::user_text("[meter] context 1/2"),
    ];
    let turns = a.checkpoints();
    assert_eq!(turns, [(0, "first".to_string()), (2, "second".to_string())]);
    let text = a.rewind_to(2).unwrap();
    assert_eq!(text, "second");
    assert_eq!(a.history.len(), 2);
    assert_eq!(a.turns_done, 1);
    assert_eq!(a.task, "first");
    assert!(a.rewind_to(9).is_err());
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn opening_a_session_loads_its_history_folder_and_counters() {
    let base = std::env::temp_dir().join(format!("rh-open-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let folder = base.join("elsewhere");
    std::fs::create_dir_all(&folder).unwrap();
    let (session, mut meta) = Session::create_in(&base, &folder, "test-model").unwrap();
    meta.title = "earlier".into();
    meta.turns = 4;
    meta.context = 777;
    meta.effort = Some("low".into());
    meta.autocompact = Some(Autocompact::Limit(400_000));
    session::save_meta(&session.dir, &meta).unwrap();
    let history = vec![
        Msg::user_text("the first task"),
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
                n: 7,
                content: "#7 exit=0 0.1s".into(),
                is_error: false,
            }],
        },
        Msg::user_text("[meter] context 1/2"),
    ];
    session::save_transcript(&session.dir, &history).unwrap();

    let mut a = agent();
    a.open_session(&session.dir).unwrap();
    let snapshot = a.snapshot();
    assert_eq!(snapshot.history.len(), 4);
    assert_eq!(snapshot.meta.title, "earlier");
    assert_eq!(a.turns_done, 4);
    assert_eq!(a.last_context, 777);
    assert_eq!(a.task, "the first task");
    assert_eq!(a.calls, 7);
    assert_eq!(snapshot.cwd, folder);
    assert_eq!(snapshot.dir, session.dir);
    // The session's own choices come back with it and stay recorded.
    assert_eq!(
        a.choices(),
        ("test-model".into(), Some("low".into()), Some(400_000))
    );
    let saved = session::load_meta(&session.dir).unwrap();
    assert_eq!(saved.effort.as_deref(), Some("low"));
    assert_eq!(saved.autocompact, Some(Autocompact::Limit(400_000)));
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn anthropic_models_keep_the_current_one() {
    let models = anthropic_models("claude-opus-5-5");
    assert_eq!(models[0], "claude-opus-5-5");
    let custom = anthropic_models("my-model");
    assert_eq!(custom[0], "my-model");
    assert!(custom.iter().any(|m| m == "claude-opus-5-5"));
}

#[test]
fn effort_text_lists_levels_readably() {
    assert_eq!(
        efforts_text(&["low", "medium", "high"]),
        "low, medium or high"
    );
    assert_eq!(efforts_text(&["high"]), "high");
}

#[tokio::test]
async fn anthropic_model_list_works_without_the_network() {
    let a = agent();
    let models = a.list_models().await.unwrap();
    assert!(models.iter().any(|m| m == "claude-opus-5-5"), "{models:?}");
}

#[test]
fn model_and_effort_changes_update_the_agent_and_its_session() {
    let (mut a, root) = temp_agent("model-effort");
    a.set_model("claude-sonnet-5-5").unwrap();
    assert_eq!(a.cfg.model, "claude-sonnet-5-5");
    assert_eq!(a.meta.model, "claude-sonnet-5-5");
    assert_eq!(
        session::load_meta(&a.session.dir).unwrap().model,
        "claude-sonnet-5-5"
    );
    assert!(a.set_model("  ").is_err());

    a.set_effort(Some("low")).unwrap();
    assert_eq!(a.cfg.effort.as_deref(), Some("low"));
    assert!(a.set_effort(Some("huge")).is_err());
    a.set_effort(None).unwrap();
    assert!(a.cfg.effort.is_none());
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn edited_transcript_is_loaded_from_the_file_and_keeps_reasoning() {
    let (mut a, root) = temp_agent("transcript");
    a.history = vec![Msg::user_text("old")];
    a.save_now();
    let edited = vec![
        Msg::user_text("new"),
        Msg {
            role: Role::Assistant,
            blocks: vec![
                Block::Thinking(serde_json::json!({"type": "thinking", "thinking": "hm"})),
                Block::Text("kept".into()),
            ],
        },
    ];
    std::fs::write(
        a.session.transcript_path(),
        serde_json::to_vec(&serde_json::json!({"items": edited})).unwrap(),
    )
    .unwrap();
    let outcome = a.load_transcript_if_edited("between turns");
    assert!(matches!(
        outcome,
        TranscriptLoad::Loaded {
            before: 1,
            after: 2,
            tail: 0,
            thinking_dropped: 0,
        }
    ));
    assert_eq!(a.history.len(), 2);
    assert!(
        a.history
            .iter()
            .any(|m| m.blocks.iter().any(|b| matches!(b, Block::Thinking(_))))
    );
    assert!(
        a.notes
            .iter()
            .any(|note| note.contains("edited transcript.json (1 -> 2 items)"))
    );
    a.flush_notes();
    a.persist();
    assert_eq!(session::load_transcript(&a.session.dir).unwrap().len(), 3);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn sha_in_meta_survives_restart_without_a_false_edit() {
    let (mut a, root) = temp_agent("sha-resume");
    a.history = vec![Msg::user_text("hello")];
    a.persist();
    let file = std::fs::read(a.session.transcript_path()).unwrap();
    let sha = session::sha256_hex(&file);
    let meta = session::load_meta(&a.session.dir).unwrap();
    assert_eq!(meta.transcript_sha, sha);
    assert!(!meta.transcript_sha.is_empty());

    let loaded = session::load_transcript(&a.session.dir).unwrap();
    let cfg = a.cfg.clone();
    let session = Session {
        dir: a.session.dir.clone(),
    };
    let cwd = a.cwd.clone();
    let mut b = Agent::resume(
        cfg,
        None,
        reqwest::Client::new(),
        session,
        cwd,
        session::load_meta(&a.session.dir).unwrap(),
        loaded,
        Box::new(crate::runtime::events::Null),
    )
    .unwrap();
    assert_eq!(
        b.load_transcript_if_edited("between turns"),
        TranscriptLoad::Unchanged
    );
    assert!(b.notes.is_empty(), "{:?}", b.notes);
    assert_eq!(b.transcript_sha, sha);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn old_bare_array_transcript_is_accepted_and_rewritten_as_items() {
    let (mut a, root) = temp_agent("old-array");
    let legacy = vec![Msg::user_text("legacy")];
    std::fs::write(
        a.session.transcript_path(),
        serde_json::to_vec(&legacy).unwrap(),
    )
    .unwrap();
    let out = a.load_transcript_if_edited("between turns");
    assert_eq!(
        out,
        TranscriptLoad::Loaded {
            before: 0,
            after: 1,
            tail: 0,
            thinking_dropped: 0,
        }
    );
    assert_eq!(a.history.len(), 1);
    assert_eq!(compaction::text(&a.history[0]), "legacy");
    a.flush_notes();
    a.persist();
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(a.session.transcript_path()).unwrap()).unwrap();
    let items = raw["items"].as_array().unwrap();
    assert_eq!(items.len(), 2, "legacy item plus the harness note");
    assert_eq!(items[0]["role"], "user");
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn broken_transcript_keeps_previous_history_and_remembers_its_sha() {
    let (mut a, root) = temp_agent("broken-json");
    a.history = vec![Msg::user_text("old")];
    a.persist();
    std::fs::write(a.session.transcript_path(), b"{not json").unwrap();
    let broken_sha = session::sha256_hex(b"{not json");
    let first = a.load_transcript_if_edited("between turns");
    assert!(matches!(first, TranscriptLoad::Invalid(_)), "{first:?}");
    assert_eq!(a.history.len(), 1);
    assert_eq!(compaction::text(&a.history[0]), "old");
    assert_eq!(a.transcript_sha, broken_sha);
    assert!(
        a.notes.iter().any(
            |n| n.contains("transcript.json was edited but could not be loaded")
                && n.contains("previous transcript is used")
        ),
        "{:?}",
        a.notes
    );
    let notes = a.notes.len();
    assert_eq!(
        a.load_transcript_if_edited("between turns"),
        TranscriptLoad::Unchanged
    );
    assert_eq!(a.notes.len(), notes);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn session_load_falls_back_to_last_good_when_transcript_is_broken() {
    let (mut a, root) = temp_agent("last-good-load");
    a.history = vec![Msg::user_text("accepted")];
    a.persist();
    assert!(session::last_good_path(&a.session.dir).is_file());
    std::fs::write(a.session.transcript_path(), b"]broken[").unwrap();
    let loaded = session::load_transcript(&a.session.dir).unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(compaction::text(&loaded[0]), "accepted");
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn edit_between_turns_is_adopted_before_the_request() {
    let (mut a, root) = temp_agent("between-turns");
    a.history = vec![Msg::user_text("old"), Msg::assistant_text("old answer")];
    a.persist();
    write_items(&a.session.transcript_path(), &[Msg::user_text("edited")]);
    let (provider, calls) = ScriptedProvider::new(vec![text_reply("done")]);
    a.provider = Box::new(provider);

    assert_eq!(a.run("next task".into()).await.unwrap(), "done");
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 1);
    let text = all_text(&calls[0]);
    assert!(text.contains("edited"), "{text}");
    assert!(text.contains("next task"), "{text}");
    assert!(!text.contains("old answer"), "{text}");
    assert!(
        text.contains("loaded your edited transcript.json"),
        "{text}"
    );
    assert!(session::last_good_path(&a.session.dir).is_file());
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn mid_turn_edit_keeps_the_assistant_and_tool_result_tail() {
    let (mut a, root) = temp_agent("mid-turn-tail");
    a.history = vec![Msg::user_text("old"), Msg::assistant_text("old answer")];
    a.persist();
    let replacement = root.join("edited.json");
    write_items(&replacement, &[Msg::user_text("kept by edit")]);
    let command = format!("cp -- {:?} {:?}", replacement, a.session.transcript_path());
    let (provider, calls) = ScriptedProvider::new(vec![
        reply(
            vec![Block::ToolUse {
                id: "tu_1".into(),
                name: "bash".into(),
                input: serde_json::json!({
                    "command": command,
                    "description": "replace transcript"
                }),
            }],
            "tool_use",
        ),
        text_reply("done"),
    ]);
    a.provider = Box::new(provider);

    assert_eq!(a.run("next task".into()).await.unwrap(), "done");
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    let second = &calls[1];
    assert!(all_text(second).contains("kept by edit"));
    assert!(!all_text(second).contains("old answer"));
    assert!(
        second.iter().any(|m| m
            .blocks
            .iter()
            .any(|b| matches!(b, Block::ToolResult { id, .. } if id == "tu_1"))),
        "the tool result of this turn must be appended after the edit"
    );
    assert!(
        all_text(second).contains("1 items of the current turn were appended")
            || all_text(second).contains("2 items of the current turn were appended"),
        "{}",
        all_text(second)
    );
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn api_400_with_pending_edit_restores_last_good_and_retries() {
    let (mut a, root) = temp_agent("rollback-400");
    a.history = vec![
        Msg::user_text("accepted one"),
        Msg::assistant_text("accepted two"),
    ];
    a.persist();
    write_items(
        &a.session.transcript_path(),
        &[Msg::user_text("edited but rejected")],
    );
    let (provider, calls) = ScriptedProvider::new(vec![
        Err("OpenAI returned 400 Bad Request: invalid transcript".into()),
        text_reply("done after rollback"),
    ]);
    a.provider = Box::new(provider);

    assert_eq!(a.run("task".into()).await.unwrap(), "done after rollback");
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    let second = all_text(&calls[1]);
    assert!(second.contains("accepted one"), "{second}");
    assert!(second.contains("accepted two"), "{second}");
    assert!(!second.contains("edited but rejected"), "{second}");
    assert!(
        second.contains("the API rejected your edited transcript (HTTP 400); the last accepted transcript was restored. Error:"),
        "{second}"
    );
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn rejected_mid_turn_edit_restores_a_transcript_with_the_current_task() {
    let (mut a, root) = temp_agent("rollback-mid-turn");
    a.history = vec![Msg::user_text("old"), Msg::assistant_text("old answer")];
    a.persist();
    let replacement = root.join("edited.json");
    write_items(&replacement, &[Msg::user_text("edited but rejected")]);
    let command = format!("cp -- {:?} {:?}", replacement, a.session.transcript_path());
    let (provider, calls) = ScriptedProvider::new(vec![
        reply(
            vec![Block::ToolUse {
                id: "tu_1".into(),
                name: "bash".into(),
                input: serde_json::json!({
                    "command": command,
                    "description": "replace transcript"
                }),
            }],
            "tool_use",
        ),
        Err("OpenAI returned 400 Bad Request: invalid transcript".into()),
        text_reply("done after rollback"),
    ]);
    a.provider = Box::new(provider);

    assert_eq!(
        a.run("current task".into()).await.unwrap(),
        "done after rollback"
    );
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 3);
    let third = all_text(&calls[2]);
    assert!(third.contains("current task"), "{third}");
    assert!(third.contains("old answer"), "{third}");
    assert!(!third.contains("edited but rejected"), "{third}");
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn thinking_signature_retry_drops_thinking_after_a_file_edit() {
    let (mut a, root) = temp_agent("thinking-file-edit");
    let thinking = Block::Thinking(serde_json::json!({
        "type": "thinking",
        "thinking": "hm",
        "signature": "sig"
    }));
    a.history = vec![
        Msg::user_text("old"),
        Msg {
            role: Role::Assistant,
            blocks: vec![thinking.clone(), Block::Text("old answer".into())],
        },
    ];
    a.save_now();
    // Without last_good the 400 follows the thinking retry path, not the revert.
    std::fs::remove_file(session::last_good_path(&a.session.dir)).unwrap();
    write_items(
        &a.session.transcript_path(),
        &[
            Msg::user_text("edited"),
            Msg {
                role: Role::Assistant,
                blocks: vec![thinking, Block::Text("kept".into())],
            },
        ],
    );
    let (provider, calls) = ScriptedProvider::new(vec![
        Err("Anthropic returned 400 Bad Request: invalid `signature` in `thinking` block".into()),
        text_reply("done without thinking"),
    ]);
    a.provider = Box::new(provider);

    assert_eq!(a.run("task".into()).await.unwrap(), "done without thinking");
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert!(
        all_text(&calls[1]).contains("edited"),
        "{}",
        all_text(&calls[1])
    );
    assert!(
        all_text(&calls[1]).contains("kept"),
        "{}",
        all_text(&calls[1])
    );
    assert!(
        calls[1]
            .iter()
            .all(|m| m.blocks.iter().all(|b| !b.is_signed_thinking())),
        "the retried request must drop signed thinking"
    );
    let _ = std::fs::remove_dir_all(root);
}
