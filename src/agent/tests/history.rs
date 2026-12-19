use super::*;

#[test]
fn forgets_results_and_keeps_append_only_rest() {
    let mut a = agent();
    a.history.push(Msg {
        role: Role::Assistant,
        blocks: vec![
            Block::Thinking(serde_json::json!({"type": "thinking"})),
            Block::Text("ok".into()),
        ],
    });
    a.history.push(Msg {
        role: Role::User,
        blocks: vec![result(1, "one"), result(2, "two")],
    });
    a.history.push(Msg {
        role: Role::User,
        blocks: vec![result(3, "three")],
    });

    let report = a.forget(&[1, 3], None);
    assert!(report.contains("#1") && report.contains("#3"), "{report}");
    assert_eq!(content_of(&a, 1).as_deref(), Some("[#1 forgotten]"));
    assert_eq!(content_of(&a, 2).as_deref(), Some("two"));
    assert_eq!(content_of(&a, 3).as_deref(), Some("[#3 forgotten]"));
    // Every thinking block is gone after a prune.
    assert!(
        a.history
            .iter()
            .all(|m| m.blocks.iter().all(|b| !matches!(b, Block::Thinking(_)))),
        "thinking blocks must be dropped"
    );
}

#[test]
fn note_goes_into_the_first_forgotten_result() {
    let mut a = agent();
    a.history.push(Msg {
        role: Role::User,
        blocks: vec![result(1, "one"), result(2, "two")],
    });
    a.forget(&[1, 2], Some("kept: builds pass"));
    assert_eq!(content_of(&a, 1).as_deref(), Some("kept: builds pass"));
    assert_eq!(content_of(&a, 2).as_deref(), Some("[#2 forgotten]"));
}

#[test]
fn interrupt_closes_dangling_tool_use() {
    let mut a = agent();
    a.history.push(Msg {
        role: Role::Assistant,
        blocks: vec![
            Block::Text("running".into()),
            Block::ToolUse {
                id: "tu_1".into(),
                name: "bash".into(),
                input: serde_json::json!({"command": "sleep 100"}),
            },
        ],
    });
    a.interrupt_turn();
    let last = a.history.last().unwrap();
    assert_eq!(last.role, Role::User);
    match &last.blocks[..] {
        [
            Block::ToolResult {
                id,
                content,
                is_error,
                ..
            },
        ] => {
            assert_eq!(id, "tu_1");
            assert!(content.contains("interrupted"), "{content}");
            assert!(is_error);
        }
        other => panic!("unexpected blocks: {other:?}"),
    }
}

#[test]
fn interrupt_leaves_history_alone_without_tool_use() {
    let mut a = agent();
    a.history.push(Msg {
        role: Role::Assistant,
        blocks: vec![Block::Text("hi".into())],
    });
    a.interrupt_turn();
    assert_eq!(a.history.len(), 1);

    let mut empty = agent();
    empty.interrupt_turn();
    assert!(empty.history.is_empty());

    let mut results = agent();
    results.history.push(Msg {
        role: Role::User,
        blocks: vec![result(1, "one")],
    });
    results.interrupt_turn();
    assert_eq!(results.history.len(), 1);
}

#[test]
fn keeps_thinking_when_nothing_was_replaced() {
    let mut a = with_thinking(agent());
    let report = a.forget(&[], Some("just a note"));
    assert_eq!(report, "note: just a note");
    assert!(has_thinking(&a), "thinking must survive a no-op prune");
    assert_eq!(content_of(&a, 1).as_deref(), Some("one"));

    let mut a = with_thinking(agent());
    let report = a.forget(&[7], None);
    assert!(report.contains("nothing forgotten"), "{report}");
    assert!(has_thinking(&a), "thinking must survive unknown ids");
}

#[test]
fn note_without_ids_is_kept_in_the_result() {
    let mut a = agent();
    a.history.push(Msg {
        role: Role::User,
        blocks: vec![result(1, "one")],
    });
    let report = a.forget(&[], Some("remember: build passes"));
    assert_eq!(report, "note: remember: build passes");
    assert_eq!(content_of(&a, 1).as_deref(), Some("one"));
}

#[test]
fn reports_unknown_ids() {
    let mut a = agent();
    a.history.push(Msg {
        role: Role::User,
        blocks: vec![result(1, "one")],
    });
    let report = a.forget(&[1, 7], None);
    assert!(report.contains("forgot #1"));
    assert!(report.contains("unknown: #7"));
}

#[test]
fn estimates_context_from_last_measurement() {
    let mut a = agent();
    a.history.push(Msg::user_text("first"));
    a.last_context = 1000;
    a.measured_at = 1;
    assert_eq!(a.context_tokens(), 1000);
    a.history.push(Msg::user_text("x".repeat(400)));
    assert_eq!(a.context_tokens(), 1000 + est_msg_tokens(&a.history[1]));
}

#[test]
fn detects_thinking_errors() {
    let thinking = anyhow::anyhow!(
        "Anthropic returned 400 Bad Request: invalid `signature` in `thinking` block"
    );
    assert!(is_thinking_error(&thinking));
    assert!(!is_thinking_error(&anyhow::anyhow!(
        "Anthropic returned 500: oops"
    )));
}

#[test]
fn context_falls_back_to_an_estimate_without_usage() {
    let mut a = agent();
    a.history.push(Msg::user_text("x".repeat(400)));
    a.last_context = 0;
    assert!(a.context_tokens() >= 100);
}

#[test]
fn parses_forget_and_note_input() {
    let parsed: BashInput =
        serde_json::from_value(serde_json::json!({"forget": [1, 2], "note": "n", "command": ""}))
            .unwrap();
    assert_eq!(parsed.forget, vec![1, 2]);
    assert_eq!(parsed.note.as_deref(), Some("n"));
    assert!(parsed.command.is_empty());

    let parsed: BashInput = serde_json::from_value(serde_json::json!({"command": "ls"})).unwrap();
    assert!(parsed.forget.is_empty());
    assert!(parsed.note.is_none());
}

#[test]
fn snapshot_labels_are_the_first_line_cut_to_80() {
    assert_eq!(snapshot_label("  fix it\nmore"), "fix it");
    let long = "x".repeat(100);
    let label = snapshot_label(&long);
    assert_eq!(label.chars().count(), 80);
    assert!(label.ends_with('…'));
}

#[test]
fn stripping_thinking_keeps_the_rest_of_the_transcript() {
    let history = vec![
        Msg::user_text("do it"),
        Msg {
            role: Role::Assistant,
            blocks: vec![
                Block::Thinking(serde_json::json!({"type": "thinking", "thinking": "hm"})),
                Block::Text("done".into()),
            ],
        },
        Msg {
            role: Role::Assistant,
            blocks: vec![Block::Thinking(
                serde_json::json!({"type": "thinking", "thinking": "only"}),
            )],
        },
    ];
    let (cleaned, dropped) = strip_thinking(history);
    assert_eq!(dropped, 2);
    assert_eq!(cleaned.len(), 2);
    assert!(
        cleaned
            .iter()
            .all(|m| !m.blocks.iter().any(|b| matches!(b, Block::Thinking(_))))
    );
}

#[test]
fn context_edit_resets_signed_thinking() {
    let (mut a, root) = temp_agent("context-thinking");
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
    let outcome = a.reload_context();
    assert!(matches!(
        outcome,
        TranscriptLoad::Loaded {
            before: 1,
            after: 2,
            tail: 0,
            thinking_dropped: 1,
        }
    ));
    assert!(
        a.history
            .iter()
            .all(|m| m.blocks.iter().all(|b| !matches!(b, Block::Thinking(_))))
    );
    let _ = std::fs::remove_dir_all(root);
}
