use super::*;

#[tokio::test]
async fn steer_interrupts_a_pending_provider_call_and_keeps_history() {
    let (mut a, root) = temp_agent("steer-stream");
    a.history.push(Msg::user_text("earlier task"));
    a.history.push(Msg {
        role: Role::Assistant,
        blocks: vec![Block::Text("earlier answer".into())],
    });
    a.provider = Box::new(HangingProvider);
    let handle = a.steer_handle();
    let mut future = Box::pin(a.run_user_outcome("interruptible task".into()));
    let waiting = tokio::select! {
        biased;
        out = &mut future => Some(out),
        _ = tokio::task::yield_now() => None,
    };
    assert!(
        waiting.is_none(),
        "the provider call should still be pending"
    );
    handle.request();
    let result = future.await;
    assert_eq!(result.unwrap(), TurnResult::Steered);
    assert_eq!(a.history.len(), 3);
    assert!(matches!(
        &a.history[0].blocks[..],
        [Block::Text(text)] if text == "earlier task"
    ));
    assert!(matches!(
        &a.history[1].blocks[..],
        [Block::Text(text)] if text == "earlier answer"
    ));
    assert!(matches!(
        &a.history[2].blocks[..],
        [Block::Text(text)] if text == "interruptible task"
    ));
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn steer_moves_an_active_bash_to_a_background_job_and_keeps_pairs() {
    let (mut a, root) = temp_agent("steer-bash");
    a.cfg.watch = false;
    a.cfg.check_interval = 60;
    let marker = a.cwd.join("started.marker");
    let (provider, _) = ScriptedProvider::new(vec![reply(
        vec![
            Block::Text("working".into()),
            Block::ToolUse {
                id: "tu_active".into(),
                name: "bash".into(),
                input: serde_json::json!({
                    "command": format!("echo started; touch {}; sleep 30", marker.display()),
                    "description": "long command"
                }),
            },
            Block::ToolUse {
                id: "tu_skipped".into(),
                name: "bash".into(),
                input: serde_json::json!({
                    "command": "echo should-not-run",
                    "description": "second command"
                }),
            },
        ],
        "tool_use",
    )]);
    a.provider = Box::new(provider);
    let handle = a.steer_handle();
    let mut future = Box::pin(a.run_user_outcome("start work".into()));
    while !marker.exists() {
        tokio::select! {
            biased;
            out = &mut future => panic!("the turn finished before steering: {out:?}"),
            _ = tokio::task::yield_now() => {}
        }
    }
    handle.request();
    let result = future.await;
    assert_eq!(result.unwrap(), TurnResult::Steered);
    assert_eq!(a.running_job_count(), 1);

    let assistant = a
        .history
        .iter()
        .rev()
        .find(|msg| msg.role == Role::Assistant)
        .expect("the assistant tool call");
    let call_ids: Vec<&str> = assistant
        .blocks
        .iter()
        .filter_map(|block| match block {
            Block::ToolUse { id, .. } => Some(id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(call_ids, ["tu_active", "tu_skipped"]);

    let tool_msg = a
        .history
        .iter()
        .rev()
        .find(|msg| msg.role == Role::User)
        .expect("the tool results");
    let mut result_ids = Vec::new();
    let mut active = String::new();
    let mut skipped: Option<(String, bool)> = None;
    for block in &tool_msg.blocks {
        if let Block::ToolResult {
            id,
            content,
            is_error,
            ..
        } = block
        {
            result_ids.push(id.as_str());
            if id == "tu_active" {
                active = content.clone();
                assert!(!is_error, "the running job result is not an error");
            } else if id == "tu_skipped" {
                skipped = Some((content.clone(), *is_error));
            }
        }
    }
    assert_eq!(result_ids, call_ids, "every tool_use must have its result");
    assert!(active.contains("started"), "{active}");
    assert!(active.contains("job 1"), "{active}");
    assert!(active.contains("pgid "), "{active}");
    assert!(active.contains("steered by the user"), "{active}");
    let (skipped_content, skipped_error) = skipped.expect("the skipped call is closed");
    assert!(skipped_error);
    assert!(skipped_content.contains("not run"), "{skipped_content}");
    assert!(!a.cwd.join("should-not-run").exists());

    let pgid = digits_after(&active, "pgid ").expect("pgid");
    assert!(
        std::path::Path::new(&format!("/proc/{pgid}")).exists(),
        "the steered command must keep running"
    );

    let (provider, calls) = ScriptedProvider::new(vec![text_reply("new direction")]);
    a.provider = Box::new(provider);
    assert_eq!(
        a.run_user_outcome("change course".into())
            .await
            .unwrap()
            .into_answer()
            .unwrap(),
        "new direction"
    );
    {
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        let history = &calls[0];
        let text = all_text(history);
        assert!(text.contains("change course"), "{text}");
        for id in ["tu_active", "tu_skipped"] {
            let assistant_has = history.iter().any(|msg| {
                msg.role == Role::Assistant
                    && msg
                        .blocks
                        .iter()
                        .any(|b| matches!(b, Block::ToolUse { id: got, .. } if got == id))
            });
            let user_has = history.iter().any(|msg| {
                msg.role == Role::User
                    && msg
                        .blocks
                        .iter()
                        .any(|b| matches!(b, Block::ToolResult { id: got, .. } if got == id))
            });
            assert!(assistant_has && user_has, "unpaired tool call {id}");
        }
    }

    assert_eq!(a.shutdown_jobs(), 1);
    assert!(gone(pgid).await);
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn steer_releases_a_job_wait_and_keeps_the_job_running() {
    let (mut a, root) = temp_agent("steer-wait-job");
    a.cfg.watch = false;
    a.cfg.check_interval = 60;
    let (started, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "echo up; sleep 30",
            "description": "long background job",
            "background": true
        }),
    )
    .await;
    assert!(!err, "{started}");
    assert!(started.contains("[started job 1"), "{started}");
    let pgid = digits_after(&started, "pgid ").expect("pgid");
    let handle = a.steer_handle();
    let mut future = Box::pin(a.run_tool(
        "tu_wait",
        serde_json::json!({"job": 1, "description": "wait for the job"}),
    ));
    let pending = tokio::select! {
        biased;
        out = &mut future => Some(out),
        _ = tokio::task::yield_now() => None,
    };
    assert!(pending.is_none(), "the job wait should still be blocked");
    handle.request();
    let block = future.await;
    handle.reset();
    let Block::ToolResult {
        content, is_error, ..
    } = block
    else {
        panic!("expected a tool result");
    };
    assert!(!is_error, "{content}");
    assert!(content.contains("job 1"), "{content}");
    assert!(content.contains("pgid "), "{content}");
    assert!(content.contains("steered by the user"), "{content}");
    assert_eq!(a.running_job_count(), 1);
    assert!(
        std::path::Path::new(&format!("/proc/{pgid}")).exists(),
        "the job must keep running after steering released the wait"
    );
    assert_eq!(a.shutdown_jobs(), 1);
    assert!(gone(pgid).await);
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

fn bash_reply(command: &str) -> ReplyStep {
    reply(
        vec![Block::ToolUse {
            id: "tu_1".into(),
            name: "bash".into(),
            input: serde_json::json!({"command": command, "description": "step"}),
        }],
        "tool_use",
    )
}

#[tokio::test]
async fn queued_messages_reach_the_next_request_of_the_same_turn() {
    let (mut a, root) = temp_agent("inbox-step");
    let inbox = a.inbox();
    let hook_inbox = inbox.clone();
    let (provider, calls) = ScriptedProvider::with_hook(
        vec![bash_reply("echo step"), text_reply("both done")],
        Some(Box::new(move |index| {
            if index == 0 {
                hook_inbox.push_back("also check B".into());
                hook_inbox.push_back("and C".into());
            }
        })),
    );
    a.provider = Box::new(provider);
    let result = a.run_user_outcome("do A".into()).await.unwrap();
    assert_eq!(result, TurnResult::Answer("both done".into()));
    assert_eq!(inbox.len(), 0);
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert!(!all_text(&calls[0]).contains("also check B"));
    let tail = &calls[1][calls[1].len() - 3..];
    assert!(
        tail[0]
            .blocks
            .iter()
            .any(|b| matches!(b, Block::ToolResult { .. })),
        "the messages follow the finished tool results"
    );
    assert!(matches!(&tail[1].blocks[..], [Block::Text(t)] if t == "also check B"));
    assert!(
        matches!(&tail[2].blocks[..], [Block::Text(t), Block::Text(note)]
        if t == "and C" && note.starts_with("[harness] "))
    );
    let sent: Vec<String> = a.checkpoints().into_iter().map(|(_, text)| text).collect();
    assert_eq!(sent, ["do A", "also check B", "and C"]);
    drop(calls);
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn a_message_during_the_final_answer_stays_queued() {
    let (mut a, root) = temp_agent("inbox-final");
    let inbox = a.inbox();
    let hook_inbox = inbox.clone();
    let (provider, _) = ScriptedProvider::with_hook(
        vec![text_reply("done")],
        Some(Box::new(move |_| hook_inbox.push_back("next task".into()))),
    );
    a.provider = Box::new(provider);
    a.run_user_outcome("do A".into()).await.unwrap();
    assert_eq!(inbox.labels(3), ["next task"]);
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn a_waiting_message_moves_a_long_command_to_the_background() {
    for watch in [true, false] {
        let (mut a, root) = temp_agent(&format!("inbox-long-{watch}"));
        a.cfg.watch = watch;
        a.cfg.check_interval = 60;
        let inbox = a.inbox();
        let (provider, calls) =
            ScriptedProvider::new(vec![bash_reply("echo up; sleep 40"), text_reply("ok")]);
        a.provider = Box::new(provider);
        inbox.push_back("look here".into());
        let started = Instant::now();
        a.run_user_outcome("start".into()).await.unwrap();
        assert!(started.elapsed() < Duration::from_secs(20));
        assert!(started.elapsed() >= DELIVERY_GRACE);
        assert_eq!(a.running_job_count(), 1);
        let text = format!("{:?}", calls.lock().unwrap()[1]);
        assert!(text.contains("the user sent a message"), "{text}");
        assert!(text.contains("look here"), "{text}");
        assert_eq!(a.shutdown_jobs(), 1);
        drop(a);
        let _ = std::fs::remove_dir_all(root);
    }
}
