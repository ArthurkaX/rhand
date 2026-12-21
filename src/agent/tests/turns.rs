use super::*;
use crate::compaction;

#[tokio::test]
async fn final_reply_is_followed_by_the_meter() {
    let (mut a, root) = temp_agent("final-meter");
    a.provider = Box::new(StubProvider::text("done"));
    assert_eq!(a.run("task".into()).await.unwrap(), "done");
    let last = a.history.last().unwrap();
    assert_eq!(last.role, Role::User);
    assert!(compaction::text(last).starts_with("[harness] turn 1 |"));
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn truncated_reply_text_is_joined_with_the_final_chunk() {
    let (mut a, root) = temp_agent("truncated-joined");
    let (provider, _calls) = ScriptedProvider::new(vec![
        reply(vec![Block::Text("first ".into())], "max_tokens"),
        text_reply("second"),
    ]);
    a.provider = Box::new(provider);
    assert_eq!(a.run("task".into()).await.unwrap(), "first second");
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn tool_call_discards_truncated_reply_text() {
    let (mut a, root) = temp_agent("truncated-tool");
    let (provider, _calls) = ScriptedProvider::new(vec![
        reply(vec![Block::Text("discarded".into())], "max_tokens"),
        reply(
            vec![
                Block::Text("calling".into()),
                Block::ToolUse {
                    id: "tu_1".into(),
                    name: "bash".into(),
                    input: serde_json::json!({"command": "true"}),
                },
            ],
            "tool_use",
        ),
        text_reply("final"),
    ]);
    a.provider = Box::new(provider);
    assert_eq!(a.run("task".into()).await.unwrap(), "final");
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(start_paused = true)]
async fn idle_event_starts_a_harness_turn() {
    let (mut a, root) = temp_agent("wake-turn");
    a.cfg.watch = false;
    a.cfg.check_interval = 60;
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "echo idle-hi; sleep 30",
            "description": "background watcher",
            "background": true,
            "wake_on_output": true
        }),
    )
    .await;
    assert!(!err, "{content}");
    let deadline = Instant::now() + Duration::from_secs(4);
    let turn = loop {
        a.poll_jobs();
        if let Some(turn) = a.take_harness_turn(None) {
            break turn;
        }
        assert!(Instant::now() < deadline, "no idle harness event");
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    assert!(
        turn.notes.starts_with("[harness] job 1 output:\n"),
        "{}",
        turn.notes
    );
    assert!(turn.notes.contains("idle-hi"), "{}", turn.notes);
    assert!(turn.user.is_none());
    assert!(a.take_harness_turn(None).is_none());

    let (provider, calls) = ScriptedProvider::new(vec![text_reply("resumed by event")]);
    a.provider = Box::new(provider);
    let answer = a.run_harness(turn).await.unwrap();
    assert_eq!(answer, "resumed by event");
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 1);
    let text = all_text(&calls[0]);
    assert!(text.contains("[harness] job 1 output:"), "{text}");
    assert!(text.contains("idle-hi"), "{text}");
    a.shutdown_jobs();
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn harness_turn_carries_the_user_message_in_the_same_turn() {
    let mut a = agent();
    a.job_notices.push("[harness] job 1 exit 0 after 1s".into());
    let turn = a
        .take_harness_turn(Some("please check it".into()))
        .expect("a harness turn");
    assert_eq!(turn.notes, "[harness] job 1 exit 0 after 1s");
    assert_eq!(
        turn.user.as_ref().map(|user| user.label.as_str()),
        Some("please check it")
    );
    assert!(!a.has_pending_events());
    assert!(a.take_harness_turn(Some("later".into())).is_none());
}

#[tokio::test]
async fn prefetch_is_added_to_new_tasks_but_not_to_harness_wakes() {
    let (mut a, root) = temp_agent("prefetch-turns");
    a.cfg.prefetch = true;
    std::fs::write(a.cwd.join("note.txt"), "hello note\n").unwrap();
    let system_before = a.system.clone();
    let (provider, calls) = ScriptedProvider::new(vec![
        text_reply("one"),
        text_reply("two"),
        text_reply("three"),
        text_reply("four"),
        text_reply("five"),
    ]);
    a.provider = Box::new(provider);

    assert_eq!(a.run("read note.txt".into()).await.unwrap(), "one");
    {
        let calls = calls.lock().unwrap();
        let text = all_text(&calls[0]);
        assert!(text.contains("<context>\n"), "{text}");
        assert!(text.contains("<project_context>"), "{text}");
        assert!(text.contains("root:"), "{text}");
        assert!(text.contains("top level:"), "{text}");
        assert!(text.contains("hello note"), "{text}");
        assert!(text.contains("read note.txt"), "{text}");
    }
    assert_eq!(
        a.system, system_before,
        "the system prompt must stay intact"
    );

    assert_eq!(a.run("next task".into()).await.unwrap(), "two");
    {
        let calls = calls.lock().unwrap();
        let text = all_text(&calls[1]);
        assert!(text.contains("read note.txt"), "history is kept: {text}");
        assert_eq!(
            text.matches("<project_context>").count(),
            1,
            "no mentioned files means no new block: {text}"
        );
        assert!(text.contains("next task"), "{text}");
    }

    assert_eq!(a.run("check note.txt".into()).await.unwrap(), "three");
    {
        let calls = calls.lock().unwrap();
        let text = all_text(&calls[2]);
        assert_eq!(
            text.matches("<project_context>").count(),
            2,
            "mentioned file in a later task adds a block: {text}"
        );
        let last = text.rsplit("<project_context>").next().unwrap();
        assert!(last.contains("hello note"), "{last}");
        assert!(!last.contains("root:"), "{last}");
        assert!(!last.contains("top level:"), "{last}");
    }

    let turn = HarnessTurn {
        notes: "[harness] job 1 exit 0".into(),
        user: None,
    };
    a.run_harness(turn).await.unwrap();
    {
        let calls = calls.lock().unwrap();
        let text = all_text(&calls[3]);
        assert_eq!(text.matches("<project_context>").count(), 2, "{text}");
        assert!(text.contains("[harness] job 1 exit 0"), "{text}");
    }

    a.cfg.prefetch = false;
    a.run("third task".into()).await.unwrap();
    {
        let calls = calls.lock().unwrap();
        let text = all_text(&calls[4]);
        assert_eq!(text.matches("<project_context>").count(), 2, "{text}");
        assert!(text.contains("third task"), "{text}");
    }
    let _ = std::fs::remove_dir_all(root);
}
