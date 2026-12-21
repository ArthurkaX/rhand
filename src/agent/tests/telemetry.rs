use super::*;
use crate::telemetry;

#[tokio::test]
async fn telemetry_records_each_model_step_and_bash_time() {
    let (mut a, root) = temp_agent("telemetry-steps");
    a.cfg.prefetch = true;
    let (provider, _calls) = ScriptedProvider::new(vec![
        reply(
            vec![Block::ToolUse {
                id: "tu_1".into(),
                name: "bash".into(),
                input: serde_json::json!({"command": "true", "description": "run true"}),
            }],
            "tool_use",
        ),
        text_reply("done"),
    ]);
    a.provider = Box::new(provider);
    assert_eq!(a.run("task".into()).await.unwrap(), "done");

    let records = telemetry::load(&a.session.dir);
    assert_eq!(records.len(), 2);
    assert_eq!((records[0].seq, records[0].turn), (1, 1));
    assert_eq!(records[0].kind, "step");
    assert!(records[0].ok);
    assert!(records[0].prefetch);
    assert_eq!(records[0].tool_calls, 1);
    assert!(records[0].bash_ms.is_some());
    assert_eq!(
        records[0].total_ms,
        records[0].request_ms + records[0].bash_ms.unwrap()
    );
    assert_eq!(records[0].first_delta_ms, None);
    assert_eq!(records[0].reasoning_ms, None);
    assert_eq!(records[0].generation_ms, None);
    assert_eq!(records[0].cache_share, Some(0.0));
    assert_eq!((records[1].seq, records[1].turn), (2, 2));
    assert_eq!(records[1].tool_calls, 0);
    assert_eq!(records[1].bash_ms, None);
    assert_eq!(records[1].total_ms, records[1].request_ms);
    assert!(
        a.session.dir.join(telemetry::FILE).is_file(),
        "telemetry is kept in the session directory"
    );
    assert!(
        !std::fs::read_to_string(a.session.transcript_path())
            .unwrap()
            .contains("total_ms"),
        "telemetry must not enter the model context"
    );
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(start_paused = true)]
async fn telemetry_measures_first_delta_reasoning_and_generation() {
    let (mut a, root) = temp_agent("telemetry-stream");
    a.provider = Box::new(StreamingStub);
    assert_eq!(a.run("task".into()).await.unwrap(), "done");
    let records = telemetry::load(&a.session.dir);
    assert_eq!(records.len(), 1);
    let step = &records[0];
    assert!(step.first_delta_ms.is_some());
    assert!(step.reasoning_ms.is_some());
    assert_eq!(
        step.generation_ms,
        Some(0),
        "one output delta is a real zero"
    );
    assert_eq!(step.cache_share, Some(70.0 / 100.0));
    assert!(step.request_ms >= step.first_delta_ms.unwrap());
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn telemetry_seq_follows_the_current_session_after_switches() {
    let (mut a, root) = temp_agent("telemetry-seq-switch");
    let existing = Session::create_in(&root.join("base"), &a.cwd, "test-model")
        .unwrap()
        .0;
    for seq in 1..=2 {
        telemetry::append(
            &existing.dir,
            &telemetry::Step {
                seq,
                kind: "step".into(),
                ok: true,
                ..telemetry::Step::default()
            },
        )
        .unwrap();
    }
    let (provider, _calls) = ScriptedProvider::new(vec![
        text_reply("first"),
        text_reply("fresh"),
        text_reply("forked"),
        text_reply("opened"),
    ]);
    a.provider = Box::new(provider);

    assert_eq!(a.run("first".into()).await.unwrap(), "first");
    let original = a.session.dir.clone();
    assert_eq!(telemetry::load(&original).last().unwrap().seq, 1);

    a.new_session().unwrap();
    let fresh = a.session.dir.clone();
    assert_eq!(a.run("fresh".into()).await.unwrap(), "fresh");
    let fresh_records = telemetry::load(&fresh);
    assert_eq!(fresh_records.len(), 1);
    assert_eq!(fresh_records[0].seq, 1, "a new session starts at 1");
    assert_eq!(telemetry::load(&original)[0].seq, 1);

    let forked = a.fork_session().unwrap();
    assert_eq!(a.run("forked".into()).await.unwrap(), "forked");
    let fork_records = telemetry::load(&forked);
    assert_eq!(fork_records.len(), 1);
    assert_eq!(fork_records[0].seq, 1, "a fork starts at 1");

    a.open_session(&existing.dir).unwrap();
    let (provider, _calls) = ScriptedProvider::new(vec![text_reply("opened")]);
    a.provider = Box::new(provider);
    assert_eq!(a.run("opened".into()).await.unwrap(), "opened");
    let opened = telemetry::load(&existing.dir);
    assert_eq!(opened.len(), 3, "open continues the file of the session");
    assert_eq!(opened.last().unwrap().seq, 3);

    let _ = std::fs::remove_dir_all(&original);
    let _ = std::fs::remove_dir_all(&fresh);
    let _ = std::fs::remove_dir_all(&forked);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(start_paused = true)]
async fn cancelled_request_is_not_recorded_in_telemetry() {
    let (mut a, root) = temp_agent("telemetry-cancel");
    struct SlowProvider;
    impl Provider for SlowProvider {
        fn complete<'a>(
            &'a self,
            _system: &'a str,
            _tool_description: &'a str,
            _history: &'a [Msg],
            _options: RequestOptions,
            _progress: &'a mut dyn FnMut(Progress<'_>),
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Reply>> + 'a>> {
            Box::pin(async move {
                tokio::time::sleep(Duration::from_secs(30)).await;
                unreachable!()
            })
        }
    }
    a.provider = Box::new(SlowProvider);
    let outcome = tokio::time::timeout(Duration::from_millis(20), a.run("task".into())).await;
    assert!(outcome.is_err(), "the future must be cancelled");
    assert!(
        telemetry::load(&a.session.dir).is_empty(),
        "a cancelled step is not written"
    );
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn telemetry_keeps_local_prefix_hashes_without_content_and_separate_from_cache_hits() {
    let (mut a, root) = temp_agent("telemetry-prefix");
    let secret = "SECRET_TOKEN_7f3a9c";
    let (provider, _calls) = ScriptedProvider::new(vec![
        reply(
            vec![Block::ToolUse {
                id: "tu_1".into(),
                name: "bash".into(),
                input: serde_json::json!({"command": "true", "description": "run true"}),
            }],
            "tool_use",
        ),
        text_reply("done"),
    ]);
    a.provider = Box::new(provider);
    assert_eq!(a.run(format!("task {secret}")).await.unwrap(), "done");

    let records = telemetry::load(&a.session.dir);
    assert_eq!(records.len(), 2);
    let first = records[0]
        .local_prefix
        .as_ref()
        .expect("local prefix recorded");
    assert_eq!(first.total.len(), 16);
    assert_eq!(
        records[0]
            .local_prefix_change
            .as_ref()
            .unwrap()
            .previous_seq,
        None
    );
    let second = records[1].local_prefix.as_ref().unwrap();
    assert_eq!(second.total.len(), 16);
    let change = records[1].local_prefix_change.as_ref().unwrap();
    assert_eq!(change.previous_seq, Some(1));
    assert_eq!(change.common_messages, 1);
    assert_eq!(change.first_changed_message, None);
    assert!(change.append_only);
    assert_eq!(records[0].cache_share, Some(0.0));
    assert_eq!(
        records[1].cache_share,
        Some(0.0),
        "an unchanged local prefix is not a provider cache hit"
    );
    let raw = std::fs::read_to_string(telemetry::path(&a.session.dir)).unwrap();
    assert!(
        !raw.contains(secret),
        "telemetry must not leak message content: {raw}"
    );
    assert!(
        !raw.contains("\"messages\""),
        "telemetry must not store the per-message hash array: {raw}"
    );
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn meter_carries_current_cache_share_and_previous_prompt_reuse() {
    struct MeterSink(Arc<Mutex<Vec<crate::runtime::events::Meter>>>);
    impl Sink for MeterSink {
        fn emit(&mut self, event: Event) {
            if let Event::Meter(meter) = event {
                self.0.lock().unwrap().push(meter);
            }
        }
    }
    let (mut a, root) = temp_agent("telemetry-meter");
    let meters = Arc::new(Mutex::new(Vec::new()));
    a.sink = Arc::new(Mutex::new(Box::new(MeterSink(Arc::clone(&meters)))));
    let tool_step = Reply {
        blocks: vec![Block::ToolUse {
            id: "tu_1".into(),
            name: "bash".into(),
            input: serde_json::json!({"command": "true", "description": "run true"}),
        }],
        stop_reason: Some("tool_use".into()),
        usage: Usage {
            input: 10,
            output: 5,
            cache_read: 0,
            cache_write: 0,
            cache_read_known: true,
        },
    };
    let answer = Reply {
        blocks: vec![Block::Text("done".into())],
        stop_reason: Some("end_turn".into()),
        usage: Usage {
            input: 2,
            output: 5,
            cache_read: 8,
            cache_write: 0,
            cache_read_known: true,
        },
    };
    let (provider, _calls) = ScriptedProvider::new(vec![Ok(tool_step), Ok(answer)]);
    a.provider = Box::new(provider);
    assert_eq!(a.run("task".into()).await.unwrap(), "done");

    let meters = meters.lock().unwrap();
    assert_eq!(meters.len(), 2);
    assert_eq!(meters[0].cache, Some(0.0), "real zero is not unknown");
    assert_eq!(meters[0].reuse, None, "no previous request yet");
    assert_eq!(meters[1].cache, Some(0.8));
    assert_eq!(
        meters[1].reuse,
        Some(0.8),
        "8 cached tokens of the previous 10-token prompt"
    );
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn refusal_and_content_filter_are_distinct_in_errors_and_telemetry() {
    for (stop, telemetry_error, message) in [
        ("refusal", "model refused", "model refused to continue"),
        (
            "content_filter",
            "content filter",
            "provider content filter blocked the reply",
        ),
    ] {
        let (mut a, root) = temp_agent(&format!("stop-{stop}"));
        let (provider, _calls) =
            ScriptedProvider::new(vec![reply(vec![Block::Text("blocked".into())], stop)]);
        a.provider = Box::new(provider);
        let err = a.run("task".into()).await.unwrap_err();
        let rendered = format!("{err:#}");
        assert!(rendered.starts_with(message), "{rendered}");
        assert!(rendered.contains("blocked"), "{rendered}");
        let records = telemetry::load(&a.session.dir);
        assert_eq!(records.len(), 1);
        assert!(records[0].ok);
        assert_eq!(records[0].error.as_deref(), Some(telemetry_error));
        let _ = std::fs::remove_dir_all(root);
    }
}
