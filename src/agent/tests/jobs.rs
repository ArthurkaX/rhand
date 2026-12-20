use super::*;

#[tokio::test]
async fn check_interval_backgrounds_a_command_and_job_waits_for_its_exit() {
    let (mut a, root) = temp_agent("bg-wait");
    a.cfg.check_interval = 1;
    let started = Instant::now();
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "echo first; sleep 1.2; echo second; sleep 1.2; echo third",
            "description": "run a slow command"
        }),
    )
    .await;
    assert!(!err, "{content}");
    assert!(content.contains("[running "), "{content}");
    assert!(content.contains("job 1"), "{content}");
    assert!(content.contains("pgid "), "{content}");
    assert!(
        started.elapsed() >= Duration::from_secs(1),
        "returned too early: {:?}",
        started.elapsed()
    );
    assert!(
        started.elapsed() < Duration::from_millis(2500),
        "returned too late: {:?}",
        started.elapsed()
    );
    let log = a.session.job_log(1);
    assert!(log.is_file(), "job log must exist");
    a.cfg.check_interval = 10;

    let (content2, err2) = bash_call(
        &mut a,
        2,
        serde_json::json!({"job": 1, "description": "wait for the job"}),
    )
    .await;
    assert!(!err2, "{content2}");
    assert!(content2.contains("third"), "{content2}");
    assert!(content2.contains("[exit 0,"), "{content2}");
    assert!(
        !content2.contains("first"),
        "wait returns new output since the last report: {content2}"
    );
    let log_text = std::fs::read_to_string(&log).unwrap();
    assert!(
        log_text.contains("first") && log_text.contains("second") && log_text.contains("third"),
        "{log_text}"
    );
    assert!(started.elapsed() < Duration::from_secs(6));
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn waiting_a_job_returns_new_output_and_running_again_at_check_interval() {
    let (mut a, root) = temp_agent("bg-wait-again");
    a.cfg.check_interval = 1;
    let (content, _) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "echo one; sleep 1.1; echo two; sleep 1.1; echo three",
            "description": "run a slow command"
        }),
    )
    .await;
    assert!(content.contains("[running "), "{content}");
    let (content2, err2) = bash_call(
        &mut a,
        2,
        serde_json::json!({"job": 1, "description": "wait briefly"}),
    )
    .await;
    assert!(!err2, "{content2}");
    assert!(content2.contains("two"), "{content2}");
    assert!(content2.contains("[running "), "{content2}");
    assert!(content2.contains("job 1"), "{content2}");
    assert!(!content2.contains("one"), "{content2}");
    let (content3, err3) = bash_call(
        &mut a,
        3,
        serde_json::json!({"job": 1, "description": "wait for exit"}),
    )
    .await;
    assert!(!err3, "{content3}");
    assert!(content3.contains("three"), "{content3}");
    assert!(content3.contains("[exit 0,"), "{content3}");
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn finished_job_is_reported_once_in_the_next_bash_result() {
    let (mut a, root) = temp_agent("bg-notify");
    a.cfg.check_interval = 1;
    let notices = Arc::new(Mutex::new(Vec::new()));
    a.sink = Arc::new(Mutex::new(Box::new(RecordSink(Arc::clone(&notices)))));
    let (content, _) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "echo job-done; sleep 1.4",
            "description": "run in background"
        }),
    )
    .await;
    assert!(content.contains("[running "), "{content}");
    tokio::time::sleep(Duration::from_millis(1600)).await;
    let (content2, _) = bash_call(
        &mut a,
        2,
        serde_json::json!({"command": "echo next", "description": "next"}),
    )
    .await;
    assert!(
        content2.starts_with("[harness] job 1 exit 0 after "),
        "{content2}"
    );
    assert!(content2.contains("job-done"), "{content2}");
    assert!(content2.contains("next"), "{content2}");

    let (content3, _) = bash_call(
        &mut a,
        3,
        serde_json::json!({"command": "echo again", "description": "again"}),
    )
    .await;
    assert!(!content3.contains("[harness] job 1"), "{content3}");
    assert!(content3.contains("again"), "{content3}");
    let notices = notices.lock().unwrap();
    let count = notices
        .iter()
        .filter(|text| text.contains("job 1 exit 0 after "))
        .count();
    assert_eq!(count, 1, "completion must be noticed once: {notices:?}");
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn timeout_s_and_check_s_are_ignored() {
    let (mut a, root) = temp_agent("bg-no-kill");
    a.cfg.check_interval = 1;
    let started = Instant::now();
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "echo start; sleep 2; echo done",
            "timeout_s": 1,
            "check_s": 100,
            "description": "run in background"
        }),
    )
    .await;
    assert!(!err, "{content}");
    assert!(content.contains("[running "), "{content}");
    assert!(content.contains("job 1"), "{content}");
    assert!(!content.contains("expected"), "{content}");
    assert!(!content.contains(" over"), "{content}");
    assert!(
        started.elapsed() < Duration::from_millis(2500),
        "check_s must be ignored: {:?}",
        started.elapsed()
    );
    a.cfg.check_interval = 10;
    let (content2, err2) = bash_call(
        &mut a,
        2,
        serde_json::json!({"job": 1, "description": "wait for completion"}),
    )
    .await;
    assert!(!err2, "{content2}");
    assert!(content2.contains("done"), "{content2}");
    assert!(content2.contains("[exit 0,"), "{content2}");
    assert!(started.elapsed() >= Duration::from_secs(2));
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn output_batch_waits_for_one_second_of_silence_and_offset_advances() {
    let t0 = Instant::now();
    let mut batch = OutputBatch::new(0);
    batch.observe(5, t0);
    assert!(!batch.ready(0, t0 + Duration::from_millis(999)));
    assert!(batch.ready(0, t0 + Duration::from_secs(1)));
    // The delivery offset advanced past these bytes.
    assert!(!batch.ready(5, t0 + Duration::from_secs(2)));
    // New output restarts the quiet timer.
    batch.observe(12, t0 + Duration::from_secs(3));
    assert!(!batch.ready(5, t0 + Duration::from_millis(3999)));
    assert!(batch.ready(5, t0 + Duration::from_secs(4)));
}

#[test]
fn output_batch_is_capped_at_two_kb_with_a_log_marker() {
    let log = std::path::Path::new("/tmp/session/jobs/job2.log");
    let text = "line\n".repeat(600);
    let note = output_batch_note(2, &text, log);
    assert!(note.starts_with("[harness] job 2 output:\n"), "{note}");
    assert!(note.contains("truncated; the rest is in"), "{note}");
    assert!(note.contains(log.to_str().unwrap()), "{note}");
    let body = note
        .strip_prefix("[harness] job 2 output:\n")
        .unwrap()
        .split("\n… [truncated")
        .next()
        .unwrap();
    assert!(body.len() <= OUTPUT_BATCH_LIMIT, "{}", body.len());
    assert!(!body.contains("truncated"), "{body}");

    let small = output_batch_note(3, "hi\n", log);
    assert_eq!(small, "[harness] job 3 output:\nhi\n");
}

#[tokio::test]
async fn background_output_wakes_once_and_advances_the_offset() {
    let (mut a, root) = temp_agent("bg-wake-output");
    a.cfg.watch = false;
    a.cfg.check_interval = 60;
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "echo hello-bg; sleep 1.5",
            "description": "background printer",
            "background": true,
            "wake_on_output": true
        }),
    )
    .await;
    assert!(!err, "{content}");
    assert!(content.contains("job 1"), "{content}");

    let deadline = Instant::now() + Duration::from_secs(4);
    while a.job_notices.is_empty() {
        assert!(
            Instant::now() < deadline,
            "no background output event arrived"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
        a.poll_jobs();
    }
    let notes = std::mem::take(&mut a.job_notices).join("\n");
    assert!(notes.starts_with("[harness] job 1 output:\n"), "{notes}");
    assert!(notes.contains("hello-bg"), "{notes}");

    a.cfg.check_interval = 1;
    let (waited, err) = bash_call(
        &mut a,
        2,
        serde_json::json!({"job": 1, "description": "wait for the job"}),
    )
    .await;
    assert!(!err, "{waited}");
    assert!(
        !waited.contains("hello-bg"),
        "the output event must move the job offset: {waited}"
    );
    a.shutdown_jobs();
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn background_input_rule_wakes_without_wake_on_output() {
    let (mut a, root) = temp_agent("bg-watch-input");
    a.cfg.watch = true;
    a.cfg.react = 1;
    a.cfg.stall = 60;
    a.cfg.watch_max = 120;
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "printf 'Password: '; sleep 30",
            "description": "background prompt",
            "background": true
        }),
    )
    .await;
    assert!(!err, "{content}");
    let deadline = Instant::now() + Duration::from_secs(4);
    loop {
        a.poll_jobs();
        if !a.job_notices.is_empty() {
            break;
        }
        assert!(Instant::now() < deadline, "no background watch event");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let notes = std::mem::take(&mut a.job_notices).join("\n");
    assert!(
        notes.contains("[harness] job 1 watch: waiting for input: \"Password:\""),
        "{notes}"
    );
    a.shutdown_jobs();
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn background_stall_and_watch_max_do_not_wake() {
    let (mut a, root) = temp_agent("bg-no-stall");
    a.cfg.watch = true;
    a.cfg.react = 1;
    a.cfg.stall = 1;
    a.cfg.watch_max = 1;
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "sleep 30",
            "description": "quiet background job",
            "background": true
        }),
    )
    .await;
    assert!(!err, "{content}");
    for _ in 0..15 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        a.poll_jobs();
    }
    assert!(
        a.job_notices.is_empty(),
        "stall/watch_max must not wake a background job: {:?}",
        a.job_notices
    );
    a.shutdown_jobs();
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn running_line_and_job_block_show_only_elapsed() {
    let line = running_line(3, 12345, Duration::from_secs(12 * 60 + 3));
    assert_eq!(
        line,
        "[running 12m03s; job 3, pgid 12345; call bash with job=3 to wait, or kill -- -12345]"
    );
    assert_eq!(
        job_block_header(3, Duration::from_secs(12 * 60 + 3)),
        "[job 3 running 12m03s]"
    );
}

#[test]
fn job_log_tail_keeps_three_lines_and_cuts_long_ones() {
    let path = std::env::temp_dir().join(format!("rh-job-tail-{}", std::process::id()));
    let long = "y".repeat(300);
    std::fs::write(&path, format!("l1\nl2\nl3\n<{long}>\n")).unwrap();
    let tail = job_log_tail(&path, 3);
    let lines: Vec<&str> = tail.lines().collect();
    assert_eq!(lines.len(), 3, "{tail}");
    assert_eq!(lines[0], "l2");
    assert_eq!(lines[1], "l3");
    assert!(lines[2].starts_with("<yyy"), "{}", lines[2]);
    assert_eq!(lines[2].chars().count(), 201, "{}", lines[2]);
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn ordinary_bash_result_lists_running_jobs_with_log_tail() {
    let (mut a, root) = temp_agent("bg-step-blocks");
    a.cfg.check_interval = 1;
    let (content, _) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "printf 'l1\nl2\nl3\nl4\n'; sleep 30",
            "description": "background job with lines"
        }),
    )
    .await;
    assert!(content.contains("[running "), "{content}");
    let (content2, err2) = bash_call(
        &mut a,
        2,
        serde_json::json!({"command": "echo next", "description": "ordinary step"}),
    )
    .await;
    assert!(!err2, "{content2}");
    assert!(content2.contains("next"), "{content2}");
    let pos = content2
        .find("[job 1 running ")
        .unwrap_or_else(|| panic!("no job block in {content2}"));
    let block = &content2[pos..];
    assert!(block.starts_with("[job 1 running "), "{block}");
    assert!(!block.contains("expected"), "{block}");
    assert!(!block.contains(" over"), "{block}");
    assert!(
        block.contains("last output ") && block.contains("bash(job=1)"),
        "{block}"
    );
    assert!(block.contains("l2\nl3\nl4"), "{block}");
    assert!(!block.contains("l1"), "{block}");

    let (content3, err3) = bash_call(
        &mut a,
        3,
        serde_json::json!({"job": 1, "description": "wait briefly"}),
    )
    .await;
    assert!(!err3, "{content3}");
    assert!(content3.contains("[running "), "{content3}");
    assert!(
        !content3.contains("[job 1 running "),
        "wait results must not carry job blocks: {content3}"
    );
    a.shutdown_jobs();
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn turn_cancellation_leaves_background_jobs_running() {
    let (mut a, root) = temp_agent("bg-cancel");
    a.cfg.check_interval = 1;
    let (content, _) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "echo up; sleep 30 & echo child=$!; wait",
            "description": "run in background"
        }),
    )
    .await;
    assert!(content.contains("[running "), "{content}");
    let pgid = digits_after(&content, "pgid ").expect("pgid");
    let child = digits_after(&content, "child=").expect("child pid");
    a.interrupt_turn();
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(
        std::path::Path::new(&format!("/proc/{child}")).exists(),
        "cancellation must not kill background job child"
    );
    assert!(std::path::Path::new(&format!("/proc/{pgid}")).exists());
    let (content2, err2) = bash_call(
        &mut a,
        2,
        serde_json::json!({"job": 1, "description": "check job"}),
    )
    .await;
    assert!(!err2, "{content2}");
    assert!(content2.contains("[running "), "{content2}");
    assert!(content2.contains("job 1"), "{content2}");
    assert_eq!(a.shutdown_jobs(), 1);
    assert!(gone(child).await);
    assert!(gone(pgid).await);
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn dropping_the_agent_kills_background_jobs() {
    let (mut a, root) = temp_agent("bg-drop");
    a.cfg.check_interval = 1;
    let (content, _) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "echo up; sleep 30 & echo child=$!; wait",
            "description": "run in background"
        }),
    )
    .await;
    assert!(content.contains("[running "), "{content}");
    let pgid = digits_after(&content, "pgid ").expect("pgid");
    let child = digits_after(&content, "child=").expect("child pid");
    drop(a);
    assert!(gone(child).await, "drop must kill background child");
    assert!(gone(pgid).await, "drop must kill background leader");
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn shutdown_jobs_kills_all_and_reports_the_count() {
    let (mut a, root) = temp_agent("bg-shutdown");
    a.cfg.check_interval = 1;
    let notices = Arc::new(Mutex::new(Vec::new()));
    a.sink = Arc::new(Mutex::new(Box::new(RecordSink(Arc::clone(&notices)))));
    let (c1, _) = bash_call(
        &mut a,
        1,
        serde_json::json!({"command": "sleep 30", "description": "one"}),
    )
    .await;
    let (c2, _) = bash_call(
        &mut a,
        2,
        serde_json::json!({"command": "sleep 30", "description": "two"}),
    )
    .await;
    assert!(c1.contains("job 1"), "{c1}");
    assert!(c2.contains("job 2"), "{c2}");
    let pid1 = digits_after(&c1, "pgid ").expect("pgid one");
    let pid2 = digits_after(&c2, "pgid ").expect("pgid two");
    assert_eq!(a.shutdown_jobs(), 2);
    assert!(gone(pid1).await);
    assert!(gone(pid2).await);
    let notices = notices.lock().unwrap();
    assert!(
        notices
            .iter()
            .any(|text| text.contains("killed 2 background jobs")),
        "{notices:?}"
    );
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn running_job_count_tracks_live_background_jobs() {
    let (mut a, root) = temp_agent("bg-count");
    a.cfg.check_interval = 60;
    assert_eq!(a.running_job_count(), 0);
    assert!(!a.has_running_jobs());
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "sleep 30",
            "description": "counted job",
            "background": true
        }),
    )
    .await;
    assert!(!err, "{content}");
    assert_eq!(a.running_job_count(), 1);
    assert!(a.has_running_jobs());
    assert_eq!(a.shutdown_jobs(), 1);
    assert_eq!(a.running_job_count(), 0);
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn background_true_returns_immediately_with_job_id() {
    let (mut a, root) = temp_agent("bg-direct");
    a.cfg.check_interval = 60;
    let started = Instant::now();
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "printf 'started\\n'; sleep 30",
            "description": "run in background",
            "background": true,
            "wake_on_output": true
        }),
    )
    .await;
    assert!(!err, "{content}");
    assert!(content.starts_with("[started job 1 pgid "), "{content}");
    assert!(content.contains("; log "), "{content}");
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "background must return at once: {:?}",
        started.elapsed()
    );
    assert_eq!(a.jobs.len(), 1);
    assert!(a.jobs[0].background);
    assert!(a.jobs[0].wake_on_output);
    assert!(a.jobs[0].log.is_file(), "the job log must exist");
    a.shutdown_jobs();
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn bash_input_requires_command_or_job() {
    let (mut a, root) = temp_agent("bg-validation");
    let (neither, err) = bash_call(&mut a, 1, serde_json::json!({"description": "nothing"})).await;
    assert!(err, "{neither}");
    assert!(neither.contains("either command or job"), "{neither}");

    let (unknown, err) = bash_call(
        &mut a,
        2,
        serde_json::json!({"job": 99, "description": "missing job"}),
    )
    .await;
    assert!(err, "{unknown}");
    assert!(unknown.contains("job 99 not found"), "{unknown}");
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn wait_job_ignores_a_given_command() {
    let (mut a, root) = temp_agent("bg-ignore-command");
    a.cfg.check_interval = 1;
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "sleep 1.2; echo finished",
            "description": "run in background"
        }),
    )
    .await;
    assert!(!err, "{content}");
    assert!(content.contains("[running "), "{content}");
    a.cfg.check_interval = 10;
    let (waited, err) = bash_call(
        &mut a,
        2,
        serde_json::json!({
            "command": "true",
            "job": 1,
            "description": "wait with a dummy command"
        }),
    )
    .await;
    assert!(!err, "{waited}");
    assert!(waited.contains("command ignored"), "{waited}");
    assert!(waited.contains("finished"), "{waited}");
    assert!(waited.contains("[exit 0,"), "{waited}");
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn input_wakes_after_react() {
    let (mut a, root) = temp_agent("watch-input");
    a.cfg.watch = true;
    a.cfg.check_interval = 60;
    a.cfg.react = 1;
    a.cfg.stall = 60;
    a.cfg.watch_max = 120;
    let started = Instant::now();
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({"command": "printf 'Password: '; sleep 30", "description": "prompt"}),
    )
    .await;
    assert!(!err, "{content}");
    assert!(content.contains("Password:"), "{content}");
    assert!(
        content.contains("[watch: waiting for input: \"Password:\"]"),
        "{content}"
    );
    assert!(content.contains("[running "), "{content}");
    assert!(content.contains("job 1"), "{content}");
    assert!(started.elapsed() < Duration::from_secs(5));
    a.shutdown_jobs();
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn failure_without_continuation_wakes() {
    let (mut a, root) = temp_agent("watch-failure");
    a.cfg.watch = true;
    a.cfg.check_interval = 60;
    a.cfg.react = 1;
    a.cfg.stall = 60;
    a.cfg.watch_max = 120;
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({"command": "printf 'FATAL: boom\\n'; sleep 30", "description": "crash"}),
    )
    .await;
    assert!(!err, "{content}");
    assert!(
        content.contains("[watch: failure: FATAL: boom]"),
        "{content}"
    );
    assert!(content.contains("[running "), "{content}");
    a.shutdown_jobs();
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn continued_output_cancels_a_failure_match() {
    let (mut a, root) = temp_agent("watch-continued");
    a.cfg.watch = true;
    a.cfg.check_interval = 60;
    a.cfg.react = 2;
    a.cfg.stall = 60;
    a.cfg.watch_max = 120;
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "printf 'FATAL: boom\\n'; sleep 1.4; echo finished",
            "description": "crash then continue"
        }),
    )
    .await;
    assert!(!err, "{content}");
    assert!(content.contains("finished"), "{content}");
    assert!(content.contains("[exit 0,"), "{content}");
    assert!(!content.contains("[watch:"), "{content}");
    assert!(!content.contains("[running "), "{content}");
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn ready_wakes() {
    let (mut a, root) = temp_agent("watch-ready");
    a.cfg.watch = true;
    a.cfg.check_interval = 60;
    a.cfg.react = 1;
    a.cfg.stall = 60;
    a.cfg.watch_max = 120;
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "printf 'Listening on 8080\\n'; sleep 30",
            "description": "server"
        }),
    )
    .await;
    assert!(!err, "{content}");
    assert!(
        content.contains("[watch: ready: Listening on 8080]"),
        "{content}"
    );
    assert!(content.contains("[running "), "{content}");
    a.shutdown_jobs();
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn stall_wakes_after_no_output() {
    let (mut a, root) = temp_agent("watch-stall");
    a.cfg.watch = true;
    a.cfg.check_interval = 60;
    a.cfg.react = 10;
    a.cfg.stall = 1;
    a.cfg.watch_max = 60;
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({"command": "sleep 30", "description": "quiet"}),
    )
    .await;
    assert!(!err, "{content}");
    assert!(content.contains("[watch: no output for"), "{content}");
    assert!(content.contains("[running "), "{content}");
    a.shutdown_jobs();
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn watch_max_wakes_even_with_output() {
    let (mut a, root) = temp_agent("watch-max");
    a.cfg.watch = true;
    a.cfg.check_interval = 60;
    a.cfg.react = 60;
    a.cfg.stall = 60;
    a.cfg.watch_max = 1;
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "command": "while true; do echo tick; sleep 0.2; done",
            "description": "chatty"
        }),
    )
    .await;
    assert!(!err, "{content}");
    assert!(content.contains("tick"), "{content}");
    assert!(content.contains("[watch: running for"), "{content}");
    assert!(content.contains("[running "), "{content}");
    a.shutdown_jobs();
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn shown_line_does_not_trigger_again_after_job_wait() {
    let (mut a, root) = temp_agent("watch-repeat");
    a.cfg.watch = true;
    a.cfg.check_interval = 60;
    a.cfg.react = 1;
    a.cfg.stall = 2;
    a.cfg.watch_max = 60;
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({"command": "printf 'Password: '; sleep 30", "description": "prompt"}),
    )
    .await;
    assert!(!err, "{content}");
    assert!(content.contains("waiting for input"), "{content}");
    let (content2, err2) = bash_call(
        &mut a,
        2,
        serde_json::json!({"job": 1, "description": "wait again"}),
    )
    .await;
    assert!(!err2, "{content2}");
    assert!(!content2.contains("waiting for input"), "{content2}");
    assert!(!content2.contains("Password:"), "{content2}");
    assert!(content2.contains("[watch: no output for"), "{content2}");
    a.shutdown_jobs();
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn esc_kills_the_command_during_watch() {
    let (mut a, root) = temp_agent("watch-esc");
    a.cfg.watch = true;
    a.cfg.check_interval = 1;
    a.cfg.react = 60;
    a.cfg.stall = 60;
    a.cfg.watch_max = 60;
    let cancel = a.cancel.clone();
    let trigger = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(1500)).await;
        cancel.store(true, Ordering::SeqCst);
    });
    let started = Instant::now();
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({"command": "echo pid=$$; sleep 30", "description": "waiting"}),
    )
    .await;
    trigger.await.unwrap();
    assert!(!err, "{content}");
    assert!(content.contains("[killed by the user]"), "{content}");
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert!(started.elapsed() < Duration::from_secs(6));
    let pid = digits_after(&content, "pid=").expect("pid in output");
    assert!(gone(pid).await, "command must be killed");
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn esc_kills_the_command_during_job_wait() {
    let (mut a, root) = temp_agent("watch-job-esc");
    a.cfg.check_interval = 1;
    a.cfg.watch = false;
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({"command": "echo pid=$$; sleep 30", "description": "job"}),
    )
    .await;
    assert!(!err, "{content}");
    assert!(content.contains("[running "), "{content}");
    let pid = digits_after(&content, "pid=").expect("pid in output");
    a.cfg.watch = true;
    a.cfg.react = 60;
    a.cfg.stall = 60;
    a.cfg.watch_max = 60;
    let cancel = a.cancel.clone();
    let trigger = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(400)).await;
        cancel.store(true, Ordering::SeqCst);
    });
    let (content2, err2) = bash_call(
        &mut a,
        2,
        serde_json::json!({"job": 1, "description": "wait for job"}),
    )
    .await;
    trigger.await.unwrap();
    assert!(!err2, "{content2}");
    assert!(content2.contains("[killed by the user]"), "{content2}");
    assert!(gone(pid).await, "job must be killed");
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn watch_false_returns_at_every_check_interval() {
    let (mut a, root) = temp_agent("watch-off");
    a.cfg.check_interval = 1;
    a.cfg.watch = false;
    let started = Instant::now();
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({"command": "sleep 10", "description": "wait quietly"}),
    )
    .await;
    assert!(!err, "{content}");
    assert!(content.contains("[running "), "{content}");
    assert!(content.contains("job 1"), "{content}");
    assert!(!content.contains("[watch:"), "{content}");
    assert!(started.elapsed() < Duration::from_secs(4));
    a.shutdown_jobs();
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn silent_command_finishes_without_a_watch_wake() {
    let (mut a, root) = temp_agent("watch-finish");
    a.cfg.watch = true;
    a.cfg.check_interval = 60;
    a.cfg.react = 1;
    a.cfg.stall = 60;
    a.cfg.watch_max = 60;
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({"command": "echo started; sleep 1.5; echo done", "description": "short"}),
    )
    .await;
    assert!(!err, "{content}");
    assert!(content.contains("started"), "{content}");
    assert!(content.contains("done"), "{content}");
    assert!(content.contains("[exit 0,"), "{content}");
    assert!(!content.contains("[watch:"), "{content}");
    assert!(!content.contains("[running "), "{content}");
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn delayed_poll_recognizes_probes_but_preserves_real_delays() {
    for cmd in [
        "sleep 20; tail -8 build.log; ps -p 247826",
        " sleep 2s && ps aux",
        "sleep .5\npgrep cargo",
    ] {
        assert!(super::super::jobs::delayed_poll(cmd), "{cmd}");
    }
    for cmd in [
        "sleep 5",
        "sleep 0; cat log",
        "sleep 1 & ps",
        "sleep 1; echo ready",
        "until check; do sleep 5; done",
        "echo 'sleep 10; tail log'",
    ] {
        assert!(!super::super::jobs::delayed_poll(cmd), "{cmd}");
    }
}

#[tokio::test]
async fn delayed_poll_is_rejected_before_execution_and_points_to_live_job() {
    let (mut a, root) = temp_agent("reject-poll");
    let (started, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({"command":"sleep 30","background":true,"description":"build"}),
    )
    .await;
    assert!(!err, "{started}");
    let (msg, err) = bash_call(
        &mut a,
        2,
        serde_json::json!({"command":"sleep .01; ps; touch poll-ran","description":"check build"}),
    )
    .await;
    a.shutdown_jobs();
    assert!(err && msg.contains("Delayed polling rejected"), "{msg}");
    assert!(
        msg.contains("bash(job=1)") && msg.contains("pgid "),
        "{msg}"
    );
    assert!(!a.cwd.join("poll-ran").exists());
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn explicit_image_argument_can_show_a_local_image_without_a_command() {
    let (mut a, root) = temp_agent("image-only");
    let (content, err) = bash_call(
        &mut a,
        1,
        serde_json::json!({
            "description": "Show the screenshot",
            "image": "/tmp/shot.png"
        }),
    )
    .await;
    assert!(!err, "{content}");
    assert!(content.contains("/tmp/shot.png"), "{content}");
    assert!(
        a.history
            .iter()
            .all(|msg| msg.blocks.iter().all(|b| !matches!(b, Block::Image { .. })))
    );
    drop(a);
    let _ = std::fs::remove_dir_all(root);
}
