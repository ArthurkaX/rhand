use super::*;
use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use std::os::unix::fs::PermissionsExt;
use std::sync::atomic::{AtomicU32, Ordering};

static TEMP_COUNTER: AtomicU32 = AtomicU32::new(0);

struct TempBin {
    dir: PathBuf,
}

impl TempBin {
    fn new(name: &str) -> Self {
        let n = TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir()
            .join("rhand-tests/app-tests")
            .join(format!("{}-{n}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn script(&self, name: &str, body: &str) {
        let path = self.dir.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        let mut perms = std::fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&path, perms).unwrap();
    }
}

impl Drop for TempBin {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn pasting_an_image_from_wl_paste_inserts_a_marker_and_keeps_bytes() {
    let bin = TempBin::new("image");
    bin.script(
        "wl-paste",
        "case \" $* \" in\n\
         *' --list-types '*) printf 'text/plain\\nimage/png\\n' ;;\n\
         *' --type image/png '*) printf '\\211PNG\\r\\n\\032\\n' ;;\n\
         *) exit 1 ;;\n\
         esac",
    );
    let mut app = App::new("m".into(), None, 1000, String::new());
    let content = crate::util::clipboard::paste_with(false, Some(bin.dir.as_os_str()));
    app.paste_content(content);
    assert_eq!(app.input.text(), "[Image #1] ");
    let image = app.images.get(&1).expect("the image bytes are kept");
    assert_eq!(image.media_type, "image/png");
    assert_eq!(image.data, b"\x89PNG\r\n\x1a\n");
    match app.submit() {
        Action::Message(message) => {
            assert_eq!(message.label, "[Image #1] ");
            assert_eq!(
                message.blocks[0],
                MsgBlock::Image {
                    media_type: "image/png".into(),
                    data: crate::util::base64::encode(b"\x89PNG\r\n\x1a\n"),
                }
            );
        }
        other => panic!("expected an image message, got {other:?}"),
    }
}

#[test]
fn image_markers_become_blocks_with_text_between() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.paste_content(Some(crate::util::clipboard::Content::Image {
        media_type: "image/png".into(),
        data: b"one".to_vec(),
    }));
    app.input.insert_str("between ");
    app.paste_content(Some(crate::util::clipboard::Content::Image {
        media_type: "image/jpeg".into(),
        data: b"two".to_vec(),
    }));
    let message = app.user_message(&app.input.text());
    assert_eq!(message.label, "[Image #1] between [Image #2] ");
    assert_eq!(
        message.blocks,
        vec![
            MsgBlock::Image {
                media_type: "image/png".into(),
                data: crate::util::base64::encode(b"one"),
            },
            MsgBlock::Text(" between ".into()),
            MsgBlock::Image {
                media_type: "image/jpeg".into(),
                data: crate::util::base64::encode(b"two"),
            },
            MsgBlock::Text(" ".into()),
        ]
    );
}

#[test]
fn replaying_a_session_shows_image_markers_and_continues_numbering() {
    let history = vec![Msg {
        role: Role::User,
        blocks: vec![
            MsgBlock::Text("look ".into()),
            MsgBlock::Image {
                media_type: "image/png".into(),
                data: "abc".into(),
            },
            MsgBlock::Text(" now".into()),
        ],
    }];
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.replay(&history);
    let text = flat(&mut app);
    assert!(text.contains("look [Image #1] now"), "{text}");
    assert_eq!(app.next_image, 1);
    app.paste_content(Some(crate::util::clipboard::Content::Image {
        media_type: "image/png".into(),
        data: b"x".to_vec(),
    }));
    assert_eq!(app.input.text(), "[Image #2] ");
}

fn png_bytes(width: u32, height: u32, color: [u8; 4]) -> Vec<u8> {
    let image = ::image::RgbaImage::from_pixel(width, height, ::image::Rgba(color));
    let mut out = std::io::Cursor::new(Vec::new());
    ::image::DynamicImage::ImageRgba8(image)
        .write_to(&mut out, ::image::ImageFormat::Png)
        .unwrap();
    out.into_inner()
}

fn mouse(kind: MouseEventKind, column: u16, row: u16) -> MouseEvent {
    MouseEvent {
        kind,
        column,
        row,
        modifiers: KeyModifiers::NONE,
    }
}

#[test]
fn pending_image_thumbnails_sit_above_the_input_and_click_opens_the_viewer() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.paste_content(Some(crate::util::clipboard::Content::Image {
        media_type: "image/png".into(),
        data: png_bytes(8, 8, [255, 0, 0, 255]),
    }));
    let mut terminal = Terminal::new(TestBackend::new(60, 18)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    let thumbnail_rows: Vec<&String> = rows.iter().filter(|row| row.contains('▀')).collect();
    assert!(
        thumbnail_rows.len() >= 3,
        "three rows of half-block cells above the input: {rows:#?}"
    );
    let (column, row) = app
        .image_hits
        .first()
        .expect("the pending thumbnail is clickable")
        .center();
    app.on_mouse(mouse(MouseEventKind::Down(MouseButton::Left), column, row));
    assert!(matches!(app.overlay, Overlay::Image(_)));
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(
        rows.iter().any(|row| row.contains("Image 1/1")),
        "{rows:#?}"
    );
    assert!(
        rows.iter().any(|row| row.contains("esc close")),
        "{rows:#?}"
    );
    assert_eq!(app.on_key(press(KeyCode::Esc)), Action::None);
    assert!(!app.overlay.is_open());
}

#[test]
fn replayed_images_get_history_thumbnails_and_alt_i_opens_the_viewer() {
    let history = vec![Msg {
        role: Role::User,
        blocks: vec![
            MsgBlock::Text("look ".into()),
            MsgBlock::Image {
                media_type: "image/png".into(),
                data: crate::util::base64::encode(&png_bytes(8, 8, [0, 128, 255, 255])),
            },
            MsgBlock::Text(" now".into()),
        ],
    }];
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.replay(&history);
    app.begin_turn("busy");
    let mut terminal = Terminal::new(TestBackend::new(70, 24)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(
        rows.iter().any(|row| row.contains('▀')),
        "history thumbnails use coloured half-blocks: {rows:#?}"
    );
    assert!(app.image_hits.iter().any(|hit| hit.index() == 0));
    let alt_i = KeyEvent::new(KeyCode::Char('i'), KeyModifiers::ALT);
    assert_eq!(app.on_key(alt_i), Action::None);
    assert!(matches!(app.overlay, Overlay::Image(_)));
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(
        rows.iter().any(|row| row.contains("Image 1/1")),
        "{rows:#?}"
    );
    assert_eq!(app.on_key(press(KeyCode::Esc)), Action::None);
    assert!(!app.overlay.is_open());
    assert!(
        app.busy(),
        "closing the viewer with Esc must not interrupt the running agent"
    );
}

#[test]
fn assistant_image_blocks_also_get_history_thumbnails() {
    let history = vec![Msg {
        role: Role::Assistant,
        blocks: vec![
            MsgBlock::Text("Here is the result".into()),
            MsgBlock::Image {
                media_type: "image/png".into(),
                data: crate::util::base64::encode(&png_bytes(8, 8, [128, 0, 255, 255])),
            },
        ],
    }];
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.replay(&history);
    let mut terminal = Terminal::new(TestBackend::new(70, 24)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(rows.iter().any(|row| row.contains('▀')), "{rows:#?}");
    assert_eq!(app.image_hits.len(), 1);
    let alt_i = KeyEvent::new(KeyCode::Char('i'), KeyModifiers::ALT);
    assert_eq!(app.on_key(alt_i), Action::None);
    assert!(matches!(app.overlay, Overlay::Image(_)));
}

#[test]
fn the_image_viewer_switches_zooms_and_returns_to_the_feed() {
    let history = vec![Msg {
        role: Role::User,
        blocks: vec![
            MsgBlock::Image {
                media_type: "image/png".into(),
                data: crate::util::base64::encode(&png_bytes(8, 8, [255, 0, 0, 255])),
            },
            MsgBlock::Image {
                media_type: "image/png".into(),
                data: crate::util::base64::encode(&png_bytes(8, 8, [0, 255, 0, 255])),
            },
        ],
    }];
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.replay(&history);
    let mut terminal = Terminal::new(TestBackend::new(70, 24)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    assert_eq!(app.on_key(press(KeyCode::Char('i'))), Action::None);
    assert!(!matches!(app.overlay, Overlay::Image(_)));
    let alt_i = KeyEvent::new(KeyCode::Char('i'), KeyModifiers::ALT);
    assert_eq!(app.on_key(alt_i), Action::None);
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(
        rows.iter().any(|row| row.contains("Image 2/2")),
        "{rows:#?}"
    );
    assert_eq!(app.on_key(press(KeyCode::Left)), Action::None);
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(
        rows.iter().any(|row| row.contains("Image 1/2")),
        "{rows:#?}"
    );
    app.on_mouse(mouse(MouseEventKind::ScrollUp, 0, 0));
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(rows.iter().any(|row| row.contains("125%")), "{rows:#?}");
    assert_eq!(app.on_key(press(KeyCode::Char('0'))), Action::None);
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(rows.iter().any(|row| row.contains("100%")), "{rows:#?}");
    assert_eq!(app.on_key(press(KeyCode::Esc)), Action::None);
    assert!(!app.overlay.is_open());
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(
        !rows.iter().any(|row| row.contains("esc close")),
        "{rows:#?}"
    );
    assert!(rows.iter().any(|row| row.contains('▀')), "{rows:#?}");
}

#[test]
fn resizing_recomputes_thumbnail_hits_and_placements() {
    let history = vec![Msg {
        role: Role::User,
        blocks: vec![MsgBlock::Image {
            media_type: "image/png".into(),
            data: crate::util::base64::encode(&png_bytes(8, 8, [255, 0, 0, 255])),
        }],
    }];
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.replay(&history);
    let mut terminal = Terminal::new(TestBackend::new(70, 24)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    assert_eq!(app.image_hits.len(), 1);
    let before = app.image_placements.len();
    terminal.backend_mut().resize(40, 18);
    terminal.draw(|frame| app.render(frame)).unwrap();
    assert_eq!(app.image_hits.len(), 1);
    assert_eq!(app.image_placements.len(), before);
    let (column, row) = app.image_hits[0].center();
    assert!(column < 40 && row < 18);
}

#[test]
fn scrolling_images_out_of_view_clears_their_hitboxes_and_placements() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.feed.push(Item::User("look".into()));
    app.feed
        .push(Item::Images(vec![crate::ui::image::ImageRef::from_bytes(
            "image/png".into(),
            png_bytes(8, 8, [255, 255, 0, 255]),
        )]));
    for n in 0..20 {
        app.feed.push(Item::Assistant {
            text: format!("line {n}\nline {n}\nline {n}"),
            done: true,
        });
    }
    let mut terminal = Terminal::new(TestBackend::new(60, 12)).unwrap();
    app.scroll = 1000;
    terminal.draw(|frame| app.render(frame)).unwrap();
    assert!(!app.image_hits.is_empty());
    assert!(!app.image_placements.is_empty());
    app.scroll = 0;
    terminal.draw(|frame| app.render(frame)).unwrap();
    assert!(app.image_hits.is_empty());
    assert!(app.image_placements.is_empty());
}

#[test]
fn finds_text_in_the_feed_lines() {
    let lines = vec![crate::ui::line::LogLine::new(
        "Old old",
        ratatui::style::Style::default(),
    )];
    assert_eq!(find_matches(&lines, "old"), [(0, 0), (0, 4)]);
    assert_eq!(find_matches(&lines, "OLD"), [(0, 0), (0, 4)]);
    assert!(find_matches(&lines, "").is_empty());
    assert!(find_matches(&lines, "gone").is_empty());
}

#[test]
fn ctrl_f_searches_and_moves_between_matches() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.feed.push(Item::User("old news".into()));
    app.feed.push(Item::Notice {
        text: "older".into(),
        kind: NoticeKind::Note,
    });
    let mut terminal = Terminal::new(TestBackend::new(60, 12)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    assert_eq!(app.on_key(ctrl('f')), Action::None);
    for ch in "old".chars() {
        assert_eq!(app.on_key(press(KeyCode::Char(ch))), Action::None);
    }
    let search = app.search.as_ref().expect("a search");
    assert!(search.matches.len() >= 2, "{:?}", search.matches);
    let first = search.at;
    app.on_key(press(KeyCode::Enter));
    assert_ne!(app.search.as_ref().unwrap().at, first);
    assert_eq!(app.on_key(press(KeyCode::Esc)), Action::None);
    assert!(app.search.is_none());
}

#[test]
fn copies_without_the_thread_marks() {
    assert_eq!(strip_marks(" ├─ hello"), "hello");
    assert_eq!(strip_marks(" │    output"), "output");
    assert_eq!(strip_marks(" │  continued"), "continued");
    assert_eq!(strip_marks(" ╰─ ✓ Worked for 1s"), "✓ Worked for 1s");
    assert_eq!(strip_marks(" › my message"), "my message");
    assert_eq!(strip_marks("plain"), "plain");
}

#[test]
fn the_banner_names_the_model_and_the_folder() {
    let mut app = App::new(
        "test-model".into(),
        Some("high".into()),
        1000,
        String::new(),
    );
    app.set_provider("anthropic");
    app.set_cwd(Path::new("/work"));
    app.banner();
    let text = flat(&mut app);
    assert!(text.contains("⌁ rh "), "{text}");
    assert!(text.contains("test-model · high · anthropic"), "{text}");
    assert!(text.contains("   /work"), "{text}");
}

#[test]
fn thinking_full_shows_the_body_and_off_hides_it() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.input.set_text("/thinking full");
    app.submit();
    app.on_event(Event::Thinking(
        "**Checking the flag**\n\nThe flag lives in clap.".into(),
    ));
    let text = flat(&mut app);
    assert!(text.contains("Checked the flag"), "{text}");
    assert!(text.contains("The flag lives in clap."), "{text}");

    app.input.set_text("/thinking off");
    app.submit();
    app.on_event(Event::Thinking(
        "**Checking again**\n\nThis line stays hidden.".into(),
    ));
    let text = flat(&mut app);
    assert!(!text.contains("Checking again"), "{text}");
    assert!(!text.contains("stays hidden"), "{text}");
}

#[test]
fn an_unknown_command_suggests_the_nearest() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.input.set_text("/hepl");
    app.submit();
    let text = flat(&mut app);
    assert!(text.contains("Did you mean /help?"), "{text}");
    assert_eq!(app.input.text(), "/hepl");
}

#[test]
fn selection_covers_partial_first_and_last_lines() {
    let range = ((1, 4), (3, 2));
    assert!(!selected_cell(0, 0, 1, range));
    assert!(selected_cell(1, 4, 1, range));
    assert!(selected_cell(2, 0, 1, range));
    assert!(selected_cell(3, 1, 1, range));
    assert!(!selected_cell(3, 2, 1, range));
    assert!(!selected_cell(2, 0, 1, ((2, 0), (2, 0))));
}

fn footer_text(app: &App, width: usize) -> String {
    app.footer(width)
        .spans
        .iter()
        .map(|s| s.content.to_string())
        .collect()
}

#[test]
fn footer_diagnostics_match_the_spec_and_distinguish_unknown_from_zero() {
    let mut app = App::new("m".into(), None, 1_000_000, String::new());
    app.set_autocompact(Some(300_000));
    app.context = 133_000;
    app.cache = Some(0.992);
    app.reuse = Some(0.999);
    let text = footer_text(&app, 200);
    assert!(
        text.contains("context 133k/1M · compact 44% · cache 99.2% · reuse 99.9%"),
        "{text}"
    );

    app.cache = Some(0.0);
    app.reuse = Some(0.0);
    let text = footer_text(&app, 200);
    assert!(text.contains("cache 0.0% · reuse 0.0%"), "{text}");

    app.cache = None;
    app.reuse = None;
    let text = footer_text(&app, 200);
    assert!(text.contains("cache - · reuse -"), "{text}");
}

#[test]
fn footer_diagnostics_compact_counts_from_the_autocompact_threshold() {
    let mut app = App::new("m".into(), None, 1_000_000, String::new());
    app.set_autocompact(Some(300_000));
    app.context = 150_000;
    let text = footer_text(&app, 100);
    assert!(text.contains("context 150k/1M"), "{text}");
    assert!(text.contains("compact 50%"), "{text}");

    // off: the limit is the window minus the reserve.
    app.set_autocompact(None);
    app.context = (1_000_000 - compaction::RESERVE_TOKENS) / 2;
    let text = footer_text(&app, 100);
    assert!(text.contains("compact 50%"), "{text}");

    // A threshold above the window is capped at the window minus the reserve.
    let mut app = App::new("m".into(), None, 100_000, String::new());
    app.set_autocompact(Some(300_000));
    let limit = 100_000 - compaction::RESERVE_TOKENS;
    assert_eq!(app.context_limit(), Some(limit));
    app.context = limit;
    let text = footer_text(&app, 100);
    assert!(text.contains("compact 100%"), "{text}");
}

#[test]
fn footer_diagnostics_adapt_to_width_without_overflowing() {
    let mut app = App::new("m".into(), None, 1_000_000, String::new());
    app.set_autocompact(Some(300_000));
    app.context = 133_000;
    app.cache = Some(0.992);
    app.reuse = Some(0.999);
    app.turn = 4;
    let full = footer_text(&app, 160);
    assert!(
        full.contains("context 133k/1M · compact 44% · cache 99.2% · reuse 99.9% · turn 4"),
        "{full}"
    );
    let mid = footer_text(&app, 60);
    assert!(mid.contains("context 133k/1M"), "{mid}");
    assert!(!mid.contains("turn 4"), "{mid}");
    for width in [160, 120, 100, 80, 60, 40, 20] {
        let text = footer_text(&app, width);
        assert!(text.chars().count() <= width, "{width}: {text:?}");
        assert!(text.contains("context "), "{width}: {text:?}");
    }
}

#[test]
fn updating_autocompact_does_not_reset_the_live_window() {
    let mut app = App::new("m".into(), None, 1_000_000, String::new());
    // The meter reported a window that differs from the agent's configured one.
    app.on_event(Event::Meter(crate::runtime::events::Meter {
        context: 0,
        prompt: 0,
        window: 777_000,
        cache: None,
        reuse: None,
        total: crate::llm::provider::Usage::default(),
        cost: None,
        elapsed: Duration::ZERO,
        turn: 1,
    }));
    app.sync_autocompact(&RuntimeSettings {
        model: "m".into(),
        effort: None,
        autocompact: Some(300_000),
        window: 128_000,
        check_interval: 60,
        watch: true,
        react: 10,
        stall: 300,
    });
    assert_eq!(app.autocompact, Some(300_000));
    assert_eq!(app.window, 777_000);
    assert_eq!(app.context_limit(), Some(300_000));
}

#[test]
fn changing_the_threshold_changes_the_percentage_immediately() {
    let mut app = App::new("m".into(), None, 1_000_000, String::new());
    app.context = 150_000;
    app.set_autocompact(Some(300_000));
    assert!(footer_text(&app, 100).contains("compact 50%"));
    app.set_autocompact(Some(600_000));
    assert!(footer_text(&app, 100).contains("compact 25%"));
    app.set_autocompact(None);
    let text = footer_text(&app, 100);
    let expected =
        (150_000_f64 / (1_000_000 - compaction::RESERVE_TOKENS) as f64 * 100.0).round() as u64;
    assert!(text.contains(&format!("compact {expected}%")), "{text}");
}

#[test]
fn compact_above_the_limit_keeps_the_line_bounded() {
    let mut app = App::new("m".into(), None, 1_000_000, String::new());
    app.set_autocompact(Some(300_000));
    app.context = 600_000;
    let text = footer_text(&app, 100);
    assert!(text.contains("compact 200%"), "{text}");
    assert_eq!(text.chars().count(), 100, "{text}");
}

#[test]
fn footer_has_unknown_limit_when_the_window_is_unknown_and_autocompact_is_off() {
    let mut app = App::new("m".into(), None, 0, String::new());
    app.set_autocompact(None);
    app.context = 500;
    assert_eq!(app.context_limit(), None);
    let text = footer_text(&app, 100);
    assert!(text.contains("context 500/?"), "{text}");
    assert!(text.contains("compact -"), "{text}");
    assert!(text.contains("cache -"), "{text}");
    assert!(text.contains("reuse -"), "{text}");
}

#[test]
fn meter_event_updates_cache_and_reuse_diagnostics() {
    let mut app = App::new("m".into(), None, 1_000_000, String::new());
    app.on_event(Event::Meter(crate::runtime::events::Meter {
        context: 133_000,
        prompt: 130_000,
        window: 1_000_000,
        cache: Some(0.992),
        reuse: Some(0.999),
        total: crate::llm::provider::Usage::default(),
        cost: None,
        elapsed: Duration::ZERO,
        turn: 2,
    }));
    assert_eq!(app.context, 133_000);
    assert_eq!(app.cache, Some(0.992));
    assert_eq!(app.reuse, Some(0.999));
    let text = footer_text(&app, 200);
    assert!(text.contains("cache 99.2% · reuse 99.9%"), "{text}");
}

#[test]
fn footer_keeps_the_model_and_the_turn() {
    let mut app = App::new(
        "test-model".into(),
        Some("high".into()),
        1_000_000,
        String::new(),
    );
    app.context = 23_400;
    app.turn = 5;
    let text: String = app
        .footer(100)
        .spans
        .iter()
        .map(|s| s.content.to_string())
        .collect();
    assert!(text.contains("test-model"), "{text}");
    assert!(text.contains("compact 2%"), "{text}");
    assert!(text.contains("turn 5"), "{text}");
}

fn screen_text(terminal: &Terminal<TestBackend>) -> Vec<String> {
    let buffer = terminal.backend().buffer();
    let width = buffer.area.width as usize;
    buffer
        .content
        .chunks(width)
        .map(|row| row.iter().map(|c| c.symbol()).collect::<String>())
        .collect()
}

#[test]
fn renders_the_feed_the_input_and_the_footer() {
    let mut app = App::new("test-model".into(), None, 128_000, String::new());
    app.on_event(Event::Startup {
        tokens: 374,
        model: "test-model".into(),
        session: PathBuf::from("/tmp/session"),
    });
    app.on_event(Event::Text("# Done\n\n- one\n- two".into()));
    app.on_event(Event::TextEnd);
    app.context = 1_200;
    app.turn = 2;
    app.input.set_text("next task");

    let mut terminal = Terminal::new(TestBackend::new(60, 16)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    let screen = rows.join("\n");
    assert!(screen.contains("Done"), "{screen}");
    assert!(screen.contains("- one"), "{screen}");
    assert!(screen.contains("› next task"), "{screen}");
    assert!(screen.contains("test-model"), "{screen}");
    assert!(screen.contains("context 1.2k/128k"), "{screen}");
    assert!(rows.iter().all(|r| r.chars().count() <= 60), "{screen}");
}

#[test]
fn a_large_paste_becomes_a_placeholder_and_expands_on_submit() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    let body = (1..=25)
        .map(|n| format!("line {n}"))
        .collect::<Vec<_>>()
        .join("\n");
    app.paste_text(&body);
    assert!(
        app.input.text().starts_with("[Pasted text #1 +25 lines]"),
        "{:?}",
        app.input.text()
    );
    assert_eq!(app.submit(), Action::Task(format!("{body} ")));
}

#[test]
fn bracketed_paste_with_binary_data_is_skipped() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.on_term(TermEvent::Paste("ok\ntext".into()));
    assert_eq!(app.input.text(), "ok\ntext");
    app.on_term(TermEvent::Paste("bad\0data".into()));
    assert_eq!(app.input.text(), "ok\ntext");
    assert!(app.flash.is_some());
    app.on_term(TermEvent::Paste("\u{1}\u{2}\u{3}\u{4}abc".into()));
    assert_eq!(app.input.text(), "ok\ntext");
}

#[test]
fn question_mark_opens_only_the_keys_and_pages_them() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    assert_eq!(app.on_key(press(KeyCode::Char('?'))), Action::None);
    assert!(app.overlay.is_open());
    let mut terminal = Terminal::new(TestBackend::new(80, 10)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    let screen = screen_text(&terminal).join("\n");
    assert!(screen.contains("ctrl+enter"), "{screen}");
    assert!(!screen.contains("/diff"), "{screen}");
    assert!(
        screen.contains("1/") && screen.contains("↑↓ more · esc close"),
        "{screen}"
    );
    app.on_key(press(KeyCode::Down));
    terminal.draw(|frame| app.render(frame)).unwrap();
    let second = screen_text(&terminal).join("\n");
    assert!(
        second.contains("ctrl+r") && second.contains("2/"),
        "{second}"
    );
    app.on_key(press(KeyCode::Esc));
    assert!(!app.overlay.is_open());
}

#[test]
fn the_footer_shows_the_search_match_counter() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.search = Some(Search {
        query: "old".into(),
        matches: vec![(0, 0), (2, 4)],
        at: 1,
    });
    let text: String = app
        .footer(120)
        .spans
        .iter()
        .map(|s| s.content.to_string())
        .collect();
    assert!(
        text.contains("2 of 2 · enter/n older · N newer · esc close"),
        "{text}"
    );
}

#[test]
fn mouse_capture_toggles() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.input.set_text("/mouse");
    assert_eq!(app.submit(), Action::Mouse(false));
    app.input.set_text("/mouse");
    assert_eq!(app.submit(), Action::Mouse(true));
}

#[test]
fn a_command_typed_during_a_turn_returns_to_the_input() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.begin_turn("busy");
    app.input.set_text("/resume");
    app.submit();
    assert!(app.next_request().is_none());
    assert_eq!(app.input.text(), "/resume");
    assert!(app.flash.is_some());
}

#[test]
fn alt_up_and_down_jump_between_my_messages() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    for n in 1..=6 {
        app.feed.push(Item::User(format!("message {n}")));
        app.feed.push(Item::Assistant {
            text: format!("answer {n}"),
            done: true,
        });
        app.feed.push(Item::Receipt {
            receipt: Receipt::Success,
            elapsed: std::time::Duration::ZERO,
        });
    }
    let mut terminal = Terminal::new(TestBackend::new(50, 8)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    assert_eq!(
        app.on_key(KeyEvent::new(KeyCode::Up, KeyModifiers::ALT)),
        Action::None
    );
    assert!(app.scroll > 0, "it scrolled up to an earlier message");
    terminal.draw(|frame| app.render(frame)).unwrap();
    let top = app.view_start;
    assert!(
        app.feed.user_marks().contains(&top),
        "the message is at the top"
    );
    let rows = screen_text(&terminal);
    let feed_bottom = rows[app.feed_area.height as usize - 1].clone();
    assert!(feed_bottom.contains("newer lines"), "{feed_bottom}");
    let buffer = terminal.backend().buffer();
    let highlighted = buffer
        .cell(ratatui::layout::Position {
            x: 5,
            y: app.feed_area.y,
        })
        .is_some_and(|cell| cell.modifier.contains(ratatui::style::Modifier::REVERSED));
    assert!(highlighted, "the message jumped to is highlighted");
    for _ in 0..10 {
        app.on_key(KeyEvent::new(KeyCode::Up, KeyModifiers::ALT));
    }
    terminal.draw(|frame| app.render(frame)).unwrap();
    assert!(app.feed.user_marks().contains(&app.view_start));
    assert_eq!(
        app.on_key(KeyEvent::new(KeyCode::Down, KeyModifiers::ALT)),
        Action::None
    );
}

#[test]
fn a_jump_highlights_the_message_even_when_the_whole_feed_fits() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    for n in 1..=2 {
        app.feed.push(Item::User(format!("short {n}")));
        app.feed.push(Item::Assistant {
            text: format!("reply {n}"),
            done: true,
        });
    }
    let mut terminal = Terminal::new(TestBackend::new(60, 20)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    assert_eq!(
        app.on_key(KeyEvent::new(KeyCode::Down, KeyModifiers::ALT)),
        Action::None
    );
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(rows.iter().any(|row| row.contains("short 2")), "{rows:?}");
    let buffer = terminal.backend().buffer();
    let band = app.feed.user_band_at(1).expect("the second message band");
    let highlighted = buffer
        .cell(ratatui::layout::Position {
            x: 5,
            y: (app.feed_area.y as usize + app.view_pad + band.0) as u16,
        })
        .is_some_and(|cell| cell.modifier.contains(ratatui::style::Modifier::REVERSED));
    assert!(
        highlighted,
        "the jumped-to band is highlighted without scrolling"
    );
}

#[test]
fn canceling_a_picker_removes_the_command_echo() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.input.set_text("/model");
    assert_eq!(app.submit(), Action::None);
    assert_eq!(app.next_request(), Some(Request::ListModels));
    assert!(flat(&mut app).contains("› /model"));
    app.open_model_picker(&["a".into(), "b".into()]);
    assert_eq!(app.on_key(press(KeyCode::Esc)), Action::None);
    assert!(!app.overlay.is_open());
    assert!(!flat(&mut app).contains("› /model"), "{}", flat(&mut app));

    app.input.set_text("/model");
    app.submit();
    assert_eq!(app.next_request(), Some(Request::ListModels));
    app.open_model_picker(&["a".into(), "b".into()]);
    assert_eq!(app.on_key(press(KeyCode::Enter)), Action::None);
    assert_eq!(app.next_request(), Some(Request::SetModel("a".into())));
    assert!(
        flat(&mut app).contains("› /model"),
        "choosing keeps the echo"
    );

    app.input.set_text("/effort");
    app.submit();
    assert!(app.overlay.is_open());
    app.on_key(press(KeyCode::Esc));
    assert!(!flat(&mut app).contains("› /effort"), "{}", flat(&mut app));

    app.input.set_text("/rename");
    app.submit();
    assert!(app.overlay.is_open());
    app.on_key(press(KeyCode::Esc));
    assert!(!flat(&mut app).contains("› /rename"), "{}", flat(&mut app));
}

#[test]
fn a_busy_turn_shows_the_activity_and_the_queue() {
    let mut app = App::new("m".into(), None, 128_000, String::new());
    app.begin_turn("first");
    app.phase = Phase::Running {
        command: "cargo test".into(),
        started: Instant::now(),
    };
    app.queue.push_back("second".into());
    app.feed.start_tool(1, "cargo test".into(), None, false);
    let mut terminal = Terminal::new(TestBackend::new(70, 18)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    let screen = screen_text(&terminal).join("\n");
    assert!(screen.contains("Running"), "{screen}");
    assert!(screen.contains("ctrl+enter steers"), "{screen}");
    assert!(screen.contains("esc to interrupt"), "{screen}");
}

#[test]
fn a_running_tool_without_output_has_no_empty_rows_under_it() {
    let mut app = App::new("m".into(), None, 128_000, String::new());
    app.begin_turn("go");
    app.phase = Phase::Running {
        command: "wait job 1".into(),
        started: Instant::now(),
    };
    app.feed.start_tool(1, "wait job 1".into(), None, false);
    let mut terminal = Terminal::new(TestBackend::new(70, 20)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    let header = rows
        .iter()
        .position(|row| row.contains("Running 1 shell command"))
        .expect("the running summary");
    assert!(
        rows[header + 1].contains('┆'),
        "the marker follows the running summary with no blank rows: {rows:#?}"
    );
}

#[test]
fn slash_commands_are_handled_in_place() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.feed.push(Item::User("old".into()));
    app.input.set_text("/clear");
    assert_eq!(app.submit(), Action::None);
    assert_eq!(
        app.next_request(),
        Some(Request::New),
        "/clear starts a new session"
    );

    app.input.set_text("/help");
    assert_eq!(app.submit(), Action::None);
    let text: String = app
        .feed
        .lines(80)
        .iter()
        .map(LogLine::plain)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        text.contains("Conversation") && text.contains("/diff"),
        "{text}"
    );
    assert!(text.contains("Keys") && text.contains("ctrl+r"), "{text}");

    app.input.set_text("/nope");
    assert_eq!(app.submit(), Action::None);
    let text: String = app
        .feed
        .lines(60)
        .iter()
        .map(LogLine::plain)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("No command /nope"), "{text}");

    app.input.set_text("/quit");
    assert_eq!(app.submit(), Action::Quit);
    app.input.set_text("  ");
    assert_eq!(app.submit(), Action::None);
}

#[test]
fn a_submit_during_a_turn_is_queued() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.begin_turn("first");
    app.input.set_text("second");
    assert_eq!(app.submit(), Action::None);
    assert_eq!(app.queue.labels(1), ["second"]);
    assert!(app.input.is_blank());
}

#[test]
fn ctrl_enter_during_a_turn_steers_one_oldest_message_fifo() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.begin_turn("first");
    app.queue.push_back("older".into());
    app.input.set_text("newer");
    let steer = KeyEvent::new(KeyCode::Enter, KeyModifiers::CONTROL);
    match app.on_key(steer) {
        Action::Steer(message) => assert_eq!(message.label, "older"),
        other => panic!("expected steering the older message, got {other:?}"),
    }
    assert!(app.input.is_blank());
    assert_eq!(app.queue.labels(1), ["newer"]);

    match app.on_key(steer) {
        Action::Steer(message) => assert_eq!(message.label, "newer"),
        other => panic!("expected steering the queued message, got {other:?}"),
    }
    assert!(app.queue.len() == 0);
    assert_eq!(app.on_key(steer), Action::None);
    assert!(app.queue.len() == 0);
}

#[test]
fn ctrl_enter_with_only_a_draft_sends_it_immediately() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.begin_turn("first");
    app.input.set_text("now");
    let steer = KeyEvent::new(KeyCode::Enter, KeyModifiers::CONTROL);
    match app.on_key(steer) {
        Action::Steer(message) => assert_eq!(message.label, "now"),
        other => panic!("expected steering the draft, got {other:?}"),
    }
    assert!(app.input.is_blank());
    assert!(app.queue.len() == 0);
}

#[test]
fn ctrl_enter_when_idle_still_submits_like_enter() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.input.set_text("hello");
    let steer = KeyEvent::new(KeyCode::Enter, KeyModifiers::CONTROL);
    assert_eq!(app.on_key(steer), Action::Task("hello".into()));
}

#[test]
fn enter_runs_a_command_from_the_menu() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.input.set_text("/exi");
    app.input.col = 4;
    app.refresh_menu();
    assert_eq!(app.on_key(press(KeyCode::Enter)), Action::Quit);

    let mut app = App::new("m".into(), None, 1000, String::new());
    app.input.set_text("/rename");
    app.refresh_menu();
    assert_eq!(app.on_key(press(KeyCode::Enter)), Action::None);
    assert_eq!(app.input.text(), "/rename ");
}

#[test]
fn a_selection_is_highlighted_in_the_feed() {
    use ratatui::style::Modifier;
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.feed.push(Item::User("selected text".into()));
    let mut terminal = Terminal::new(TestBackend::new(40, 10)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    // row 0 of the feed is the user line: "› selected text"
    app.selection = Some(Selection {
        anchor: (0, 2),
        head: (0, 8),
    });
    terminal.draw(|frame| app.render(frame)).unwrap();
    let buffer = terminal.backend().buffer();
    let y = (app.feed_area.y as usize + app.view_pad) as u16;
    let reversed = buffer
        .cell(ratatui::layout::Position { x: 2, y })
        .is_some_and(|c| c.modifier.contains(Modifier::REVERSED));
    assert!(reversed, "the selected cells must be reversed");
    let plain = buffer.cell(ratatui::layout::Position { x: 12, y });
    assert!(plain.is_some_and(|c| !c.modifier.contains(Modifier::REVERSED)));
}

#[test]
fn scrolling_is_clamped_to_the_feed() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.scroll_up(5);
    assert_eq!(app.scroll, 5);
    app.scroll_down(9);
    assert_eq!(app.scroll, 0);
}

fn press(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn ctrl(code: char) -> KeyEvent {
    KeyEvent::new(KeyCode::Char(code), KeyModifiers::CONTROL)
}

fn sample_meta(id: &str, title: &str) -> Meta {
    Meta {
        id: id.into(),
        cwd: PathBuf::from("/work"),
        title: title.into(),
        model: "model".into(),
        created: 10,
        updated: 20,
        turns: 3,
        context: 500,
        usage: Default::default(),
        transcript_sha: String::new(),
        transcript_edit_pending: false,
        ..Default::default()
    }
}

fn flat(app: &mut App) -> String {
    app.feed
        .lines(80)
        .iter()
        .map(LogLine::plain)
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn replays_a_history_without_the_meter() {
    use serde_json::json;
    let mut app = App::new("m".into(), None, 1000, String::new());
    let history = vec![
        Msg {
            role: Role::User,
            blocks: vec![
                MsgBlock::Text(
                    "<project_context>\nhidden project data\n</project_context>\n".into(),
                ),
                MsgBlock::Text("do it".into()),
            ],
        },
        Msg {
            role: Role::Assistant,
            blocks: vec![
                MsgBlock::Thinking(json!({"type": "thinking", "thinking": "pondering"})),
                MsgBlock::Text("looking".into()),
                MsgBlock::ToolUse {
                    id: "tu_1".into(),
                    name: "bash".into(),
                    input: json!({"command": "ls -l"}),
                },
            ],
        },
        Msg {
            role: Role::User,
            blocks: vec![
                MsgBlock::ToolResult {
                    id: "tu_1".into(),
                    n: 1,
                    content: "#1 exit=0 0.2s\nfile.txt".into(),
                    is_error: false,
                },
                MsgBlock::Text("[meter] context 120/128k".into()),
            ],
        },
        Msg {
            role: Role::Assistant,
            blocks: vec![MsgBlock::Text("done".into())],
        },
    ];
    app.replay(&history);
    let text = flat(&mut app);
    assert!(text.contains("do it"), "{text}");
    assert!(!text.contains("<project_context>"), "{text}");
    assert!(!text.contains("hidden project data"), "{text}");
    assert!(text.contains("looking"), "{text}");
    assert!(text.contains("pondered"), "{text}");
    assert!(text.contains("$ ls -l"), "{text}");
    assert!(text.contains("0.2s"), "{text}");
    assert!(text.contains("file.txt"), "{text}");
    assert!(text.contains("done"), "{text}");
    assert!(!text.contains("[meter]"), "{text}");
    assert!(text.contains("╰─ ✓ Done"), "{text}");
}

#[test]
fn session_commands_become_requests() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    for (command, request) in [
        ("/new", Request::New),
        ("/fork", Request::Fork),
        ("/branch", Request::Fork),
        ("/rename a title", Request::RenameCurrent("a title".into())),
        ("/restart", Request::Restart),
    ] {
        app.input.set_text(command);
        assert_eq!(app.submit(), Action::None);
        assert_eq!(app.next_request(), Some(request.clone()), "{command}");
    }

    app.input.set_text("/resume");
    app.submit();
    assert!(app.overlay.is_open());

    app.begin_turn("busy");
    app.input.set_text("/new");
    app.submit();
    assert!(app.next_request().is_none(), "a turn is running");

    app.input.set_text("/restart");
    app.submit();
    assert!(app.next_request().is_none(), "/restart waits for the turn");
    assert_eq!(
        app.input.text(),
        "/restart",
        "the command goes back to the input"
    );
    assert!(!app.wants_restart());
}

#[test]
fn restart_refuses_extra_arguments_and_runs_when_idle() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.input.set_text("/restart now");
    assert_eq!(app.submit(), Action::None);
    assert!(app.next_request().is_none());
    assert!(flat(&mut app).contains("Use /restart without arguments"));

    app.input.set_text("/restart");
    assert_eq!(app.submit(), Action::None);
    assert_eq!(app.next_request(), Some(Request::Restart));

    app.begin_shell("sleep 1");
    app.input.set_text("/restart");
    assert_eq!(app.submit(), Action::None);
    assert!(
        app.next_request().is_none(),
        "/restart waits for a shell command"
    );
    assert_eq!(app.input.text(), "/restart");
}

#[test]
fn ctrl_r_searches_what_was_sent() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.history.push("earlier message");
    assert_eq!(app.on_key(ctrl('r')), Action::None);
    assert!(matches!(app.overlay, Overlay::Select(_)));
    assert_eq!(app.on_key(press(KeyCode::Enter)), Action::None);
    assert_eq!(
        app.next_request(),
        Some(Request::InsertText("earlier message".into()))
    );
}

#[test]
fn esc_twice_on_an_empty_input_asks_to_rewind() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    assert_eq!(app.on_key(press(KeyCode::Esc)), Action::None);
    assert_eq!(app.on_key(press(KeyCode::Esc)), Action::None);
    assert_eq!(app.next_request(), Some(Request::ListTurns));
}

#[test]
fn ctrl_g_and_ctrl_x_ctrl_e_edit_the_input() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.input.set_text("a draft");
    assert_eq!(app.on_key(ctrl('g')), Action::EditInput("a draft".into()));
    assert_eq!(app.on_key(ctrl('x')), Action::None);
    assert_eq!(app.on_key(ctrl('e')), Action::EditInput("a draft".into()));
}

#[test]
fn alt_p_asks_for_the_models() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    assert_eq!(
        app.on_key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::ALT)),
        Action::None
    );
    assert_eq!(app.next_request(), Some(Request::ListModels));
}

#[test]
fn loading_a_session_resets_the_feed_and_the_footer() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.feed.push(Item::User("old".into()));
    let meta = sample_meta("s2", "a title");
    let history = vec![Msg::user_text("fresh start")];
    app.load(Path::new("/sessions/s2"), &meta, &history);
    assert_eq!(app.context, meta.context);
    assert_eq!(app.turn, meta.turns);
    assert_eq!(app.title, "a title");
    assert_eq!(app.current_session, PathBuf::from("/sessions/s2"));
    let text = flat(&mut app);
    assert!(text.contains("fresh start"), "{text}");
    assert!(!text.contains("old"), "{text}");
}

#[test]
fn step_c_commands_queue_requests_and_warn_on_bad_effort() {
    let mut app = App::new("m".into(), Some("high".into()), 1000, String::new());
    app.input.set_text("/model");
    assert_eq!(app.submit(), Action::None);
    assert_eq!(app.next_request(), Some(Request::ListModels));

    app.input.set_text("/model gpt-5");
    assert_eq!(app.submit(), Action::None);
    assert_eq!(app.next_request(), Some(Request::SetModel("gpt-5".into())));

    app.input.set_text("/effort xhigh");
    assert_eq!(app.submit(), Action::None);
    assert_eq!(app.next_request(), Some(Request::SetEffort("xhigh".into())));

    app.input.set_text("/effort huge");
    assert_eq!(app.submit(), Action::None);
    assert!(app.next_request().is_none());
    let text = flat(&mut app);
    assert!(
        text.contains("m takes the effort low, medium, high, xhigh or max"),
        "{text}"
    );

    app.input.set_text("/context");
    assert_eq!(app.submit(), Action::None);
    assert_eq!(app.next_request(), Some(Request::EditContext));

    app.begin_turn("busy");
    for command in ["/model gpt", "/effort low", "/context", "/undo"] {
        app.input.set_text(command);
        assert_eq!(app.submit(), Action::None);
        assert!(
            app.next_request().is_none(),
            "{command} must wait for the turn"
        );
    }
}

#[test]
fn copy_collects_replies_and_validates_its_argument() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.input.set_text("/copy");
    app.submit();
    assert!(flat(&mut app).contains("No reply to copy yet."));

    let first = "first:\n```rust\nfn a() {}\n```\n```py\nprint(1)\n```";
    app.on_event(Event::Text(first.into()));
    app.on_event(Event::TextEnd);
    app.on_event(Event::Text("second answer".into()));
    app.on_event(Event::TextEnd);
    assert_eq!(
        app.replies,
        [first.to_string(), "second answer".to_string()]
    );

    app.input.set_text("/copy nope");
    app.submit();
    assert!(flat(&mut app).contains("Use /copy, /copy N"));

    app.input.set_text("/copy 3");
    app.submit();
    assert!(
        flat(&mut app).contains("There are 2 replies to copy from."),
        "{}",
        flat(&mut app)
    );

    app.input.set_text("/copy code");
    app.submit();
    assert!(flat(&mut app).contains("No code block in the model's last reply."));
    app.input.set_text("/copy code 2");
    app.submit();
    assert!(
        matches!(app.overlay, Overlay::Select(_)),
        "two code blocks open a picker"
    );

    app.replay(&[Msg {
        role: Role::Assistant,
        blocks: vec![MsgBlock::Text("old reply".into())],
    }]);
    assert_eq!(app.replies, ["old reply"]);
    app.input.set_text("/copy 2");
    app.submit();
    assert!(flat(&mut app).contains("There is 1 reply to copy from."));
}

#[test]
fn status_shows_the_model_context_and_session() {
    let mut app = App::new(
        "m".into(),
        Some("high".into()),
        1_000_000,
        "api.test".into(),
    );
    app.set_provider("openai");
    app.set_autocompact(Some(300_000));
    app.context = 150_000;
    app.turn = 3;
    app.current_session = PathBuf::from("/tmp/rhand-status-session");
    app.cwd = PathBuf::from("/tmp");
    app.input.set_text("/status");
    app.submit();
    let text = flat(&mut app);
    assert!(
        text.contains("Model") && text.contains("m · high · openai"),
        "{text}"
    );
    assert!(
        text.contains("150000 tokens · 50% of limit 300000 · window 1000000"),
        "{text}"
    );
    assert!(text.contains("/tmp/rhand-status-session"), "{text}");
    assert!(text.contains("Turns") && text.contains("3"), "{text}");
    assert!(text.contains("Snapshots"), "{text}");
}

#[test]
fn autocompact_command_parses_budgets_and_off_and_shows_the_current_setting() {
    let mut app = App::new("m".into(), None, 1_000_000, String::new());
    app.set_autocompact(Some(300_000));
    app.input.set_text("/autocompact");
    assert_eq!(app.submit(), Action::None);
    let text = flat(&mut app);
    assert!(text.contains("Autocompact: 300000 tokens"), "{text}");
    assert!(text.contains("context window 1000000"), "{text}");

    app.input.set_text("/autocompact 300k");
    assert_eq!(app.submit(), Action::None);
    assert_eq!(
        app.next_request(),
        Some(Request::SetAutocompact(Some(300_000)))
    );

    app.input.set_text("/autocompact 1m");
    assert_eq!(app.submit(), Action::None);
    assert_eq!(
        app.next_request(),
        Some(Request::SetAutocompact(Some(1_000_000)))
    );

    app.input.set_text("/autocompact off");
    assert_eq!(app.submit(), Action::None);
    assert_eq!(app.next_request(), Some(Request::SetAutocompact(None)));

    app.input.set_text("/autocompact nope");
    assert_eq!(app.submit(), Action::None);
    assert!(app.next_request().is_none());
    assert!(flat(&mut app).contains("Use /autocompact 300k"));

    app.begin_turn("busy");
    app.input.set_text("/autocompact 300k");
    assert_eq!(app.submit(), Action::None);
    assert!(app.next_request().is_none());
}

#[test]
fn diff_and_undo_without_a_checkpoint_say_so() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.current_session = PathBuf::from("/tmp/rhand-no-checkpoints");
    app.cwd = PathBuf::from("/tmp");
    app.input.set_text("/diff");
    app.submit();
    assert!(flat(&mut app).contains("Nothing to compare with yet"));

    app.input.set_text("/undo");
    app.submit();
    assert!(flat(&mut app).contains("Nothing to undo in this session."));
}

#[test]
fn tool_start_clears_the_live_tail() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.on_event(Event::ToolStart {
        n: 1,
        command: "echo old".into(),
        description: None,
        detach: false,
    });
    app.on_event(Event::ToolOutput {
        n: 1,
        output: "old output".into(),
    });
    assert_eq!(app.live_tail, "old output");
    app.on_event(Event::ToolStart {
        n: 2,
        command: "echo new".into(),
        description: None,
        detach: false,
    });
    assert!(app.live_tail.is_empty(), "{}", app.live_tail);
}

#[test]
fn the_running_line_shows_quiet_and_suspicious_watch_state() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.set_watch(true, 10, 300);
    app.begin_turn("go");
    app.on_event(Event::ToolStart {
        n: 1,
        command: "sleep 60".into(),
        description: Some("wait".into()),
        detach: false,
    });
    app.turn_start = Some(Instant::now() - Duration::from_secs(192));
    app.phase = Phase::Running {
        command: "sleep 60".into(),
        started: Instant::now() - Duration::from_secs(192),
    };
    app.on_event(Event::Watch {
        n: 1,
        quiet: Duration::from_secs(80),
        armed: Some((WatchKind::Failure, Duration::from_secs(3))),
    });
    let lines: Vec<String> = app
        .activity(100)
        .iter()
        .map(|line| {
            line.spans
                .iter()
                .map(|span| span.content.as_ref())
                .collect::<String>()
        })
        .collect();
    assert!(lines[0].contains("Running"), "{}", lines[0]);
    assert!(lines[0].contains("3m 12s"), "{}", lines[0]);
    assert!(lines[0].contains(" · quiet 1m 20s / 5m"), "{}", lines[0]);
    assert!(
        lines[0].contains(" · suspicious: failure, 7s"),
        "{}",
        lines[0]
    );
    assert!(lines[0].contains(" · esc to interrupt"), "{}", lines[0]);
    assert!(!lines[0].contains("check in"), "{}", lines[0]);
    let feed = flat(&mut app);
    assert!(!feed.contains("suspicious"), "{feed}");
}

#[test]
fn new_output_clears_the_suspicious_timer_and_quiet_counter() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.set_watch(true, 10, 300);
    app.begin_turn("go");
    app.on_event(Event::ToolStart {
        n: 1,
        command: "sleep 60".into(),
        description: Some("wait".into()),
        detach: false,
    });
    app.on_event(Event::Watch {
        n: 1,
        quiet: Duration::from_secs(10),
        armed: Some((WatchKind::Input, Duration::from_secs(1))),
    });
    app.on_event(Event::ToolOutput {
        n: 1,
        output: "continued".into(),
    });
    let lines: Vec<String> = app
        .activity(100)
        .iter()
        .map(|line| {
            line.spans
                .iter()
                .map(|span| span.content.as_ref())
                .collect::<String>()
        })
        .collect();
    assert!(!lines[0].contains("suspicious"), "{}", lines[0]);
    assert!(lines[0].contains(" · quiet 0s / 5m"), "{}", lines[0]);
}

#[test]
fn the_running_command_shows_the_countdown_to_the_next_check() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.set_check_interval(60);
    app.phase = Phase::Running {
        command: "echo hello".into(),
        started: Instant::now() - Duration::from_secs(24),
    };
    let lines: Vec<String> = app
        .activity(80)
        .iter()
        .map(|line| {
            line.spans
                .iter()
                .map(|span| span.content.as_ref())
                .collect::<String>()
        })
        .collect();
    assert!(lines[0].contains("Running"), "{}", lines[0]);
    assert!(
        lines[0].contains(" · check in 36s · esc to interrupt"),
        "{}",
        lines[0]
    );
    assert!(lines[1].contains("$ echo hello · 24s"), "{}", lines[1]);
    assert!(!lines[1].contains("check in"), "{}", lines[1]);

    app.phase = Phase::Running {
        command: "echo hello".into(),
        started: Instant::now() - Duration::from_secs(90),
    };
    let lines: Vec<String> = app
        .activity(80)
        .iter()
        .map(|line| {
            line.spans
                .iter()
                .map(|span| span.content.as_ref())
                .collect::<String>()
        })
        .collect();
    assert!(
        lines[0].contains(" · check in 0s · esc to interrupt"),
        "{}",
        lines[0]
    );
    assert!(!lines[1].contains("check in"), "{}", lines[1]);
}

#[test]
fn a_harness_turn_shows_notes_and_the_user_message_together() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.begin_harness_turn(&HarnessTurn {
        notes: "[harness] job 1 output:\nhello".into(),
        user: Some("look at it".into()),
    });
    let text = flat(&mut app);
    assert!(text.contains("⚙ [harness] job 1 output:"), "{text}");
    assert!(text.contains("› look at it"), "{text}");
    assert!(!text.contains("› [harness]"), "{text}");
}

#[test]
fn resuming_in_another_project_applies_all_agent_settings_and_resets_the_window() {
    use crate::agent::Agent;
    use crate::runtime::events::Null;

    let bin = TempBin::new("resume-settings");
    let root = &bin.dir;
    let global = root.join("config.toml");
    std::fs::write(
        &global,
        "provider = \"anthropic\"\nmodel = \"global-model\"\napi_key = \"k\"\n",
    )
    .unwrap();
    let start = root.join("start");
    std::fs::create_dir_all(&start).unwrap();
    let project = root.join("project");
    std::fs::create_dir_all(project.join(".rhand")).unwrap();
    std::fs::write(
        project.join(".rhand/config.toml"),
        "model = \"project-model\"\neffort = \"low\"\nautocompact = 300000\n\
         context_window = 250000\ncheck_interval = 7\nwatch = false\nreact = 4\nstall = 90\n",
    )
    .unwrap();
    #[allow(deprecated)]
    rustls::crypto::ring::default_provider()
        .install_default()
        .ok();
    let (start_session, _) =
        crate::session::Session::create_in(&root.join("state"), &start, "global-model").unwrap();
    let (target_session, mut meta) =
        crate::session::Session::create_in(&root.join("state"), &project, "test-model").unwrap();
    // Let the folder's layer choose the model instead of the session's own choice.
    meta.model.clear();
    crate::session::save_meta(&target_session.dir, &meta).unwrap();
    let session_dir = target_session.dir.clone();
    let cfg = crate::config::load(Some(global.clone()), None, None).unwrap();
    let source = crate::config::Source {
        path: Some(global),
        provider: None,
        model: None,
        remembered: Default::default(),
    };
    let mut agent = Agent::new(
        cfg,
        Some(source),
        reqwest::Client::new(),
        start_session,
        start,
        Box::new(Null),
    )
    .unwrap();
    let mut app = App::new(
        "old-model".into(),
        Some("high".into()),
        1_000_000,
        String::new(),
    );
    app.set_autocompact(Some(100));
    app.set_check_interval(60);
    app.set_watch(true, 10, 300);

    agent.open_session(&session_dir).unwrap();
    crate::ui::tui::apply_agent_settings(&mut app, &agent);

    assert_eq!(app.model, "project-model");
    assert_eq!(app.effort.as_deref(), Some("low"));
    assert_eq!(app.autocompact, Some(300_000));
    assert_eq!(app.window, 250_000);
    assert_eq!(app.check_interval, 7);
    assert!(!app.watch);
    assert_eq!(app.react, 4);
    assert_eq!(app.stall, 90);
    let expected = crate::agent::RuntimeSettings {
        model: "project-model".into(),
        effort: Some("low".into()),
        autocompact: Some(300_000),
        window: 250_000,
        check_interval: 7,
        watch: false,
        react: 4,
        stall: 90,
    };
    assert_eq!(agent.settings(), expected);
}

fn tool_done(n: u32, exit: Option<i32>, output: &str) -> crate::runtime::events::ToolResult {
    crate::runtime::events::ToolResult {
        n,
        head: format!("[exit {}, 0.2s]", exit.unwrap_or(0)),
        exit,
        timed_out: false,
        cancelled: false,
        elapsed: Duration::from_millis(200),
        output: output.into(),
        full: None,
        error: None,
        forget: None,
        job: None,
    }
}

#[test]
fn live_grim_screenshot_gets_a_clickable_zoomable_thumbnail_without_repeats() {
    let bin = TempBin::new("grim-live");
    let shot = bin.dir.join("zen_shot.png");
    std::fs::write(&shot, png_bytes(16, 9, [255, 0, 0, 255])).unwrap();
    let shot_text = shot.to_string_lossy().into_owned();
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.set_cwd(&bin.dir);
    app.begin_turn("take a screenshot");
    let capture = format!(
        "set -e\nniri msg action focus-workspace 1\nsleep 0.8\ngrim -o HDMI-A-3 {shot_text}\nniri msg action focus-workspace 2\npython3 -c \"from PIL import Image; im=Image.open('{shot_text}'); print(im.size)\""
    );
    app.on_event(Event::ToolStart {
        n: 1,
        command: capture,
        description: Some("Capture Zen Browser workspace screenshot".into()),
        detach: false,
    });
    app.on_event(Event::ToolDone(tool_done(1, Some(0), "(16, 9)")));
    let ocr = format!(
        "tesseract --list-langs 2>&1; echo ---; tesseract {shot_text} stdout -l rus+eng --psm 3 2>/dev/null | head -80"
    );
    app.on_event(Event::ToolStart {
        n: 2,
        command: ocr,
        description: Some("OCR the Zen Browser screenshot".into()),
        detach: false,
    });
    app.on_event(Event::ToolDone(tool_done(2, Some(0), "text")));
    assert_eq!(
        app.feed.images().len(),
        1,
        "one screenshot, no repeated thumbnails"
    );

    let mut terminal = Terminal::new(TestBackend::new(90, 36)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(rows.iter().any(|row| row.contains('▀')), "{rows:#?}");
    assert_eq!(app.image_hits.len(), 1);
    let (column, row) = app.image_hits[0].center();
    app.on_mouse(mouse(MouseEventKind::Down(MouseButton::Left), column, row));
    assert!(matches!(app.overlay, Overlay::Image(_)));
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(
        rows.iter().any(|row| row.contains("Image 1/1")),
        "{rows:#?}"
    );
    assert_eq!(app.on_key(press(KeyCode::Char('+'))), Action::None);
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(rows.iter().any(|row| row.contains("125%")), "{rows:#?}");
    assert_eq!(app.on_key(press(KeyCode::Esc)), Action::None);
    assert!(!app.overlay.is_open());
}

#[test]
fn resuming_an_existing_session_shows_the_grim_thumbnail_and_opens_the_viewer() {
    let bin = TempBin::new("grim-resume");
    let session_dir = bin.dir.join("session");
    std::fs::create_dir_all(&session_dir).unwrap();
    let shot = bin.dir.join("zen_shot.png");
    std::fs::write(&shot, png_bytes(16, 9, [0, 128, 255, 255])).unwrap();
    let shot_text = shot.to_string_lossy().into_owned();
    let capture = format!(
        "set -e\nniri msg action focus-workspace 1\nsleep 0.8\ngrim -o HDMI-A-3 {shot_text}\nniri msg action focus-workspace 2\npython3 -c \"from PIL import Image; im=Image.open('{shot_text}'); print(im.size)\""
    );
    let ocr = format!(
        "tesseract --list-langs 2>&1; echo ---; tesseract {shot_text} stdout -l rus+eng --psm 3 2>/dev/null | head -80"
    );
    let history = vec![
        Msg::user_text("what is on the screenshot?"),
        Msg {
            role: Role::Assistant,
            blocks: vec![
                MsgBlock::Text("Taking a screenshot".into()),
                MsgBlock::ToolUse {
                    id: "call_grim".into(),
                    name: "bash".into(),
                    input: serde_json::json!({
                        "command": capture,
                        "description": "Capture Zen Browser workspace screenshot"
                    }),
                },
            ],
        },
        Msg {
            role: Role::User,
            blocks: vec![MsgBlock::ToolResult {
                id: "call_grim".into(),
                n: 8,
                content: "(16, 9)\n[exit 0, 1.4s]".into(),
                is_error: false,
            }],
        },
        Msg {
            role: Role::Assistant,
            blocks: vec![MsgBlock::ToolUse {
                id: "call_ocr".into(),
                name: "bash".into(),
                input: serde_json::json!({
                    "command": ocr,
                    "description": "OCR the Zen Browser screenshot"
                }),
            }],
        },
        Msg {
            role: Role::User,
            blocks: vec![MsgBlock::ToolResult {
                id: "call_ocr".into(),
                n: 9,
                content: "List of available languages\n[exit 0, 2.6s]".into(),
                is_error: false,
            }],
        },
    ];
    crate::session::save_transcript(&session_dir, &history).unwrap();
    let transcript_path = session_dir.join(crate::session::TRANSCRIPT_FILE);
    let before = std::fs::read(&transcript_path).unwrap();
    let loaded = crate::session::load_transcript(&session_dir).unwrap();
    assert!(
        !loaded.iter().any(|msg| msg
            .blocks
            .iter()
            .any(|b| matches!(b, MsgBlock::Image { .. }))),
        "the provider history stays text only"
    );
    let mut meta = sample_meta("resume-grim", "screenshot");
    meta.cwd = bin.dir.clone();
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.set_cwd(&bin.dir);
    app.load(&session_dir, &meta, &loaded);
    assert_eq!(
        std::fs::read(&transcript_path).unwrap(),
        before,
        "loading and replaying never rewrites the session"
    );
    assert_eq!(
        app.feed.images().len(),
        1,
        "no duplicate image for the OCR call"
    );

    let mut terminal = Terminal::new(TestBackend::new(90, 36)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(rows.iter().any(|row| row.contains('▀')), "{rows:#?}");
    assert_eq!(app.image_hits.len(), 1);
    let (column, row) = app.image_hits[0].center();
    app.on_mouse(mouse(MouseEventKind::Down(MouseButton::Left), column, row));
    assert!(matches!(app.overlay, Overlay::Image(_)));
    terminal.draw(|frame| app.render(frame)).unwrap();
    let rows = screen_text(&terminal);
    assert!(
        rows.iter().any(|row| row.contains("Image 1/1")),
        "{rows:#?}"
    );
    assert_eq!(app.on_key(press(KeyCode::Esc)), Action::None);
    assert!(!app.overlay.is_open());
}

#[test]
fn explicit_bash_image_argument_shows_a_local_image_once() {
    let bin = TempBin::new("explicit-image");
    let shot = bin.dir.join("shot.png");
    std::fs::write(&shot, png_bytes(10, 10, [0, 255, 0, 255])).unwrap();
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.set_cwd(&bin.dir);
    app.begin_turn("show the screenshot");
    for n in [1, 2] {
        app.on_event(Event::ToolImage {
            n,
            path: shot.to_string_lossy().into_owned(),
        });
        app.on_event(Event::ToolStart {
            n,
            command: "echo saved".into(),
            description: Some("Save screenshot".into()),
            detach: false,
        });
        app.on_event(Event::ToolDone(tool_done(n, Some(0), "saved")));
    }
    assert_eq!(app.feed.images().len(), 1);
    let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    assert_eq!(app.image_hits.len(), 1);

    let mut resumed = App::new("m".into(), None, 1000, String::new());
    resumed.set_cwd(&bin.dir);
    resumed.replay(&[
        Msg {
            role: Role::Assistant,
            blocks: vec![MsgBlock::ToolUse {
                id: "call_show".into(),
                name: "bash".into(),
                input: serde_json::json!({
                    "command": "echo saved",
                    "description": "Show screenshot",
                    "image": shot.to_string_lossy()
                }),
            }],
        },
        Msg {
            role: Role::User,
            blocks: vec![MsgBlock::ToolResult {
                id: "call_show".into(),
                n: 1,
                content: "saved\n[exit 0, 0.2s]".into(),
                is_error: false,
            }],
        },
    ]);
    assert_eq!(resumed.feed.images().len(), 1);
}

#[test]
fn tool_images_ignore_symlinks_failures_and_paths_only_mentioned_in_output() {
    let bin = TempBin::new("image-safety");
    let shot = bin.dir.join("shot.png");
    std::fs::write(&shot, png_bytes(10, 10, [255, 255, 0, 255])).unwrap();
    let shot_text = shot.to_string_lossy().into_owned();
    let link = bin.dir.join("link.png");
    std::os::unix::fs::symlink(&shot, &link).unwrap();
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.set_cwd(&bin.dir);
    app.begin_turn("check");
    let cases = [
        (1, format!("echo {shot_text}"), Some(0), None),
        (2, format!("cat {shot_text}"), Some(0), None),
        (
            3,
            format!("true"),
            Some(0),
            Some(link.to_string_lossy().into_owned()),
        ),
        (4, format!("grim {shot_text}"), Some(1), None),
    ];
    for (n, command, exit, image) in cases {
        if let Some(path) = image {
            app.on_event(Event::ToolImage { n, path });
        }
        app.on_event(Event::ToolStart {
            n,
            command,
            description: None,
            detach: false,
        });
        app.on_event(Event::ToolDone(tool_done(n, exit, &shot.to_string_lossy())));
    }
    assert!(app.feed.images().is_empty());
}

#[test]
fn the_window_title_shows_whether_the_agent_works() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.set_cwd(Path::new("/work/demo"));
    assert_eq!(app.window_title_change().as_deref(), Some("⌁ demo"));
    assert_eq!(app.window_title_change(), None);

    app.begin_turn("fix the\u{7} test\nmore");
    assert_eq!(app.window_title_change().as_deref(), Some("◐ fix the test"));
    app.turn_start = Some(Instant::now() - Duration::from_secs(1));
    assert_eq!(app.window_title_change().as_deref(), Some("◓ fix the test"));

    app.end_turn(&TurnOutcome::Interrupted);
    assert_eq!(app.window_title_change().as_deref(), Some("⌁ fix the test"));
    app.forget_window_title();
    assert!(app.window_title_change().is_some());
}

#[test]
fn delivered_messages_leave_the_queue_and_show_in_the_feed() {
    let mut app = App::new("m".into(), None, 1000, String::new());
    app.begin_turn("first");
    app.input.set_text("second");
    app.submit();
    let message = app.queue.pop_front().unwrap();
    app.on_event(Event::Delivered(vec![message]));
    assert!(flat(&mut app).contains("second"));
    assert!(app.busy(), "the turn goes on");
}
