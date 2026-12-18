//! The shortcut sheet behind `?` and `/help`: keys and commands, paged to fit.

use ratatui::style::Style;
use ratatui::text::{Line, Span};

use crate::ui::line;

/// Keys as the interface really binds them.
pub const SHORTCUTS: &[(&str, &str)] = &[
    ("enter", "send"),
    ("shift/alt-enter", "a new line"),
    ("↑ / ↓", "past inputs; on an empty input, the queue"),
    ("tab", "take the suggestion"),
    ("esc", "stop the turn · close · twice clears"),
    ("ctrl-c", "stop; twice quits"),
    ("ctrl-d", "quit; with text, delete forward"),
    ("ctrl-r", "search what you sent"),
    ("ctrl-g", "edit the input in $EDITOR"),
    ("ctrl-f", "search the screen"),
    ("alt-p", "pick the model"),
    ("ctrl-v", "paste from the clipboard"),
    ("ctrl-o", "every command and its output"),
    ("ctrl-l", "redraw"),
    ("ctrl-z", "suspend"),
    ("pgup/pgdn", "scroll the feed (the wheel too)"),
    ("drag", "select and copy"),
    ("?", "this list"),
];

/// Commands by group, with the description shown in the menu.
pub const GROUPS: &[(&str, &[(&str, &str)])] = &[
    (
        "Conversation",
        &[
            ("/diff", "file changes since your last message (`/diff all`, `/diff PATH`)"),
            ("/undo", "put the files back before your last message"),
            ("/copy", "copy the reply (`/copy 2`, `/copy code`)"),
            ("/context", "edit the model's transcript in $EDITOR"),
            ("/clear", "clear the feed"),
            ("/thinking", "reasoning summaries: titles, full or off"),
        ],
    ),
    (
        "Session",
        &[
            ("/new", "start a fresh session"),
            ("/resume", "pick an earlier session"),
            ("/fork", "copy this session and continue there (`/branch`)"),
            ("/rename", "title this session"),
            ("/status", "model, context and session"),
            ("/quit", "leave rh (`/exit`)"),
        ],
    ),
    (
        "Model",
        &[("/model", "switch the model"), ("/effort", "reasoning effort")],
    ),
    ("Setup", &[("/help", "this list")]),
];

/// The whole sheet, `width` cells wide.
pub fn lines(width: usize) -> Vec<Line<'static>> {
    let width = width.max(24);
    let mut out = Vec::new();
    out.push(Line::from(Span::styled(" Keys", line::bold())));
    let key_w = SHORTCUTS.iter().map(|(key, _)| line::width(key)).max().unwrap_or(0) + 3;
    let what_w = SHORTCUTS.iter().map(|(_, what)| line::width(what)).max().unwrap_or(0) + 1;
    let avail = width.saturating_sub(1);
    let columns = (avail / (key_w + what_w)).clamp(1, 3);
    let room = if columns == 1 { avail.saturating_sub(key_w) } else { what_w };
    let rows = SHORTCUTS.len().div_ceil(columns);
    for r in 0..rows {
        let mut spans = Vec::new();
        for c in 0..columns {
            let i = c * rows + r;
            if let Some((key, what)) = SHORTCUTS.get(i) {
                let shown = format!("  {key}");
                let pad = key_w.saturating_sub(line::width(&shown));
                spans.push(Span::styled(format!("{shown}{}", " ".repeat(pad)), line::accent_plain()));
                if room >= 8 {
                    let text = line::cut(what, room);
                    let pad = room.saturating_sub(line::width(&text));
                    spans.push(Span::styled(text, line::dim()));
                    if c + 1 < columns {
                        spans.push(Span::styled(" ".repeat(pad), Style::default()));
                    }
                }
            }
        }
        out.push(Line::from(spans));
    }
    out.push(Line::default());
    out.push(Line::from(Span::styled(" Commands", line::bold())));
    for (group, commands) in GROUPS {
        out.push(Line::from(Span::styled(format!("  {group}"), line::dim())));
        for (name, what) in *commands {
            let mut line = Line::from(vec![
                Span::styled(format!("   {name:<9}"), line::accent_plain()),
                Span::styled(line::cut(what, width.saturating_sub(13)), line::dim()),
            ]);
            line.spans.retain(|span| !span.content.is_empty());
            out.push(line);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_key_and_command_is_described() {
        assert!(SHORTCUTS.iter().all(|(key, what)| !key.is_empty() && !what.is_empty()));
        for (name, _) in crate::ui::input::COMMANDS {
            if name == "/exit" {
                continue; // an alias of /quit, named in its description
            }
            let found = GROUPS.iter().any(|(_, commands)| commands.iter().any(|(cmd, _)| *cmd == name));
            assert!(found, "the help does not describe {name}");
        }
    }

    #[test]
    fn the_sheet_fits_the_width() {
        for width in [40, 80, 120] {
            for line in lines(width) {
                assert!(line.width() <= width, "{line:?}");
            }
        }
    }
}
