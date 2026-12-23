//! The shortcut sheet behind `?` and `/help`: keys and commands, paged to fit.

use crate::ui::line::{self, LogLine, Span};

/// Keys as the interface really binds them.
pub const SHORTCUTS: &[(&str, &str)] = &[
    ("/", "commands"),
    ("@", "mention a file"),
    ("!", "shell command"),
    (
        "enter",
        "send; during a turn the model gets it after the current step",
    ),
    (
        "ctrl+enter",
        "steer: interrupt and send the oldest queued message now",
    ),
    ("shift/alt-enter", "new line"),
    ("↑ ↓", "history"),
    ("ctrl+r", "search history"),
    ("ctrl+g", "edit in $EDITOR"),
    ("alt+p", "switch model"),
    ("esc", "stop the model"),
    ("esc esc", "rewind, or clear"),
    ("ctrl+o", "command output"),
    ("ctrl+v", "paste from the clipboard"),
    ("alt+i", "open the latest image viewer"),
    ("pgup pgdn", "scroll"),
    ("ctrl+f", "search"),
    ("alt+↑ ↓", "your messages"),
    ("ctrl+l", "redraw"),
    ("ctrl+d", "quit"),
    ("?", "these keys"),
];

/// Commands by group, with the description shown in the menu.
pub const GROUPS: &[(&str, &[(&str, &str)])] = &[
    (
        "Conversation",
        &[
            (
                "/diff",
                "file changes since your last message (/diff all, /diff PATH)",
            ),
            ("/undo", "put the files back before your last message"),
            ("/copy", "copy the reply (/copy 2, /copy code)"),
            (
                "/fork",
                "copy this session and continue there (also /branch)",
            ),
            ("/context", "edit the model's transcript in $EDITOR"),
            ("/thinking", "reasoning summaries: titles, full or off"),
        ],
    ),
    (
        "Session",
        &[
            ("/clear", "start a fresh session (also /new)"),
            ("/new", "start a fresh session"),
            (
                "/resume",
                "pick an earlier session (ctrl+a every folder; ctrl+r rename; ctrl+d delete)",
            ),
            ("/rename", "title this session"),
            (
                "/restart",
                "replace rh with the rebuilt binary in this session",
            ),
            ("/status", "model, context and session"),
            ("/quit", "leave rh (also /exit and Ctrl-D)"),
        ],
    ),
    (
        "Model",
        &[
            ("/model", "switch the model"),
            ("/effort", "reasoning effort"),
            (
                "/autocompact",
                "summarize old context at a budget (/autocompact off)",
            ),
        ],
    ),
    (
        "Setup",
        &[
            (
                "/mouse",
                "turn mouse capture off (the terminal selects) or on",
            ),
            ("/help", "commands and keys"),
        ],
    ),
];

/// The whole sheet: commands by group, then the keys, `width` cells wide.
pub fn full(width: usize) -> Vec<LogLine> {
    let width = width.max(24);
    let name_w = GROUPS
        .iter()
        .flat_map(|(_, commands)| commands.iter())
        .map(|(name, _)| line::width(name))
        .max()
        .unwrap_or(0);
    let mut out = Vec::new();
    for (i, (group, commands)) in GROUPS.iter().enumerate() {
        if i > 0 {
            out.push(LogLine::default());
        }
        out.push(LogLine::new(*group, line::bold()));
        for (name, what) in *commands {
            let label = format!("  {name:<name_w$}  ");
            let room = width.saturating_sub(line::width(&label)).max(4);
            out.push(LogLine::from_spans(vec![
                Span::new(label, line::accent_plain()),
                Span::new(line::cut(what, room), line::dim()),
            ]));
        }
    }
    out.push(LogLine::default());
    out.push(LogLine::new("Keys", line::bold()));
    out.extend(keys(width));
    out
}

/// Just the key grid, as `?` shows it.
pub fn keys(width: usize) -> Vec<LogLine> {
    let width = width.max(24);
    let key_w = SHORTCUTS
        .iter()
        .map(|(key, _)| line::width(key))
        .max()
        .unwrap_or(0)
        + 1;
    let raw_what_w = SHORTCUTS
        .iter()
        .map(|(_, what)| line::width(what))
        .max()
        .unwrap_or(0)
        + 1;
    let columns = ((width.saturating_sub(1)) / (2 + key_w + raw_what_w)).clamp(1, 3);
    let what_w = raw_what_w
        .min((width.saturating_sub(1)) / columns - 2 - key_w)
        .max(4);
    let rows = SHORTCUTS.len().div_ceil(columns);
    let mut out = Vec::new();
    for r in 0..rows {
        let mut spans = Vec::new();
        for c in 0..columns {
            let i = c * rows + r;
            if let Some((key, what)) = SHORTCUTS.get(i) {
                spans.push(Span::new(format!("  {key:<key_w$}"), line::accent_plain()));
                let text = format!("{:<what_w$}", line::cut(what, what_w.saturating_sub(1)));
                spans.push(Span::new(text, line::dim()));
            }
        }
        out.push(LogLine::from_spans(spans));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(lines: &[LogLine]) -> Vec<String> {
        lines.iter().map(LogLine::plain).collect()
    }

    #[test]
    fn every_key_and_command_is_described() {
        assert!(
            SHORTCUTS
                .iter()
                .all(|(key, what)| !key.is_empty() && !what.is_empty())
        );
        for (name, _) in crate::ui::input::COMMANDS {
            if name == "/exit" {
                continue; // an alias of /quit, named in its description
            }
            let found = GROUPS
                .iter()
                .any(|(_, commands)| commands.iter().any(|(cmd, _)| *cmd == name));
            assert!(found, "the help does not describe {name}");
        }
    }

    #[test]
    fn the_sheet_fits_the_width() {
        for width in [40, 80, 120] {
            for line in full(width) {
                assert!(line.width() <= width, "{line:?}");
            }
            for line in keys(width) {
                assert!(line.width() <= width, "{line:?}");
            }
        }
    }

    #[test]
    fn keys_are_only_keys_and_full_has_commands() {
        let sheet = plain(&keys(80)).join("\n");
        assert!(sheet.contains("ctrl+r"), "{sheet}");
        assert!(!sheet.contains("/diff"), "{sheet}");
        let whole = plain(&full(80)).join("\n");
        assert!(
            whole.contains("Conversation") && whole.contains("/diff"),
            "{whole}"
        );
        assert!(
            whole.contains("Keys") && whole.contains("ctrl+r"),
            "{whole}"
        );
    }
}
