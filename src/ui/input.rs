//! The input editor, its persisted history and the `/command` and `@file`
//! completion menu. Pure logic; the TUI only draws and forwards keys.

use std::path::{Path, PathBuf};

pub const COMMANDS: [(&str, &str); 19] = [
    ("/help", "shortcuts and commands"),
    ("/clear", "start a fresh session (also /new)"),
    ("/diff", "file changes since your last message"),
    ("/undo", "put the files back before your last message"),
    ("/copy", "copy the model's last reply"),
    ("/context", "edit the model's transcript in $EDITOR"),
    ("/model", "switch the model"),
    ("/effort", "reasoning effort"),
    ("/autocompact", "rolling compaction budget"),
    ("/status", "model, context and session"),
    ("/thinking", "reasoning summaries: titles, full or off"),
    ("/new", "start a fresh session"),
    ("/resume", "pick an earlier session"),
    ("/fork", "copy this session and continue there"),
    ("/rename", "title this session"),
    (
        "/restart",
        "replace rh with the rebuilt binary in this session",
    ),
    ("/mouse", "turn mouse capture off or on"),
    ("/quit", "leave rh"),
    ("/exit", "leave rh"),
];

const HISTORY_LIMIT: usize = 200;
const FILES_LIMIT: usize = 800;

/// One soft-wrapped row of the input.
pub struct Visual {
    pub text: String,
    /// Display column of the cursor, when it is on this row.
    pub cursor: Option<usize>,
}

pub struct Editor {
    pub lines: Vec<String>,
    pub row: usize,
    /// Character index in `lines[row]`, not bytes.
    pub col: usize,
}

impl Default for Editor {
    fn default() -> Self {
        Self {
            lines: vec![String::new()],
            row: 0,
            col: 0,
        }
    }
}

impl Editor {
    pub fn text(&self) -> String {
        self.lines.join("\n")
    }

    pub fn is_blank(&self) -> bool {
        self.lines.iter().all(|l| l.trim().is_empty())
    }

    pub fn line(&self) -> &str {
        self.lines.get(self.row).map(String::as_str).unwrap_or("")
    }

    pub fn clear(&mut self) {
        self.lines = vec![String::new()];
        self.row = 0;
        self.col = 0;
    }

    pub fn set_text(&mut self, text: &str) {
        self.lines = text.split('\n').map(str::to_string).collect();
        if self.lines.is_empty() {
            self.lines.push(String::new());
        }
        self.row = self.lines.len() - 1;
        self.col = self.lines[self.row].chars().count();
    }

    pub fn insert(&mut self, ch: char) {
        if ch == '\t' {
            self.insert_str("    ");
            return;
        }
        let at = byte_index(self.line(), self.col);
        self.lines[self.row].insert(at, ch);
        self.col += 1;
    }

    pub fn insert_str(&mut self, text: &str) {
        for (i, part) in text.split('\n').enumerate() {
            if i > 0 {
                self.split_line();
            }
            if part.is_empty() {
                continue;
            }
            let at = byte_index(self.line(), self.col);
            self.lines[self.row].insert_str(at, part);
            self.col += part.chars().count();
        }
    }

    fn split_line(&mut self) {
        let at = byte_index(self.line(), self.col);
        let rest = self.lines[self.row].split_off(at);
        self.lines.insert(self.row + 1, rest);
        self.row += 1;
        self.col = 0;
    }

    pub fn backspace(&mut self) {
        if self.col > 0 {
            let line = &mut self.lines[self.row];
            let at = byte_index(line, self.col - 1);
            line.remove(at);
            self.col -= 1;
        } else if self.row > 0 {
            let tail = self.lines.remove(self.row);
            self.row -= 1;
            self.col = self.lines[self.row].chars().count();
            self.lines[self.row].push_str(&tail);
        }
    }

    pub fn delete(&mut self) {
        let len = self.line().chars().count();
        if self.col < len {
            let at = byte_index(self.line(), self.col);
            self.lines[self.row].remove(at);
        } else if self.row + 1 < self.lines.len() {
            let next = self.lines.remove(self.row + 1);
            self.lines[self.row].push_str(&next);
        }
    }

    pub fn left(&mut self) {
        if self.col > 0 {
            self.col -= 1;
        } else if self.row > 0 {
            self.row -= 1;
            self.col = self.line().chars().count();
        }
    }

    pub fn right(&mut self) {
        if self.col < self.line().chars().count() {
            self.col += 1;
        } else if self.row + 1 < self.lines.len() {
            self.row += 1;
            self.col = 0;
        }
    }

    pub fn up(&mut self) {
        if self.row > 0 {
            self.row -= 1;
            self.col = self.col.min(self.line().chars().count());
        }
    }

    pub fn down(&mut self) {
        if self.row + 1 < self.lines.len() {
            self.row += 1;
            self.col = self.col.min(self.line().chars().count());
        }
    }

    pub fn home(&mut self) {
        self.col = 0;
    }

    pub fn end(&mut self) {
        self.col = self.line().chars().count();
    }

    /// Ctrl-W: the word before the cursor, or the line break.
    pub fn delete_word(&mut self) {
        if self.col == 0 {
            self.backspace();
            return;
        }
        let chars: Vec<char> = self.line().chars().collect();
        let mut at = self.col;
        while at > 0 && chars[at - 1].is_whitespace() {
            at -= 1;
        }
        while at > 0 && !chars[at - 1].is_whitespace() {
            at -= 1;
        }
        let start = byte_index(self.line(), at);
        let end = byte_index(self.line(), self.col);
        self.lines[self.row].replace_range(start..end, "");
        self.col = at;
    }

    /// Ctrl-U: from the start of the line to the cursor.
    pub fn kill_line(&mut self) {
        let end = byte_index(self.line(), self.col);
        self.lines[self.row].replace_range(..end, "");
        self.col = 0;
    }

    /// Soft-wrapped rows for an input `width` cells wide, with the cursor's
    /// column marked on the row it falls on.
    pub fn visual_rows(&self, width: usize) -> Vec<Visual> {
        let width = width.max(1);
        let mut rows = Vec::new();
        for (index, line) in self.lines.iter().enumerate() {
            let mut text = String::new();
            let mut used = 0usize;
            let mut cursor = None;
            let mut at = 0usize;
            for ch in line.chars() {
                let w = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
                if used + w > width && used > 0 {
                    rows.push(Visual {
                        text: std::mem::take(&mut text),
                        cursor,
                    });
                    cursor = None;
                    used = 0;
                }
                if index == self.row && at == self.col {
                    cursor = Some(used);
                }
                text.push(ch);
                used += w;
                at += 1;
            }
            if index == self.row && at == self.col {
                cursor = Some(used);
            }
            rows.push(Visual { text, cursor });
        }
        if rows.is_empty() {
            rows.push(Visual {
                text: String::new(),
                cursor: Some(0),
            });
        }
        rows
    }

    /// Removes a whole `[Pasted text …]` or `[Image …]` placeholder next to
    /// the cursor; false when there is none there.
    pub fn delete_placeholder(&mut self, before: bool) -> bool {
        let chars: Vec<char> = self.line().chars().collect();
        for start in 0..chars.len() {
            if chars[start] != '[' {
                continue;
            }
            let Some(end) = placeholder_end(&chars, start) else {
                continue;
            };
            let hit = if before {
                start < self.col && self.col <= end
            } else {
                start <= self.col && self.col < end
            };
            if hit {
                let line = &mut self.lines[self.row];
                let a = byte_index(line, start);
                let b = byte_index(line, end);
                line.replace_range(a..b, "");
                self.col = start;
                return true;
            }
        }
        false
    }

    /// Replaces the characters `start..end` of the current line and puts the
    /// cursor after the inserted text (the completion menu).
    pub fn replace_range(&mut self, start: usize, end: usize, text: &str) {
        let line = self.line().to_string();
        let a = byte_index(&line, start);
        let b = byte_index(&line, end);
        let mut new = String::with_capacity(line.len() + text.len());
        new.push_str(&line[..a]);
        new.push_str(text);
        new.push_str(&line[b..]);
        self.lines[self.row] = new;
        self.col = start + text.chars().count();
    }
}

/// The exclusive end of a paste or image placeholder starting at `start`.
fn placeholder_end(chars: &[char], start: usize) -> Option<usize> {
    let rest: String = chars[start..].iter().collect();
    let is_paste =
        rest.starts_with("[Pasted text #") && rest.contains(" +") && rest.contains(" lines]");
    let is_image = rest.starts_with("[Image #");
    if !is_paste && !is_image {
        return None;
    }
    let close = rest.find(']')?;
    let inside = &rest[1..close];
    if inside.is_empty() || inside.contains('[') {
        return None;
    }
    Some(start + rest[..=close].chars().count())
}

fn byte_index(line: &str, chars: usize) -> usize {
    line.char_indices()
        .nth(chars)
        .map(|(i, _)| i)
        .unwrap_or(line.len())
}

#[derive(Default)]
struct HistoryEntry {
    text: String,
    cwd: String,
}

#[derive(Default)]
pub struct History {
    entries: Vec<HistoryEntry>,
    /// `Some(i)` while walking the ordered entries; `None` while editing the draft.
    at: Option<usize>,
    draft: String,
    cwd: String,
}

impl History {
    pub fn path() -> PathBuf {
        crate::session::state_home().join("rhand/input_history")
    }

    pub fn load(path: &Path) -> Self {
        let mut entries = Vec::new();
        if let Ok(text) = std::fs::read_to_string(path)
            && let Ok(values) = serde_json::from_str::<Vec<serde_json::Value>>(&text)
        {
            for value in values {
                match value {
                    serde_json::Value::String(text) => {
                        entries.push(HistoryEntry {
                            text,
                            cwd: String::new(),
                        });
                    }
                    serde_json::Value::Object(map) => {
                        if let Some(text) = map.get("text").and_then(|v| v.as_str()) {
                            let cwd = map
                                .get("cwd")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            entries.push(HistoryEntry {
                                text: text.to_string(),
                                cwd,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        Self {
            entries,
            at: None,
            draft: String::new(),
            cwd: String::new(),
        }
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let values: Vec<serde_json::Value> = self
            .entries
            .iter()
            .map(|entry| serde_json::json!({"text": entry.text, "cwd": entry.cwd}))
            .collect();
        let text = serde_json::to_string(&values).unwrap_or_else(|_| "[]".into());
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, text)?;
        std::fs::rename(tmp, path)
    }

    pub fn set_cwd(&mut self, cwd: &Path) {
        self.cwd = cwd.to_string_lossy().to_string();
    }

    pub fn push(&mut self, text: &str) {
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        if self.entries.last().map(|entry| entry.text.as_str()) != Some(text) {
            self.entries.push(HistoryEntry {
                text: text.to_string(),
                cwd: self.cwd.clone(),
            });
        }
        while self.entries.len() > HISTORY_LIMIT {
            self.entries.remove(0);
        }
        self.at = None;
    }

    /// Entries newest first: this folder's, then the rest.
    fn order(&self) -> Vec<usize> {
        let here: Vec<usize> = (0..self.entries.len())
            .rev()
            .filter(|i| self.entries[*i].cwd == self.cwd)
            .collect();
        let other: Vec<usize> = (0..self.entries.len())
            .rev()
            .filter(|i| self.entries[*i].cwd != self.cwd)
            .collect();
        here.into_iter().chain(other).collect()
    }

    /// The stored entries, newest first, for the history search.
    pub fn recent(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for index in self.order() {
            let text = self.entries[index].text.clone();
            if !out.contains(&text) {
                out.push(text);
            }
        }
        out
    }

    pub fn prev(&mut self, current: &str) -> Option<String> {
        if self.entries.is_empty() {
            return None;
        }
        let order = self.order();
        let next = match self.at {
            None => {
                self.draft = current.to_string();
                0
            }
            Some(i) => (i + 1).min(order.len().saturating_sub(1)),
        };
        self.at = Some(next);
        order.get(next).map(|i| self.entries[*i].text.clone())
    }

    pub fn next(&mut self) -> Option<String> {
        match self.at {
            None => None,
            Some(0) => {
                self.at = None;
                Some(std::mem::take(&mut self.draft))
            }
            Some(i) => {
                let order = self.order();
                self.at = Some(i - 1);
                Some(self.entries[order[i - 1]].text.clone())
            }
        }
    }

    pub fn reset(&mut self) {
        self.at = None;
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Suggest {
    pub label: String,
    pub insert: String,
    pub desc: String,
}

/// What Tab (or Enter) inserts: replace `start..end` (character indices) with
/// the chosen suggestion.
#[derive(Clone, Debug, PartialEq)]
pub struct Completion {
    pub start: usize,
    pub end: usize,
    pub items: Vec<Suggest>,
}

/// Suggestions for the line under the cursor: `/commands` at the start of the
/// line, `@files` in any word.
pub fn complete(line: &str, cursor: usize, files: &[String]) -> Option<Completion> {
    let cursor = cursor.min(line.chars().count());
    let before: String = line.chars().take(cursor).collect();
    let trimmed = before.trim_start();
    if trimmed.starts_with('/') && !trimmed.contains(char::is_whitespace) {
        let needle = &trimmed[1..];
        let mut ordered: Vec<&(&str, &str)> = COMMANDS
            .iter()
            .filter(|(name, _)| name.starts_with(trimmed))
            .collect();
        if !needle.is_empty() {
            ordered.extend(
                COMMANDS
                    .iter()
                    .filter(|(name, _)| !name.starts_with(trimmed) && name[1..].contains(needle)),
            );
        }
        let items: Vec<Suggest> = ordered
            .into_iter()
            .map(|(name, desc)| Suggest {
                label: (*name).into(),
                insert: format!("{name} "),
                desc: (*desc).into(),
            })
            .collect();
        return (!items.is_empty()).then_some(Completion {
            start: 0,
            end: cursor,
            items,
        });
    }

    let chars: Vec<char> = line.chars().collect();
    let mut start = cursor;
    while start > 0 && !chars[start - 1].is_whitespace() {
        start -= 1;
    }
    let mut end = cursor;
    while end < chars.len() && !chars[end].is_whitespace() {
        end += 1;
    }
    if start >= chars.len() || chars[start] != '@' {
        return None;
    }
    let query: String = chars[start + 1..cursor].iter().collect();
    let needle = query.to_lowercase();
    let mut scored: Vec<(u8, usize, &String)> = files
        .iter()
        .filter_map(|path| {
            let lower = path.to_lowercase();
            let bare = lower.trim_end_matches('/');
            let base = bare.rsplit('/').next().unwrap_or(bare);
            let rank = if bare.starts_with(&needle) {
                0
            } else if base.starts_with(&needle) {
                1
            } else if base.contains(&needle) {
                2
            } else if lower.contains(&needle) {
                3
            } else if subseq(bare, &needle) {
                4
            } else {
                return None;
            };
            Some((rank, bare.len(), path))
        })
        .collect();
    scored.sort_by_key(|(rank, len, path)| (*rank, *len, path.to_string()));
    let items: Vec<Suggest> = scored
        .into_iter()
        .take(30)
        .map(|(_, _, path)| {
            let folder = path.ends_with('/');
            Suggest {
                label: path.clone(),
                insert: if folder {
                    format!("@{path}")
                } else {
                    format!("@{path} ")
                },
                desc: if folder {
                    "folder".to_string()
                } else {
                    String::new()
                },
            }
        })
        .collect();
    (!items.is_empty()).then_some(Completion { start, end, items })
}

/// Letters of `needle` appear in `haystack` in order.
fn subseq(haystack: &str, needle: &str) -> bool {
    let mut chars = haystack.chars();
    needle.chars().all(|want| chars.any(|have| have == want))
}

/// Files under `cwd`, relative, for the `@` menu. Skips the usual heavy
/// directories, hidden entries and files over the limit.
pub fn list_files(cwd: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![(cwd.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        if depth > 3 || out.len() >= FILES_LIMIT {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || is_heavy(&name) {
                continue;
            }
            let path = entry.path();
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                if let Ok(rel) = path.strip_prefix(cwd) {
                    out.push(format!("{}/", rel.to_string_lossy()));
                }
                stack.push((path, depth + 1));
            } else if let Ok(rel) = path.strip_prefix(cwd) {
                out.push(rel.to_string_lossy().to_string());
                if out.len() >= FILES_LIMIT {
                    break;
                }
            }
        }
    }
    out.sort();
    out
}

fn is_heavy(name: &str) -> bool {
    matches!(
        name,
        "target" | "node_modules" | "dist" | "build" | "__pycache__" | "venv" | ".venv"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn editor(text: &str) -> Editor {
        let mut e = Editor::default();
        e.set_text(text);
        e
    }

    #[test]
    fn types_and_edits_across_lines() {
        let mut e = editor("");
        e.insert_str("hello");
        e.insert_str("\nworld");
        assert_eq!(e.text(), "hello\nworld");
        assert_eq!((e.row, e.col), (1, 5));
        e.backspace();
        assert_eq!(e.text(), "hello\nworl");
        e.home();
        e.backspace(); // joins the lines
        assert_eq!(e.text(), "helloworl");
        assert_eq!((e.row, e.col), (0, 5));
    }

    #[test]
    fn moves_and_deletes_words() {
        let mut e = editor("one two three");
        e.delete_word();
        assert_eq!(e.text(), "one two ");
        e.kill_line();
        assert_eq!(e.text(), "");
        e.set_text("abc\ndef");
        e.up();
        e.end();
        e.delete();
        assert_eq!(e.text(), "abcdef");
    }

    #[test]
    fn wraps_the_input_and_places_the_cursor() {
        let mut e = editor("abcdef");
        e.col = 4;
        let rows = e.visual_rows(3);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].text, "abc");
        assert_eq!(rows[0].cursor, None);
        assert_eq!(rows[1].text, "def");
        assert_eq!(rows[1].cursor, Some(1));

        let mut e = editor("ab");
        e.col = 2;
        let rows = e.visual_rows(3);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].cursor, Some(2));

        let mut e = editor("ab\ncd");
        e.row = 1;
        e.col = 1;
        let rows = e.visual_rows(8);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].cursor, Some(1));
    }

    #[test]
    fn placeholders_are_deleted_whole() {
        let mut e = editor("see [Pasted text #1 +12 lines] now");
        e.col = e.line().chars().count() - 4;
        assert!(e.delete_placeholder(true));
        assert_eq!(e.text(), "see  now");
        let mut e = editor("[Image #2]pic");
        e.col = 0;
        assert!(e.delete_placeholder(false));
        assert_eq!(e.text(), "pic");
        let mut e = editor("plain");
        e.col = 5;
        assert!(!e.delete_placeholder(true));
    }

    #[test]
    fn history_walks_entries_and_restores_the_draft() {
        let mut h = History::default();
        h.push("first");
        h.push("second");
        assert_eq!(h.prev("draft").as_deref(), Some("second"));
        assert_eq!(h.prev("second").as_deref(), Some("first"));
        assert_eq!(h.prev("first").as_deref(), Some("first"));
        assert_eq!(h.next().as_deref(), Some("second"));
        assert_eq!(h.next().as_deref(), Some("draft"));
        assert_eq!(h.next(), None);
        h.push("second");
        assert_eq!(h.entries.len(), 2, "consecutive duplicates collapse");
    }

    #[test]
    fn history_walks_this_folder_first() {
        let mut h = History::default();
        h.set_cwd(Path::new("/a"));
        h.push("a-one");
        h.set_cwd(Path::new("/b"));
        h.push("b-one");
        h.set_cwd(Path::new("/a"));
        h.push("a-two");
        assert_eq!(h.prev("").as_deref(), Some("a-two"));
        assert_eq!(h.prev("").as_deref(), Some("a-one"));
        assert_eq!(h.prev("").as_deref(), Some("b-one"));
        assert_eq!(h.recent(), ["a-two", "a-one", "b-one"]);
    }

    #[test]
    fn history_survives_a_roundtrip() {
        let dir = std::env::temp_dir().join(format!("rh-history-{}", std::process::id()));
        let path = dir.join("history.json");
        let mut h = History::default();
        h.push("/help");
        h.push("multi\nline");
        h.save(&path).unwrap();
        let loaded = History::load(&path);
        let texts: Vec<&str> = loaded
            .entries
            .iter()
            .map(|entry| entry.text.as_str())
            .collect();
        assert_eq!(texts, ["/help", "multi\nline"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn completes_command_names() {
        let c = complete("/he", 3, &[]).unwrap();
        assert_eq!(c.items[0].insert, "/help ");
        assert_eq!((c.start, c.end), (0, 3));
        assert!(complete("text /he", 8, &[]).is_none());
    }

    #[test]
    fn lists_folders_for_the_at_menu() {
        let dir = std::env::temp_dir().join(format!("rh-files-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src/inner")).unwrap();
        std::fs::write(dir.join("src/main.rs"), "").unwrap();
        std::fs::write(dir.join("README.md"), "").unwrap();
        let files = list_files(&dir);
        assert!(files.contains(&"src/".to_string()), "{files:?}");
        assert!(files.contains(&"src/main.rs".to_string()), "{files:?}");
        let c = complete("look at @sr", 11, &files).unwrap();
        assert_eq!(c.items[0].insert, "@src/");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn command_menu_finds_inside_names_after_prefixes() {
        let c = complete("/he", 3, &[]).unwrap();
        assert_eq!(c.items[0].label, "/help");
        let c = complete("/ea", 3, &[]).unwrap();
        assert!(c.items.iter().any(|item| item.label == "/clear"));
    }

    #[test]
    fn at_menu_keeps_folders_without_a_space() {
        let files = vec!["src/".to_string(), "src/main.rs".to_string()];
        let c = complete("@sr", 3, &files).unwrap();
        assert_eq!(c.items[0].insert, "@src/");
        assert_eq!(c.items[0].desc, "folder");
    }

    #[test]
    fn completes_at_files_in_place() {
        let files = vec!["src/main.rs".to_string(), "README.md".to_string()];
        let line = "look at @src/ma please";
        let cursor = line.chars().count() - " please".chars().count();
        let c = complete(line, cursor, &files).unwrap();
        assert_eq!(c.items[0].insert, "@src/main.rs ");
        assert_eq!(
            line.chars()
                .skip(c.start)
                .take(c.end - c.start)
                .collect::<String>(),
            "@src/ma"
        );
    }
}
