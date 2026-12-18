//! Sessions: one directory per conversation under
//! `$XDG_STATE_HOME/rhand/sessions/<id>/`, with `session.json` (cwd, title,
//! model, times) and `transcript.json` (the provider history).

use anyhow::{Context, Result, bail};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::history::Msg;

pub const META_FILE: &str = "session.json";
pub const TRANSCRIPT_FILE: &str = "transcript.json";
pub const PREFERENCES_FILE: &str = "preferences.json";

/// User choices made in the interface that outlive a single run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Preferences {
    pub model: Option<String>,
    pub effort: Option<String>,
}

impl Preferences {
    pub fn load_from(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        read_json(path)
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        write_json(path, self)
    }
}

/// What a session remembers about itself.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Meta {
    /// Directory name, `YYYYMMDD-HHMMSS` (or that plus `-N`).
    pub id: String,
    pub cwd: PathBuf,
    pub title: String,
    pub model: String,
    pub created: u64,
    pub updated: u64,
    /// Completed model replies, so the footer keeps counting across resumes.
    pub turns: u32,
    /// Context size measured at the last reply.
    pub context: u64,
}

impl Meta {
    pub fn fresh(id: String, cwd: &Path, model: &str) -> Self {
        let now = now();
        Self {
            id,
            cwd: cwd.to_path_buf(),
            title: String::new(),
            model: model.to_string(),
            created: now,
            updated: now,
            turns: 0,
            context: 0,
        }
    }
}

/// A listed session: its metadata and where it lives.
#[derive(Clone, Debug)]
pub struct Entry {
    pub meta: Meta,
    pub dir: PathBuf,
}

pub struct Session {
    pub dir: PathBuf,
}

impl Session {
    pub fn create(cwd: &Path, model: &str) -> Result<(Self, Meta)> {
        Self::create_in(&base(), cwd, model)
    }

    /// Creates a session under `base`; tests use their own base.
    pub fn create_in(base: &Path, cwd: &Path, model: &str) -> Result<(Self, Meta)> {
        std::fs::create_dir_all(base).with_context(|| format!("creating {}", base.display()))?;
        let stamp = timestamp(SystemTime::now());
        let mut dir = base.join(&stamp);
        let mut i = 1;
        while dir.exists() {
            dir = base.join(format!("{stamp}-{i}"));
            i += 1;
        }
        std::fs::create_dir_all(dir.join("output"))
            .with_context(|| format!("creating {}", dir.display()))?;
        std::fs::create_dir_all(dir.join("jobs"))?;
        let meta = Meta::fresh(id_of(&dir), cwd, model);
        save_meta(&dir, &meta)?;
        Ok((Session { dir }, meta))
    }

    pub fn id(&self) -> String {
        id_of(&self.dir)
    }

    pub fn output_path(&self, n: u32) -> PathBuf {
        self.dir.join("output").join(format!("{n:03}.txt"))
    }

    pub fn job_log(&self, id: u32) -> PathBuf {
        self.dir.join("jobs").join(format!("job{id}.log"))
    }
}

pub fn base() -> PathBuf {
    state_home().join("rhand/sessions")
}

pub fn preferences_path() -> PathBuf {
    state_home().join("rhand").join(PREFERENCES_FILE)
}

/// Last `/model` and `/effort` choices; a missing or unreadable file means defaults.
pub fn load_preferences() -> Preferences {
    Preferences::load_from(&preferences_path()).unwrap_or_default()
}

pub fn remember_model(model: &str) -> Result<()> {
    remember_model_in(&preferences_path(), model)
}

fn remember_model_in(path: &Path, model: &str) -> Result<()> {
    let model = model.trim();
    if model.is_empty() {
        bail!("the model name is empty");
    }
    let mut prefs = Preferences::load_from(path).unwrap_or_default();
    prefs.model = Some(model.to_string());
    prefs.save_to(path)
}

pub fn remember_effort(effort: Option<&str>) -> Result<()> {
    remember_effort_in(&preferences_path(), effort)
}

fn remember_effort_in(path: &Path, effort: Option<&str>) -> Result<()> {
    if let Some(level) = effort
        && !crate::config::EFFORTS.contains(&level)
    {
        bail!("unknown effort {level:?}");
    }
    let mut prefs = Preferences::load_from(path).unwrap_or_default();
    prefs.effort = effort.map(str::to_string);
    prefs.save_to(path)
}

pub fn id_of(dir: &Path) -> String {
    dir.file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default()
}

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn save_meta(dir: &Path, meta: &Meta) -> Result<()> {
    write_json(&dir.join(META_FILE), meta)
}

pub fn load_meta(dir: &Path) -> Result<Meta> {
    read_json(&dir.join(META_FILE))
}

pub fn save_transcript(dir: &Path, history: &[Msg]) -> Result<()> {
    write_json(&dir.join(TRANSCRIPT_FILE), &history)
}

pub fn load_transcript(dir: &Path) -> Result<Vec<Msg>> {
    let path = dir.join(TRANSCRIPT_FILE);
    if !path.exists() {
        return Ok(Vec::new());
    }
    read_json(&path)
}

fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let bytes = serde_json::to_vec(value).context("serializing the session")?;
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("renaming {}", tmp.display()))
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

/// Sessions known under `base`, newest first. `cwd` narrows to one folder.
/// A session that never got a task is not listed: it is an abandoned directory.
pub fn list_in(base: &Path, cwd: Option<&Path>) -> Vec<Entry> {
    let Ok(entries) = std::fs::read_dir(base) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        let name = id_of(&dir);
        if name.starts_with('.') || !dir.is_dir() {
            continue;
        }
        let Ok(meta) = load_meta(&dir) else {
            continue;
        };
        if meta.title.is_empty() && meta.turns == 0 {
            continue;
        }
        if let Some(cwd) = cwd
            && meta.cwd != cwd
        {
            continue;
        }
        found.push(Entry { meta, dir });
    }
    found.sort_by(|a, b| {
        b.meta
            .updated
            .cmp(&a.meta.updated)
            .then_with(|| b.meta.id.cmp(&a.meta.id))
    });
    found
}

pub fn list(cwd: Option<&Path>) -> Vec<Entry> {
    list_in(&base(), cwd)
}

/// The most recently touched session in `cwd`.
pub fn latest_for(cwd: &Path) -> Option<Entry> {
    list(Some(cwd)).into_iter().next()
}

/// An id, an id prefix, or any unique part of an id.
pub fn find_in(base: &Path, query: &str) -> Result<Entry> {
    let all = list_in(base, None);
    if let Some(entry) = all.iter().find(|e| e.meta.id == query) {
        return Ok(entry.clone());
    }
    let matches: Vec<&Entry> = all.iter().filter(|e| e.meta.id.contains(query)).collect();
    match matches.as_slice() {
        [entry] => Ok((*entry).clone()),
        [] => bail!("no session matches {query:?}"),
        many => {
            let ids: Vec<&str> = many.iter().map(|e| e.meta.id.as_str()).collect();
            bail!("{query:?} matches several sessions: {}", ids.join(", "))
        }
    }
}

pub fn find(query: &str) -> Result<Entry> {
    find_in(&base(), query)
}

pub fn rename(dir: &Path, title: &str) -> Result<()> {
    let mut meta = load_meta(dir)?;
    meta.title = title.trim().to_string();
    meta.updated = now();
    save_meta(dir, &meta)
}

/// Moves a session to `<base>/.trash/` so a mistaken delete can come back.
pub fn trash(dir: &Path) -> Result<PathBuf> {
    let base = dir
        .parent()
        .context("the session directory has no parent")?;
    let trash = base.join(".trash");
    std::fs::create_dir_all(&trash).with_context(|| format!("creating {}", trash.display()))?;
    let mut target = trash.join(id_of(dir));
    if target.exists() {
        target = trash.join(format!("{}-{}", id_of(dir), now()));
    }
    std::fs::rename(dir, &target)
        .with_context(|| format!("moving {} to {}", dir.display(), target.display()))?;
    Ok(target)
}

/// The auto-title of a session: the first line of its first task.
pub fn title_from(task: &str) -> String {
    let line = task
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    let words = line.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut title: String = words.chars().take(60).collect();
    if words.chars().count() > 60 {
        title.push('…');
    }
    title
}

/// Local `YYYY-MM-DD HH:MM`.
pub fn stamp(secs: u64) -> String {
    let (y, mo, d, h, mi, _) = civil(secs as i64 + local_offset(secs as i64));
    format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}")
}

pub fn state_home() -> PathBuf {
    std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::config::home().join(".local/state"))
}

/// Local timestamp `YYYYMMDD-HHMMSS`.
pub fn timestamp(t: SystemTime) -> String {
    let secs = t
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0) as i64;
    format_fields(civil(secs + local_offset(secs)))
}

fn format_fields((y, mo, d, h, mi, s): (i64, u32, u32, u32, u32, u32)) -> String {
    format!("{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}")
}

/// Offset of local time from UTC at `secs`, in seconds.
fn local_offset(secs: i64) -> i64 {
    unsafe {
        let t = secs as nix::libc::time_t;
        let mut tm: nix::libc::tm = std::mem::zeroed();
        if nix::libc::localtime_r(&t, &mut tm).is_null() {
            return 0;
        }
        tm.tm_gmtoff
    }
}

/// Splits a unix timestamp into UTC calendar fields.
fn civil(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = if m <= 2 { y + 1 } else { y };
    (
        y,
        m,
        d,
        (rem / 3_600) as u32,
        ((rem % 3_600) / 60) as u32,
        (rem % 60) as u32,
    )
}

pub fn write_full(path: &Path, text: &str) -> Result<()> {
    std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Block, Msg, Role};
    use serde_json::json;
    use std::sync::atomic::{AtomicU32, Ordering};

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    fn temp() -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("rh-sessions-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn meta_with(base: &Path, id: &str, cwd: &str, title: &str, updated: u64) -> Entry {
        let dir = base.join(id);
        std::fs::create_dir_all(&dir).unwrap();
        let mut meta = Meta::fresh(id.into(), Path::new(cwd), "m");
        meta.title = title.into();
        meta.updated = updated;
        meta.turns = 1;
        save_meta(&dir, &meta).unwrap();
        Entry { meta, dir }
    }

    #[test]
    fn creates_a_session_with_metadata() {
        let base = temp();
        let (session, meta) = Session::create_in(&base, Path::new("/work"), "model").unwrap();
        assert!(session.dir.join("output").is_dir());
        assert!(session.dir.join("jobs").is_dir());
        assert_eq!(meta.id, session.id());
        assert_eq!(meta.cwd, Path::new("/work"));
        assert_eq!(load_meta(&session.dir).unwrap().id, meta.id);
        assert!(load_transcript(&session.dir).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn transcript_survives_a_roundtrip() {
        let base = temp();
        let (session, _) = Session::create_in(&base, Path::new("/work"), "m").unwrap();
        let history = vec![
            Msg::user_text("do it"),
            Msg {
                role: Role::Assistant,
                blocks: vec![
                    Block::Thinking(
                        json!({"type": "thinking", "thinking": "hmm", "signature": "s"}),
                    ),
                    Block::Text("running".into()),
                    Block::ToolUse {
                        id: "tu_1".into(),
                        name: "bash".into(),
                        input: json!({"command": "ls"}),
                    },
                ],
            },
            Msg {
                role: Role::User,
                blocks: vec![
                    Block::ToolResult {
                        id: "tu_1".into(),
                        n: 1,
                        content: "#1 exit=0 0.1s\nfile".into(),
                        is_error: false,
                    },
                    Block::Text("[meter] context 1/2".into()),
                ],
            },
        ];
        save_transcript(&session.dir, &history).unwrap();
        let loaded = load_transcript(&session.dir).unwrap();
        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded[0].role, Role::User);
        match &loaded[2].blocks[0] {
            Block::ToolResult {
                id,
                n,
                content,
                is_error,
            } => {
                assert_eq!((id.as_str(), *n, is_error), ("tu_1", 1, &false));
                assert!(content.starts_with("#1 exit=0"));
            }
            other => panic!("unexpected block: {other:?}"),
        }
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn lists_by_folder_newest_first_and_hides_empty_sessions() {
        let base = temp();
        let a = meta_with(&base, "20260101-100000", "/one", "first", 10);
        meta_with(&base, "20260101-110000", "/one", "second", 20);
        meta_with(&base, "20260101-120000", "/two", "elsewhere", 30);
        let empty = base.join("20260101-130000");
        std::fs::create_dir_all(&empty).unwrap();
        save_meta(
            &empty,
            &Meta::fresh("20260101-130000".into(), Path::new("/one"), "m"),
        )
        .unwrap();
        std::fs::create_dir_all(base.join(".trash")).unwrap();

        let one = list_in(&base, Some(Path::new("/one")));
        assert_eq!(one.len(), 2);
        assert_eq!(one[0].meta.title, "second");
        assert_eq!(one[1].dir, a.dir);
        assert_eq!(list_in(&base, None).len(), 3);
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn finds_an_id_by_exact_prefix_or_part() {
        let base = temp();
        meta_with(&base, "20260101-100000", "/one", "first", 10);
        meta_with(&base, "20260101-110000", "/one", "second", 20);
        assert_eq!(
            find_in(&base, "20260101-110000").unwrap().meta.title,
            "second"
        );
        assert_eq!(
            find_in(&base, "20260101-1100").unwrap().meta.title,
            "second"
        );
        assert!(find_in(&base, "-1000").unwrap().meta.id.ends_with("100000"));
        assert!(find_in(&base, "nope").is_err());
        assert!(
            find_in(&base, "0").is_err(),
            "an ambiguous query must complain"
        );
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn rename_and_trash_edit_the_session() {
        let base = temp();
        let entry = meta_with(&base, "20260101-100000", "/one", "old", 10);
        rename(&entry.dir, "  new title  ").unwrap();
        assert_eq!(load_meta(&entry.dir).unwrap().title, "new title");
        let moved = trash(&entry.dir).unwrap();
        assert!(moved.starts_with(base.join(".trash")));
        assert!(!entry.dir.exists());
        assert!(list_in(&base, None).is_empty());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn titles_come_from_the_first_line() {
        assert_eq!(title_from("  fix the test  \nsecond line"), "fix the test");
        assert_eq!(title_from("\n\n  a\t b "), "a b");
        assert_eq!(title_from(""), "");
        let long = "x".repeat(200);
        let title = title_from(&long);
        assert_eq!(title.chars().count(), 61);
        assert!(title.ends_with('…'));
    }

    #[test]
    fn stamps_look_like_a_date_and_a_time() {
        let text = stamp(1_797_601_501);
        assert_eq!(text.len(), 16);
        assert_eq!(&text[4..5], "-");
        assert_eq!(&text[10..11], " ");
        assert_eq!(&text[13..14], ":");
    }

    #[test]
    fn preferences_survive_a_roundtrip() {
        let base = temp();
        let path = base.join("preferences.json");
        assert_eq!(
            Preferences::load_from(&path).unwrap(),
            Preferences::default()
        );

        remember_model_in(&path, "  gpt-5  ").unwrap();
        remember_effort_in(&path, Some("low")).unwrap();
        let loaded = Preferences::load_from(&path).unwrap();
        assert_eq!(loaded.model.as_deref(), Some("gpt-5"));
        assert_eq!(loaded.effort.as_deref(), Some("low"));

        remember_model_in(&path, "gpt-6").unwrap();
        let loaded = Preferences::load_from(&path).unwrap();
        assert_eq!(loaded.model.as_deref(), Some("gpt-6"));
        assert_eq!(loaded.effort.as_deref(), Some("low"));

        remember_effort_in(&path, None).unwrap();
        let loaded = Preferences::load_from(&path).unwrap();
        assert_eq!(loaded.model.as_deref(), Some("gpt-6"));
        assert_eq!(loaded.effort, None);

        assert!(remember_effort_in(&path, Some("huge")).is_err());
        assert!(remember_model_in(&path, "  ").is_err());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn converts_epoch_to_calendar_fields() {
        // 2026-12-18T13:45:01Z
        assert_eq!(civil(1_797_601_501), (2026, 12, 18, 13, 45, 1));
        assert_eq!(format_fields(civil(0)), "19700101-000000");
    }
}
