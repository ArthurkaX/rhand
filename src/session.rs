//! Sessions: one directory per conversation under
//! `$XDG_STATE_HOME/rhand/sessions/<id>/`, with `session.json` (cwd, title,
//! model, times) and `transcript.json` (the provider history).

use anyhow::{Context, Result, bail};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::base64;
use crate::config::{Autocompact, Choices};
use crate::history::Msg;
use crate::llm::provider::Usage;

pub const META_FILE: &str = "session.json";
pub const TRANSCRIPT_FILE: &str = "transcript.json";
pub const LAST_GOOD_FILE: &str = "transcript.last_good.json";
pub const PREFERENCES_FILE: &str = "preferences.json";
/// Written by a running `rh` that holds this session; rh-viz uses it to spot active sessions.
pub const PID_FILE: &str = "rh.pid";

/// User choices made in the interface that outlive a single run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Preferences {
    pub model: Option<String>,
    pub effort: Option<String>,
    pub autocompact: Option<Autocompact>,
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

    pub fn choices(&self) -> Choices {
        Choices {
            model: self.model.clone(),
            effort: self.effort.clone(),
            autocompact: self.autocompact,
        }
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
    /// Token usage of the whole session, carried across resumes.
    pub usage: Usage,
    /// sha256 of the raw bytes last written to or observed in `transcript.json`.
    pub transcript_sha: String,
    /// Whether an edited transcript has not yet been accepted by the API.
    pub transcript_edit_pending: bool,
    /// Reasoning effort the session runs with (absent in older sessions).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// Autocompact setting the session runs with (absent in older sessions).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub autocompact: Option<Autocompact>,
}

impl Meta {
    /// What the session chose, the "chat" layer of the configuration.
    pub fn choices(&self) -> Choices {
        Choices {
            model: Some(self.model.clone()),
            effort: self.effort.clone(),
            autocompact: self.autocompact,
        }
    }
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
            usage: Usage::default(),
            transcript_sha: String::new(),
            transcript_edit_pending: false,
            effort: None,
            autocompact: None,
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

    pub fn transcript_path(&self) -> PathBuf {
        self.dir.join(TRANSCRIPT_FILE)
    }

    pub fn output_path(&self, n: u32) -> PathBuf {
        self.dir.join("output").join(format!("{n:03}.txt"))
    }

    pub fn job_log(&self, id: u32) -> PathBuf {
        self.dir.join("jobs").join(format!("job{id}.log"))
    }
}

pub fn pid_path(dir: &Path) -> PathBuf {
    dir.join(PID_FILE)
}

/// Marks the session directory as held by this process.
pub fn write_pid(dir: &Path) -> Result<()> {
    let path = pid_path(dir);
    std::fs::write(&path, format!("{}\n", std::process::id()))
        .with_context(|| format!("writing {}", path.display()))
}

/// Removes `rh.pid` only when it still names this process, so a newer holder is untouched.
pub fn release_pid(dir: &Path) {
    let path = pid_path(dir);
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    if text.trim().parse::<u32>().ok() == Some(std::process::id()) {
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(test)]
pub fn read_pid(dir: &Path) -> Option<u32> {
    std::fs::read_to_string(pid_path(dir))
        .ok()?
        .trim()
        .parse()
        .ok()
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

pub fn remember_autocompact(threshold: Option<u64>) -> Result<()> {
    let path = preferences_path();
    let mut prefs = Preferences::load_from(&path).unwrap_or_default();
    prefs.autocompact = Some(match threshold {
        Some(tokens) => Autocompact::Limit(tokens),
        None => Autocompact::Off,
    });
    prefs.save_to(&path)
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

pub fn last_good_path(dir: &Path) -> PathBuf {
    dir.join(LAST_GOOD_FILE)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Parses `{"items": [...]}` (current format) or a bare array (older sessions).
/// Image blocks reference files under the session directory; their bytes are
/// read back and base64-encoded into the in-memory block.
pub fn parse_transcript(dir: &Path, bytes: &[u8]) -> Result<Vec<Msg>> {
    let value: serde_json::Value =
        serde_json::from_slice(bytes).context("parsing transcript.json")?;
    let mut items = match value {
        serde_json::Value::Object(mut object) => match object.remove("items") {
            Some(items) => items,
            None => bail!("expected {{\"items\": [ ... ]}}"),
        },
        serde_json::Value::Array(items) => serde_json::Value::Array(items),
        _ => bail!("expected {{\"items\": [ ... ]}}"),
    };
    let Some(array) = items.as_array_mut() else {
        bail!("expected {{\"items\": [ ... ]}}");
    };
    for msg in array {
        let Some(blocks) = msg
            .get_mut("blocks")
            .and_then(serde_json::Value::as_array_mut)
        else {
            continue;
        };
        for block in blocks {
            let Some(image) = block
                .get_mut("Image")
                .and_then(serde_json::Value::as_object_mut)
            else {
                continue;
            };
            if image.contains_key("data") {
                continue;
            }
            let path = image
                .get("path")
                .and_then(serde_json::Value::as_str)
                .context("image block without data or path")?
                .to_string();
            let media_type = image
                .get("media_type")
                .and_then(serde_json::Value::as_str)
                .context("image block without media_type")?
                .to_string();
            let rel = Path::new(&path);
            let safe = !path.is_empty()
                && !rel.is_absolute()
                && rel
                    .components()
                    .all(|part| matches!(part, std::path::Component::Normal(_)));
            if !safe {
                bail!("invalid image path {path:?}");
            }
            let full = dir.join(rel);
            let bytes = std::fs::read(&full)
                .with_context(|| format!("reading image {}", full.display()))?;
            *block = serde_json::json!({
                "Image": {
                    "media_type": media_type,
                    "data": base64::encode(&bytes),
                }
            });
        }
    }
    serde_json::from_value(items).context("parsing transcript.json items")
}

fn image_extension(media_type: &str) -> String {
    let subtype = media_type.strip_prefix("image/").unwrap_or("img");
    let cleaned: String = subtype
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    match cleaned.as_str() {
        "" => "img".into(),
        "jpeg" => "jpg".into(),
        other => other.to_string(),
    }
}

fn store_image(dir: &Path, media_type: &str, data: &str) -> Result<String> {
    let bytes = base64::decode(data).context("invalid base64 in an image block")?;
    let relative = format!(
        "images/{}.{}",
        sha256_hex(&bytes),
        image_extension(media_type)
    );
    let full = dir.join(&relative);
    if !full.is_file() {
        write_bytes_atomic(&full, &bytes)?;
    }
    Ok(relative)
}

/// The transcript as JSON, with image data stored in files and referenced by
/// path so the model can edit the transcript without megabytes of base64.
pub fn serialize_transcript(dir: &Path, history: &[Msg]) -> Result<Vec<u8>> {
    let mut items = Vec::with_capacity(history.len());
    for msg in history {
        let mut blocks = Vec::with_capacity(msg.blocks.len());
        for block in &msg.blocks {
            let value = match block {
                crate::history::Block::Image { media_type, data } => {
                    let path = store_image(dir, media_type, data)?;
                    serde_json::json!({
                        "Image": {"media_type": media_type, "path": path}
                    })
                }
                other => serde_json::to_value(other).context("serializing a block")?,
            };
            blocks.push(value);
        }
        items.push(serde_json::json!({"role": msg.role, "blocks": blocks}));
    }
    serde_json::to_vec(&serde_json::json!({"items": items})).context("serializing the transcript")
}

pub fn save_transcript(dir: &Path, history: &[Msg]) -> Result<String> {
    let path = dir.join(TRANSCRIPT_FILE);
    let bytes = serialize_transcript(dir, history)?;
    write_bytes_atomic(&path, &bytes)?;
    Ok(sha256_hex(&bytes))
}

pub fn copy_last_good(dir: &Path) -> Result<()> {
    let bytes = std::fs::read(dir.join(TRANSCRIPT_FILE))
        .with_context(|| format!("reading {}", dir.join(TRANSCRIPT_FILE).display()))?;
    write_bytes_atomic(&last_good_path(dir), &bytes)
}

pub fn load_transcript(dir: &Path) -> Result<Vec<Msg>> {
    let path = dir.join(TRANSCRIPT_FILE);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    match parse_transcript(dir, &bytes) {
        Ok(history) => Ok(history),
        Err(first) => {
            let good = last_good_path(dir);
            if good.is_file() {
                let bytes =
                    std::fs::read(&good).with_context(|| format!("reading {}", good.display()))?;
                parse_transcript(dir, &bytes).with_context(|| format!("parsing {}", good.display()))
            } else {
                Err(first)
            }
        }
    }
}

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("renaming {}", tmp.display()))
}

fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let bytes = serde_json::to_vec(value).context("serializing the session")?;
    write_bytes_atomic(path, &bytes)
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

/// Whether a text block is the session's `<context>` preamble.
pub fn is_context_block(text: &str) -> bool {
    text.starts_with("<context>\n")
}

/// Environment and project instructions sent once in the first message of a session.
pub fn context_block(cwd: &Path) -> String {
    let mut parts = vec![format!(
        "<environment>\n{}\n</environment>",
        environment(cwd)
    )];
    for file in project_files(cwd) {
        let raw = std::fs::read(&file).unwrap_or_default();
        let mut text = String::from_utf8_lossy(&raw).into_owned();
        if text.chars().count() > 40_000 {
            let cut: String = text.chars().take(40_000).collect();
            text = format!("{cut}\n…[truncated; full file: {}]", file.display());
        }
        parts.push(format!(
            "<project_instructions path=\"{}\">\n{}\n</project_instructions>",
            file.display(),
            text.trim()
        ));
    }
    format!("<context>\n{}\n</context>\n\n", parts.join("\n"))
}

fn environment(cwd: &Path) -> String {
    let mut lines = vec![
        format!("cwd: {}", cwd.display()),
        format!("os: {}", os_name()),
        format!("shell: {} (commands run in bash -lc)", shell_name()),
        format!("date: {}", date()),
    ];
    if let Some(root) = git_root(cwd) {
        lines.push(format!("git repository: {}", root.display()));
    }
    lines.join("\n")
}

fn os_name() -> String {
    unsafe {
        let mut uts: nix::libc::utsname = std::mem::zeroed();
        if nix::libc::uname(&mut uts) == 0 {
            let field = |bytes: &[nix::libc::c_char]| {
                std::ffi::CStr::from_ptr(bytes.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            };
            return format!(
                "{} {} ({})",
                field(&uts.sysname),
                field(&uts.release),
                field(&uts.machine)
            );
        }
    }
    format!("{} ({})", std::env::consts::OS, std::env::consts::ARCH)
}

fn shell_name() -> String {
    std::env::var_os("SHELL")
        .filter(|value| !value.is_empty())
        .and_then(|value| {
            PathBuf::from(value)
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| "sh".to_string())
}

fn date() -> String {
    stamp(now()).chars().take(10).collect()
}

fn git_root(cwd: &Path) -> Option<PathBuf> {
    let out = Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(["rev-parse", "--show-toplevel"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let root = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!root.is_empty()).then(|| PathBuf::from(root))
}

/// AGENTS.md (or CLAUDE.md) from the repository root down to cwd, outermost first.
fn project_files(cwd: &Path) -> Vec<PathBuf> {
    const NAMES: [&str; 2] = ["AGENTS.md", "CLAUDE.md"];
    let cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
    let root = git_root(&cwd).unwrap_or_else(|| cwd.clone());
    let mut dirs = Vec::new();
    let mut cur = Some(cwd.as_path());
    let mut reaches_root = false;
    while let Some(dir) = cur {
        dirs.push(dir.to_path_buf());
        if dir == root {
            reaches_root = true;
            break;
        }
        cur = dir.parent();
    }
    if !reaches_root {
        dirs.truncate(1);
    }
    dirs.reverse();
    let mut found = Vec::new();
    for dir in dirs {
        for name in NAMES {
            let file = dir.join(name);
            if file.is_file() {
                found.push(file);
                break;
            }
        }
    }
    found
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
    fn transcript_survives_an_edit_tool_roundtrip() {
        let base = temp();
        let (session, _) = Session::create_in(&base, Path::new("/work"), "m").unwrap();
        let history = vec![
            Msg::user_text("change it"),
            Msg {
                role: Role::Assistant,
                blocks: vec![Block::ToolUse {
                    id: "tu_edit".into(),
                    name: "edit".into(),
                    input: json!({"path": "src/a.rs", "old": "let x = 1;", "new": "let x = 2;"}),
                }],
            },
            Msg {
                role: Role::User,
                blocks: vec![Block::ToolResult {
                    id: "tu_edit".into(),
                    n: 3,
                    content: "edited src/a.rs: lines 4-4\n4: let x = 2;".into(),
                    is_error: false,
                }],
            },
        ];
        save_transcript(&session.dir, &history).unwrap();
        let loaded = load_transcript(&session.dir).unwrap();
        assert_eq!(loaded.len(), 3);
        match &loaded[1].blocks[0] {
            Block::ToolUse { id, name, input } => {
                assert_eq!((id.as_str(), name.as_str()), ("tu_edit", "edit"));
                assert_eq!(input["path"], "src/a.rs");
                assert_eq!(input["old"], "let x = 1;");
                assert_eq!(input["new"], "let x = 2;");
            }
            other => panic!("unexpected block: {other:?}"),
        }
        match &loaded[2].blocks[0] {
            Block::ToolResult {
                id,
                n,
                content,
                is_error,
            } => {
                assert_eq!((id.as_str(), *n, is_error), ("tu_edit", 3, &false));
                assert!(content.starts_with("edited src/a.rs: lines 4-4"));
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
        let mut prefs = Preferences::load_from(&path).unwrap();
        prefs.autocompact = Some(Autocompact::Limit(300_000));
        prefs.save_to(&path).unwrap();
        let loaded = Preferences::load_from(&path).unwrap();
        assert_eq!(loaded.model.as_deref(), Some("gpt-5"));
        assert_eq!(loaded.effort.as_deref(), Some("low"));
        assert_eq!(loaded.autocompact, Some(Autocompact::Limit(300_000)));

        remember_model_in(&path, "gpt-6").unwrap();
        let loaded = Preferences::load_from(&path).unwrap();
        assert_eq!(loaded.model.as_deref(), Some("gpt-6"));
        assert_eq!(loaded.effort.as_deref(), Some("low"));

        remember_effort_in(&path, None).unwrap();
        let mut prefs = Preferences::load_from(&path).unwrap();
        prefs.autocompact = Some(Autocompact::Off);
        prefs.save_to(&path).unwrap();
        let loaded = Preferences::load_from(&path).unwrap();
        assert_eq!(loaded.model.as_deref(), Some("gpt-6"));
        assert_eq!(loaded.effort, None);
        assert_eq!(loaded.autocompact, Some(Autocompact::Off));

        assert!(remember_effort_in(&path, Some("huge")).is_err());
        assert!(remember_model_in(&path, "  ").is_err());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn context_block_has_environment_and_project_instructions() {
        let base = temp();
        let work = base.join("work");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::write(work.join("AGENTS.md"), "  follow the rules\n").unwrap();
        let text = context_block(&work);
        assert!(
            text.starts_with("<context>\n<environment>\ncwd: "),
            "{text}"
        );
        assert!(text.contains("os: Linux "), "{text}");
        assert!(text.contains("shell: "), "{text}");
        assert!(text.contains("date: 20"), "{text}");
        assert!(text.ends_with("</context>\n\n"), "{text:?}");
        assert!(
            text.contains(&format!(
                "<project_instructions path=\"{}\">\nfollow the rules\n</project_instructions>",
                work.join("AGENTS.md").display()
            )),
            "{text}"
        );
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn context_block_truncates_long_instructions_and_walks_git_root() {
        let base = temp();
        let work = base.join("repo/sub/dir");
        std::fs::create_dir_all(&work).unwrap();
        let git = Command::new("git")
            .arg("-C")
            .arg(base.join("repo"))
            .args(["init", "-q"])
            .status();
        if git.map(|s| s.success()).unwrap_or(false) {
            std::fs::write(base.join("repo/AGENTS.md"), "root rules").unwrap();
            std::fs::write(base.join("repo/sub/CLAUDE.md"), "sub rules").unwrap();
            std::fs::write(work.join("AGENTS.md"), "x".repeat(40_005)).unwrap();
            let text = context_block(&work);
            let root_pos = text.find("root rules").unwrap();
            let sub_pos = text.find("sub rules").unwrap();
            let long_pos = text
                .find("40…")
                .unwrap_or_else(|| text.find("xxx").unwrap());
            assert!(root_pos < sub_pos && sub_pos < long_pos, "{text}");
            assert!(text.contains("…[truncated; full file: "), "{text}");
            assert!(
                text.contains(&format!(
                    "git repository: {}",
                    base.join("repo").canonicalize().unwrap().display()
                )),
                "{text}"
            );
        } else {
            eprintln!("git is unavailable; skipping the repository clause");
        }
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn pid_file_is_written_and_removed_only_by_its_owner() {
        let base = temp();
        let (session, _) = Session::create_in(&base, Path::new("/work"), "m").unwrap();
        assert_eq!(read_pid(&session.dir), None);
        write_pid(&session.dir).unwrap();
        assert_eq!(read_pid(&session.dir), Some(std::process::id()));
        release_pid(&session.dir);
        assert!(!pid_path(&session.dir).exists());

        std::fs::write(pid_path(&session.dir), "1\n").unwrap();
        release_pid(&session.dir);
        assert_eq!(
            read_pid(&session.dir),
            Some(1),
            "another process's marker stays"
        );
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn images_are_stored_as_files_and_reloaded() {
        use crate::history::Block;
        let base = temp();
        let (session, _) = Session::create_in(&base, Path::new("/work"), "m").unwrap();
        let bytes = b"\x89PNG\r\n\x1a\nabc";
        let data = base64::encode(bytes);
        let history = vec![Msg {
            role: Role::User,
            blocks: vec![
                Block::Text("look: ".into()),
                Block::Image {
                    media_type: "image/png".into(),
                    data: data.clone(),
                },
            ],
        }];
        save_transcript(&session.dir, &history).unwrap();
        let raw = std::fs::read_to_string(session.transcript_path()).unwrap();
        assert!(raw.contains("\"path\":\"images/"), "{raw}");
        assert!(!raw.contains(&data), "the transcript must not hold base64");
        let files: Vec<_> = std::fs::read_dir(session.dir.join("images"))
            .unwrap()
            .flatten()
            .collect();
        assert_eq!(files.len(), 1);
        assert_eq!(std::fs::read(files[0].path()).unwrap(), bytes);
        let loaded = load_transcript(&session.dir).unwrap();
        match &loaded[0].blocks[1] {
            Block::Image { media_type, data } => {
                assert_eq!(media_type, "image/png");
                assert_eq!(data, &base64::encode(bytes));
            }
            other => panic!("unexpected block: {other:?}"),
        }
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn image_file_reference_becomes_base64_in_a_request() {
        use crate::llm::provider::{RequestOptions, ToolChoice};
        let base = temp();
        let (session, _) = Session::create_in(&base, Path::new("/work"), "m").unwrap();
        std::fs::create_dir_all(session.dir.join("images")).unwrap();
        let bytes = b"PNGDATA";
        std::fs::write(session.dir.join("images/1.png"), bytes).unwrap();
        let transcript = serde_json::json!({"items": [{
            "role": "user",
            "blocks": [{"Image": {"media_type": "image/png", "path": "images/1.png"}}]
        }]});
        std::fs::write(
            session.transcript_path(),
            serde_json::to_vec(&transcript).unwrap(),
        )
        .unwrap();
        let loaded = load_transcript(&session.dir).unwrap();
        let cfg = crate::config::test_config();
        let body = crate::llm::openai::build_body(
            &cfg,
            "sys",
            "tool",
            &loaded,
            RequestOptions::normal(ToolChoice::Auto),
        );
        let url = body["messages"][1]["content"][0]["image_url"]["url"]
            .as_str()
            .unwrap();
        assert_eq!(
            url,
            format!("data:image/png;base64,{}", base64::encode(bytes))
        );
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn converts_epoch_to_calendar_fields() {
        // 2026-12-18T13:45:01Z
        assert_eq!(civil(1_797_601_501), (2026, 12, 18, 13, 45, 1));
        assert_eq!(format_fields(civil(0)), "19700101-000000");
    }
}
