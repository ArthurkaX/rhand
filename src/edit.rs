//! The `edit` tool: exact-text replacement and creation of files.

use anyhow::{Context, Result, anyhow, bail};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// How many numbered lines of the edited range the model sees.
const MAX_SHOWN_LINES: usize = 20;

/// What one successful edit produced: the model-facing text and what the UI
/// needs to show the change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome {
    pub path: String,
    pub created: bool,
    /// First and last line of the new content (1-based, inclusive).
    pub start: usize,
    pub end: usize,
    /// Lines in the created file (0 for creation from empty text).
    pub line_count: usize,
    /// Short result text for the model.
    pub content: String,
}

/// A compact line diff of a replacement: `-` for lines gone, `+` for lines
/// added, with the unchanged prefix and suffix left out.
pub fn diff_lines(old: &str, new: &str) -> Vec<(char, String)> {
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let mut prefix = 0;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }
    let mut suffix = 0;
    while prefix + suffix < old_lines.len()
        && prefix + suffix < new_lines.len()
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }
    let mut out = Vec::new();
    for line in &old_lines[prefix..old_lines.len() - suffix] {
        out.push(('-', (*line).to_string()));
    }
    for line in &new_lines[prefix..new_lines.len() - suffix] {
        out.push(('+', (*line).to_string()));
    }
    out
}

/// Applies `old` -> `new` in `path` (relative to `cwd`); an empty `old`
/// creates a new file with `new` as its contents.
pub fn apply(cwd: &Path, path: &str, old: &str, new: &str) -> Result<Outcome> {
    if path.is_empty() {
        bail!("path is empty");
    }
    let full = if Path::new(path).is_absolute() {
        PathBuf::from(path)
    } else {
        cwd.join(path)
    };
    if old.is_empty() {
        create(&full, path, new)
    } else {
        replace(&full, path, old, new)
    }
}

fn create(full: &Path, path: &str, new: &str) -> Result<Outcome> {
    if fs::symlink_metadata(full).is_ok() {
        bail!("{path} exists; use a non-empty old to edit it");
    }
    if let Some(parent) = full.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let line_count = new.lines().count();
    write_atomic(full, new.as_bytes(), None)?;
    Ok(Outcome {
        path: path.to_string(),
        created: true,
        start: 1,
        end: line_count.max(1),
        line_count,
        content: format!("created {path} ({line_count} lines)"),
    })
}

fn replace(full: &Path, path: &str, old: &str, new: &str) -> Result<Outcome> {
    // Follow a symlink so the edit changes its target and not the link itself.
    let full = fs::canonicalize(full).with_context(|| format!("resolving {path}"))?;
    let bytes = fs::read(&full).with_context(|| format!("reading {path}"))?;
    let permissions = fs::metadata(&full)
        .with_context(|| format!("reading metadata of {path}"))?
        .permissions();
    let text = String::from_utf8(bytes).map_err(|_| anyhow!("{path} is not valid UTF-8"))?;
    let count = text.matches(old).count();
    if count == 0 {
        bail!("old not found in {path}");
    }
    if count > 1 {
        bail!("old found {count} times in {path}; add surrounding lines to make it unique");
    }
    let pos = text.find(old).expect("exactly one match");
    let prefix = &text[..pos];
    let suffix = &text[pos + old.len()..];
    let after = format!("{prefix}{new}{suffix}");
    write_atomic(&full, after.as_bytes(), Some(permissions))?;

    let start = prefix.bytes().filter(|b| *b == b'\n').count() + 1;
    let new_lines = new.lines().count();
    let end = if new.is_empty() {
        start
    } else {
        start + new_lines.saturating_sub(1)
    };
    let final_lines: Vec<&str> = after.lines().collect();
    let range_end = end.min(final_lines.len());
    let total = range_end.saturating_sub(start - 1);
    let mut content = format!("edited {path}: lines {start}-{end}");
    for (offset, line) in final_lines
        .iter()
        .skip(start - 1)
        .take(total.min(MAX_SHOWN_LINES))
        .enumerate()
    {
        content.push_str(&format!("\n{}: {line}", start + offset));
    }
    if total > MAX_SHOWN_LINES {
        content.push_str("\n…");
    }
    Ok(Outcome {
        path: path.to_string(),
        created: false,
        start,
        end,
        line_count: new_lines,
        content,
    })
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_path(full: &Path) -> PathBuf {
    let dir = full
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = full
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_string());
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".{name}.rh-edit-{}-{n}", std::process::id()))
}

fn write_atomic(full: &Path, bytes: &[u8], permissions: Option<fs::Permissions>) -> Result<()> {
    let tmp = temp_path(full);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .with_context(|| format!("creating {}", tmp.display()))?;
    let result = (|| -> Result<()> {
        file.write_all(bytes)
            .with_context(|| format!("writing {}", tmp.display()))?;
        file.flush()
            .with_context(|| format!("writing {}", tmp.display()))?;
        if let Some(permissions) = permissions {
            fs::set_permissions(&tmp, permissions)
                .with_context(|| format!("setting permissions on {}", tmp.display()))?;
        }
        fs::rename(&tmp, full)
            .with_context(|| format!("renaming {} to {}", tmp.display(), full.display()))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    static DIR_COUNTER: AtomicU32 = AtomicU32::new(0);

    fn temp_dir(name: &str) -> PathBuf {
        let n = DIR_COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("rh-edit-{}-{}-{name}", std::process::id(), n));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn diff_keeps_only_changed_lines() {
        assert_eq!(
            diff_lines("a\nb\nc", "a\nB\nc"),
            [('-', "b".to_string()), ('+', "B".to_string())]
        );
        assert_eq!(
            diff_lines("old", "new"),
            [('-', "old".to_string()), ('+', "new".to_string())]
        );
        assert_eq!(
            diff_lines("", "a\nb"),
            [('+', "a".to_string()), ('+', "b".to_string())]
        );
    }

    #[test]
    fn replaces_a_unique_match_and_reports_the_new_lines() {
        let dir = temp_dir("unique");
        let file = dir.join("a.txt");
        fs::write(&file, "one\ntwo\nthree\n").unwrap();
        let out = apply(&dir, "a.txt", "two", "TWO\n2").unwrap();
        assert!(!out.created);
        assert_eq!((out.start, out.end), (2, 3));
        assert_eq!(out.content, "edited a.txt: lines 2-3\n2: TWO\n3: 2");
        assert_eq!(fs::read_to_string(&file).unwrap(), "one\nTWO\n2\nthree\n");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_old_is_an_error_and_leaves_the_file_alone() {
        let dir = temp_dir("zero");
        let file = dir.join("a.txt");
        fs::write(&file, "one\ntwo\n").unwrap();
        let err = apply(&dir, "a.txt", "nope", "x").unwrap_err();
        assert_eq!(err.to_string(), "old not found in a.txt");
        assert_eq!(fs::read_to_string(&file).unwrap(), "one\ntwo\n");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn repeated_old_is_an_error_and_leaves_the_file_alone() {
        let dir = temp_dir("many");
        let file = dir.join("a.txt");
        fs::write(&file, "x x x\n").unwrap();
        let err = apply(&dir, "a.txt", "x", "y").unwrap_err();
        assert_eq!(
            err.to_string(),
            "old found 3 times in a.txt; add surrounding lines to make it unique"
        );
        assert_eq!(fs::read_to_string(&file).unwrap(), "x x x\n");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn creates_a_new_file_with_parents() {
        let dir = temp_dir("create");
        let out = apply(&dir, "sub/new.txt", "", "a\nb\n").unwrap();
        assert!(out.created);
        assert_eq!(out.line_count, 2);
        assert_eq!(out.content, "created sub/new.txt (2 lines)");
        assert_eq!(
            fs::read_to_string(dir.join("sub/new.txt")).unwrap(),
            "a\nb\n"
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn refuses_to_create_an_existing_file() {
        let dir = temp_dir("existing");
        fs::write(dir.join("a.txt"), "keep").unwrap();
        let err = apply(&dir, "a.txt", "", "new").unwrap_err();
        assert_eq!(
            err.to_string(),
            "a.txt exists; use a non-empty old to edit it"
        );
        assert_eq!(fs::read_to_string(dir.join("a.txt")).unwrap(), "keep");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn resolves_relative_paths_against_cwd() {
        let dir = temp_dir("relative");
        let work = dir.join("work");
        fs::create_dir_all(&work).unwrap();
        let out = apply(&work, "file.txt", "", "hello\n").unwrap();
        assert_eq!(out.content, "created file.txt (1 lines)");
        assert!(work.join("file.txt").is_file());
        assert!(!dir.join("file.txt").exists());
        let _ = fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn preserves_the_permissions_of_an_existing_file() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("perms");
        let file = dir.join("script.sh");
        fs::write(&file, "echo old\n").unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o751)).unwrap();
        apply(&dir, "script.sh", "old", "new").unwrap();
        let mode = fs::metadata(&file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o751);
        assert_eq!(fs::read_to_string(&file).unwrap(), "echo new\n");
        let _ = fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn editing_through_a_symlink_changes_the_target() {
        use std::os::unix::fs::symlink;
        let dir = temp_dir("symlink");
        let real = dir.join("real.txt");
        fs::write(&real, "old\n").unwrap();
        let link = dir.join("link");
        symlink("real.txt", &link).unwrap();
        let out = apply(&dir, "link", "old", "new").unwrap();
        assert_eq!(out.content, "edited link: lines 1-1\n1: new");
        assert_eq!(fs::read_to_string(&real).unwrap(), "new\n");
        assert!(
            fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn refuses_non_utf8_files_with_a_clear_error() {
        let dir = temp_dir("utf8");
        let file = dir.join("bin.dat");
        fs::write(&file, [0xff, 0xfe, 0x00]).unwrap();
        let err = apply(&dir, "bin.dat", "x", "y").unwrap_err();
        assert_eq!(err.to_string(), "bin.dat is not valid UTF-8");
        assert_eq!(fs::read(&file).unwrap(), [0xff, 0xfe, 0x00]);
        let _ = fs::remove_dir_all(dir);
    }
}
