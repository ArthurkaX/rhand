//! Per-turn snapshots of the working directory, for `/diff` and `/undo`.
//!
//! Every folder worked in has one private git repository under
//! `$XDG_STATE_HOME/rhand/snapshots/`, shared by all its sessions. Its work
//! tree is the folder and its git dir sits outside the project, so nothing is
//! ever written to the project's own repository. When the folder is a git
//! repository, the private one borrows its object store (alternates): files
//! the project has committed are not stored again. `.gitignore` patterns are
//! respected and files larger than [`MAX_FILE_BYTES`] are left out for good.
//!
//! Each session keeps only the list of its own checkpoints in
//! `<session>/snapshots.json`: [`Snapshots::checkpoint`] records the folder
//! before a turn, [`Snapshots::diff`] shows what changed since, and
//! [`Snapshots::undo`] puts the files back as they were at a checkpoint.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::session;

/// Files larger than this are left out of snapshots (data, media, archives).
pub const MAX_FILE_BYTES: u64 = 1024 * 1024;

/// What can be made again is never snapshotted.
const ALWAYS_LEFT_OUT: &[&str] = &[
    "node_modules/",
    ".venv/",
    "venv/",
    "__pycache__/",
    "*.pyc",
    ".mypy_cache/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".tox/",
    ".DS_Store",
];

/// One recorded "before a turn" state of the working directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checkpoint {
    pub commit: String,
    pub label: String,
    pub time: u64,
}

/// Snapshots of one working folder for one session.
pub struct Snapshots {
    session_dir: PathBuf,
    workdir: PathBuf,
    git_dir: PathBuf,
    disabled: Option<String>,
}

impl Snapshots {
    /// The snapshot handle for `workdir`, with its checkpoint list kept in
    /// `session_dir/snapshots.json`.
    pub fn new(session_dir: &Path, workdir: &Path) -> Self {
        Self::in_root(&default_root(), session_dir, workdir)
    }

    /// Same as [`Snapshots::new`], with the snapshot store under `root`.
    pub fn in_root(root: &Path, session_dir: &Path, workdir: &Path) -> Self {
        let resolved = canonical(workdir);
        let home = canonical(&crate::config::home());
        let disabled = if resolved == home || resolved == Path::new("/") {
            Some(format!(
                "snapshots are off when working directly in {}",
                workdir.display()
            ))
        } else {
            None
        };
        let name = resolved
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "root".into());
        let git_dir = root.join(format!("{name}-{}", key(&resolved)));
        Self {
            session_dir: session_dir.to_path_buf(),
            workdir: resolved,
            git_dir,
            disabled,
        }
    }

    /// Why snapshots are unavailable for this folder, if they are.
    pub fn disabled(&self) -> Option<&str> {
        self.disabled.as_deref()
    }

    /// Records the folder as it is before a turn and returns the commit id.
    pub fn checkpoint(&self, label: &str) -> Result<String> {
        let label: String = label.trim().chars().take(200).collect();
        let commit = self.commit(&format!("before: {label}"))?;
        let mut entries = self.checkpoints();
        entries.push(Checkpoint {
            commit: commit.clone(),
            label,
            time: session::now(),
        });
        self.save_checkpoints(&entries)?;
        Ok(commit)
    }

    /// The checkpoints recorded for this session, oldest first.
    pub fn checkpoints(&self) -> Vec<Checkpoint> {
        std::fs::read(self.index_path())
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default()
    }

    /// The files that changed since `since`, as `(status, path)` pairs where
    /// status is git's `A`, `M` or `D`.
    pub fn changes(&self, since: &str) -> Result<Vec<(String, String)>> {
        let since = since.trim();
        if since.is_empty() {
            bail!("no snapshot to compare against");
        }
        let now = self.commit("now")?;
        let out = self.git(&["diff", "--name-status", "--no-renames", "-z", since, &now])?;
        let parts: Vec<&str> = out.split('\0').filter(|p| !p.is_empty()).collect();
        let (pairs, _) = parts.as_chunks::<2>();
        Ok(pairs
            .iter()
            .map(|[status, path]| (status.to_string(), path.to_string()))
            .collect())
    }

    /// Unified diff of what changed since `since`, optionally narrowed to
    /// `path` (a file or a folder inside the working directory).
    pub fn diff(&self, since: &str, path: Option<&str>) -> Result<String> {
        let since = since.trim();
        if since.is_empty() {
            bail!("no snapshot to compare against");
        }
        let now = self.commit("now")?;
        let mut args = vec![
            "diff".to_string(),
            "--no-renames".into(),
            "--no-color".into(),
            "--no-ext-diff".into(),
            "--unified=3".into(),
            since.into(),
            now,
        ];
        if let Some(path) = path.map(str::trim).filter(|p| !p.is_empty()) {
            args.push("--".into());
            args.push(format!(":(literal){path}"));
        }
        self.git_owned(&args)
    }

    /// Puts the files back as they were at checkpoint `to` and returns the
    /// paths that were restored (changed, recreated or removed).
    pub fn undo(&self, to: &str) -> Result<Vec<String>> {
        let to = to.trim();
        if to.is_empty() {
            bail!("no snapshot to restore");
        }
        let changes = self.changes(to)?;
        self.check_restore(&changes)?;
        let mut restored = Vec::with_capacity(changes.len());
        for (status, path) in changes {
            if status == "A" {
                self.remove_path(&path)?;
            } else {
                self.checkout(to, &path)?;
            }
            restored.push(path);
        }
        let mut entries = self.checkpoints();
        if let Some(at) = entries.iter().position(|entry| entry.commit == to) {
            entries.truncate(at);
            self.save_checkpoints(&entries)?;
        }
        Ok(restored)
    }

    fn index_path(&self) -> PathBuf {
        self.session_dir.join("snapshots.json")
    }

    fn save_checkpoints(&self, entries: &[Checkpoint]) -> Result<()> {
        if let Some(parent) = self.index_path().parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let bytes = serde_json::to_vec(entries).context("serializing the snapshot list")?;
        let tmp = self.index_path().with_extension("tmp");
        std::fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, self.index_path())
            .with_context(|| format!("renaming {}", tmp.display()))
    }

    fn commit(&self, message: &str) -> Result<String> {
        self.ensure_repo()?;
        let nested = self.exclude_large()?;
        let mut args: Vec<String> = vec!["add".into(), "-A".into(), "--".into(), ".".into()];
        for path in nested {
            if !self.has_commit(&path) {
                args.push(format!(":(exclude,literal){}", path.trim_end_matches('/')));
            }
        }
        self.git_owned(&args)?;
        self.git(&[
            "commit",
            "-q",
            "--allow-empty",
            "--no-verify",
            "-m",
            message,
        ])?;
        let head = self.git(&["rev-parse", "HEAD"])?;
        Ok(head.trim().to_string())
    }

    fn ensure_repo(&self) -> Result<()> {
        if self.disabled.is_some() {
            bail!(
                "{}",
                self.disabled.as_deref().unwrap_or("snapshots are off")
            );
        }
        if !self.git_dir.join("HEAD").exists() {
            std::fs::create_dir_all(&self.git_dir)
                .with_context(|| format!("creating {}", self.git_dir.display()))?;
            self.git(&["init", "-q"])?;
        }
        let exclude = self.git_dir.join("info/exclude");
        if !exclude.exists() {
            std::fs::create_dir_all(self.git_dir.join("info"))?;
            std::fs::write(&exclude, format!("{}\n", ALWAYS_LEFT_OUT.join("\n")))?;
        }
        let marker = self.git_dir.join("workdir");
        if !marker.exists() {
            std::fs::write(&marker, format!("{}\n", self.workdir.display()))?;
        }
        if !self.git_dir.join("objects/info/alternates").exists() {
            self.borrow_objects()?;
        }
        Ok(())
    }

    /// When the folder is a git repository, point alternates at its objects.
    /// Only read-only git commands run in the project itself.
    fn borrow_objects(&self) -> Result<()> {
        let Some(objects) = project_objects(&self.workdir) else {
            return Ok(());
        };
        let private = canonical(&self.git_dir.join("objects"));
        if objects == private {
            return Ok(());
        }
        let info = self.git_dir.join("objects/info");
        std::fs::create_dir_all(&info)?;
        std::fs::write(info.join("alternates"), format!("{}\n", objects.display()))?;
        Ok(())
    }

    /// Files not snapshotted yet that are larger than [`MAX_FILE_BYTES`] are
    /// excluded for good. Returns nested git repositories not snapshotted yet.
    fn exclude_large(&self) -> Result<Vec<String>> {
        let out = self.git(&["ls-files", "--others", "--exclude-standard", "-z"])?;
        let mut nested = Vec::new();
        let mut big = Vec::new();
        for path in out.split('\0').filter(|p| !p.is_empty()) {
            if path.ends_with('/') {
                nested.push(path.to_string());
            } else if std::fs::metadata(self.workdir.join(path))
                .is_ok_and(|m| m.is_file() && m.len() > MAX_FILE_BYTES)
            {
                big.push(path.to_string());
            }
        }
        if !big.is_empty() {
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(self.git_dir.join("info/exclude"))?;
            for path in &big {
                writeln!(file, "/{}", literal_pattern(path))?;
            }
        }
        Ok(nested)
    }

    fn has_commit(&self, path: &str) -> bool {
        let dir = self.workdir.join(path.trim_end_matches('/'));
        git_clean(&["rev-parse", "--verify", "-q", "HEAD"])
            .current_dir(dir)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    }

    fn checkout(&self, commit: &str, path: &str) -> Result<()> {
        let target = self.workdir.join(path);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        self.git(&["checkout", commit, "--", &format!(":(literal){path}")])?;
        Ok(())
    }

    fn remove_path(&self, path: &str) -> Result<()> {
        let target = self.workdir.join(path);
        let result = if target.is_dir() && !target.is_symlink() {
            std::fs::remove_dir_all(&target)
        } else {
            match std::fs::remove_file(&target) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                other => other,
            }
        };
        result.with_context(|| format!("removing {}", target.display()))?;
        let mut parent = target.parent();
        while let Some(dir) = parent {
            if dir == self.workdir || !dir.starts_with(&self.workdir) {
                break;
            }
            if dir
                .read_dir()
                .is_ok_and(|mut entries| entries.next().is_none())
            {
                let _ = std::fs::remove_dir(dir);
                parent = dir.parent();
            } else {
                break;
            }
        }
        Ok(())
    }

    /// Refuse to erase or overwrite a nested git repository: the checkpoint
    /// stores only its commit id, not its files.
    fn check_restore(&self, changes: &[(String, String)]) -> Result<()> {
        for (_, path) in changes {
            let target = self.workdir.join(path);
            for ancestor in target.ancestors().skip(1) {
                if ancestor == self.workdir {
                    break;
                }
                if ancestor.join(".git").symlink_metadata().is_ok() {
                    bail!(
                        "cannot restore {}: nested Git repository at {}",
                        path,
                        ancestor
                            .strip_prefix(&self.workdir)
                            .unwrap_or(ancestor)
                            .display()
                    );
                }
            }
            if target.is_dir() && !target.is_symlink() {
                let mut stack = vec![target];
                while let Some(dir) = stack.pop() {
                    if dir.join(".git").symlink_metadata().is_ok() {
                        bail!(
                            "cannot restore files: nested Git repository at {}",
                            dir.strip_prefix(&self.workdir).unwrap_or(&dir).display()
                        );
                    }
                    if let Ok(entries) = std::fs::read_dir(&dir) {
                        for entry in entries.flatten() {
                            if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                                stack.push(entry.path());
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn git(&self, args: &[&str]) -> Result<String> {
        let args: Vec<String> = args.iter().map(|arg| (*arg).to_string()).collect();
        self.git_owned(&args)
    }

    fn git_owned(&self, args: &[String]) -> Result<String> {
        if let Some(reason) = &self.disabled {
            bail!("{reason}");
        }
        let output = self
            .command(args)
            .output()
            .with_context(|| format!("running git {}", args.join(" ")))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let message = stderr.trim();
            let message = if message.is_empty() {
                String::from_utf8_lossy(&output.stdout).trim().to_string()
            } else {
                message.to_string()
            };
            bail!(
                "git {}: {message}",
                args.first().map(String::as_str).unwrap_or("")
            );
        }
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    }

    fn command(&self, args: &[String]) -> Command {
        let mut cmd = git_clean(&[]);
        cmd.arg("-c")
            .arg("core.quotePath=false")
            .arg(format!("--git-dir={}", self.git_dir.display()))
            .arg(format!("--work-tree={}", self.workdir.display()))
            .arg("-c")
            .arg("user.name=rhand")
            .arg("-c")
            .arg("user.email=rhand@localhost")
            .arg("-c")
            .arg("commit.gpgsign=false")
            .args(args)
            .current_dir(&self.workdir);
        cmd
    }
}

fn default_root() -> PathBuf {
    session::state_home().join("rhand/snapshots")
}

fn canonical(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

/// A stable short key for a resolved workdir path (FNV-1a, 16 hex digits).
fn key(path: &Path) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in path.to_string_lossy().as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// A plain `git` with the project's hooks/fsmonitor kept out of the way.
fn git_clean(args: &[&str]) -> Command {
    let mut cmd = Command::new("git");
    cmd.arg("-c")
        .arg("core.fsmonitor=false")
        .args(args)
        .stdin(Stdio::null());
    // A git command run from inside a hook or another repo must not inherit
    // GIT_DIR/GIT_INDEX_FILE and start writing to the wrong repository.
    let inherited: Vec<OsString> = std::env::vars_os()
        .map(|(name, _)| name)
        .filter(|name| name.to_string_lossy().starts_with("GIT_"))
        .collect();
    for name in inherited {
        cmd.env_remove(name);
    }
    cmd
}

/// The object store of the git repository containing `workdir`, if any.
fn project_objects(workdir: &Path) -> Option<PathBuf> {
    let output = git_clean(&["rev-parse", "--git-common-dir"])
        .current_dir(workdir)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let common = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if common.is_empty() {
        return None;
    }
    let objects = canonical(&workdir.join(common)).join("objects");
    objects.is_dir().then_some(objects)
}

/// A path as a gitignore pattern that matches only itself.
fn literal_pattern(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for ch in path.chars() {
        if matches!(ch, '*' | '?' | '[' | ']' | '\\' | '!' | '#') {
            out.push('\\');
        }
        out.push(ch);
    }
    if out.ends_with(' ') {
        out.pop();
        out.push_str("\\ ");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    fn scratch(name: &str) -> PathBuf {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = home
            .join("Scratch/rhand/tmp/snapshots-tests")
            .join(format!("{}-{n}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("work")).unwrap();
        std::fs::create_dir_all(dir.join("session")).unwrap();
        dir
    }

    struct Fixture {
        dir: PathBuf,
        snaps: Snapshots,
    }

    impl Fixture {
        fn new(name: &str) -> Self {
            let dir = scratch(name);
            let snaps =
                Snapshots::in_root(&dir.join("store"), &dir.join("session"), &dir.join("work"));
            Self { dir, snaps }
        }

        fn work(&self) -> PathBuf {
            self.dir.join("work")
        }

        fn write(&self, path: &str, text: &str) {
            let full = self.work().join(path);
            if let Some(parent) = full.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(full, text).unwrap();
        }

        fn read(&self, path: &str) -> String {
            std::fs::read_to_string(self.work().join(path)).unwrap()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn git_project(dir: &Path, args: &[&str]) -> String {
        let mut cmd = git_clean(&[]);
        cmd.current_dir(dir)
            .arg("-c")
            .arg("user.name=test")
            .arg("-c")
            .arg("user.email=test@localhost")
            .args(args);
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    #[test]
    fn checkpoints_diff_and_undo_restore_files() {
        let f = Fixture::new("roundtrip");
        f.write("a.txt", "one\n");
        f.write("sub/b.txt", "two\n");
        f.write("gone.txt", "old\n");
        let first = f.snaps.checkpoint("first task").unwrap();
        assert_eq!(f.snaps.checkpoints().len(), 1);
        assert_eq!(f.snaps.checkpoints()[0].label, "first task");

        f.write("a.txt", "ONE\n");
        f.write("sub/b.txt", "TWO\n");
        std::fs::remove_file(f.work().join("gone.txt")).unwrap();
        f.write("new/deep.txt", "fresh\n");

        let all = f.snaps.diff(&first, None).unwrap();
        assert!(
            all.contains("a/a.txt") && all.contains("-one") && all.contains("+ONE"),
            "{all}"
        );
        assert!(all.contains("new/deep.txt"), "{all}");
        assert!(all.contains("gone.txt"), "{all}");
        let only_a = f.snaps.diff(&first, Some("a.txt")).unwrap();
        assert!(
            only_a.contains("a.txt") && !only_a.contains("sub/b.txt"),
            "{only_a}"
        );
        assert!(
            f.snaps
                .diff(&first, Some("sub"))
                .unwrap()
                .contains("sub/b.txt")
        );

        let restored = f.snaps.undo(&first).unwrap();
        assert_eq!(restored, ["a.txt", "gone.txt", "new/deep.txt", "sub/b.txt"]);
        assert_eq!(f.read("a.txt"), "one\n");
        assert_eq!(f.read("sub/b.txt"), "two\n");
        assert_eq!(f.read("gone.txt"), "old\n");
        assert!(
            !f.work().join("new").exists(),
            "empty new directories are pruned"
        );
        assert!(
            f.snaps.checkpoints().is_empty(),
            "the undone checkpoint is dropped"
        );
        assert_eq!(
            f.snaps.diff(&first, None).unwrap(),
            "",
            "nothing changed after undo"
        );
    }

    #[test]
    fn diff_without_changes_is_empty_and_unknown_commits_fail() {
        let f = Fixture::new("empty");
        f.write("a.txt", "one\n");
        let first = f.snaps.checkpoint("task").unwrap();
        assert_eq!(f.snaps.diff(&first, None).unwrap(), "");
        assert!(
            f.snaps
                .diff("0123456789012345678901234567890123456789", None)
                .is_err()
        );
        assert!(
            f.snaps
                .undo("0123456789012345678901234567890123456789")
                .is_err()
        );
        assert!(f.snaps.diff("", None).is_err());
        assert!(f.snaps.undo("").is_err());
    }

    #[test]
    fn checkpoints_persist_across_handles_and_undo_drops_the_tail() {
        let f = Fixture::new("handles");
        f.write("a.txt", "one\n");
        let first = f.snaps.checkpoint("first").unwrap();
        f.write("a.txt", "two\n");
        let second = f.snaps.checkpoint("second").unwrap();
        assert_ne!(first, second);
        let again = Snapshots::in_root(
            &f.dir.join("store"),
            &f.dir.join("session"),
            &f.dir.join("work"),
        );
        assert_eq!(again.checkpoints().len(), 2);
        f.write("a.txt", "three\n");
        let restored = again.undo(&second).unwrap();
        assert_eq!(restored, ["a.txt"]);
        assert_eq!(f.read("a.txt"), "two\n");
        assert_eq!(again.checkpoints().len(), 1);
        assert_eq!(again.checkpoints()[0].commit, first);
    }

    #[test]
    fn gitignore_and_large_files_are_left_out() {
        let f = Fixture::new("ignored");
        f.write(".gitignore", "ignored.txt\nbuild/\n");
        f.write("kept.txt", "a\n");
        f.write("ignored.txt", "a\n");
        f.write("build/out.txt", "a\n");
        let big = vec![b'x'; (MAX_FILE_BYTES + 1) as usize];
        std::fs::write(f.work().join("big.bin"), &big).unwrap();
        let first = f.snaps.checkpoint("before").unwrap();

        f.write("kept.txt", "b\n");
        f.write("ignored.txt", "b\n");
        f.write("build/out.txt", "b\n");
        std::fs::write(f.work().join("big.bin"), b"small now").unwrap();

        let diff = f.snaps.diff(&first, None).unwrap();
        assert!(diff.contains("kept.txt"), "{diff}");
        assert!(!diff.contains("ignored.txt"), "{diff}");
        assert!(!diff.contains("build/out.txt"), "{diff}");
        assert!(!diff.contains("big.bin"), "{diff}");

        let restored = f.snaps.undo(&first).unwrap();
        assert_eq!(restored, ["kept.txt"]);
        assert_eq!(f.read("kept.txt"), "a\n");
        assert_eq!(
            f.read("ignored.txt"),
            "b\n",
            "ignored files stay as the user left them"
        );
        assert_eq!(f.read("build/out.txt"), "b\n");
        assert_eq!(
            std::fs::read(f.work().join("big.bin")).unwrap(),
            b"small now"
        );
    }

    #[test]
    fn borrowing_objects_from_the_project_repo_is_read_only() {
        let f = Fixture::new("alternates");
        f.write("a.txt", "one\n");
        git_project(&f.work(), &["init", "-q"]);
        git_project(&f.work(), &["add", "-A"]);
        git_project(&f.work(), &["commit", "-qm", "initial"]);
        // `status` may refresh the index itself, so read the index after it.
        let status_before = git_project(&f.work(), &["status", "--porcelain"]);
        let head_before = git_project(&f.work(), &["rev-parse", "HEAD"]);
        let refs_before = git_project(&f.work(), &["for-each-ref"]);
        let index_before = std::fs::read(f.work().join(".git/index")).unwrap();

        let first = f.snaps.checkpoint("turn").unwrap();
        f.write("a.txt", "two\n");
        f.write("b.txt", "new\n");
        let _ = f.snaps.diff(&first, None).unwrap();
        f.snaps.undo(&first).unwrap();

        assert_eq!(
            std::fs::read(f.work().join(".git/index")).unwrap(),
            index_before
        );
        let alternates = f.snaps.git_dir.join("objects/info/alternates");
        let text = std::fs::read_to_string(&alternates).unwrap();
        let want = f.work().join(".git/objects").canonicalize().unwrap();
        assert_eq!(Path::new(text.trim()), want.as_path());
        assert!(f.snaps.git_dir.starts_with(f.dir.join("store")));
        assert!(!f.work().join(".git/snapshots").exists());
        assert_eq!(git_project(&f.work(), &["rev-parse", "HEAD"]), head_before);
        assert_eq!(git_project(&f.work(), &["for-each-ref"]), refs_before);
        assert_eq!(
            git_project(&f.work(), &["status", "--porcelain"]),
            status_before
        );
        assert_eq!(f.read("a.txt"), "one\n");
        assert!(!f.work().join("b.txt").exists());
    }

    #[test]
    fn a_nested_repository_is_never_overwritten() {
        let f = Fixture::new("nested");
        f.write("sub/a.txt", "one\n");
        let first = f.snaps.checkpoint("before").unwrap();
        std::fs::remove_dir_all(f.work().join("sub")).unwrap();
        f.write("sub/x.txt", "y\n");
        git_project(&f.work().join("sub"), &["init", "-q"]);
        git_project(&f.work().join("sub"), &["add", "-A"]);
        git_project(&f.work().join("sub"), &["commit", "-qm", "inner"]);
        let err = f.snaps.undo(&first).unwrap_err().to_string();
        assert!(err.contains("nested Git repository"), "{err}");
        assert_eq!(f.read("sub/x.txt"), "y\n");
    }

    #[test]
    fn works_from_a_home_folder_without_touching_the_default_store() {
        let f = Fixture::new("patterns");
        assert_eq!(literal_pattern("a b*c?.txt"), "a b\\*c\\?.txt");
        assert_eq!(literal_pattern("trailing "), "trailing\\ ");
        let home = crate::config::home();
        let snaps = Snapshots::new(&f.dir.join("session"), &home);
        assert!(snaps.disabled().is_some());
        assert!(snaps.checkpoint("x").is_err());
        assert_eq!(key(Path::new("/a/b")), key(Path::new("/a/b")));
        assert_ne!(key(Path::new("/a/b")), key(Path::new("/a/c")));
    }
    #[test]
    fn changes_lists_the_status_and_path_of_every_file() {
        let f = Fixture::new("changes");
        f.write("a.txt", "one\n");
        f.write("gone.txt", "old\n");
        let first = f.snaps.checkpoint("task").unwrap();
        f.write("a.txt", "two\n");
        std::fs::remove_file(f.work().join("gone.txt")).unwrap();
        f.write("new.txt", "fresh\n");
        let mut changes = f.snaps.changes(&first).unwrap();
        changes.sort_by(|a, b| a.1.cmp(&b.1));
        assert_eq!(
            changes,
            [
                ("M".to_string(), "a.txt".to_string()),
                ("D".to_string(), "gone.txt".to_string()),
                ("A".to_string(), "new.txt".to_string()),
            ]
        );
        assert!(f.snaps.changes("").is_err());
    }
}
