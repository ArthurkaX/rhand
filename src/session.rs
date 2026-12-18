//! Session directory: `$XDG_STATE_HOME/rhand/sessions/<timestamp>/`.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Session {
    pub dir: PathBuf,
}

impl Session {
    pub fn create() -> Result<Self> {
        let base = state_home().join("rhand/sessions");
        let stamp = timestamp(SystemTime::now());
        std::fs::create_dir_all(&base).with_context(|| format!("creating {}", base.display()))?;
        let mut dir = base.join(&stamp);
        let mut i = 1;
        while dir.exists() {
            dir = base.join(format!("{stamp}-{i}"));
            i += 1;
        }
        std::fs::create_dir_all(dir.join("output"))
            .with_context(|| format!("creating {}", dir.display()))?;
        std::fs::create_dir_all(dir.join("jobs"))?;
        Ok(Session { dir })
    }

    pub fn output_path(&self, n: u32) -> PathBuf {
        self.dir.join("output").join(format!("{n:03}.txt"))
    }

    pub fn job_log(&self, id: u32) -> PathBuf {
        self.dir.join("jobs").join(format!("job{id}.log"))
    }
}

pub fn state_home() -> PathBuf {
    std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::config::home().join(".local/state"))
}

/// Local timestamp `YYYYMMDD-HHMMSS`.
pub fn timestamp(t: SystemTime) -> String {
    let secs = t.duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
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

    #[test]
    fn converts_epoch_to_calendar_fields() {
        // 2026-12-18T13:45:01Z
        assert_eq!(civil(1_797_601_501), (2026, 12, 18, 13, 45, 1));
        assert_eq!(format_fields(civil(0)), "19700101-000000");
    }
}
