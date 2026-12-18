//! The terminal palette: two truecolor sets (dark and light), picked by the
//! config's `theme`, the terminal's background colour (OSC 11) or COLORFGBG.

use std::io::{IsTerminal, Write};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use ratatui::style::Color;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Dark,
    Light,
}

#[derive(Clone, Copy, Debug)]
pub struct Palette {
    pub accent: Color,
    pub text: Color,
    pub dim: Color,
    pub rule: Color,
    pub ok: Color,
    pub err: Color,
    pub warn: Color,
    pub code: Color,
    pub shell: Color,
    pub band: Color,
    pub str: Color,
    pub num: Color,
}

const fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::Rgb(r, g, b)
}

pub const DARK: Palette = Palette {
    accent: rgb(0xA4, 0x8B, 0xFF),
    text: rgb(0xF5, 0xF5, 0xF2),
    dim: rgb(0x9C, 0x9C, 0xA1),
    rule: rgb(0x55, 0x55, 0x5C),
    ok: rgb(0x5C, 0xC9, 0x8B),
    err: rgb(0xFF, 0x6B, 0x6B),
    warn: rgb(0xF2, 0xB8, 0x4B),
    code: rgb(0x8F, 0xB6, 0xFF),
    shell: rgb(0xFF, 0x4D, 0x8D),
    band: rgb(0x26, 0x26, 0x2B),
    str: rgb(0x9A, 0xD9, 0xAE),
    num: rgb(0xED, 0xC2, 0x7A),
};

pub const LIGHT: Palette = Palette {
    accent: rgb(0x6B, 0x3F, 0xF2),
    text: rgb(0x0B, 0x0B, 0x0C),
    dim: rgb(0x66, 0x66, 0x6B),
    rule: rgb(0xB4, 0xB4, 0xAE),
    ok: rgb(0x1A, 0x7F, 0x37),
    err: rgb(0xCF, 0x22, 0x2E),
    warn: rgb(0x8F, 0x5F, 0x00),
    code: rgb(0x2A, 0x5F, 0xD1),
    shell: rgb(0xD9, 0x2A, 0x5E),
    band: rgb(0xE9, 0xE9, 0xE4),
    str: rgb(0x22, 0x72, 0x3F),
    num: rgb(0x8A, 0x53, 0x00),
};

static ACTIVE: OnceLock<Palette> = OnceLock::new();

pub fn palette(mode: Mode) -> Palette {
    match mode {
        Mode::Dark => DARK,
        Mode::Light => LIGHT,
    }
}

/// Fixes the palette for the process; later calls keep the first one.
pub fn install(mode: Mode) {
    let _ = ACTIVE.set(palette(mode));
}

pub fn current() -> Palette {
    *ACTIVE.get_or_init(|| DARK)
}

/// `Some(mode)` for a named setting or the terminal's answer; `None` when it
/// has to be guessed.
pub fn detect(setting: Option<&str>) -> Mode {
    match setting {
        Some("dark") => return Mode::Dark,
        Some("light") => return Mode::Light,
        _ => {}
    }
    if let Some(mode) = ask_osc11() {
        return mode;
    }
    if let Some(mode) = colorfgbg(std::env::var("COLORFGBG").ok().as_deref()) {
        return mode;
    }
    Mode::Dark
}

/// Background from `COLORFGBG` ("15;0"): the last field is the background.
pub fn colorfgbg(value: Option<&str>) -> Option<Mode> {
    let bg: i64 = value?.split(';').next_back()?.trim().parse().ok()?;
    Some(if bg == 7 || bg == 15 {
        Mode::Light
    } else {
        Mode::Dark
    })
}

/// The background colour from an OSC 11 reply (`rgb:rrrr/gggg/bbbb`).
pub fn parse_osc11(reply: &str) -> Option<Mode> {
    let at = reply.find("rgb:")?;
    let rest = &reply[at + 4..];
    let mut parts = rest.split('/');
    let r = part(parts.next()?)?;
    let g = part(parts.next()?)?;
    let b = part(parts.next()?)?;
    let luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    Some(if luminance > 0.5 {
        Mode::Light
    } else {
        Mode::Dark
    })
}

fn part(text: &str) -> Option<f64> {
    let digits: String = text.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
    if digits.is_empty() || digits.len() > 4 {
        return None;
    }
    let value = u32::from_str_radix(&digits, 16).ok()? as f64;
    Some(value / (16f64.powi(digits.len() as i32) - 1.0))
}

/// Asks the terminal for its background (OSC 11). A terminal that does not
/// answer costs at most the timeout.
fn ask_osc11() -> Option<Mode> {
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return None;
    }
    crossterm::terminal::enable_raw_mode().ok()?;
    let mut out = std::io::stdout();
    let _ = out.write_all(b"\x1b]11;?\x1b\\");
    let _ = out.flush();
    let mut reply = Vec::new();
    let deadline = Instant::now() + Duration::from_millis(200);
    let stdin = std::io::stdin();
    let fd = stdin.as_fd();
    while Instant::now() < deadline && !ends(&reply) {
        let left = deadline.saturating_duration_since(Instant::now());
        let mut fds = [nix::poll::PollFd::new(fd, nix::poll::PollFlags::POLLIN)];
        let ready = nix::poll::poll(
            &mut fds,
            nix::poll::PollTimeout::try_from(left).unwrap_or(nix::poll::PollTimeout::ZERO),
        );
        match ready {
            Ok(n) if n > 0 => {
                let mut buf = [0u8; 64];
                match nix::unistd::read(fd, &mut buf) {
                    Ok(n) if n > 0 => reply.extend_from_slice(&buf[..n]),
                    _ => break,
                }
            }
            _ => break,
        }
    }
    let _ = crossterm::terminal::disable_raw_mode();
    parse_osc11(&String::from_utf8_lossy(&reply))
}

fn ends(reply: &[u8]) -> bool {
    reply.ends_with(b"\x07") || reply.ends_with(b"\x1b\\")
}

use std::os::fd::AsFd;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_background_from_an_osc_reply() {
        assert_eq!(
            parse_osc11("\x1b]11;rgb:0000/0000/0000\x07"),
            Some(Mode::Dark)
        );
        assert_eq!(
            parse_osc11("\x1b]11;rgb:ffff/ffff/ffff\x1b\\"),
            Some(Mode::Light)
        );
        assert_eq!(parse_osc11("rgb:f5f5/f5f5/f2f2"), Some(Mode::Light));
        assert_eq!(parse_osc11("rgb:1a1a/1a1a/1e1e"), Some(Mode::Dark));
        assert_eq!(parse_osc11("nothing"), None);
    }

    #[test]
    fn falls_back_to_colorfgbg() {
        assert_eq!(colorfgbg(Some("0;15")), Some(Mode::Light));
        assert_eq!(colorfgbg(Some("0;7")), Some(Mode::Light));
        assert_eq!(colorfgbg(Some("15;0")), Some(Mode::Dark));
        assert_eq!(colorfgbg(Some("garbage")), None);
        assert_eq!(colorfgbg(None), None);
    }

    #[test]
    fn a_named_setting_wins() {
        assert_eq!(detect(Some("light")), Mode::Light);
        assert_eq!(detect(Some("dark")), Mode::Dark);
        assert_eq!(detect(Some("auto")), detect(None));
    }

    #[test]
    fn the_palettes_have_truecolor() {
        assert!(matches!(
            palette(Mode::Dark).accent,
            Color::Rgb(0xA4, 0x8B, 0xFF)
        ));
        assert!(matches!(
            palette(Mode::Light).band,
            Color::Rgb(0xE9, 0xE9, 0xE4)
        ));
    }
}
