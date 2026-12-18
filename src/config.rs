//! Configuration: `$XDG_CONFIG_HOME/rhand/config.toml` (or `-c path`), overridden by CLI flags.

use anyhow::{Context, Result, bail};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Reasoning effort levels offered by `/effort` when the service publishes none.
pub const EFFORTS: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];

/// `/autocompact` choice or `autocompact` config value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Autocompact {
    Off,
    Limit(u64),
}

impl Autocompact {
    pub fn threshold(self) -> Option<u64> {
        match self {
            Self::Off => None,
            Self::Limit(tokens) => Some(tokens),
        }
    }
}

impl Serialize for Autocompact {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Off => serializer.serialize_str("off"),
            Self::Limit(tokens) => serializer.serialize_u64(*tokens),
        }
    }
}

impl<'de> Deserialize<'de> for Autocompact {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl serde::de::Visitor<'_> for Visitor {
            type Value = Autocompact;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a positive token budget or \"off\"")
            }
            fn visit_u64<E: serde::de::Error>(
                self,
                value: u64,
            ) -> std::result::Result<Self::Value, E> {
                if value == 0 {
                    Err(E::custom("autocompact must be positive or \"off\""))
                } else {
                    Ok(Autocompact::Limit(value))
                }
            }
            fn visit_i64<E: serde::de::Error>(
                self,
                value: i64,
            ) -> std::result::Result<Self::Value, E> {
                if value <= 0 {
                    Err(E::custom("autocompact must be positive or \"off\""))
                } else {
                    Ok(Autocompact::Limit(value as u64))
                }
            }
            fn visit_str<E: serde::de::Error>(
                self,
                value: &str,
            ) -> std::result::Result<Self::Value, E> {
                if value.eq_ignore_ascii_case("off") {
                    Ok(Autocompact::Off)
                } else {
                    Err(E::custom(
                        "autocompact must be a positive token budget or \"off\"",
                    ))
                }
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ProviderKind {
    Anthropic,
    Openai,
}

impl std::str::FromStr for ProviderKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "anthropic" => Ok(Self::Anthropic),
            "openai" => Ok(Self::Openai),
            other => bail!("unknown provider {other:?} (expected anthropic or openai)"),
        }
    }
}

/// Prices in USD per million tokens.
#[allow(dead_code)] // used by the meter in step 3
#[derive(Clone, Copy, Debug, Deserialize, Default)]
pub struct Price {
    pub input: f64,
    pub output: f64,
    #[serde(default)]
    pub cache_read: f64,
    #[serde(default)]
    pub cache_write: f64,
}

#[derive(Clone, Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct File {
    provider: Option<ProviderKind>,
    model: Option<String>,
    base_url: Option<String>,
    api_key: Option<String>,
    api_key_file: Option<String>,
    api_key_env: Option<String>,
    max_tokens: Option<u32>,
    effort: Option<String>,
    theme: Option<String>,
    context_window: Option<u64>,
    autocompact: Option<Autocompact>,
    /// Old key, ignored with a warning; use `autocompact`.
    compact_at: Option<toml::Value>,
    max_turns: Option<u32>,
    output_limit: Option<usize>,
    default_timeout: Option<u64>,
    price: Option<Price>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub provider: ProviderKind,
    pub model: String,
    pub base_url: String,
    pub api_key: String,
    /// Send the key as `Authorization: Bearer` (it came from `ANTHROPIC_AUTH_TOKEN`).
    pub auth_bearer: bool,
    pub max_tokens: u32,
    pub effort: Option<String>,
    /// "auto" (the terminal background), "dark" or "light".
    pub theme: Option<String>,
    pub context_window: u64,
    /// Rolling compaction threshold; `None` means disabled (window fallback only).
    pub autocompact: Option<u64>,
    pub max_turns: u32,
    /// Max characters of tool output kept in history (head + tail).
    pub output_limit: usize,
    pub default_timeout: u64,
    #[allow(dead_code)] // used by the meter in step 3
    pub price: Option<Price>,
    /// Extra headers sent with every provider request (`[headers]`).
    pub headers: HeaderMap,
}

pub fn default_path() -> PathBuf {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".config"));
    base.join("rhand/config.toml")
}

pub fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| "/".into())
}

pub fn load(
    path: Option<PathBuf>,
    provider: Option<ProviderKind>,
    model: Option<String>,
) -> Result<Config> {
    let explicit = path.is_some();
    let path = path.unwrap_or_else(default_path);
    let file: File = match std::fs::read_to_string(&path) {
        Ok(s) => toml::from_str(&s).with_context(|| format!("parsing {}", path.display()))?,
        Err(e) if !explicit && e.kind() == std::io::ErrorKind::NotFound => File::default(),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };

    let provider = provider
        .or(file.provider)
        .unwrap_or(ProviderKind::Anthropic);
    let (def_url, def_env, def_model) = match provider {
        ProviderKind::Anthropic => (
            "https://api.anthropic.com",
            "ANTHROPIC_API_KEY",
            "claude-opus-5-5",
        ),
        ProviderKind::Openai => ("https://api.openai.com/v1", "OPENAI_API_KEY", ""),
    };
    let model = model
        .or(file.model)
        .unwrap_or_else(|| def_model.to_string());
    if model.is_empty() {
        bail!(
            "no model set: add `model = \"...\"` to {} or pass -m",
            path.display()
        );
    }
    let env_name = file
        .api_key_env
        .clone()
        .unwrap_or_else(|| def_env.to_string());
    let (api_key, auth_bearer) = match file.api_key {
        Some(k) => (k, false),
        None => match file.api_key_file {
            Some(path) => (read_key_file(&path)?, false),
            None => match std::env::var(&env_name) {
                Ok(k) => (k, env_name == "ANTHROPIC_AUTH_TOKEN"),
                Err(_) => match provider {
                    ProviderKind::Anthropic => match std::env::var("ANTHROPIC_AUTH_TOKEN") {
                        Ok(k) => (k, true),
                        Err(_) => (String::new(), false),
                    },
                    ProviderKind::Openai => (String::new(), false),
                },
            },
        },
    };
    let theme = file.theme.clone();
    if let Some(mode) = &theme
        && !matches!(mode.as_str(), "auto" | "dark" | "light")
    {
        bail!("theme must be auto, dark or light, not {mode:?}");
    }
    let price = file.price.or_else(|| known_price(&model));
    let headers = parse_headers(file.headers)?;
    let context_window = file.context_window.unwrap_or(match provider {
        ProviderKind::Anthropic if model != "claude-haiku-4-5" => 1_000_000,
        _ => 128_000,
    });
    if file.compact_at.is_some() {
        eprintln!("[rh] warning: compact_at is ignored; use autocompact = 300000 or \"off\"");
    }
    let autocompact = file.autocompact.and_then(Autocompact::threshold);

    Ok(Config {
        provider,
        model,
        base_url: file
            .base_url
            .unwrap_or_else(|| def_url.to_string())
            .trim_end_matches('/')
            .to_string(),
        api_key,
        auth_bearer,
        max_tokens: file.max_tokens.unwrap_or(32_000),
        // As in freehand: reasoning effort `high` unless the config says otherwise.
        effort: file.effort.or(Some("high".into())),
        theme,
        context_window,
        autocompact,
        max_turns: file.max_turns.unwrap_or(300),
        output_limit: file.output_limit.unwrap_or(40_000),
        default_timeout: file.default_timeout.unwrap_or(120),
        price,
        headers,
    })
}

/// Parses the `[headers]` table into validated HTTP headers.
fn parse_headers(raw: BTreeMap<String, String>) -> Result<HeaderMap> {
    let mut headers = HeaderMap::new();
    for (name, value) in raw {
        let key = HeaderName::from_bytes(name.as_bytes())
            .with_context(|| format!("invalid header name {name:?} in [headers]"))?;
        let val = HeaderValue::from_str(&value)
            .with_context(|| format!("invalid value for header {name:?} in [headers]"))?;
        headers.insert(key, val);
    }
    Ok(headers)
}

/// Expands a leading `~` to the home directory.
fn expand_tilde(path: &str) -> PathBuf {
    if path == "~" {
        return home();
    }
    match path.strip_prefix("~/") {
        Some(rest) => home().join(rest),
        None => PathBuf::from(path),
    }
}

/// Reads an API key from a file, trimming trailing whitespace and newlines.
fn read_key_file(path: &str) -> Result<String> {
    let path = expand_tilde(path);
    let key = std::fs::read_to_string(&path)
        .with_context(|| format!("reading api_key_file {}", path.display()))?;
    Ok(key.trim().to_string())
}

fn known_price(model: &str) -> Option<Price> {
    let (i, o, r) = match model {
        "claude-opus-5-5" => (4.0, 20.0, 0.20),
        "claude-sonnet-5-5" => (2.0, 10.0, 0.10),
        "claude-haiku-5-5" => (0.10, 0.50, 0.01),
        "claude-fable-5-2" => (8.0, 40.0, 0.20),
        _ => return None,
    };
    Some(Price {
        input: i,
        output: o,
        cache_read: r,
        cache_write: i * 1.25,
    })
}

#[cfg(test)]
pub fn test_config() -> Config {
    Config {
        provider: ProviderKind::Anthropic,
        model: "claude-opus-5-5".into(),
        base_url: "https://api.anthropic.com".into(),
        api_key: "test-key".into(),
        auth_bearer: false,
        max_tokens: 32_000,
        effort: Some("high".into()),
        theme: None,
        context_window: 1_000_000,
        autocompact: None,
        max_turns: 300,
        output_limit: 40_000,
        default_timeout: 120,
        price: None,
        headers: HeaderMap::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str, body: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("rh-config-{}-{name}", std::process::id()));
        std::fs::write(&path, body).unwrap();
        path
    }

    fn load_file(cfg: &std::path::Path) -> Result<Config> {
        load(Some(cfg.to_path_buf()), None, None)
    }

    #[test]
    fn reads_the_theme_setting() {
        let cfg = temp(
            "theme.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\ntheme = \"light\"\n",
        );
        assert_eq!(load_file(&cfg).unwrap().theme.as_deref(), Some("light"));
        let _ = std::fs::remove_file(cfg);
        let bad = temp(
            "theme-bad.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\ntheme = \"sepia\"\n",
        );
        assert!(load_file(&bad).is_err());
        let _ = std::fs::remove_file(bad);
    }

    #[test]
    fn parses_provider_names() {
        assert_eq!(
            "anthropic".parse::<ProviderKind>().unwrap(),
            ProviderKind::Anthropic
        );
        assert_eq!(
            "openai".parse::<ProviderKind>().unwrap(),
            ProviderKind::Openai
        );
        assert!("other".parse::<ProviderKind>().is_err());
    }

    #[test]
    fn reads_api_key_file_and_trims_it() {
        let path = temp("key", "  sk-from-file\n\n");
        assert_eq!(
            read_key_file(&path.display().to_string()).unwrap(),
            "sk-from-file"
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn api_key_beats_file_and_env() {
        let path = temp(
            "priority-key.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"inline\"\n\
             api_key_file = \"/nonexistent/rhand-key\"\napi_key_env = \"PATH\"\n",
        );
        // The unreadable file is never touched, so no error either.
        assert_eq!(load_file(&path).unwrap().api_key, "inline");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn api_key_file_beats_env() {
        let key = temp("priority-file-key", "sk-from-file\n");
        let cfg = temp(
            "priority-file.toml",
            &format!(
                "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key_file = {:?}\napi_key_env = \"PATH\"\n",
                key.display().to_string()
            ),
        );
        assert_eq!(load_file(&cfg).unwrap().api_key, "sk-from-file");
        let _ = std::fs::remove_file(key);
        let _ = std::fs::remove_file(cfg);
    }

    #[test]
    fn unreadable_api_key_file_reports_the_path() {
        let cfg = temp(
            "missing-key.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key_file = \"/nonexistent/rhand-key\"\n",
        );
        let err = load_file(&cfg).unwrap_err().to_string();
        assert!(err.contains("/nonexistent/rhand-key"), "{err}");
        assert!(err.contains("api_key_file"), "{err}");
        let _ = std::fs::remove_file(cfg);
    }

    #[test]
    fn reads_custom_headers() {
        let path = temp(
            "headers.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\n\
             [headers]\nx-custom-session = \"ses_example_12345\"\n\
             x-custom-session-2 = \"ses_example_12345\"\n",
        );
        let cfg = load_file(&path).unwrap();
        assert_eq!(
            cfg.headers
                .get("x-custom-session")
                .and_then(|v| v.to_str().ok()),
            Some("ses_example_12345")
        );
        assert_eq!(
            cfg.headers
                .get("x-custom-session-2")
                .and_then(|v| v.to_str().ok()),
            Some("ses_example_12345")
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_invalid_custom_headers() {
        let bad = temp(
            "headers-bad-name.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\n[headers]\n\"bad header\" = \"x\"\n",
        );
        let err = load_file(&bad).unwrap_err().to_string();
        assert!(err.contains("bad header"), "{err}");
        let _ = std::fs::remove_file(bad);
        let bad = temp(
            "headers-bad-value.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\n[headers]\nx-test = \"bad\\nvalue\"\n",
        );
        let err = load_file(&bad).unwrap_err().to_string();
        assert!(err.contains("x-test"), "{err}");
        let _ = std::fs::remove_file(bad);
    }

    #[test]
    fn expands_leading_tilde_only() {
        assert_eq!(
            expand_tilde("~/keys/anthropic"),
            home().join("keys/anthropic")
        );
        assert_eq!(expand_tilde("~"), home());
        assert_eq!(expand_tilde("/abs/key"), PathBuf::from("/abs/key"));
        assert_eq!(expand_tilde("keys/~mid"), PathBuf::from("keys/~mid"));
    }

    #[test]
    fn reads_autocompact_budget_and_off_and_ignores_compact_at() {
        let cfg = temp(
            "autocompact.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\nautocompact = 300000\n",
        );
        assert_eq!(load_file(&cfg).unwrap().autocompact, Some(300_000));
        let _ = std::fs::remove_file(cfg);
        let off = temp(
            "autocompact-off.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\nautocompact = \"off\"\n",
        );
        assert_eq!(load_file(&off).unwrap().autocompact, None);
        let _ = std::fs::remove_file(off);
        let old = temp(
            "compact-at.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\ncompact_at = 0.8\n",
        );
        assert_eq!(load_file(&old).unwrap().autocompact, None);
        let _ = std::fs::remove_file(old);
        let bad = temp(
            "autocompact-bad.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\nautocompact = \"soon\"\n",
        );
        assert!(load_file(&bad).is_err());
        let _ = std::fs::remove_file(bad);
    }
}
