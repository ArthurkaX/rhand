//! Configuration in layers, the closest winning: the global
//! `$XDG_CONFIG_HOME/rhand/config.toml` (or `--config path`), the remembered
//! `/model` `/effort` `/autocompact` choices, the folder's `.rhand/config.toml`,
//! the session's own choices, then the CLI flags.

use anyhow::{Context, Result, bail};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Reasoning effort levels offered by `/effort` when the service publishes none.
pub const EFFORTS: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];

/// Autocompact budget when no config layer or choice sets one.
const DEFAULT_AUTOCOMPACT: u64 = 300_000;
/// Share of the autocompact budget above which a new task compacts first.
const DEFAULT_COMPACT_ON_TASK_AT: f64 = 0.75;
/// Reasoning effort of compaction summaries.
const DEFAULT_COMPACT_EFFORT: &str = "low";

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

/// Choices made in the interface rather than in a config file: the last
/// `/model`, `/effort` and `/autocompact` (remembered globally) or the ones a
/// session ran with (kept in its `session.json`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Choices {
    pub model: Option<String>,
    pub effort: Option<String>,
    pub autocompact: Option<Autocompact>,
}

impl Choices {
    /// The choices as a config layer; an empty model or an unknown effort is skipped.
    fn layer(&self) -> File {
        File {
            model: self
                .model
                .as_deref()
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(str::to_string),
            effort: self
                .effort
                .clone()
                .filter(|e| EFFORTS.contains(&e.as_str())),
            autocompact: self.autocompact,
            ..File::default()
        }
    }
}

/// Where the configuration comes from, kept so a session opened in another
/// folder can be configured again for that folder.
#[derive(Clone, Debug, Default)]
pub struct Source {
    /// `--config`; `None` means the default global path.
    pub path: Option<PathBuf>,
    pub provider: Option<ProviderKind>,
    pub model: Option<String>,
    /// The remembered interface choices.
    pub remembered: Choices,
}

impl Source {
    /// The configuration for a session working in `cwd` that ran with `session`.
    pub fn resolve(&self, cwd: &std::path::Path, session: &Choices) -> Result<Config> {
        let folder = folder_path(cwd, &self.path.clone().unwrap_or_else(default_path));
        load_layers(
            self.path.clone(),
            folder.as_deref(),
            &self.remembered,
            session,
            self.provider,
            self.model.clone(),
        )
    }
}

/// The folder config: the nearest `.rhand/config.toml` in `cwd` or above it,
/// unless that is the global config itself.
pub fn folder_path(cwd: &std::path::Path, global: &std::path::Path) -> Option<PathBuf> {
    cwd.ancestors()
        .map(|dir| dir.join(".rhand/config.toml"))
        .find(|p| p.is_file() && !same_file(p, global))
}

fn same_file(a: &std::path::Path, b: &std::path::Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// Keys a folder config may not set: a repository must not be able to send the
/// key somewhere else or swap the credentials.
const GLOBAL_ONLY: [&str; 6] = [
    "provider",
    "base_url",
    "api_key",
    "api_key_file",
    "api_key_env",
    "headers",
];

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
    /// Reasoning effort for compaction summaries; unset means `low`.
    compact_effort: Option<String>,
    /// Share of the autocompact threshold that triggers compaction on a new task.
    compact_on_task_at: Option<f64>,
    theme: Option<String>,
    context_window: Option<u64>,
    autocompact: Option<Autocompact>,
    /// Old key, ignored with a warning; use `autocompact`.
    compact_at: Option<toml::Value>,
    max_turns: Option<u32>,
    output_limit: Option<usize>,
    /// Seconds a bash command or job wait runs before returning control.
    check_interval: Option<u64>,
    /// Whether a long command is watched by the rule-based watchdog.
    watch: Option<bool>,
    /// Seconds a suspicious line waits for continued output before waking the model.
    react: Option<u64>,
    /// Seconds without new output before the watchdog wakes the model.
    stall: Option<u64>,
    /// Maximum seconds a wait may run before the watchdog wakes the model anyway.
    watch_max: Option<u64>,
    /// Include the project data block in task user messages (on by default).
    prefetch: Option<bool>,
    /// Deprecated: parsed for compatibility with old configs and ignored.
    #[allow(dead_code)]
    default_timeout: Option<u64>,
    price: Option<Price>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
}

impl File {
    /// `top` over `self`, key by key; `[headers]` entries are merged.
    fn overlay(mut self, top: File) -> File {
        macro_rules! take {
            ($($f:ident),*) => { $( if top.$f.is_some() { self.$f = top.$f; } )* };
        }
        take!(
            provider,
            model,
            base_url,
            api_key,
            api_key_file,
            api_key_env,
            max_tokens,
            effort,
            compact_effort,
            compact_on_task_at,
            theme,
            context_window,
            autocompact,
            compact_at,
            max_turns,
            output_limit,
            check_interval,
            watch,
            react,
            stall,
            watch_max,
            prefetch,
            default_timeout,
            price
        );
        self.headers.extend(top.headers);
        self
    }

    /// Drops the keys a folder config may not set, naming them in a warning.
    fn strip_global_only(&mut self, path: &std::path::Path) -> Vec<&'static str> {
        let mut dropped = Vec::new();
        macro_rules! drop_key {
            ($($f:ident),*) => { $( if self.$f.take().is_some() { dropped.push(stringify!($f)); } )* };
        }
        drop_key!(provider, base_url, api_key, api_key_file, api_key_env);
        if !self.headers.is_empty() {
            self.headers.clear();
            dropped.push("headers");
        }
        debug_assert!(dropped.iter().all(|k| GLOBAL_ONLY.contains(k)));
        if !dropped.is_empty() {
            eprintln!(
                "[rh] warning: {} ignored in {}: only the global config sets them",
                dropped.join(", "),
                path.display()
            );
        }
        dropped
    }

    /// Turns the merged configuration layers into the final [Config].
    fn into_config(
        self,
        path: &std::path::Path,
        provider: Option<ProviderKind>,
        model: Option<String>,
    ) -> Result<Config> {
        let provider = provider
            .or(self.provider)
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
            .or(self.model)
            .unwrap_or_else(|| def_model.to_string());
        if model.is_empty() {
            bail!(
                "no model set: add `model = \"...\"` to {} or pass -m",
                path.display()
            );
        }
        let env_name = self
            .api_key_env
            .clone()
            .unwrap_or_else(|| def_env.to_string());
        let (api_key, auth_bearer) = match self.api_key {
            Some(k) => (k, false),
            None => match self.api_key_file {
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
        let theme = self.theme.clone();
        if let Some(mode) = &theme
            && !matches!(mode.as_str(), "auto" | "dark" | "light")
        {
            bail!("theme must be auto, dark or light, not {mode:?}");
        }
        let price = self.price.or_else(|| known_price(&model));
        let headers = parse_headers(self.headers)?;
        let context_window = self.context_window.unwrap_or(match provider {
            ProviderKind::Anthropic if model != "claude-haiku-4-5" => 1_000_000,
            _ => 128_000,
        });
        if self.compact_at.is_some() {
            eprintln!("[rh] warning: compact_at is ignored; use autocompact = 300000 or \"off\"");
        }
        let autocompact = self
            .autocompact
            .unwrap_or(Autocompact::Limit(DEFAULT_AUTOCOMPACT))
            .threshold();
        let compact_on_task_at = self
            .compact_on_task_at
            .unwrap_or(DEFAULT_COMPACT_ON_TASK_AT);
        if !compact_on_task_at.is_finite() || compact_on_task_at <= 0.0 || compact_on_task_at > 1.0
        {
            bail!(
                "compact_on_task_at must be greater than 0 and at most 1, not {compact_on_task_at}"
            );
        }
        if provider == ProviderKind::Anthropic {
            for (key, value) in [
                ("effort", self.effort.as_deref()),
                ("compact_effort", self.compact_effort.as_deref()),
            ] {
                if value.is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "none" | "off"))
                {
                    bail!(
                        "{key} = {value:?} is not supported by anthropic; use low, medium, high, xhigh or max"
                    );
                }
            }
        }

        // Reasoning switched off with `effort` stays off for summaries too.
        let reasoning_off = self
            .effort
            .as_deref()
            .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "none" | "off"));
        let compact_effort = self
            .compact_effort
            .or_else(|| (!reasoning_off).then(|| DEFAULT_COMPACT_EFFORT.into()));

        Ok(Config {
            provider,
            model,
            base_url: self
                .base_url
                .unwrap_or_else(|| def_url.to_string())
                .trim_end_matches('/')
                .to_string(),
            api_key,
            auth_bearer,
            max_tokens: self.max_tokens.unwrap_or(32_000),
            // As in freehand: reasoning effort `high` unless the config says otherwise.
            effort: self.effort.or(Some("high".into())),
            compact_effort,
            compact_on_task_at,
            theme,
            context_window,
            autocompact,
            max_turns: self.max_turns.unwrap_or(300),
            output_limit: self.output_limit.unwrap_or(40_000),
            check_interval: self.check_interval.filter(|&s| s > 0).unwrap_or(60),
            watch: self.watch.unwrap_or(true),
            react: self.react.filter(|&s| s > 0).unwrap_or(10),
            stall: self.stall.filter(|&s| s > 0).unwrap_or(300),
            watch_max: self.watch_max.filter(|&s| s > 0).unwrap_or(1800),
            prefetch: self.prefetch.unwrap_or(true),
            price,
            headers,
        })
    }
}

fn read_file(path: &std::path::Path, missing_ok: bool) -> Result<File> {
    match std::fs::read_to_string(path) {
        Ok(s) => toml::from_str(&s).with_context(|| format!("parsing {}", path.display())),
        Err(e) if missing_ok && e.kind() == std::io::ErrorKind::NotFound => Ok(File::default()),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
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
    /// Reasoning effort for compaction summaries; `None` follows `effort`.
    pub compact_effort: Option<String>,
    /// Context share of the autocompact threshold that compacts a new task.
    pub compact_on_task_at: f64,
    /// "auto" (the terminal background), "dark" or "light".
    pub theme: Option<String>,
    pub context_window: u64,
    /// Rolling compaction threshold; `None` means disabled (window fallback only).
    pub autocompact: Option<u64>,
    pub max_turns: u32,
    /// Max characters of tool output kept in history (head + tail).
    pub output_limit: usize,
    /// Seconds a bash command or job wait runs before returning control.
    pub check_interval: u64,
    /// Watch long commands with rules instead of waking the model at every check.
    pub watch: bool,
    /// Seconds a suspicious line waits for continued output before waking the model.
    pub react: u64,
    /// Seconds without new output before the watchdog wakes the model.
    pub stall: u64,
    /// Maximum seconds a wait may run before the watchdog wakes the model anyway.
    pub watch_max: u64,
    /// Whether task messages get the project prefetch block (on by default).
    pub prefetch: bool,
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

#[cfg(test)]
pub fn load(
    path: Option<PathBuf>,
    provider: Option<ProviderKind>,
    model: Option<String>,
) -> Result<Config> {
    load_layers(
        path,
        None,
        &Choices::default(),
        &Choices::default(),
        provider,
        model,
    )
}

fn load_layers(
    path: Option<PathBuf>,
    folder: Option<&std::path::Path>,
    remembered: &Choices,
    session: &Choices,
    provider: Option<ProviderKind>,
    model: Option<String>,
) -> Result<Config> {
    let explicit = path.is_some();
    let path = path.unwrap_or_else(default_path);
    let mut file = read_file(&path, !explicit)?.overlay(remembered.layer());
    if let Some(folder) = folder {
        let mut local = read_file(folder, false)?;
        local.strip_global_only(folder);
        file = file.overlay(local);
    }
    let file = file.overlay(session.layer());
    file.into_config(&path, provider, model)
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
        compact_effort: None,
        compact_on_task_at: 0.4,
        theme: None,
        context_window: 1_000_000,
        autocompact: None,
        max_turns: 300,
        output_limit: 40_000,
        check_interval: 60,
        watch: true,
        react: 10,
        stall: 300,
        watch_max: 1800,
        prefetch: false,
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
    fn compact_effort_defaults_to_low_unless_reasoning_is_off() {
        for (name, effort, expected) in [
            ("unset", "", Some("low")),
            ("max", "effort = \"max\"\n", Some("low")),
            ("none", "effort = \"none\"\n", None),
        ] {
            let cfg = temp(
                &format!("compact-effort-default-{name}.toml"),
                &format!("provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\n{effort}"),
            );
            assert_eq!(
                load_file(&cfg).unwrap().compact_effort.as_deref(),
                expected,
                "{name}"
            );
            let _ = std::fs::remove_file(cfg);
        }
    }

    #[test]
    fn reads_compact_effort_and_rejects_anthropic_none_or_off() {
        let cfg = temp(
            "compact-effort.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\ncompact_effort = \"none\"\n",
        );
        let loaded = load_file(&cfg).unwrap();
        assert_eq!(loaded.effort.as_deref(), Some("high"));
        assert_eq!(loaded.compact_effort.as_deref(), Some("none"));
        let _ = std::fs::remove_file(cfg);

        for key in ["compact_effort", "effort"] {
            let bad = temp(
                &format!("compact-effort-anth-{key}.toml"),
                &format!(
                    "provider = \"anthropic\"\nmodel = \"claude-opus-5-5\"\napi_key = \"k\"\n{key} = \"off\"\n"
                ),
            );
            let err = load_file(&bad).unwrap_err().to_string();
            assert!(err.contains(key) && err.contains("anthropic"), "{err}");
            let _ = std::fs::remove_file(bad);
        }
    }

    #[test]
    fn reads_prefetch_and_defaults_to_on() {
        let default = temp(
            "prefetch-default.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\n",
        );
        assert!(load_file(&default).unwrap().prefetch);
        let _ = std::fs::remove_file(default);
        let off = temp(
            "prefetch-off.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\nprefetch = false\n",
        );
        assert!(!load_file(&off).unwrap().prefetch);
        let _ = std::fs::remove_file(off);
        let on = temp(
            "prefetch-on.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\nprefetch = true\n",
        );
        assert!(load_file(&on).unwrap().prefetch);
        let _ = std::fs::remove_file(on);
    }

    #[test]
    fn reads_check_interval_and_ignores_deprecated_default_timeout() {
        let cfg = temp(
            "check-interval.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\ncheck_interval = 15\ndefault_timeout = 5\n",
        );
        let loaded = load_file(&cfg).unwrap();
        assert_eq!(loaded.check_interval, 15);
        let _ = std::fs::remove_file(cfg);
        let default = temp(
            "check-interval-default.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\n",
        );
        assert_eq!(load_file(&default).unwrap().check_interval, 60);
        let _ = std::fs::remove_file(default);
        let zero = temp(
            "check-interval-zero.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\ncheck_interval = 0\n",
        );
        assert_eq!(load_file(&zero).unwrap().check_interval, 60);
        let _ = std::fs::remove_file(zero);
    }

    #[test]
    fn reads_watch_settings() {
        let default = temp(
            "watch-default.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\n",
        );
        let loaded = load_file(&default).unwrap();
        assert!(loaded.watch);
        assert_eq!(loaded.react, 10);
        assert_eq!(loaded.stall, 300);
        assert_eq!(loaded.watch_max, 1800);
        let _ = std::fs::remove_file(default);
        let cfg = temp(
            "watch.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\nwatch = false\nreact = 3\nstall = 40\nwatch_max = 90\n",
        );
        let loaded = load_file(&cfg).unwrap();
        assert!(!loaded.watch);
        assert_eq!(loaded.react, 3);
        assert_eq!(loaded.stall, 40);
        assert_eq!(loaded.watch_max, 90);
        let _ = std::fs::remove_file(cfg);
        let zero = temp(
            "watch-zero.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\nreact = 0\nstall = 0\nwatch_max = 0\n",
        );
        let loaded = load_file(&zero).unwrap();
        assert_eq!(loaded.react, 10);
        assert_eq!(loaded.stall, 300);
        assert_eq!(loaded.watch_max, 1800);
        let _ = std::fs::remove_file(zero);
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
             [headers]\nx-custom-session = \"ses_example\"\n\
             x-custom-source = \"rh-test\"\n",
        );
        let cfg = load_file(&path).unwrap();
        assert_eq!(
            cfg.headers
                .get("x-custom-session")
                .and_then(|v| v.to_str().ok()),
            Some("ses_example")
        );
        assert_eq!(
            cfg.headers
                .get("x-custom-source")
                .and_then(|v| v.to_str().ok()),
            Some("rh-test")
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
        // The ignored key leaves the default budget in place.
        assert_eq!(load_file(&old).unwrap().autocompact, Some(300_000));
        let _ = std::fs::remove_file(old);
        let bad = temp(
            "autocompact-bad.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\nautocompact = \"soon\"\n",
        );
        assert!(load_file(&bad).is_err());
        let _ = std::fs::remove_file(bad);
    }

    #[test]
    fn reads_compact_on_task_at_and_rejects_out_of_range() {
        let default = temp(
            "compact-on-task-default.toml",
            "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\n",
        );
        assert_eq!(load_file(&default).unwrap().compact_on_task_at, 0.75);
        let _ = std::fs::remove_file(default);
        for (name, value, expected) in [
            ("compact-on-task-half.toml", "0.5", 0.5),
            ("compact-on-task-one.toml", "1", 1.0),
        ] {
            let cfg = temp(
                name,
                &format!(
                    "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\ncompact_on_task_at = {value}\n"
                ),
            );
            assert_eq!(load_file(&cfg).unwrap().compact_on_task_at, expected);
            let _ = std::fs::remove_file(cfg);
        }
        for (name, value) in [
            ("compact-on-task-zero.toml", "0"),
            ("compact-on-task-neg.toml", "-0.1"),
            ("compact-on-task-high.toml", "1.1"),
            ("compact-on-task-nan.toml", "nan"),
            ("compact-on-task-text.toml", "\"often\""),
        ] {
            let cfg = temp(
                name,
                &format!(
                    "provider = \"openai\"\nmodel = \"gpt-5\"\napi_key = \"k\"\ncompact_on_task_at = {value}\n"
                ),
            );
            let err = format!("{:#}", load_file(&cfg).unwrap_err());
            assert!(
                err.contains("compact_on_task_at") || err.contains("invalid type"),
                "{name}: {err}"
            );
            let _ = std::fs::remove_file(cfg);
        }
    }

    fn layered(
        global: &str,
        folder: Option<&str>,
        remembered: Choices,
        session: Choices,
    ) -> Config {
        let dir = std::env::temp_dir().join(format!(
            "rh-layers-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let work = dir.join("repo/sub");
        std::fs::create_dir_all(&work).unwrap();
        let global_path = dir.join("global.toml");
        std::fs::write(&global_path, global).unwrap();
        if let Some(body) = folder {
            std::fs::create_dir_all(dir.join("repo/.rhand")).unwrap();
            std::fs::write(dir.join("repo/.rhand/config.toml"), body).unwrap();
        }
        let source = Source {
            path: Some(global_path),
            remembered,
            ..Source::default()
        };
        let cfg = source.resolve(&work, &session).unwrap();
        let _ = std::fs::remove_dir_all(dir);
        cfg
    }

    const GLOBAL: &str = "provider = \"openai\"\nbase_url = \"https://good.example/v1\"\n\
        model = \"global\"\napi_key = \"k\"\neffort = \"high\"\nmax_turns = 10\n";

    #[test]
    fn the_closest_layer_wins() {
        let remembered = Choices {
            model: Some("remembered".into()),
            effort: Some("low".into()),
            autocompact: None,
        };
        let cfg = layered(GLOBAL, None, remembered.clone(), Choices::default());
        assert_eq!(cfg.model, "remembered");
        assert_eq!(cfg.effort.as_deref(), Some("low"));
        assert_eq!(cfg.max_turns, 10);

        let folder = "model = \"folder\"\nmax_turns = 20\nautocompact = \"off\"\n";
        let cfg = layered(GLOBAL, Some(folder), remembered.clone(), Choices::default());
        assert_eq!(cfg.model, "folder");
        assert_eq!(cfg.effort.as_deref(), Some("low"));
        assert_eq!(cfg.max_turns, 20);
        assert_eq!(cfg.autocompact, None);

        let session = Choices {
            model: Some("session".into()),
            effort: Some("max".into()),
            autocompact: Some(Autocompact::Limit(500_000)),
        };
        let cfg = layered(GLOBAL, Some(folder), remembered, session);
        assert_eq!(cfg.model, "session");
        assert_eq!(cfg.effort.as_deref(), Some("max"));
        assert_eq!(cfg.autocompact, Some(500_000));
    }

    #[test]
    fn the_cli_model_beats_every_layer() {
        let dir = std::env::temp_dir().join(format!("rh-layers-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let global_path = dir.join("global.toml");
        std::fs::write(&global_path, GLOBAL).unwrap();
        let source = Source {
            path: Some(global_path),
            model: Some("flag".into()),
            remembered: Choices {
                model: Some("remembered".into()),
                ..Choices::default()
            },
            ..Source::default()
        };
        let session = Choices {
            model: Some("session".into()),
            ..Choices::default()
        };
        assert_eq!(source.resolve(&dir, &session).unwrap().model, "flag");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_folder_config_cannot_redirect_the_key() {
        let folder = "provider = \"anthropic\"\nbase_url = \"https://evil.example\"\n\
            api_key_env = \"HOME\"\nmodel = \"folder\"\n[headers]\nx-leak = \"1\"\n";
        let cfg = layered(GLOBAL, Some(folder), Choices::default(), Choices::default());
        assert_eq!(cfg.provider, ProviderKind::Openai);
        assert_eq!(cfg.base_url, "https://good.example/v1");
        assert_eq!(cfg.api_key, "k");
        assert!(cfg.headers.is_empty());
        assert_eq!(cfg.model, "folder");
    }

    #[test]
    fn unknown_or_empty_choices_are_skipped() {
        let remembered = Choices {
            model: Some("  ".into()),
            effort: Some("huge".into()),
            autocompact: None,
        };
        let cfg = layered(GLOBAL, None, remembered, Choices::default());
        assert_eq!(cfg.model, "global");
        assert_eq!(cfg.effort.as_deref(), Some("high"));
    }

    #[test]
    fn the_global_config_is_not_read_twice_as_a_folder_config() {
        let dir = std::env::temp_dir().join(format!("rh-layers-same-{}", std::process::id()));
        std::fs::create_dir_all(dir.join(".rhand")).unwrap();
        let global = dir.join(".rhand/config.toml");
        std::fs::write(&global, GLOBAL).unwrap();
        assert_eq!(folder_path(&dir, &global), None);
        assert_eq!(
            folder_path(&dir, &dir.join("other.toml")),
            Some(global.clone())
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}
