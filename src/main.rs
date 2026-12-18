//! `rh` — headless coding agent.

mod agent;
mod bash;
mod clipboard;
mod compaction;
mod config;
mod events;
mod history;
mod llm;
mod meter;
mod session;
mod snapshots;
mod text;
mod ui;

use anyhow::{Context, Result, bail};
use lexopt::prelude::*;
use std::ffi::OsString;
use std::io::IsTerminal;
use std::path::PathBuf;

struct Args {
    config: Option<PathBuf>,
    provider: Option<config::ProviderKind>,
    model: Option<String>,
    /// `-c`: continue the latest session in this directory.
    continue_last: bool,
    /// `-r`: resume a session; `Some(None)` asks for the picker.
    resume: Option<Option<String>>,
    task: Vec<String>,
}

enum Parsed {
    Help,
    Version,
    Run(Args),
}

fn usage() -> &'static str {
    "usage: rh [options] \"task\"\n\n\
     options:\n\
     \x20 --config <path>        config file (default $XDG_CONFIG_HOME/rhand/config.toml)\n\
     \x20 -p, --provider <name>  anthropic | openai\n\
     \x20 -m, --model <model>    model id\n\
     \x20 -c, --continue         continue the latest session in this directory\n\
     \x20 -r, --resume [id]      resume a session; no id opens the picker\n\
     \x20 -h, --help             show this help\n\
     \x20 -V, --version          show version"
}

impl Args {
    fn parse() -> Result<Self> {
        match Self::parse_from(std::env::args_os().skip(1))? {
            Parsed::Help => {
                println!("{}", usage());
                std::process::exit(0);
            }
            Parsed::Version => {
                println!("rh {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            Parsed::Run(args) => Ok(args),
        }
    }

    fn parse_from<I>(argv: I) -> Result<Parsed>
    where
        I: IntoIterator,
        I::Item: Into<OsString>,
    {
        let mut args = Args {
            config: None,
            provider: None,
            model: None,
            continue_last: false,
            resume: None,
            task: Vec::new(),
        };
        // lexopt only takes a value joined to the flag; `-r <id>` is the
        // documented form, so the separate value is joined here.
        let argv: Vec<OsString> = argv.into_iter().map(Into::into).collect();
        let mut parser = lexopt::Parser::from_args(join_resume(argv));
        while let Some(arg) = parser.next().context("reading arguments")? {
            match arg {
                Short('h') | Long("help") => return Ok(Parsed::Help),
                Short('V') | Long("version") => return Ok(Parsed::Version),
                Long("config") => args.config = Some(parser.value()?.into()),
                Short('c') | Long("continue") => args.continue_last = true,
                Short('r') | Long("resume") => {
                    let id = match parser.optional_value() {
                        Some(value) => Some(value.string()?),
                        None => None,
                    };
                    if args.resume.is_some() {
                        bail!("-r may be given once");
                    }
                    args.resume = Some(id);
                }
                Short('p') | Long("provider") => {
                    let v = parser.value()?;
                    args.provider =
                        Some(v.to_str().and_then(|s| s.parse().ok()).with_context(|| {
                            format!("unknown provider: {}", v.to_string_lossy())
                        })?);
                }
                Short('m') | Long("model") => args.model = Some(parser.value()?.string()?),
                Value(v) => args.task.push(v.string()?),
                other => bail!("unexpected argument: {other:?}\n\n{}", usage()),
            }
        }
        if args.continue_last && args.resume.is_some() {
            bail!("-c and -r cannot be used together");
        }
        Ok(Parsed::Run(args))
    }
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("rh: {e:#}");
        std::process::exit(1);
    }
}

#[tokio::main]
async fn real_main() -> Result<()> {
    let args = Args::parse()?;
    // reqwest is built with rustls-no-provider: install the ring provider before any
    // client exists. ring is chosen over aws-lc-rs on purpose (see Cargo.toml).
    #[allow(deprecated)]
    rustls::crypto::ring::default_provider()
        .install_default()
        .ok();

    let mut cfg = config::load(args.config.clone(), args.provider, args.model.clone())?;
    apply_preferences(&mut cfg, &session::load_preferences(), args.model.is_some());
    if cfg.api_key.is_empty() {
        bail!(
            "no API key: put `api_key` / `api_key_env` in the config, or set {}",
            match cfg.provider {
                config::ProviderKind::Anthropic => "ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN",
                config::ProviderKind::Openai => "OPENAI_API_KEY",
            }
        );
    }

    let cwd = std::env::current_dir().context("current directory")?;
    let info = (
        cfg.model.clone(),
        cfg.effort.clone(),
        cfg.autocompact,
        cfg.context_window,
        cfg.theme.clone(),
    );
    let host = reqwest::Url::parse(&cfg.base_url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_string))
        .unwrap_or_default();
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .build()
        .context("building HTTP client")?;

    let task = args.task.join(" ");
    let interactive =
        task.is_empty() && std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    let picker = matches!(args.resume, Some(None));
    if picker && !interactive {
        bail!("-r without an id opens the picker, which needs a terminal");
    }

    let found = match &args.resume {
        Some(Some(id)) => Some(session::find(id)?),
        _ if args.continue_last => match session::latest_for(&cwd) {
            Some(entry) => Some(entry),
            None => bail!("no earlier session in {}", cwd.display()),
        },
        _ => None,
    };
    let (session, meta, history, cwd) = match found {
        Some(entry) => {
            let history = session::load_transcript(&entry.dir)?;
            // A resumed session takes the agent to the folder it was made in.
            let cwd = if entry.meta.cwd.is_dir() {
                entry.meta.cwd.clone()
            } else {
                cwd
            };
            (
                session::Session { dir: entry.dir },
                entry.meta,
                history,
                cwd,
            )
        }
        None => {
            let (session, meta) = session::Session::create(&cwd, &cfg.model)?;
            (session, meta, Vec::new(), cwd)
        }
    };
    let resumed = meta.turns > 0 || !history.is_empty();

    let (sink, events): (Box<dyn events::Sink>, _) = if interactive {
        let (sink, rx) = events::channel();
        (sink, Some(rx))
    } else {
        (Box::new(events::Headless::default()), None)
    };
    let mut agent = if resumed {
        agent::Agent::resume(cfg, client, session, cwd, meta, history, sink)?
    } else {
        agent::Agent::new(cfg, client, session, cwd, sink)?
    };
    if interactive {
        let (model, effort, autocompact, window, theme) = info;
        ui::theme::install(ui::theme::detect(theme.as_deref()));
        return ui::tui::run(
            agent,
            events.expect("the channel of the interactive run"),
            ui::tui::UiSettings {
                model,
                effort,
                autocompact,
                window,
                host,
            },
            picker,
        )
        .await;
    }
    if task.is_empty() {
        // A pipe or a file: the line-based REPL, one history across tasks.
        return ui::repl::run(agent, std::io::stdout().is_terminal()).await;
    }
    let result = agent.run(task).await;
    agent.report_jobs();
    print_answer(&result?);
    Ok(())
}

/// Applies the choices made with `/model` and `/effort` in earlier runs.
/// `-m` on the command line stays the strongest override.
fn apply_preferences(cfg: &mut config::Config, prefs: &session::Preferences, cli_model: bool) {
    if !cli_model
        && let Some(model) = prefs.model.as_deref()
        && !model.trim().is_empty()
    {
        cfg.model = model.trim().to_string();
    }
    if let Some(effort) = prefs.effort.as_deref()
        && config::EFFORTS.contains(&effort)
    {
        cfg.effort = Some(effort.to_string());
    }
    if let Some(choice) = prefs.autocompact {
        cfg.autocompact = choice.threshold();
    }
}

/// Prints the final answer to stdout, keeping streamed-log line formatting intact.
pub fn print_answer(answer: &str) {
    if answer.ends_with('\n') {
        print!("{answer}");
    } else {
        println!("{answer}");
    }
}

/// Turns `-r ID` and `--resume ID` into `--resume=ID`; a next argument that
/// looks like another option leaves the picker form alone.
fn join_resume(args: Vec<OsString>) -> Vec<OsString> {
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if (arg == "-r" || arg == "--resume")
            && let Some(next) = args.get(i + 1)
        {
            let value = next.to_string_lossy();
            if !value.starts_with('-') {
                out.push(OsString::from(format!("--resume={value}")));
                i += 2;
                continue;
            }
        }
        out.push(arg.clone());
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Parsed> {
        Args::parse_from(args.iter().map(OsString::from))
    }

    fn run(args: &[&str]) -> Args {
        match parse(args).unwrap() {
            Parsed::Run(args) => args,
            _ => panic!("expected a run"),
        }
    }

    #[test]
    fn parses_a_task_and_the_flags() {
        let args = run(&["fix", "it"]);
        assert_eq!(args.task, ["fix", "it"]);
        assert!(!args.continue_last);
        assert!(args.resume.is_none());

        let args = run(&["--config", "/tmp/c.toml", "-p", "openai", "-m", "m"]);
        assert_eq!(args.config.unwrap(), PathBuf::from("/tmp/c.toml"));
        assert_eq!(args.provider, Some(config::ProviderKind::Openai));
        assert_eq!(args.model.as_deref(), Some("m"));
    }

    #[test]
    fn parses_continue_and_resume() {
        assert!(run(&["-c"]).continue_last);
        assert!(run(&["--continue"]).continue_last);
        assert_eq!(run(&["-r"]).resume, Some(None));
        assert_eq!(
            run(&["-r", "20260101-1000"]).resume,
            Some(Some("20260101-1000".into()))
        );
        assert_eq!(run(&["--resume", "abc"]).resume, Some(Some("abc".into())));
    }

    #[test]
    fn continue_and_resume_are_exclusive() {
        assert!(parse(&["-c", "-r"]).is_err());
        assert!(parse(&["-c", "-r", "x"]).is_err());
    }

    #[test]
    fn help_and_version_stop_parsing() {
        assert!(matches!(parse(&["-h"]).unwrap(), Parsed::Help));
        assert!(matches!(parse(&["--version"]).unwrap(), Parsed::Version));
    }

    #[test]
    fn rejects_unknown_flags() {
        assert!(parse(&["--nope"]).is_err());
    }

    #[test]
    fn saved_preferences_apply_unless_cli_model_wins() {
        let prefs = session::Preferences {
            model: Some("saved-model".into()),
            effort: Some("low".into()),
            autocompact: Some(config::Autocompact::Limit(300_000)),
        };
        let mut cfg = config::test_config();
        cfg.model = "config-model".into();
        cfg.effort = None;
        apply_preferences(&mut cfg, &prefs, false);
        assert_eq!(cfg.model, "saved-model");
        assert_eq!(cfg.effort.as_deref(), Some("low"));
        assert_eq!(cfg.autocompact, Some(300_000));

        let mut cfg = config::test_config();
        cfg.model = "flag-model".into();
        cfg.effort = None;
        apply_preferences(&mut cfg, &prefs, true);
        assert_eq!(cfg.model, "flag-model");
        assert_eq!(cfg.effort.as_deref(), Some("low"));

        let unknown = session::Preferences {
            effort: Some("huge".into()),
            ..Default::default()
        };
        let mut cfg = config::test_config();
        cfg.effort = None;
        apply_preferences(&mut cfg, &unknown, false);
        assert!(cfg.effort.is_none());
    }
}
