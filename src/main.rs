//! `rh` — headless coding agent.

mod agent;
mod compaction;
mod config;
mod history;
mod llm;
mod meter;
mod prefetch;
mod runtime;
mod session;
mod snapshots;
mod telemetry;
mod ui;
mod util;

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
    /// `--stats`: print telemetry for the given session ids (or recent ones).
    stats: bool,
    /// `--print`: run the task without the TUI even in a terminal.
    print: bool,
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
     \x20 --stats [id ...]       print per-step telemetry for sessions\n\
     \x20 --print                run the task without the TUI and print the answer\n\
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
            stats: false,
            print: false,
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
                Long("print") => args.print = true,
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
                Long("stats") => args.stats = true,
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
    let exe = std::env::current_exe().context("locating the rh binary")?;
    let args = Args::parse()?;
    if args.stats {
        return run_stats(&args.task);
    }
    // reqwest is built with rustls-no-provider: install the ring provider before any
    // client exists. ring is chosen over aws-lc-rs on purpose (see Cargo.toml).
    #[allow(deprecated)]
    rustls::crypto::ring::default_provider()
        .install_default()
        .ok();

    let cwd = std::env::current_dir().context("current directory")?;
    let restart = args.restart(exe, &cwd);
    let config_path = restart.config.clone();
    let found = match &args.resume {
        Some(Some(id)) => Some(session::find(id)?),
        _ if args.continue_last => match session::latest_for(&cwd) {
            Some(entry) => Some(entry),
            None => bail!("no earlier session in {}", cwd.display()),
        },
        _ => None,
    };
    // The session's folder decides the folder layer; a resumed session's own
    // choices sit above it.
    let work_dir = match &found {
        Some(entry) if entry.meta.cwd.is_dir() => entry.meta.cwd.clone(),
        _ => cwd.clone(),
    };
    let source = config::Source {
        path: config_path.clone(),
        provider: args.provider,
        model: args.model.clone(),
        remembered: session::load_preferences().choices(),
    };
    let chosen = found
        .as_ref()
        .map(|entry| entry.meta.choices())
        .unwrap_or_default();
    let cfg = source.resolve(&work_dir, &chosen)?;
    if cfg.api_key.is_empty() {
        bail!(
            "no API key: put `api_key` / `api_key_env` in the config, or set {}",
            match cfg.provider {
                config::ProviderKind::Anthropic => "ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN",
                config::ProviderKind::Openai => "OPENAI_API_KEY",
            }
        );
    }

    let theme = cfg.theme.clone();
    let host = reqwest::Url::parse(&cfg.base_url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_string))
        .unwrap_or_default();
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .build()
        .context("building HTTP client")?;

    let task = args.joined_task();
    // In a terminal the TUI opens even with a task, which becomes its first
    // message; headless runs need a pipe or `--print`.
    let interactive = !(args.print && !task.is_empty())
        && std::io::stdin().is_terminal()
        && std::io::stdout().is_terminal();
    let picker = matches!(args.resume, Some(None));
    if picker && !interactive {
        bail!("-r without an id opens the picker, which needs a terminal");
    }

    let (session, meta, history, cwd, existing) = match found {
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
                true,
            )
        }
        None => {
            let (session, meta) = session::Session::create(&cwd, &cfg.model)?;
            (session, meta, Vec::new(), cwd, false)
        }
    };
    // Mark which session this process holds, so `rh-viz` can show it as active.
    session::write_pid(&session.dir)?;

    let (sink, events): (Box<dyn runtime::events::Sink>, _) = if interactive {
        let (sink, rx) = runtime::events::channel();
        (sink, Some(rx))
    } else {
        (Box::new(runtime::events::Headless::default()), None)
    };
    let mut agent = session_agent(
        existing,
        (session, meta, history, cwd),
        cfg,
        source,
        client,
        sink,
    )?;
    if interactive {
        ui::theme::install(ui::theme::detect(theme.as_deref()));
        return ui::tui::run(
            agent,
            events.expect("the channel of the interactive run"),
            ui::tui::UiSettings { host },
            picker,
            restart,
            (!task.is_empty()).then_some(task),
        )
        .await;
    }
    if task.is_empty() {
        // A pipe or a file: the line-based REPL, one history across tasks.
        return ui::repl::run(agent, std::io::stdout().is_terminal()).await;
    }
    let headless: Result<()> = async {
        let answer = agent.run(task).await?;
        print_answer(&answer);
        follow_headless(&mut agent, MAX_HEADLESS_WAKES).await
    }
    .await;
    agent.report_jobs();
    agent.shutdown_jobs();
    headless
}

/// Prints the per-step telemetry of the requested sessions; without ids, the
/// recent sessions in the current folder. Deliberately needs no API key.
fn run_stats(ids: &[String]) -> Result<()> {
    let mut entries: Vec<(PathBuf, String, String, String)> = Vec::new();
    if ids.is_empty() {
        let cwd = std::env::current_dir().context("current directory")?;
        for entry in session::list(Some(&cwd)).into_iter().take(10) {
            entries.push((entry.dir, entry.meta.id, entry.meta.title, entry.meta.model));
        }
    } else {
        for query in ids {
            let path = PathBuf::from(query);
            if path.is_dir() && path.join(session::META_FILE).is_file() {
                let meta = session::load_meta(&path)?;
                let id = if meta.id.is_empty() {
                    session::id_of(&path)
                } else {
                    meta.id
                };
                entries.push((path.clone(), id, meta.title, meta.model));
            } else {
                let entry = session::find(query)?;
                entries.push((entry.dir, entry.meta.id, entry.meta.title, entry.meta.model));
            }
        }
    }
    if entries.is_empty() {
        println!("no sessions");
        return Ok(());
    }
    for (index, (dir, id, title, model)) in entries.iter().enumerate() {
        if index > 0 {
            println!();
        }
        let records = telemetry::load(dir);
        print!("{}", telemetry::summary_text(id, title, model, &records));
    }
    Ok(())
}

/// Automatic wakes allowed per headless run; observing foreground output
/// forever is what TUI and REPL are for.
const MAX_HEADLESS_WAKES: u32 = 50;

/// Runs harness turns for background events until none are left or the limit
/// of automatic wakes is reached.
async fn follow_headless(agent: &mut agent::Agent, limit: u32) -> Result<()> {
    let mut wakes = 0u32;
    loop {
        agent.poll_jobs();
        if !agent.has_running_jobs() && !agent.has_pending_events() {
            break;
        }
        if !agent.has_pending_events()
            && !agent.wait_for_job_event(agent.background_timeout()).await
        {
            break;
        }
        if wakes >= limit {
            bail!(
                "headless stopped after {wakes} automatic wake-ups; background jobs were stopped"
            );
        }
        let Some(turn) = agent.take_harness_turn(None) else {
            break;
        };
        wakes += 1;
        let answer = agent.run_harness(turn).await?;
        print_answer(&answer);
    }
    Ok(())
}

/// Prints the final answer to stdout, keeping streamed-log line formatting intact.
pub fn print_answer(answer: &str) {
    if answer.ends_with('\n') {
        print!("{answer}");
    } else {
        println!("{answer}");
    }
}

/// A session found on disk is resumed even before its first message, so its
/// title, id and other metadata survive; only a brand-new one uses `Agent::new`.
fn session_agent(
    existing: bool,
    loaded: (session::Session, session::Meta, Vec<history::Msg>, PathBuf),
    cfg: config::Config,
    source: config::Source,
    client: reqwest::Client,
    sink: Box<dyn runtime::events::Sink>,
) -> Result<agent::Agent> {
    let (session, meta, history, cwd) = loaded;
    if existing {
        agent::Agent::resume(cfg, Some(source), client, session, cwd, meta, history, sink)
    } else {
        agent::Agent::new(cfg, Some(source), client, session, cwd, sink)
    }
}

impl Args {
    /// The positional task words joined into the prompt text.
    fn joined_task(&self) -> String {
        self.task.join(" ")
    }

    /// The startup data `/restart` needs; `-m` is left out on purpose.
    fn restart(&self, exe: PathBuf, cwd: &std::path::Path) -> ui::tui::Restart {
        ui::tui::Restart {
            exe,
            config: self.config.as_ref().map(|path| absolute_from(cwd, path)),
            provider: self.provider,
        }
    }
}

/// A relative `--config` is pinned to the startup folder, so a restart keeps
/// reading the same file.
fn absolute_from(cwd: &std::path::Path, path: &std::path::Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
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

        let args = run(&["--stats", "20260101-000000"]);
        assert!(args.stats);
        assert_eq!(args.task, ["20260101-000000"]);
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
    fn a_relative_config_path_is_made_absolute() {
        let cwd = std::path::Path::new("/work/project");
        assert_eq!(
            absolute_from(cwd, std::path::Path::new("sub/rhand.toml")),
            PathBuf::from("/work/project/sub/rhand.toml")
        );
        assert_eq!(
            absolute_from(cwd, std::path::Path::new("/etc/rhand.toml")),
            PathBuf::from("/etc/rhand.toml")
        );
    }

    #[test]
    fn a_restart_drops_the_model_flag_and_keeps_an_absolute_config() {
        let args = run(&["--config", "sub/rhand.toml", "-p", "openai", "-m", "gpt-5"]);
        let restart = args.restart(PathBuf::from("/bin/rh"), std::path::Path::new("/work"));
        assert_eq!(restart.config, Some(PathBuf::from("/work/sub/rhand.toml")));
        let command = restart.command("20261219-140933");
        let argv: Vec<String> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            argv,
            [
                "--resume=20261219-140933",
                "--config",
                "/work/sub/rhand.toml",
                "-p",
                "openai"
            ]
        );
        assert!(!argv.iter().any(|arg| arg == "-m" || arg == "gpt-5"));
    }

    #[test]
    fn resuming_an_empty_titled_session_keeps_its_title_and_id() {
        let root = std::env::temp_dir().join(format!("rh-main-empty-title-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let work = root.join("work");
        std::fs::create_dir_all(&work).unwrap();
        let (session, mut meta) =
            session::Session::create_in(&root.join("state"), &work, "test-model").unwrap();
        meta.title = "review-title".into();
        session::save_meta(&session.dir, &meta).unwrap();
        let dir = session.dir.clone();
        let id = session.id();

        let meta = session::load_meta(&dir).unwrap();
        let history = session::load_transcript(&dir).unwrap();
        assert!(history.is_empty());
        let mut agent = session_agent(
            true,
            (session, meta, history, work),
            config::test_config(),
            config::Source::default(),
            reqwest::Client::new(),
            Box::new(runtime::events::Null),
        )
        .unwrap();
        let snapshot = agent.snapshot();
        assert_eq!(snapshot.meta.title, "review-title");
        assert_eq!(snapshot.meta.id, id);
        agent.save_now();
        let saved = session::load_meta(&dir).unwrap();
        assert_eq!(saved.title, "review-title");
        assert_eq!(saved.id, id);
        let _ = std::fs::remove_dir_all(&root);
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

    #[tokio::test]
    async fn headless_stops_after_the_wake_limit() {
        let (mut agent, root) = agent::tests::agent_with_replies("wake-limit", &["one", "two"]);
        agent.queue_test_events(3);
        let err = follow_headless(&mut agent, 2).await.unwrap_err();
        let message = err.to_string();
        assert!(message.contains("2 automatic wake-ups"), "{message}");
        assert!(
            message.contains("background jobs were stopped"),
            "{message}"
        );
        assert!(agent.test_history_has_text("one"));
        assert!(agent.test_history_has_text("two"));
        assert!(agent.has_pending_events());
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn headless_finishes_at_the_wake_limit_without_more_events() {
        let (mut agent, root) = agent::tests::agent_with_replies("wake-exact", &["one", "two"]);
        agent.queue_test_events(2);
        follow_headless(&mut agent, 2).await.unwrap();
        assert!(!agent.has_pending_events());
        assert!(agent.test_history_has_text("one"));
        assert!(agent.test_history_has_text("two"));
        let _ = std::fs::remove_dir_all(root);
    }
}
