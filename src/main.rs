//! `rh` — headless coding agent.

mod agent;
mod anthropic;
mod bash;
mod config;
mod history;
mod meter;
mod openai;
mod provider;
mod repl;
mod providers;
mod session;
mod sse;
mod text;

use anyhow::{Context, Result, bail};
use lexopt::prelude::*;
use std::io::IsTerminal;
use std::path::PathBuf;

struct Args {
    config: Option<PathBuf>,
    provider: Option<config::ProviderKind>,
    model: Option<String>,
    task: Vec<String>,
}

fn usage() -> &'static str {
    "usage: rh [options] \"task\"\n\n\
     options:\n\
     \x20 -c, --config <path>    config file (default $XDG_CONFIG_HOME/rhand/config.toml)\n\
     \x20 -p, --provider <name>  anthropic | openai\n\
     \x20 -m, --model <model>    model id\n\
     \x20 -h, --help             show this help\n\
     \x20 -V, --version          show version"
}

impl Args {
    fn parse() -> Result<Self> {
        let mut args = Args { config: None, provider: None, model: None, task: Vec::new() };
        let mut parser = lexopt::Parser::from_env();
        while let Some(arg) = parser.next().context("reading arguments")? {
            match arg {
                Short('h') | Long("help") => {
                    println!("{}", usage());
                    std::process::exit(0);
                }
                Short('V') | Long("version") => {
                    println!("rh {}", env!("CARGO_PKG_VERSION"));
                    std::process::exit(0);
                }
                Short('c') | Long("config") => args.config = Some(parser.value()?.into()),
                Short('p') | Long("provider") => {
                    let v = parser.value()?;
                    args.provider = Some(
                        v.to_str()
                            .and_then(|s| s.parse().ok())
                            .with_context(|| format!("unknown provider: {}", v.to_string_lossy()))?,
                    );
                }
                Short('m') | Long("model") => args.model = Some(parser.value()?.string()?),
                Value(v) => args.task.push(v.string()?),
                other => bail!("unexpected argument: {other:?}\n\n{}", usage()),
            }
        }
        Ok(args)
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
    rustls::crypto::ring::default_provider().install_default().ok();

    let cfg = config::load(args.config, args.provider, args.model)?;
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
    let session = session::Session::create()?;
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .build()
        .context("building HTTP client")?;

    let mut agent = agent::Agent::new(cfg, client, session, cwd)?;
    let task = args.task.join(" ");
    if task.is_empty() {
        // No task: a line-based REPL that keeps one history across tasks.
        return repl::run(agent, std::io::stdout().is_terminal()).await;
    }
    let result = agent.run(task).await;
    agent.report_jobs();
    print_answer(&result?);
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
