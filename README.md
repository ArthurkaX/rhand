# rhand (`rh`)

A coding agent in Rust built on the [Freehand](https://github.com/microsoft/FreeHand) approach: one `bash` tool, a short prompt, a meter after every turn, and the model manages its own context. A few ideas come from [a0lite](https://github.com/agent0ai/a0lite).

Status: MVP steps 1–3, headless plus a line-based REPL. The plan is in [PLAN.md](PLAN.md).

## Build and run

```
cargo build --release
rh "add a --dry-run flag to the convert command"
```

The model's text, the commands, short output previews and the meter go to stderr; the final answer goes to stdout. Full command output and detached job logs are kept in `${XDG_STATE_HOME:-~/.local/state}/rhand/sessions/<timestamp>/`.

Options: `-c, --config <path>`, `-p, --provider anthropic|openai`, `-m, --model <id>`.

## Interactive mode

`rh` without a task reads tasks line by line from stdin and keeps one history across them:

```
$ rh
rh> fix the failing test
...the turn runs, the answer goes to stdout...
rh> now run the whole suite
rh> /exit
```

`/exit` or Ctrl-D (EOF) leaves the REPL. Ctrl-C during a turn cancels that turn (the running bash command is killed), reports it to the model as an interrupted tool result, and keeps the session alive.

When stdout is a terminal, the REPL reports its state to Herdr with `ESC ] 7501;state=<idle|working|done|error>:app=rhand BEL`: `idle` at start and while waiting for input, `working` during a turn, `done` after a successful turn, `error` after a failed one. `rh "task"` stays headless and sends no reports.

## Configuration

`$XDG_CONFIG_HOME/rhand/config.toml` (default `~/.config/rhand/config.toml`), overridden by flags:

```toml
# Anthropic Messages API
provider = "anthropic"
model = "claude-opus-5-5"          # default
# base_url = "https://api.anthropic.com"
# api_key = "..."                  # or api_key_file / api_key_env, default ANTHROPIC_API_KEY
# max_tokens = 32000
# effort = "high"                  # output_config.effort
```

```toml
# OpenAI-compatible endpoint (OpenAI, local proxies, local servers)
provider = "openai"
base_url = "https://api.openai.com/v1"
model = "gpt-5"
api_key_env = "OPENAI_API_KEY"     # or api_key = "..."
```

Other keys: `api_key_file = "~/.config/rhand/key"` (the key is read from the file and trimmed; priority is `api_key` > `api_key_file` > `api_key_env`), `context_window`, `compact_at` (0.8), `max_turns` (300), `output_limit` (20000 chars), `default_timeout` (120 s), `price = { input = 4.0, output = 20.0, cache_read = 0.2, cache_write = 5.0 }` in USD per million tokens.

## The tool

`bash` with `command`, `timeout` (seconds, chosen by the model), `detach` (run in its own session, output to a log file), and `forget: [N...]` / `note` for pruning history. Every call is a fresh `bash` in a PTY, so the shell state does not persist between calls.
