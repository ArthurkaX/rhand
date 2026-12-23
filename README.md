# rhand (`rh`)

An observable, steerable coding subagent for the terminal, written in Rust. You give it a task in a project folder; the model reads, edits and runs things through a single `bash` tool until the task is done.

rhand is designed to run in a live, persistent terminal — for example a Zed terminal driven with the `zc` CLI — where a parent agent delegates tasks to it and tracks its status, while a human can inspect or attach to the same session at any time to watch, interrupt, or steer. It also works as a standalone full-screen TUI or as a headless command.

## Why

rhand follows the [FreeHand](https://github.com/microsoft/FreeHand) approach: one tool, a short prompt, a meter after every turn (context, tokens, cost, time), and a model that manages its own context. rhand packs that into native binaries and adds a full-screen TUI, resumable sessions, per-turn undo, background jobs with a watchdog, and telemetry.

There is no sandbox or approval step: commands run with your user's permissions.

## Install

You need Linux, `bash`, `git`, Rust 1.100 or newer, and an API key for Anthropic or an OpenAI-compatible service.

```
git clone https://github.com/ArthurkaX/rhand.git && cd rhand
cargo build --release
ln -s "$PWD/target/release/rh" ~/.local/bin/rh
export ANTHROPIC_API_KEY=...                 # or see Connecting providers
```

## Using it as a subagent

Start rhand interactively in a terminal, without a task argument. From another agent in Zed, open one and send the task with `zc`:

```
zc term --project ~/code/app --name "Fix tests" rh   # prints the address, e.g. z3
zc send z3 "fix the failing tests"
zc read z3
```

rhand stays alive in that terminal, keeps its own session and context, and reports its state on stdout using OSC 7501:

```
ESC ] 7501;state=<idle|working|done|error>:app=rhand BEL
```

The full-screen TUI also sets the window title to the session's name with a leading symbol: a turning `◐` during a turn, `⌁` otherwise. Zed shows that symbol as the terminal's icon in the sidebar.

`idle` is reported at start and while waiting for input, `working` during a turn, `done` after a successful turn, and `error` after a failed one. A terminal host that understands the sequence can show the state without parsing the transcript. With `zc`, read the screen with `zc read`, or ask rhand in the task to report back with `zc send`. If a task needs clarification or correction, the human can attach to the live terminal at any time, type a message into the running session, or interrupt the turn with Esc.

Headless `rh "task"` runs do not send OSC reports; use an interactive rhand session when a parent needs to observe status.

Standalone use is the same binary:

```
cd your-project
rh                                                # full-screen TUI
rh "add a --dry-run flag to the convert command"  # one task, headless
rh -c                                             # resume the latest session here
```

The model's text, the commands, short output previews and the meter go to stderr; the final answer goes to stdout. Full command output and background job logs are kept in `${XDG_STATE_HOME:-~/.local/state}/rhand/sessions/<timestamp>/`.

Options: `--config <path>`, `-p, --provider anthropic|openai`, `-m, --model <id>`, `-c, --continue` (resume the latest session in this folder), `-r, --resume [id]` (resume a session; without an id a picker opens), `--stats [session-id ...]` (print per-step telemetry for the given or recent sessions in this folder).

`rh-viz` (second binary in the crate) is a read-only web monitor for active sessions: run `cargo run --bin rh-viz` (or `rh-viz --port <port>`) and open `http://127.0.0.1:7717/`. It shows the context history over turns (with compaction and prune markers), the context breakdown and a per-message token map, updating live over SSE, and can also list recent sessions.

## Repository layout

| Path | Contents |
|---|---|
| `src/main.rs`, `src/config.rs` | the `rh` command line and layered configuration |
| `src/agent/` | the agent loop, background jobs, session handling |
| `src/llm/` | Anthropic and OpenAI-compatible providers, SSE |
| `src/runtime/` | `bash` in a PTY, events, the command watchdog |
| `src/ui/` | the TUI, the line REPL, Markdown rendering |
| `src/util/` | clipboard, base64 and text helpers |
| `src/*.rs` | history, sessions, compaction, prefetch, snapshots (undo), telemetry, the meter |
| `src/bin/rh_viz.rs`, `src/viz/` | the `rh-viz` web monitor |

## Interactive mode

`rh` without a task on a terminal opens a full-screen TUI:

```
 feed: your task, the model's Markdown answer, compact tool calls with the tail
 of their output, dim thinking summaries (wheel or PgUp/PgDn,
 drag to select and copy)

 ┆
 ● Running…  8s · ↓ 120 tokens · esc to interrupt
 │  $ cargo test · 8s
 │    error[E0308]: mismatched types
 ↳ a message typed during the turn · goes in after this step · ctrl+enter now · ↑ takes it back
──────────────────────────────────────────────────────────────────────────────
 › fix the failing test
──────────────────────────────────────────────────────────────────────────────
 claude-opus-5-5 · high   ? for shortcuts     context 133k/1M · compact 44% · cache 99.2% · reuse 99.9% · turn 5
```

The footer diagnostics are always on: `context` is the occupied prompt+output
window, `compact` is the share of the autocompact threshold, `cache` is the
cached share of the current request's input, and `reuse` is current cached
tokens over the previous request's full input (capped at 100%). Unknown values
(including a provider omitting its cached-token field) show `-` rather than a
fake zero, and trailing parts are dropped on narrow terminals.

A turn is a thread: your message on a band, the reply and its tools as `├─`
branches, and a `╰─ ✓ Worked for 1.2s` (or `Interrupted` / `error`) at the end.
Tool calls are summarised ("Searched for 1 pattern, ran 2 shell commands"); a
failed command is shown with the end of its output, and Ctrl-O expands every
command with its whole output. Thinking shows as one `◇` line in the past tense.

Enter sends; Shift-Enter, Alt-Enter or a trailing `\` adds a line. Esc interrupts
the turn, closes the menu or a modal, twice on a typed input clears it (it goes
into the history), and twice on an empty input goes back to before one of your
messages (it returns to the input). Ctrl-C interrupts too and twice on an empty
input quits; Ctrl-D deletes forward, or quits when the input is empty. ↑/↓ walks
the input history (kept in `${XDG_STATE_HOME:-~/.local/state}/rhand/input_history`,
this folder's messages first) and, on an empty input during a turn, takes back the
last queued message. Tab or Enter completes `/commands` and `@files` (prefixes
first, then names containing what was typed; folders stay open); a message typed
while the model works is queued and handed over between steps: after the current
reply's commands, before the next request, without ending the turn. A command or
job wait that still runs 5 seconds after the message arrived moves to the
background and keeps running. If the model is already writing its final answer,
the message starts the next turn. During a turn Ctrl-Enter appends a non-empty draft to the tail of
that queue and immediately interrupts the current generation and sends the model
exactly one oldest queued message (FIFO); it also sends the oldest queued message
with an empty input, while an empty input and empty queue do nothing. The rest
of the queue goes in at the next step or with another Ctrl-Enter. History and
finished work stay; a running bash command is moved to a background job without
killing it, with its job id and output reported to the model and matching tool
call/result pairs kept. Ctrl-Enter needs a terminal that reports it distinctly
(rhand enables the kitty keyboard protocol when the terminal supports it; in
others Ctrl-Enter may arrive as plain Enter). Big pastes become
`[Pasted text #N +M lines]` placeholders, are removed whole and expand on send.
Pasted images become `[Image #N]` markers with 6x3-cell thumbnails above the
input (removing the marker removes its thumbnail), and history shows thumbnails
for image blocks, including after `/resume`. Tool results also show a thumbnail
under the command result when a successful `bash` call saves a `grim` screenshot
or reads an image with `tesseract` or Python's `PIL.Image.open`, both live and
when an older session is resumed; the same local image is shown only once.
Pass the `image` argument to `bash` with a local file path to show any screenshot
or local image explicitly. Only regular local PNG, JPEG, GIF, WebP or BMP files
within the image limits are read, detection parses the call's command and
argument without running anything or scanning command output, and the image is
never sent to the provider. Click a thumbnail or press Alt-I to open the
full-screen viewer; ↑/↓ or ←/→ switches images, the mouse wheel or `+`/`-` zooms,
`0` fits, and Esc closes the viewer without interrupting the agent. Terminals that advertise Kitty graphics (Ghostty, Kitty, WezTerm, herdr)
get native images; everywhere else uses coloured half-block characters. Set
`RH_IMAGE_PROTOCOL=kitty` or `RH_IMAGE_PROTOCOL=halfblocks` to force one. Images
are limited to 12 MiB, 8192x8192 and 9 million pixels, decoding is bounded, and
thumbnails/placements are released on scroll and resize.
`!command` runs in the shell here without the model seeing it.

`?` on an empty input shows the keys sheet in the lower part of the screen (↑/↓
pages it, Esc or `?` closes); `/help` prints the command groups and keys into the
feed. Ctrl-R searches what you sent, Ctrl-G (or Ctrl-X Ctrl-E) edits the input in
`$EDITOR`, Ctrl-F searches the screen (`enter`/`n` older, `N` newer), Alt-P picks
the model, Ctrl-V pastes text or an image from the clipboard, Alt-↑/↓ jumps between your
messages, Ctrl-O expands every command and its output, Ctrl-L redraws, Ctrl-Z
suspends. The welcome at the top names the model and the folder; leaving rh
prints the conversation back to the terminal and a `Session saved · N in · M out
· rh -c resumes it here` line.

`/clear` (also `/new`), `/resume`, `/fork` (`/branch`), `/rename [title]`,
`/thinking` (titles, full or off), `/restart` (replace rh with the rebuilt binary in the same
session), `/mouse` (release mouse capture to the
terminal, or take it back) and `/quit` (`/exit`) manage the session; `/resume`
opens a picker at the bottom where ↑/↓ moves, typing filters, Enter resumes,
Ctrl+A switches between this folder and every folder, Ctrl+R renames and Ctrl+D
deletes (the directory moves to `sessions/.trash/`).

The editing commands are `/diff` (changes since your last message; `/diff all`
for the whole session, `/diff PATH` for one file), `/undo` (restore the files to
before your last message, after a confirmation), `/copy` (the model's last reply;
`/copy N`, `/copy code`), `/context` (open `transcript.json` in `$EDITOR`; valid
edits are applied with thinking blocks reset), `/model` (a picker; for an
OpenAI-compatible service the list comes from `GET /models`), `/effort` (a
reasoning-effort picker), `/autocompact 300k|1m|off` (past this budget older messages
are summarized, the last ~20k tokens stay as they are, the old history goes to
`compaction-NNNN.json`) and `/status`. Before every turn rh checkpoints the
working folder in a private git repository under
`${XDG_STATE_HOME:-~/.local/state}/rhand/snapshots/` (with alternates on the
project's objects, honouring `.gitignore` and skipping files over 1 MiB); it
never writes to the project's own repository. Clipboard copy uses `wl-copy` or
`xclip` when available, otherwise OSC 52.

Without a terminal (`rh` on a pipe, or `rh "task"`) rh stays headless: the model's
text, the commands, short output previews and the meter go to stderr, the final
answer to stdout. On a pipe without a task it keeps the old line-based REPL
(`rh> `, one history across tasks).

## Connecting providers

rhand talks to the Anthropic Messages API and to any OpenAI-compatible Chat Completions API (OpenAI, OpenRouter, Ollama, vLLM, llama.cpp, LiteLLM, or a custom gateway/proxy). Pick `provider = "anthropic"` or `provider = "openai"` in the config file, or pass `-p anthropic|openai` on the command line.

### Anthropic

```toml
# ~/.config/rhand/config.toml
provider = "anthropic"
model = "claude-opus-5-5"          # default
# base_url = "https://api.anthropic.com"
# api_key = "..."                  # or api_key_file / api_key_env, default ANTHROPIC_API_KEY
# max_tokens = 32000
# effort = "high"                  # output_config.effort: low, medium, high, xhigh, max
```

`ANTHROPIC_API_KEY` is used when no key is set in the config, and `ANTHROPIC_AUTH_TOKEN` is accepted as a bearer token.

### Any OpenAI-compatible service

`base_url` is the root of the API, including the version segment your service expects (usually `/v1`); rhand appends `/chat/completions` for requests and `/models` for model discovery.

```toml
# ~/.config/rhand/config.toml
provider = "openai"
base_url = "https://api.openai.com/v1"
model = "gpt-5"
api_key_env = "OPENAI_API_KEY"     # or api_key = "..." / api_key_file = "..."
```

Common setups:

```toml
# OpenRouter
provider = "openai"
base_url = "https://openrouter.ai/api/v1"
model = "anthropic/claude-sonnet-4"
api_key_env = "OPENROUTER_API_KEY"
```

```toml
# Ollama (OpenAI-compatible endpoint)
provider = "openai"
base_url = "http://127.0.0.1:11434/v1"
model = "qwen3-coder"
api_key = "ollama"                 # Ollama ignores the key; rhand needs a non-empty value
```

```toml
# vLLM
provider = "openai"
base_url = "http://127.0.0.1:8000/v1"
model = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
api_key = "local"
```

```toml
# llama.cpp server (llama-server)
provider = "openai"
base_url = "http://127.0.0.1:8080/v1"
model = "qwen3-coder"
api_key = "local"
```

```toml
# Custom gateway or proxy that fronts another provider
provider = "openai"
base_url = "http://127.0.0.1:18080/v1"
model = "my-provider/my-model"
api_key = "gateway-token"

[headers]
x-custom-session = "ses_example"
x-custom-source = "rhand"
```

For a local server that does not check credentials, any non-empty `api_key` (or `api_key_env` pointing at one) avoids an empty `Authorization` header.

### API keys

The key is resolved in this order, closest wins:

1. `api_key` in the config file.
2. `api_key_file`, a path such as `~/.config/rhand/key`; the file is read and trimmed.
3. The environment variable named by `api_key_env` (defaults to `OPENAI_API_KEY` for OpenAI-compatible services and `ANTHROPIC_API_KEY` for Anthropic).

For OpenAI-compatible providers the key is sent as `Authorization: Bearer <key>`.

### Custom headers

`[headers]` is a table of arbitrary HTTP headers sent with every provider request, including `GET /models`:

```toml
[headers]
x-custom-session = "ses_example"
x-custom-source = "rhand"
```

This is useful for gateways, proxies, or hosted services that require extra routing, session, or metadata headers. Header names and values are validated when the config is loaded.

### Model discovery

In the interactive TUI, `/model` opens a picker. For an OpenAI-compatible service the list is fetched from `GET <base_url>/models` using the same key and custom headers, accepting `{"data": [{"id": "..."}]}` (and some gateways' `{"models": [...]}` shape). If discovery fails, the picker still lets you enter a model manually. `-m, --model <id>` overrides the configured model for one run.

### Effort

`effort` selects the reasoning effort sent to the provider; `/effort` changes it interactively, and remembered choices become a config layer. Values are `low`, `medium`, `high`, `xhigh`, and `max` (the default is `high`). For OpenAI-compatible models rhand sends `reasoning_effort`; for DeepSeek models it also sends `thinking` (`{"type": "enabled"}`), and `none` / `off` disables thinking. `compact_effort` sets the effort of compaction summaries: `low` by default, off when `effort` is `none` / `off`.

## Configuration

Layers, the closest winning: the global `$XDG_CONFIG_HOME/rhand/config.toml` (default `~/.config/rhand/config.toml`, or `--config`), the last `/model` `/effort` `/autocompact` choices, the nearest `.rhand/config.toml` in the working folder or above it, the session's own model, effort and autocompact (kept in `session.json`, restored by `-c`, `-r` and `/resume`), then `-m`/`-p`. A folder config cannot set `provider`, `base_url`, `api_key*` or `[headers]`; they are ignored with a warning.

Other keys: `prefetch` (project context block in task messages; on by default; `prefetch = false` disables it), `theme = "auto" | "dark" | "light"` (the terminal background decides when it is `auto`), `context_window`, `autocompact = 300000` (the default; or `"off"`; the old `compact_at` is ignored with a warning), `compact_effort = "low"` (reasoning effort for compaction summaries), `compact_on_task_at = 0.75` (deep-compacts the previous work with the new task when the context is above this share of `autocompact`; keeps a compact ~4k tail instead of 20k; `autocompact = "off"` disables both). Inside a task, at 65% of the effective `autocompact` budget, old successful tool results ≥1000 estimated tokens outside the fresh 40k tail are batch-archived to `<session>/output/` (without overwriting existing logs) when net savings are ≥25%; errors, commands with a non-zero exit, reads of `.md`/`.txt` files named in your messages, unclosed calls, instructions, thinking, and tool pairs are preserved. A compaction copies your messages (newest first, up to ~8k tokens) and the last final answer verbatim next to the summary, appends to an earlier summary instead of rewriting it until that exceeds ~8k tokens, and after a failure waits for the context to grow by 5% of the budget. Other keys: `max_turns` (300), `output_limit` (40000 chars), `check_interval` (60 s; how often bash returns control when `watch = false`), `watch` (true; rules watch the command and wake the model on a suspicious line, `stall` or `watch_max`; false returns at every check), `react` (10 s; a suspicious line must stay without new output this long), `stall` (300 s without new output), `watch_max` (1800 s in total), `price = { input = 4.0, output = 20.0, cache_read = 0.2, cache_write = 5.0 }` in USD per million tokens. The old `default_timeout` is parsed for compatibility and ignored.

## Telemetry

Every provider request appends one JSON line to `<session>/telemetry.jsonl` (fields and approximations are documented in `src/telemetry.rs`). `rh --stats [session-id ...]` prints per-step and aggregate timings. Optional values are `null`/`-` when unobserved, distinct from a real zero.

Each request also records `local_prefix` (SHA-256 of the top-level `system`, `tools` and `options` components plus the final digest) and `local_prefix_change`, the local diff against the previous request held in memory that names changed components and the first changed message. The per-message prefix array is not written to disk, so telemetry grows linearly with steps; only digests leave the process, never message text, tool arguments or secrets, and the sent request is unchanged. This local comparison is diagnostic and separate from real provider cache hits (`usage`/`cache_share`): an unchanged prefix can still have zero cached tokens.

## Project prefetch

On by default; `prefetch = false` disables it. It adds a `<project_context>` block to task messages: `git status -sb` and the top-level tree once for the session's first message, and excerpts of files mentioned in the task in any message (including the first). The block is capped at 24,000 bytes and excludes secrets, binaries, symlinks and paths outside the project; it is hidden in the TUI/rewind and shown separately by `rh-viz`.

## Sessions

Every run works in a session directory `$XDG_STATE_HOME/rhand/sessions/<id>/`
with `session.json` (folder, title, model, times, turns, context) and
`transcript.json` (`{"items": [...]}`, the provider history, so a resumed run continues where it
stopped; edits made from bash are adopted before the next request with the turn's tail, and a
rejected edit falls back to `transcript.last_good.json`). The title is the first task; `/rename` changes it and `/fork` copies
the conversation into a new session (`… (branch)`), leaving the old one as it
was. `rh -c` resumes the latest session in the current folder, `rh -r <id>`
resumes one by id (or opens the picker without an id), and a resumed session
takes the agent to the folder it was made in. A session that never got a task is
removed on exit.

## The tool

`bash` with `command`, `description` (shown to the person instead of the command) and `job`. Every call is a fresh `bash -lc` in a PTY, so shell state does not persist; a command still running keeps running in the background (output in `jobs/jobN.log`). With `watch = true` the rule-based watchdog returns control on input, failure, readiness, stall or `watch_max`; with `watch = false` it returns every `check_interval` seconds. Old `check_s` and `timeout_s` arguments are ignored. The result ends with `[exit N, X.Xs]`, and after each turn a `[harness]` line gives the turn, context size, tokens, cost and time. The model manages its context by editing `transcript.json` itself; autocompaction is the fallback.

`background: true` starts a long-running server, watcher or parallel build as job N and returns at once (`[started job N pgid P; log PATH]`); `wake_on_output: true` wakes the model with new output after 1 s of silence (up to ~2 KB per note, the rest in the log), and input/failure rules wake it even between turns. A background watcher loop is acceptable only with `background: true`; infinite loops in the foreground are still a bad idea.

`image` names a local image file (PNG, JPEG, GIF, WebP or BMP, up to 12 MiB, 8192x8192 and 9 million pixels) to show as a thumbnail under the call's result; the system prompt tells the model to pass every screenshot this way. A call can also show an image with no command, and a command that succeeds is checked for `grim` output paths and `tesseract`/PIL image inputs automatically so existing sessions get thumbnails on resume too. The image stays local in the interface and is never added to the provider history.
