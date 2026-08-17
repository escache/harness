# Clawbot8

A polished, modular AI agent harness with themes, a dashboard UI, slash commands,
streaming, native OpenAI-style tool calls, text-based tool parsing, and support
for both OpenRouter and local OpenAI-compatible endpoints.

## Quick start

```bash
./setup.sh
export OPENROUTER_API_KEY=sk-or-v1-...
./run.sh
```

For a local/private endpoint without an API key:

```bash
./run.sh --api-base http://192.168.144.70:8080 --model-id some/model
```

## Configuration

Configuration is loaded from (lowest to highest priority):

1. `clawbot/config.py` defaults
2. `~/.config/clawbot8/config.json`
3. `.env` in the repo or current directory
4. Environment variables
5. CLI flags and slash commands

Key environment variables / `.env` entries:

```bash
OPENROUTER_API_KEY=...
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
CLAWBOT_API_BASE_URL=https://openrouter.ai/api/v1
CLAWBOT_MODEL=openrouter/free
CLAWBOT_THEME=default
CLAWBOT_PROMPT=default
CLAWBOT_TEMPERATURE=0.7
CLAWBOT_MAX_OUTPUT_TOKENS=24000
CLAWBOT_WORKSPACE=/path/to/project
NO_COLOR=1
```

Run `./run.sh --help` for CLI options.

## Slash commands

- `/help` — command reference
- `/model` — choose a free OpenRouter model
- `/modelid <id>` — set a custom model id
- `/api-base <url>` — switch API endpoint
- `/theme <name>` — switch theme (`default`, `light`, `mono`, `solarized`, `nightowl`, `matrix`)
- `/colors` — show color theme configuration
- `/mode default|security|coding` — switch system prompt
- `/system <text>` — append a custom system instruction
- `/reset` — reset system prompt
- `/push <text>` / `/clear-banner` — sticky banner
- `/config`, `/version`, `/info`
- `/exec`, `/run`, `/autofix` — run shell commands
- `/trust read|write|all|ask` — trust tiers
- `/agent on|off` — toggle agent loop
- `/stop` or Ctrl-C — interrupt the current turn
- `/save`, `/load`, `/export`, `/undo`, `/retry`, `/clear`
- `/quit`, `/exit`

## Themes

Six built-in ANSI themes are available:
`default`, `light`, `mono`, `solarized`, `nightowl`, `matrix`.

Override individual colors with environment variables like `CLAWBOT_COLOR_RED`.
Use `--plain` or `NO_COLOR=1` for a color-free experience.

## Architecture

- `clawbot/theme.py` — ANSI color theme engine with Rich integration
- `clawbot/ui.py` — dashboard, chat bubbles, tool panels, status bar, banner
- `clawbot/config.py` — `AppConfig` / `SessionState` and persistence
- `clawbot/parser.py` — text-based tool-call extraction and deduplication
- `clawbot/tools.py` — tool definitions and implementations, including `web_search` / `web_get_contents`
- `clawbot/agent.py` — streaming tool loop with retry/backoff, spinner, and interrupt handling
- `clawbot/cli.py` — REPL, slash commands, and provider/model configuration

## Tests

```bash
.venv/bin/python -m pytest
```
