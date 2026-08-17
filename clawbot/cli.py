from __future__ import annotations

import argparse
import atexit
import signal
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import OpenAI

from clawbot import theme
from clawbot.agent import (
    confirm_shell,
    get_ai_fix,
    parse_fix_json,
    run_agent_turn,
)
from clawbot.config import (
    API_BASE_URL_DEFAULT,
    CONFIG_FILE,
    FIX_MODEL,
    FREE_MODELS,
    HISTORY_FILE,
    SITE_NAME,
    SITE_URL,
    __version__,
    AppConfig,
    load_api_key,
    persist_config_from_session,
    session_state_from_config,
)
from clawbot.context import build_system_message, pin_goal_if_needed, sync_system_message, trim_context
from clawbot.parser import detect_file_read_request
from clawbot.session import load_session, save_session
from clawbot.tools import expand_path, format_command_output, read_file_content, run_system_command
from clawbot.ui import (
    clear_banner,
    get_banner,
    init_prompt_session,
    print_banner,
    print_color_config,
    print_command_reference,
    print_error,
    print_info,
    print_plain,
    print_success,
    print_tool_result,
    print_warning,
    read_input,
    render_banner,
    render_chat_bubble,
    render_status_bar,
    rich_enabled,
    set_banner,
    set_rich_enabled,
)


SLASH_HELP = """Available Commands:
  /help              - Show command reference
  /quit, /exit       - Exit Clawbot8
  /model             - Switch AI model
  /modelid <id>      - Set custom model id
  /api-base <url>    - Set API base URL
  /temperature X     - Set temperature (0.0-2.0)
  /maxtokens X       - Set max output tokens
  /json              - Toggle JSON output mode
  /prompt <name>     - Change system prompt (default, security, coding)
  /mode <name>       - Alias for /prompt
  /system <text>     - Append custom system instruction
  /reset             - Reset system prompt and extras
  /clear             - Clear conversation history
  /info              - Show current settings
  /config            - Show persisted config file path
  /version           - Show version
  /colors            - Show color theme configuration
  /theme <name>      - Switch color theme
  /cd [path]         - Show or change working directory
  /save [file]       - Save conversation to JSON
  /load [file]       - Load conversation from JSON
  /export [file]     - Export conversation as Markdown
  /paste             - Multi-line input (end with END)
  /undo              - Remove last user exchange
  /retry             - Re-run last user message
  /agent on|off      - Toggle agent loop
  /trust read|write|all|ask - Trust tiers for tool confirmation
  /autoconfirm on|off - Legacy: toggle all auto-confirm
  /exec <cmd>        - Execute command (print output)
  /run <cmd>         - Execute command, AI analyzes output
  /autofix <cmd>     - Run command, AI suggests fix
  /push <text>       - Set sticky banner
  /banner <text>     - Alias for /push
  /clear-banner      - Remove banner
  /stop              - Interrupt current turn (Ctrl-C also works)
  /plain             - Disable rich UI
  /rich              - Enable rich UI (markdown, panels)

Natural language: "read the file ~/path/to/file"
"""


def print_help() -> None:
    print(SLASH_HELP)


def select_model(default_choice: str = "1") -> str:
    print("\nAvailable Free Models:")
    for key, model in FREE_MODELS.items():
        print(f"  {key}. {model['name']}")
    choice = input(f"\nSelect number (1-{len(FREE_MODELS)}) [default={default_choice}]: ").strip() or default_choice
    return FREE_MODELS.get(choice, FREE_MODELS[default_choice])["id"]


def setup_readline() -> None:
    try:
        import readline

        if HISTORY_FILE.is_file():
            readline.read_history_file(str(HISTORY_FILE))
        readline.set_history_length(2000)

        def _save_history() -> None:
            try:
                readline.write_history_file(str(HISTORY_FILE))
            except OSError:
                pass

        atexit.register(_save_history)
    except (ImportError, AttributeError, OSError):
        pass


def read_multiline_input(end_marker: str = "END") -> str:
    print(f"Paste input; finish with a line containing only {end_marker}:")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == end_marker:
            break
        lines.append(line)
    return "\n".join(lines).strip()


def export_conversation(path: Path, messages: list[dict[str, Any]]) -> None:
    chunks = ["# Clawbot8 conversation export\n"]
    for msg in messages:
        role = msg.get("role", "?")
        content = msg.get("content", "")
        if role == "tool":
            chunks.append(f"## tool `{msg.get('tool_call_id', '')}`\n\n{content}\n")
        else:
            chunks.append(f"## {role}\n\n{content}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chunks), encoding="utf-8")
    print(f"Exported conversation to {path}")


def undo_last_exchange(messages: list[dict[str, Any]]) -> bool:
    if len(messages) <= 1:
        return False
    last_user = -1
    for index in range(len(messages) - 1, 0, -1):
        if messages[index].get("role") == "user":
            last_user = index
            break
    if last_user < 0:
        return False
    del messages[last_user:]
    return True


def set_theme_by_name(state: Any, name: str) -> bool:
    name = name.lower()
    if name not in theme.THEMES:
        print_error(f"Unknown theme `{name}`. Available: {', '.join(theme.THEMES)}")
        return False
    state.theme = name
    theme.set_theme(theme.build_theme(name))
    print_success(f"Theme set to `{name}`")
    return True


def show_info(state: Any, model: str) -> None:
    ws = state.workspace or "(none)"
    print(
        f"Model: {model}\n"
        f"API base: {state.api_base_url}\n"
        f"CWD: {state.cwd}\n"
        f"Workspace: {ws}\n"
        f"Theme: {state.theme}\n"
        f"Agent: {'ON' if state.agent_mode else 'OFF'}\n"
        f"Reads: {'auto' if state.auto_confirm_reads else 'ask'} | "
        f"Writes: {'auto' if state.auto_confirm_writes else 'ask'}\n"
        f"Goal: {(state.pinned_goal[:60] + '...') if len(state.pinned_goal) > 60 else (state.pinned_goal or '(none)')}\n"
        f"Tokens: {state.total_tokens}\n"
        f"Config: {CONFIG_FILE}"
    )


@dataclass
class ChatContext:
    client: OpenAI
    model: str
    model_choice: str
    messages: list[dict[str, Any]]
    state: Any
    last_user_input: str = ""
    stop_event: threading.Event = field(default_factory=threading.Event)


def maybe_autosave(ctx: ChatContext) -> None:
    if ctx.state.autosave:
        save_session(ctx.state.session_file, ctx.model, ctx.messages, ctx.state)
        persist_config_from_session(ctx.model, ctx.model_choice, ctx.state)


def handle_slash_command(ctx: ChatContext, user_input: str) -> tuple[bool, str]:
    parts = user_input.split(maxsplit=1)
    name = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""
    model = ctx.model
    state = ctx.state
    messages = ctx.messages

    if name in {"/quit", "/exit"}:
        maybe_autosave(ctx)
        print("Goodbye.")
        return False, model

    if name == "/help":
        print_command_reference()
        return True, model

    if name == "/version":
        print(f"Clawbot8 v{__version__}")
        return True, model

    if name == "/config":
        print(f"Config file: {CONFIG_FILE}")
        if CONFIG_FILE.is_file():
            print(CONFIG_FILE.read_text(encoding="utf-8"))
        return True, model

    if name == "/colors":
        print_color_config()
        return True, model

    if name == "/theme":
        if not arg:
            print_info(f"Current theme: {state.theme}. Available: {', '.join(theme.THEMES)}")
            return True, model
        if set_theme_by_name(state, arg):
            render_banner()
        return True, model

    if name in {"/push", "/banner"}:
        if arg:
            set_banner(arg)
            print_success("Banner set.")
        return True, model

    if name == "/clear-banner":
        clear_banner()
        print_success("Banner cleared.")
        return True, model

    if name == "/model":
        model = select_model(ctx.model_choice)
        print(f"Model changed to: {model}")
        return True, model

    if name == "/modelid":
        if not arg:
            print("Usage: /modelid <id>")
            return True, model
        model = arg.strip()
        print(f"Model set to: {model}")
        return True, model

    if name == "/api-base":
        if not arg:
            print(f"API base: {state.api_base_url}")
            return True, model
        state.api_base_url = arg.strip().rstrip("/")
        if not state.api_base_url.endswith("/v1"):
            state.api_base_url += "/v1"
        ctx.client = OpenAI(
            base_url=state.api_base_url,
            api_key=ctx.client.api_key or load_api_key(),
            default_headers={"HTTP-Referer": SITE_URL, "X-Title": SITE_NAME},
        )
        print(f"API base set to: {state.api_base_url}")
        return True, model

    if name in {"/prompt", "/mode"}:
        if arg and arg in {"default", "security", "coding"}:
            state.current_system = arg
            sync_system_message(messages, state)
            print(f"System prompt changed to: {state.current_system}")
        else:
            print("Usage: /mode default|security|coding")
        return True, model

    if name == "/system":
        if not arg:
            print("Usage: /system <instruction>")
            return True, model
        state.system_extra = (state.system_extra + "\n" + arg).strip()
        sync_system_message(messages, state)
        print("System instruction updated.")
        return True, model

    if name == "/reset":
        state.current_system = "default"
        state.system_extra = ""
        sync_system_message(messages, state)
        print("System prompt reset to default.")
        return True, model

    if name == "/stop":
        ctx.stop_event.set()
        print_warning("Stop requested. If a turn is running, press Ctrl-C.")
        return True, model

    if name == "/clear":
        messages[:] = [{"role": "system", "content": build_system_message(state)}]
        state.pinned_goal = ""
        state.total_tokens = 0
        print("Conversation cleared.")
        return True, model

    if name == "/info":
        show_info(state, model)
        return True, model

    if name == "/trust" and arg:
        level = arg.lower()
        if level == "read":
            state.auto_confirm_reads, state.auto_confirm_writes = True, False
        elif level == "write":
            state.auto_confirm_reads, state.auto_confirm_writes = True, True
        elif level == "all":
            state.auto_confirm_reads, state.auto_confirm_writes = True, True
        elif level == "ask":
            state.auto_confirm_reads, state.auto_confirm_writes = False, False
        else:
            print("Usage: /trust read|write|all|ask")
            return True, model
        print(
            f"Trust: reads={'auto' if state.auto_confirm_reads else 'ask'}, "
            f"writes={'auto' if state.auto_confirm_writes else 'ask'}"
        )
        return True, model
    elif name == "/plain":
        set_rich_enabled(False)
        print_info("Rich UI disabled. Use /rich to re-enable.")
        return True, model
    elif name == "/rich":
        set_rich_enabled(True)
        print_success(f"Rich UI {'enabled' if rich_enabled() else 'unavailable (pip install rich)'}")
        return True, model
    elif name == "/temperature" and arg:
        state.temperature = float(arg)
        print(f"Temperature set to {state.temperature}")
    elif name == "/maxtokens" and arg:
        state.max_output_tokens = int(arg)
        print(f"Max tokens set to {state.max_output_tokens}")
    elif name == "/json":
        state.use_json = not state.use_json
        print(f"JSON mode: {'ON' if state.use_json else 'OFF'}")
    elif name == "/agent" and arg:
        state.agent_mode = arg.lower() == "on"
        print(f"Agent mode: {'ON' if state.agent_mode else 'OFF'}")
    elif name == "/autoconfirm" and arg:
        on = arg.lower() == "on"
        state.auto_confirm_reads = on
        state.auto_confirm_writes = on
        print(f"Auto-confirm all tools: {'ON' if on else 'OFF'}")
    elif name == "/cd":
        if not arg:
            print(f"Current directory: {state.cwd}")
        else:
            target = expand_path(arg, state.cwd)
            if target.is_dir():
                state.cwd = target
                sync_system_message(messages, state)
                print(f"Working directory: {state.cwd}")
            else:
                print(f"Not a directory: {target}")
    elif name == "/save":
        path = expand_path(arg, state.cwd) if arg else state.session_file
        save_session(path, model, messages, state)
    elif name == "/export":
        path = expand_path(arg, state.cwd) if arg else state.cwd / "clawbot8_export.md"
        export_conversation(path, messages)
    elif name == "/paste":
        pasted = read_multiline_input()
        if pasted:
            ctx.last_user_input = pasted
            pin_goal_if_needed(messages, state, pasted)
            messages.append({"role": "user", "content": pasted})
            trim_context(messages)
            _, model = run_agent_with_stop(ctx, model, messages, state)
    elif name == "/undo":
        print("Removed last exchange." if undo_last_exchange(messages) else "Nothing to undo.")
    elif name == "/retry":
        if ctx.last_user_input and undo_last_exchange(messages):
            messages.append({"role": "user", "content": ctx.last_user_input})
            trim_context(messages)
            _, model = run_agent_with_stop(ctx, model, messages, state, label=f"{SITE_NAME} (retry)")
        else:
            print("No previous user message to retry.")
    elif name == "/load":
        path = expand_path(arg, state.cwd) if arg else state.session_file
        loaded = load_session(path)
        if loaded:
            model = loaded[0]
            messages[:] = loaded[1]
            for key, value in loaded[2].__dict__.items():
                if hasattr(state, key):
                    setattr(state, key, value)
            sync_system_message(messages, state)
            set_theme_by_name(state, state.theme)
    elif name == "/exec" and arg:
        command = arg
        if confirm_shell(command, state):
            stdout, stderr, ok = run_system_command(command, state)
            output = format_command_output(stdout, stderr, "" if ok else "[failed]")
            print(output)
            messages.append({"role": "assistant", "content": f"Command output:\n{output}"})
    elif name == "/run" and arg:
        command = arg
        if confirm_shell(command, state):
            stdout, stderr, ok = run_system_command(command, state)
            output = format_command_output(stdout, stderr, "" if ok else "[failed]")
            print(output)
            messages.append(
                {
                    "role": "user",
                    "content": f"I ran `{command}`.\n```\n{output}\n```\nAnalyze and suggest next steps.",
                }
            )
            trim_context(messages)
            _, model = run_agent_with_stop(ctx, model, messages, state, label=f"{SITE_NAME} (analysis)")
    elif name == "/autofix" and arg:
        command = arg
        if confirm_shell(command, state):
            stdout, stderr, ok = run_system_command(command, state)
            output = format_command_output(stdout, stderr, "" if ok else "[failed]")
            reply = get_ai_fix(FIX_MODEL, ctx.client, command, output)
            fix_cmd = parse_fix_json(reply)
            if fix_cmd and confirm_shell(fix_cmd, state):
                stdout2, stderr2, ok2 = run_system_command(fix_cmd, state)
                output2 = format_command_output(stdout2, stderr2, "" if ok2 else "[failed]")
                messages.append(
                    {
                        "role": "assistant",
                        "content": f"Command `{command}`:\n{output}\n\nFix `{fix_cmd}`:\n{output2}",
                    }
                )
    else:
        print("Unknown command. Type /help for available commands.")

    return True, model


def _request_stop(signum: int, frame: Any, stop_event: threading.Event) -> None:
    stop_event.set()


def run_agent_with_stop(
    ctx: ChatContext,
    model: str,
    messages: list[dict[str, Any]],
    state: Any,
    *,
    label: str = SITE_NAME,
) -> tuple[str, str]:
    ctx.stop_event.clear()
    old_handler: Any = None
    if sys.platform != "win32":
        old_handler = signal.signal(signal.SIGINT, lambda signum, frame: _request_stop(signum, frame, ctx.stop_event))
    try:
        return run_agent_turn(ctx.client, model, messages, state, label=label, stop_event=ctx.stop_event)
    finally:
        if old_handler is not None:
            signal.signal(signal.SIGINT, old_handler)


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clawbot8 interactive AI harness")
    parser.add_argument("--model", choices=sorted(FREE_MODELS), help="Model choice (1-5)")
    parser.add_argument("--model-id", metavar="ID", help="Custom model id")
    parser.add_argument("--api-base", metavar="URL", default="", help="OpenAI-compatible API base URL")
    parser.add_argument("--autoconfirm", action="store_true", help="Auto-confirm all tools")
    parser.add_argument("--trust", choices=["read", "write", "all", "ask"], default="read")
    parser.add_argument("--no-agent", action="store_true", help="Disable agent loop")
    parser.add_argument("--prompt", choices=("default", "security", "coding"), default="default")
    parser.add_argument("--json", action="store_true", help="Request JSON responses")
    parser.add_argument("--load", metavar="FILE", help="Load session JSON")
    parser.add_argument("--workspace", metavar="DIR", help="Sandbox tools to this directory")
    parser.add_argument("--theme", metavar="NAME", default="", help="Color theme")
    parser.add_argument("--no-autosave", action="store_true", help="Disable autosave on exit")
    parser.add_argument("--plain", action="store_true", help="Disable rich terminal UI")
    parser.add_argument("--version", action="store_true", help="Show version and exit")
    return parser.parse_args()


def chat_loop() -> None:
    args = parse_cli()
    if args.version:
        print(f"Clawbot8 v{__version__}")
        return

    cfg = AppConfig.load()
    set_rich_enabled(cfg.rich_ui and not args.plain)
    init_prompt_session()

    workspace = Path(args.workspace).expanduser().resolve() if args.workspace else (
        Path(cfg.workspace).expanduser().resolve() if cfg.workspace else Path.cwd()
    )
    state = session_state_from_config(cfg, workspace)
    state.current_system = args.prompt
    state.use_json = args.json
    state.agent_mode = not args.no_agent
    state.autosave = not args.no_autosave
    if args.theme:
        state.theme = args.theme
    if args.api_base:
        state.api_base_url = args.api_base.rstrip("/")
        if not state.api_base_url.endswith("/v1"):
            state.api_base_url += "/v1"

    set_theme_by_name(state, state.theme)

    if args.trust == "read":
        state.auto_confirm_reads, state.auto_confirm_writes = True, False
    elif args.trust == "write":
        state.auto_confirm_reads, state.auto_confirm_writes = True, True
    elif args.trust == "all":
        state.auto_confirm_reads, state.auto_confirm_writes = True, True
    else:
        state.auto_confirm_reads, state.auto_confirm_writes = False, False
    if args.autoconfirm:
        state.auto_confirm_reads = state.auto_confirm_writes = True

    api_key = load_api_key()
    if not api_key:
        print_error("Set OPENROUTER_API_KEY (or OPENAI_API_KEY/ANTHROPIC_API_KEY) in environment or .env file.")
        return

    model_choice = args.model or cfg.model_choice
    if args.model_id:
        model = args.model_id
    elif args.model:
        model = FREE_MODELS[args.model]["id"]
    else:
        model = cfg.model if cfg.model else select_model(model_choice)

    messages: list[dict[str, Any]] = [{"role": "system", "content": build_system_message(state)}]
    if args.load:
        loaded = load_session(Path(args.load).expanduser())
        if loaded:
            model, messages = loaded[0], loaded[1]
            state = loaded[2]
    elif cfg.autosave and state.session_file.is_file() and not args.load:
        loaded = load_session(state.session_file)
        if loaded:
            model, messages = loaded[0], loaded[1]
            state = loaded[2]

    client = OpenAI(
        base_url=state.api_base_url,
        api_key=api_key,
        default_headers={"HTTP-Referer": SITE_URL, "X-Title": SITE_NAME},
    )

    print_banner(model, state)

    ctx = ChatContext(client=client, model=model, model_choice=model_choice, messages=messages, state=state)

    while True:
        try:
            user_input = read_input("You: ")
            if not user_input:
                continue

            file_path = detect_file_read_request(user_input)
            if file_path:
                print_info(f"Detected file read: {file_path}")
                output = read_file_content(file_path, state)
                print_tool_result(output)
                messages.append(
                    {
                        "role": "user",
                        "content": f"User asked to read `{file_path}`:\n```\n{output}\n```",
                    }
                )
                trim_context(messages)
                _, ctx.model = run_agent_with_stop(ctx, ctx.model, messages, state)
                continue

            if user_input.startswith("/"):
                should_continue, ctx.model = handle_slash_command(ctx, user_input)
                if not should_continue:
                    break
                continue

            pin_goal_if_needed(messages, state, user_input)
            messages.append({"role": "user", "content": user_input})
            ctx.last_user_input = user_input
            trim_context(messages)
            sync_system_message(messages, state)
            _, ctx.model = run_agent_with_stop(ctx, ctx.model, messages, state)

        except KeyboardInterrupt:
            print_plain()
            maybe_autosave(ctx)
            print_info("Goodbye.")
            break
        except EOFError:
            maybe_autosave(ctx)
            print_info("Goodbye.")
            break
