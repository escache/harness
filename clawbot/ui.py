from __future__ import annotations

import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from clawbot import theme
from clawbot.config import HISTORY_FILE, SessionState

# Rich/prompt_toolkit are optional — fall back to plain terminal when missing.
try:
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.rule import Rule
    from rich.syntax import Syntax
    from rich.table import Table
    from rich.text import Text

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import WordCompleter
    from prompt_toolkit.history import FileHistory

    PROMPT_TOOLKIT_AVAILABLE = True
except ImportError:
    PROMPT_TOOLKIT_AVAILABLE = False

SLASH_COMMANDS = [
    "/help",
    "/quit",
    "/exit",
    "/model",
    "/modelid",
    "/api-base",
    "/temperature",
    "/maxtokens",
    "/json",
    "/prompt",
    "/mode",
    "/system",
    "/reset",
    "/clear",
    "/info",
    "/config",
    "/version",
    "/colors",
    "/theme",
    "/cd",
    "/save",
    "/load",
    "/export",
    "/paste",
    "/undo",
    "/retry",
    "/agent",
    "/trust",
    "/autoconfirm",
    "/exec",
    "/run",
    "/autofix",
    "/plain",
    "/rich",
    "/push",
    "/banner",
    "/clear-banner",
    "/clearbanner",
    "/stop",
]

_console: Console | None = None
_use_rich = True
_prompt_session: PromptSession | None = None
_BANNER_TEXT = ""


@dataclass
class TurnStats:
    tokens_delta: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def set_rich_enabled(enabled: bool) -> None:
    global _use_rich, _console
    _use_rich = enabled and RICH_AVAILABLE
    _console = None


def rich_enabled() -> bool:
    return _use_rich and RICH_AVAILABLE


def _reset_console() -> None:
    global _console
    _console = None


def get_console() -> Console | None:
    global _console
    if not rich_enabled():
        return None
    if _console is None:
        color_system = None if os.environ.get("NO_COLOR") else "auto"
        _console = Console(
            highlight=False,
            theme=theme.get_theme().rich_theme(),
            color_system=color_system,
        )
    return _console


def apply_theme(theme_obj: theme.ColorTheme) -> None:
    """Activate a theme and recreate the Rich console so markup uses it."""
    theme.set_theme(theme_obj)
    _reset_console()


def init_prompt_session() -> None:
    global _prompt_session
    if not PROMPT_TOOLKIT_AVAILABLE or not sys.stdin.isatty():
        return
    completer = WordCompleter(SLASH_COMMANDS, ignore_case=True, sentence=True)
    _prompt_session = PromptSession(
        history=FileHistory(str(HISTORY_FILE)),
        completer=completer,
    )


def read_input(prompt: str = "You: ") -> str:
    if _prompt_session is not None:
        try:
            return _prompt_session.prompt(prompt).strip()
        except EOFError:
            raise
        except KeyboardInterrupt:
            raise
    return input(prompt).strip()


def print_plain(message: str = "") -> None:
    if message:
        print(message)
    else:
        print()


def print_info(message: str) -> None:
    console = get_console()
    if console:
        console.print(message, style="dim")
    else:
        theme.cprint(message, "DIM")


def print_success(message: str) -> None:
    console = get_console()
    if console:
        console.print(message, style="green")
    else:
        theme.cprint(message, "BRIGHT_GREEN")


def print_warning(message: str) -> None:
    console = get_console()
    if console:
        console.print(message, style="yellow")
    else:
        theme.cprint(message, "BRIGHT_YELLOW")


def print_error(message: str) -> None:
    console = get_console()
    if console:
        console.print(message, style="bold red")
    else:
        theme.cprint(message, "BRIGHT_RED")


def set_banner(text: str) -> None:
    global _BANNER_TEXT
    _BANNER_TEXT = text


def get_banner() -> str:
    return _BANNER_TEXT


def clear_banner() -> None:
    global _BANNER_TEXT
    _BANNER_TEXT = ""


def render_banner() -> None:
    text = get_banner()
    if not text:
        return
    console = get_console()
    if console:
        console.print(
            Panel(
                Text(text, style="bold magenta"),
                border_style="magenta",
                padding=(0, 2),
            )
        )
    else:
        w = theme.term_cols()
        banner_text = f" 📢 {text} "
        pad = max(2, (w - len(banner_text)) // 2)
        theme.cprint(" " * pad + "╭" + "─" * (len(banner_text) + 2) + "╮", "MAGENTA")
        theme.cprint(" " * pad + "│" + banner_text + "│", "MAGENTA")
        theme.cprint(" " * pad + "╰" + "─" * (len(banner_text) + 2) + "╯", "MAGENTA")
        print()


def print_banner(model: str, state: SessionState, api_base: str = "") -> None:
    """Dashboard-style welcome screen."""
    from clawbot.config import __version__

    console = get_console()
    if console:
        logo = Text(
            "    ██████╗  ██████╗ ██╗    ██╗███╗   ██╗████████╗██╗   ██╗██████╗ ██╗██████╗ \n"
            "    ██╔══██╗██╔═══██╗██║    ██║████╗  ██║╚══██╔══╝██║   ██║██╔══██╗██║██╔══██╗\n"
            "    ██████╔╝██║   ██║██║ █╗ ██║██╔██╗ ██║   ██║   ██║   ██║██████╔╝██║██████╔╝\n"
            "    ██╔══██╗██║   ██║██║███╗██║██║╚██╗██║   ██║   ██║   ██║██╔═══╝ ██║██╔═══╝ \n"
            "    ██████╔╝╚██████╔╝╚███╔███╔╝██║ ╚████║   ██║   ╚██████╔╝██║     ██║██║     \n"
            "    ╚═════╝  ╚═════╝  ╚══╝╚══╝ ╚═╝  ╚═══╝   ╚═╝    ╚═════╝ ╚═╝     ╚═╝╚═╝     ",
            style="orange1",
        )
        console.print(logo, justify="center")
        print()

        sys_panel = Panel(
            f"● System Online\n"
            f"◉ Endpoint: [dim]{api_base or state.api_base_url}[/]\n"
            f"◉ Model:    [dim]{model}[/]\n"
            f"◉ Version:  [dim]{__version__}[/]",
            title="[bold]System Status[/]",
            border_style="bright_cyan",
            width=38,
        )
        cap_panel = Panel(
            "⚡ Native Tool Calls\n"
            "⚡ Text Tool Parsing\n"
            "⚡ Slash Commands\n"
            "⚡ Retry w/ Backoff\n"
            "⚡ Streaming",
            title="[bold]Capabilities[/]",
            border_style="bright_yellow",
            width=38,
        )
        cfg_panel = Panel(
            f"Context: [dim]{state.max_output_tokens * 40:,}[/]\n"
            f"Output:  [dim]{state.max_output_tokens:,} tok[/]\n"
            f"Theme:   [dim]{state.theme}[/]\n"
            f"Agent:   [dim]{'ON' if state.agent_mode else 'OFF'}[/]\n"
            f"CWD:     [dim]{state.cwd}[/]",
            title="[bold]Configuration[/]",
            border_style="bright_magenta",
            width=38,
        )

        table = Table.grid(expand=True)
        table.add_column(justify="center")
        table.add_column(justify="center")
        table.add_row(sys_panel, cap_panel)
        console.print(table, justify="center")
        console.print(cfg_panel, justify="center")
        console.print(
            f"\n[dim]Type [/][yellow]/help[/][dim] for commands, "
            f"[/][yellow]/theme[/][dim] for colors, "
            f"[/][yellow]/config[/][dim] to see settings.[/]"
        )
    else:
        theme.divider(f" {theme.color('Clawbot8', 'BRIGHT_CYAN')} ", accent="CYAN")
        theme.cprint(f"  Endpoint: {api_base or state.api_base_url}", "DIM")
        theme.cprint(f"  Model:    {model}", "DIM")
        theme.cprint(f"  Version:  {__version__}", "DIM")
        theme.cprint(f"  Theme:   {state.theme}", "DIM")
        theme.divider(accent="CYAN")


def render_chat_bubble(role: str, content: str, timestamp: str = "") -> None:
    """Render a user or assistant message as a styled bubble."""
    console = get_console()
    body = content
    if timestamp:
        body += f"\n[dim]{timestamp}[/]"
    if console:
        if role == "user":
            title = "🧑 YOU"
            border = "blue"
        else:
            title = "🤖 ASSISTANT"
            border = "green"
        console.print(
            Panel(
                body,
                title=f"[bold]{title}[/]",
                border_style=border,
                padding=(0, 1),
                width=min(max(len(content) + 10, 40), theme.term_cols() - 10),
            )
        )
    else:
        label = "YOU" if role == "user" else "ASSISTANT"
        accent = "BRIGHT_BLUE" if role == "user" else "BRIGHT_GREEN"
        theme.box(f" {label} ", content, accent=accent, width=theme.term_cols() - 12)
        if timestamp:
            theme.cprint(f"  {timestamp}", "DIM")


def render_tool_call(tool_name: str, args: dict, result_preview: str = "") -> None:
    """Render a tool call as a panel."""
    console = get_console()
    if tool_name == "run_shell":
        icon, border = "🔧", "yellow"
    elif tool_name in {"read_file", "list_dir", "search_files"}:
        icon, border = "📖", "cyan"
    elif tool_name in {"web_search", "web_get_contents"}:
        icon, border = "🌐", "blue"
    else:
        icon, border = "🛠", "magenta"

    preview = result_preview[:2000] + "..." if len(result_preview) > 2000 else result_preview
    body = f"[bold]Args:[/] {args}"
    if preview:
        body += f"\n\n[dim]{preview}[/]"

    if console:
        console.print(
            Panel(
                body,
                title=f"{icon} [bold]{tool_name.upper()}[/]",
                border_style=border,
                padding=(0, 1),
                width=min(max(len(result_preview) + 10, 50), theme.term_cols() - 4),
            )
        )
    else:
        theme.divider(f" {icon} {tool_name.upper()} ", accent=border.upper())
        theme.cprint(f"  Args: {args}", "DIM")
        if preview:
            theme.cprint(preview, "GREY")


def render_status_bar(mode: str, messages_count: int, state: SessionState) -> None:
    """Render a persistent status bar."""
    from clawbot.config import __version__

    console = get_console()
    if console:
        left = Text.assemble(
            ("🦀 ", "orange1"),
            (mode.upper(), "bold cyan"),
            (" │ ", "bright_black"),
            ("📄 ", "cyan"),
            (f"{messages_count} msgs", "dim"),
            (" │ ", "bright_black"),
            ("⚙️ ", "yellow"),
            (state.api_base_url.split("/")[-1][:20] if state.api_base_url else "local", "dim"),
            (" │ ", "bright_black"),
            ("🧩 ", "magenta"),
            (f"step {state.agent_step}", "dim"),
            (" │ ", "bright_black"),
            ("📊 ", "green"),
            (f"{state.total_tokens} tok", "dim"),
        )
        right = Text(f"v{__version__}", style="dim")
        table = Table.grid(expand=True)
        table.add_column(justify="left")
        table.add_column(justify="right")
        table.add_row(left, right)
        console.print(Panel(table, border_style="bright_black", padding=(0, 1)))
    else:
        left = (
            f" {theme.color('🦀', 'ORANGE')} {theme.color(mode.upper(), 'BOLD')} │ "
            f"{theme.color('📄', 'CYAN')} {messages_count} msgs │ "
            f"{theme.color('⚙️', 'YELLOW')} {state.api_base_url.split('/')[-1][:20]} │ "
            f"step {state.agent_step} │ {theme.color('📊', 'GREEN')} {state.total_tokens} tok "
        )
        right = f" v{__version__} "
        clean_left = re.sub(r"\033\[[0-9;]*m", "", left)
        w = theme.term_cols()
        pad = max(1, w - len(clean_left) - len(right))
        theme.cprint(left + " " * pad + right, "DIM")
        theme.rule(accent="GREY")


def print_command_reference() -> None:
    """Render a categorized slash-command reference."""
    console = get_console()
    categories = [
        (
            "Session Control",
            [
                "/mode <name>", "Switch prompt mode (default/security/coding)",
                "/system <text>", "Append custom system instruction",
                "/reset", "Reset system prompt to default",
                "/clear", "Wipe conversation history",
                "/stop", "Interrupt the current turn",
                "/quit, /exit", "Exit Clawbot8",
            ],
            "bright_cyan",
        ),
        (
            "Display",
            [
                "/theme <name>", "Switch color theme",
                "/colors", "Show color configuration",
                "/version", "Show version info",
                "/config", "Show current config",
                "/plain", "Disable rich UI",
                "/rich", "Enable rich UI",
            ],
            "bright_magenta",
        ),
        (
            "Model & Provider",
            [
                "/modelid <id>", "Set custom model id",
                "/api-base <url>", "Set API base URL",
                "/model", "Choose from free OpenRouter models",
                "/temperature X", "Set temperature",
                "/maxtokens X", "Set max output tokens",
            ],
            "bright_yellow",
        ),
        (
            "Tools & Execution",
            [
                "/trust read|write|all|ask", "Trust tier for tool confirmations",
                "/agent on|off", "Toggle agent loop",
                "/exec <cmd>", "Run a shell command",
                "/run <cmd>", "Run command and ask AI to analyze",
                "/autofix <cmd>", "Run command and ask AI for a fix",
            ],
            "bright_green",
        ),
        (
            "Persistence",
            [
                "/save [file]", "Save conversation",
                "/load [file]", "Load conversation",
                "/export [file]", "Export as Markdown",
                "/undo", "Remove last exchange",
                "/retry", "Re-run last message",
            ],
            "bright_blue",
        ),
        (
            "Banner",
            [
                "/push <text>", "Set sticky banner",
                "/banner <text>", "Alias for /push",
                "/clear-banner", "Remove banner",
            ],
            "bright_red",
        ),
    ]

    if console:
        console.print(Rule("[bold]Command Reference[/]", style="dim"))
        for title, items, color in categories:
            rows = []
            for i in range(0, len(items), 2):
                rows.append(f"[bold {color}]{items[i]}[/]  {items[i+1]}")
            console.print(
                Panel("\n".join(rows), title=f"[bold]{title}[/]", border_style=color)
            )
    else:
        theme.divider(" Command Reference ", accent="CYAN")
        for title, items, color in categories:
            theme.cprint(f" {title} ", f"BOLD {color.upper()}")
            for i in range(0, len(items), 2):
                theme.cprint(f"  {items[i]}", color.upper(), end="")
                theme.cprint(f"  {items[i+1]}", "DIM")


def print_color_config() -> None:
    """Display the current theme color swatches."""
    console = get_console()
    rows = []
    for slot in theme.COLOR_SLOTS:
        code = getattr(theme.get_theme(), slot)
        sample = theme.color("████", slot) if code else "    "
        rows.append(f"  {theme.color(slot.rjust(18), 'BOLD')}  {sample}  {code!r}")
    if console:
        console.print(Panel("\n".join(rows), title="[bold]Color Configuration[/]", border_style="cyan"))
    else:
        theme.box(" Color Configuration ", "\n".join(rows), accent="CYAN")


def print_status_line(line: str) -> None:
    console = get_console()
    if console:
        console.print(Rule(line, style="dim"))
    else:
        print(line)


def print_assistant_label(label: str) -> None:
    console = get_console()
    if console:
        console.print(f"[bold cyan]{label}:[/] ", end="")
    else:
        print(f"{theme.color(label, 'BRIGHT_CYAN')}: ", end="", flush=True)


def print_stream_chunk(text: str) -> None:
    print(text, end="", flush=True)


def render_assistant_message(content: str) -> None:
    if not content.strip():
        return
    console = get_console()
    if not console:
        return
    if "```" in content or content.lstrip().startswith("#"):
        console.print(Markdown(content))
    else:
        console.print(content)


def print_tool_header(name: str, arguments: str) -> None:
    console = get_console()
    if console:
        console.print(f"\n[bold magenta]🔧 {name}[/bold magenta] [dim]{arguments}[/dim]")
    else:
        theme.cprint(f"\n🔧 Tool: {name}({arguments})", "BRIGHT_MAGENTA")


def print_tool_result(result: str) -> None:
    console = get_console()
    if console:
        if result.startswith("Error"):
            console.print(Panel(result, title="Result", border_style="red"))
        elif len(result) > 400 and ("```" in result or "\n" in result):
            preview = result[:2000] + ("\n...[truncated display]" if len(result) > 2000 else "")
            console.print(Panel(preview, title="Result", border_style="green"))
        else:
            console.print(Panel(result, title="Result", border_style="green"))
    else:
        theme.cprint("📤 Result:", "BRIGHT_GREEN")
        print(result)


def print_diff_preview(diff: str, title: str = "diff preview") -> None:
    console = get_console()
    if console and diff.strip():
        console.print(Panel(Syntax(diff, "diff", theme="monokai", word_wrap=True), title=title))
    else:
        print(f"\n--- {title} ---\n{diff}\n--- end ---\n")


def print_turn_stats(stats: TurnStats, state: SessionState) -> None:
    parts = [f"turn +{stats.tokens_delta:,} tokens"]
    if stats.prompt_tokens or stats.completion_tokens:
        parts.append(f"({stats.prompt_tokens:,} in / {stats.completion_tokens:,} out)")
    parts.append(f"session total {state.total_tokens:,}")
    print_info(" | ".join(parts))


@contextmanager
def spinner(message: str) -> Iterator[None]:
    console = get_console()
    if console:
        from rich.progress import Progress, SpinnerColumn, TextColumn

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
            console=console,
        ) as progress:
            progress.add_task(description=message, total=None)
            yield
    else:
        print(f"{message}...", flush=True)
        yield


def confirm(prompt: str, *, default_no: bool = True) -> bool:
    suffix = " (y/N): " if default_no else " (Y/n): "
    if _prompt_session is not None:
        try:
            answer = _prompt_session.prompt(prompt + suffix).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
    else:
        answer = input(prompt + suffix).strip().lower()
    if not answer:
        return not default_no
    return answer == "y"


def confirm_auto(prompt: str) -> None:
    print_info(f"{prompt} [auto-confirmed]")
