from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

# Rich/prompt_toolkit are optional — fall back to plain terminal when missing.
try:
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.rule import Rule
    from rich.syntax import Syntax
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

from clawbot.config import HISTORY_FILE, SessionState

SLASH_COMMANDS = [
    "/help",
    "/quit",
    "/exit",
    "/model",
    "/temperature",
    "/maxtokens",
    "/json",
    "/prompt",
    "/clear",
    "/info",
    "/cd",
    "/save",
    "/load",
    "/export",
    "/paste",
    "/undo",
    "/retry",
    "/modelid",
    "/agent",
    "/trust",
    "/autoconfirm",
    "/exec",
    "/run",
    "/autofix",
    "/plain",
    "/rich",
]

_console: Console | None = None
_use_rich = True
_prompt_session: PromptSession | None = None


@dataclass
class TurnStats:
    tokens_delta: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def set_rich_enabled(enabled: bool) -> None:
    global _use_rich
    _use_rich = enabled and RICH_AVAILABLE


def rich_enabled() -> bool:
    return _use_rich and RICH_AVAILABLE


def get_console() -> Console | None:
    global _console
    if not rich_enabled():
        return None
    if _console is None:
        _console = Console(highlight=False)
    return _console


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
        print(message)


def print_success(message: str) -> None:
    console = get_console()
    if console:
        console.print(message, style="green")
    else:
        print(message)


def print_warning(message: str) -> None:
    console = get_console()
    if console:
        console.print(message, style="yellow")
    else:
        print(message)


def print_error(message: str) -> None:
    console = get_console()
    if console:
        console.print(message, style="bold red")
    else:
        print(message)


def print_banner(model: str, state: SessionState) -> None:
    console = get_console()
    trust = (
        f"reads={'auto' if state.auto_confirm_reads else 'ask'}, "
        f"writes={'auto' if state.auto_confirm_writes else 'ask'}"
    )
    body = (
        f"[bold]Clawbot8[/bold] agent harness\n"
        f"Model: [cyan]{model}[/cyan]\n"
        f"CWD: {state.cwd}\n"
        f"Workspace: {state.workspace or state.cwd}\n"
        f"Trust: {trust}\n"
        f"UI: {'rich' if rich_enabled() else 'plain'} | "
        f"Input: {'prompt_toolkit' if _prompt_session else 'readline'}"
    )
    if console:
        console.print(Panel(body, title="Ready", border_style="blue"))
        console.print("Type [bold]/help[/bold] for commands\n")
    else:
        print("=" * 72)
        print("Clawbot8 — agent harness")
        print(f"Model: {model}")
        print(f"CWD: {state.cwd} | Workspace: {state.workspace or state.cwd}")
        print(f"Trust: {trust}")
        print("Type /help for commands")
        print("=" * 72 + "\n")


def print_status_line(line: str) -> None:
    console = get_console()
    if console:
        console.print(Rule(line, style="dim"))
    else:
        print(line)


def print_assistant_label(label: str) -> None:
    console = get_console()
    if console:
        console.print(f"[bold cyan]{label}:[/bold cyan] ", end="")
    else:
        print(f"{label}: ", end="", flush=True)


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
        print(f"\n🔧 Tool: {name}({arguments})")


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
        print(f"📤 Result:\n{result}\n")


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
