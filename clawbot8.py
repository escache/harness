#!/usr/bin/env python3
"""
Clawbot8 - upgraded interactive OpenRouter harness.

Features:
- argparse CLI flags
- SessionState dataclass
- workspace sandbox for paths and shell cwd
- dangerous command detection
- save/load sessions
- readline history persistence
- tool calling: run_shell, read_file, write_file, list_dir, search_files
- slash commands including /paste, /undo, /retry, /export, /cd, /quit
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import readline  # type: ignore
except Exception:  # pragma: no cover - readline may be unavailable
    readline = None

try:
    from openai import OpenAI
except ImportError:
    print("Missing dependency: openai")
    print()
    print("Install dependencies from requirements.txt.")
    print("On Debian/Ubuntu with a virtual environment:")
    print("  ./setup.sh")
    print("  ./run.sh")
    print()
    print("Or manually:")
    print("  python3 -m venv .venv")
    print("  . .venv/bin/activate")
    print("  python -m pip install -r requirements.txt")
    print("  python clawbot8.py")
    raise SystemExit(1)


SITE_URL = "https://github.com/accessor-io/access0r"
SITE_NAME = "Clawbot8"
DEFAULT_MODEL = "openrouter/free"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_CONTEXT_MESSAGES = 40
DEFAULT_MAX_AGENT_STEPS = 8
DEFAULT_COMMAND_TIMEOUT = 30

SYSTEM_PROMPTS = {
    "default": (
        "You are Clawbot8, a precise and practical engineering assistant. "
        "Use tools when needed and avoid inventing filesystem or command results."
    ),
    "security": (
        "You are Clawbot8 in security mode. Prioritize threat modeling, least privilege, "
        "hardening, and concise risk-oriented recommendations."
    ),
    "coding": (
        "You are Clawbot8 in coding mode. Produce clear, maintainable, tested code and "
        "reason explicitly about edge cases."
    ),
}

DANGEROUS_COMMAND_PATTERNS = [
    re.compile(r"(^|\s)rm\s+-rf\s+/\s*$"),
    re.compile(r"(^|\s)mkfs(\.| )"),
    re.compile(r"(^|\s)dd\s+if="),
    re.compile(r"(^|\s)shutdown(\s|$)"),
    re.compile(r"(^|\s)reboot(\s|$)"),
    re.compile(r":\(\)\s*\{\s*:\|\:&\s*\};:"),
    re.compile(r"(^|\s)chmod\s+-R\s+777\s+/"),
    re.compile(r"(^|\s)chown\s+-R\s+\w+\s+/"),
]

TEXT_TOOL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "run_shell",
        re.compile(
            r"<tool_call>\s*run_shell\s*<arg_key>command</arg_key>\s*"
            r"<arg_value>(.*?)</arg_value>\s*</tool_call>",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "run_shell",
        re.compile(
            r"<tool_call>\s*shell\s*<arg_key>command</arg_key>\s*"
            r"<arg_value>(.*?)</arg_value>\s*</tool_call>",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "read_file",
        re.compile(
            r"<tool_call>\s*read_file\s*<arg_key>path</arg_key>\s*"
            r"<arg_value>(.*?)</arg_value>\s*</tool_call>",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
]


@dataclass
class SessionState:
    model: str
    messages: list[dict[str, Any]]
    temperature: float
    max_tokens: int
    json_mode: bool
    agent_mode: bool
    auto_confirm_tools: bool
    cwd: str
    last_user_prompt: str = ""
    undo_stack: list[list[dict[str, Any]]] = field(default_factory=list)


def load_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    candidates = [Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() == "OPENROUTER_API_KEY":
                return value.strip().strip("\"'")
    return ""


def init_readline(history_file: Path) -> None:
    if readline is None:
        return
    try:
        if history_file.exists():
            readline.read_history_file(str(history_file))
    except Exception:
        return


def save_readline_history(history_file: Path) -> None:
    if readline is None:
        return
    try:
        history_file.parent.mkdir(parents=True, exist_ok=True)
        readline.write_history_file(str(history_file))
    except Exception:
        return


def is_within_workspace(path: Path, workspace_root: Path) -> bool:
    try:
        path.resolve().relative_to(workspace_root.resolve())
        return True
    except Exception:
        return False


def resolve_workspace_path(
    state: SessionState,
    workspace_root: Path,
    raw_path: str,
    *,
    must_exist: bool = False,
) -> Path:
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = Path(state.cwd) / candidate
    resolved = candidate.resolve()
    if not is_within_workspace(resolved, workspace_root):
        raise PermissionError(
            f"Path escapes workspace sandbox: {resolved} (root: {workspace_root})"
        )
    if must_exist and not resolved.exists():
        raise FileNotFoundError(str(resolved))
    return resolved


def trim_context(messages: list[dict[str, Any]], max_messages: int) -> None:
    if len(messages) <= max_messages + 1:
        return
    # Keep system prompt + latest messages.
    del messages[1 : len(messages) - max_messages]


def format_command_output(stdout: str, stderr: str) -> str:
    if stdout and stderr:
        return f"{stdout.rstrip()}\n\n[stderr]\n{stderr.rstrip()}"
    if stdout:
        return stdout.rstrip()
    if stderr:
        return f"[stderr]\n{stderr.rstrip()}"
    return "(no output)"


def command_is_dangerous(command: str) -> bool:
    normalized = " ".join(command.strip().split())
    for pattern in DANGEROUS_COMMAND_PATTERNS:
        if pattern.search(normalized):
            return True
    return False


def confirm_action(prompt: str, *, auto_confirm: bool) -> bool:
    if auto_confirm:
        print(f"{prompt} [auto-confirmed]")
        return True
    answer = input(f"{prompt} (y/N): ").strip().lower()
    return answer == "y"


def run_system_command(
    command: str,
    cwd: str,
    timeout: int,
    *,
    allow_dangerous: bool,
) -> tuple[str, str, bool]:
    if command_is_dangerous(command) and not allow_dangerous:
        return (
            "",
            "Blocked potentially dangerous command. Use --allow-dangerous to override.",
            False,
        )
    try:
        proc = subprocess.run(
            command,
            cwd=cwd,
            shell=True,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        return proc.stdout, proc.stderr, proc.returncode == 0
    except subprocess.TimeoutExpired:
        return "", f"Command timed out after {timeout} seconds.", False
    except Exception as exc:
        return "", str(exc), False


def read_file(path: Path) -> str:
    if path.is_dir():
        return f"Error: `{path}` is a directory."
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Error: `{path}` is not UTF-8 text."
    except Exception as exc:
        return f"Error reading `{path}`: {exc}"
    if not content:
        return "File is empty."
    return content


def write_file(path: Path, content: str, *, append: bool = False) -> str:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if append:
            with path.open("a", encoding="utf-8") as f:
                f.write(content)
        else:
            path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as exc:
        return f"Error writing `{path}`: {exc}"


def list_dir(path: Path) -> str:
    if not path.exists():
        return f"Error: `{path}` does not exist."
    if not path.is_dir():
        return f"Error: `{path}` is not a directory."
    entries: list[dict[str, Any]] = []
    try:
        for entry in sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            entries.append(
                {
                    "name": entry.name,
                    "type": "dir" if entry.is_dir() else "file",
                    "size": entry.stat().st_size if entry.is_file() else None,
                }
            )
    except Exception as exc:
        return f"Error listing `{path}`: {exc}"
    return json.dumps({"path": str(path), "entries": entries}, indent=2)


def search_files(base: Path, pattern: str, *, max_results: int = 200) -> str:
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return f"Invalid regex pattern: {exc}"
    results: list[str] = []
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d != ".git"]
        for name in files:
            rel = str((Path(root) / name).relative_to(base))
            if regex.search(rel):
                results.append(rel)
                if len(results) >= max_results:
                    return json.dumps(
                        {"pattern": pattern, "truncated": True, "results": results},
                        indent=2,
                    )
    return json.dumps(
        {"pattern": pattern, "truncated": False, "results": results},
        indent=2,
    )


def parse_text_tool_calls(text: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for name, pattern in TEXT_TOOL_PATTERNS:
        for match in pattern.finditer(text):
            value = match.group(1).strip()
            key = (name, value)
            if key in seen:
                continue
            seen.add(key)
            if name == "run_shell":
                calls.append({"name": name, "arguments": {"command": value}})
            elif name == "read_file":
                calls.append({"name": name, "arguments": {"path": value}})
    return calls


def tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "run_shell",
                "description": "Execute a shell command in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read text content from a file in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write UTF-8 text content to a workspace file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "append": {"type": "boolean"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_dir",
                "description": "List files and directories.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Search file paths by regex from a base directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string"},
                        "max_results": {"type": "integer"},
                    },
                    "required": ["pattern"],
                },
            },
        },
    ]


def execute_tool_call(
    name: str,
    arguments: dict[str, Any],
    state: SessionState,
    workspace_root: Path,
    timeout: int,
    *,
    allow_dangerous: bool,
) -> str:
    try:
        if name == "run_shell":
            command = str(arguments.get("command", "")).strip()
            if not command:
                return "Error: empty command"
            if not confirm_action(
                f"Execute shell command `{command}`?",
                auto_confirm=state.auto_confirm_tools,
            ):
                return "Cancelled by user."
            stdout, stderr, _ = run_system_command(
                command,
                cwd=state.cwd,
                timeout=timeout,
                allow_dangerous=allow_dangerous,
            )
            return format_command_output(stdout, stderr)

        if name == "read_file":
            raw_path = str(arguments.get("path", "")).strip()
            if not raw_path:
                return "Error: empty path"
            path = resolve_workspace_path(state, workspace_root, raw_path, must_exist=True)
            return read_file(path)

        if name == "write_file":
            raw_path = str(arguments.get("path", "")).strip()
            content = str(arguments.get("content", ""))
            append = bool(arguments.get("append", False))
            if not raw_path:
                return "Error: empty path"
            path = resolve_workspace_path(state, workspace_root, raw_path)
            return write_file(path, content, append=append)

        if name == "list_dir":
            raw_path = str(arguments.get("path", ".")).strip() or "."
            path = resolve_workspace_path(state, workspace_root, raw_path, must_exist=True)
            return list_dir(path)

        if name == "search_files":
            pattern = str(arguments.get("pattern", "")).strip()
            raw_path = str(arguments.get("path", ".")).strip() or "."
            max_results = int(arguments.get("max_results", 200))
            if not pattern:
                return "Error: empty pattern"
            base = resolve_workspace_path(state, workspace_root, raw_path, must_exist=True)
            if not base.is_dir():
                return f"Error: `{base}` is not a directory."
            return search_files(base, pattern, max_results=max_results)

    except Exception as exc:
        return f"Tool error: {exc}"

    return f"Error: unknown tool `{name}`"


def serialize_tool_calls(tool_calls: list[Any]) -> list[dict[str, Any]]:
    packed: list[dict[str, Any]] = []
    for call in tool_calls:
        packed.append(
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments or "{}",
                },
            }
        )
    return packed


def save_session(path: Path, state: SessionState) -> None:
    payload = {
        "model": state.model,
        "messages": state.messages,
        "temperature": state.temperature,
        "max_tokens": state.max_tokens,
        "json_mode": state.json_mode,
        "agent_mode": state.agent_mode,
        "auto_confirm_tools": state.auto_confirm_tools,
        "cwd": state.cwd,
        "last_user_prompt": state.last_user_prompt,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_session(path: Path) -> tuple[str, list[dict[str, Any]], dict[str, Any]] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Failed to load session: {exc}")
        return None
    model = data.get("model", DEFAULT_MODEL)
    messages = data.get("messages", [])
    if not isinstance(messages, list):
        print("Invalid session file: messages must be a list.")
        return None
    return model, messages, data


def export_transcript(path: Path, state: SessionState) -> str:
    rows: list[str] = []
    for message in state.messages:
        role = message.get("role", "unknown").upper()
        content = message.get("content", "")
        rows.append(f"## {role}\n\n{content}\n")
    return write_file(path, "\n".join(rows), append=False)


def collect_paste() -> str:
    print("Paste mode: enter lines, then type .end on its own line.")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == ".end":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def print_help() -> None:
    print(
        """
Commands:
  /help                    Show this help
  /model [MODEL]           Show/change model
  /temperature X           Set temperature
  /maxtokens N             Set max output tokens
  /json                    Toggle JSON response mode
  /agent on|off            Toggle auto tool-loop agent mode
  /autoconfirm on|off      Toggle confirmation for tool execution
  /cd [PATH]               Change cwd (workspace sandboxed)
  /save [FILE]             Save session to JSON
  /load [FILE]             Load session from JSON
  /clear                   Clear conversation (keep system prompt)
  /undo                    Undo to previous conversation snapshot
  /retry                   Retry last user prompt
  /paste                   Paste multiline message, end with .end
  /export [FILE]           Export transcript as markdown
  /exec <cmd>              Run shell command only
  /run <cmd>               Run shell command then ask model to analyze output
  /quit                    Exit
"""
    )


def handle_slash_command(
    command_line: str,
    state: SessionState,
    workspace_root: Path,
    default_session_path: Path,
) -> tuple[bool, bool, str | None]:
    """
    Returns (handled, should_quit, user_prompt_override).
    If user_prompt_override is not None, the caller should submit it to the model.
    """
    messages = state.messages
    try:
        parts = shlex.split(command_line)
    except ValueError as exc:
        print(f"Parse error: {exc}")
        return True, False, None
    if not parts:
        return True, False, None

    cmd = parts[0].lower()

    if cmd == "/help":
        print_help()
        return True, False, None

    if cmd == "/model":
        if len(parts) == 1:
            print(f"Current model: {state.model}")
        else:
            state.model = parts[1]
            print(f"Model set to: {state.model}")
        return True, False, None

    if cmd == "/temperature":
        if len(parts) < 2:
            print(f"Current temperature: {state.temperature}")
        else:
            state.temperature = float(parts[1])
            print(f"Temperature set to: {state.temperature}")
        return True, False, None

    if cmd == "/maxtokens":
        if len(parts) < 2:
            print(f"Current max tokens: {state.max_tokens}")
        else:
            state.max_tokens = int(parts[1])
            print(f"Max tokens set to: {state.max_tokens}")
        return True, False, None

    if cmd == "/json":
        state.json_mode = not state.json_mode
        print(f"JSON mode: {'ON' if state.json_mode else 'OFF'}")
        return True, False, None

    if cmd == "/agent":
        if len(parts) < 2:
            print(f"Agent mode: {'ON' if state.agent_mode else 'OFF'}")
        else:
            state.agent_mode = parts[1].lower() == "on"
            print(f"Agent mode: {'ON' if state.agent_mode else 'OFF'}")
        return True, False, None

    if cmd == "/autoconfirm":
        if len(parts) < 2:
            print(f"Auto-confirm tools: {'ON' if state.auto_confirm_tools else 'OFF'}")
        else:
            state.auto_confirm_tools = parts[1].lower() == "on"
            print(f"Auto-confirm tools: {'ON' if state.auto_confirm_tools else 'OFF'}")
        return True, False, None

    if cmd == "/cd":
        target_raw = parts[1] if len(parts) > 1 else "."
        try:
            target = resolve_workspace_path(
                state,
                workspace_root,
                target_raw,
                must_exist=True,
            )
        except Exception as exc:
            print(f"/cd failed: {exc}")
            return True, False, None
        if not target.is_dir():
            print(f"/cd failed: not a directory: {target}")
            return True, False, None
        state.cwd = str(target)
        print(f"cwd: {state.cwd}")
        return True, False, None

    if cmd == "/save":
        target_raw = parts[1] if len(parts) > 1 else str(default_session_path)
        try:
            target = resolve_workspace_path(state, workspace_root, target_raw)
            save_session(target, state)
            print(f"Session saved: {target}")
        except Exception as exc:
            print(f"/save failed: {exc}")
        return True, False, None

    if cmd == "/load":
        target_raw = parts[1] if len(parts) > 1 else str(default_session_path)
        try:
            target = resolve_workspace_path(
                state, workspace_root, target_raw, must_exist=True
            )
            loaded = load_session(target)
            if loaded is None:
                return True, False, None
            model = loaded[0]
            messages[:] = loaded[1]
            state.model = model
            metadata = loaded[2]
            state.temperature = float(metadata.get("temperature", state.temperature))
            state.max_tokens = int(metadata.get("max_tokens", state.max_tokens))
            state.json_mode = bool(metadata.get("json_mode", state.json_mode))
            state.agent_mode = bool(metadata.get("agent_mode", state.agent_mode))
            state.auto_confirm_tools = bool(
                metadata.get("auto_confirm_tools", state.auto_confirm_tools)
            )
            loaded_cwd = str(metadata.get("cwd", state.cwd))
            try:
                resolved_cwd = resolve_workspace_path(
                    state, workspace_root, loaded_cwd, must_exist=True
                )
                if resolved_cwd.is_dir():
                    state.cwd = str(resolved_cwd)
            except Exception:
                pass
            state.last_user_prompt = str(metadata.get("last_user_prompt", ""))
            print(f"Session loaded: {target}")
        except Exception as exc:
            print(f"/load failed: {exc}")
        return True, False, None

    if cmd == "/clear":
        system_message = messages[0]
        messages[:] = [system_message]
        state.undo_stack.clear()
        print("Conversation cleared.")
        return True, False, None

    if cmd == "/undo":
        if not state.undo_stack:
            print("Nothing to undo.")
            return True, False, None
        messages[:] = state.undo_stack.pop()
        print("Undo complete.")
        return True, False, None

    if cmd == "/retry":
        if not state.last_user_prompt:
            print("No previous user prompt to retry.")
            return True, False, None
        print("Retrying last user prompt.")
        return True, False, state.last_user_prompt

    if cmd == "/paste":
        pasted = collect_paste()
        if not pasted:
            print("No pasted content provided.")
            return True, False, None
        return True, False, pasted

    if cmd == "/export":
        target_raw = parts[1] if len(parts) > 1 else "clawbot8-transcript.md"
        try:
            target = resolve_workspace_path(state, workspace_root, target_raw)
            result = export_transcript(target, state)
            print(result)
        except Exception as exc:
            print(f"/export failed: {exc}")
        return True, False, None

    if cmd == "/quit":
        return True, True, None

    return False, False, None


def run_chat_turn(
    client: OpenAI,
    state: SessionState,
    workspace_root: Path,
    max_context_messages: int,
    max_agent_steps: int,
    command_timeout: int,
    allow_dangerous: bool,
) -> str:
    last_content = ""
    for step in range(max_agent_steps):
        kwargs: dict[str, Any] = {
            "model": state.model,
            "messages": state.messages,
            "temperature": state.temperature,
            "max_tokens": state.max_tokens,
        }
        if state.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if state.agent_mode:
            kwargs["tools"] = tool_definitions()
            kwargs["tool_choice"] = "auto"

        response = client.chat.completions.create(**kwargs)
        choice = response.choices[0].message
        content = (choice.content or "").strip()
        tool_calls = list(choice.tool_calls or [])

        if content:
            print(f"Clawbot8: {content}")
        else:
            print("Clawbot8: [no text response]")

        last_content = content

        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": content,
        }
        if tool_calls:
            assistant_message["tool_calls"] = serialize_tool_calls(tool_calls)
        state.messages.append(assistant_message)
        trim_context(state.messages, max_context_messages)

        pending_tool_calls: list[dict[str, Any]] = []
        if tool_calls:
            for call in tool_calls:
                raw_args = call.function.arguments or "{}"
                try:
                    parsed = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed = {}
                pending_tool_calls.append(
                    {
                        "id": call.id or f"tool_{step}_{call.function.name}",
                        "name": call.function.name,
                        "arguments": parsed,
                    }
                )
        elif state.agent_mode and content:
            for idx, call in enumerate(parse_text_tool_calls(content)):
                pending_tool_calls.append(
                    {
                        "id": f"text_tool_{step}_{idx}",
                        "name": call["name"],
                        "arguments": call["arguments"],
                    }
                )

        if not pending_tool_calls:
            break

        for call in pending_tool_calls:
            print(f"🔧 Tool call: {call['name']}({json.dumps(call['arguments'])})")
            result = execute_tool_call(
                call["name"],
                call["arguments"],
                state,
                workspace_root,
                command_timeout,
                allow_dangerous=allow_dangerous,
            )
            print(f"📤 Tool result:\n{result}\n")
            state.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": result,
                }
            )
            trim_context(state.messages, max_context_messages)
    return last_content


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clawbot8 upgraded harness")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument(
        "--prompt",
        choices=sorted(SYSTEM_PROMPTS.keys()),
        default="default",
    )
    parser.add_argument("--workspace", default=str(Path.cwd()))
    parser.add_argument("--session-file", default=".clawbot8-session.json")
    parser.add_argument("--history-file", default=".clawbot8-history")
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT_MESSAGES)
    parser.add_argument("--max-agent-steps", type=int, default=DEFAULT_MAX_AGENT_STEPS)
    parser.add_argument("--command-timeout", type=int, default=DEFAULT_COMMAND_TIMEOUT)
    parser.add_argument("--json-mode", action="store_true")
    parser.add_argument("--auto-confirm", action="store_true")
    parser.add_argument("--allow-dangerous", action="store_true")
    parser.add_argument("--agent", dest="agent_mode", action="store_true", default=True)
    parser.add_argument("--no-agent", dest="agent_mode", action="store_false")
    parser.add_argument("--load-session", action="store_true")
    return parser.parse_args()


def chat_loop(args: argparse.Namespace) -> int:
    api_key = load_api_key()
    if not api_key:
        print("Error: OPENROUTER_API_KEY is not set.")
        print("Set it with:")
        print("  export OPENROUTER_API_KEY='sk-or-v1-...'")
        return 1

    workspace_root = Path(args.workspace).expanduser().resolve()
    if not workspace_root.exists() or not workspace_root.is_dir():
        print(f"Invalid workspace directory: {workspace_root}")
        return 1

    history_file = workspace_root / args.history_file
    session_path = workspace_root / args.session_file
    init_readline(history_file)

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        default_headers={"HTTP-Referer": SITE_URL, "X-Title": SITE_NAME},
    )

    state = SessionState(
        model=args.model,
        messages=[{"role": "system", "content": SYSTEM_PROMPTS[args.prompt]}],
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        json_mode=args.json_mode,
        agent_mode=args.agent_mode,
        auto_confirm_tools=args.auto_confirm,
        cwd=str(workspace_root),
    )

    if args.load_session and session_path.exists():
        loaded = load_session(session_path)
        if loaded:
            state.model = loaded[0]
            state.messages[:] = loaded[1]
            meta = loaded[2]
            state.temperature = float(meta.get("temperature", state.temperature))
            state.max_tokens = int(meta.get("max_tokens", state.max_tokens))
            state.json_mode = bool(meta.get("json_mode", state.json_mode))
            state.agent_mode = bool(meta.get("agent_mode", state.agent_mode))
            state.auto_confirm_tools = bool(
                meta.get("auto_confirm_tools", state.auto_confirm_tools)
            )
            state.last_user_prompt = str(meta.get("last_user_prompt", ""))

    print("=" * 72)
    print("Clawbot8 upgraded harness")
    print(f"Model: {state.model}")
    print(f"Workspace sandbox: {workspace_root}")
    print("Type /help for commands.")
    print("=" * 72)

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except EOFError:
                print()
                break
            if not user_input:
                continue

            if user_input.startswith("/"):
                handled, should_quit, prompt_override = handle_slash_command(
                    user_input,
                    state,
                    workspace_root,
                    session_path,
                )
                if should_quit:
                    break
                if handled and prompt_override is None:
                    continue
                if handled and prompt_override is not None:
                    user_input = prompt_override

            if len(state.undo_stack) > 50:
                state.undo_stack = state.undo_stack[-50:]
            state.undo_stack.append(copy.deepcopy(state.messages))

            state.last_user_prompt = user_input
            state.messages.append({"role": "user", "content": user_input})
            trim_context(state.messages, args.max_context)

            if user_input.startswith("/exec "):
                command = user_input[len("/exec ") :].strip()
                stdout, stderr, _ = run_system_command(
                    command,
                    cwd=state.cwd,
                    timeout=args.command_timeout,
                    allow_dangerous=args.allow_dangerous,
                )
                output = format_command_output(stdout, stderr)
                print(output)
                state.messages.append(
                    {
                        "role": "assistant",
                        "content": f"Command output:\n{output}",
                    }
                )
                continue

            if user_input.startswith("/run "):
                command = user_input[len("/run ") :].strip()
                stdout, stderr, _ = run_system_command(
                    command,
                    cwd=state.cwd,
                    timeout=args.command_timeout,
                    allow_dangerous=args.allow_dangerous,
                )
                output = format_command_output(stdout, stderr)
                print(output)
                state.messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"I ran command `{command}`.\n"
                            f"Output:\n```\n{output}\n```\n"
                            "Analyze what happened and suggest next steps."
                        ),
                    }
                )
                trim_context(state.messages, args.max_context)

            run_chat_turn(
                client=client,
                state=state,
                workspace_root=workspace_root,
                max_context_messages=args.max_context,
                max_agent_steps=args.max_agent_steps,
                command_timeout=args.command_timeout,
                allow_dangerous=args.allow_dangerous,
            )
    except KeyboardInterrupt:
        print("\nExiting.")
    finally:
        try:
            save_readline_history(history_file)
        except Exception:
            pass

    try:
        save_session(session_path, state)
        print(f"Session auto-saved: {session_path}")
    except Exception as exc:
        print(f"Session auto-save failed: {exc}")
    return 0


def main() -> int:
    args = parse_args()
    return chat_loop(args)


if __name__ == "__main__":
    sys.exit(main())
