from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from clawbot.config import (
    CONTEXT_SUMMARY_THRESHOLD,
    MAX_CONTEXT_MESSAGES,
    SYSTEM_PROMPTS,
    SessionState,
)


def load_project_context(workspace: Path | None, cwd: Path) -> str:
    for base in (workspace, cwd):
        if base is None:
            continue
        for name in ("PROJECT.md", "CLAUDE.md", "AGENTS.md"):
            path = base / name
            if path.is_file():
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                    if len(text) > 8000:
                        text = text[:8000] + "\n...[truncated]"
                    return f"\n\n## Project context ({name})\n{text}"
                except OSError:
                    pass
    return ""


def build_system_message(state: SessionState, *, inject_project: bool = True) -> str:
    base = SYSTEM_PROMPTS[state.current_system]
    parts = [f"cwd={state.cwd}"]
    if state.workspace:
        parts.append(f"workspace={state.workspace}")
    if state.pinned_goal:
        parts.append(f"user_goal={state.pinned_goal}")
    message = f"{base}\n\nCurrent environment: {', '.join(parts)}."
    if state.system_extra:
        message += f"\n\nAdditional system instruction:\n{state.system_extra}"
    if inject_project:
        message += load_project_context(state.workspace, state.cwd)
    return message


def sync_system_message(messages: list[dict[str, Any]], state: SessionState) -> None:
    if messages and messages[0].get("role") == "system":
        messages[0]["content"] = build_system_message(state)


def pin_goal_if_needed(messages: list[dict[str, Any]], state: SessionState, user_text: str) -> None:
    if state.pinned_goal:
        return
    if user_text.startswith("/"):
        return
    state.pinned_goal = user_text[:500]
    sync_system_message(messages, state)


def compress_message_content(content: str, max_len: int = 1200) -> str:
    if len(content) <= max_len:
        return content
    return content[:max_len] + f"\n...[compressed, {len(content) - max_len} chars omitted]"


def summarize_block(messages: list[dict[str, Any]], start: int, end: int) -> dict[str, Any]:
    roles: dict[str, int] = {}
    snippets: list[str] = []
    for msg in messages[start:end]:
        role = str(msg.get("role", "?"))
        roles[role] = roles.get(role, 0) + 1
        text = str(msg.get("content", ""))[:200].replace("\n", " ")
        if text:
            snippets.append(f"{role}: {text}")
    summary = (
        f"[Earlier conversation summary: {end - start} messages, roles={roles}. "
        + " | ".join(snippets[:6])
        + "]"
    )
    return {"role": "system", "content": summary}


def trim_context(messages: list[dict[str, Any]]) -> None:
    """Trim in-place: summarize dropped history, keep recent tail."""
    if len(messages) <= MAX_CONTEXT_MESSAGES + 1:
        return

    system = messages[0]
    max_tail = MAX_CONTEXT_MESSAGES - 1
    tail = messages[-max_tail:]
    middle = messages[1:-max_tail] if len(messages) > max_tail + 1 else []

    if middle:
        if len(middle) > CONTEXT_SUMMARY_THRESHOLD:
            keep_middle = middle[-8:]
            to_summarize = middle[:-8]
            summary = summarize_block(messages, 1, 1 + len(to_summarize))
            messages[:] = [system, summary, *keep_middle, *tail]
        else:
            summary = summarize_block(messages, 1, 1 + len(middle))
            messages[:] = [system, summary, *tail]
    else:
        messages[:] = [system, *tail]

    for index, msg in enumerate(messages):
        if index == 0:
            continue
        if msg.get("role") == "tool":
            msg["content"] = compress_message_content(str(msg.get("content", "")), 2000)
        elif len(str(msg.get("content", ""))) > 4000:
            msg["content"] = compress_message_content(str(msg["content"]), 4000)


def status_line(state: SessionState, model: str, step: int) -> str:
    trust = "reads:auto"
    if state.auto_confirm_writes:
        trust += ",writes:auto"
    else:
        trust += ",writes:ask"
    return (
        f"[{model} | agent {'ON' if state.agent_mode else 'OFF'} | "
        f"step {step}/{state.agent_max_steps} | {trust} | tokens {state.total_tokens}]"
    )
