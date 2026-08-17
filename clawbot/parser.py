from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from clawbot.config import SessionState
from clawbot.tools import TOOL_DEFINITIONS

TEXT_TOOL_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "run_shell",
        "command",
        re.compile(
            r"<tool_call>\s*shell\s*<arg_key>command</arg_key>\s*<arg_value>(.*?)</arg_value>\s*</tool_call>",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "run_shell",
        "command",
        re.compile(
            r"<tool_call>\s*run_shell\s*<arg_key>command</arg_key>\s*<arg_value>(.*?)</arg_value>\s*</tool_call>",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "read_file",
        "path",
        re.compile(
            r"<tool_call>\s*read_file\s*<arg_key>path</arg_key>\s*<arg_value>(.*?)</arg_value>\s*</tool_call>",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "run_shell",
        "command",
        re.compile(
            r"<run_shell>\s*(.*?)\s*</run_shell>",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "read_file",
        "path",
        re.compile(
            r"<read_file>\s*(.*?)\s*</read_file>",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
]

RUN_PREFIX_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:RUN|EXECUTE):\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)

SHELL_CODE_BLOCK_PATTERN = re.compile(
    r"```(?:bash|sh|shell|zsh|console)\s*\n(.*?)```",
    re.IGNORECASE | re.DOTALL,
)

JSON_TOOL_NAME_PATTERN = re.compile(
    r'"name"\s*:\s*"(run_shell|read_file|write_file|edit_file|apply_patch|list_dir|search_files|run_tests|web_search|web_get_contents)"',
    re.IGNORECASE,
)

FILE_READ_PATTERNS = [
    re.compile(r"read (?:the )?file\s+([^\s]+)", re.IGNORECASE),
    re.compile(r"show (?:me )?(?:the )?file\s+([^\s]+)", re.IGNORECASE),
    re.compile(r"cat\s+([^\s]+)", re.IGNORECASE),
    re.compile(r"open\s+([^\s]+)", re.IGNORECASE),
    re.compile(r"read\s+([~./][^\s]+)", re.IGNORECASE),
    re.compile(r"read\s+(\S+\.\S+)", re.IGNORECASE),
]


@dataclass
class PendingToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


def iter_json_objects(text: str):
    index = 0
    while index < len(text):
        start = text.find("{", index)
        if start < 0:
            break
        depth = 0
        for pos in range(start, len(text)):
            char = text[pos]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    yield text[start : pos + 1]
                    index = pos + 1
                    break
        else:
            break


def _append_call(
    calls: list[PendingToolCall],
    seen: set[tuple[str, str]],
    name: str,
    arguments: dict[str, Any],
) -> None:
    key = (name, json.dumps(arguments, sort_keys=True))
    if key in seen:
        return
    seen.add(key)
    calls.append(PendingToolCall(id="", name=name, arguments=arguments))


def parse_json_tool_call(blob: str) -> PendingToolCall | None:
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        return None
    name = data.get("name") or data.get("tool")
    if not isinstance(name, str):
        return None
    args = data.get("arguments") or data.get("parameters") or data.get("args") or {}
    if not isinstance(args, dict):
        return None
    if name == "run_shell" and "command" in args:
        return PendingToolCall(id="", name=name, arguments={"command": str(args["command"])})
    if name == "read_file" and "path" in args:
        payload: dict[str, Any] = {"path": str(args["path"])}
        if args.get("offset"):
            payload["offset"] = int(args["offset"])
        if args.get("limit"):
            payload["limit"] = int(args["limit"])
        return PendingToolCall(id="", name=name, arguments=payload)
    if name == "write_file" and "path" in args and "content" in args:
        payload = {"path": str(args["path"]), "content": str(args["content"])}
        if args.get("append"):
            payload["append"] = bool(args["append"])
        return PendingToolCall(id="", name=name, arguments=payload)
    if name == "edit_file" and {"path", "old_string", "new_string"} <= args.keys():
        payload = {
            "path": str(args["path"]),
            "old_string": str(args["old_string"]),
            "new_string": str(args["new_string"]),
        }
        if args.get("replace_all"):
            payload["replace_all"] = bool(args["replace_all"])
        return PendingToolCall(id="", name=name, arguments=payload)
    if name == "apply_patch" and "patch" in args:
        return PendingToolCall(id="", name=name, arguments={"patch": str(args["patch"])})
    if name == "list_dir":
        payload = {}
        if args.get("path"):
            payload["path"] = str(args["path"])
        return PendingToolCall(id="", name=name, arguments=payload)
    if name == "search_files" and "pattern" in args:
        payload: dict[str, Any] = {"pattern": str(args["pattern"])}
        if args.get("path"):
            payload["path"] = str(args["path"])
        if args.get("glob"):
            payload["glob"] = str(args["glob"])
        return PendingToolCall(id="", name=name, arguments=payload)
    if name == "run_tests":
        payload = {}
        if args.get("command"):
            payload["command"] = str(args["command"])
        return PendingToolCall(id="", name=name, arguments=payload)
    if name == "web_search" and "query" in args:
        return PendingToolCall(id="", name=name, arguments={"query": str(args["query"])})
    if name == "web_get_contents" and "url" in args:
        payload = {"url": str(args["url"])}
        if args.get("limit"):
            payload["limit"] = int(args["limit"])
        return PendingToolCall(id="", name=name, arguments=payload)
    return None


def parse_text_tool_calls(text: str) -> list[PendingToolCall]:
    """Extract deduplicated tool calls from assistant text output."""
    calls: list[PendingToolCall] = []
    seen: set[tuple[str, str]] = set()

    for tool_name, arg_key, pattern in TEXT_TOOL_PATTERNS:
        for match in pattern.finditer(text):
            value = match.group(1).strip()
            if not value:
                continue
            _append_call(calls, seen, tool_name, {arg_key: value})

    # RUN:/EXECUTE: prefixes
    for match in RUN_PREFIX_PATTERN.finditer(text):
        command = match.group(1).strip()
        if command:
            _append_call(calls, seen, "run_shell", {"command": command})

    # Fenced shell code blocks
    for match in SHELL_CODE_BLOCK_PATTERN.finditer(text):
        command = match.group(1).strip()
        if command:
            _append_call(calls, seen, "run_shell", {"command": command})

    # JSON tool-call blobs
    for blob in iter_json_objects(text):
        if not JSON_TOOL_NAME_PATTERN.search(blob):
            continue
        parsed = parse_json_tool_call(blob)
        if parsed:
            _append_call(calls, seen, parsed.name, parsed.arguments)

    return calls


def looks_like_path(token: str) -> bool:
    if token.startswith(("~", ".", "/")):
        return True
    return "." in token and not token.endswith(".")


def detect_file_read_request(text: str) -> str | None:
    from clawbot.tools import expand_path

    if text.startswith("/"):
        return None
    for pattern in FILE_READ_PATTERNS:
        match = pattern.search(text)
        if match:
            candidate = match.group(1)
            if looks_like_path(candidate):
                return str(expand_path(candidate))
    return None
