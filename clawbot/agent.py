from __future__ import annotations

import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from openai import OpenAI

from clawbot.config import (
    FALLBACK_MODEL,
    RETRY_ATTEMPTS,
    SessionState,
    SITE_NAME,
    WRITE_TOOLS,
)
from clawbot.context import status_line, sync_system_message, trim_context
from clawbot.parser import PendingToolCall, parse_text_tool_calls
from clawbot.tools import (
    TOOL_DEFINITIONS,
    apply_unified_patch,
    edit_file_content,
    format_command_output,
    is_dangerous_command,
    list_directory,
    read_file_content,
    run_system_command,
    run_tests,
    search_files,
    tool_needs_write_confirm,
    web_get_contents,
    web_search,
    write_file_content,
)
from clawbot.ui import (
    TurnStats,
    confirm,
    confirm_auto,
    print_assistant_label,
    print_diff_preview,
    print_error,
    print_status_line,
    print_stream_chunk,
    print_tool_header,
    print_tool_result,
    print_turn_stats,
    print_warning,
    render_assistant_message,
    rich_enabled,
    spinner,
)


def confirm_tool(name: str, prompt: str, state: SessionState, *, force: bool = False) -> bool:
    if force:
        return confirm(prompt)
    if tool_needs_write_confirm(name, state):
        return confirm(prompt)
    confirm_auto(prompt)
    return True


def confirm_shell(command: str, state: SessionState) -> bool:
    if is_dangerous_command(command):
        print_warning(f"Potentially destructive command detected:\n  {command}")
        return confirm("Run anyway?")
    return confirm_tool("run_shell", f"Execute `{command}`?", state)


def execute_tool(name: str, arguments: dict[str, Any], state: SessionState) -> str:
    if name == "run_shell":
        command = str(arguments.get("command", "")).strip()
        if not command:
            return "Error: empty command"
        if not confirm_shell(command, state):
            return "Tool execution skipped; continue with available context."
        with spinner(f"Running `{command[:60]}`"):
            stdout, stderr, ok = run_system_command(command, state)
        return format_command_output(stdout, stderr, "" if ok else "[command failed]")

    if name == "read_file":
        path = str(arguments.get("path", "")).strip()
        if not path:
            return "Error: empty path"
        if not confirm_tool(name, f"Read file `{path}`?", state):
            return "Tool execution skipped; continue with available context."
        return read_file_content(
            path,
            state,
            offset=int(arguments.get("offset") or 0),
            limit=int(arguments.get("limit") or 0),
        )

    if name == "write_file":
        path = str(arguments.get("path", "")).strip()
        content = str(arguments.get("content", ""))
        append = bool(arguments.get("append"))
        if not path:
            return "Error: empty path"
        verb = "Append to" if append else "Write"
        preview = content[:120].replace("\n", "\\n")
        if len(content) > 120:
            preview += "..."
        if not confirm_tool(name, f"{verb} `{path}` ({len(content)} bytes)? Preview: {preview}", state):
            return "Tool execution skipped; continue with available context."
        return write_file_content(path, content, state, append=append)

    if name == "edit_file":
        path = str(arguments.get("path", "")).strip()
        old_string = str(arguments.get("old_string", ""))
        new_string = str(arguments.get("new_string", ""))
        replace_all = bool(arguments.get("replace_all"))
        if not path:
            return "Error: empty path"
        preview_result, diff = edit_file_content(
            path, old_string, new_string, state, replace_all=replace_all, apply=False
        )
        if preview_result.startswith("Error"):
            return preview_result
        if diff and diff != "(no changes)":
            print_diff_preview(diff, title=f"edit {path}")
        if tool_needs_write_confirm(name, state):
            if not confirm(f"Apply edit to `{path}`?"):
                return "Edit cancelled by user."
        result, _ = edit_file_content(
            path, old_string, new_string, state, replace_all=replace_all, apply=True
        )
        return result

    if name == "apply_patch":
        patch = str(arguments.get("patch", ""))
        if tool_needs_write_confirm(name, state):
            print_diff_preview(patch[:2000], title="patch preview")
            if not confirm("Apply patch?"):
                return "Patch cancelled by user."
        with spinner("Applying patch"):
            result, detail = apply_unified_patch(patch, state)
        if detail:
            return f"{result}\n{detail}"
        return result

    if name == "list_dir":
        path = str(arguments.get("path", "")).strip()
        target = path or str(state.cwd)
        if not confirm_tool(name, f"List directory `{target}`?", state):
            return "Tool execution skipped; continue with available context."
        return list_directory(path, state)

    if name == "search_files":
        pattern = str(arguments.get("pattern", "")).strip()
        if not pattern:
            return "Error: empty pattern"
        path = str(arguments.get("path", "")).strip()
        glob_pattern = str(arguments.get("glob") or "*").strip() or "*"
        target = path or str(state.cwd)
        if not confirm_tool(name, f"Search `{pattern}` under `{target}`?", state):
            return "Tool execution skipped; continue with available context."
        return search_files(pattern, state, path=path, glob_pattern=glob_pattern)

    if name == "run_tests":
        command = str(arguments.get("command", "")).strip()
        label = command or "(auto-detect)"
        if not confirm_tool(name, f"Run tests `{label}`?", state):
            return "Tool execution skipped; continue with available context."
        with spinner(f"Running tests {label}"):
            return run_tests(command, state)

    if name == "web_search":
        query = str(arguments.get("query", "")).strip()
        count = int(arguments.get("count") or 5)
        if not query:
            return "Error: empty query"
        if not confirm_tool(name, f"Web search `{query[:60]}`?", state):
            return "Tool execution skipped; continue with available context."
        with spinner(f"Searching web for `{query[:60]}`"):
            return web_search(query, count=count)

    if name == "web_get_contents":
        url = str(arguments.get("url", "")).strip()
        limit = int(arguments.get("limit") or 8192)
        if not url:
            return "Error: empty URL"
        if not confirm_tool(name, f"Fetch URL `{url[:60]}`?", state):
            return "Tool execution skipped; continue with available context."
        with spinner(f"Fetching `{url[:60]}`"):
            return web_get_contents(url, limit=limit)

    return f"Error: unknown tool `{name}`"


def can_run_parallel(calls: list[PendingToolCall], state: SessionState) -> bool:
    if len(calls) < 2:
        return False
    if not all(call.name in ("read_file", "list_dir", "search_files", "web_search", "web_get_contents") for call in calls):
        return False
    return state.auto_confirm_reads


def execute_tools_batch(calls: list[PendingToolCall], state: SessionState) -> list[tuple[PendingToolCall, str]]:
    results: list[tuple[PendingToolCall, str]] = []

    if can_run_parallel(calls, state):
        print_warning(f"Running {len(calls)} read-only tools in parallel")
        for call in calls:
            print_tool_header(call.name, json.dumps(call.arguments))
        with ThreadPoolExecutor(max_workers=min(4, len(calls))) as pool:
            futures = {
                pool.submit(execute_tool, call.name, call.arguments, state): call
                for call in calls
            }
            for future in as_completed(futures):
                call = futures[future]
                try:
                    results.append((call, future.result()))
                except Exception as exc:
                    results.append((call, f"Error: {exc}"))
        order = {call.id: index for index, call in enumerate(calls)}
        results.sort(key=lambda item: order.get(item[0].id, 0))
        return results

    for call in calls:
        print_tool_header(call.name, json.dumps(call.arguments))
        with spinner(f"{call.name}"):
            result = execute_tool(call.name, call.arguments, state)
        print_tool_result(result)
        results.append((call, result))
    return results


class StopRequested(Exception):
    """Raised when the user interrupts the current agent turn."""


def stream_chat_completion(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    state: SessionState,
    *,
    tools: list[dict[str, Any]] | None = None,
    label: str = SITE_NAME,
    stop_event: threading.Event | None = None,
) -> tuple[str, list[Any], str, TurnStats]:
    active_model = model
    stats = TurnStats()
    tokens_before = state.total_tokens

    for attempt in range(RETRY_ATTEMPTS):
        try:
            kwargs: dict[str, Any] = {
                "model": active_model,
                "messages": messages,
                "stream": True,
                "max_tokens": state.max_output_tokens,
                "temperature": state.temperature,
            }
            try:
                kwargs["stream_options"] = {"include_usage": True}
            except Exception:
                pass
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            if state.use_json and not tools:
                kwargs["response_format"] = {"type": "json_object"}

            print_assistant_label(label)
            response = client.chat.completions.create(**kwargs)

            full_response = ""
            tool_calls: list[Any] = []

            for chunk in response:
                if stop_event and stop_event.is_set():
                    raise StopRequested
                if chunk.usage:
                    stats.prompt_tokens = chunk.usage.prompt_tokens or stats.prompt_tokens
                    stats.completion_tokens = chunk.usage.completion_tokens or stats.completion_tokens
                    delta_tokens = chunk.usage.total_tokens or 0
                    state.total_tokens += delta_tokens
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    if not rich_enabled():
                        print_stream_chunk(delta.content)
                    full_response += delta.content
                if delta.tool_calls:
                    for tool_delta in delta.tool_calls:
                        while len(tool_calls) <= tool_delta.index:
                            tool_calls.append(
                                {
                                    "id": "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                }
                            )
                        entry = tool_calls[tool_delta.index]
                        if tool_delta.id:
                            entry["id"] = tool_delta.id
                        if tool_delta.function:
                            if tool_delta.function.name:
                                entry["function"]["name"] += tool_delta.function.name
                            if tool_delta.function.arguments:
                                entry["function"]["arguments"] += tool_delta.function.arguments

            if rich_enabled() and full_response.strip():
                render_assistant_message(full_response)
            elif full_response:
                print()
            else:
                print()

            stats.tokens_delta = state.total_tokens - tokens_before
            state.last_turn_tokens = stats.tokens_delta
            return full_response, tool_calls, active_model, stats

        except StopRequested:
            stats.tokens_delta = state.total_tokens - tokens_before
            state.last_turn_tokens = stats.tokens_delta
            print_warning("Turn interrupted by user.")
            raise
        except Exception as exc:
            error_text = str(exc)
            if ("404" in error_text or "unavailable" in error_text.lower()) and active_model != FALLBACK_MODEL:
                print_warning(f"Model `{active_model}` unavailable; retrying with {FALLBACK_MODEL}")
                active_model = FALLBACK_MODEL
                continue
            if attempt == RETRY_ATTEMPTS - 1:
                print_error(str(exc))
                stats.tokens_delta = state.total_tokens - tokens_before
                return "", [], active_model, stats
            time.sleep((2**attempt) + random.uniform(0, 1))

    stats.tokens_delta = state.total_tokens - tokens_before
    return "", [], active_model, stats


def append_assistant_message(
    messages: list[dict[str, Any]],
    content: str,
    tool_calls: list[Any] | None = None,
) -> None:
    message: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if tool_calls:
        message["tool_calls"] = tool_calls
    messages.append(message)


def pending_from_native_calls(native_tool_calls: list[Any], step: int) -> list[PendingToolCall]:
    pending: list[PendingToolCall] = []
    seen: set[tuple[str, str]] = set()
    for call in native_tool_calls:
        name = call.get("function", {}).get("name", "")
        try:
            args = json.loads(call["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        key = (name, json.dumps(args, sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        pending.append(
            PendingToolCall(
                id=call.get("id") or f"call_{step}_{name}",
                name=name,
                arguments=args,
            )
        )
    return pending


def run_agent_turn(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    state: SessionState,
    *,
    label: str = SITE_NAME,
    stop_event: threading.Event | None = None,
) -> tuple[str, str]:
    final_response = ""
    active_model = model
    turn_stats = TurnStats()

    try:
        for step in range(state.agent_max_steps):
            state.agent_step = step + 1
            print_status_line(status_line(state, active_model, step + 1))
            sync_system_message(messages, state)
            step_label = label if step == 0 else f"{label} (step {step + 1})"
            try:
                content, native_tool_calls, active_model, step_stats = stream_chat_completion(
                    client,
                    active_model,
                    messages,
                    state,
                    tools=TOOL_DEFINITIONS,
                    label=step_label,
                    stop_event=stop_event,
                )
            except StopRequested:
                print_warning("Turn interrupted by user.")
                break
            turn_stats.tokens_delta += step_stats.tokens_delta
            turn_stats.prompt_tokens += step_stats.prompt_tokens
            turn_stats.completion_tokens += step_stats.completion_tokens
            final_response = content

            if stop_event and stop_event.is_set():
                print_warning("Stopping turn.")
                break

            if native_tool_calls:
                append_assistant_message(messages, content, native_tool_calls)
                pending_calls = pending_from_native_calls(native_tool_calls, step)
            else:
                append_assistant_message(messages, content)
                pending_calls = [
                    PendingToolCall(
                        id=f"text_call_{step}_{index}",
                        name=call.name,
                        arguments=call.arguments,
                    )
                    for index, call in enumerate(parse_text_tool_calls(content))
                ]

            if not pending_calls:
                break

            if not state.agent_mode and not native_tool_calls:
                print_warning("Detected tool intent in text, but agent loop is off. Use /agent on.")
                break

            if can_run_parallel(pending_calls, state):
                for call, result in execute_tools_batch(pending_calls, state):
                    print_tool_result(result)
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
            else:
                for call, result in execute_tools_batch(pending_calls, state):
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

            trim_context(messages)
            if step == state.agent_max_steps - 1:
                print_warning(f"Reached max steps ({state.agent_max_steps}).")
    finally:
        print_turn_stats(turn_stats, state)
        state.agent_step = 0
    return final_response, active_model


def get_ai_fix(model: str, client: OpenAI, command: str, output: str) -> str:
    temp_messages = [
        {"role": "system", "content": "You are an expert sysadmin. Respond only with valid JSON."},
        {
            "role": "user",
            "content": (
                f"The command `{command}` produced:\n```\n{output}\n```\n"
                'Respond with {"command": "..."} or {"status": "no_fix"}. JSON only.'
            ),
        },
    ]
    try:
        with spinner("Asking AI for a fix"):
            response = client.chat.completions.create(
                model=model,
                messages=temp_messages,
                max_tokens=512,
                temperature=0.1,
            )
        return (response.choices[0].message.content or "").strip()
    except Exception as exc:
        return json.dumps({"error": str(exc)})


def parse_fix_json(reply: str) -> str | None:
    try:
        data = json.loads(reply)
        if "command" in data:
            return str(data["command"])
        if data.get("status") == "no_fix":
            return None
        return None
    except json.JSONDecodeError:
        cleaned = re.sub(r"```\w*\n?", "", reply).strip()
        if cleaned and len(cleaned) < 500:
            return cleaned
        return None
