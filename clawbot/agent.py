from __future__ import annotations

import json
import random
import re
import time
from typing import Any

from openai import OpenAI

from clawbot.config import (
    FALLBACK_MODEL,
    FIX_MODEL,
    RETRY_ATTEMPTS,
    SITE_NAME,
    SessionState,
)
from clawbot.context import status_line, sync_system_message, trim_context
from clawbot.parser import PendingToolCall, parse_text_tool_calls
from clawbot.tools import (
    TOOL_DEFINITIONS,
    READ_TOOLS,
    WRITE_TOOLS,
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
    write_file_content,
)


def confirm_tool(name: str, prompt: str, state: SessionState, *, force: bool = False) -> bool:
    if force:
        return input(f"{prompt} (y/N): ").strip().lower() == "y"
    if name in READ_TOOLS and state.auto_confirm_reads:
        print(f"{prompt} [auto-confirmed]")
        return True
    if name in WRITE_TOOLS and state.auto_confirm_writes:
        print(f"{prompt} [auto-confirmed]")
        return True
    if name in READ_TOOLS:
        print(f"{prompt} [auto-confirmed]")
        return True
    return input(f"{prompt} (y/N): ").strip().lower() == "y"


def confirm_shell(command: str, state: SessionState) -> bool:
    if is_dangerous_command(command):
        print(f"\n⚠️  Potentially destructive command detected:\n  {command}")
        return input("Run anyway? (y/N): ").strip().lower() == "y"
    return confirm_tool("run_shell", f"Execute `{command}`?", state)


def execute_tool(name: str, arguments: dict[str, Any], state: SessionState) -> str:
    if name == "run_shell":
        command = str(arguments.get("command", "")).strip()
        if not command:
            return "Error: empty command"
        if not confirm_shell(command, state):
            return "Tool execution skipped; continue with available context."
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
        if diff.startswith("Error") or preview_result.startswith("Error"):
            return preview_result
        if diff:
            print(f"\n--- diff preview ---\n{diff}\n--- end diff ---")
        if tool_needs_write_confirm(name, state):
            if not input(f"Apply edit to `{path}`? (y/N): ").strip().lower() == "y":
                return "Edit cancelled by user."
        result, _ = edit_file_content(
            path, old_string, new_string, state, replace_all=replace_all, apply=True
        )
        return result

    if name == "apply_patch":
        patch = str(arguments.get("patch", ""))
        if tool_needs_write_confirm(name, state):
            preview = patch[:800] + ("..." if len(patch) > 800 else "")
            print(f"\n--- patch preview ---\n{preview}\n--- end patch ---")
            if not input("Apply patch? (y/N): ").strip().lower() == "y":
                return "Patch cancelled by user."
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
        return run_tests(command, state)

    return f"Error: unknown tool `{name}`"


def stream_chat_completion(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    state: SessionState,
    *,
    tools: list[dict[str, Any]] | None = None,
    label: str = SITE_NAME,
) -> tuple[str, list[Any], str]:
    active_model = model
    print(f"{label}: ", end="", flush=True)
    for attempt in range(RETRY_ATTEMPTS):
        try:
            kwargs: dict[str, Any] = {
                "model": active_model,
                "messages": messages,
                "stream": True,
                "max_tokens": state.max_output_tokens,
                "temperature": state.temperature,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            if state.use_json and not tools:
                kwargs["response_format"] = {"type": "json_object"}

            response = client.chat.completions.create(**kwargs)
            full_response = ""
            tool_calls: list[Any] = []
            for chunk in response:
                if chunk.usage:
                    state.total_tokens += chunk.usage.total_tokens or 0
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    print(delta.content, end="", flush=True)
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
            print()
            return full_response, tool_calls, active_model
        except Exception as exc:
            error_text = str(exc)
            if ("404" in error_text or "unavailable" in error_text.lower()) and active_model != FALLBACK_MODEL:
                print(f"\n[warn] Model `{active_model}` unavailable; retrying with {FALLBACK_MODEL}")
                active_model = FALLBACK_MODEL
                continue
            if attempt == RETRY_ATTEMPTS - 1:
                print(f"\n[Error] {exc}")
                return "", [], active_model
            time.sleep((2**attempt) + random.uniform(0, 1))
    return "", [], active_model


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
    for call in native_tool_calls:
        try:
            args = json.loads(call["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            args = {}
        pending.append(
            PendingToolCall(
                id=call.get("id") or f"call_{step}_{call['function']['name']}",
                name=call["function"]["name"],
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
) -> tuple[str, str]:
    final_response = ""
    active_model = model

    for step in range(state.agent_max_steps):
        state.agent_step = step + 1
        print(status_line(state, active_model, step + 1))
        sync_system_message(messages, state)
        step_label = label if step == 0 else f"{label} (step {step + 1})"
        content, native_tool_calls, active_model = stream_chat_completion(
            client,
            active_model,
            messages,
            state,
            tools=TOOL_DEFINITIONS,
            label=step_label,
        )
        final_response = content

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
            print("\n[agent] Detected tool intent in text, but agent loop is off. Use /agent on.")
            break

        for call in pending_calls:
            print(f"\n🔧 Tool: {call.name}({json.dumps(call.arguments)})")
            result = execute_tool(call.name, call.arguments, state)
            print(f"📤 Result:\n{result}\n")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

        trim_context(messages)
        if step == state.agent_max_steps - 1:
            print(f"\n[agent] Reached max steps ({state.agent_max_steps}).")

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
