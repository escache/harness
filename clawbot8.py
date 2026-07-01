#!/usr/bin/env python3
"""
Clawbot8 - Interactive AI harness with tool execution and agent loop.

Supports slash commands, natural-language file reads, native tool calls,
and text-based tool-call parsing for models that emit shell tags in output.
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import time
from pathlib import Path
from typing import Any

try:
    from openai import OpenAI
except ImportError:
    print("Missing dependency: openai")
    print()
    print("On Debian/Ubuntu, use a virtual environment:")
    print("  ./setup.sh")
    print("  ./run.sh")
    print()
    print("Or manually:")
    print("  python3 -m venv .venv")
    print("  .venv/bin/python -m pip install -r requirements.txt")
    print("  .venv/bin/python clawbot8.py")
    raise SystemExit(1)

# ====================== CONFIGURATION ======================


def load_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key

    for env_path in (Path(__file__).resolve().parent / ".env", Path.cwd() / ".env"):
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


OPENROUTER_API_KEY = load_api_key()

SITE_URL = "https://github.com/accessor-io/access0r"
SITE_NAME = "Clawbot8"

MAX_OUTPUT_TOKENS = 8192
TEMPERATURE = 0.7
MAX_CONTEXT_MESSAGES = 30
RETRY_ATTEMPTS = 3
FALLBACK_MODEL = "openrouter/free"
MAX_AGENT_STEPS = 8
COMMAND_TIMEOUT = 30

FREE_MODELS = {
    "1": {"id": "openrouter/free", "name": "OpenRouter Free Router"},
    "2": {"id": "nvidia/nemotron-3-ultra-550b-a55b:free", "name": "Nemotron 3 Ultra"},
    "3": {"id": "cohere/north-mini-code:free", "name": "North Mini Code"},
    "4": {"id": "nvidia/nemotron-3-super-120b-a12b:free", "name": "Nemotron 3 Super"},
    "5": {"id": "google/gemma-4-31b-it:free", "name": "Gemma 4 31B"},
}

FIX_MODEL = "google/gemma-4-31b-it:free"

SYSTEM_PROMPTS = {
    "default": (
        "You are Clawbot8, a precise, professional, and highly capable AI assistant. "
        "You have access to tools: run_shell (execute shell commands) and read_file (read file contents). "
        "Use tools when you need to inspect the environment, read files, or run commands. "
        "Do not pretend to run commands in plain text — call the tools instead."
    ),
    "security": (
        "You are Clawbot8 in Security Mode. Focus on vulnerability analysis. "
        "Use run_shell and read_file tools to inspect the system when needed."
    ),
    "coding": (
        "You are Clawbot8 in Coding Mode. Provide clean, efficient code. "
        "Use run_shell and read_file tools to explore the codebase when needed."
    ),
}

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute.",
                    }
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute or ~-expanded file path.",
                    }
                },
                "required": ["path"],
            },
        },
    },
]

TEXT_TOOL_PATTERNS = [
  # Cursor / Composer style
    re.compile(
        r"<tool_call>\s*shell\s*<arg_key>command</arg_key>\s*<arg_value>(.*?)</arg_value>\s*</tool_call>",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"<tool_call>\s*run_shell\s*<arg_key>command</arg_key>\s*<arg_value>(.*?)</arg_value>\s*</tool_call>",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"<tool_call>\s*read_file\s*<arg_key>path</arg_key>\s*<arg_value>(.*?)</arg_value>\s*</tool_call>",
        re.IGNORECASE | re.DOTALL,
    ),
    # Generic XML-ish variants
    re.compile(
        r"<invoke\s+name=[\"']run_shell[\"']>\s*<parameter\s+name=[\"']command[\"']>(.*?)</parameter>\s*</invoke>",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"<invoke\s+name=[\"']read_file[\"']>\s*<parameter\s+name=[\"']path[\"']>(.*?)</parameter>\s*</invoke>",
        re.IGNORECASE | re.DOTALL,
    ),
]

RUN_PREFIX_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:RUN|EXECUTE):\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)

current_system = "default"
use_json = False
agent_mode = True
auto_confirm_tools = False


def print_help() -> None:
    print(
        """
Available Commands:
  /help            - Show this help
  /model           - Switch AI model
  /temperature X   - Set temperature (0.0-2.0)
  /maxtokens X     - Set max output tokens
  /json            - Toggle JSON output mode
  /prompt X        - Change system prompt (default, security, coding)
  /clear           - Clear conversation history
  /info            - Show current settings
  /agent on|off    - Toggle agent loop (auto-continue after tool use)
  /autoconfirm on|off - Auto-confirm tool execution without prompting
  /exec <cmd>      - Execute a system command (just print output)
  /run <cmd>       - Execute command, then have AI analyze the output
  /autofix <cmd>   - Run command, let AI suggest a fix, then run it

Natural language also works: "read the file ~/path/to/file"
"""
    )


def select_model() -> str:
    print("\nAvailable Free Models:")
    for key, model in FREE_MODELS.items():
        print(f"  {key}. {model['name']}")
    choice = input("\nSelect number (1-5) [default=1]: ").strip() or "1"
    return FREE_MODELS.get(choice, FREE_MODELS["1"])["id"]


def trim_context(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(messages) > MAX_CONTEXT_MESSAGES + 1:
        return [messages[0]] + messages[-MAX_CONTEXT_MESSAGES:]
    return messages


def expand_path(path: str) -> str:
    return str(Path(path).expanduser())


def run_system_command(command: str, timeout: int = COMMAND_TIMEOUT) -> tuple[str, str, bool]:
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return result.stdout, result.stderr, True
    except subprocess.TimeoutExpired:
        return "", f"Command timed out after {timeout} seconds", False
    except Exception as exc:
        return "", str(exc), False


def format_command_output(stdout: str, stderr: str) -> str:
    output = stdout
    if stderr:
        output += "\n[stderr]\n" + stderr
    if not output.strip():
        return "(no output)"
    return output


def confirm_action(prompt: str) -> bool:
    if auto_confirm_tools:
        print(f"{prompt} [auto-confirmed]")
        return True
    return input(f"{prompt} (y/N): ").strip().lower() == "y"


def execute_tool(name: str, arguments: dict[str, Any]) -> str:
    if name == "run_shell":
        command = arguments.get("command", "").strip()
        if not command:
            return "Error: empty command"
        if not confirm_action(f"Execute `{command}`?"):
            return "Tool execution cancelled by user."
        stdout, stderr, _ = run_system_command(command)
        return format_command_output(stdout, stderr)

    if name == "read_file":
        path = expand_path(arguments.get("path", "").strip())
        if not path:
            return "Error: empty path"
        command = f"cat {path!r}"
        if not confirm_action(f"Read file `{path}` via `{command}`?"):
            return "Tool execution cancelled by user."
        stdout, stderr, _ = run_system_command(command)
        return format_command_output(stdout, stderr)

    return f"Error: unknown tool `{name}`"


def parse_text_tool_calls(text: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for pattern in TEXT_TOOL_PATTERNS:
        for match in pattern.finditer(text):
            value = match.group(1).strip()
            if "read_file" in pattern.pattern:
                key = ("read_file", value)
                if key not in seen:
                    seen.add(key)
                    calls.append({"name": "read_file", "arguments": {"path": value}})
            else:
                key = ("run_shell", value)
                if key not in seen:
                    seen.add(key)
                    calls.append({"name": "run_shell", "arguments": {"command": value}})

    if "<tool_call>" in text.lower() or "run_shell" in text.lower():
        for match in RUN_PREFIX_PATTERN.finditer(text):
            command = match.group(1).strip()
            key = ("run_shell", command)
            if key not in seen:
                seen.add(key)
                calls.append({"name": "run_shell", "arguments": {"command": command}})

    return calls


def get_ai_fix(model: str, client: OpenAI, command: str, output: str) -> str:
    fix_prompt = (
        f"The command `{command}` produced the following output:\n"
        f"```\n{output}\n```\n"
        "If a fix is needed, respond with a JSON object with a single key 'command' "
        "containing the exact shell command to fix the issue. "
        'If no fix is needed, respond with {"status": "no_fix"}. '
        "Respond ONLY with valid JSON, nothing else."
    )
    temp_messages = [
        {"role": "system", "content": "You are an expert sysadmin. Respond only with valid JSON."},
        {"role": "user", "content": fix_prompt},
    ]
    try:
        response = client.chat.completions.create(
            model=model,
            messages=temp_messages,
            max_tokens=256,
            temperature=0.1,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        return json.dumps({"error": str(exc)})


def parse_fix_json(reply: str) -> str | None:
    try:
        data = json.loads(reply)
        if "command" in data:
            return data["command"]
        if data.get("status") == "no_fix":
            return None
        return None
    except json.JSONDecodeError:
        cleaned = re.sub(r"```\w*\n?", "", reply).strip()
        if cleaned and len(cleaned) < 500 and not cleaned.startswith("ERROR"):
            return cleaned
        return None


def detect_file_read_request(text: str) -> tuple[str | None, str | None]:
    patterns = [
        r"read (?:the )?file\s+([^\s]+)",
        r"read\s+([^\s]+)",
        r"cat\s+([^\s]+)",
        r"show (?:me )?(?:the )?file\s+([^\s]+)",
        r"open\s+([^\s]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            file_path = expand_path(match.group(1))
            return file_path, f"cat {file_path!r}"
    return None, None


def stream_chat_completion(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    label: str = "Clawbot8",
) -> tuple[str, list[Any]]:
    print(f"{label}: ", end="", flush=True)
    for attempt in range(RETRY_ATTEMPTS):
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "stream": True,
                "max_tokens": MAX_OUTPUT_TOKENS,
                "temperature": TEMPERATURE,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"

            response = client.chat.completions.create(**kwargs)
            full_response = ""
            tool_calls: list[Any] = []
            for chunk in response:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    text = delta.content
                    print(text, end="", flush=True)
                    full_response += text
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
            return full_response, tool_calls
        except Exception as exc:
            if attempt == RETRY_ATTEMPTS - 1:
                print(f"\n[Error] {exc}")
                if "404" in str(exc) or "unavailable" in str(exc).lower():
                    print(f"Switching to fallback model: {FALLBACK_MODEL}")
                    return "", []
            else:
                wait = (2**attempt) + random.uniform(0, 1)
                time.sleep(wait)
    return "", []


def append_assistant_message(
    messages: list[dict[str, Any]],
    content: str,
    tool_calls: list[Any] | None = None,
) -> None:
    message: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if tool_calls:
        message["tool_calls"] = tool_calls
    messages.append(message)


def run_agent_turn(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    *,
    label: str = "Clawbot8",
) -> str:
    final_response = ""
    for step in range(MAX_AGENT_STEPS):
        content, native_tool_calls = stream_chat_completion(
            client,
            model,
            messages,
            tools=TOOL_DEFINITIONS,
            label=label if step == 0 else f"Clawbot8 (step {step + 1})",
        )
        final_response = content

        pending_calls: list[dict[str, Any]] = []
        if native_tool_calls:
            append_assistant_message(messages, content, native_tool_calls)
            for call in native_tool_calls:
                try:
                    args = json.loads(call["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                pending_calls.append(
                    {
                        "id": call.get("id") or f"call_{step}_{call['function']['name']}",
                        "name": call["function"]["name"],
                        "arguments": args,
                    }
                )
        else:
            append_assistant_message(messages, content)
            pending_calls = [
                {
                    "id": f"text_call_{step}_{index}",
                    "name": call["name"],
                    "arguments": call["arguments"],
                }
                for index, call in enumerate(parse_text_tool_calls(content))
            ]

        if not pending_calls:
            break

        if not agent_mode and not native_tool_calls:
            print("\n[agent] Detected tool intent in text, but agent loop is off. Use /agent on.")
            break

        for call in pending_calls:
            print(f"\n🔧 Tool: {call['name']}({json.dumps(call['arguments'])})")
            result = execute_tool(call["name"], call["arguments"])
            print(f"📤 Result:\n{result}\n")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": result,
                }
            )

        messages = trim_context(messages)
        if step == MAX_AGENT_STEPS - 1:
            print(f"\n[agent] Reached max steps ({MAX_AGENT_STEPS}).")
    return final_response


def handle_file_read(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    file_path: str,
    command: str,
) -> None:
    print(f"\n📄 Detected file read request: {file_path}")
    if not confirm_action(f"Execute `{command}`?"):
        print("Cancelled.")
        return

    stdout, stderr, _ = run_system_command(command)
    output = format_command_output(stdout, stderr)
    print(f"\n✅ Content of {file_path}:\n{output}\n")

    analysis_prompt = (
        f"The user asked to read the file `{file_path}`. Here is its content:\n"
        f"```\n{output}\n```\n"
        "Please provide a summary, any notable information, and suggest next steps if relevant."
    )
    messages.append({"role": "user", "content": analysis_prompt})
    messages[:] = trim_context(messages)
    run_agent_turn(client, model, messages, label="Clawbot8 (analysis)")


def chat_loop() -> None:
    global current_system, use_json, TEMPERATURE, MAX_OUTPUT_TOKENS, agent_mode, auto_confirm_tools

    if not OPENROUTER_API_KEY:
        print("Error: set OPENROUTER_API_KEY in your environment.")
        print("  export OPENROUTER_API_KEY='sk-or-v1-...'")
        return

    model = select_model()
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
        default_headers={"HTTP-Referer": SITE_URL, "X-Title": SITE_NAME},
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPTS[current_system]}
    ]

    print("\n" + "=" * 70)
    print("Clawbot8 is ready")
    print("Type /help for available commands")
    print("Agent mode is ON — tool calls in AI output will be executed")
    print("=" * 70 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue

            file_path, command = detect_file_read_request(user_input)
            if file_path and command:
                handle_file_read(client, model, messages, file_path, command)
                continue

            if user_input.startswith("/"):
                cmd = user_input.lower().split()
                if cmd[0] == "/help":
                    print_help()
                elif cmd[0] == "/model":
                    model = select_model()
                    print(f"Model changed to: {model}")
                elif cmd[0] == "/temperature" and len(cmd) > 1:
                    TEMPERATURE = float(cmd[1])
                    print(f"Temperature set to {TEMPERATURE}")
                elif cmd[0] == "/maxtokens" and len(cmd) > 1:
                    MAX_OUTPUT_TOKENS = int(cmd[1])
                    print(f"Max tokens set to {MAX_OUTPUT_TOKENS}")
                elif cmd[0] == "/json":
                    use_json = not use_json
                    print(f"JSON mode: {'ON' if use_json else 'OFF'}")
                elif cmd[0] == "/agent" and len(cmd) > 1:
                    agent_mode = cmd[1] == "on"
                    print(f"Agent mode: {'ON' if agent_mode else 'OFF'}")
                elif cmd[0] == "/autoconfirm" and len(cmd) > 1:
                    auto_confirm_tools = cmd[1] == "on"
                    print(f"Auto-confirm tools: {'ON' if auto_confirm_tools else 'OFF'}")
                elif cmd[0] == "/prompt" and len(cmd) > 1:
                    if cmd[1] in SYSTEM_PROMPTS:
                        current_system = cmd[1]
                        messages[0] = {
                            "role": "system",
                            "content": SYSTEM_PROMPTS[current_system],
                        }
                        print(f"System prompt changed to: {current_system}")
                elif cmd[0] == "/clear":
                    messages = [
                        {"role": "system", "content": SYSTEM_PROMPTS[current_system]}
                    ]
                    print("Conversation cleared.")
                elif cmd[0] == "/info":
                    print(
                        f"Model: {model} | Temp: {TEMPERATURE} | Max Tokens: {MAX_OUTPUT_TOKENS} | "
                        f"JSON: {use_json} | Agent: {agent_mode} | Auto-confirm: {auto_confirm_tools}"
                    )
                elif cmd[0] == "/exec" and len(cmd) > 1:
                    command = " ".join(cmd[1:])
                    print(f"\n⚠️  You are about to execute: {command}")
                    if not confirm_action("Confirm?"):
                        print("Execution cancelled.")
                        continue
                    stdout, stderr, _ = run_system_command(command)
                    output = format_command_output(stdout, stderr)
                    print(f"\n✅ Executed: {command}\nOutput:\n{output}\n")
                    messages.append(
                        {"role": "assistant", "content": f"Command output:\n{output}"}
                    )
                elif cmd[0] == "/run" and len(cmd) > 1:
                    command = " ".join(cmd[1:])
                    print(f"\n⚠️  You are about to execute: {command}")
                    if not confirm_action("Confirm?"):
                        print("Execution cancelled.")
                        continue
                    stdout, stderr, _ = run_system_command(command)
                    output = format_command_output(stdout, stderr)
                    print(f"\n✅ Executed: {command}\nOutput:\n{output}\n")
                    analysis_prompt = (
                        f"I ran the command: `{command}`\nOutput:\n```\n{output}\n```\n"
                        "Please analyze this output, provide a summary, any notable findings, "
                        "and suggest next steps."
                    )
                    messages.append({"role": "user", "content": analysis_prompt})
                    messages[:] = trim_context(messages)
                    run_agent_turn(client, model, messages, label="Clawbot8 (analysis)")
                elif cmd[0] == "/autofix" and len(cmd) > 1:
                    command = " ".join(cmd[1:])
                    print(f"\n⚠️  You are about to execute: {command}")
                    if not confirm_action("Confirm?"):
                        print("Execution cancelled.")
                        continue
                    stdout, stderr, _ = run_system_command(command)
                    output = format_command_output(stdout, stderr)
                    print(f"\n✅ Executed: {command}\nOutput:\n{output}\n")

                    print("🤖 Asking AI for a fix...", flush=True)
                    reply = get_ai_fix(FIX_MODEL, client, command, output)
                    print(f"🤖 AI raw reply: {reply}")

                    fix_cmd = parse_fix_json(reply)
                    if fix_cmd is None:
                        print("✅ No fix needed or no valid command suggested.")
                        messages.append(
                            {
                                "role": "assistant",
                                "content": (
                                    f"Command `{command}` output:\n{output}\nNo fix suggested."
                                ),
                            }
                        )
                        continue

                    print(f"\n⚠️  AI suggests running: {fix_cmd}")
                    if not confirm_action("Execute this fix?"):
                        print("Fix cancelled.")
                        messages.append(
                            {
                                "role": "assistant",
                                "content": (
                                    f"Command `{command}` output:\n{output}\n"
                                    f"Suggested fix `{fix_cmd}` was declined."
                                ),
                            }
                        )
                        continue

                    stdout2, stderr2, _ = run_system_command(fix_cmd)
                    output2 = format_command_output(stdout2, stderr2)
                    print(f"\n✅ Fix executed: {fix_cmd}\nOutput:\n{output2}\n")
                    messages.append(
                        {
                            "role": "assistant",
                            "content": (
                                f"Command `{command}` output:\n{output}\n\n"
                                f"Fix command `{fix_cmd}` output:\n{output2}"
                            ),
                        }
                    )
                else:
                    print("Unknown command. Type /help for available commands.")
                continue

            messages.append({"role": "user", "content": user_input})
            messages[:] = trim_context(messages)
            run_agent_turn(client, model, messages)

        except KeyboardInterrupt:
            print("\n\nGoodbye.")
            break


if __name__ == "__main__":
    chat_loop()
