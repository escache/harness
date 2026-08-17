from __future__ import annotations

import difflib
import json
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

from clawbot.config import (
    COMMAND_TIMEOUT,
    DANGEROUS_COMMAND_PATTERNS,
    MAX_FILE_BYTES,
    MAX_LIST_DIR_ENTRIES,
    MAX_SEARCH_RESULTS,
    MAX_TOOL_OUTPUT_CHARS,
    READ_TOOLS,
    SHELL_METACHAR_PATTERN,
    SessionState,
    WRITE_TOOLS,
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read file contents, optionally a line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer", "description": "1-based start line."},
                    "limit": {"type": "integer", "description": "Max lines to read."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text to a file (creates parent dirs).",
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
            "name": "edit_file",
            "description": "Replace old_string with new_string in a file (must be unique unless replace_all=true).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Apply a unified diff patch to files under the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "patch": {"type": "string", "description": "Unified diff text."},
                },
                "required": ["patch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories at a path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search file contents under a directory using a regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "glob": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run project tests. Uses command if given, else tries pytest, npm test, make test.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Optional test command."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for a query using DuckDuckGo HTML results.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "count": {"type": "integer", "description": "Max results (default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_get_contents",
            "description": "Fetch the text content of a public URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to fetch."},
                    "limit": {"type": "integer", "description": "Max characters to return (default 8192)."},
                },
                "required": ["url"],
            },
        },
    },
]


def expand_path(path: str, cwd: Path | None = None) -> Path:
    raw = Path(path).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    base = cwd or Path.cwd()
    return (base / raw).resolve()


def path_allowed(path: Path, state: SessionState) -> bool:
    if state.workspace is None:
        return True
    try:
        path.resolve().relative_to(state.workspace.resolve())
        return True
    except ValueError:
        return False


def path_guard(path: Path, state: SessionState) -> str | None:
    if path_allowed(path, state):
        return None
    return f"Error: path outside workspace sandbox: {path}"


def truncate_output(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n\n[truncated {omitted:,} characters]"


def is_dangerous_command(command: str) -> bool:
    return any(pattern.search(command) for pattern in DANGEROUS_COMMAND_PATTERNS)


def needs_shell(command: str) -> bool:
    return bool(SHELL_METACHAR_PATTERN.search(command))


def run_system_command(
    command: str,
    state: SessionState,
    timeout: int = COMMAND_TIMEOUT,
) -> tuple[str, str, bool]:
    try:
        if needs_shell(command):
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=state.cwd,
            )
        else:
            argv = shlex.split(command)
            result = subprocess.run(
                argv,
                shell=False,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=state.cwd,
            )
        return result.stdout, result.stderr, result.returncode == 0
    except subprocess.TimeoutExpired:
        return "", f"Command timed out after {timeout} seconds", False
    except Exception as exc:
        return "", str(exc), False


def format_command_output(stdout: str, stderr: str, exit_note: str = "") -> str:
    output = stdout
    if stderr:
        output += "\n[stderr]\n" + stderr
    if exit_note:
        output += f"\n{exit_note}"
    if not output.strip():
        return "(no output)"
    return truncate_output(output)


def read_file_content(path: str, state: SessionState, offset: int = 0, limit: int = 0) -> str:
    file_path = expand_path(path, state.cwd)
    blocked = path_guard(file_path, state)
    if blocked:
        return blocked
    if not file_path.is_file():
        return f"Error: not a file: {path}"
    try:
        size = file_path.stat().st_size
        lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if size > MAX_FILE_BYTES and offset <= 0 and limit <= 0:
            head = lines[:50]
            tail = lines[-20:] if len(lines) > 70 else []
            summary = (
                f"[file too large: {size:,} bytes, {len(lines)} lines — showing head/tail]\n"
                + "\n".join(head)
            )
            if tail:
                summary += "\n...\n" + "\n".join(tail)
            return truncate_output(summary)
        if offset > 0 or limit > 0:
            start = max(offset - 1, 0)
            end = start + limit if limit > 0 else len(lines)
            selected = lines[start:end]
            header = f"[lines {start + 1}-{min(end, len(lines))} of {len(lines)}]\n"
            return truncate_output(header + "\n".join(selected))
        return truncate_output("\n".join(lines))
    except OSError as exc:
        return f"Error reading file: {exc}"


def write_file_content(path: str, content: str, state: SessionState, append: bool = False) -> str:
    file_path = expand_path(path, state.cwd)
    blocked = path_guard(file_path, state)
    if blocked:
        return blocked
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with file_path.open(mode, encoding="utf-8") as handle:
            handle.write(content)
        action = "appended to" if append else "wrote"
        return f"OK: {action} {file_path} ({len(content):,} bytes)"
    except OSError as exc:
        return f"Error writing file: {exc}"


def format_diff(path: Path, before: str, after: str) -> str:
    diff = difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        fromfile=f"a/{path.name}",
        tofile=f"b/{path.name}",
    )
    return "".join(diff) or "(no changes)"


def edit_file_content(
    path: str,
    old_string: str,
    new_string: str,
    state: SessionState,
    *,
    replace_all: bool = False,
    apply: bool = True,
) -> tuple[str, str]:
    file_path = expand_path(path, state.cwd)
    blocked = path_guard(file_path, state)
    if blocked:
        return blocked, ""
    if not file_path.is_file():
        return f"Error: not a file: {path}", ""
    try:
        before = file_path.read_text(encoding="utf-8", errors="replace")
        count = before.count(old_string)
        if count == 0:
            return f"Error: old_string not found in {path}", ""
        if count > 1 and not replace_all:
            return (
                f"Error: old_string appears {count} times in {path}; "
                "set replace_all=true or use a more specific string",
                "",
            )
        after = before.replace(old_string, new_string) if replace_all else before.replace(old_string, new_string, 1)
        diff = format_diff(file_path, before, after)
        if not apply:
            return f"Preview edit for {file_path}", diff
        file_path.write_text(after, encoding="utf-8")
        return f"OK: edited {file_path}", diff
    except OSError as exc:
        return f"Error editing file: {exc}", ""


def apply_unified_patch(patch: str, state: SessionState) -> tuple[str, str]:
    if not patch.strip():
        return "Error: empty patch", ""

    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False, encoding="utf-8") as tmp:
        tmp.write(patch)
        patch_path = tmp.name
    try:
        dry = subprocess.run(
            ["patch", "-p1", "--forward", "--batch", "--dry-run", "-i", patch_path],
            capture_output=True,
            text=True,
            cwd=state.cwd,
        )
        if dry.returncode != 0:
            return f"Error: patch dry-run failed:\n{dry.stderr or dry.stdout}", ""
        applied = subprocess.run(
            ["patch", "-p1", "--forward", "--batch", "-i", patch_path],
            capture_output=True,
            text=True,
            cwd=state.cwd,
        )
        if applied.returncode != 0:
            return f"Error applying patch:\n{applied.stderr or applied.stdout}", ""
        return "OK: patch applied", truncate_output(applied.stdout or "(patch applied)")
    except FileNotFoundError:
        return "Error: `patch` command not found; use edit_file instead", ""
    except OSError as exc:
        return f"Error applying patch: {exc}", ""
    finally:
        Path(patch_path).unlink(missing_ok=True)


def list_directory(path: str, state: SessionState) -> str:
    dir_path = expand_path(path or ".", state.cwd)
    blocked = path_guard(dir_path, state)
    if blocked:
        return blocked
    if not dir_path.is_dir():
        return f"Error: not a directory: {path or '.'}"
    try:
        entries = sorted(dir_path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        lines = [f"{entry.name}{'/' if entry.is_dir() else ''}" for entry in entries[:MAX_LIST_DIR_ENTRIES]]
        if len(entries) > MAX_LIST_DIR_ENTRIES:
            lines.append(f"... ({len(entries) - MAX_LIST_DIR_ENTRIES} more entries)")
        return truncate_output("\n".join(lines) or "(empty directory)")
    except OSError as exc:
        return f"Error listing directory: {exc}"


def search_files(pattern: str, state: SessionState, path: str = "", glob_pattern: str = "*") -> str:
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return f"Error: invalid regex: {exc}"
    base = expand_path(path or ".", state.cwd)
    blocked = path_guard(base, state)
    if blocked:
        return blocked
    if not base.is_dir():
        return f"Error: not a directory: {path or '.'}"
    matches: list[str] = []
    try:
        for file_path in base.rglob(glob_pattern):
            if not file_path.is_file() or not path_allowed(file_path, state):
                continue
            try:
                if file_path.stat().st_size > MAX_FILE_BYTES:
                    continue
                for line_no, line in enumerate(
                    file_path.read_text(encoding="utf-8", errors="replace").splitlines(),
                    start=1,
                ):
                    if regex.search(line):
                        rel = file_path.relative_to(base)
                        matches.append(f"{rel}:{line_no}: {line.strip()}")
                        if len(matches) >= MAX_SEARCH_RESULTS:
                            break
            except OSError:
                continue
            if len(matches) >= MAX_SEARCH_RESULTS:
                break
    except OSError as exc:
        return f"Error searching files: {exc}"
    if not matches:
        return "(no matches)"
    header = f"[{len(matches)} match(es)"
    if len(matches) >= MAX_SEARCH_RESULTS:
        header += f", capped at {MAX_SEARCH_RESULTS}"
    return truncate_output(header + "]\n" + "\n".join(matches))


def detect_test_command(state: SessionState) -> str:
    cwd = state.cwd
    if (cwd / "pytest.ini").is_file() or (cwd / "pyproject.toml").is_file():
        return "python -m pytest -q"
    if (cwd / "package.json").is_file():
        return "npm test --if-present"
    if (cwd / "Makefile").is_file():
        return "make test"
    return "python -m pytest -q"


def run_tests(command: str, state: SessionState) -> str:
    cmd = command.strip() or detect_test_command(state)
    stdout, stderr, ok = run_system_command(cmd, state)
    note = "" if ok else "[tests failed]"
    return format_command_output(stdout, stderr, note)


def _http_get(url: str, timeout: int = 15) -> bytes:
    req = Request(url, headers={"User-Agent": "Clawbot8/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def web_get_contents(url: str, limit: int = 8192) -> str:
    """Fetch a public URL and return the text content, truncated."""
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        return "Error: invalid URL"
    try:
        data = _http_get(url)
        text = data.decode("utf-8", errors="replace")
        if len(text) > limit:
            text = text[:limit] + f"\n\n[truncated {len(text) - limit:,} characters]"
        return text
    except URLError as exc:
        return f"Error fetching URL: {exc}"
    except Exception as exc:
        return f"Error: {exc}"


def web_search(query: str, count: int = 5) -> str:
    """Search the web with DuckDuckGo HTML and return a short result list."""
    if not query.strip():
        return "Error: empty query"
    try:
        url = f"https://html.duckduckgo.com/html/?q={quote(query)}"
        data = _http_get(url, timeout=20)
        html = data.decode("utf-8", errors="replace")

        results: list[str] = []
        # DuckDuckGo HTML: result titles and snippets
        title_re = re.compile(
            r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
            re.IGNORECASE | re.DOTALL,
        )
        snippet_re = re.compile(
            r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
            re.IGNORECASE | re.DOTALL,
        )

        titles = title_re.findall(html)
        snippets = snippet_re.findall(html)

        for i, (href, title) in enumerate(titles[:count]):
            title_clean = re.sub(r"<[^>]+>", "", title).strip()
            snippet = re.sub(r"<[^>]+>", "", snippets[i]).strip() if i < len(snippets) else ""
            results.append(f"{i+1}. {title_clean}\n   {href}\n   {snippet}\n")

        if not results:
            return "(no web search results; the search endpoint may have changed or be unavailable)"
        return "\n".join(results)
    except URLError as exc:
        return f"Error searching web: {exc}"
    except Exception as exc:
        return f"Error: {exc}"


def tool_is_read_only(name: str) -> bool:
    return name in READ_TOOLS


def tool_needs_write_confirm(name: str, state: SessionState) -> bool:
    if name in READ_TOOLS:
        return not state.auto_confirm_reads
    if name in WRITE_TOOLS:
        return not state.auto_confirm_writes
    return True
