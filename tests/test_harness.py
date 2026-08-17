from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from clawbot.config import API_BASE_URL_DEFAULT, AppConfig, SessionState
from clawbot.context import build_system_message, trim_context
from clawbot.parser import PendingToolCall, parse_json_tool_call, parse_text_tool_calls
from clawbot.tools import (
    TOOL_DEFINITIONS,
    edit_file_content,
    expand_path,
    format_command_output,
    is_dangerous_command,
    needs_shell,
    read_file_content,
    web_get_contents,
    write_file_content,
)


class ParserTests(unittest.TestCase):
    def test_parse_shell_tool_call(self) -> None:
        text = (
            "<tool_call>shell<arg_key>command</arg_key>"
            "<arg_value>ls -la</arg_value></tool_call>"
        )
        calls = parse_text_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "run_shell")
        self.assertEqual(calls[0].arguments["command"], "ls -la")

    def test_parse_run_shell_tag(self) -> None:
        calls = parse_text_tool_calls("<run_shell>echo hi</run_shell>")
        self.assertEqual(calls[0].name, "run_shell")
        self.assertEqual(calls[0].arguments["command"], "echo hi")

    def test_parse_read_file_tag(self) -> None:
        calls = parse_text_tool_calls("<read_file>foo.txt</read_file>")
        self.assertEqual(calls[0].name, "read_file")
        self.assertEqual(calls[0].arguments["path"], "foo.txt")

    def test_parse_run_prefix(self) -> None:
        calls = parse_text_tool_calls("Let's run it.\nRUN: make test")
        self.assertEqual(calls[0].name, "run_shell")
        self.assertEqual(calls[0].arguments["command"], "make test")

    def test_parse_shell_code_block(self) -> None:
        calls = parse_text_tool_calls("```bash\nls -la\n```")
        self.assertEqual(calls[0].name, "run_shell")
        self.assertEqual(calls[0].arguments["command"], "ls -la")

    def test_parse_json_blob(self) -> None:
        calls = parse_text_tool_calls('Some text {\n  "name": "read_file",\n  "arguments": {"path": "x.py"}\n} more')
        self.assertEqual(calls[0].name, "read_file")
        self.assertEqual(calls[0].arguments["path"], "x.py")

    def test_deduplicate_tool_calls(self) -> None:
        text = "<run_shell>echo hi</run_shell>\n<run_shell>echo hi</run_shell>"
        calls = parse_text_tool_calls(text)
        self.assertEqual(len(calls), 1)

    def test_json_tool_call_parser(self) -> None:
        call = parse_json_tool_call('{"name": "web_search", "arguments": {"query": "python"}}')
        assert call is not None
        self.assertEqual(call.name, "web_search")
        self.assertEqual(call.arguments["query"], "python")


class ToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.state = SessionState(cwd=Path(self.tmp.name), workspace=Path(self.tmp.name))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_write_and_read_file(self) -> None:
        path = "hello.txt"
        msg = write_file_content(path, "hello\nworld", self.state)
        self.assertIn("OK", msg)
        content = read_file_content(path, self.state)
        self.assertIn("hello", content)

    def test_edit_file(self) -> None:
        write_file_content("a.txt", "foo bar foo", self.state)
        result, diff = edit_file_content("a.txt", "bar", "baz", self.state, apply=True)
        self.assertIn("OK", result)
        self.assertIn("-foo", diff)
        self.assertIn("baz", read_file_content("a.txt", self.state))

    def test_dangerous_command(self) -> None:
        self.assertTrue(is_dangerous_command("rm -rf /tmp/x"))

    def test_needs_shell(self) -> None:
        self.assertTrue(needs_shell("ls | grep foo"))
        self.assertFalse(needs_shell("ls -la"))

    def test_expand_path_relative_to_cwd(self) -> None:
        path = expand_path("foo/bar", Path(self.tmp.name))
        self.assertEqual(path, Path(self.tmp.name) / "foo" / "bar")

    def test_format_command_output(self) -> None:
        out = format_command_output("stdout", "stderr", "[done]")
        self.assertIn("stdout", out)
        self.assertIn("stderr", out)
        self.assertIn("[done]", out)

    @patch("clawbot.tools._http_get")
    def test_web_get_contents(self, mock_get: MagicMock) -> None:
        mock_get.return_value = b"<html>hello</html>"
        result = web_get_contents("https://example.com")
        self.assertIn("hello", result)

    def test_tool_definitions_include_web_tools(self) -> None:
        names = {t["function"]["name"] for t in TOOL_DEFINITIONS}
        self.assertIn("web_search", names)
        self.assertIn("web_get_contents", names)


class ContextTests(unittest.TestCase):
    def test_trim_summarizes_in_place(self) -> None:
        messages = [{"role": "system", "content": "sys"}]
        for i in range(120):
            messages.append({"role": "user", "content": f"msg {i}"})
        trim_context(messages)
        self.assertLess(len(messages), 120)
        self.assertEqual(messages[0]["role"], "system")

    def test_system_extra_included(self) -> None:
        state = SessionState(system_extra="Use spaces, not tabs.")
        msg = build_system_message(state, inject_project=False)
        self.assertIn("Use spaces, not tabs.", msg)


class ConfigTests(unittest.TestCase):
    def test_session_state_api_base_defaults(self) -> None:
        state = SessionState()
        self.assertEqual(state.api_base_url, API_BASE_URL_DEFAULT)

    def test_persist_config_from_session(self) -> None:
        state = SessionState(theme="matrix", api_base_url="http://localhost:8080/v1")
        # AppConfig load should overlay env, but we just check state mapping
        self.assertEqual(state.theme, "matrix")
        self.assertTrue(state.api_base_url.endswith("/v1"))


if __name__ == "__main__":
    unittest.main()
