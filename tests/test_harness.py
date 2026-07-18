from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from clawbot.config import SessionState
from clawbot.context import trim_context
from clawbot.parser import parse_text_tool_calls
from clawbot.tools import (
    edit_file_content,
    is_dangerous_command,
    needs_shell,
    read_file_content,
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


class ContextTests(unittest.TestCase):
    def test_trim_summarizes_in_place(self) -> None:
        messages = [{"role": "system", "content": "sys"}]
        for i in range(120):
            messages.append({"role": "user", "content": f"msg {i}"})
        trim_context(messages)
        self.assertLess(len(messages), 120)
        self.assertEqual(messages[0]["role"], "system")


if __name__ == "__main__":
    unittest.main()
