from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from clawbot import theme
from clawbot.agent import can_run_parallel, pending_from_native_calls
from clawbot.config import SessionState
from clawbot.parser import PendingToolCall
from clawbot.ui import get_console, rich_enabled, set_rich_enabled


class ParallelToolTests(unittest.TestCase):
    def test_parallel_reads_when_auto_confirm(self) -> None:
        state = SessionState(auto_confirm_reads=True)
        calls = [
            PendingToolCall("1", "read_file", {"path": "a.py"}),
            PendingToolCall("2", "list_dir", {"path": "."}),
        ]
        self.assertTrue(can_run_parallel(calls, state))

    def test_no_parallel_for_writes(self) -> None:
        state = SessionState(auto_confirm_reads=True)
        calls = [
            PendingToolCall("1", "read_file", {"path": "a.py"}),
            PendingToolCall("2", "write_file", {"path": "b.py", "content": "x"}),
        ]
        self.assertFalse(can_run_parallel(calls, state))


class NativeCallTests(unittest.TestCase):
    def test_pending_from_native_calls_dedupes(self) -> None:
        native = [
            {"id": "call_1", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}},
            {"id": "call_2", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}},
        ]
        pending = pending_from_native_calls(native, 0)
        self.assertEqual(len(pending), 1)


class ThemeTests(unittest.TestCase):
    def test_themes_available(self) -> None:
        for name in ("default", "light", "mono", "solarized", "nightowl", "matrix"):
            self.assertIn(name, theme.THEMES)

    def test_build_theme_returns_color_theme(self) -> None:
        t = theme.build_theme("matrix")
        self.assertEqual(t.GREEN, "\033[38;2;0;255;0m")

    def test_color_plain_when_disabled(self) -> None:
        theme.set_color_enabled(False)
        self.assertEqual(theme.color("hello", "RED"), "hello")
        theme.set_color_enabled(True)

    def test_rich_theme_mapping(self) -> None:
        t = theme.build_theme("default")
        rich = t.rich_theme()
        if rich is not None:
            self.assertIn("red", rich.styles)


class UIHelpersTests(unittest.TestCase):
    def test_rich_toggle(self) -> None:
        set_rich_enabled(False)
        self.assertFalse(rich_enabled())
        set_rich_enabled(True)
        # Rich may or may not be installed in the test env
        rich_installed = "rich" in {m.name for m in __import__("pkgutil").iter_modules()}
        self.assertEqual(rich_enabled(), rich_installed)
