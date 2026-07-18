from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from clawbot.agent import can_run_parallel
from clawbot.config import SessionState
from clawbot.parser import PendingToolCall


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


if __name__ == "__main__":
    unittest.main()
