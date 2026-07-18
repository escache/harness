from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from clawbot.config import DEFAULT_SESSION_FILE, SYSTEM_PROMPTS, TEMPERATURE, MAX_OUTPUT_TOKENS, FREE_MODELS, SessionState


def save_session(
    path: Path,
    model: str,
    messages: list[dict[str, Any]],
    state: SessionState,
) -> None:
    payload = {
        "version": 2,
        "model": model,
        "messages": messages,
        "state": {
            "current_system": state.current_system,
            "use_json": state.use_json,
            "agent_mode": state.agent_mode,
            "auto_confirm_reads": state.auto_confirm_reads,
            "auto_confirm_writes": state.auto_confirm_writes,
            "autosave": state.autosave,
            "temperature": state.temperature,
            "max_output_tokens": state.max_output_tokens,
            "cwd": str(state.cwd),
            "workspace": str(state.workspace) if state.workspace else None,
            "total_tokens": state.total_tokens,
            "pinned_goal": state.pinned_goal,
            "agent_max_steps": state.agent_max_steps,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Session saved to {path}")


def load_session(path: Path) -> tuple[str, list[dict[str, Any]], SessionState] | None:
    if not path.is_file():
        print(f"No session file at {path}")
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_state = payload.get("state", {})
        workspace_raw = raw_state.get("workspace")
        state = SessionState(
            current_system=raw_state.get("current_system", "default"),
            use_json=bool(raw_state.get("use_json")),
            agent_mode=bool(raw_state.get("agent_mode", True)),
            auto_confirm_reads=bool(raw_state.get("auto_confirm_reads", True)),
            auto_confirm_writes=bool(raw_state.get("auto_confirm_writes", False)),
            autosave=bool(raw_state.get("autosave", True)),
            temperature=float(raw_state.get("temperature", TEMPERATURE)),
            max_output_tokens=int(raw_state.get("max_output_tokens", MAX_OUTPUT_TOKENS)),
            cwd=Path(raw_state.get("cwd", os.getcwd())).resolve(),
            workspace=Path(workspace_raw).resolve() if workspace_raw else None,
            total_tokens=int(raw_state.get("total_tokens", 0)),
            pinned_goal=str(raw_state.get("pinned_goal", "")),
            agent_max_steps=int(raw_state.get("agent_max_steps", 100)),
            session_file=path,
        )
        messages = payload.get("messages", [])
        model = payload.get("model", FREE_MODELS["1"]["id"])
        if not messages:
            from clawbot.context import build_system_message

            messages = [{"role": "system", "content": build_system_message(state)}]
        print(f"Loaded session from {path} ({len(messages)} messages)")
        return model, messages, state
    except (json.JSONDecodeError, OSError, ValueError) as exc:
        print(f"Failed to load session: {exc}")
        return None
