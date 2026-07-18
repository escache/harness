from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SITE_URL = "https://github.com/accessor-io/access0r"
SITE_NAME = "Clawbot8"
CONFIG_DIR = Path.home() / ".config" / "clawbot8"
CONFIG_FILE = CONFIG_DIR / "config.json"
DEFAULT_SESSION_FILE = Path.home() / ".clawbot8" / "sessions" / "default.json"
HISTORY_FILE = Path.home() / ".clawbot8_history"

MAX_OUTPUT_TOKENS = 24_000
TEMPERATURE = 0.7
MAX_CONTEXT_MESSAGES = 80
RETRY_ATTEMPTS = 3
FALLBACK_MODEL = "openrouter/free"
MAX_AGENT_STEPS = 100
COMMAND_TIMEOUT = 360
MAX_FILE_BYTES = 512_000
MAX_TOOL_OUTPUT_CHARS = 32_000
MAX_LIST_DIR_ENTRIES = 500
MAX_SEARCH_RESULTS = 100
CONTEXT_SUMMARY_THRESHOLD = 60

FREE_MODELS = {
    "1": {"id": "openrouter/free", "name": "OpenRouter Free Router"},
    "2": {"id": "nvidia/nemotron-3-ultra-550b-a55b:free", "name": "Nemotron 3 Ultra"},
    "3": {"id": "cohere/north-mini-code:free", "name": "North Mini Code"},
    "4": {"id": "nvidia/nemotron-3-super-120b-a12b:free", "name": "Nemotron 3 Super"},
    "5": {"id": "google/gemma-4-31b-it:free", "name": "Gemma 4 31B"},
}

FIX_MODEL = "google/gemma-4-31b-it:free"

DANGEROUS_COMMAND_PATTERNS = [
    re.compile(r"\brm\s+(-[^\s]*\s+)*-[^\s]*r", re.IGNORECASE),
    re.compile(r"\brm\s+-[^\s]*f", re.IGNORECASE),
    re.compile(r":\(\)\s*\{\s*:\|\:&\s*\}\s*;", re.IGNORECASE),
    re.compile(r"\bmkfs\.", re.IGNORECASE),
    re.compile(r"\bdd\s+if=/dev/", re.IGNORECASE),
    re.compile(r">\s*/dev/sd[a-z]", re.IGNORECASE),
    re.compile(r"\bchmod\s+-R\s+777\s+/", re.IGNORECASE),
]

SHELL_METACHAR_PATTERN = re.compile(r"[|&;<>$`\\]|\$\(|\|\|")

SYSTEM_PROMPTS = {
    "default": (
        "You are Clawbot8, a precise, professional, and highly capable AI assistant. "
        "Tools: run_shell, read_file, write_file, edit_file, apply_patch, list_dir, "
        "search_files, run_tests. Use tools to inspect, search, modify, and verify the codebase. "
        "Do not pretend to run commands in plain text — call the tools instead."
    ),
    "security": (
        "You are Clawbot8 in Security Mode. Focus on vulnerability analysis. "
        "Use available tools when inspecting the system."
    ),
    "coding": (
        "You are Clawbot8 in Coding Mode. Provide clean, efficient code. "
        "Use tools to explore, search, edit, and test the codebase."
    ),
}

READ_TOOLS = frozenset({"read_file", "list_dir", "search_files"})
WRITE_TOOLS = frozenset({"write_file", "edit_file", "apply_patch", "run_shell", "run_tests"})


@dataclass
class AppConfig:
    model: str = FREE_MODELS["1"]["id"]
    model_choice: str = "1"
    prompt: str = "default"
    temperature: float = TEMPERATURE
    max_output_tokens: int = MAX_OUTPUT_TOKENS
    agent_mode: bool = True
    auto_confirm_reads: bool = True
    auto_confirm_writes: bool = False
    autosave: bool = True
    workspace: str | None = None
    session_file: str = str(DEFAULT_SESSION_FILE)
    inject_project_md: bool = True
    rich_ui: bool = True

    @classmethod
    def load(cls) -> AppConfig:
        if not CONFIG_FILE.is_file():
            return cls()
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
            filtered = {k: v for k, v in data.items() if k in known}
            return cls(**filtered)
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            return cls()

    def save(self) -> None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


@dataclass
class SessionState:
    current_system: str = "default"
    use_json: bool = False
    agent_mode: bool = True
    auto_confirm_reads: bool = True
    auto_confirm_writes: bool = False
    autosave: bool = True
    temperature: float = TEMPERATURE
    max_output_tokens: int = MAX_OUTPUT_TOKENS
    cwd: Path = field(default_factory=Path.cwd)
    workspace: Path | None = None
    total_tokens: int = 0
    session_file: Path = field(default_factory=lambda: DEFAULT_SESSION_FILE)
    pinned_goal: str = ""
    agent_step: int = 0
    agent_max_steps: int = MAX_AGENT_STEPS
    last_turn_tokens: int = 0

    @property
    def auto_confirm_tools(self) -> bool:
        return self.auto_confirm_reads and self.auto_confirm_writes

    @auto_confirm_tools.setter
    def auto_confirm_tools(self, value: bool) -> None:
        self.auto_confirm_reads = value
        self.auto_confirm_writes = value


def load_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    for env_path in (Path(__file__).resolve().parent.parent / ".env", Path.cwd() / ".env"):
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


def session_state_from_config(cfg: AppConfig, workspace: Path | None) -> SessionState:
    ws = workspace or (Path(cfg.workspace).expanduser().resolve() if cfg.workspace else None)
    return SessionState(
        current_system=cfg.prompt,
        agent_mode=cfg.agent_mode,
        auto_confirm_reads=cfg.auto_confirm_reads,
        auto_confirm_writes=cfg.auto_confirm_writes,
        autosave=cfg.autosave,
        temperature=cfg.temperature,
        max_output_tokens=cfg.max_output_tokens,
        workspace=ws,
        cwd=ws or Path.cwd(),
        session_file=Path(cfg.session_file).expanduser(),
    )


def persist_config_from_session(model: str, model_choice: str, state: SessionState) -> None:
    cfg = AppConfig.load()
    cfg.model = model
    cfg.model_choice = model_choice
    cfg.prompt = state.current_system
    cfg.temperature = state.temperature
    cfg.max_output_tokens = state.max_output_tokens
    cfg.agent_mode = state.agent_mode
    cfg.auto_confirm_reads = state.auto_confirm_reads
    cfg.auto_confirm_writes = state.auto_confirm_writes
    cfg.autosave = state.autosave
    cfg.workspace = str(state.workspace) if state.workspace else None
    cfg.session_file = str(state.session_file)
    cfg.save()
