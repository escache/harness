from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SITE_URL = "https://github.com/escache/harness"
SITE_NAME = "Clawbot8"
__version__ = "2.0.0"

CONFIG_DIR = Path.home() / ".config" / "clawbot8"
CONFIG_FILE = CONFIG_DIR / "config.json"
DEFAULT_SESSION_FILE = Path.home() / ".clawbot8" / "sessions" / "default.json"
HISTORY_FILE = Path.home() / ".clawbot8_history"

API_BASE_URL_DEFAULT = "https://openrouter.ai/api/v1"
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
        "search_files, run_tests, web_search, web_get_contents. "
        "Use tools to inspect, search, modify, verify, and research. "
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

READ_TOOLS = frozenset({"read_file", "list_dir", "search_files", "web_search", "web_get_contents"})
WRITE_TOOLS = frozenset({"write_file", "edit_file", "apply_patch", "run_shell", "run_tests"})


def load_env_file() -> dict[str, str]:
    """Load key=value pairs from .env files in the repo / cwd."""
    env_vars: dict[str, str] = {}
    candidates = [
        Path(__file__).resolve().parent.parent / ".env",
        Path.cwd() / ".env",
        Path.home() / ".config" / "clawbot8" / ".env",
    ]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, _, value = line.partition("=")
                env_vars[name.strip()] = value.strip().strip("\"'")
        except OSError:
            pass
    return env_vars


def _env_value(key: str, default: str = "") -> str:
    """Return env var, then .env value, then default."""
    env_file = load_env_file()
    return os.environ.get(key, "") or env_file.get(key, default)


def normalize_api_base_url(url: str) -> str:
    """Ensure an OpenAI-compatible base URL ends with /v1."""
    url = url.rstrip("/")
    if url.endswith("/v1"):
        return url
    return f"{url}/v1"


@dataclass
class AppConfig:
    model: str = FREE_MODELS["1"]["id"]
    model_choice: str = "1"
    api_base_url: str = API_BASE_URL_DEFAULT
    prompt: str = "default"
    theme: str = "default"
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
    def load(cls) -> "AppConfig":
        cfg = cls()
        if CONFIG_FILE.is_file():
            try:
                data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
                known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
                for k, v in data.items():
                    if k in known:
                        setattr(cfg, k, v)
            except (json.JSONDecodeError, OSError, TypeError, ValueError):
                pass

        # Environment / .env overlays (env wins, then .env).
        env_file = load_env_file()

        def overlay(key: str, attr: str, coerce=None) -> None:
            value = os.environ.get(key, "") or env_file.get(key)
            if value:
                if coerce:
                    try:
                        value = coerce(value)
                    except (ValueError, TypeError):
                        return
                setattr(cfg, attr, value)

        overlay("CLAWBOT_API_BASE_URL", "api_base_url")
        overlay("API_BASE_URL", "api_base_url")
        overlay("CLAWBOT_MODEL", "model")
        overlay("MODEL_ID", "model")
        overlay("CLAWBOT_THEME", "theme")
        overlay("CLAWBOT_PROMPT", "prompt")
        overlay("CLAWBOT_TEMPERATURE", "temperature", float)
        overlay("TEMPERATURE", "temperature", float)
        overlay("CLAWBOT_MAX_OUTPUT_TOKENS", "max_output_tokens", int)
        overlay("MAX_OUTPUT_TOKENS", "max_output_tokens", int)
        overlay("CLAWBOT_WORKSPACE", "workspace")
        overlay("WORKSPACE", "workspace")

        # Normalize the base URL in case it came from env without /v1.
        cfg.api_base_url = normalize_api_base_url(cfg.api_base_url)
        return cfg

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
    api_base_url: str = API_BASE_URL_DEFAULT
    theme: str = "default"
    cwd: Path = field(default_factory=Path.cwd)
    workspace: Path | None = None
    total_tokens: int = 0
    session_file: Path = field(default_factory=lambda: DEFAULT_SESSION_FILE)
    pinned_goal: str = ""
    agent_step: int = 0
    agent_max_steps: int = MAX_AGENT_STEPS
    last_turn_tokens: int = 0
    system_extra: str = ""

    @property
    def auto_confirm_tools(self) -> bool:
        return self.auto_confirm_reads and self.auto_confirm_writes

    @auto_confirm_tools.setter
    def auto_confirm_tools(self, value: bool) -> None:
        self.auto_confirm_reads = value
        self.auto_confirm_writes = value


def load_api_key() -> str:
    """Load API key from environment or .env, supporting common aliases."""
    for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        value = os.environ.get(key, "").strip()
        if value:
            return value
    for env_path in (
        Path(__file__).resolve().parent.parent / ".env",
        Path.cwd() / ".env",
        Path.home() / ".config" / "clawbot8" / ".env",
    ):
        if not env_path.is_file():
            continue
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, value = line.split("=", 1)
                if name.strip() in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
                    return value.strip().strip("\"'")
        except OSError:
            pass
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
        api_base_url=normalize_api_base_url(cfg.api_base_url),
        theme=cfg.theme,
        workspace=ws,
        cwd=ws or Path.cwd(),
        session_file=Path(cfg.session_file).expanduser(),
    )


def persist_config_from_session(model: str, model_choice: str, state: SessionState) -> None:
    cfg = AppConfig.load()
    cfg.model = model
    cfg.model_choice = model_choice
    cfg.api_base_url = state.api_base_url
    cfg.prompt = state.current_system
    cfg.theme = state.theme
    cfg.temperature = state.temperature
    cfg.max_output_tokens = state.max_output_tokens
    cfg.agent_mode = state.agent_mode
    cfg.auto_confirm_reads = state.auto_confirm_reads
    cfg.auto_confirm_writes = state.auto_confirm_writes
    cfg.autosave = state.autosave
    cfg.workspace = str(state.workspace) if state.workspace else None
    cfg.session_file = str(state.session_file)
    cfg.save()
