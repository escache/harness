"""ANSI color theme engine with Rich console integration."""

from __future__ import annotations

import os
import re
import shutil
import sys
from dataclasses import asdict, dataclass
from typing import Dict

try:
    from rich.theme import Theme as RichTheme

    RICH_THEME_AVAILABLE = True
except ImportError:
    RICH_THEME_AVAILABLE = False

__all__ = [
    "ColorTheme",
    "THEMES",
    "build_theme",
    "color",
    "cprint",
    "term_cols",
    "color_enabled",
    "set_color_enabled",
    "ansi_to_rich_style",
    "rule",
    "divider",
    "box",
]

COLOR_SLOTS = [
    "RESET",
    "BOLD",
    "DIM",
    "ITALIC",
    "UNDERLINE",
    "BLACK",
    "RED",
    "GREEN",
    "YELLOW",
    "BLUE",
    "MAGENTA",
    "CYAN",
    "WHITE",
    "ORANGE",
    "GREY",
    "BG_BLACK",
    "BG_RED",
    "BG_GREEN",
    "BG_YELLOW",
    "BG_BLUE",
    "BG_MAGENTA",
    "BG_CYAN",
    "BRIGHT_RED",
    "BRIGHT_GREEN",
    "BRIGHT_YELLOW",
    "BRIGHT_BLUE",
    "BRIGHT_MAGENTA",
    "BRIGHT_CYAN",
    "BRIGHT_WHITE",
]

_COLOR_ENABLED = not bool(os.environ.get("NO_COLOR"))

# Map color slots to the Rich style names they override.
SLOT_TO_RICH_STYLE = {
    "BOLD": "bold",
    "DIM": "dim",
    "ITALIC": "italic",
    "UNDERLINE": "underline",
    "BLACK": "black",
    "RED": "red",
    "GREEN": "green",
    "YELLOW": "yellow",
    "BLUE": "blue",
    "MAGENTA": "magenta",
    "CYAN": "cyan",
    "WHITE": "white",
    "ORANGE": "orange1",
    "GREY": "bright_black",
    "BG_BLACK": "on black",
    "BG_RED": "on red",
    "BG_GREEN": "on green",
    "BG_YELLOW": "on yellow",
    "BG_BLUE": "on blue",
    "BG_MAGENTA": "on magenta",
    "BG_CYAN": "on cyan",
    "BRIGHT_RED": "bright_red",
    "BRIGHT_GREEN": "bright_green",
    "BRIGHT_YELLOW": "bright_yellow",
    "BRIGHT_BLUE": "bright_blue",
    "BRIGHT_MAGENTA": "bright_magenta",
    "BRIGHT_CYAN": "bright_cyan",
    "BRIGHT_WHITE": "bright_white",
}


def esc(*nums: int) -> str:
    return "\033[" + ";".join(str(n) for n in nums) + "m"


@dataclass
class ColorTheme:
    RESET: str = esc(0)
    BOLD: str = esc(1)
    DIM: str = esc(2)
    ITALIC: str = esc(3)
    UNDERLINE: str = esc(4)

    BLACK: str = esc(30)
    RED: str = esc(31)
    GREEN: str = esc(32)
    YELLOW: str = esc(33)
    BLUE: str = esc(34)
    MAGENTA: str = esc(35)
    CYAN: str = esc(36)
    WHITE: str = esc(37)
    ORANGE: str = esc(38, 2, 255, 165, 0)
    GREY: str = esc(90)

    BG_BLACK: str = esc(40)
    BG_RED: str = esc(41)
    BG_GREEN: str = esc(42)
    BG_YELLOW: str = esc(43)
    BG_BLUE: str = esc(44)
    BG_MAGENTA: str = esc(45)
    BG_CYAN: str = esc(46)

    BRIGHT_RED: str = esc(91)
    BRIGHT_GREEN: str = esc(92)
    BRIGHT_YELLOW: str = esc(93)
    BRIGHT_BLUE: str = esc(94)
    BRIGHT_MAGENTA: str = esc(95)
    BRIGHT_CYAN: str = esc(96)
    BRIGHT_WHITE: str = esc(97)

    def apply(self, overrides: Dict[str, str]) -> "ColorTheme":
        data = asdict(self)
        for k, v in overrides.items():
            if k in COLOR_SLOTS:
                data[k] = v
        return ColorTheme(**data)

    def as_dict(self) -> Dict[str, str]:
        return asdict(self)

    def rich_style(self, slot: str) -> str:
        """Return a Rich style definition for a color slot."""
        code = asdict(self).get(slot)
        if not code:
            return "default"
        return ansi_to_rich_style(code) or "default"

    def rich_theme(self) -> "RichTheme | None":
        """Build a Rich Theme that makes console markup respect this palette."""
        if not RICH_THEME_AVAILABLE:
            return None
        styles: Dict[str, str] = {}
        for slot, style_name in SLOT_TO_RICH_STYLE.items():
            style_def = self.rich_style(slot)
            if style_def and style_def != "default":
                styles[style_name] = style_def
        return RichTheme(styles)


THEMES: Dict[str, Dict[str, str]] = {
    "default": {},
    "light": {
        "GREY": esc(245),
        "DIM": esc(2),
        "ORANGE": esc(38, 2, 200, 90, 0),
        "BRIGHT_CYAN": esc(36),
        "BRIGHT_GREEN": esc(28),
        "BRIGHT_BLUE": esc(24),
        "BRIGHT_RED": esc(124),
        "BRIGHT_YELLOW": esc(130),
        "BRIGHT_MAGENTA": esc(127),
        "BRIGHT_WHITE": esc(250),
    },
    "mono": {s: "" for s in COLOR_SLOTS if s not in ("RESET", "BOLD", "DIM", "ITALIC", "UNDERLINE")},
    "solarized": {
        "YELLOW": esc(33),
        "ORANGE": esc(38, 2, 203, 75, 22),
        "GREY": esc(38, 2, 88, 110, 117),
        "CYAN": esc(38, 2, 42, 161, 152),
        "GREEN": esc(38, 2, 133, 153, 0),
        "BLUE": esc(38, 2, 38, 139, 210),
        "RED": esc(38, 2, 220, 50, 47),
        "MAGENTA": esc(38, 2, 211, 54, 130),
        "BRIGHT_CYAN": esc(38, 2, 42, 161, 152),
        "BRIGHT_GREEN": esc(38, 2, 133, 153, 0),
        "BRIGHT_BLUE": esc(38, 2, 38, 139, 210),
        "BRIGHT_RED": esc(38, 2, 220, 50, 47),
        "BRIGHT_YELLOW": esc(38, 2, 181, 137, 0),
        "BRIGHT_MAGENTA": esc(38, 2, 211, 54, 130),
    },
    "nightowl": {
        "BG_BLACK": esc(48, 2, 1, 22, 39),
        "GREY": esc(38, 2, 130, 150, 180),
        "CYAN": esc(38, 2, 130, 200, 230),
        "ORANGE": esc(38, 2, 255, 180, 80),
        "GREEN": esc(38, 2, 100, 220, 100),
        "BLUE": esc(38, 2, 130, 170, 255),
        "MAGENTA": esc(38, 2, 200, 150, 255),
        "BRIGHT_CYAN": esc(38, 2, 180, 230, 255),
        "BRIGHT_GREEN": esc(38, 2, 150, 255, 150),
        "BRIGHT_BLUE": esc(38, 2, 160, 200, 255),
        "BRIGHT_YELLOW": esc(38, 2, 255, 220, 150),
        "BRIGHT_MAGENTA": esc(38, 2, 220, 180, 255),
    },
    "matrix": {
        "GREEN": esc(38, 2, 0, 255, 0),
        "BRIGHT_GREEN": esc(38, 2, 100, 255, 100),
        "GREY": esc(38, 2, 0, 180, 0),
        "CYAN": esc(38, 2, 0, 255, 200),
        "BRIGHT_CYAN": esc(38, 2, 100, 255, 220),
        "YELLOW": esc(38, 2, 150, 255, 0),
        "BRIGHT_YELLOW": esc(38, 2, 200, 255, 50),
        "BLACK": esc(38, 2, 0, 80, 0),
        "BG_BLACK": esc(48, 2, 0, 10, 0),
        "RED": esc(38, 2, 0, 200, 0),
        "ORANGE": esc(38, 2, 100, 255, 100),
    },
}


_CURRENT_THEME = ColorTheme()


def set_color_enabled(enabled: bool) -> None:
    global _COLOR_ENABLED
    _COLOR_ENABLED = enabled


def color_enabled() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if not _COLOR_ENABLED:
        return False
    try:
        return sys.stdout.isatty()
    except Exception:
        return False


def _load_color_overrides_from_env() -> Dict[str, str]:
    overrides: Dict[str, str] = {}
    for key, val in os.environ.items():
        if key.startswith("CLAWBOT_COLOR_"):
            slot = key[len("CLAWBOT_COLOR_") :]
            if slot in COLOR_SLOTS:
                overrides[slot] = val
    return overrides


def build_theme(theme_name: str = "default", overrides: Dict[str, str] | None = None) -> ColorTheme:
    preset = THEMES.get(theme_name, THEMES["default"])
    base = ColorTheme().apply(preset)
    if overrides:
        base = base.apply(overrides)
    env_overrides = _load_color_overrides_from_env()
    if env_overrides:
        base = base.apply(env_overrides)
    return base


def get_theme() -> ColorTheme:
    return _CURRENT_THEME


def set_theme(theme: ColorTheme) -> None:
    global _CURRENT_THEME
    _CURRENT_THEME = theme


def color(text: str, *codes: str) -> str:
    text = str(text)
    if not color_enabled() or not codes:
        return text
    parts = [get_theme().RESET]
    for code in codes:
        parts.append(getattr(get_theme(), code.upper(), ""))
    return "".join(parts) + text + get_theme().RESET


def cprint(text: str = "", *codes: str, **kwargs) -> None:
    print(color(text, *codes), **kwargs)


def term_cols(fallback: int = 80) -> int:
    try:
        return shutil.get_terminal_size((fallback, fallback)).columns
    except Exception:
        return fallback


def ansi_to_rich_style(ansi: str) -> str:
    """Convert an ANSI escape sequence to a Rich style definition string."""
    if not ansi:
        return "default"
    match = re.search(r"\033\[(.*?)m", ansi)
    if not match:
        return "default"
    parts = match.group(1).split(";")
    codes = [int(p) for p in parts if p.isdigit()]
    style_bits: list[str] = []
    fg: str | None = None
    bg: str | None = None
    i = 0
    while i < len(codes):
        c = codes[i]
        if c == 0:
            return "default"
        if c == 1:
            style_bits.append("bold")
        elif c == 2:
            style_bits.append("dim")
        elif c == 3:
            style_bits.append("italic")
        elif c == 4:
            style_bits.append("underline")
        elif 30 <= c <= 37:
            fg = ["black", "red", "green", "yellow", "blue", "magenta", "cyan", "white"][c - 30]
        elif 40 <= c <= 47:
            bg = ["black", "red", "green", "yellow", "blue", "magenta", "cyan", "white"][c - 40]
        elif 90 <= c <= 97:
            fg = "bright_" + ["black", "red", "green", "yellow", "blue", "magenta", "cyan", "white"][c - 90]
        elif c == 38 and i + 1 < len(codes):
            mode = codes[i + 1]
            if mode == 2 and i + 4 < len(codes):
                fg = f"rgb({codes[i+2]},{codes[i+3]},{codes[i+4]})"
                i += 4
            elif mode == 5 and i + 2 < len(codes):
                fg = f"color({codes[i+2]})"
                i += 2
            i += 1
        elif c == 48 and i + 1 < len(codes):
            mode = codes[i + 1]
            if mode == 2 and i + 4 < len(codes):
                bg = f"rgb({codes[i+2]},{codes[i+3]},{codes[i+4]})"
                i += 4
            elif mode == 5 and i + 2 < len(codes):
                bg = f"color({codes[i+2]})"
                i += 2
            i += 1
        i += 1

    result = " ".join(style_bits)
    if fg:
        result = f"{fg} {result}".strip() if result else fg
    if bg:
        result = f"{result} on {bg}".strip() if result else f"on {bg}"
    return result or "default"


def rule(char: str = "─", *, accent: str = "GREY", width: int | None = None) -> None:
    w = width or term_cols()
    cprint(char * w, accent)


def divider(label: str = "", *, accent: str = "GREY", width: int | None = None) -> None:
    w = width or term_cols()
    if not label:
        cprint("─" * w, accent)
        return
    text = f" {label} "
    side = max(2, (w - len(text)) // 2)
    cprint("─" * side + text + "─" * (w - side - len(text)), accent)


def box(title: str, body: str, *, accent: str = "CYAN", width: int | None = None) -> None:
    lines = body.split("\n")
    w = max(len(l) for l in lines) if lines else 40
    w = min(w + 4, width or term_cols() - 2)
    top = f"╭{'─' * (w - 2)}╮"
    bot = f"╰{'─' * (w - 2)}╯"
    cprint(top, accent)
    if title:
        t = f" {title} "
        cprint(f"│{t:^{w - 2}}│", accent)
        cprint(f"│{'─' * (w - 4):^{w - 2}}│", accent)
    for ln in lines:
        clean = re.sub(r"\033\[[0-9;]*m", "", ln)
        cprint(f"│ {clean:<{w - 4}} │", accent)
    cprint(bot, accent)
