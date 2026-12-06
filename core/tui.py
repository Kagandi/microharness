from __future__ import annotations

import curses
import os
import re
import sys
import textwrap
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import termios as _termios
except ImportError:  # Windows
    _termios = None  # type: ignore[assignment]

from core.interactive import command_catalog, format_model_desc, format_session_desc
from core.memory import format_compact_num
from core.subagents import format_subagent_desc
from core.types import (
    ContentPart,
    describe_image_part,
    is_image_file_path,
    read_clipboard_image,
    read_clipboard_text,
)

# Commands that open a value menu instead of the command catalog: their
# spellings, the menu title, and the hint shown before a value is typed.
SUBCOMMAND_MENUS: dict[str, tuple[tuple[str, ...], str, str]] = {
    "skill": (("/skill", "/skills"), " Available Skills ", "Load or inspect a custom skill prompt"),
    "agent": (
        ("/agent", "/agents", "/subagent", "/subagents"),
        " Available Subagents ",
        "Inspect a subagent or run /agent <name> <task>",
    ),
    "model": (
        ("/model", "/models"),
        " Available Models ",
        "Switch active model or show models from config",
    ),
    "resume": (
        ("/resume", "/resumes"),
        " Previous Sessions ",
        "Show previous sessions or resume with /resume <id>",
    ),
    "reasoning": (
        ("/reasoning",),
        " Reasoning / Thinking Effort ",
        "Switch reasoning effort level",
    ),
    "login": (
        ("/login",),
        " Provider Login ",
        "Store or update an API key for a provider",
    ),
    "logout": (
        ("/logout",),
        " Provider Logout ",
        "Remove stored credentials for a provider",
    ),
    "mode": (
        ("/permissions", "/permission", "/mode"),
        " Permission Mode ",
        "Switch host execution permission mode (auto, ask, read-only)",
    ),
}


# (min, max) width of the command column per value menu. A fixed pair means a
# fixed width; otherwise the column shrinks with the terminal. File menus use
# their own bounds because their values are paths.
MENU_COLUMN_BOUNDS: dict[str, tuple[int, int]] = {
    "skill": (22, 22),
    "agent": (22, 28),
    "model": (20, 36),
    "resume": (26, 38),
    "reasoning": (12, 16),
    "login": (18, 28),
    "logout": (18, 28),
    "mode": (14, 20),
}
FILE_MENU_COLUMN_BOUNDS = (24, 42)


def menu_column_width(kind: str | None, box_w: int, is_file_menu: bool) -> int:
    """Width of the command column for the menu being drawn."""
    if is_file_menu:
        low, high = FILE_MENU_COLUMN_BOUNDS
        return max(low, min(high, box_w - 12))
    if kind is None:
        return 12
    low, high = MENU_COLUMN_BOUNDS[kind]
    return low if low == high else max(low, min(high, box_w - 20))


def active_subcommand(buf: str) -> tuple[str, str | None] | None:
    """Returns ``(kind, sub)`` when the input has opened a value menu.

    ``sub`` is the text typed after the command word; ``None`` means the command
    word itself was just typed, which is when the menu still shows its hint. The
    outer ``None`` means no value menu is open at all.
    """
    command, space, sub = buf.partition(" ")
    for kind, (spellings, _title, _hint) in SUBCOMMAND_MENUS.items():
        if command in spellings:
            return kind, sub.lstrip() if space else None
    return None


def _is_subcommand_root(command: str) -> bool:
    """True when ``command`` is the bare name of a command with a value menu."""
    return any(command in spellings for spellings, _t, _h in SUBCOMMAND_MENUS.values())


SHIFT_ENTER_SEQUENCES: set[str | int] = {
    "\x1b[13;2u",
    "\x1b[27;2;13~",
    "\x1b[13;2~",
    "\x1bOM",
    "\x1b[M",
    "\x1b\r",
    "\x1b\n",
    545,
    546,
}

# Cursor and editing keys some terminals deliver untranslated, as raw escape
# sequences instead of curses key codes. Terminals in application cursor mode
# send ESC O <letter>; the rest send ESC [ <letter>.
RAW_KEY_SEQUENCES: dict[str, int] = {
    "\x1b[A": curses.KEY_UP,
    "\x1b[B": curses.KEY_DOWN,
    "\x1b[C": curses.KEY_RIGHT,
    "\x1b[D": curses.KEY_LEFT,
    "\x1bOA": curses.KEY_UP,
    "\x1bOB": curses.KEY_DOWN,
    "\x1bOC": curses.KEY_RIGHT,
    "\x1bOD": curses.KEY_LEFT,
    "\x1b[H": curses.KEY_HOME,
    "\x1b[F": curses.KEY_END,
    "\x1bOH": curses.KEY_HOME,
    "\x1bOF": curses.KEY_END,
    "\x1b[1~": curses.KEY_HOME,
    "\x1b[7~": curses.KEY_HOME,
    "\x1b[4~": curses.KEY_END,
    "\x1b[8~": curses.KEY_END,
    "\x1b[3~": curses.KEY_DC,
    "\x1b[5~": curses.KEY_PPAGE,
    "\x1b[6~": curses.KEY_NPAGE,
    "\x1b[5;2~": curses.KEY_PPAGE,
    "\x1b[6;2~": curses.KEY_NPAGE,
    "\x1b[1;5A": curses.KEY_PPAGE,
    "\x1b[1;5B": curses.KEY_NPAGE,
    "\x1b[1;2A": curses.KEY_SR,
    "\x1b[1;2B": curses.KEY_SF,
    "\x1b[1;3A": curses.KEY_SR,
    "\x1b[1;3B": curses.KEY_SF,
}

# SGR mouse wheel / button sequences: ESC [ < button ; x ; y M (or m).
SGR_MOUSE_PATTERN = re.compile(r"^\x1b\[<(\d+);(\d+);(\d+)([Mm])$")
_SGR_MOUSE_TAIL_RE = re.compile(r"^\d+;\d+;\d+[Mm]")
_SGR_MOUSE_TOKEN_RE = re.compile(r"\x1b\[<\d+;\d+;\d+[Mm]")
_CSI_TOKEN_RE = re.compile(r"\x1b\[[0-9:;<=>?]*[ -/]*[@-~]")
_SS3_TOKEN_RE = re.compile(r"\x1bO[A-Za-z]")

# Bracketed paste mode markers and DECSET/DECRST sequences.
BRACKETED_PASTE_START = "\x1b[200~"
BRACKETED_PASTE_END = "\x1b[201~"
BRACKETED_PASTE_ENABLE = "\x1b[?2004h"
BRACKETED_PASTE_DISABLE = "\x1b[?2004l"
_PASTE_START_PREFIXES: tuple[str, ...] = (
    "\x1b[200",
    "\x1b[201",
    "\x1b[20",
    "\x1b[2",
    "\x1b[",
)
_PASTE_END_PREFIXES: tuple[str, ...] = (
    "\x1b[201",
    "\x1b[20",
    "\x1b[2",
    "\x1b[",
    "\x1b",
)

# Input poll timeout (ms) so the main loop redraws spinner/stream updates between keys.
INPUT_TIMEOUT_MS: int = 50

# Braille spinner frames and the seconds each frame is shown.
SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
SPINNER_INTERVAL: float = 0.1


def compact_path(path_str: str) -> str:
    """Compacts an absolute path with ~ if within the user's home directory."""
    if not path_str:
        return ""
    try:
        home = str(Path.home())
        p_str = str(path_str)
        if p_str == home or p_str == str(Path.home().resolve()):
            return "~"
        if p_str.startswith(home + "/"):
            return "~" + p_str[len(home) :]
        resolved_home = str(Path.home().resolve())
        if p_str.startswith(resolved_home + "/"):
            return "~" + p_str[len(resolved_home) :]
        return p_str
    except (OSError, ValueError):
        return path_str


INLINE_MD_PATTERN = re.compile(
    r"(?:\*\*\*(?P<bi>[^*]+)\*\*\*)"
    r"|(?:___(?P<bi2>[^_]+)___)"
    r"|(?:\*\*(?P<b>[^*]+)\*\*)"
    r"|(?:__(?P<b2>[^_]+)__)"
    r"|(?:\*(?P<i>[^*]+)\*)"
    r"|(?:(?<!\w)_(?P<i2>[^_]+)_(?!\w))"
    r"|(?:`(?P<code>[^`]+)`)"
)


def _clean_markdown_inline(text: str) -> str:
    """Strips inline markdown formatting markers (`code`, **bold**, *italic*) while preserving identifiers."""
    t = re.sub(r"`([^`]+)`", r"\1", text)
    t = re.sub(r"\*\*\*([^*]+)\*\*\*", r"\1", t)
    t = re.sub(r"___([^_]+)___", r"\1", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"__([^_]+)__", r"\1", t)
    t = re.sub(r"\*([^*]+)\*", r"\1", t)
    t = re.sub(r"(?<!\w)_([^_]+)_(?!\w)", r"\1", t)
    return t.strip()


def parse_inline_segments(text: str) -> list[tuple[str, str]]:
    """Splits a line into styled segments (normal, bold, italic, bold_italic, code).

    Markdown delimiter characters are stripped, allowing native terminal formatting.
    """
    if not text:
        return [("", "normal")]

    tokens: list[tuple[str, str]] = []
    last_idx = 0
    for m in INLINE_MD_PATTERN.finditer(text):
        if m.start() > last_idx:
            tokens.append((text[last_idx : m.start()], "normal"))
        if m.group("bi") or m.group("bi2"):
            val = m.group("bi") or m.group("bi2")
            tokens.append((val, "bold_italic"))
        elif m.group("b") or m.group("b2"):
            val = m.group("b") or m.group("b2")
            tokens.append((val, "bold"))
        elif m.group("i") or m.group("i2"):
            val = m.group("i") or m.group("i2")
            tokens.append((val, "italic"))
        elif m.group("code"):
            tokens.append((m.group("code"), "code"))
        last_idx = m.end()

    if last_idx < len(text):
        tokens.append((text[last_idx:], "normal"))

    cleaned: list[tuple[str, str]] = []
    for t_str, style in tokens:
        if style == "normal":
            cleaned_str = re.sub(r"^\*\*|\*\*$|^_|_$|^\*|\*$", "", t_str)
            if cleaned_str:
                cleaned.append((cleaned_str, style))
        else:
            cleaned.append((t_str, style))

    return cleaned or [("", "normal")]


def get_git_branch(workspace: Path | str) -> str:
    """Detects active git branch name from .git/HEAD using stdlib only."""
    try:
        ws_path = Path(workspace)
        git_dir = ws_path / ".git"
        if git_dir.is_file():
            text = git_dir.read_text(encoding="utf-8").strip()
            if text.startswith("gitdir:"):
                target = text[7:].strip()
                git_dir = (
                    (ws_path / target).resolve() if not Path(target).is_absolute() else Path(target)
                )
        if not git_dir.is_dir():
            return ""
        head_file = git_dir / "HEAD"
        if head_file.is_file():
            content = head_file.read_text(encoding="utf-8").strip()
            if content.startswith("ref: refs/heads/"):
                return content[len("ref: refs/heads/") :]
            return content[:7]
    except OSError:
        pass
    return ""


def _is_table_separator(line: str) -> bool:
    """Checks if a line is a markdown table separator like | --- | :---: |."""
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return False
    cells = [c.strip() for c in stripped[1:-1].split("|")]
    return len(cells) > 0 and all(bool(re.match(r"^:?-+:?$", cell)) for cell in cells)


def _parse_table_row(line: str) -> list[str]:
    """Extracts cell texts from a pipe-delimited table row."""
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [c.strip() for c in stripped.split("|")]


MIN_COL_WIDTH = 3


def _char_width(ch: str) -> int:
    """Terminal cells occupied by a single character."""
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _dwidth(text: str) -> int:
    """Display width in terminal cells, accounting for wide and combining characters."""
    return sum(_char_width(ch) for ch in text)


def _truncate_display(text: str, width: int, ellipsis: str = "…") -> str:
    """Truncates text so its display width fits within `width`, marking elision."""
    if _dwidth(text) <= width:
        return text
    if width <= 0:
        return ""
    budget = width - _dwidth(ellipsis)
    if budget <= 0:
        return ellipsis[:width]
    kept: list[str] = []
    used = 0
    for ch in text:
        cw = _char_width(ch)
        if used + cw > budget:
            break
        kept.append(ch)
        used += cw
    return "".join(kept) + ellipsis


def _pad_display(text: str, width: int) -> str:
    """Right-pads text with spaces to reach the given display width."""
    return text + " " * max(0, width - _dwidth(text))


def _fitted_widths(desired: list[int], max_width: int, num_cols: int) -> list[int]:
    """Scales column widths down so the rendered table fits within max_width.

    Widths never drop below MIN_COL_WIDTH, so a caller that still overflows must
    shed columns (see render_markdown_table) rather than expect a fit here.
    """
    overhead = 3 * num_cols + 1
    avail = max_width - overhead
    if avail <= 0:
        return [MIN_COL_WIDTH] * num_cols
    total = sum(desired)
    if total <= avail:
        return desired
    scaled = [max(MIN_COL_WIDTH, int(w * avail / total)) for w in desired]
    leftover = avail - sum(scaled)
    if leftover > 0 and scaled:
        scaled[scaled.index(max(scaled))] += leftover
    return scaled


def render_markdown_table(
    headers: list[str], rows: list[list[str]], max_width: int = 80
) -> list[TUILine]:
    """Renders a parsed markdown table into boxed TUILines that fit within max_width.

    Columns are sized by display width (wide CJK characters count as two cells) and,
    when the table cannot fit the requested width, trailing columns are dropped rather
    than allowing the box art to overflow the available pane.
    """
    num_cols = len(headers)
    if num_cols == 0:
        return []

    clean_headers = [_clean_markdown_inline(h) for h in headers]
    padded_rows: list[list[str]] = []
    for r in rows:
        row = [_clean_markdown_inline(c) for c in r]
        if len(row) < num_cols:
            row.extend([""] * (num_cols - len(row)))
        elif len(row) > num_cols:
            row = row[:num_cols]
        padded_rows.append(row)

    desired: list[int] = []
    for i in range(num_cols):
        widest = _dwidth(clean_headers[i])
        for r in padded_rows:
            widest = max(widest, _dwidth(r[i]))
        desired.append(max(MIN_COL_WIDTH, widest))

    # Drop trailing columns until the table fits; the per-column floor of
    # MIN_COL_WIDTH means a table of n columns can never render narrower than
    # 6n+1 cells, so width-fitting alone cannot guarantee the max_width contract.
    visible = num_cols
    while visible > 0:
        col_widths = _fitted_widths(desired[:visible], max_width, visible)
        if sum(col_widths) + 3 * visible + 1 <= max_width:
            break
        visible -= 1
    if visible == 0:
        return []

    if visible < num_cols:
        clean_headers = clean_headers[:visible]
        padded_rows = [r[:visible] for r in padded_rows]

    def fit(text: str, w: int) -> str:
        return _pad_display(_truncate_display(text, w), w)

    top_border = "┌" + "┬".join("─" * (w + 2) for w in col_widths) + "┐"
    mid_border = "├" + "┼".join("─" * (w + 2) for w in col_widths) + "┤"
    bot_border = "└" + "┴".join("─" * (w + 2) for w in col_widths) + "┘"

    header_cells = " │ ".join(fit(clean_headers[i], col_widths[i]) for i in range(visible))
    header_line = f"│ {header_cells} │"

    tui_lines: list[TUILine] = [
        TUILine(text=top_border, tag="table_border"),
        TUILine(text=header_line, tag="table_header"),
        TUILine(text=mid_border, tag="table_border"),
    ]

    for r in padded_rows:
        row_cells = " │ ".join(fit(r[i], col_widths[i]) for i in range(visible))
        tui_lines.append(TUILine(text=f"│ {row_cells} │", tag="table_row"))

    tui_lines.append(TUILine(text=bot_border, tag="table_border"))
    return tui_lines


def parse_markdown_to_tui_lines(text: str, max_width: int = 80) -> list[TUILine]:
    """Parses markdown text into styled TUILines with tables, code blocks, headings, lists."""
    raw_lines = text.splitlines()
    result: list[TUILine] = []
    i = 0
    n = len(raw_lines)

    in_code_block = False

    while i < n:
        line = raw_lines[i]
        stripped = line.strip()

        # 1. Code Fence (```)
        if stripped.startswith("```"):
            if not in_code_block:
                in_code_block = True
                code_lang = stripped[3:].strip()
                label = f" {code_lang} " if code_lang else " "
                border_w = max(10, min(max_width - 2, 76))
                dash_len = max(0, border_w - 2 - len(label))
                top = "┌─" + label + ("─" * dash_len) + "┐"
                result.append(TUILine(text=top[:border_w], tag="code_border"))
            else:
                in_code_block = False
                border_w = max(10, min(max_width - 2, 76))
                bot = "└" + ("─" * (border_w - 2)) + "┘"
                result.append(TUILine(text=bot[:border_w], tag="code_border"))
            i += 1
            continue

        if in_code_block:
            result.append(TUILine(text=f"│ {line}", tag="code"))
            i += 1
            continue

        # 2. Markdown Table Detection
        if (
            stripped.startswith("|")
            and stripped.endswith("|")
            and (i + 1 < n)
            and _is_table_separator(raw_lines[i + 1])
        ):
            headers = _parse_table_row(line)
            i += 2
            data_rows: list[list[str]] = []
            while (
                i < n
                and raw_lines[i].strip().startswith("|")
                and raw_lines[i].strip().endswith("|")
            ):
                data_rows.append(_parse_table_row(raw_lines[i]))
                i += 1
            table_lines = render_markdown_table(headers, data_rows, max_width=max_width)
            result.extend(table_lines)
            continue

        # 3. Headings
        if stripped.startswith("#"):
            match = re.match(r"^(#{1,6})\s+(.*)$", stripped)
            if match:
                level = len(match.group(1))
                h_text = match.group(2).strip()
                clean_h = _clean_markdown_inline(h_text)
                if level == 1:
                    result.append(TUILine(text=clean_h.upper(), tag="heading"))
                else:
                    result.append(TUILine(text=clean_h, tag="heading"))
                i += 1
                continue

        # 4. Horizontal Rule
        if stripped in ("---", "***", "___") or bool(re.match(r"^[-*_]{3,}$", stripped)):
            hr_w = max(10, min(max_width - 2, 76))
            result.append(TUILine(text="─" * hr_w, tag="dim"))
            i += 1
            continue

        # 5. Blockquote
        if stripped.startswith(">"):
            quote_text = stripped[1:].strip()
            result.append(TUILine(text=f"  │ {quote_text}", tag="blockquote"))
            i += 1
            continue

        # 6. Unordered List (- item or * item)
        if re.match(r"^[-*+]\s+", stripped):
            item_text = re.sub(r"^[-*+]\s+", "", stripped)
            result.append(TUILine(text=f"  • {item_text}", tag="agent"))
            i += 1
            continue

        # 7. Ordered List (1. item)
        list_match = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if list_match:
            num = list_match.group(1)
            item_text = list_match.group(2)
            result.append(TUILine(text=f"  {num}. {item_text}", tag="agent"))
            i += 1
            continue

        # 8. Standard Prose
        result.append(TUILine(text=line, tag="agent"))
        i += 1

    return result


@dataclass
class TUILine:
    text: str
    tag: str  # "user", "thought", "action", "error", "agent", "system", "dim", "heading", "table_border", "table_header", "table_row", "code_border", "code", "blockquote"


class TUIState:
    """Headless state manager for TUI transcript, scrolling, and token metrics.

    Separating state from curses rendering allows comprehensive unit testing
    without requiring an interactive terminal session during pytest.
    """

    def __init__(self, title: str = "microharness"):
        self._lock = threading.RLock()
        self.title = title
        self.lines: list[TUILine] = []
        self.scroll_offset: int = 0
        self.input_buffer: str = ""
        self.cursor_pos: int = 0
        self._goal_column: int | None = None
        self.status_tokens: int = 0
        self.max_tokens: int = 0
        self.usage_pct: float = 0.0
        self.cache_hit_pct: float = 0.0
        self.messages_count: int = 0
        self.model_name: str = ""
        self.provider_name: str = ""
        self.cache_ttl: str = ""
        self.reasoning: str = ""
        self.permission_mode: str = ""
        self.cwd: str = ""
        self.git_branch: str = ""
        self.command_catalog: list[tuple[str, str]] = command_catalog()
        self.custom_commands: dict[str, Any] = {}
        self.skills: dict[str, Any] = {}
        self.subagents: dict[str, Any] = {}
        self.available_models: list[dict[str, Any]] = []
        self.available_sessions: list[dict[str, Any]] = []
        self.available_providers: list[dict[str, Any]] = []
        self.workspace_files: list[str] = []
        self.pending_images: list[tuple[ContentPart, str]] = []
        self.selected_command_idx: int = 0
        self.turn_active: bool = False
        self.spinner_frame: int = 0
        self.spinner_elapsed: float = 0.0
        self._stream_active: bool = False
        self._stream_reasoning: str = ""
        self._stream_text: str = ""
        self._stream_tool_calls: dict[int, tuple[str, int]] = {}

    def advance_spinner(self, elapsed: float) -> None:
        """Advances the spinner frame once per whole elapsed interval."""
        self.spinner_elapsed += elapsed
        while self.spinner_elapsed >= SPINNER_INTERVAL:
            self.spinner_elapsed -= SPINNER_INTERVAL
            self.spinner_frame = (self.spinner_frame + 1) % len(SPINNER_FRAMES)

    def spinner_char(self) -> str:
        """The glyph of the current spinner frame."""
        return SPINNER_FRAMES[self.spinner_frame % len(SPINNER_FRAMES)]

    def set_available_models(self, models: list[dict[str, Any]]) -> None:
        """Loads available models for /model autocomplete."""
        self.available_models = list(models)

    def set_available_sessions(self, sessions: list[dict[str, Any]]) -> None:
        """Loads available previous sessions for /resume autocomplete."""
        self.available_sessions = list(sessions)

    def set_available_providers(self, providers: list[dict[str, Any]]) -> None:
        """Loads available providers and auth statuses for /login and /logout autocomplete."""
        self.available_providers = list(providers)

    def set_workspace_files(self, files: list[str]) -> None:
        """Loads workspace relative file paths for @ file tagging and autocomplete."""
        self.workspace_files = list(files)

    def add_pending_image(self, image_part: ContentPart, label: str = "image") -> None:
        """Queues a validated image part to attach to the next submitted user message."""
        with self._lock:
            self.pending_images.append((image_part, label))

    def clear_pending_images(self) -> int:
        """Clears queued images and returns how many were removed."""
        with self._lock:
            count = len(self.pending_images)
            self.pending_images.clear()
            return count

    def _rebuild_command_catalog(self) -> None:
        """Rebuilds the catalog with built-in commands, custom commands, and direct skills."""
        catalog = command_catalog()
        for cmd_name, cmd_info in sorted(self.custom_commands.items()):
            scope = getattr(cmd_info, "scope", "")
            desc = f"Custom command [{scope}]" if scope else f"Custom command: /{cmd_name}"
            catalog.append((f"/{cmd_name}", desc))

        existing_cmds = {cmd.lower() for cmd, _ in catalog}
        for s_name, s_info in sorted(self.skills.items()):
            slash_skill = f"/{s_name}"
            if slash_skill.lower() not in existing_cmds:
                summary = getattr(s_info, "summary", s_name)
                scope = getattr(s_info, "scope", "project")
                catalog.append((slash_skill, f"Skill [{scope}] {summary}"))
                existing_cmds.add(slash_skill.lower())

        self.command_catalog = catalog

    def set_custom_commands(self, custom_commands: dict[str, Any]) -> None:
        """Loads custom workspace commands into the auto-completion catalog."""
        self.custom_commands = dict(custom_commands)
        self._rebuild_command_catalog()

    def set_skills(self, skills: dict[str, Any]) -> None:
        """Loads discovered skills into the auto-completion catalog."""
        self.skills = dict(skills)
        self._rebuild_command_catalog()

    def set_subagents(self, subagents: dict[str, Any]) -> None:
        """Loads discovered subagents for /agent autocomplete."""
        self.subagents = dict(subagents)

    def get_current_file_tag_query(self) -> tuple[int, str] | None:
        """Detects if cursor is currently inside or right after an @file tag token.

        Returns (tag_start_idx, query) where tag_start_idx is the index of '@'.
        Returns None if not currently typing an @ tag.
        """
        pos = (
            min(self.cursor_pos, len(self.input_buffer))
            if self.cursor_pos >= 0
            else len(self.input_buffer)
        )
        sub = self.input_buffer[:pos]
        m = re.search(r"(?:^|\s)@([^\s]*)$", sub)
        if not m:
            return None
        full_match = m.group(0)
        at_offset = full_match.find("@")
        at_idx = m.start() + at_offset
        query = m.group(1)
        return (at_idx, query)

    def get_matching_file_tags(self) -> list[tuple[str, str]]:
        """Filters workspace files matching current @file tag query."""
        tag_info = self.get_current_file_tag_query()
        if tag_info is None:
            return []
        _, query = tag_info
        q = query.lower()

        prefix_matches: list[str] = []
        substring_matches: list[str] = []
        for f in self.workspace_files:
            f_low = f.lower()
            fname = os.path.basename(f).lower()
            if not q:
                prefix_matches.append(f)
            elif f_low.startswith(q) or fname.startswith(q):
                prefix_matches.append(f)
            elif q in f_low:
                substring_matches.append(f)

        ranked = prefix_matches + substring_matches
        return [(f"@{f}", "[image]" if is_image_file_path(f) else "[file]") for f in ranked[:30]]

    def complete_selected_file_tag(self) -> str | None:
        """Completes the currently selected @file tag into input_buffer with a trailing space."""
        tag_info = self.get_current_file_tag_query()
        if tag_info is None:
            return None
        matches = self.get_matching_file_tags()
        if not matches:
            return None
        idx = max(0, min(self.selected_command_idx, len(matches) - 1))
        chosen_tag, _ = matches[idx]  # e.g. "@core/tui.py"
        at_idx, query = tag_info
        before = self.input_buffer[:at_idx]
        after = self.input_buffer[at_idx + 1 + len(query) :]
        self.input_buffer = f"{before}{chosen_tag} {after}"
        self.cursor_pos = len(before) + len(chosen_tag) + 1
        self.selected_command_idx = 0
        self._reset_goal_column()
        return chosen_tag

    def get_matching_commands(self) -> list[tuple[str, str]]:
        """Filters command catalog matching current slash-command prefix in input buffer."""
        buf = self.input_buffer.lstrip().lower()
        if not buf.startswith("/"):
            return []

        # An argument-taking command lists its own values instead of the catalog.
        subcommand = active_subcommand(buf)
        if subcommand is None:
            if " " in buf:
                return []
            return [
                (cmd, desc) for cmd, desc in self.command_catalog if cmd.lower().startswith(buf)
            ]

        kind, sub = subcommand
        _spellings, _title, hint = SUBCOMMAND_MENUS[kind]
        prefix = buf.split(" ", 1)[0]
        rows: list[tuple[str, str]] = []
        if sub is None:
            rows.append((prefix, hint))
        rows += [(f"{prefix} {name}", desc) for name, desc in self._subcommand_values(kind, sub)]
        return rows

    def _subcommand_values(self, kind: str, sub: str | None) -> list[tuple[str, str]]:
        """The ``(name, description)`` values a value menu can offer."""
        if kind == "reasoning":
            levels = [
                ("off", "Disable model reasoning/thinking"),
                ("low", "Low reasoning effort"),
                ("medium", "Medium reasoning effort"),
                ("high", "High reasoning effort"),
                ("xhigh", "Extra high reasoning effort"),
                ("max", "Maximum reasoning effort"),
            ]
            return [
                (val, desc)
                for val, desc in levels
                if not sub or val.lower().startswith(sub.lower())
            ]
        if kind == "skill":
            return [
                (name, f"[{getattr(info, 'scope', 'project')}] {getattr(info, 'summary', name)}")
                for name, info in sorted(self.skills.items())
                if not sub or name.lower().startswith(sub)
            ]
        if kind == "agent":
            return [
                (name, format_subagent_desc(info))
                for name, info in sorted(self.subagents.items())
                if not sub or name.lower().startswith(sub.lower())
            ]
        if kind == "model":
            return [
                (model.get("name", ""), format_model_desc(model))
                for model in self.available_models
                if not sub
                or model.get("name", "").lower().startswith(sub)
                or (model.get("model") or "").lower().startswith(sub)
            ]
        if kind == "login":
            return [
                (p.get("provider", ""), f"[{p.get('effective_source', 'not configured')}]")
                for p in self.available_providers
                if not sub or p.get("provider", "").lower().startswith(sub.lower())
            ]
        if kind == "logout":
            return [
                (
                    p.get("provider", ""),
                    f"[auth.json: {p.get('auth_json_masked') or '****'}]",
                )
                for p in self.available_providers
                if p.get("has_auth_json")
                and (not sub or p.get("provider", "").lower().startswith(sub.lower()))
            ]
        if kind == "mode":
            modes = [
                ("auto", "Run tools without prompting (default)"),
                ("ask", "Confirm file writes/edits and bash commands"),
                ("read-only", "Allow reads only; block writes and mutating bash"),
            ]
            return [
                (val, desc) for val, desc in modes if not sub or val.lower().startswith(sub.lower())
            ]
        return [
            (session.get("run_id", ""), format_session_desc(session, preview_limit=35))
            for session in self.available_sessions
            if not sub or session.get("run_id", "").lower().startswith(sub)
        ]

    def select_next_command(self) -> None:
        file_matches = self.get_matching_file_tags()
        if file_matches:
            self.selected_command_idx = (self.selected_command_idx + 1) % len(file_matches)
            return
        matches = self.get_matching_commands()
        if matches:
            self.selected_command_idx = (self.selected_command_idx + 1) % len(matches)

    def select_prev_command(self) -> None:
        file_matches = self.get_matching_file_tags()
        if file_matches:
            self.selected_command_idx = (self.selected_command_idx - 1) % len(file_matches)
            return
        matches = self.get_matching_commands()
        if matches:
            self.selected_command_idx = (self.selected_command_idx - 1) % len(matches)

    def complete_selected_command(self) -> str | None:
        matches = self.get_matching_commands()
        if not matches:
            return None
        idx = max(0, min(self.selected_command_idx, len(matches) - 1))
        chosen_cmd, _ = matches[idx]
        self.input_buffer = chosen_cmd
        self.cursor_pos = len(self.input_buffer)
        self.selected_command_idx = 0
        self._reset_goal_column()
        return chosen_cmd

    def add_user(self, text: str) -> None:
        with self._lock:
            if self.lines and self.lines[-1].text != "":
                self.lines.append(TUILine(text="", tag="dim"))
            lines = text.splitlines() or [""]
            for i, line in enumerate(lines):
                prefix = "> " if i == 0 else "  "
                self.lines.append(TUILine(text=f"{prefix}{line}", tag="user"))
            self.scroll_offset = 0

    def add_thought(self, text: str) -> None:
        with self._lock:
            self.lines.append(TUILine(text=f"Thinking: {text}", tag="thought"))
            self.scroll_offset = 0

    def add_action(self, text: str) -> None:
        with self._lock:
            self.lines.append(TUILine(text=text, tag="action"))
            self.scroll_offset = 0

    def add_error(self, text: str) -> None:
        with self._lock:
            self.lines.append(TUILine(text=f"error: {text}", tag="error"))
            self.scroll_offset = 0

    def add_agent(self, text: str, max_width: int = 80) -> None:
        with self._lock:
            self.lines.append(TUILine(text="", tag="dim"))
            parsed = parse_markdown_to_tui_lines(text, max_width=max_width)
            self.lines.extend(parsed)
            self.lines.append(TUILine(text="", tag="dim"))
            self.scroll_offset = 0

    def add_system(self, text: str) -> None:
        with self._lock:
            for line in text.splitlines():
                self.lines.append(TUILine(text=line, tag="system"))
            self.scroll_offset = 0

    def begin_stream(self) -> None:
        """Clears ephemeral stream buffers and marks live streaming active."""
        with self._lock:
            self._stream_active = True
            self._stream_reasoning = ""
            self._stream_text = ""
            self._stream_tool_calls = {}
            self.scroll_offset = 0

    def append_stream_reasoning(self, delta: str) -> None:
        """Appends an incremental reasoning delta to the live stream preview."""
        if not delta:
            return
        with self._lock:
            self._stream_active = True
            self._stream_reasoning += delta

    def append_stream_text(self, delta: str) -> None:
        """Appends an incremental assistant text delta to the live stream preview."""
        if not delta:
            return
        with self._lock:
            self._stream_active = True
            self._stream_text += delta

    def update_stream_tool(self, index: int, name: str | None, args_delta_len: int = 0) -> None:
        """Tracks live progress of a streaming tool-call argument payload."""
        with self._lock:
            self._stream_active = True
            prev_name, prev_chars = self._stream_tool_calls.get(index, ("", 0))
            resolved_name = name or prev_name or f"tool#{index + 1}"
            self._stream_tool_calls[index] = (
                resolved_name,
                prev_chars + max(0, args_delta_len),
            )

    def end_stream(self) -> None:
        """Clears ephemeral stream buffers once the final step transcript renders."""
        with self._lock:
            self._stream_active = False
            self._stream_reasoning = ""
            self._stream_text = ""
            self._stream_tool_calls = {}

    def _build_stream_lines_locked(self) -> list[TUILine]:
        """Builds ephemeral transcript lines for the active stream (caller holds _lock)."""
        lines: list[TUILine] = []
        if self._stream_reasoning.strip():
            non_empty = [ln.strip() for ln in self._stream_reasoning.splitlines() if ln.strip()]
            latest = non_empty[-1] if non_empty else self._stream_reasoning.strip()
            if len(latest) > 100:
                latest = "…" + latest[-99:]
            lines.append(TUILine(text=f"Thinking: {latest}", tag="thought"))
        if self._stream_text:
            lines.append(TUILine(text="", tag="dim"))
            for raw_line in self._stream_text.split("\n"):
                lines.append(TUILine(text=raw_line, tag="agent"))
        if self._stream_tool_calls:
            for _idx, (name, arg_chars) in sorted(self._stream_tool_calls.items()):
                suffix = f" ({arg_chars} chars)" if arg_chars > 0 else ""
                lines.append(TUILine(text=f"Preparing {name}…{suffix}", tag="thought"))
        return lines

    def update_status(
        self, stats: dict[str, Any], cache_stats: dict[str, Any] | None = None
    ) -> None:
        with self._lock:
            self.status_tokens = int(stats.get("estimated_tokens") or 0)
            self.max_tokens = int(stats.get("max_estimated_tokens") or 0)
            self.usage_pct = float(stats.get("usage_pct") or 0.0)
            self.messages_count = int(stats.get("total_messages") or 0)
            if cache_stats:
                self.cache_hit_pct = float(cache_stats.get("cache_hit_rate_pct") or 0.0)

    def scroll_up(self, n: int = 3) -> None:
        with self._lock:
            self.scroll_offset += n

    def scroll_down(self, n: int = 3) -> None:
        with self._lock:
            self.scroll_offset = max(0, self.scroll_offset - n)

    def get_wrapped_lines(self, width: int) -> list[tuple[str, str]]:
        """Wraps transcript lines to fit the specified column width."""
        with self._lock:
            lines_snapshot = list(self.lines)
            if self._stream_active:
                lines_snapshot.extend(self._build_stream_lines_locked())
        wrapped: list[tuple[str, str]] = []
        eff_width = max(10, width - 3)

        for line_item in lines_snapshot:
            if not line_item.text:
                wrapped.append(("", line_item.tag))
            elif line_item.tag in (
                "table_border",
                "table_header",
                "table_row",
                "code_border",
                "code",
            ):
                # Preserve formatted table and code lines without re-wrapping
                wrapped.append((line_item.text[:eff_width], line_item.tag))
            else:
                indent = "  " if line_item.tag == "user" and line_item.text.startswith("> ") else ""
                chunks = textwrap.wrap(
                    line_item.text,
                    width=eff_width,
                    replace_whitespace=False,
                    drop_whitespace=False,
                    subsequent_indent=indent,
                )
                if not chunks:
                    wrapped.append(("", line_item.tag))
                else:
                    for chunk in chunks:
                        wrapped.append((chunk, line_item.tag))

        return wrapped

    def get_visible_slice_with_meta(
        self, height: int, width: int
    ) -> tuple[list[tuple[str, str]], int, int]:
        """Returns ``(visible_lines, total_wrapped_lines, clamped_scroll_offset)``."""
        wrapped = self.get_wrapped_lines(width)
        total = len(wrapped)
        with self._lock:
            if total <= height:
                self.scroll_offset = 0
                return wrapped, total, 0

            max_scroll = max(0, total - height)
            actual_scroll = min(self.scroll_offset, max_scroll)
            self.scroll_offset = actual_scroll
            end_idx = total - actual_scroll
            start_idx = max(0, end_idx - height)
            return wrapped[start_idx:end_idx], total, actual_scroll

    def get_visible_slice(self, height: int, width: int) -> list[tuple[str, str]]:
        """Calculates visible lines based on height and current scroll offset."""
        visible, _total, _scroll = self.get_visible_slice_with_meta(height, width)
        return visible

    def handle_input_char(self, char_str: str) -> None:
        """Inserts character into input buffer at cursor position."""
        pos = min(self.cursor_pos, len(self.input_buffer))
        self.input_buffer = self.input_buffer[:pos] + char_str + self.input_buffer[pos:]
        self.cursor_pos = pos + len(char_str)
        self.selected_command_idx = 0
        self._reset_goal_column()

    def handle_newline(self) -> None:
        """Inserts a newline character at cursor position for multiline editing."""
        pos = min(self.cursor_pos, len(self.input_buffer))
        self.input_buffer = self.input_buffer[:pos] + "\n" + self.input_buffer[pos:]
        self.cursor_pos = pos + 1
        self.selected_command_idx = 0
        self._reset_goal_column()

    def handle_backspace(self) -> None:
        """Removes the character before cursor position from input buffer."""
        if self.input_buffer and self.cursor_pos > 0:
            pos = min(self.cursor_pos, len(self.input_buffer))
            self.input_buffer = self.input_buffer[: pos - 1] + self.input_buffer[pos:]
            self.cursor_pos = max(0, pos - 1)
        self.selected_command_idx = 0
        self._reset_goal_column()

    def _clamp_cursor(self) -> None:
        """Clamps a stale cursor position to the length of the current input buffer."""
        self.cursor_pos = max(0, min(self.cursor_pos, len(self.input_buffer)))

    def _reset_goal_column(self) -> None:
        """Forgets the column vertical moves aim at, so the next one starts from the caret."""
        self._goal_column = None

    def move_cursor_left(self) -> None:
        """Moves the cursor one character to the left, never before the start of the buffer."""
        self._clamp_cursor()
        self.cursor_pos = max(0, self.cursor_pos - 1)
        self._reset_goal_column()

    def move_cursor_right(self) -> None:
        """Moves the cursor one character to the right, never past the end of the buffer."""
        self._clamp_cursor()
        self.cursor_pos = min(len(self.input_buffer), self.cursor_pos + 1)
        self._reset_goal_column()

    def move_cursor_home(self) -> None:
        """Moves the cursor to the start of the line it is on."""
        self._clamp_cursor()
        before = self.input_buffer[: self.cursor_pos]
        self.cursor_pos = before.rfind("\n") + 1
        self._reset_goal_column()

    def move_cursor_end(self) -> None:
        """Moves the cursor to the end of the line it is on."""
        self._clamp_cursor()
        after = self.input_buffer[self.cursor_pos :]
        newline = after.find("\n")
        self.cursor_pos = len(self.input_buffer) if newline < 0 else self.cursor_pos + newline
        self._reset_goal_column()

    def move_cursor_up(self) -> None:
        """Moves the caret to the line above, aiming at the goal column."""
        self._move_cursor_vertically(-1)

    def move_cursor_down(self) -> None:
        """Moves the caret to the line below, aiming at the goal column."""
        self._move_cursor_vertically(1)

    def _move_cursor_vertically(self, delta: int) -> None:
        """Moves the caret one line up or down, keeping the column it aims at."""
        self._clamp_cursor()
        lines = self.input_buffer.split("\n")
        before = self.input_buffer[: self.cursor_pos]
        target = before.count("\n") + delta
        if target < 0 or target >= len(lines):
            return
        if self._goal_column is None:
            self._goal_column = len(before.split("\n")[-1])
        column = min(self._goal_column, len(lines[target]))
        self.cursor_pos = self._line_start(lines, target) + column

    def _line_start(self, lines: list[str], index: int) -> int:
        """Returns the offset where the given line of the input buffer starts."""
        return sum(len(line) + 1 for line in lines[:index])

    def delete_forward(self) -> None:
        """Removes the character at the cursor position from the input buffer."""
        self._clamp_cursor()
        pos = self.cursor_pos
        if pos < len(self.input_buffer):
            self.input_buffer = self.input_buffer[:pos] + self.input_buffer[pos + 1 :]
        self.selected_command_idx = 0
        self._reset_goal_column()

    def truncate_input(self, length: int) -> None:
        """Cuts the input buffer to the given length and places the caret at its end."""
        self.input_buffer = self.input_buffer[:length]
        self.cursor_pos = min(length, len(self.input_buffer))
        self.selected_command_idx = 0
        self._reset_goal_column()

    def clear_input(self) -> str:
        """Clears and returns the current input buffer."""
        val = self.input_buffer.strip()
        self.input_buffer = ""
        self.cursor_pos = 0
        self.selected_command_idx = 0
        self._reset_goal_column()
        return val


# Terminals that report shifted number-row keys with a modifier need the
# character the unshifted key would not produce.
SHIFTED_NUMBER_KEYS: dict[int, str] = {
    49: "!",
    50: "@",
    51: "#",
    52: "$",
    53: "%",
    54: "^",
    55: "&",
    56: "*",
    57: "(",
    48: ")",
}

# The two encodings a terminal may use for a modified key, each with the capture
# group holding the codepoint and the group holding the modifier.
#   CSI-u:          \x1b[<code>;<modifiers>u
#   modifyOtherKeys: \x1b[27;<modifiers>;<code>~
KEY_SEQUENCE_PATTERNS: tuple[tuple[re.Pattern[str], int, int], ...] = (
    (re.compile(r"^\x1b\[(\d+)(?:;(\d+))?u$"), 0, 1),
    (re.compile(r"^\x1b\[27;(\d+);(\d+)~$"), 1, 0),
)

SHIFTED_MODIFIERS = (2, 3)


def _parse_key_sequence(seq: str) -> tuple[int, int] | None:
    """Extracts ``(codepoint, modifier)`` from a recognized key sequence."""
    for pattern, code_group, modifier_group in KEY_SEQUENCE_PATTERNS:
        if match := pattern.match(seq):
            groups = match.groups()
            return int(groups[code_group]), int(groups[modifier_group] or 1)
    return None


def _character_for(code: int, modifier: int) -> str | None:
    """Maps a decoded key to a character, or ``None`` when it produces none."""
    if code == 13:
        return None  # Enter / Shift-Enter are handled as navigation, not text
    if code == 64:
        return "@"  # terminals disagree on whether Shift+2 arrives as 50 or 64
    if modifier in SHIFTED_MODIFIERS and code in SHIFTED_NUMBER_KEYS:
        return SHIFTED_NUMBER_KEYS[code]
    if 32 <= code <= 126:
        return chr(code)
    return None


# Transcript tags whose lines are drawn segment by segment for inline styling.
INLINE_MARKUP_TAGS = ("agent", "user", "blockquote", "table_row")
AGENT_BLOCK_TAGS = (
    "agent",
    "heading",
    "table_border",
    "table_header",
    "table_row",
    "code_border",
    "code",
    "blockquote",
)
SURFACE_BG_TAGS = ("user", "action", "error", "code_border", "code")


def _safe(write: Any, *args: Any) -> None:
    """Writes to a curses window, ignoring writes that land outside it.

    Drawing right up to the screen edge is normal, and curses reports it as an
    error rather than clipping, so the failure is expected and not worth
    interrupting a repaint for.
    """
    try:
        write(*args)
    except curses.error:
        pass


@dataclass(frozen=True)
class ScreenLayout:
    """Row positions for one frame, derived from the terminal height and input size."""

    input_lines: int
    input_box_height: int
    input_start_row: int
    telemetry_row: int
    path_row: int
    separator_row: int


def _set_nodelay(window: Any, enabled: bool) -> None:
    """Switches a curses window between blocking reads and polling reads."""
    try:
        window.nodelay(enabled)
    except curses.error:
        pass


def _mouse_wheel_up_mask() -> int:
    """Bitmask of curses wheel-up flags supported by the current build."""
    return (
        getattr(curses, "BUTTON4_PRESSED", 0)
        | getattr(curses, "BUTTON4_CLICKED", 0)
        | getattr(curses, "BUTTON4_DOUBLE_CLICKED", 0)
        | getattr(curses, "BUTTON4_TRIPLE_CLICKED", 0)
    )


def _mouse_wheel_down_mask() -> int:
    """Bitmask of curses wheel-down flags supported by the current build."""
    return (
        getattr(curses, "BUTTON5_PRESSED", 0)
        | getattr(curses, "BUTTON5_CLICKED", 0)
        | getattr(curses, "BUTTON5_DOUBLE_CLICKED", 0)
        | getattr(curses, "BUTTON5_TRIPLE_CLICKED", 0)
    )


def _mouse_left_click_mask() -> int:
    """Bitmask of curses left-button press/click flags."""
    return (
        getattr(curses, "BUTTON1_PRESSED", 0)
        | getattr(curses, "BUTTON1_CLICKED", 0)
        | getattr(curses, "BUTTON1_DOUBLE_CLICKED", 0)
        | getattr(curses, "BUTTON1_TRIPLE_CLICKED", 0)
    )


def _get_kmous_prefix() -> str:
    """Returns the terminfo mouse introducer prefix (SGR or X10), defaulting to X10."""
    try:
        raw = curses.tigetstr("kmous")
    except curses.error:
        return "\x1b[M"
    if isinstance(raw, bytes):
        decoded = raw.decode("latin-1", errors="ignore")
        if decoded in ("\x1b[<", "\x1b[M"):
            return decoded
    return "\x1b[M"


def _sgr_from_curses_mouse(mx: int, my: int, bstate: int) -> str:
    """Encodes a curses getmouse() result as an SGR mouse sequence."""
    if bstate & _mouse_wheel_up_mask():
        return f"\x1b[<64;{mx + 1};{my + 1}M"
    if bstate & _mouse_wheel_down_mask():
        return f"\x1b[<65;{mx + 1};{my + 1}M"
    if bstate & _mouse_left_click_mask():
        return f"\x1b[<0;{mx + 1};{my + 1}M"
    return f"\x1b[<3;{mx + 1};{my + 1}m"


def _read_pending(window: Any, timeout_ms: int | None = None) -> list[str]:
    """Reads the characters pending on a window, leaving its read timeout unchanged.

    A window left in blocking mode stops timing out, so a caller that polls for
    input must hand the timeout back or the screen stops repainting between
    keystrokes. Real ``curses.window`` objects do not expose ``gettimeout()``, so
    callers with a configured poll timeout pass ``timeout_ms`` as the fallback.
    """
    saved: int | None = None
    try:
        value = window.gettimeout()
        if isinstance(value, int):
            saved = value
    except (curses.error, AttributeError):
        saved = None
    if saved is None:
        saved = timeout_ms
    _set_nodelay(window, True)
    key_mouse = getattr(curses, "KEY_MOUSE", -1)
    try:
        chars: list[str] = []
        while True:
            try:
                value = window.get_wch()
            except (curses.error, EOFError, StopIteration):
                break
            if isinstance(value, int):
                if value == key_mouse:
                    try:
                        _, mx, my, _, bstate = curses.getmouse()
                        chars.append(_sgr_from_curses_mouse(mx, my, bstate))
                    except curses.error:
                        # ncurses matched kmous and left the payload bytes in the queue.
                        chars.append(_get_kmous_prefix())
                elif 0 <= value < 256:
                    chars.append(chr(value))
                # Ignore curses KEY_* codes >= 256 so they are never turned into bogus chars.
            else:
                chars.append(str(value))
        return chars
    finally:
        if saved is None or saved < 0:
            _set_nodelay(window, False)
        else:
            try:
                window.timeout(saved)
            except curses.error:
                pass


def _drain_escape_sequence(window: Any, timeout_ms: int | None = None) -> str:
    """Reads the remainder of an escape sequence without blocking.

    Returns the sequence text including its leading ESC. A bare Escape leaves
    nothing behind, which is how a lone keypress is told apart from CSI-u and
    modifyOtherKeys sequences that decode to ordinary characters.
    """
    return "\x1b" + "".join(_read_pending(window, timeout_ms=timeout_ms))


def _split_escape_events(seq: str) -> list[str]:
    """Splits a drained escape buffer into individual sequences and trailing characters.

    Rapid trackpad scrolling or key bursts can queue multiple escape sequences
    (e.g. concatenated SGR mouse wheel events) before ``_read_pending`` drains
    them; splitting keeps every event intact instead of dropping the burst.
    """
    events: list[str] = []
    pos = 0
    length = len(seq)
    while pos < length:
        if seq[pos] != "\x1b":
            events.append(seq[pos])
            pos += 1
            continue
        if (match := _SGR_MOUSE_TOKEN_RE.match(seq, pos)) is not None:
            events.append(match.group(0))
            pos = match.end()
            continue
        if (
            seq.startswith("\x1b[M", pos)
            and pos + 6 <= length
            and all(ord(c) >= 32 for c in seq[pos + 3 : pos + 6])
        ):
            events.append(seq[pos : pos + 6])
            pos += 6
            continue
        if (match := _CSI_TOKEN_RE.match(seq, pos)) is not None:
            events.append(match.group(0))
            pos = match.end()
            continue
        if (match := _SS3_TOKEN_RE.match(seq, pos)) is not None:
            events.append(match.group(0))
            pos = match.end()
            continue
        if pos + 1 < length and seq[pos + 1] != "\x1b":
            events.append(seq[pos : pos + 2])
            pos += 2
            continue
        events.append("\x1b")
        pos += 1
    return events


def _split_trailing_paste_prefix(text: str, *, in_paste: bool) -> tuple[str, str]:
    """Splits off a trailing incomplete bracketed-paste marker prefix for the next read."""
    prefixes = _PASTE_END_PREFIXES if in_paste else _PASTE_START_PREFIXES
    for prefix in prefixes:
        if text.endswith(prefix):
            return text[: -len(prefix)], prefix
    return text, ""


def _is_unbracketed_multiline_paste(text: str) -> bool:
    """True when a non-escape text burst contains non-newline content after a line break."""
    if not text or not all(ch in ("\t", "\r", "\n") or ch.isprintable() for ch in text):
        return False
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    nl = normalized.find("\n")
    return nl != -1 and any(ch != "\n" for ch in normalized[nl + 1 :])


def _write_terminal_control(sequence: str) -> None:
    """Best-effort write of a terminal control escape sequence to stdout."""
    try:
        sys.stdout.write(sequence)
        sys.stdout.flush()
    except OSError:
        pass


def _reset_key_reporting() -> None:
    """Restores normal key reporting so typing "Shift+2" reaches us as "@".

    Terminals left in modifyOtherKeys mode deliver shifted keys as escape
    sequences, which would turn ordinary typing into navigation.
    """
    _write_terminal_control("\x1b[>4;0m")


def decode_terminal_sequence(seq: str) -> str | None:
    """Decodes modifyOtherKeys or CSI-u key sequences into characters if applicable.

    For example, Shift+2 can be encoded as ``\x1b[27;2;50~`` or ``\x1b[50;2u``, which
    maps to ``@``.
    """
    if not isinstance(seq, str) or not seq.startswith("\x1b"):
        return None
    if (parsed := _parse_key_sequence(seq)) is None:
        return None
    return _character_for(*parsed)


class CursesTUI:
    """Curses terminal user interface with bottom-anchored chat and scrollable activity."""

    def __init__(self, state: TUIState, *, on_paste: Callable[[], None] | None = None):
        self.state = state
        self._on_paste = on_paste
        self.stdscr: Any = None
        self.has_colors = False
        self.has_extended_colors = False
        self._cancel_requested = False
        self._redraw_requested = False
        self._draw_lock = threading.Lock()
        self.worker_thread: threading.Thread | None = None
        self._last_frame_at: float = time.monotonic()
        self._secret_lock = threading.Lock()
        self._secret_prompt: str | None = None
        self._secret_buffer: str = ""
        self._secret_event: threading.Event | None = None
        self._secret_result: str | None = None
        self._confirm_lock = threading.Lock()
        self._confirm_prompt: str | None = None
        self._confirm_event: threading.Event | None = None
        self._confirm_result: bool = False
        self._last_screen_size: tuple[int, int] | None = None
        self._in_bracketed_paste: bool = False
        self._paste_last_was_cr: bool = False
        self._pending_escape: str = ""

    def request_redraw(self) -> None:
        """Schedules a thread-safe redraw for the next main loop iteration."""
        self._redraw_requested = True

    def request_secret(self, prompt: str) -> str | None:
        """Prompts for masked secret input in the TUI input bar from a worker thread."""
        if self.stdscr is None:
            return None
        event = threading.Event()
        with self._secret_lock:
            self._secret_prompt = prompt
            self._secret_buffer = ""
            self._secret_result = None
            self._secret_event = event
        self.request_redraw()
        event.wait()
        with self._secret_lock:
            result = self._secret_result
            self._secret_result = None
            self._secret_event = None
        return result

    def _finish_secret_prompt(self, value: str | None) -> None:
        with self._secret_lock:
            self._secret_result = value
            self._secret_prompt = None
            self._secret_buffer = ""
            event = self._secret_event
        if event is not None:
            event.set()

    def request_confirm(self, prompt: str) -> bool:
        """Prompts for a y/N confirmation in the TUI input bar from a worker thread."""
        if self.stdscr is None:
            return False
        event = threading.Event()
        with self._confirm_lock:
            self._confirm_prompt = prompt
            self._confirm_result = False
            self._confirm_event = event
        self.request_redraw()
        event.wait()
        with self._confirm_lock:
            result = self._confirm_result
            self._confirm_result = False
            self._confirm_event = None
        return result

    def _finish_confirm_prompt(self, value: bool) -> None:
        with self._confirm_lock:
            self._confirm_result = bool(value)
            self._confirm_prompt = None
            event = self._confirm_event
        if event is not None:
            event.set()

    def _init_colors(self) -> None:
        self.has_extended_colors = False
        try:
            if curses.has_colors():
                curses.start_color()
                curses.use_default_colors()
                curses.init_pair(1, curses.COLOR_CYAN, -1)  # User / Heading / Accent
                curses.init_pair(2, curses.COLOR_GREEN, -1)  # Action / Code
                curses.init_pair(3, curses.COLOR_YELLOW, -1)  # Tool / Thought
                curses.init_pair(4, curses.COLOR_RED, -1)  # Error
                curses.init_pair(5, curses.COLOR_BLUE, -1)  # Header / Brand
                curses.init_pair(6, curses.COLOR_WHITE, -1)  # Agent text
                self.has_colors = True
                colors = getattr(curses, "COLORS", 0)
                pairs = getattr(curses, "COLOR_PAIRS", 0)
                if (
                    isinstance(colors, int)
                    and isinstance(pairs, int)
                    and colors >= 256
                    and pairs >= 16
                ):
                    try:
                        curses.init_pair(7, 255, 237)  # User prompt surface
                        curses.init_pair(8, 81, 237)  # User prompt left accent bar
                        curses.init_pair(9, 114, 235)  # Tool action / code border surface
                        curses.init_pair(10, 78, 235)  # Tool action gutter glyph
                        curses.init_pair(11, 224, 52)  # Error surface
                        curses.init_pair(12, 203, 52)  # Error gutter glyph
                        curses.init_pair(13, 252, 235)  # Code block text surface
                        curses.init_pair(14, 245, -1)  # Muted system / turn divider
                        self.has_extended_colors = True
                    except curses.error:
                        self.has_extended_colors = False
        except curses.error:
            self.has_colors = False
            self.has_extended_colors = False

    def draw(self, stdscr: Any) -> None:
        """Draws the complete TUI screen: Header, Transcript, Status, and Bottom Input."""
        self._advance_spinner()
        if not stdscr:
            return
        with self._draw_lock:
            stdscr.erase()
            h, w = stdscr.getmaxyx()
            self._last_screen_size = (h, w)
            if h < 8 or w < 20:
                stdscr.addstr(0, 0, "Terminal window too small! Please resize.")
                stdscr.refresh()
                return

            self._draw_header(stdscr, w)
            layout = self._screen_layout(h)
            self._draw_transcript(stdscr, w, layout)
            self._draw_status(stdscr, w, layout)
            if self._secret_prompt is None and self._confirm_prompt is None:
                self._draw_autocomplete(stdscr, w, layout)
            self._draw_input(stdscr, w, layout)
            stdscr.refresh()

    def _advance_spinner(self) -> None:
        """Steps the spinner animation by the time elapsed since the last frame."""
        now = time.monotonic()
        elapsed = now - self._last_frame_at
        self._last_frame_at = now
        if self.state.turn_active:
            self.state.advance_spinner(elapsed)

    def _draw_header(self, stdscr: Any, w: int) -> None:
        """Draws the title bar and the rule beneath it."""
        _safe(stdscr.addstr, 0, 0, f" {self.state.title} "[: w - 1], curses.A_BOLD)
        _safe(stdscr.addstr, 1, 0, "─" * (w - 1), curses.A_DIM)

    def _screen_layout(self, height: int) -> "ScreenLayout":
        """Resolves the row each region occupies for the current input height."""
        input_lines = len(self.state.input_buffer.split("\n"))
        box_height = max(1, min(6, input_lines))
        input_start = height - box_height
        telemetry_row = input_start - 1
        path_row = telemetry_row - 1
        return ScreenLayout(
            input_lines=input_lines,
            input_box_height=box_height,
            input_start_row=input_start,
            telemetry_row=telemetry_row,
            path_row=path_row,
            separator_row=path_row - 1,
        )

    def _draw_transcript(self, stdscr: Any, w: int, layout: "ScreenLayout") -> None:
        """Draws the scrollable conversation area above the status cockpit."""
        height = max(1, layout.separator_row - 2)
        italic = getattr(curses, "A_ITALIC", 0) or curses.A_UNDERLINE
        visible, total, actual_scroll = self.state.get_visible_slice_with_meta(
            height=height, width=w
        )
        content_width = max(0, w - 2)
        for index, (text, tag) in enumerate(visible):
            row = 2 + index
            if row >= layout.separator_row:
                break
            prev_tag = visible[index - 1][1] if index > 0 else None
            next_tag = visible[index + 1][1] if index + 1 < len(visible) else None

            if tag == "dim" and not text:
                if next_tag == "user" and index > 0 and content_width > 2:
                    div_attr = self._extended_colored(14, curses.A_DIM)
                    _safe(stdscr.addstr, row, 2, "─" * (content_width - 1), div_attr)
                continue

            attr = self._tag_attribute(tag)
            if self.has_extended_colors and tag in SURFACE_BG_TAGS and content_width > 0:
                _safe(stdscr.addstr, row, 1, " " * content_width, attr)

            if gutter := self._gutter_marker(tag, text, prev_tag):
                glyph, g_attr = gutter
                _safe(stdscr.addstr, row, 0, glyph, g_attr)

            if tag in INLINE_MARKUP_TAGS:
                preserve_bg = self.has_extended_colors and tag == "user"
                self._draw_markup_row(stdscr, row, w, text, attr, italic, preserve_bg=preserve_bg)
            else:
                _safe(stdscr.addstr, row, 2, text[: max(0, w - 3)], attr)
        if total > height and height >= 2 and w >= 20:
            self._draw_scrollbar(stdscr, w, height, total, actual_scroll)

    def _gutter_marker(self, tag: str, text: str, prev_tag: str | None) -> tuple[str, int] | None:
        """Returns the left-gutter glyph and attribute separating transcript operations."""
        if tag == "user":
            attr = (
                self._extended_colored(8, curses.A_BOLD)
                if self.has_extended_colors
                else self._colored(1, curses.A_BOLD)
            )
            return ("▎", attr)
        if tag == "action":
            glyph = "↳" if text.lstrip().startswith("↳") else "▸"
            attr = (
                self._extended_colored(10, curses.A_BOLD)
                if self.has_extended_colors
                else self._colored(2, curses.A_BOLD)
            )
            return (glyph, attr)
        if tag == "thought":
            glyph = "◌" if prev_tag != "thought" else "┆"
            return (glyph, self._colored(3, curses.A_DIM))
        if tag == "error":
            attr = (
                self._extended_colored(12, curses.A_BOLD)
                if self.has_extended_colors
                else self._colored(4, curses.A_BOLD)
            )
            return ("✖", attr)
        if tag in ("agent", "heading") and text and prev_tag not in AGENT_BLOCK_TAGS:
            return ("◆", self._colored(1, curses.A_BOLD))
        if tag == "system" and text and prev_tag != "system":
            attr = (
                self._extended_colored(14, curses.A_DIM)
                if self.has_extended_colors
                else curses.A_DIM
            )
            return ("·", attr)
        return None

    def _draw_scrollbar(
        self, stdscr: Any, w: int, height: int, total: int, scroll_offset: int
    ) -> None:
        """Draws a thin scrollbar on the right edge when the transcript overflows."""
        max_scroll = max(1, total - height)
        thumb_size = min(height, max(1, round(height * height / total)))
        ratio = 1.0 - (min(scroll_offset, max_scroll) / max_scroll)
        thumb_start = round(ratio * (height - thumb_size))
        col = w - 1
        for offset in range(height):
            row = 2 + offset
            in_thumb = thumb_start <= offset < thumb_start + thumb_size
            glyph = "┃" if in_thumb else "│"
            attr = curses.A_NORMAL if in_thumb else curses.A_DIM
            _safe(stdscr.addstr, row, col, glyph, attr)

    def _tag_attribute(self, tag: str) -> int:
        """Curses attribute for a transcript line tag, falling back to normal."""
        if tag == "user":
            if self.has_extended_colors:
                return self._extended_colored(7, curses.A_BOLD)
            return self._colored(1, curses.A_BOLD)
        if tag == "heading":
            return self._colored(1, curses.A_BOLD)
        if tag == "table_header":
            return curses.A_BOLD
        if tag == "code_border":
            if self.has_extended_colors:
                return self._extended_colored(9, curses.A_DIM)
            return curses.A_DIM
        if tag == "system":
            if self.has_extended_colors:
                return self._extended_colored(14, curses.A_DIM)
            return curses.A_DIM
        if tag in ("table_border", "blockquote", "dim"):
            return curses.A_DIM
        if tag == "action":
            if self.has_extended_colors:
                return self._extended_colored(9, curses.A_NORMAL)
            return self._colored(2, curses.A_NORMAL)
        if tag == "thought":
            return self._colored(3, curses.A_DIM)
        if tag == "error":
            if self.has_extended_colors:
                return self._extended_colored(11, curses.A_BOLD)
            return self._colored(4, curses.A_BOLD)
        if tag == "code":
            if self.has_extended_colors:
                return self._extended_colored(13, curses.A_NORMAL)
            return self._colored(2, curses.A_NORMAL)
        if tag == "agent":
            return self._colored(6, curses.A_NORMAL)
        return curses.A_NORMAL

    def _colored(self, pair: int, fallback: int) -> int:
        """A color pair when colors are available, otherwise a plain attribute."""
        return curses.color_pair(pair) | fallback if self.has_colors else fallback

    def _extended_colored(self, pair: int, fallback: int) -> int:
        """An extended 256-color pair when available, otherwise a plain attribute."""
        return curses.color_pair(pair) | fallback if self.has_extended_colors else fallback

    def _draw_markup_row(
        self,
        stdscr: Any,
        row: int,
        w: int,
        text: str,
        attr: int,
        italic: int,
        *,
        preserve_bg: bool = False,
    ) -> None:
        """Draws one line segment by segment so inline styles survive."""
        col = 2
        for segment, style in parse_inline_segments(text):
            if col >= w - 1:
                break
            chunk = segment[: w - 1 - col]
            _safe(
                stdscr.addstr,
                row,
                col,
                chunk,
                self._styled(attr, style, italic, preserve_bg=preserve_bg),
            )
            col += len(chunk)

    def _styled(self, base: int, style: str, italic: int, *, preserve_bg: bool = False) -> int:
        """Applies an inline markdown style on top of a line's base attribute."""
        if style == "bold":
            return base | curses.A_BOLD
        if style == "italic":
            return base | italic
        if style == "bold_italic":
            return base | curses.A_BOLD | italic
        if style == "code":
            if preserve_bg:
                return base | curses.A_BOLD
            return self._colored(2, curses.A_BOLD)
        return base

    def _draw_status(self, stdscr: Any, w: int, layout: "ScreenLayout") -> None:
        """Draws the path line and the reverse-video telemetry bar."""
        _safe(stdscr.addstr, layout.separator_row, 0, "─" * (w - 1), curses.A_DIM)
        if path := self._path_label():
            _safe(stdscr.addstr, layout.path_row, 0, f" {path} "[: w - 1], curses.A_DIM)
        status = " " + " · ".join(self._status_parts()) + " "
        _safe(stdscr.addstr, layout.telemetry_row, 0, status[: w - 1], curses.A_REVERSE)

    def _path_label(self) -> str:
        """Workspace path with the git branch appended, when one is known."""
        if not self.state.cwd:
            return f"({self.state.git_branch})" if self.state.git_branch else ""
        if self.state.git_branch:
            return f"{self.state.cwd} ({self.state.git_branch})"
        return self.state.cwd

    def _status_parts(self) -> list[str]:
        """The telemetry fields shown in the status bar, in display order."""
        state = self.state
        parts: list[str] = []
        if state.turn_active:
            parts.append(f"{state.spinner_char()} running")
        model_label = self._model_label()
        if model_label:
            parts.append(model_label)
        if state.cache_ttl:
            parts.append(f"cache: {state.cache_ttl}")
        if state.reasoning:
            parts.append(f"reasoning: {state.reasoning}")
        if state.permission_mode and state.permission_mode != "auto":
            parts.append(f"mode: {state.permission_mode}")
        used_tok = format_compact_num(self.state.status_tokens)
        max_tok = format_compact_num(self.state.max_tokens)
        parts.append(f"context: {used_tok} / {max_tok} ({self.state.usage_pct:.1f}%)")
        if state.cache_hit_pct > 0:
            parts.append(f"cache hit: {state.cache_hit_pct:.1f}%")
        if state.pending_images:
            count = len(state.pending_images)
            parts.append(f"📎 {count} image" if count == 1 else f"📎 {count} images")
        if state.scroll_offset > 0:
            parts.append(f"[scrolled +{state.scroll_offset}]")
        if state.turn_active:
            parts.append("[Esc cancels after current step · Ctrl+C cancels now]")
        return parts

    def _model_label(self) -> str:
        """Provider-qualified model name, without repeating a provider already in the id."""
        state = self.state
        if state.provider_name and state.model_name:
            if state.model_name.lower().startswith(state.provider_name.lower() + "/"):
                return state.model_name
            return f"{state.provider_name}/{state.model_name}"
        return state.model_name or state.provider_name

    def _draw_autocomplete(self, stdscr: Any, w: int, layout: "ScreenLayout") -> None:
        """Draws the floating file/command menu above the input box."""
        file_matches = self.state.get_matching_file_tags()
        matches = file_matches or self.state.get_matching_commands()
        if not matches:
            return
        is_file_menu = bool(file_matches)
        subcommand = active_subcommand(self.state.input_buffer.lstrip().lower())
        menu_kind = None if is_file_menu else (subcommand[0] if subcommand else None)

        visible, selected = self._visible_menu_slice(matches, layout.separator_row)
        box_height = len(visible) + 4
        box_width = max(10, w - 1)
        top = max(1, layout.separator_row - box_height)
        idx = max(0, min(self.state.selected_command_idx, len(matches) - 1))
        selected_cmd = matches[idx][0]
        opens_submenu = (
            not is_file_menu
            and _is_subcommand_root(selected_cmd)
            and self.state.input_buffer.strip() != selected_cmd
        )
        try:
            self._draw_menu_frame(stdscr, top, box_width, box_height, menu_kind, is_file_menu)
            column_width = menu_column_width(menu_kind, box_width, is_file_menu)
            for row, (command, description) in enumerate(visible, start=1):
                self._draw_menu_row(
                    stdscr,
                    top + row,
                    box_width,
                    command,
                    description,
                    column_width,
                    row - 1 == selected,
                )
            self._draw_menu_footer(
                stdscr, top, box_width, box_height, len(visible), opens_submenu=opens_submenu
            )
        except curses.error:
            pass

    def _visible_menu_window(
        self, matches: list[tuple[str, str]], separator_row: int
    ) -> tuple[list[tuple[str, str]], int, int]:
        """Returns ``(visible_entries, selected_relative_idx, start_idx)`` for the menu."""
        limit = max(6, min(len(matches), max(6, separator_row - 6)))
        index = max(0, min(self.state.selected_command_idx, len(matches) - 1))
        if len(matches) <= limit:
            return matches, index, 0
        start = max(0, min(index - limit // 2, len(matches) - limit))
        return matches[start : start + limit], index - start, start

    def _visible_menu_slice(
        self, matches: list[tuple[str, str]], separator_row: int
    ) -> tuple[list[tuple[str, str]], int]:
        """Scrolls the match list around the selection to fit above the input box."""
        visible, selected, _start = self._visible_menu_window(matches, separator_row)
        return visible, selected

    def _menu_title(self, menu_kind: str | None, is_file_menu: bool) -> str:
        """Heading shown in the menu's top border."""
        if menu_kind is not None:
            return SUBCOMMAND_MENUS[menu_kind][1]
        return " Workspace Files " if is_file_menu else " Available Commands "

    def _draw_menu_frame(
        self, stdscr: Any, top: int, width: int, height: int, menu_kind: str | None, is_file: bool
    ) -> None:
        """Draws the menu's top border with its title."""
        title = self._menu_title(menu_kind, is_file)
        dash_count = max(0, width - 2 - len(title) - 2)
        stdscr.addstr(top, 0, ("┌─" + title + "─" * dash_count + "┐")[:width], curses.A_DIM)

    def _draw_menu_row(
        self,
        stdscr: Any,
        y: int,
        width: int,
        command: str,
        description: str,
        column_width: int,
        selected: bool,
    ) -> None:
        """Draws one menu entry between the box's vertical rules."""
        prefix = "  > " if selected else "    "
        content = f"{prefix}{command:<{column_width}} {description}"
        content = content[: width - 2].ljust(width - 2)
        attr = (
            (curses.color_pair(1) | curses.A_BOLD | curses.A_REVERSE)
            if (selected and self.has_colors)
            else (curses.A_REVERSE if selected else curses.A_NORMAL)
        )
        stdscr.addstr(y, 0, "│", curses.A_DIM)
        stdscr.addstr(y, 1, content, attr)
        stdscr.addstr(y, width - 1, "│", curses.A_DIM)

    def _draw_menu_footer(
        self,
        stdscr: Any,
        top: int,
        width: int,
        height: int,
        rows: int,
        *,
        opens_submenu: bool = False,
    ) -> None:
        """Draws the menu's separator, keyboard hint, and bottom border."""
        action_hint = "Enter: Open" if opens_submenu else "Enter: Select"
        tip = f"   Tab / ↑ / ↓: Navigate  ·  →: Complete  ·  {action_hint}  ·  Esc: Dismiss"
        separator_row = top + 1 + rows
        stdscr.addstr(separator_row, 0, ("├" + "─" * (width - 2) + "┤")[:width], curses.A_DIM)
        stdscr.addstr(separator_row + 1, 0, "│", curses.A_DIM)
        stdscr.addstr(separator_row + 1, 1, tip[: width - 2].ljust(width - 2), curses.A_DIM)
        stdscr.addstr(separator_row + 1, width - 1, "│", curses.A_DIM)
        stdscr.addstr(top + height - 1, 0, ("└" + "─" * (width - 2) + "┘")[:width], curses.A_DIM)

    def _caret_location(self) -> tuple[int, int]:
        """Returns the caret's line index and its column within that line."""
        pos = max(0, min(self.state.cursor_pos, len(self.state.input_buffer)))
        before = self.state.input_buffer[:pos]
        return before.count("\n"), len(before.split("\n")[-1])

    def _input_window_start(self, line: str, caret_column: int | None, available: int) -> int:
        """Returns the index of the first character of an input line that gets drawn."""
        tail_start = max(0, len(line) - available)
        if caret_column is None or caret_column >= tail_start:
            return tail_start
        return max(0, caret_column - available + 1)

    def _input_window_first_line(self, caret_line: int, layout: "ScreenLayout") -> int:
        """Returns the index of the first input line the box shows, keeping the caret in view."""
        box_height = layout.input_box_height
        last_start = max(0, layout.input_lines - box_height)
        return max(0, min(caret_line - box_height + 1, last_start))

    def _draw_input(self, stdscr: Any, w: int, layout: "ScreenLayout") -> None:
        """Draws the bottom-anchored prompt and places the cursor."""
        if self._confirm_prompt is not None:
            suffix = " [y/N] "
            max_prompt = max(4, w - len(suffix) - 2)
            raw_prompt = self._confirm_prompt
            if len(raw_prompt) > max_prompt:
                raw_prompt = raw_prompt[: max(1, max_prompt - 3)] + "..."
            label = f"{raw_prompt}{suffix}"
            y = layout.input_start_row
            try:
                stdscr.addstr(y, 0, label[: w - 1], curses.A_BOLD)
                stdscr.move(y, min(w - 1, len(label)))
            except curses.error:
                pass
            return

        if self._secret_prompt is not None:
            raw_prompt = self._secret_prompt
            max_prompt = max(4, w - 8)
            label = raw_prompt if len(raw_prompt) <= max_prompt else raw_prompt[:max_prompt]
            available = max(5, w - len(label) - 1)
            masked = "*" * len(self._secret_buffer)
            visible = masked[-available:] if len(masked) > available else masked
            y = layout.input_start_row
            try:
                stdscr.addstr(y, 0, label, curses.A_BOLD)
                stdscr.addstr(y, len(label), visible)
                stdscr.move(y, min(w - 1, len(label) + len(visible)))
            except curses.error:
                pass
            return

        prompt, continuation = "> ", "  "
        available = max(5, w - len(prompt) - 2)
        lines = self.state.input_buffer.split("\n")
        caret_line, caret_column = self._caret_location()
        first_line = self._input_window_first_line(caret_line, layout)

        try:
            for row in range(layout.input_box_height):
                index = first_line + row
                text = lines[index]
                label = prompt if index == 0 else continuation
                y = layout.input_start_row + row
                stdscr.addstr(y, 0, label, curses.A_BOLD if index == 0 else curses.A_DIM)
                start = self._input_window_start(
                    text, caret_column if index == caret_line else None, available
                )
                stdscr.addstr(y, len(label), text[start : start + available])
            if cursor := self._cursor_position(w, layout, available, len(prompt)):
                stdscr.move(*cursor)
        except curses.error:
            pass

    def _cursor_position(
        self, w: int, layout: "ScreenLayout", available: int, prompt_width: int
    ) -> tuple[int, int] | None:
        """Where the cursor sits, accounting for the tail of a scrolled input line."""
        line_index, column = self._caret_location()
        first_line = self._input_window_first_line(line_index, layout)
        if line_index < first_line:
            return None  # the cursor sits above the visible input box
        line_text = self.state.input_buffer.split("\n")[line_index]
        offset = self._input_window_start(line_text, column, available)
        return layout.input_start_row + (line_index - first_line), min(
            w - 1, prompt_width + max(0, column - offset)
        )

    def check_cancel_requested(self) -> bool:
        """Reports whether the user asked to cancel the running turn.

        The keyboard is read by the main thread only, which turns a pressed Esc
        into the cancel flag. Reading the window from the worker thread races
        with the main loop and leaves the screen unable to repaint.
        """
        if self._cancel_requested:
            self._cancel_requested = False
            return True
        return False

    def _complete_command_keeping_value_menu(self) -> None:
        """Completes the selected command, adding a space when it takes an argument.

        Leaving "/skill" alone would close the value menu the user just opened.
        """
        completed = self.state.complete_selected_command()
        if completed is None:
            return
        if _is_subcommand_root(completed):
            self.state.input_buffer = f"{completed} "
            self.state.cursor_pos = len(self.state.input_buffer)

    def _handle_secret_key(self, ch: str | int) -> bool:
        """Processes one keystroke while a masked secret prompt is active."""
        if ch == curses.KEY_RESIZE:
            if self.stdscr:
                self.stdscr.clear()
            return True
        if ch in ("\n", "\r", curses.KEY_ENTER, 10, 13):
            with self._secret_lock:
                value = self._secret_buffer
            self._finish_secret_prompt(value)
            return True
        if ch in (27, "\x1b"):
            self._finish_confirm_prompt(False)
            self._finish_secret_prompt(None)
            return True
        if ch in (curses.KEY_BACKSPACE, "\x7f", "\x08", 127):
            with self._secret_lock:
                if self._secret_buffer:
                    self._secret_buffer = self._secret_buffer[:-1]
            return True
        if isinstance(ch, str) and ch.isprintable():
            with self._secret_lock:
                self._secret_buffer += ch
            return True
        return True

    def _handle_confirm_key(self, ch: str | int) -> bool:
        """Processes one keystroke while a y/N confirmation prompt is active."""
        if ch == curses.KEY_RESIZE:
            if self.stdscr:
                self.stdscr.clear()
            return True
        if isinstance(ch, str) and ch.lower() == "y":
            self._finish_confirm_prompt(True)
            return True
        if (isinstance(ch, str) and ch.lower() == "n") or ch in (
            27,
            "\x1b",
            "\n",
            "\r",
            curses.KEY_ENTER,
            10,
            13,
        ):
            self._finish_confirm_prompt(False)
            return True
        return True

    def _default_clipboard_paste(self) -> None:
        """Pastes an image from the OS clipboard if present, else inserts clipboard text."""
        try:
            pasted = read_clipboard_image()
        except Exception as exc:
            self.state.add_error(f"Clipboard image rejected: {exc}")
            return

        if pasted is not None:
            part, label = pasted
            self.state.add_pending_image(part, label)
            self.state.add_system(
                f"🖼️  Pasted {describe_image_part(part)} ({label}) for next message."
            )
            return

        clip_text = read_clipboard_text()
        if clip_text:
            self._insert_pasted_text(clip_text, track_cr=False)
            return

        self.state.add_system(
            "ℹ️ No image or text found in clipboard (use /image <path> or @image.png)."
        )

    def _insert_pasted_text(self, text: str, *, track_cr: bool = True) -> None:
        """Normalizes pasted text and inserts it without triggering submit or key bindings."""
        if not text or self._confirm_prompt is not None:
            return
        if self._secret_prompt is not None:
            secret_chars = "".join(c for c in text if c not in ("\r", "\n") and c.isprintable())
            if secret_chars:
                with self._secret_lock:
                    self._secret_buffer += secret_chars
            return
        if track_cr and self._paste_last_was_cr and text.startswith("\n"):
            text = text[1:]
        if track_cr:
            self._paste_last_was_cr = bool(text) and text.endswith("\r")
        if not text:
            return
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        parts: list[str] = []
        for ch in normalized:
            if ch == "\t":
                parts.append("    ")
            elif ch == "\n" or ch.isprintable():
                parts.append(ch)
        cleaned = "".join(parts)
        if cleaned:
            self.state.handle_input_char(cleaned)

    def _screen_size(self) -> tuple[int, int] | None:
        """Returns ``(height, width)`` from the live window or last drawn frame."""
        if self.stdscr is not None:
            try:
                h, w = self.stdscr.getmaxyx()
                if isinstance(h, int) and isinstance(w, int) and h >= 8 and w >= 20:
                    return h, w
            except (curses.error, TypeError, ValueError):
                pass
        if self._last_screen_size is not None:
            h, w = self._last_screen_size
            if h >= 8 and w >= 20:
                return h, w
        return None

    def _handle_mouse_click(self, x: int, y: int, on_user_submit: Callable[[str], None]) -> bool:
        """Handles a left mouse click on an open menu row or inside the input box.

        Returns False only if a double/repeat click submits ``/exit`` or ``/quit``.
        """
        if self._confirm_prompt is not None or self._secret_prompt is not None:
            return True
        size = self._screen_size()
        if size is None:
            return True
        h, w = size
        layout = self._screen_layout(h)

        file_matches = self.state.get_matching_file_tags()
        cmd_matches = [] if file_matches else self.state.get_matching_commands()
        matches = file_matches or cmd_matches
        if matches:
            visible, _selected, start = self._visible_menu_window(matches, layout.separator_row)
            box_height = len(visible) + 4
            box_width = max(10, w - 1)
            top = max(1, layout.separator_row - box_height)
            if 0 <= x < box_width and top + 1 <= y <= top + len(visible):
                clicked_idx = start + (y - (top + 1))
                self.state.selected_command_idx = clicked_idx
                if file_matches:
                    self.state.complete_selected_file_tag()
                    return True
                selected_cmd, _ = matches[clicked_idx]
                if (
                    _is_subcommand_root(selected_cmd)
                    and self.state.input_buffer.strip() != selected_cmd
                ):
                    self._complete_command_keeping_value_menu()
                    return True
                if self.state.input_buffer.strip() != selected_cmd:
                    self.state.complete_selected_command()
                    return True
                if _is_subcommand_root(selected_cmd):
                    self._complete_command_keeping_value_menu()
                    return True
                if self.state.turn_active:
                    self.state.add_system("⏳ Turn is running (press Esc or Ctrl+C to cancel)")
                    return True
                self.state.complete_selected_command()
                user_text = self.state.clear_input()
                if not user_text:
                    return True
                if user_text.lower() in ("/exit", "/quit"):
                    return False
                on_user_submit(user_text)
                return True

        if layout.input_start_row <= y < layout.input_start_row + layout.input_box_height:
            prompt_width = 2
            available = max(5, w - prompt_width - 2)
            lines = self.state.input_buffer.split("\n")
            caret_line, caret_column = self._caret_location()
            first_line = self._input_window_first_line(caret_line, layout)
            index = first_line + (y - layout.input_start_row)
            if 0 <= index < len(lines):
                text = lines[index]
                start = self._input_window_start(
                    text, caret_column if index == caret_line else None, available
                )
                col_offset = min(available, max(0, x - prompt_width))
                target_col = min(len(text), start + col_offset)
                self.state.cursor_pos = self.state._line_start(lines, index) + target_col
                self.state._reset_goal_column()
        return True

    def _recover_failed_key_mouse(self, on_user_submit: Callable[[str], None]) -> bool:
        """Drains unparsed mouse payload bytes left behind when getmouse() errors."""
        if self.stdscr is None:
            return True
        pending = _read_pending(self.stdscr, timeout_ms=INPUT_TIMEOUT_MS)
        if not pending:
            return True
        raw = "".join(pending)
        if _SGR_MOUSE_TAIL_RE.match(raw):
            seq = "\x1b[<" + raw
        elif len(raw) >= 3 and all(ord(c) >= 32 for c in raw[:3]):
            seq = "\x1b[M" + raw
        else:
            seq = raw
        for event in _split_escape_events(seq):
            if not self.handle_key(event, on_user_submit):
                return False
        return True

    def _dispatch_raw_mouse_button(
        self,
        base_button: int,
        mx: int,
        my: int,
        on_user_submit: Callable[[str], None],
    ) -> bool:
        """Dispatches a decoded raw mouse button press (wheel or left click)."""
        if base_button == 64:
            self.state.scroll_up(3)
        elif base_button == 65:
            self.state.scroll_down(3)
        elif base_button == 0:
            return self._handle_mouse_click(mx, my, on_user_submit)
        return True

    def _handle_mouse_event(
        self, ch: str | int, on_user_submit: Callable[[str], None]
    ) -> tuple[bool, bool]:
        """Processes curses, SGR, or X10 mouse events.

        Returns ``(handled, should_continue)``.
        """
        if ch == getattr(curses, "KEY_MOUSE", -1):
            try:
                _, mx, my, _, bstate = curses.getmouse()
            except curses.error:
                return True, self._recover_failed_key_mouse(on_user_submit)
            if bstate & _mouse_wheel_up_mask():
                self.state.scroll_up(3)
            elif bstate & _mouse_wheel_down_mask():
                self.state.scroll_down(3)
            elif bstate & _mouse_left_click_mask():
                return True, self._handle_mouse_click(mx, my, on_user_submit)
            return True, True

        if isinstance(ch, str) and (mouse_match := SGR_MOUSE_PATTERN.match(ch)):
            if mouse_match.group(4) == "M":
                base_button = int(mouse_match.group(1)) & ~28
                mx = int(mouse_match.group(2)) - 1
                my = int(mouse_match.group(3)) - 1
                return True, self._dispatch_raw_mouse_button(base_button, mx, my, on_user_submit)
            return True, True

        if isinstance(ch, str) and len(ch) == 6 and ch.startswith("\x1b[M"):
            cb = ord(ch[3])
            if cb >= 32:
                base_button = (cb - 32) & ~28
                mx = ord(ch[4]) - 33
                my = ord(ch[5]) - 33
                return True, self._dispatch_raw_mouse_button(base_button, mx, my, on_user_submit)
            return True, True

        return False, True

    def _handle_bracketed_paste_key(self, ch: str | int) -> bool:
        """Handles bracketed paste start/end markers and raw pasted events.

        Returns True when ``ch`` was consumed by bracketed paste state.
        """
        if ch == BRACKETED_PASTE_START:
            self._in_bracketed_paste = True
            self._paste_last_was_cr = False
            return True

        if not self._in_bracketed_paste:
            return False

        if ch == BRACKETED_PASTE_END:
            self._in_bracketed_paste = False
            self._paste_last_was_cr = False
            return True
        if ch == curses.KEY_RESIZE:
            if self.stdscr:
                self.stdscr.clear()
            return True
        if ch in ("\r", 13, curses.KEY_ENTER):
            self._insert_pasted_text("\r")
        elif ch in ("\n", 10):
            self._insert_pasted_text("\n")
        elif ch in ("\t", 9):
            self._insert_pasted_text("\t")
        elif isinstance(ch, int):
            if 32 <= ch < 256:
                self._insert_pasted_text(chr(ch))
        elif isinstance(ch, str) and not ch.startswith("\x1b"):
            self._insert_pasted_text(ch)
        return True

    def handle_key(self, ch: str | int, on_user_submit: Callable[[str], None]) -> bool:
        """Processes a single keystroke event.

        Returns False if the interactive session should terminate (e.g. /exit), else True.
        """
        if self._handle_bracketed_paste_key(ch):
            return True

        # Arrow keys may arrive as raw escape sequences instead of curses key codes
        if isinstance(ch, str) and ch.startswith("\x1b"):
            if ch not in SHIFT_ENTER_SEQUENCES and (key := RAW_KEY_SEQUENCES.get(ch)) is not None:
                ch = key
            else:
                # Decode any terminal escape sequences that represent characters (e.g. Shift+2 -> @)
                decoded_char = decode_terminal_sequence(ch)
                if decoded_char:
                    ch = decoded_char

        # 0. Terminal resize & mouse events (consume before modal prompts to prevent leaks)
        if ch == curses.KEY_RESIZE:
            if self.stdscr:
                self.stdscr.clear()
            return True

        handled_mouse, should_continue = self._handle_mouse_event(ch, on_user_submit)
        if handled_mouse:
            return should_continue

        if self._confirm_prompt is not None:
            return self._handle_confirm_key(ch)

        if self._secret_prompt is not None:
            return self._handle_secret_key(ch)

        file_matches = self.state.get_matching_file_tags()
        cmd_matches = self.state.get_matching_commands()

        # 1. Shift+Enter / Alt+Enter: Insert newline for multiline input
        if ch in SHIFT_ENTER_SEQUENCES:
            self.state.handle_newline()
            return True

        # 1a. Ctrl+V / Alt+V: Paste image (or clipboard text)
        if ch in (22, "\x16", "\x1bv"):
            if self._on_paste is not None:
                self._on_paste()
            else:
                self._default_clipboard_paste()
            return True

        # 2. Enter: Open an unselected subcommand menu, complete @file, or select & submit
        if ch in ("\n", "\r", curses.KEY_ENTER, 10, 13):
            if self.state.turn_active:
                self.state.add_system("⏳ Turn is running (press Esc or Ctrl+C to cancel)")
                return True
            if file_matches:
                self.state.complete_selected_file_tag()
                return True
            if cmd_matches:
                idx = max(0, min(self.state.selected_command_idx, len(cmd_matches) - 1))
                selected_cmd, _ = cmd_matches[idx]
                if (
                    _is_subcommand_root(selected_cmd)
                    and self.state.input_buffer.strip() != selected_cmd
                ):
                    self._complete_command_keeping_value_menu()
                    return True
                self.state.complete_selected_command()
            user_text = self.state.clear_input()
            if not user_text:
                return True
            if user_text.lower() in ("/exit", "/quit"):
                return False
            on_user_submit(user_text)
            return True

        # 3. Tab: Complete selection or cycle forward
        if ch in ("\t", 9):
            if file_matches:
                if len(file_matches) == 1:
                    self.state.complete_selected_file_tag()
                else:
                    self.state.select_next_command()
                return True
            if cmd_matches:
                if len(cmd_matches) == 1:
                    self._complete_command_keeping_value_menu()
                else:
                    self.state.select_next_command()
                return True
            return True

        # 4. Shift+Up / Shift+Down: Scroll the transcript by one line
        if ch in (curses.KEY_SR, curses.KEY_SF):
            if ch == curses.KEY_SR:
                self.state.scroll_up(1)
            else:
                self.state.scroll_down(1)
            return True

        # 5. Up: Select the previous entry, else move the caret up
        if ch in (curses.KEY_UP,):
            if file_matches or cmd_matches:
                self.state.select_prev_command()
                return True
            self.state.move_cursor_up()
            return True

        # 6. Down: Select the next entry, else move the caret down
        if ch in (curses.KEY_DOWN,):
            if file_matches or cmd_matches:
                self.state.select_next_command()
                return True
            self.state.move_cursor_down()
            return True

        # 7. Shift-Tab: Select the previous entry, never scrolls the transcript
        if ch in (curses.KEY_BTAB, 353, "\x1b[Z"):
            if file_matches or cmd_matches:
                self.state.select_prev_command()
            return True

        # 8. Left Arrow: Move the caret, even while a menu is open
        if ch in (curses.KEY_LEFT,):
            self.state.move_cursor_left()
            return True

        # 9. Right Arrow: Complete selection, else move the caret
        if ch in (curses.KEY_RIGHT,):
            if file_matches:
                self.state.complete_selected_file_tag()
                return True
            if cmd_matches:
                self._complete_command_keeping_value_menu()
                return True
            self.state.move_cursor_right()
            return True

        # 10. Home / Ctrl+A: Move to the start of the caret's line
        if ch in (curses.KEY_HOME, 1):
            self.state.move_cursor_home()
            return True

        # 11. End / Ctrl+E: Move to the end of the caret's line
        if ch in (curses.KEY_END, 5):
            self.state.move_cursor_end()
            return True

        # 12. Delete: Remove the character under the caret
        if ch in (curses.KEY_DC,):
            self.state.delete_forward()
            return True

        if ch in (curses.KEY_PPAGE, getattr(curses, "KEY_SPREVIOUS", -1)):
            self.state.scroll_up(5)
            return True

        if ch in (curses.KEY_NPAGE, getattr(curses, "KEY_SNEXT", -1)):
            self.state.scroll_down(5)
            return True

        # 13. Escape: cancel the running turn, else dismiss menu / clear tag query,
        #     else clear input buffer. NEVER exit when prompt is empty.
        if ch in (27, "\x1b"):
            if self.state.turn_active:
                self._cancel_requested = True
                return True
            if file_matches:
                tag_info = self.state.get_current_file_tag_query()
                if tag_info:
                    at_idx, _ = tag_info
                    self.state.truncate_input(at_idx)
                return True
            if cmd_matches:
                self.state.clear_input()
                return True
            if self.state.input_buffer:
                self.state.clear_input()
                return True
            return True

        if ch in (curses.KEY_BACKSPACE, "\x7f", "\x08", 127):
            self.state.handle_backspace()
            return True

        if isinstance(ch, str) and ch.isprintable():
            self.state.handle_input_char(ch)
            return True

        return True

    def _collect_input_events(self, stdscr: Any, ch: str | int) -> list[str | int]:
        """Drains pending escape/paste bursts around ``ch`` and buffers incomplete paste markers."""
        if isinstance(ch, int) and not (0 <= ch < 256):
            pending_esc = self._pending_escape
            self._pending_escape = ""
            if pending_esc and not self._in_bracketed_paste:
                return [*_split_escape_events(pending_esc), ch]
            return [ch]

        first = ch if isinstance(ch, str) else chr(ch)
        should_drain = (
            bool(self._pending_escape)
            or self._in_bracketed_paste
            or first == "\x1b"
            or first in ("\t", "\r", "\n")
            or first.isprintable()
        )
        if not should_drain:
            return [ch]

        pending = _read_pending(stdscr, timeout_ms=INPUT_TIMEOUT_MS)
        raw = self._pending_escape + first + "".join(pending)
        self._pending_escape = ""
        raw, trailing = _split_trailing_paste_prefix(raw, in_paste=self._in_bracketed_paste)
        self._pending_escape = trailing
        if not raw:
            return []
        if "\x1b" in raw:
            return list(_split_escape_events(raw))
        if self._in_bracketed_paste:
            return [raw]
        return list(raw) if pending else [ch]

    def _dispatch_input_events(
        self, events: list[str | int], on_user_submit: Callable[[str], None]
    ) -> bool:
        """Dispatches a batch of input events, coalescing bracketed and burst multiline pastes.

        Returns False if the session should terminate (e.g. /exit), else True.
        """

        def _is_plain_text_event(ev: str | int, *, paste_mode: bool) -> bool:
            if not isinstance(ev, str) or ev.startswith("\x1b"):
                return False
            return True if paste_mode else (ev in ("\t", "\r", "\n") or ev.isprintable())

        idx = 0
        total_events = len(events)
        while idx < total_events:
            event = events[idx]
            in_paste = self._in_bracketed_paste
            if _is_plain_text_event(event, paste_mode=in_paste):
                run = [str(event)]
                lookahead = idx + 1
                while lookahead < total_events and _is_plain_text_event(
                    events[lookahead], paste_mode=in_paste
                ):
                    run.append(str(events[lookahead]))
                    lookahead += 1
                run_text = "".join(run)
                if in_paste:
                    if not self.handle_key(run_text, on_user_submit):
                        return False
                    idx = lookahead
                    continue
                if _is_unbracketed_multiline_paste(run_text):
                    self._insert_pasted_text(run_text, track_cr=False)
                    idx = lookahead
                    continue
            if not self.handle_key(event, on_user_submit):
                return False
            idx += 1
        return True

    def run(
        self,
        on_user_submit: Callable[[str], None],
        initial_instruction: str | None = None,
    ) -> None:
        """Launches the interactive curses event loop.

        If `initial_instruction` is given it is submitted *after* the first frame is
        drawn, so a turn started from the command line is visible from its first step
        instead of running against an uninitialised screen.
        """

        def _execute_submit(text: str) -> None:
            if self.worker_thread and self.worker_thread.is_alive():
                return
            self._cancel_requested = False
            self.state.turn_active = True

            def _worker() -> None:
                try:
                    on_user_submit(text)
                finally:
                    self.state.turn_active = False
                    self._cancel_requested = False
                    self.request_redraw()

            self.worker_thread = threading.Thread(target=_worker, daemon=True)
            self.worker_thread.start()

        def _main(stdscr: Any) -> None:
            self.stdscr = stdscr
            self._init_colors()
            curses.cbreak()
            stdscr.keypad(True)
            curses.curs_set(1)
            if hasattr(curses, "set_escdelay"):
                try:
                    curses.set_escdelay(25)
                except curses.error:
                    pass
            b4 = getattr(curses, "BUTTON4_PRESSED", 0)
            b5 = getattr(curses, "BUTTON5_PRESSED", 0)
            mouse_mask = getattr(curses, "ALL_MOUSE_EVENTS", 0) or (b4 | b5)
            curses_mouse_enabled = False
            direct_sgr_mouse_enabled = False
            if b4 and b5 and hasattr(curses, "mousemask"):
                try:
                    avail, _ = curses.mousemask(mouse_mask)
                    if (avail & b4) and (avail & b5):
                        curses_mouse_enabled = True
                        if hasattr(curses, "mouseinterval"):
                            try:
                                curses.mouseinterval(0)
                            except curses.error:
                                pass
                    elif avail:
                        curses.mousemask(0)
                except curses.error:
                    curses_mouse_enabled = False
            if not curses_mouse_enabled:
                # macOS system ncurses (mouse version 1) lacks BUTTON5_PRESSED (0),
                # which otherwise lets wheel-up work while silently dropping wheel-down.
                # Enable SGR mouse tracking directly so both 64 (up) and 65 (down) arrive.
                _write_terminal_control("\x1b[?1000h\x1b[?1006h")
                direct_sgr_mouse_enabled = True
            if hasattr(stdscr, "timeout"):
                stdscr.timeout(INPUT_TIMEOUT_MS)

            _reset_key_reporting()
            saved_termios: tuple[int, list[Any]] | None = None
            if _termios is not None and sys.stdin.isatty():
                try:
                    fd = sys.stdin.fileno()
                    old_attrs = _termios.tcgetattr(fd)
                    vlnext = getattr(_termios, "VLNEXT", None)
                    vdisable = getattr(_termios, "_POSIX_VDISABLE", None)
                    if vlnext is not None and vdisable is not None:
                        new_attrs = list(old_attrs)
                        cc = list(new_attrs[6])
                        cc[vlnext] = vdisable
                        new_attrs[6] = cc
                        _termios.tcsetattr(fd, _termios.TCSANOW, new_attrs)
                    saved_termios = (fd, old_attrs)
                except Exception:
                    saved_termios = None

            self.draw(stdscr)
            _write_terminal_control(BRACKETED_PASTE_ENABLE)

            if initial_instruction and initial_instruction.strip():
                _execute_submit(initial_instruction.strip())

            try:
                while True:
                    if self._redraw_requested:
                        self._redraw_requested = False
                        self.draw(stdscr)

                    try:
                        ch = stdscr.get_wch()
                    except EOFError:
                        break
                    except KeyboardInterrupt:
                        self._in_bracketed_paste = False
                        self._paste_last_was_cr = False
                        self._pending_escape = ""
                        if self._confirm_prompt is not None:
                            self._finish_confirm_prompt(False)
                            self.draw(stdscr)
                            continue
                        if self._secret_prompt is not None:
                            self._finish_secret_prompt(None)
                            self.draw(stdscr)
                            continue
                        if self.state.turn_active:
                            self._cancel_requested = True
                            self.state.add_system("⚠️ Cancellation requested...")
                            self.draw(stdscr)
                            continue
                        break
                    except curses.error:
                        if self._pending_escape:
                            pending_esc = self._pending_escape
                            self._pending_escape = ""
                            if not self._in_bracketed_paste and not self._dispatch_input_events(
                                list(_split_escape_events(pending_esc)), _execute_submit
                            ):
                                break
                            self._redraw_requested = False
                            self.draw(stdscr)
                            continue
                        if self.state.turn_active or self._redraw_requested:
                            self._redraw_requested = False
                            self.draw(stdscr)
                        continue

                    events = self._collect_input_events(stdscr, ch)
                    if not events:
                        continue
                    if not self._dispatch_input_events(events, _execute_submit):
                        break
                    self.draw(stdscr)
            finally:
                self._in_bracketed_paste = False
                self._paste_last_was_cr = False
                self._pending_escape = ""
                _write_terminal_control(BRACKETED_PASTE_DISABLE)
                if direct_sgr_mouse_enabled:
                    _write_terminal_control("\x1b[?1006l\x1b[?1000l")
                if curses_mouse_enabled and hasattr(curses, "mousemask"):
                    try:
                        curses.mousemask(0)
                    except curses.error:
                        pass
                self._finish_confirm_prompt(False)
                self._finish_secret_prompt(None)
                if self.worker_thread and self.worker_thread.is_alive():
                    self._cancel_requested = True
                    self.worker_thread.join(timeout=5.0)

                if saved_termios is not None and _termios is not None:
                    fd, old_attrs = saved_termios
                    try:
                        _termios.tcsetattr(fd, _termios.TCSANOW, old_attrs)
                    except Exception:
                        pass

                _reset_key_reporting()

        curses.wrapper(_main)
