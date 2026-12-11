"""Pure markdown-to-TUI line rendering and display-width helpers.

Zero curses or terminal-I/O dependencies so markdown parsing and table layout
can be tested headlessly.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

MIN_COL_WIDTH = 3

INLINE_MD_PATTERN = re.compile(
    r"(?:\*\*\*(?P<bi>[^*]+)\*\*\*)"
    r"|(?:___(?P<bi2>[^_]+)___)"
    r"|(?:\*\*(?P<b>[^*]+)\*\*)"
    r"|(?:__(?P<b2>[^_]+)__)"
    r"|(?:\*(?P<i>[^*]+)\*)"
    r"|(?:(?<!\w)_(?P<i2>[^_]+)_(?!\w))"
    r"|(?:`(?P<code>[^`]+)`)"
)


@dataclass
class TUILine:
    """One styled line in the TUI transcript."""

    text: str
    tag: str  # "user", "thought", "action", "error", "agent", "system", "dim", "heading", "table_border", "table_header", "table_row", "code_border", "code", "blockquote"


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
    col_widths: list[int] = []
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


def _render_code_fence_border(stripped: str, max_width: int, *, opening: bool) -> TUILine:
    """Formats the top or bottom border line of a fenced code block."""
    border_w = max(10, min(max_width - 2, 76))
    if opening:
        code_lang = stripped[3:].strip()
        label = f" {code_lang} " if code_lang else " "
        dash_len = max(0, border_w - 2 - len(label))
        top = "┌─" + label + ("─" * dash_len) + "┐"
        return TUILine(text=top[:border_w], tag="code_border")
    bot = "└" + ("─" * (border_w - 2)) + "┘"
    return TUILine(text=bot[:border_w], tag="code_border")


def _parse_prose_line(line: str, stripped: str, max_width: int) -> TUILine:
    """Parses a non-fence, non-table markdown line into a styled TUILine."""
    if stripped.startswith("#"):
        if match := re.match(r"^(#{1,6})\s+(.*)$", stripped):
            level = len(match.group(1))
            clean_h = _clean_markdown_inline(match.group(2).strip())
            return TUILine(text=clean_h.upper() if level == 1 else clean_h, tag="heading")

    if stripped in ("---", "***", "___") or bool(re.match(r"^[-*_]{3,}$", stripped)):
        hr_w = max(10, min(max_width - 2, 76))
        return TUILine(text="─" * hr_w, tag="dim")

    if stripped.startswith(">"):
        return TUILine(text=f"  │ {stripped[1:].strip()}", tag="blockquote")

    if re.match(r"^[-*+]\s+", stripped):
        item_text = re.sub(r"^[-*+]\s+", "", stripped)
        return TUILine(text=f"  • {item_text}", tag="agent")

    if list_match := re.match(r"^(\d+)\.\s+(.*)$", stripped):
        return TUILine(text=f"  {list_match.group(1)}. {list_match.group(2)}", tag="agent")

    return TUILine(text=line, tag="agent")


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

        if stripped.startswith("```"):
            in_code_block = not in_code_block
            result.append(_render_code_fence_border(stripped, max_width, opening=in_code_block))
            i += 1
            continue

        if in_code_block:
            result.append(TUILine(text=f"│ {line}", tag="code"))
            i += 1
            continue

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
            result.extend(render_markdown_table(headers, data_rows, max_width=max_width))
            continue

        result.append(_parse_prose_line(line, stripped, max_width))
        i += 1

    return result
