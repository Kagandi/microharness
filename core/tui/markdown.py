"""Pure markdown-to-TUI line rendering and display-width helpers.

Zero curses or terminal-I/O dependencies so markdown parsing and table layout
can be tested headlessly.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

MIN_COL_WIDTH = 3

# Strips CSI, OSC (BEL or ST terminated), and 2-byte ESC terminal sequences.
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-9:;<=>?]*[ -/]*[@-~]|[@-Z\\-_])"
)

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
    code = ord(ch)
    if code < 32 or code == 127:
        return 0
    if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Me", "Cf"):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def sanitize_tui_text(text: str) -> str:
    """Sanitizes text for single-row curses rendering.

    Strips ANSI escape sequences, expands tabs to four spaces, and removes
    CR/LF and other control characters that would move the terminal cursor
    onto subsequent rows (e.g. overflowing onto the input line).
    """
    if not text:
        return ""
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    if "\t" in cleaned:
        cleaned = cleaned.replace("\t", "    ")
    if "\r" in cleaned:
        cleaned = cleaned.replace("\r", "")
    if "\n" in cleaned:
        cleaned = cleaned.replace("\n", " ")
    return "".join(
        ch
        for ch in cleaned
        if ord(ch) >= 32 and ord(ch) != 127 and unicodedata.category(ch) != "Cc"
    )


def _display_clusters(text: str) -> list[tuple[str, int]]:
    """Splits ``text`` into ``(cluster_str, cell_width)`` display units."""
    clusters: list[tuple[str, int]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        width = _char_width(ch)
        j = i + 1
        while j < n:
            nxt = text[j]
            cat = unicodedata.category(nxt)
            if unicodedata.combining(nxt) or cat in ("Mn", "Me"):
                if nxt == "\ufe0f" and width == 1:
                    width = 2
                j += 1
            else:
                break
        clusters.append((text[i:j], width))
        i = j
    return clusters


def _dwidth(text: str) -> int:
    """Display width in terminal cells, accounting for wide and combining characters."""
    return sum(w for _cluster, w in _display_clusters(text))


def clip_display(text: str, max_width: int) -> str:
    """Clips ``text`` without ellipsis so its terminal display width never exceeds ``max_width``."""
    if max_width <= 0 or not text:
        return ""
    kept: list[str] = []
    used = 0
    for cluster, cw in _display_clusters(text):
        if used + cw > max_width:
            break
        kept.append(cluster)
        used += cw
    return "".join(kept)


def split_display_selection(text: str, start_col: int, end_col: int) -> tuple[str, str, str]:
    """Splits ``text`` into ``(before, selected, after)`` by display cell columns ``[start_col, end_col)``."""
    if not text or end_col <= start_col:
        return text, "", ""
    before: list[str] = []
    selected: list[str] = []
    after: list[str] = []
    col = 0
    for cluster, cw in _display_clusters(text):
        cell_end = col + max(cw, 1)
        if cell_end <= start_col:
            before.append(cluster)
        elif col >= end_col:
            after.append(cluster)
        else:
            selected.append(cluster)
        col += cw
    return "".join(before), "".join(selected), "".join(after)


def wrap_display_line_with_seps(
    text: str, max_width: int, *, subsequent_indent: str = ""
) -> list[tuple[str, str]]:
    """Wraps a single line strictly by terminal display width, preserving soft-wrap join separators.

    Returns ``[(chunk_text, join_sep), ...]`` where ``join_sep`` is the separator
    needed before that chunk to reconstruct the original unwrapped text (``""`` for
    the first chunk or hard-wrapped words, or the dropped boundary whitespace when
    wrapping occurred on whitespace).
    """
    clean = sanitize_tui_text(text)
    if max_width <= 0:
        return [("", "")]
    if not clean:
        return [("", "")]
    if _dwidth(clean) <= max_width:
        return [(clean, "")]

    indent = sanitize_tui_text(subsequent_indent)
    indent_w = _dwidth(indent)
    if indent_w >= max_width:
        indent = ""
        indent_w = 0

    # Tokenize into alternating whitespace and non-whitespace runs so spaces are preserved.
    tokens = re.findall(r"\s+|\S+", clean)
    chunks: list[tuple[str, str]] = []
    current = ""
    current_w = 0
    pending_sep = ""

    def _start_next_line(next_sep: str = "") -> None:
        nonlocal current, current_w, pending_sep
        chunks.append((current, pending_sep))
        current = indent
        current_w = indent_w
        pending_sep = next_sep

    for token in tokens:
        tok_w = _dwidth(token)
        if current_w + tok_w <= max_width:
            current += token
            current_w += tok_w
            continue

        # If starting a new line allows the token to fit whole, wrap before it.
        if current and (chunks or current != "") and current != indent:
            if token.isspace():
                # Avoid trailing whitespace spilling into a blank indent-only overflow line,
                # while remembering the separator so drag-selection rejoins cleanly.
                _start_next_line(token)
                continue
            if indent_w + tok_w <= max_width:
                _start_next_line("")
                current += token
                current_w += tok_w
                continue
            # Token itself exceeds a full line: break at current boundary first.
            _start_next_line("")

        # Hard-wrap an oversized token cluster by cluster.
        for cluster, cw in _display_clusters(token):
            if current_w + cw > max_width and current and current != indent:
                _start_next_line("")
            if current_w + cw > max_width and not current:
                # Single 2-cell char in 1-cell width: emit anyway to avoid infinite loop.
                chunks.append((cluster, pending_sep))
                current = indent
                current_w = indent_w
                pending_sep = ""
                continue
            current += cluster
            current_w += cw

    if current or not chunks:
        chunks.append((current, pending_sep))
    return chunks


def wrap_display_line(text: str, max_width: int, *, subsequent_indent: str = "") -> list[str]:
    """Wraps a single line strictly by terminal display width (cells).

    Sanitizes control characters and ANSI escapes so no wrapped chunk can ever
    contain newlines, tabs, or exceed ``max_width`` display cells.
    """
    return [
        chunk
        for chunk, _sep in wrap_display_line_with_seps(
            text, max_width, subsequent_indent=subsequent_indent
        )
    ]


def _truncate_display(text: str, width: int, ellipsis: str = "…") -> str:
    """Truncates text so its display width fits within `width`, marking elision."""
    if _dwidth(text) <= width:
        return text
    if width <= 0:
        return ""
    budget = width - _dwidth(ellipsis)
    if budget <= 0:
        return clip_display(ellipsis, width)
    return clip_display(text, budget) + ellipsis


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
