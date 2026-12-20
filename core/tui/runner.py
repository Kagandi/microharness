"""Curses TUI renderer, modal handlers, key dispatch, and event-loop runner."""

from __future__ import annotations

import curses
import os
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any

from core.memory import format_compact_num
from core.tui.input import (
    _SGR_MOUSE_TAIL_RE,
    BRACKETED_PASTE_DISABLE,
    BRACKETED_PASTE_ENABLE,
    BRACKETED_PASTE_END,
    BRACKETED_PASTE_START,
    INPUT_TIMEOUT_MS,
    RAW_KEY_SEQUENCES,
    SGR_MOUSE_DISABLE,
    SGR_MOUSE_ENABLE,
    SGR_MOUSE_PATTERN,
    SHIFT_ENTER_SEQUENCES,
    _disable_termios_vlnext,
    _is_unbracketed_multiline_paste,
    _mouse_left_click_mask,
    _mouse_wheel_down_mask,
    _mouse_wheel_up_mask,
    _read_pending,
    _reset_key_reporting,
    _restore_termios_attrs,
    _split_escape_events,
    _split_trailing_paste_prefix,
    _write_terminal_control,
    decode_terminal_sequence,
    encode_osc52_sequence,
    write_osc52_clipboard,
)
from core.tui.markdown import (
    _dwidth,
    _pad_display,
    clip_display,
    parse_inline_segments,
    sanitize_tui_text,
    split_display_selection,
)
from core.tui.state import (
    SUBCOMMAND_MENUS,
    ScreenLayout,
    TUIState,
    _is_subcommand_root,
    active_subcommand,
    menu_column_width,
)
from core.types import (
    describe_image_part,
    read_clipboard_image,
    read_clipboard_text,
    write_clipboard_text,
)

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

_EXTENDED_TAG_STYLE: dict[str, tuple[int, int]] = {
    "user": (7, curses.A_BOLD),
    "code_border": (9, curses.A_DIM),
    "system": (14, curses.A_DIM),
    "action": (9, curses.A_NORMAL),
    "error": (11, curses.A_BOLD),
    "code": (13, curses.A_NORMAL),
}

_BASIC_TAG_STYLE: dict[str, tuple[int, int]] = {
    "user": (1, curses.A_BOLD),
    "heading": (1, curses.A_BOLD),
    "action": (2, curses.A_NORMAL),
    "thought": (3, curses.A_DIM),
    "error": (4, curses.A_BOLD),
    "code": (2, curses.A_NORMAL),
    "agent": (6, curses.A_NORMAL),
}

_PLAIN_TAG_ATTR: dict[str, int] = {
    "table_header": curses.A_BOLD,
    "code_border": curses.A_DIM,
    "system": curses.A_DIM,
    "table_border": curses.A_DIM,
    "blockquote": curses.A_DIM,
    "dim": curses.A_DIM,
}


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


def _normalize_key_event(ch: str | int) -> str | int:
    """Translates raw terminal escape sequences into curses key codes or decoded chars."""
    if not isinstance(ch, str) or not ch.startswith("\x1b"):
        return ch
    if ch not in SHIFT_ENTER_SEQUENCES and (key := RAW_KEY_SEQUENCES.get(ch)) is not None:
        return key
    decoded_char = decode_terminal_sequence(ch)
    return decoded_char if decoded_char else ch


def _build_key_dispatch() -> dict[str | int, Callable[[CursesTUI, Callable[[str], None]], bool]]:
    """Constructs the flat key-to-handler dispatch map for ``CursesTUI.handle_key``."""
    dispatch: dict[str | int, Callable[[CursesTUI, Callable[[str], None]], bool]] = {}

    def _bind(
        keys: Iterable[str | int],
        handler: Callable[[CursesTUI, Callable[[str], None]], bool],
    ) -> None:
        for k in keys:
            dispatch[k] = handler

    _bind(SHIFT_ENTER_SEQUENCES, lambda tui, _s: tui._edit_action(tui.state.handle_newline))
    _bind((22, "\x16", "\x1bv"), lambda tui, _s: tui._handle_paste_shortcut())
    _bind((25, "\x19"), lambda tui, _s: tui._handle_copy_shortcut())
    _bind(("\n", "\r", curses.KEY_ENTER, 10, 13), lambda tui, submit: tui._handle_enter(submit))
    _bind(("\t", 9), lambda tui, _s: tui._handle_tab())
    _bind((curses.KEY_SR,), lambda tui, _s: tui._edit_action(lambda: tui.state.scroll_up(1)))
    _bind((curses.KEY_SF,), lambda tui, _s: tui._edit_action(lambda: tui.state.scroll_down(1)))
    _bind((curses.KEY_UP,), lambda tui, _s: tui._handle_up())
    _bind((curses.KEY_DOWN,), lambda tui, _s: tui._handle_down())
    _bind((curses.KEY_BTAB, 353, "\x1b[Z"), lambda tui, _s: tui._handle_shift_tab())
    _bind((curses.KEY_LEFT,), lambda tui, _s: tui._edit_action(tui.state.move_cursor_left))
    _bind((curses.KEY_RIGHT,), lambda tui, _s: tui._handle_right())
    _bind((curses.KEY_HOME, 1), lambda tui, _s: tui._edit_action(tui.state.move_cursor_home))
    _bind((curses.KEY_END, 5), lambda tui, _s: tui._edit_action(tui.state.move_cursor_end))
    _bind((curses.KEY_DC,), lambda tui, _s: tui._edit_action(tui.state.delete_forward))
    _bind(
        tuple(
            k for k in (curses.KEY_PPAGE, getattr(curses, "KEY_SPREVIOUS", None)) if k is not None
        ),
        lambda tui, _s: tui._edit_action(lambda: tui.state.scroll_up(5)),
    )
    _bind(
        tuple(k for k in (curses.KEY_NPAGE, getattr(curses, "KEY_SNEXT", None)) if k is not None),
        lambda tui, _s: tui._edit_action(lambda: tui.state.scroll_down(5)),
    )
    _bind((27, "\x1b"), lambda tui, _s: tui._handle_escape())
    _bind(
        (curses.KEY_BACKSPACE, "\x7f", "\x08", 127),
        lambda tui, _s: tui._edit_action(tui.state.handle_backspace),
    )
    return dispatch


_KEY_DISPATCH = _build_key_dispatch()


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
        self._mouse_enabled: bool = True
        self._curses_mouse_active: bool = False
        self._direct_sgr_mouse_active: bool = False
        self._sel_lock = threading.Lock()
        self._sel_anchor: tuple[int, int] | None = None
        self._sel_end: tuple[int, int] | None = None
        self._sel_dragging: bool = False
        self._sel_layout_version: int = 0
        self._sel_width: int | None = None
        self._ui_thread_id: int = threading.get_ident()
        self._terminal_action_lock = threading.Lock()
        self._pending_mouse_mode: bool | None = None
        self._pending_osc52_writes: list[str] = []

    def _should_marshal_terminal_action(self) -> bool:
        """True when a live UI is running on a different thread than the caller."""
        return self.stdscr is not None and threading.get_ident() != self._ui_thread_id

    def _apply_mouse_mode(self, enabled: bool) -> bool:
        """Applies a mouse capture transition on the UI thread (or headlessly)."""
        target = bool(enabled)
        if not target:
            self._clear_selection()
            if self._direct_sgr_mouse_active:
                _write_terminal_control(SGR_MOUSE_DISABLE)
                self._direct_sgr_mouse_active = False
            if self._curses_mouse_active and hasattr(curses, "mousemask"):
                try:
                    curses.mousemask(0)
                except curses.error:
                    pass
                self._curses_mouse_active = False
            self._mouse_enabled = False
            self.request_redraw()
            return False

        self._mouse_enabled = True
        if self.stdscr is not None and not (
            self._curses_mouse_active or self._direct_sgr_mouse_active
        ):
            curses_on, sgr_on = self._configure_mouse()
            self._curses_mouse_active = curses_on
            self._direct_sgr_mouse_active = sgr_on
        self.request_redraw()
        return True

    def _flush_pending_osc52_writes(self) -> None:
        """Drains worker-queued OSC 52 writes under ``_draw_lock`` without touching mouse mode."""
        with self._terminal_action_lock:
            pending_osc = self._pending_osc52_writes
            self._pending_osc52_writes = []
        if not pending_osc:
            return
        with self._draw_lock:
            for sequence in pending_osc:
                _write_terminal_control(sequence)

    def _flush_pending_terminal_actions(self) -> None:
        """Drains worker-queued mouse transitions and OSC 52 writes under ``_draw_lock``."""
        with self._terminal_action_lock:
            pending_mouse = self._pending_mouse_mode
            self._pending_mouse_mode = None
            pending_osc = self._pending_osc52_writes
            self._pending_osc52_writes = []
        if pending_mouse is None and not pending_osc:
            return
        with self._draw_lock:
            if pending_mouse is not None:
                self._apply_mouse_mode(pending_mouse)
            for sequence in pending_osc:
                _write_terminal_control(sequence)

    @property
    def mouse_enabled(self) -> bool:
        """True when TUI mouse tracking (wheel scroll & drag-to-copy) is enabled."""
        return self._mouse_enabled

    def set_mouse_enabled(self, enabled: bool) -> bool:
        """Enables or disables TUI mouse tracking at runtime.

        Disabling mouse capture lets the terminal's native click-and-drag text
        selection work directly without holding Shift/Option. When called from a
        background worker thread while curses is active, the terminal escape and
        ncurses calls are marshalled onto the main UI thread.
        """
        target = bool(enabled)
        if self._should_marshal_terminal_action():
            if not target:
                self._clear_selection()
            with self._terminal_action_lock:
                self._mouse_enabled = target
                self._pending_mouse_mode = target
            self.request_redraw()
            return target
        with self._terminal_action_lock:
            self._pending_mouse_mode = None
        return self._apply_mouse_mode(target)

    def toggle_mouse(self, enabled: bool | None = None) -> bool:
        """Gets or sets mouse capture state (convenience callback for ``/mouse``)."""
        if enabled is None:
            return self._mouse_enabled
        return self.set_mouse_enabled(enabled)

    def copy_text(self, text: str) -> bool:
        """Copies ``text`` via native OS clipboard and/or OSC 52 terminal escape."""
        if not text:
            return False
        os_ok = write_clipboard_text(text)
        osc_ok = False
        in_ssh = bool(os.environ.get("SSH_TTY") or os.environ.get("SSH_CONNECTION"))
        if not os_ok or in_ssh:
            if self._should_marshal_terminal_action():
                sequence = encode_osc52_sequence(text)
                if sequence is not None:
                    with self._terminal_action_lock:
                        self._pending_osc52_writes.append(sequence)
                    self.request_redraw()
                    osc_ok = True
            else:
                osc_ok = write_osc52_clipboard(text)
        return os_ok or osc_ok

    def _selection_is_stale_locked(self, width: int | None = None) -> bool:
        """True when layout version or width changed since selection started (caller holds ``_sel_lock``)."""
        if self._sel_layout_version != self.state.layout_version:
            return True
        return width is not None and self._sel_width is not None and self._sel_width != width

    def _clear_selection_locked(self) -> bool:
        had_visible_selection = (
            self._sel_anchor is not None
            and self._sel_end is not None
            and self._sel_anchor != self._sel_end
        )
        self._sel_anchor = None
        self._sel_end = None
        self._sel_dragging = False
        self._sel_width = None
        return had_visible_selection

    def _has_selection(self) -> bool:
        """True when a non-empty, non-stale transcript text selection is currently active."""
        with self._sel_lock:
            if self._selection_is_stale_locked():
                self._clear_selection_locked()
                return False
            return (
                self._sel_anchor is not None
                and self._sel_end is not None
                and self._sel_anchor != self._sel_end
            )

    def _clear_selection(self) -> bool:
        """Clears any active transcript selection; returns True if a visible selection was active."""
        with self._sel_lock:
            return self._clear_selection_locked()

    def _selection_bounds(
        self, width: int | None = None
    ) -> tuple[tuple[int, int], tuple[int, int]] | None:
        """Returns ordered ``((start_row, start_col), (end_row, end_col))`` or ``None``."""
        with self._sel_lock:
            if self._selection_is_stale_locked(width):
                self._clear_selection_locked()
                return None
            anchor = self._sel_anchor
            end = self._sel_end
        if anchor is None or end is None or anchor == end:
            return None
        return (anchor, end) if anchor <= end else (end, anchor)

    def _row_selection_range(
        self, wrapped_idx: int, line_width: int, *, screen_width: int | None = None
    ) -> tuple[int, int] | None:
        """Returns ``(start_col, end_col)`` display cells selected on ``wrapped_idx``."""
        bounds = self._selection_bounds(width=screen_width)
        if bounds is None:
            return None
        (r0, c0), (r1, c1) = bounds
        if wrapped_idx < r0 or wrapped_idx > r1:
            return None
        if r0 == r1:
            return (c0, c1) if c1 > c0 else None
        if wrapped_idx == r0:
            return (c0, max(c0, line_width))
        if wrapped_idx == r1:
            return (0, c1) if c1 > 0 else None
        return (0, line_width)

    def _rendered_line_text(self, text: str, tag: str, max_text_cols: int) -> str:
        """Returns the exact visible text displayed on one transcript row (no markdown delimiters)."""
        clean = sanitize_tui_text(text)
        if tag in INLINE_MARKUP_TAGS:
            rendered = "".join(seg for seg, _style in parse_inline_segments(clean))
            return clip_display(rendered, max_text_cols)
        return clip_display(clean, max_text_cols)

    def _extract_selected_text(self, w: int) -> str:
        """Extracts clean text across the active transcript selection, joining soft wraps."""
        bounds = self._selection_bounds(width=w)
        if bounds is None:
            return ""
        (r0, c0), (r1, c1) = bounds
        wrapped = self.state.get_wrapped_lines_with_breaks(w)
        if not wrapped or r0 >= len(wrapped):
            return ""
        max_text_cols = max(0, w - 3)
        end_row = min(r1, len(wrapped) - 1)
        pieces: list[str] = []
        for idx in range(r0, end_row + 1):
            raw_text, tag, join_sep = wrapped[idx]
            rendered = self._rendered_line_text(raw_text, tag, max_text_cols)
            line_w = _dwidth(rendered)
            if r0 == r1:
                _, part, _ = split_display_selection(rendered, c0, c1)
            elif idx == r0:
                _, part, _ = split_display_selection(rendered, c0, line_w + 1)
            elif idx == end_row:
                _, part, _ = split_display_selection(rendered, 0, c1)
            else:
                part = rendered
            if idx > r0:
                pieces.append(f"{join_sep}{part}")
            else:
                pieces.append(part)
        return "".join(pieces)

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
            if not curses.has_colors():
                return
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_CYAN, -1)  # User / Heading / Accent
            curses.init_pair(2, curses.COLOR_GREEN, -1)  # Action / Code
            curses.init_pair(3, curses.COLOR_YELLOW, -1)  # Tool / Thought
            curses.init_pair(4, curses.COLOR_RED, -1)  # Error
            curses.init_pair(5, curses.COLOR_BLUE, -1)  # Header / Brand
            curses.init_pair(6, curses.COLOR_WHITE, -1)  # Agent text
            self.has_colors = True
            self._init_extended_colors()
        except curses.error:
            self.has_colors = False
            self.has_extended_colors = False

    def _init_extended_colors(self) -> None:
        colors = getattr(curses, "COLORS", 0)
        pairs = getattr(curses, "COLOR_PAIRS", 0)
        if not (
            isinstance(colors, int) and isinstance(pairs, int) and colors >= 256 and pairs >= 16
        ):
            return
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

    def draw(self, stdscr: Any) -> None:
        """Draws the complete TUI screen: Header, Transcript, Status, and Bottom Input."""
        self._advance_spinner()
        if not stdscr:
            return
        with self._draw_lock:
            stdscr.erase()
            h, w = stdscr.getmaxyx()
            if self._last_screen_size is not None and self._last_screen_size[1] != w:
                self._clear_selection()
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
        title = clip_display(sanitize_tui_text(f" {self.state.title} "), max(0, w - 1))
        _safe(stdscr.addstr, 0, 0, title, curses.A_BOLD)
        _safe(stdscr.addstr, 1, 0, "─" * max(0, w - 1), curses.A_DIM)

    def _screen_layout(self, height: int) -> ScreenLayout:
        """Resolves the row each region occupies for the current input height."""
        input_lines = len(self.state.input_buffer.split("\n"))
        max_box_height = max(1, height - 6)
        box_height = max(1, min(6, input_lines, max_box_height))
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

    def _draw_transcript(self, stdscr: Any, w: int, layout: ScreenLayout) -> None:
        """Draws the scrollable conversation area above the status cockpit."""
        height = max(1, layout.separator_row - 2)
        italic = getattr(curses, "A_ITALIC", 0) or curses.A_UNDERLINE
        visible, total, actual_scroll = self.state.get_visible_slice_with_meta(
            height=height, width=w
        )
        start_idx = 0 if total <= height else max(0, total - actual_scroll - height)
        content_width = max(0, w - 2)
        max_text_cols = max(0, w - 3)
        for index, (text, tag) in enumerate(visible):
            row = 2 + index
            if row >= layout.separator_row:
                break
            wrapped_idx = start_idx + index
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

            rendered_plain = self._rendered_line_text(text, tag, max_text_cols)
            sel_range = self._row_selection_range(
                wrapped_idx, _dwidth(rendered_plain), screen_width=w
            )
            if sel_range is not None:
                before, selected, after = split_display_selection(
                    rendered_plain, sel_range[0], sel_range[1]
                )
                col = 2
                if before:
                    _safe(stdscr.addstr, row, col, before, attr)
                    col += _dwidth(before)
                if selected:
                    _safe(stdscr.addstr, row, col, selected, attr | curses.A_REVERSE)
                    col += _dwidth(selected)
                if after:
                    _safe(stdscr.addstr, row, col, after, attr)
            elif tag in INLINE_MARKUP_TAGS:
                preserve_bg = self.has_extended_colors and tag == "user"
                self._draw_markup_row(stdscr, row, w, text, attr, italic, preserve_bg=preserve_bg)
            else:
                _safe(stdscr.addstr, row, 2, rendered_plain, attr)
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
        if self.has_extended_colors and (ext := _EXTENDED_TAG_STYLE.get(tag)) is not None:
            return self._extended_colored(*ext)
        if (basic := _BASIC_TAG_STYLE.get(tag)) is not None:
            return self._colored(*basic)
        return _PLAIN_TAG_ATTR.get(tag, curses.A_NORMAL)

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
        """Draws one line segment by segment so inline styles survive without overflowing."""
        col = 2
        max_col = w - 1
        for segment, style in parse_inline_segments(sanitize_tui_text(text)):
            if col >= max_col:
                break
            chunk = clip_display(segment, max_col - col)
            if not chunk:
                continue
            _safe(
                stdscr.addstr,
                row,
                col,
                chunk,
                self._styled(attr, style, italic, preserve_bg=preserve_bg),
            )
            col += _dwidth(chunk)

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

    def _draw_status(self, stdscr: Any, w: int, layout: ScreenLayout) -> None:
        """Draws the path line and the reverse-video telemetry bar."""
        max_cols = max(0, w - 1)
        _safe(stdscr.addstr, layout.separator_row, 0, "─" * max_cols, curses.A_DIM)
        if path := self._path_label():
            clipped_path = clip_display(sanitize_tui_text(f" {path} "), max_cols)
            _safe(stdscr.addstr, layout.path_row, 0, clipped_path, curses.A_DIM)
        raw_status = " " + " · ".join(self._status_parts()) + " "
        clipped_status = clip_display(sanitize_tui_text(raw_status), max_cols)
        _safe(stdscr.addstr, layout.telemetry_row, 0, clipped_status, curses.A_REVERSE)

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
        if notice := state.active_status_notice():
            parts.append(notice)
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
        if not self._mouse_enabled:
            parts.append("mouse: off")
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
            parts.append("[Esc / Ctrl+C to cancel]")
        return parts

    def _model_label(self) -> str:
        """Provider-qualified model name, without repeating a provider already in the id."""
        state = self.state
        if state.provider_name and state.model_name:
            if state.model_name.lower().startswith(state.provider_name.lower() + "/"):
                return state.model_name
            return f"{state.provider_name}/{state.model_name}"
        return state.model_name or state.provider_name

    def _draw_autocomplete(self, stdscr: Any, w: int, layout: ScreenLayout) -> None:
        """Draws the floating file/command menu above the input box."""
        if layout.separator_row < 6:
            return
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
        max_rows = max(1, separator_row - 5)
        limit = min(len(matches), max_rows)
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
        title = sanitize_tui_text(self._menu_title(menu_kind, is_file))
        dash_count = max(0, width - 2 - _dwidth(title) - 2)
        frame = clip_display("┌─" + title + "─" * dash_count + "┐", width)
        stdscr.addstr(top, 0, frame, curses.A_DIM)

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
        inner_w = max(0, width - 2)
        clean_cmd = sanitize_tui_text(command)
        clean_desc = sanitize_tui_text(description)
        cmd_col = _pad_display(clip_display(clean_cmd, column_width), column_width)
        content = _pad_display(clip_display(f"{prefix}{cmd_col} {clean_desc}", inner_w), inner_w)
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
        inner_w = max(0, width - 2)
        padded_tip = _pad_display(clip_display(tip, inner_w), inner_w)
        separator_row = top + 1 + rows
        stdscr.addstr(separator_row, 0, ("├" + "─" * inner_w + "┤")[:width], curses.A_DIM)
        stdscr.addstr(separator_row + 1, 0, "│", curses.A_DIM)
        stdscr.addstr(separator_row + 1, 1, padded_tip, curses.A_DIM)
        stdscr.addstr(separator_row + 1, width - 1, "│", curses.A_DIM)
        stdscr.addstr(top + height - 1, 0, ("└" + "─" * inner_w + "┘")[:width], curses.A_DIM)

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

    def _input_window_first_line(self, caret_line: int, layout: ScreenLayout) -> int:
        """Returns the index of the first input line the box shows, keeping the caret in view."""
        box_height = layout.input_box_height
        last_start = max(0, layout.input_lines - box_height)
        return max(0, min(caret_line - box_height + 1, last_start))

    def _draw_confirm_input(self, stdscr: Any, w: int, layout: ScreenLayout) -> None:
        """Draws the y/N confirmation prompt in the input area."""
        assert self._confirm_prompt is not None
        suffix = " [y/N] "
        max_prompt = max(4, w - len(suffix) - 2)
        raw_prompt = sanitize_tui_text(self._confirm_prompt)
        if _dwidth(raw_prompt) > max_prompt:
            raw_prompt = clip_display(raw_prompt, max(1, max_prompt - 3)) + "..."
        label = clip_display(f"{raw_prompt}{suffix}", max(0, w - 1))
        y = layout.input_start_row
        try:
            stdscr.addstr(y, 0, label, curses.A_BOLD)
            stdscr.move(y, min(w - 1, _dwidth(label)))
        except curses.error:
            pass

    def _draw_secret_input(self, stdscr: Any, w: int, layout: ScreenLayout) -> None:
        """Draws the masked secret prompt in the input area."""
        assert self._secret_prompt is not None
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

    def _draw_input(self, stdscr: Any, w: int, layout: ScreenLayout) -> None:
        """Draws the bottom-anchored prompt and places the cursor."""
        if self._confirm_prompt is not None:
            self._draw_confirm_input(stdscr, w, layout)
            return
        if self._secret_prompt is not None:
            self._draw_secret_input(stdscr, w, layout)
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
                visible_text = clip_display(
                    sanitize_tui_text(text[start : start + available]),
                    max(0, w - len(label) - 1),
                )
                stdscr.addstr(y, len(label), visible_text)
            if cursor := self._cursor_position(w, layout, available, len(prompt)):
                stdscr.move(*cursor)
        except curses.error:
            pass

    def _cursor_position(
        self, w: int, layout: ScreenLayout, available: int, prompt_width: int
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
            return self._handle_resize()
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
            return self._handle_resize()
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

    def _handle_menu_click(
        self,
        x: int,
        y: int,
        w: int,
        layout: ScreenLayout,
        on_user_submit: Callable[[str], None],
    ) -> tuple[bool, bool]:
        """Handles a click inside an open autocomplete menu.

        Returns ``(consumed, should_continue)``.
        """
        file_matches = self.state.get_matching_file_tags()
        cmd_matches = [] if file_matches else self.state.get_matching_commands()
        matches = file_matches or cmd_matches
        if not matches:
            return False, True

        visible, _selected, start = self._visible_menu_window(matches, layout.separator_row)
        box_height = len(visible) + 4
        box_width = max(10, w - 1)
        top = max(1, layout.separator_row - box_height)
        if not (0 <= x < box_width and top + 1 <= y <= top + len(visible)):
            return False, True

        clicked_idx = start + (y - (top + 1))
        self.state.selected_command_idx = clicked_idx
        if file_matches:
            self.state.complete_selected_file_tag()
            return True, True

        selected_cmd, _ = matches[clicked_idx]
        if _is_subcommand_root(selected_cmd) and self.state.input_buffer.strip() != selected_cmd:
            self._complete_command_keeping_value_menu()
            return True, True
        if self.state.input_buffer.strip() != selected_cmd:
            self.state.complete_selected_command()
            return True, True
        if _is_subcommand_root(selected_cmd):
            self._complete_command_keeping_value_menu()
            return True, True
        if self.state.turn_active:
            self.state.add_system("⏳ Turn is running (press Esc or Ctrl+C to cancel)")
            return True, True

        self.state.complete_selected_command()
        user_text = self.state.clear_input()
        if not user_text:
            return True, True
        if user_text.lower() in ("/exit", "/quit"):
            return True, False
        on_user_submit(user_text)
        return True, True

    def _handle_input_box_click(self, x: int, y: int, w: int, layout: ScreenLayout) -> None:
        """Repositions the caret when the user clicks inside the input box."""
        if not (layout.input_start_row <= y < layout.input_start_row + layout.input_box_height):
            return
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

    def _screen_to_transcript_pos(
        self, x: int, y: int, *, clamp_y: bool = False
    ) -> tuple[int, int] | None:
        """Maps a screen ``(x, y)`` coordinate into ``(wrapped_line_idx, text_col)``."""
        size = self._screen_size()
        if size is None:
            return None
        h, w = size
        layout = self._screen_layout(h)
        if layout.separator_row <= 2:
            return None
        if clamp_y:
            y = max(2, min(layout.separator_row - 1, y))
        elif not (2 <= y < layout.separator_row):
            return None

        height = max(1, layout.separator_row - 2)
        visible, total, actual_scroll = self.state.get_visible_slice_with_meta(
            height=height, width=w
        )
        if not visible or total <= 0:
            return None
        start_idx = 0 if total <= height else max(0, total - actual_scroll - height)
        wrapped_idx = start_idx + (y - 2)
        max_text_cols = max(0, w - 3)
        if wrapped_idx >= total:
            last_text, last_tag = visible[-1]
            last_w = _dwidth(self._rendered_line_text(last_text, last_tag, max_text_cols))
            return total - 1, last_w
        text_col = max(0, min(max_text_cols, x - 2))
        return wrapped_idx, text_col

    def _handle_mouse_click(
        self,
        x: int,
        y: int,
        on_user_submit: Callable[[str], None],
        *,
        start_drag: bool = True,
    ) -> bool:
        """Handles a left mouse press on a menu row, input box, or transcript (starting selection).

        Returns False only if a double/repeat click submits ``/exit`` or ``/quit``.
        """
        if self._confirm_prompt is not None or self._secret_prompt is not None:
            return True
        self._clear_selection()
        size = self._screen_size()
        if size is None:
            return True
        h, w = size
        layout = self._screen_layout(h)

        consumed, should_continue = self._handle_menu_click(x, y, w, layout, on_user_submit)
        if consumed:
            return should_continue

        if layout.input_start_row <= y < layout.input_start_row + layout.input_box_height:
            self._handle_input_box_click(x, y, w, layout)
            return True

        if start_drag:
            layout_version = self.state.layout_version
            pos = self._screen_to_transcript_pos(x, y)
            if pos is not None:
                with self._sel_lock:
                    if layout_version == self.state.layout_version:
                        self._sel_anchor = pos
                        self._sel_end = pos
                        self._sel_dragging = True
                        self._sel_layout_version = layout_version
                        self._sel_width = w
        return True

    def _handle_mouse_drag(self, x: int, y: int) -> bool:
        """Extends an active transcript drag selection."""
        if self._confirm_prompt is not None or self._secret_prompt is not None:
            return True
        with self._sel_lock:
            if not self._sel_dragging:
                return True
            if self._selection_is_stale_locked():
                self._clear_selection_locked()
                return True
        pos = self._screen_to_transcript_pos(x, y, clamp_y=True)
        if pos is not None:
            with self._sel_lock:
                if self._sel_dragging and not self._selection_is_stale_locked():
                    self._sel_end = pos
        return True

    def _handle_mouse_release(self, x: int, y: int) -> bool:
        """Finalizes a transcript drag selection and copies the selected text to clipboard."""
        with self._sel_lock:
            if not self._sel_dragging:
                return True
            if self._selection_is_stale_locked():
                self._clear_selection_locked()
                return True
        pos = self._screen_to_transcript_pos(x, y, clamp_y=True)
        with self._sel_lock:
            if not self._sel_dragging:
                return True
            if self._selection_is_stale_locked():
                self._clear_selection_locked()
                return True
            if pos is not None:
                self._sel_end = pos
            self._sel_dragging = False

        if not self._has_selection():
            self._clear_selection()
            return True

        size = self._screen_size()
        if size is None:
            return True
        _h, w = size
        selected = self._extract_selected_text(w)
        if not selected:
            self._clear_selection()
            return True

        if self.copy_text(selected):
            self.state.set_status_notice(f"📋 Copied {len(selected):,} chars")
        else:
            self.state.set_status_notice("⚠️ Clipboard unavailable (try /mouse off)")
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
        """Dispatches a decoded raw mouse button press (wheel, left click, or left drag)."""
        if base_button == 64:
            self.state.scroll_up(3)
        elif base_button == 65:
            self.state.scroll_down(3)
        elif base_button == 32:
            return self._handle_mouse_drag(mx, my)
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
            elif bstate & getattr(curses, "REPORT_MOUSE_POSITION", 0):
                return True, self._handle_mouse_drag(mx, my)
            elif bstate & getattr(curses, "BUTTON1_RELEASED", 0):
                return True, self._handle_mouse_release(mx, my)
            elif bstate & _mouse_left_click_mask():
                is_press = bool(bstate & getattr(curses, "BUTTON1_PRESSED", 0))
                return True, self._handle_mouse_click(mx, my, on_user_submit, start_drag=is_press)
            return True, True

        if isinstance(ch, str) and (mouse_match := SGR_MOUSE_PATTERN.match(ch)):
            raw_button = int(mouse_match.group(1))
            mx = int(mouse_match.group(2)) - 1
            my = int(mouse_match.group(3)) - 1
            if mouse_match.group(4) == "m":
                return True, self._handle_mouse_release(mx, my)
            base_button = raw_button & ~28
            return True, self._dispatch_raw_mouse_button(base_button, mx, my, on_user_submit)

        if isinstance(ch, str) and len(ch) == 6 and ch.startswith("\x1b[M"):
            cb = ord(ch[3])
            if cb >= 32:
                raw_btn = cb - 32
                mx = ord(ch[4]) - 33
                my = ord(ch[5]) - 33
                if (raw_btn & 3) == 3 and not (raw_btn & 64):
                    return True, self._handle_mouse_release(mx, my)
                base_button = raw_btn & ~28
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
            return self._handle_resize()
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

    def _edit_action(self, action: Callable[[], Any]) -> bool:
        """Runs a state mutation that keeps the interactive session running."""
        action()
        return True

    def _handle_resize(self) -> bool:
        """Clears the screen and active selection on terminal resize."""
        self._clear_selection()
        if self.stdscr:
            self.stdscr.clear()
        return True

    def _handle_paste_shortcut(self) -> bool:
        """Handles Ctrl+V / Alt+V clipboard paste."""
        if self._on_paste is not None:
            self._on_paste()
        else:
            self._default_clipboard_paste()
        return True

    def _handle_copy_shortcut(self) -> bool:
        """Handles Ctrl+Y: copies active transcript selection, or the last assistant response."""
        if self._has_selection():
            size = self._screen_size()
            width = size[1] if size is not None else 80
            selected = self._extract_selected_text(width)
            self._clear_selection()
            if selected:
                if self.copy_text(selected):
                    self.state.set_status_notice(f"📋 Copied selection ({len(selected):,} chars)")
                else:
                    self.state.set_status_notice("⚠️ Clipboard unavailable (try /mouse off)")
                return True

        text = self.state.get_last_assistant_text()
        if not text:
            self.state.set_status_notice("ℹ️ Nothing to copy yet")
            return True

        if self.copy_text(text):
            self.state.set_status_notice(f"📋 Copied last response ({len(text):,} chars)")
        else:
            self.state.set_status_notice("⚠️ Clipboard unavailable (try /mouse off)")
        return True

    def _handle_enter(self, on_user_submit: Callable[[str], None]) -> bool:
        """Opens a subcommand value menu, completes @file, or submits the prompt."""
        if self.state.turn_active:
            self.state.add_system("⏳ Turn is running (press Esc or Ctrl+C to cancel)")
            return True
        if self.state.get_matching_file_tags():
            self.state.complete_selected_file_tag()
            return True
        cmd_matches = self.state.get_matching_commands()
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

    def _handle_tab(self) -> bool:
        """Completes a unique menu match or cycles forward through suggestions."""
        file_matches = self.state.get_matching_file_tags()
        if file_matches:
            if len(file_matches) == 1:
                self.state.complete_selected_file_tag()
            else:
                self.state.select_next_command()
            return True
        cmd_matches = self.state.get_matching_commands()
        if cmd_matches:
            if len(cmd_matches) == 1:
                self._complete_command_keeping_value_menu()
            else:
                self.state.select_next_command()
        return True

    def _handle_up(self) -> bool:
        """Selects the previous menu entry when open, else moves the caret up."""
        if self.state.get_matching_file_tags() or self.state.get_matching_commands():
            self.state.select_prev_command()
        else:
            self.state.move_cursor_up()
        return True

    def _handle_down(self) -> bool:
        """Selects the next menu entry when open, else moves the caret down."""
        if self.state.get_matching_file_tags() or self.state.get_matching_commands():
            self.state.select_next_command()
        else:
            self.state.move_cursor_down()
        return True

    def _handle_shift_tab(self) -> bool:
        """Selects the previous menu entry when open; never scrolls the transcript."""
        if self.state.get_matching_file_tags() or self.state.get_matching_commands():
            self.state.select_prev_command()
        return True

    def _handle_right(self) -> bool:
        """Completes the selected menu entry when open, else moves the caret right."""
        if self.state.get_matching_file_tags():
            self.state.complete_selected_file_tag()
        elif self.state.get_matching_commands():
            self._complete_command_keeping_value_menu()
        else:
            self.state.move_cursor_right()
        return True

    def _handle_escape(self) -> bool:
        """Dismisses selection or open menus first; only cancels an active turn when nothing is open."""
        if self._clear_selection():
            return True
        if self.state.get_matching_file_tags():
            if tag_info := self.state.get_current_file_tag_query():
                self.state.truncate_input(tag_info[0])
            return True
        if self.state.get_matching_commands():
            self.state.clear_input()
            return True
        if self.state.turn_active:
            self._cancel_requested = True
            return True
        if self.state.input_buffer:
            self.state.clear_input()
        return True

    def handle_key(self, ch: str | int, on_user_submit: Callable[[str], None]) -> bool:
        """Processes a single keystroke event.

        Returns False if the interactive session should terminate (e.g. /exit), else True.
        """
        if self._handle_bracketed_paste_key(ch):
            return True

        ch = _normalize_key_event(ch)

        if ch == curses.KEY_RESIZE:
            return self._handle_resize()

        handled_mouse, should_continue = self._handle_mouse_event(ch, on_user_submit)
        if handled_mouse:
            return should_continue

        if self._confirm_prompt is not None:
            return self._handle_confirm_key(ch)

        if self._secret_prompt is not None:
            return self._handle_secret_key(ch)

        if (handler := _KEY_DISPATCH.get(ch)) is not None:
            return handler(self, on_user_submit)

        if isinstance(ch, str) and ch.isprintable():
            self._clear_selection()
            self.state.handle_input_char(ch)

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

    def _submit_in_background(self, text: str, on_user_submit: Callable[[str], None]) -> None:
        """Runs ``on_user_submit`` on a daemon worker thread so the UI stays responsive."""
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

    def _configure_mouse(self) -> tuple[bool, bool]:
        """Enables direct SGR mouse tracking with wheel (64/65) and button-drag motion (1002)."""
        if not self._mouse_enabled:
            return False, False
        # Prefer direct SGR mouse tracking (1000+1006+1002) consistently across both
        # macOS system ncurses (mouse v1) and Linux/Homebrew ncurses (mouse v2), where
        # curses.ALL_MOUSE_EVENTS omits REPORT_MOUSE_POSITION / button-drag motion.
        _write_terminal_control(SGR_MOUSE_ENABLE)
        return False, True

    def _configure_terminal(self, stdscr: Any) -> tuple[bool, bool, tuple[int, list[Any]] | None]:
        """Configures curses modes, mouse tracking, timeouts, and termios settings."""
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
        curses_mouse_enabled, direct_sgr_mouse_enabled = self._configure_mouse()
        self._curses_mouse_active = curses_mouse_enabled
        self._direct_sgr_mouse_active = direct_sgr_mouse_enabled
        if hasattr(stdscr, "timeout"):
            stdscr.timeout(INPUT_TIMEOUT_MS)
        _reset_key_reporting()
        saved_termios = _disable_termios_vlnext()
        return curses_mouse_enabled, direct_sgr_mouse_enabled, saved_termios

    def _restore_terminal(
        self,
        curses_mouse_enabled: bool,
        direct_sgr_mouse_enabled: bool,
        saved_termios: tuple[int, list[Any]] | None,
    ) -> None:
        """Restores terminal modes, finishes modal prompts, and joins the worker thread."""
        self._in_bracketed_paste = False
        self._paste_last_was_cr = False
        self._pending_escape = ""
        self._clear_selection()
        self._finish_confirm_prompt(False)
        self._finish_secret_prompt(None)
        if self.worker_thread and self.worker_thread.is_alive():
            self._cancel_requested = True
            self.worker_thread.join(timeout=5.0)
        with self._terminal_action_lock:
            self._pending_mouse_mode = None
        self._flush_pending_osc52_writes()
        _write_terminal_control(BRACKETED_PASTE_DISABLE)
        if direct_sgr_mouse_enabled or self._direct_sgr_mouse_active:
            _write_terminal_control(SGR_MOUSE_DISABLE)
            self._direct_sgr_mouse_active = False
        if (curses_mouse_enabled or self._curses_mouse_active) and hasattr(curses, "mousemask"):
            try:
                curses.mousemask(0)
            except curses.error:
                pass
            self._curses_mouse_active = False
        _restore_termios_attrs(saved_termios)
        _reset_key_reporting()

    def _handle_keyboard_interrupt(self) -> bool:
        """Handles Ctrl+C: dismisses modal prompts or aborts active turn; exits when idle."""
        self._in_bracketed_paste = False
        self._paste_last_was_cr = False
        self._pending_escape = ""
        if self._confirm_prompt is not None:
            self._finish_confirm_prompt(False)
            self.draw(self.stdscr)
            return True
        if self._secret_prompt is not None:
            self._finish_secret_prompt(None)
            self.draw(self.stdscr)
            return True
        if self.state.turn_active:
            self._cancel_requested = True
            self.state.add_system("⚠️ Cancellation requested...")
            self.draw(self.stdscr)
            return True
        return False

    def _handle_read_timeout(self, stdscr: Any, submit: Callable[[str], None]) -> bool:
        """Flushes buffered escape prefixes or redraws animated/streaming state on poll timeout."""
        self._flush_pending_terminal_actions()
        if self._pending_escape:
            pending_esc = self._pending_escape
            self._pending_escape = ""
            if not self._in_bracketed_paste and not self._dispatch_input_events(
                list(_split_escape_events(pending_esc)), submit
            ):
                return False
            self._redraw_requested = False
            self.draw(stdscr)
            return True
        if (
            self.state.turn_active
            or self._redraw_requested
            or self.state.has_expired_status_notice()
        ):
            self._redraw_requested = False
            self.draw(stdscr)
        return True

    def _event_loop(self, stdscr: Any, submit: Callable[[str], None]) -> None:
        """Main polling and input dispatch loop."""
        while True:
            self._flush_pending_terminal_actions()
            if self._redraw_requested:
                self._redraw_requested = False
                self.draw(stdscr)

            try:
                ch = stdscr.get_wch()
            except EOFError:
                break
            except KeyboardInterrupt:
                if not self._handle_keyboard_interrupt():
                    break
                continue
            except curses.error:
                if not self._handle_read_timeout(stdscr, submit):
                    break
                continue

            events = self._collect_input_events(stdscr, ch)
            if not events:
                continue
            if not self._dispatch_input_events(events, submit):
                break
            self.draw(stdscr)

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
            self._submit_in_background(text, on_user_submit)

        def _main(stdscr: Any) -> None:
            self._ui_thread_id = threading.get_ident()
            curses_mouse_enabled, direct_sgr_mouse_enabled, saved_termios = (
                self._configure_terminal(stdscr)
            )
            self.draw(stdscr)
            _write_terminal_control(BRACKETED_PASTE_ENABLE)

            if initial_instruction and initial_instruction.strip():
                _execute_submit(initial_instruction.strip())

            try:
                self._event_loop(stdscr, _execute_submit)
            finally:
                self._restore_terminal(
                    curses_mouse_enabled, direct_sgr_mouse_enabled, saved_termios
                )

        curses.wrapper(_main)
