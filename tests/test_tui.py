from __future__ import annotations

import contextlib
import io
import unicodedata
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

from core.commands import Command
from core.interactive import COMMAND_SPECS
from core.skills import Skill
from core.tui import (
    BRACKETED_PASTE_DISABLE,
    BRACKETED_PASTE_ENABLE,
    BRACKETED_PASTE_END,
    BRACKETED_PASTE_START,
    INPUT_TIMEOUT_MS,
    SPINNER_FRAMES,
    SPINNER_INTERVAL,
    CursesTUI,
    TUILine,
    TUIState,
    _read_pending,
    _split_escape_events,
    decode_terminal_sequence,
    parse_inline_segments,
    render_markdown_table,
)


def display_width(text: str) -> int:
    """Terminal cells occupied by text; wide chars count 2, combining marks 0."""
    return sum(
        0
        if unicodedata.combining(ch)
        else (2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1)
        for ch in text
    )


def status_bar_text(mock_stdscr) -> str:
    """The most recently drawn reverse-video status bar text."""
    import curses

    texts = [
        call.args[2]
        for call in mock_stdscr.addstr.call_args_list
        if len(call.args) >= 4 and call.args[3] == curses.A_REVERSE
    ]
    if not texts:
        raise AssertionError("no status bar was drawn")
    return texts[-1]


class TestMarkdownTable(unittest.TestCase):
    def test_never_exceeds_max_width_across_widths_and_column_counts(self):
        """Invariant: no rendered line is wider than max_width, for any width/column count.

        Property-style rather than a fixed sample: the per-column width floor means an
        n-column table can never render narrower than 6n+1 cells, so the renderer must
        shed columns rather than let the box art overflow the pane.
        """
        longest_cell = "x" * 40
        for num_cols in range(1, 6):
            headers = [f"H{i}" for i in range(num_cols)]
            rows = [[longest_cell] * num_cols]
            for max_width in range(1, 90):
                lines = render_markdown_table(headers, rows, max_width=max_width)
                if not lines:
                    continue
                widest = max(display_width(line.text) for line in lines)
                self.assertLessEqual(
                    widest,
                    max_width,
                    f"{num_cols} cols at max_width={max_width} rendered {widest} cells",
                )

    def test_wide_characters_align_to_equal_display_width(self):
        """Invariant: every line of a CJK table has identical display width."""
        lines = render_markdown_table(["名前", "Qty"], [["田中太郎", "1"]], max_width=40)
        widths = {display_width(line.text) for line in lines}
        self.assertEqual(len(widths), 1, f"ragged box, display widths were {widths}")

    def test_wide_characters_preserved_when_not_truncated(self):
        """Invariant: cells that fit keep their characters intact (no mojibake/clipping)."""
        lines = render_markdown_table(["名前"], [["東京都"]], max_width=40)
        body = [line.text for line in lines if "東京都" in line.text]
        self.assertEqual(len(body), 1)
        self.assertIn("東京都", body[0])

    def test_ragged_rows_are_padded_to_header_count(self):
        """Invariant: rows with too few cells render blanks for the missing ones."""
        lines = render_markdown_table(["A", "B", "C"], [["1", "2"], ["3"]], max_width=40)
        self.assertEqual(
            [line.text for line in lines],
            [
                "┌─────┬─────┬─────┐",
                "│ A   │ B   │ C   │",
                "├─────┼─────┼─────┤",
                "│ 1   │ 2   │     │",
                "│ 3   │     │     │",
                "└─────┴─────┴─────┘",
            ],
        )

    def test_extra_cells_are_truncated_to_header_count(self):
        """Invariant: rows with too many cells drop the surplus columns."""
        lines = render_markdown_table(["A", "B"], [["1", "2", "3", "4"]], max_width=40)
        self.assertEqual(
            [line.text for line in lines],
            [
                "┌─────┬─────┐",
                "│ A   │ B   │",
                "├─────┼─────┤",
                "│ 1   │ 2   │",
                "└─────┴─────┘",
            ],
        )

    def test_wide_characters_truncate_on_character_boundary(self):
        """Invariant: truncating a wide-char cell never splits a character or overflows."""
        # Column is forced narrow so the long CJK cell must be truncated.
        lines = render_markdown_table(["H"], [["東京都渋谷区神南"]], max_width=12)
        self.assertTrue(lines)
        for line in lines:
            self.assertLessEqual(display_width(line.text), 12)
        body = [line.text for line in lines if "…" in line.text]
        self.assertTrue(body, "expected an elision marker on the truncated cell")
        # The truncated cell must keep whole characters and an intact marker.
        cell = body[0].strip("│").strip()
        self.assertTrue(cell.endswith("…"), f"cell should end with an elision marker: {cell!r}")
        for ch in cell[:-1]:
            self.assertIn(ch, "東京都渋谷区神南", "truncation split a character")

    def test_ascii_truncation_adds_elision_marker(self):
        """Invariant: over-long ASCII cells are truncated with a visible marker."""
        lines = render_markdown_table(["H"], [["abcdefghijklmnop"]], max_width=12)
        body = [line.text for line in lines if "…" in line.text]
        self.assertEqual(len(body), 1)
        self.assertLessEqual(display_width(body[0]), 12)

    def test_no_columns_returns_no_lines(self):
        """Invariant: an empty header list renders nothing rather than a broken box."""
        self.assertEqual(render_markdown_table([], [["a"]], max_width=40), [])


class TestTUIInterrupt(unittest.TestCase):
    def test_ctrl_c_during_turn_is_handled_without_crashing(self):
        """Invariant: Ctrl+C mid-turn aborts the turn and keeps the session alive.

        Regression guard: the TUI reimplements the step loop instead of reusing
        _execute_steps, so it must handle KeyboardInterrupt itself. It is not an
        Exception subclass and would otherwise escape through curses.wrapper,
        leaving the terminal in an unknown state.
        """
        import tempfile
        from pathlib import Path

        from core.harness import Harness
        from core.model import MockModel

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            harness = Harness(
                model=MockModel(script=[("thinking", [])]),
                workspace_dir=tmp_path / "ws",
                global_dir=tmp_path / "global",
                runs_dir=tmp_path / "runs",
                sandbox=False,
                verbose=False,
            )

            steps = {"n": 0}

            def boom_step(self, step_index):
                steps["n"] += 1
                raise KeyboardInterrupt

            captured = {}

            def mock_tui_run(tui_instance, on_user_submit, initial_instruction=None):
                captured["state"] = tui_instance.state
                on_user_submit("do the thing")

            with patch("core.loop.AgentLoop.step", boom_step):
                with patch("core.tui.CursesTUI.run", side_effect=mock_tui_run, autospec=True):
                    try:
                        harness.run_tui()
                    except KeyboardInterrupt:
                        # An escaping Ctrl+C aborts the whole pytest session, so convert
                        # it into an ordinary failure to keep the rest of the run intact.
                        self.fail(
                            "KeyboardInterrupt escaped Harness.run_tui; the TUI turn loop "
                            "must catch it instead of unwinding through curses.wrapper"
                        )

            self.assertEqual(steps["n"], 1, "turn should abort on the first Ctrl+C")
            lines = [line.text for line in captured["state"].lines]
            self.assertTrue(
                any("interrupted by user" in text for text in lines),
                f"expected an interruption notice, got {lines}",
            )

    def test_ctrl_c_during_tool_execution_repairs_dangling_tool_calls(self):
        """Invariant: interrupting during tool dispatch leaves no unmatched tool_call.

        Reproduces the real hazard: loop.step records the assistant message (with
        tool_calls) before dispatching, so a Ctrl+C inside dispatch would otherwise
        leave a tool_call with no tool message, which chat APIs reject with a 400 --
        i.e. the user presses Ctrl+C to recover and the session stays broken.
        """
        import tempfile
        from pathlib import Path

        from core.harness import Harness
        from core.model import MockModel
        from core.types import ToolCall

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            harness = Harness(
                model=MockModel(
                    script=[
                        (
                            "running a command",
                            [ToolCall(id="c1", name="bash", arguments={"command": "ls"})],
                        )
                    ]
                ),
                workspace_dir=tmp_path / "ws",
                global_dir=tmp_path / "global",
                runs_dir=tmp_path / "runs",
                sandbox=False,
                verbose=False,
            )

            captured = {}

            def mock_tui_run(tui_instance, on_user_submit, initial_instruction=None):
                captured["state"] = tui_instance.state
                on_user_submit("run ls")

            def boom_dispatch(self, tool_call, step_index):
                raise KeyboardInterrupt

            with patch("core.tools.ToolRegistry.dispatch", boom_dispatch):
                with patch("core.tui.CursesTUI.run", side_effect=mock_tui_run, autospec=True):
                    try:
                        harness.run_tui()
                    except KeyboardInterrupt:
                        self.fail("KeyboardInterrupt escaped Harness.run_tui")

            lines = [line.text for line in captured["state"].lines]
            self.assertTrue(
                any("interrupted by user" in text for text in lines),
                f"expected an interruption notice, got {lines}",
            )
            self.assertTrue(
                any("Dropped 1 incomplete message" in text for text in lines),
                f"the dangling tool_call should have been trimmed, got {lines}",
            )

    def test_esc_during_turn_cancels_turn_without_crashing_or_exiting_session(self):
        """Invariant: Esc mid-turn cancels the turn cleanly, drops dangling messages, and keeps the session active."""
        import tempfile
        from pathlib import Path

        from core.harness import Harness
        from core.model import MockModel
        from core.types import ToolCall

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            harness = Harness(
                model=MockModel(
                    script=[
                        (
                            "step 1 output",
                            [ToolCall(id="c1", name="bash", arguments={"command": "echo step1"})],
                        ),
                        (
                            "step 2 output",
                            [ToolCall(id="c2", name="bash", arguments={"command": "echo step2"})],
                        ),
                    ]
                ),
                workspace_dir=tmp_path / "ws",
                global_dir=tmp_path / "global",
                runs_dir=tmp_path / "runs",
                sandbox=False,
                verbose=False,
            )

            captured = {}
            call_count = {"n": 0}

            def mock_check_cancel(tui_self):
                call_count["n"] += 1
                return call_count["n"] >= 2

            def mock_tui_run(tui_instance, on_user_submit, initial_instruction=None):
                captured["state"] = tui_instance.state
                captured["tui"] = tui_instance
                on_user_submit("run two steps")

            with patch("core.tui.CursesTUI.check_cancel_requested", mock_check_cancel):
                with patch("core.tui.CursesTUI.run", side_effect=mock_tui_run, autospec=True):
                    harness.run_tui()

            lines = [line.text for line in captured["state"].lines]
            self.assertTrue(
                any("Turn cancelled by user (Esc)" in text for text in lines),
                f"expected a cancellation notice, got {lines}",
            )
            self.assertFalse(captured["state"].turn_active)

    def test_read_pending_keeps_the_window_timeout(self):
        """Invariant: polling for input hands the read timeout back, so the screen keeps repainting."""
        import curses

        # 1. A window with a 50 ms timeout gets it back after the poll
        window = MagicMock()
        window.gettimeout.return_value = 50
        window.get_wch.side_effect = curses.error("no input")
        self.assertEqual(_read_pending(window), [])
        window.timeout.assert_called_once_with(50)
        window.nodelay.assert_called_once_with(True)

        # 2. A window with no timeout is left blocking again
        window = MagicMock()
        window.gettimeout.return_value = -1
        window.get_wch.side_effect = curses.error("no input")
        self.assertEqual(_read_pending(window), [])
        window.nodelay.assert_any_call(False)

        # 3. The characters that were pending are returned
        window = MagicMock()
        window.gettimeout.return_value = 50
        window.get_wch.side_effect = ["\x1b", "[", "A", curses.error("end")]
        self.assertEqual(_read_pending(window), ["\x1b", "[", "A"])
        window.timeout.assert_called_once_with(50)

    def test_check_cancel_requested_variants(self):
        """Invariant: the cancel flag is consumed once and the curses window is never read off-thread."""
        import curses

        state = TUIState()
        tui = CursesTUI(state)

        # 1. No cancel requested -> False
        self.assertFalse(tui.check_cancel_requested())

        # 2. A pending cancel is reported once and then consumed
        tui._cancel_requested = True
        self.assertTrue(tui.check_cancel_requested())
        self.assertFalse(tui.check_cancel_requested())

        # 3. The window is never read: the main thread owns the keyboard
        mock_scr = MagicMock()
        mock_scr.get_wch.side_effect = curses.error("no input")
        tui.stdscr = mock_scr
        self.assertFalse(tui.check_cancel_requested())
        mock_scr.get_wch.assert_not_called()

        # 4. Esc during a turn sets the flag the worker thread polls
        state.turn_active = True
        self.assertTrue(tui.handle_key(27, lambda _t: None))
        self.assertTrue(tui.check_cancel_requested())
        self.assertFalse(tui._cancel_requested)

    def test_status_bar_displays_running_indicator_when_turn_active(self):
        """Invariant: status bar states Esc's real timing and points at Ctrl+C for immediate abort."""
        state = TUIState()
        state.turn_active = True
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 120)
        tui = CursesTUI(state)
        tui.draw(mock_stdscr)

        calls = mock_stdscr.addstr.call_args_list
        rendered_texts = [
            c.args[2] for c in calls if len(c.args) >= 3 and isinstance(c.args[2], str)
        ]
        joined = " ".join(rendered_texts)
        self.assertIn("running", joined)
        # Esc and Ctrl+C share unified immediate cancellation semantics.
        self.assertIn("[Esc / Ctrl+C to cancel]", joined)
        self.assertNotIn("Esc cancels after current step", joined)

    def test_status_bar_starts_with_spinner_frame_and_running_when_turn_active(self):
        """Invariant: the first status field is the spinner frame followed by the word running."""
        state = TUIState()
        state.turn_active = True
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 120)
        clock = [0.0]
        with patch("core.tui.runner.time.monotonic", side_effect=lambda: clock[0]):
            tui = CursesTUI(state)
            tui.draw(mock_stdscr)

        status = status_bar_text(mock_stdscr)
        # 1. The spinner leads the bar so a narrow terminal cannot truncate it away.
        self.assertTrue(status.startswith(f" {SPINNER_FRAMES[0]} running "))
        # 2. The cancel hint uses the unified Esc / Ctrl+C copy without duplicating 'running'.
        self.assertIn("[Esc / Ctrl+C to cancel]", status)
        self.assertNotIn("[running ·", status)

    def test_status_bar_has_no_spinner_when_no_turn_active(self):
        """Invariant: an idle status bar shows no spinner frame and is unchanged otherwise."""
        state = TUIState()
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 120)
        tui = CursesTUI(state)
        tui.draw(mock_stdscr)

        status = status_bar_text(mock_stdscr)
        # 1. No spinner glyph leaks into the idle bar.
        for frame in SPINNER_FRAMES:
            self.assertNotIn(frame, status)
        # 2. The idle bar is exactly what it was before the spinner existed.
        self.assertEqual(status, " context: 0 / 0 (0.0%) ")

    def test_advance_spinner_steps_frame_per_interval_and_wraps(self):
        """Invariant: one frame per whole interval, remainder kept, last frame wraps to first."""
        state = TUIState()
        # 1. Less than a full interval leaves the frame alone.
        state.advance_spinner(SPINNER_INTERVAL / 2)
        self.assertEqual(state.spinner_frame, 0)
        self.assertAlmostEqual(state.spinner_elapsed, SPINNER_INTERVAL / 2)
        # 2. The saved remainder completes an interval and advances exactly one frame.
        state.advance_spinner(SPINNER_INTERVAL / 2)
        self.assertEqual(state.spinner_frame, 1)
        self.assertAlmostEqual(state.spinner_elapsed, 0.0)
        # 3. An interval and a half advances one frame and keeps the extra half.
        state.advance_spinner(SPINNER_INTERVAL * 1.5)
        self.assertEqual(state.spinner_frame, 2)
        self.assertAlmostEqual(state.spinner_elapsed, SPINNER_INTERVAL / 2)
        # 4. The frame wraps back to the first frame after the last one.
        state.spinner_frame = len(SPINNER_FRAMES) - 1
        state.advance_spinner(SPINNER_INTERVAL)
        self.assertEqual(state.spinner_frame, 0)

    def test_spinner_does_not_advance_while_no_turn_is_active(self):
        """Invariant: idle draws never move the spinner frame, however long the idle gap."""
        state = TUIState()
        state.turn_active = False
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 120)
        clock = [0.0]
        with patch("core.tui.runner.time.monotonic", side_effect=lambda: clock[0]):
            tui = CursesTUI(state)
            # 1. A long idle gap must not accumulate animation time.
            clock[0] += 5.0
            tui.draw(mock_stdscr)
            tui.draw(mock_stdscr)
        self.assertEqual(state.spinner_frame, 0)
        self.assertEqual(state.spinner_elapsed, 0.0)

    def test_spinner_advances_between_draws_while_turn_is_active(self):
        """Invariant: consecutive draws during a turn advance the frame and repaint the new glyph."""
        state = TUIState()
        state.turn_active = True
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 120)
        clock = [0.0]
        with patch("core.tui.runner.time.monotonic", side_effect=lambda: clock[0]):
            tui = CursesTUI(state)
            tui.draw(mock_stdscr)
            first_frame = state.spinner_frame
            clock[0] += SPINNER_INTERVAL
            tui.draw(mock_stdscr)
        # 1. The frame index moved forward.
        self.assertNotEqual(state.spinner_frame, first_frame)
        # 2. The repainted bar shows the new frame glyph.
        self.assertIn(SPINNER_FRAMES[state.spinner_frame], status_bar_text(mock_stdscr))

    def test_escape_key_during_turn_active_keeps_session_alive(self):
        """Invariant: Esc during turn_active does not terminate the session."""
        state = TUIState()
        state.turn_active = True
        tui = CursesTUI(state)
        self.assertTrue(tui.handle_key(27, lambda _t: None))

    def test_initial_instruction_is_submitted_after_first_draw(self):
        """Invariant: run() draws a frame before submitting initial_instruction.

        Regression guard: the initial instruction used to be submitted before
        tui.run(), while stdscr was still None, so the entire first turn ran with
        no UI at all -- indistinguishable from a hang.
        """
        import curses as _curses

        state = TUIState(title="t")
        tui = CursesTUI(state)
        events = []

        class FakeScr:
            def erase(self):
                pass

            def getmaxyx(self):
                return (24, 80)

            def keypad(self, _v):
                pass

            def nodelay(self, _v):
                pass

            def get_wch(self):
                raise EOFError

        def draw_spy(scr):
            events.append("draw")

        def submit(text):
            events.append(f"submit:{text}")

        with patch.object(tui, "draw", draw_spy):
            with (
                patch.object(_curses, "wrapper", lambda fn: fn(FakeScr())),
                patch.object(_curses, "cbreak", lambda: None),
                patch.object(_curses, "curs_set", lambda _v: None),
                patch.object(tui, "_init_colors", lambda: None),
                patch("sys.stdout"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                tui.run(on_user_submit=submit, initial_instruction="hello there")

        self.assertIn("submit:hello there", events)
        self.assertLess(
            events.index("draw"),
            events.index("submit:hello there"),
            "initial instruction must be submitted only after a frame is drawn",
        )


class TestTUI(unittest.TestCase):
    def test_tui_state_initialization_and_status(self):
        """Invariant: TUIState initializes with defaults and updates token metrics."""
        state = TUIState(title="test_harness")
        self.assertEqual(state.title, "test_harness")
        self.assertEqual(len(state.lines), 0)
        self.assertEqual(state.scroll_offset, 0)

        stats = {
            "estimated_tokens": 1250,
            "max_estimated_tokens": 8000,
            "usage_pct": 15.6,
            "total_messages": 4,
        }
        cache_stats = {"cache_hit_rate_pct": 82.5}
        state.update_status(stats, cache_stats)

        self.assertEqual(state.status_tokens, 1250)
        self.assertEqual(state.max_tokens, 8000)
        self.assertEqual(state.usage_pct, 15.6)
        self.assertEqual(state.cache_hit_pct, 82.5)
        self.assertEqual(state.messages_count, 4)

    def test_tui_state_add_messages_and_tags(self):
        """Invariant: TUIState appends properly tagged lines and resets scroll to bottom."""
        state = TUIState()
        state.scroll_up(10)
        self.assertEqual(state.scroll_offset, 10)

        state.add_user("What is microharness?")
        # Adding a message auto-scrolls to bottom (scroll_offset = 0)
        self.assertEqual(state.scroll_offset, 0)
        self.assertEqual(state.lines[-1], TUILine(text="> What is microharness?", tag="user"))

        state.add_thought("Analyzing codebase")
        self.assertEqual(
            state.lines[-1], TUILine(text="Thinking: Analyzing codebase", tag="thought")
        )

        state.add_action("bash: git status (0.2s)")
        self.assertEqual(state.lines[-1], TUILine(text="bash: git status (0.2s)", tag="action"))

        state.add_error("bash failed (exit 1)")
        self.assertEqual(state.lines[-1], TUILine(text="error: bash failed (exit 1)", tag="error"))

        state.add_agent("Microharness is an AI agent harness.\nMinimal and pluggable.")
        # Agent response splits lines with dim spacers
        agent_lines = [line.text for line in state.lines if line.tag == "agent"]
        self.assertEqual(
            agent_lines, ["Microharness is an AI agent harness.", "Minimal and pluggable."]
        )

    def test_tui_state_wrapping_and_visible_slice(self):
        """Invariant: Lines wrap to width, and visible slice calculates correct window rows."""
        state = TUIState()
        state.add_user("Short message")
        # Line longer than 30 characters
        state.add_thought(
            "This is a very long thinking line that definitely exceeds thirty columns in terminal"
        )

        wrapped = state.get_wrapped_lines(width=30)
        # Verify wrapping occurred (at least 3 wrapped rows for the long line)
        self.assertGreaterEqual(len(wrapped), 3)

        # Slice when total lines < height
        slice_small = state.get_visible_slice(height=20, width=30)
        self.assertEqual(len(slice_small), len(wrapped))

        # Slice when total lines > height (window height = 2)
        slice_fixed = state.get_visible_slice(height=2, width=30)
        self.assertEqual(len(slice_fixed), 2)
        # Should be the bottom-most 2 lines by default
        self.assertEqual(slice_fixed, wrapped[-2:])

        # Scroll up by 1
        state.scroll_up(1)
        slice_scrolled = state.get_visible_slice(height=2, width=30)
        self.assertEqual(slice_scrolled, wrapped[-3:-1])

        # Scroll down back to bottom
        state.scroll_down(5)
        self.assertEqual(state.scroll_offset, 0)
        self.assertEqual(state.get_visible_slice(height=2, width=30), wrapped[-2:])

    def test_tui_input_buffer_and_backspace(self):
        """Invariant: Input buffer appends chars, deletes backspace, and clears on submit."""
        state = TUIState()
        state.handle_input_char("h")
        state.handle_input_char("i")
        self.assertEqual(state.input_buffer, "hi")

        state.handle_backspace()
        self.assertEqual(state.input_buffer, "h")

        state.handle_input_char("ello world")
        self.assertEqual(state.input_buffer, "hello world")

        cleared = state.clear_input()
        self.assertEqual(cleared, "hello world")
        self.assertEqual(state.input_buffer, "")

    def test_curses_tui_draw_with_mock_screen(self):
        """Invariant: CursesTUI.draw renders header, transcript, status, and input without error."""
        state = TUIState(title="microharness")
        state.provider_name = "openrouter"
        state.model_name = "deepseek"
        state.cache_ttl = "5M"
        state.reasoning = "MEDIUM"
        state.add_user("ping")
        state.add_action("pong")
        state.handle_input_char("test input")

        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)

        tui = CursesTUI(state)
        # Should draw without throwing exceptions
        tui.draw(mock_stdscr)

        mock_stdscr.erase.assert_called_once()
        mock_stdscr.refresh.assert_called_once()
        # Verify prompt line added
        prompt_calls = [c for c in mock_stdscr.addstr.call_args_list if "> " in str(c)]
        self.assertGreaterEqual(len(prompt_calls), 1)

        # Verify bottom status bar includes model, cache, and reasoning
        status_calls = [c for c in mock_stdscr.addstr.call_args_list if "cache: 5M" in str(c)]
        self.assertGreaterEqual(len(status_calls), 1)
        status_str = str(status_calls[0])
        self.assertIn("openrouter/deepseek", status_str)
        self.assertIn("reasoning: MEDIUM", status_str)

    def test_cli_defaults_to_interactive(self):
        """Invariant: default CLI arguments parse without requiring flags."""
        from main import _build_arg_parser

        parser = _build_arg_parser()
        args = parser.parse_args([])
        self.assertFalse(args.batch)
        self.assertIsNone(args.instruction)

    def test_harness_run_tui_headless_flow(self):
        """Invariant: Harness.run_tui initializes TUIState, runs user callbacks, and teardown succeeds."""
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from core.harness import Harness
        from core.model import MockModel

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            ws_dir = tmp_path / "workspace"
            skill_dir = ws_dir / ".microharness" / "skills" / "deploy-tool"
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                "# Deploy Instructions\nRun deployment.\n", encoding="utf-8"
            )

            mock_model = MockModel(script=[("Deploy in progress", []), ("Hello from agent", [])])
            harness = Harness(
                model=mock_model,
                workspace_dir=ws_dir,
                global_dir=tmp_path / "global",
                runs_dir=tmp_path / "runs",
                sandbox=False,
            )

            captured_state = []

            def mock_tui_run(tui_instance, on_user_submit, initial_instruction=None):
                captured_state.append(tui_instance.state)
                if initial_instruction:
                    on_user_submit(initial_instruction)
                on_user_submit("/status")
                on_user_submit("/help")
                on_user_submit("/skill")
                on_user_submit("/skill deploy-tool please deploy")
                on_user_submit("Hi agent")

            with patch("core.tui.CursesTUI.run", side_effect=mock_tui_run, autospec=True):
                harness.run_tui()

            # Verify runs directory has run record and logs
            runs = list((tmp_path / "runs").iterdir())
            self.assertEqual(len(runs), 1)

            # Verify captured state lines
            self.assertEqual(len(captured_state), 1)
            lines = captured_state[0].lines
            # Confirm presence of system /status output, /help output, /skill list, /skill activation, user input, and agent response
            has_status = any("Context Tokens:" in line.text for line in lines)
            has_help = any("Available commands:" in line.text for line in lines)
            has_skill_list = any("deploy-tool" in line.text for line in lines)
            has_skill_activation = any(
                "Activated skill: deploy-tool" in line.text for line in lines
            )
            has_user = any("> Hi agent" in line.text for line in lines)
            has_agent = any("Hello from agent" in line.text for line in lines)
            self.assertTrue(has_status)
            self.assertTrue(has_help)
            self.assertTrue(has_skill_list)
            self.assertTrue(has_skill_activation)
            self.assertTrue(has_user)
            self.assertTrue(has_agent)

    def test_compact_path_and_get_git_branch(self):
        """Invariant: compact_path contracts home dir and get_git_branch detects HEAD ref."""
        import tempfile
        from pathlib import Path

        from core.tui import compact_path, get_git_branch

        home = Path.home()
        self.assertEqual(compact_path(str(home)), "~")
        self.assertEqual(compact_path(str(home / "test" / "dir")), "~/test/dir")
        self.assertEqual(compact_path("/var/log"), "/var/log")
        self.assertEqual(compact_path(""), "")

        with tempfile.TemporaryDirectory() as tmp_dir:
            p = Path(tmp_dir)
            self.assertEqual(get_git_branch(p), "")

            git_dir = p / ".git"
            git_dir.mkdir()
            head_file = git_dir / "HEAD"
            head_file.write_text("ref: refs/heads/feature-tui\n", encoding="utf-8")
            self.assertEqual(get_git_branch(p), "feature-tui")

            head_file.write_text("a1b2c3d4e5f6\n", encoding="utf-8")
            self.assertEqual(get_git_branch(p), "a1b2c3d")

    def test_markdown_table_and_formatting(self):
        """Invariant: parse_markdown_to_tui_lines renders tables with box drawing, code fences, and headings."""
        from core.tui import parse_markdown_to_tui_lines

        md_text = (
            "# Agent Execution Report\n\n"
            "Summary table below:\n\n"
            "| Tool | Status | Duration |\n"
            "| :--- | :--- | :--- |\n"
            "| `bash` | passed | 0.2s |\n"
            "| `read_file` | passed | 0.1s |\n\n"
            "```python\n"
            "def hello():\n"
            "    return True\n"
            "```\n\n"
            "> Note: Workspace is clean\n"
            "- Item 1\n"
            "1. Step one\n"
            "---\n"
        )

        lines = parse_markdown_to_tui_lines(md_text, max_width=80)
        tags = [line.tag for line in lines]

        # Invariant 1: Heading is uppercase and tagged
        self.assertIn(
            "AGENT EXECUTION REPORT", [entry.text for entry in lines if entry.tag == "heading"]
        )

        # Invariant 2: Table has border, header, and data rows
        self.assertIn("table_border", tags)
        self.assertIn("table_header", tags)
        self.assertIn("table_row", tags)

        table_header = next(entry.text for entry in lines if entry.tag == "table_header")
        self.assertIn("Tool", table_header)
        self.assertIn("Status", table_header)
        self.assertIn("Duration", table_header)

        table_rows = [entry.text for entry in lines if entry.tag == "table_row"]
        self.assertEqual(len(table_rows), 2)
        self.assertIn("bash", table_rows[0])
        self.assertIn("read_file", table_rows[1])

        # Invariant 3: Code fence has borders and code tag
        self.assertIn("code_border", tags)
        self.assertIn("code", tags)
        code_lines = [entry.text for entry in lines if entry.tag == "code"]
        self.assertTrue(any("def hello():" in cl for cl in code_lines))

        # Invariant 4: Blockquote and bullets
        self.assertIn("blockquote", tags)
        self.assertTrue(any("• Item 1" in entry.text for entry in lines))
        self.assertTrue(any("Step one" in entry.text for entry in lines))

    def test_floating_command_menu_logic(self):
        """Invariant: TUIState filters matching commands, handles navigation, and completes command."""
        state = TUIState()
        # Input not starting with / -> no matches
        state.input_buffer = "hello"
        self.assertEqual(state.get_matching_commands(), [])

        # Input "/" -> every command the router supports, in catalog order
        state.input_buffer = "/"
        matches = state.get_matching_commands()
        self.assertEqual(
            [m[0] for m in matches],
            [spec.canonical for spec in COMMAND_SPECS],
        )
        self.assertEqual(len(matches), len(COMMAND_SPECS))

        # Input "/comp" -> matches /compact only ("/cache" also starts with /c)
        state.input_buffer = "/comp"
        c_matches = state.get_matching_commands()
        self.assertEqual(len(c_matches), 1)
        self.assertEqual(c_matches[0][0], "/compact")

        # Command completion
        completed = state.complete_selected_command()
        self.assertEqual(completed, "/compact")
        self.assertEqual(state.input_buffer, "/compact")

        # Custom workspace commands
        state.set_custom_commands({"review": Command("review", "Review PR", "template", "project")})
        state.input_buffer = "/rev"
        r_matches = state.get_matching_commands()
        self.assertEqual(len(r_matches), 1)
        self.assertEqual(r_matches[0][0], "/review")

        # Navigation wrap-around
        state.input_buffer = "/"
        all_matches = state.get_matching_commands()
        state.selected_command_idx = 0
        state.select_prev_command()
        self.assertEqual(state.selected_command_idx, len(all_matches) - 1)
        state.select_next_command()
        self.assertEqual(state.selected_command_idx, 0)

    def test_curses_draw_cockpit_and_floating_menu(self):
        """Invariant: CursesTUI renders path cockpit row and floating commands menu when matching."""
        state = TUIState(title="microharness")
        state.cwd = "~/Projects/microharness"
        state.git_branch = "feature-ui"
        state.input_buffer = "/co"

        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)

        tui = CursesTUI(state)
        tui.draw(mock_stdscr)

        # 1. Path & Git branch in cockpit
        path_calls = [
            c for c in mock_stdscr.addstr.call_args_list if "~/Projects/microharness" in str(c)
        ]
        self.assertGreaterEqual(len(path_calls), 1)
        self.assertIn("(feature-ui)", str(path_calls[0]))

        # 2. Floating menu border and suggestion
        menu_border_calls = [c for c in mock_stdscr.addstr.call_args_list if "Commands" in str(c)]
        self.assertGreaterEqual(len(menu_border_calls), 1)
        # Verify starts at col 0 (full screen width)
        self.assertEqual(menu_border_calls[0].args[1], 0)

        menu_item_calls = [c for c in mock_stdscr.addstr.call_args_list if "/compact" in str(c)]
        self.assertGreaterEqual(len(menu_item_calls), 1)

        # 3. Tip row in floating menu
        tip_calls = [c for c in mock_stdscr.addstr.call_args_list if "Navigate" in str(c)]
        self.assertGreaterEqual(len(tip_calls), 1)

    def test_curses_tui_handle_key_tab_and_navigation(self):
        """Invariant: handle_key supports str/int Tab autocompletion, cycling, Shift-Tab, and Right-Arrow."""
        import curses

        state = TUIState()
        tui = CursesTUI(state)
        submitted: list[str] = []

        def dummy_submit(text: str) -> None:
            submitted.append(text)

        # 1. Single-match Tab autocompletion (str "\t")
        state.input_buffer = "/comp"
        state.selected_command_idx = 0
        ret = tui.handle_key("\t", dummy_submit)
        self.assertTrue(ret)
        self.assertEqual(state.input_buffer, "/compact")

        # 2. Single-match Tab autocompletion (int 9)
        state.input_buffer = "/st"
        state.selected_command_idx = 0
        ret = tui.handle_key(9, dummy_submit)
        self.assertTrue(ret)
        self.assertEqual(state.input_buffer, "/status")

        # 3. Multi-match Tab cycling forward
        state.input_buffer = "/"
        state.selected_command_idx = 0
        tui.handle_key("\t", dummy_submit)
        self.assertEqual(state.selected_command_idx, 1)
        tui.handle_key(9, dummy_submit)
        self.assertEqual(state.selected_command_idx, 2)

        # 4. Shift-Tab and Up arrow cycling backward
        tui.handle_key(curses.KEY_BTAB, dummy_submit)
        self.assertEqual(state.selected_command_idx, 1)
        tui.handle_key(353, dummy_submit)  # Shift-Tab integer
        self.assertEqual(state.selected_command_idx, 0)
        tui.handle_key("\x1b[Z", dummy_submit)  # Shift-Tab ANSI escape sequence
        self.assertEqual(state.selected_command_idx, len(COMMAND_SPECS) - 1)
        tui.handle_key(curses.KEY_UP, dummy_submit)
        self.assertEqual(state.selected_command_idx, len(COMMAND_SPECS) - 2)

        # 5. Down arrow cycling forward, then wrapping past the last entry
        tui.handle_key(curses.KEY_DOWN, dummy_submit)
        self.assertEqual(state.selected_command_idx, len(COMMAND_SPECS) - 1)
        tui.handle_key(curses.KEY_DOWN, dummy_submit)
        self.assertEqual(state.selected_command_idx, 0)

        # 6. Right Arrow autocompletion into input buffer
        state.selected_command_idx = len(COMMAND_SPECS) - 1  # /help
        tui.handle_key(curses.KEY_RIGHT, dummy_submit)
        self.assertEqual(state.input_buffer, "/help")

        # 7. Enter key executes command and clears input
        ret = tui.handle_key("\n", dummy_submit)
        self.assertTrue(ret)
        self.assertEqual(submitted, ["/help"])
        self.assertEqual(state.input_buffer, "")

        # 8. Escape dismisses slash input
        state.input_buffer = "/st"
        tui.handle_key(27, dummy_submit)
        self.assertEqual(state.input_buffer, "")

        # 9. Negative test: Tab with no matches does not mutate input
        state.input_buffer = "normal message"
        tui.handle_key("\t", dummy_submit)
        self.assertEqual(state.input_buffer, "normal message")

        # 10. Exit command returns False
        state.input_buffer = "/exit"
        ret = tui.handle_key("\n", dummy_submit)
        self.assertFalse(ret)

    def test_cursor_movement_and_editing_at_cursor(self):
        """Invariant: Left/Right move the caret, and edits land at the caret instead of the buffer end."""
        import curses

        state = TUIState()
        tui = CursesTUI(state)
        submitted: list[str] = []

        def dummy_submit(text: str) -> None:
            submitted.append(text)

        # 1. Left and Right move the caret one character at a time
        state.input_buffer = "abc"
        state.cursor_pos = 3
        tui.handle_key(curses.KEY_LEFT, dummy_submit)
        self.assertEqual(state.cursor_pos, 2)
        tui.handle_key(curses.KEY_RIGHT, dummy_submit)
        self.assertEqual(state.cursor_pos, 3)

        # 2. Left clamps at the start of the buffer
        state.cursor_pos = 0
        tui.handle_key(curses.KEY_LEFT, dummy_submit)
        self.assertEqual(state.cursor_pos, 0)

        # 3. Right clamps at the end of the buffer
        state.cursor_pos = len(state.input_buffer)
        tui.handle_key(curses.KEY_RIGHT, dummy_submit)
        self.assertEqual(state.cursor_pos, 3)

        # 4. Typed text lands at the moved caret, not at the end of the buffer
        state.input_buffer = "abc"
        state.cursor_pos = 3
        tui.handle_key(curses.KEY_LEFT, dummy_submit)
        tui.handle_key("X", dummy_submit)
        self.assertEqual(state.input_buffer, "abXc")
        self.assertEqual(state.cursor_pos, 3)

        # 5. Backspace deletes the character before the moved caret
        state.input_buffer = "abc"
        state.cursor_pos = 3
        tui.handle_key(curses.KEY_LEFT, dummy_submit)
        tui.handle_key(curses.KEY_LEFT, dummy_submit)
        tui.handle_key(curses.KEY_BACKSPACE, dummy_submit)
        self.assertEqual(state.input_buffer, "bc")
        self.assertEqual(state.cursor_pos, 0)

        # 6. Home and End move within the caret's own line
        state.input_buffer = "abc\ndef"
        state.cursor_pos = 5
        tui.handle_key(curses.KEY_HOME, dummy_submit)
        self.assertEqual(state.cursor_pos, 4)
        tui.handle_key(curses.KEY_END, dummy_submit)
        self.assertEqual(state.cursor_pos, 7)

        # 7. Ctrl+A and Ctrl+E do the same as Home and End
        state.input_buffer = "abc\ndef"
        state.cursor_pos = 5
        tui.handle_key(1, dummy_submit)
        self.assertEqual(state.cursor_pos, 4)
        tui.handle_key(5, dummy_submit)
        self.assertEqual(state.cursor_pos, 7)

        # 8. Delete removes the character under the caret and leaves it in place
        state.input_buffer = "abc"
        state.cursor_pos = 1
        tui.handle_key(curses.KEY_DC, dummy_submit)
        self.assertEqual(state.input_buffer, "ac")
        self.assertEqual(state.cursor_pos, 1)

        # 9. Negative: Delete at the end of the buffer changes nothing
        state.input_buffer = "abc"
        state.cursor_pos = 3
        tui.handle_key(curses.KEY_DC, dummy_submit)
        self.assertEqual(state.input_buffer, "abc")
        self.assertEqual(state.cursor_pos, 3)

        # 10. Negative: Backspace at the start of the buffer changes nothing
        state.input_buffer = "abc"
        state.cursor_pos = 0
        tui.handle_key(curses.KEY_BACKSPACE, dummy_submit)
        self.assertEqual(state.input_buffer, "abc")
        self.assertEqual(state.cursor_pos, 0)

        # 11. Moving the caret never submits the input
        self.assertEqual(submitted, [])

    def test_cursor_keys_with_open_menu_and_raw_escape_sequences(self):
        """Invariant: Right completes an open menu, Left moves the caret, and raw arrows act like their key codes."""
        import curses

        state = TUIState()
        state.set_custom_commands({"alpha": Command("alpha", "does alpha", "t", "project")})
        tui = CursesTUI(state)

        def dummy_submit(text: str) -> None:
            return None

        # 1. Right arrow with an open command menu completes the selected entry
        state.input_buffer = "/al"
        state.cursor_pos = 3
        self.assertEqual(len(state.get_matching_commands()), 1)
        tui.handle_key(curses.KEY_RIGHT, dummy_submit)
        self.assertEqual(state.input_buffer, "/alpha")

        # 2. Left arrow with an open menu moves the caret instead of completing
        state.input_buffer = "/al"
        state.cursor_pos = 3
        tui.handle_key(curses.KEY_LEFT, dummy_submit)
        self.assertEqual(state.cursor_pos, 2)
        self.assertEqual(state.input_buffer, "/al")

        # 3. Raw left and right sequences move the caret like the key codes do
        state.input_buffer = "abc"
        state.cursor_pos = 3
        tui.handle_key("\x1b[D", dummy_submit)
        self.assertEqual(state.cursor_pos, 2)
        tui.handle_key("\x1b[C", dummy_submit)
        self.assertEqual(state.cursor_pos, 3)

        # 4. A raw right sequence with an open menu completes the entry, like KEY_RIGHT
        state.input_buffer = "/al"
        state.cursor_pos = 3
        tui.handle_key("\x1b[C", dummy_submit)
        self.assertEqual(state.input_buffer, "/alpha")

        # 5. Raw Home and End sequences move the caret to the ends of its line
        state.input_buffer = "abc\ndef"
        state.cursor_pos = 5
        tui.handle_key("\x1b[7~", dummy_submit)
        self.assertEqual(state.cursor_pos, 4)
        tui.handle_key("\x1b[8~", dummy_submit)
        self.assertEqual(state.cursor_pos, 7)

        # 6. Negative: an unknown escape sequence moves nothing and inserts nothing
        state.input_buffer = "abc"
        state.cursor_pos = 3
        tui.handle_key("\x1b[Q", dummy_submit)
        self.assertEqual(state.cursor_pos, 3)
        self.assertEqual(state.input_buffer, "abc")

        # 7. Negative: a bare Escape is not read as an arrow and still clears the input
        state.input_buffer = "abc"
        state.cursor_pos = 3
        tui.handle_key("\x1b", dummy_submit)
        self.assertEqual(state.input_buffer, "")

        # 8. Negative: the Shift+Enter sequences still insert a newline
        state.input_buffer = "ab"
        state.cursor_pos = 2
        tui.handle_key("\x1b[13;2u", dummy_submit)
        self.assertEqual(state.input_buffer, "ab\n")
        self.assertEqual(state.cursor_pos, 3)

    def test_caret_stays_visible_after_moving_left(self):
        """Invariant: the character under the caret stays on screen once the caret moves left."""
        state = TUIState()
        tui = CursesTUI(state)
        buffer = "0123456789" * 10
        state.input_buffer = buffer
        state.cursor_pos = 40

        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 40)
        tui.draw(mock_stdscr)

        # 1. The input row is drawn from the window offset that reveals the caret
        drawn = [
            c.args[2]
            for c in mock_stdscr.addstr.call_args_list
            if len(c.args) >= 3 and c.args[1] == 2
        ]
        self.assertEqual(len(drawn), 1)
        self.assertEqual(drawn[0], buffer[5:41])
        self.assertEqual(drawn[0][35], buffer[40])

        # 2. The cursor is placed on the column where the caret's character is drawn
        mock_stdscr.move.assert_called_once_with(23, 37)

        # 3. With the caret at the end of the line the tail is still what gets drawn
        state.cursor_pos = len(buffer)
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 40)
        tui.draw(mock_stdscr)

        drawn = [
            c.args[2]
            for c in mock_stdscr.addstr.call_args_list
            if len(c.args) >= 3 and c.args[1] == 2
        ]
        self.assertEqual(len(drawn), 1)
        self.assertEqual(drawn[0], buffer[-36:])
        mock_stdscr.move.assert_called_once_with(23, 38)

    def test_vertical_cursor_movement_between_lines(self):
        """Invariant: Up and Down move the caret between the lines of a multiline input."""
        state = TUIState()
        state.input_buffer = "abc\ndef\nghi"
        state.cursor_pos = 0

        # 1. Down walks down the lines, keeping the column
        state.move_cursor_down()
        self.assertEqual(state.cursor_pos, 4)
        state.move_cursor_down()
        self.assertEqual(state.cursor_pos, 8)

        # 2. Up walks back up the lines, keeping the column
        state.move_cursor_up()
        self.assertEqual(state.cursor_pos, 4)
        state.move_cursor_up()
        self.assertEqual(state.cursor_pos, 0)

        # 3. Negative: Up on the first line leaves the caret where it is
        state.move_cursor_up()
        self.assertEqual(state.cursor_pos, 0)

        # 4. Negative: Down on the last line leaves the caret where it is
        state.cursor_pos = len(state.input_buffer)
        state.move_cursor_down()
        self.assertEqual(state.cursor_pos, len(state.input_buffer))

        # 5. Negative: a single-line input has no line to move to
        state.input_buffer = "abc"
        state.cursor_pos = 1
        state.move_cursor_up()
        self.assertEqual(state.cursor_pos, 1)
        state.move_cursor_down()
        self.assertEqual(state.cursor_pos, 1)

    def test_vertical_cursor_movement_keeps_goal_column(self):
        """Invariant: vertical moves keep aiming at the column the caret left."""
        state = TUIState()
        state.input_buffer = "0123456789\nabcde\n0123456789"
        state.cursor_pos = 10

        # 1. Down from column 10 lands on the end of the 5-character line
        state.move_cursor_down()
        self.assertEqual(state.cursor_pos, 16)

        # 2. Up returns to column 10 of the first line
        state.move_cursor_up()
        self.assertEqual(state.cursor_pos, 10)

    def test_horizontal_move_resets_goal_column(self):
        """Invariant: a horizontal move makes the next vertical move aim at the new column."""
        state = TUIState()
        state.input_buffer = "0123456789\n0123456789\n0123456789"
        state.cursor_pos = 10

        # 1. Down remembers column 10 as the goal column
        state.move_cursor_down()
        self.assertEqual(state.cursor_pos, 21)

        # 2. Left moves the caret to column 9 and forgets the goal column
        state.move_cursor_left()
        self.assertEqual(state.cursor_pos, 20)

        # 3. The next Down aims at column 9, not at the remembered column 10
        state.move_cursor_down()
        self.assertEqual(state.cursor_pos, 31)

    def test_typing_resets_goal_column(self):
        """Invariant: typing at the caret makes the next vertical move aim at the new column."""
        state = TUIState()
        state.input_buffer = "0123456789\n0123456789\n0123456789"
        state.cursor_pos = 9

        # 1. Down remembers column 9 as the goal column
        state.move_cursor_down()
        self.assertEqual(state.cursor_pos, 20)

        # 2. Typing moves the caret to column 10 and forgets the goal column
        state.handle_input_char("X")
        self.assertEqual(state.cursor_pos, 21)
        self.assertEqual(state.input_buffer, "0123456789\n012345678X9\n0123456789")

        # 3. The next Down aims at column 10, not at the remembered column 9
        state.move_cursor_down()
        self.assertEqual(state.cursor_pos, 33)

    def test_truncating_the_input_resets_the_goal_column(self):
        """Invariant: cutting the input buffer forgets the column vertical moves aim at."""
        state = TUIState()
        state.input_buffer = "abc\n0123456789"
        state.cursor_pos = 14

        # 1. Up remembers column 10 as the goal column
        state.move_cursor_up()
        self.assertEqual(state.cursor_pos, 3)

        # 2. Truncating the buffer forgets the goal column
        state.truncate_input(3)
        self.assertEqual(state.input_buffer, "abc")
        self.assertEqual(state.cursor_pos, 3)

        # 3. The next vertical move aims at the caret's own column, not at column 10
        state.handle_newline()
        state.move_cursor_up()
        self.assertEqual(state.cursor_pos, 0)

    def test_raw_key_sequence_map_covers_both_cursor_key_encodings(self):
        """Invariant: raw arrow sequences map to the right key in both cursor key encodings."""
        import curses

        from core.tui import RAW_KEY_SEQUENCES

        # 1. Normal mode sequences
        self.assertEqual(RAW_KEY_SEQUENCES["\x1b[A"], curses.KEY_UP)
        self.assertEqual(RAW_KEY_SEQUENCES["\x1b[B"], curses.KEY_DOWN)
        self.assertEqual(RAW_KEY_SEQUENCES["\x1b[C"], curses.KEY_RIGHT)
        self.assertEqual(RAW_KEY_SEQUENCES["\x1b[D"], curses.KEY_LEFT)

        # 2. Application cursor mode sequences
        self.assertEqual(RAW_KEY_SEQUENCES["\x1bOA"], curses.KEY_UP)
        self.assertEqual(RAW_KEY_SEQUENCES["\x1bOB"], curses.KEY_DOWN)
        self.assertEqual(RAW_KEY_SEQUENCES["\x1bOC"], curses.KEY_RIGHT)
        self.assertEqual(RAW_KEY_SEQUENCES["\x1bOD"], curses.KEY_LEFT)

        # 3. Home, End, Delete and the shifted arrows
        self.assertEqual(RAW_KEY_SEQUENCES["\x1bOH"], curses.KEY_HOME)
        self.assertEqual(RAW_KEY_SEQUENCES["\x1bOF"], curses.KEY_END)
        self.assertEqual(RAW_KEY_SEQUENCES["\x1b[3~"], curses.KEY_DC)
        self.assertEqual(RAW_KEY_SEQUENCES["\x1b[1;2A"], curses.KEY_SR)
        self.assertEqual(RAW_KEY_SEQUENCES["\x1b[1;2B"], curses.KEY_SF)

    def test_raw_up_and_down_sequences_move_the_caret(self):
        """Invariant: raw up and down sequences move the caret between lines."""
        state = TUIState()
        tui = CursesTUI(state)
        state.input_buffer = "abc\ndef"
        state.cursor_pos = 7

        # 1. A raw up sequence moves the caret to the line above
        tui.handle_key("\x1b[A", lambda _t: None)
        self.assertEqual(state.cursor_pos, 3)

        # 2. A raw down sequence moves it back to the line below
        tui.handle_key("\x1b[B", lambda _t: None)
        self.assertEqual(state.cursor_pos, 7)

        # 3. The application cursor mode encodings do the same
        state.cursor_pos = 7
        tui.handle_key("\x1bOA", lambda _t: None)
        self.assertEqual(state.cursor_pos, 3)
        tui.handle_key("\x1bOB", lambda _t: None)
        self.assertEqual(state.cursor_pos, 7)

    def test_up_and_down_do_not_scroll_the_transcript(self):
        """Invariant: with no menu open, Up and Down move the caret and never scroll the transcript."""
        import curses

        state = TUIState()
        state.input_buffer = "abc\ndef"
        state.cursor_pos = 0
        tui = CursesTUI(state)

        # 1. Up on the first line moves nothing and scrolls nothing
        tui.handle_key(curses.KEY_UP, lambda _t: None)
        self.assertEqual(state.cursor_pos, 0)
        self.assertEqual(state.scroll_offset, 0)

        # 2. Down moves the caret and leaves the scroll offset alone
        tui.handle_key(curses.KEY_DOWN, lambda _t: None)
        self.assertEqual(state.cursor_pos, 4)
        self.assertEqual(state.scroll_offset, 0)

        # 3. Shift-Tab with no menu open scrolls nothing
        tui.handle_key(curses.KEY_BTAB, lambda _t: None)
        self.assertEqual(state.cursor_pos, 4)
        self.assertEqual(state.scroll_offset, 0)

    def test_shift_up_and_down_scroll_the_transcript_by_one_line(self):
        """Invariant: Shift+Up and Shift+Down scroll the transcript by exactly one line."""
        import curses

        state = TUIState()
        tui = CursesTUI(state)

        # 1. Shift+Up scrolls up one line
        tui.handle_key(curses.KEY_SR, lambda _t: None)
        self.assertEqual(state.scroll_offset, 1)

        # 2. Shift+Down scrolls back down one line
        tui.handle_key(curses.KEY_SF, lambda _t: None)
        self.assertEqual(state.scroll_offset, 0)

        # 3. The raw shift sequences scroll the same way
        tui.handle_key("\x1b[1;2A", lambda _t: None)
        self.assertEqual(state.scroll_offset, 1)
        tui.handle_key("\x1b[1;2B", lambda _t: None)
        self.assertEqual(state.scroll_offset, 0)

        # 4. Shift+Up scrolls even while a menu is open
        state.input_buffer = "/"
        tui.handle_key(curses.KEY_SR, lambda _t: None)
        self.assertEqual(state.scroll_offset, 1)
        self.assertEqual(state.selected_command_idx, 0)

    def test_up_and_down_navigate_an_open_menu_without_moving_the_caret(self):
        """Invariant: with a menu open, Up and Down select entries instead of moving the caret."""
        import curses

        state = TUIState()
        state.input_buffer = "/"
        state.cursor_pos = 1
        tui = CursesTUI(state)
        self.assertGreater(len(state.get_matching_commands()), 1)

        # 1. Up selects the previous entry and leaves the caret alone
        tui.handle_key(curses.KEY_UP, lambda _t: None)
        self.assertEqual(state.selected_command_idx, len(state.get_matching_commands()) - 1)
        self.assertEqual(state.cursor_pos, 1)

        # 2. Down selects the next entry and leaves the caret alone
        tui.handle_key(curses.KEY_DOWN, lambda _t: None)
        self.assertEqual(state.selected_command_idx, 0)
        self.assertEqual(state.cursor_pos, 1)

    def test_input_box_follows_the_caret_vertically(self):
        """Invariant: the input box scrolls so the caret's line stays visible."""
        import curses

        state = TUIState()
        state.input_buffer = "\n".join(f"line {i}" for i in range(1, 11))
        state.cursor_pos = len(state.input_buffer)
        tui = CursesTUI(state)

        def drawn_rows(mock_stdscr: MagicMock) -> list[tuple[int, str]]:
            return [
                (c.args[0], c.args[2])
                for c in mock_stdscr.addstr.call_args_list
                if len(c.args) >= 3 and c.args[1] == 2 and c.args[0] >= 18
            ]

        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)
        tui.draw(mock_stdscr)

        # 1. With the caret on the last line the box shows the last six lines
        self.assertEqual(
            drawn_rows(mock_stdscr),
            [
                (18, "line 5"),
                (19, "line 6"),
                (20, "line 7"),
                (21, "line 8"),
                (22, "line 9"),
                (23, "line 10"),
            ],
        )
        mock_stdscr.move.assert_called_once_with(23, 9)

        # 2. Moving the caret up scrolls the box so its line stays visible
        for _ in range(5):
            tui.handle_key(curses.KEY_UP, lambda _t: None)

        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)
        tui.draw(mock_stdscr)

        self.assertEqual(
            drawn_rows(mock_stdscr),
            [
                (18, "line 1"),
                (19, "line 2"),
                (20, "line 3"),
                (21, "line 4"),
                (22, "line 5"),
                (23, "line 6"),
            ],
        )
        mock_stdscr.move.assert_called_once_with(22, 8)

    def test_escape_never_exits_on_empty_prompt(self):
        """Invariant: Esc never terminates the session on an empty prompt; it clears input or dismisses menus."""
        state = TUIState(title="t")
        tui = CursesTUI(state)
        self.assertTrue(
            tui.handle_key(27, lambda _t: None),
            "Esc on an empty prompt must keep the session alive",
        )

        state = TUIState(title="t")
        state.input_buffer = "half typed"
        tui = CursesTUI(state)
        self.assertTrue(tui.handle_key(27, lambda _t: None), "Esc with text must not terminate")
        self.assertEqual(state.input_buffer, "", "Esc with text should clear it instead")

    def test_escape_dismisses_menu_without_exiting(self):
        """Invariant: Esc closes an open command menu and keeps the session alive."""
        state = TUIState(title="t")
        state.set_custom_commands({"alpha": Command("alpha", "does alpha", "t", "project")})
        state.input_buffer = "/al"
        tui = CursesTUI(state)
        self.assertEqual(len(state.get_matching_commands()), 1)
        self.assertTrue(tui.handle_key(27, lambda _t: None))
        self.assertEqual(state.get_matching_commands(), [])

    def test_skill_subcommand_autocomplete_and_draw(self):
        """Invariant: /skill matches available skills under /skill <name> with navigation and drawing."""
        state = TUIState()
        skills = {
            name: Skill(name, summary, path, scope, instructions)
            for name, summary, path, scope, instructions in (
                (
                    "deploy-tool",
                    "Deploy app to production",
                    "skills/deploy/SKILL.md",
                    "project",
                    "deploy instructions",
                ),
                (
                    "my-linter",
                    "Lint code with ruff",
                    "skills/lint/SKILL.md",
                    "global",
                    "lint instructions",
                ),
            )
        }
        state.set_skills(skills)

        # 1. Matching /sk matches /skill command
        state.input_buffer = "/sk"
        m = state.get_matching_commands()
        self.assertEqual(len(m), 1)
        self.assertEqual(m[0][0], "/skill")

        # 2. Matching /skill  with space matches all skills
        state.input_buffer = "/skill "
        m = state.get_matching_commands()
        self.assertEqual(len(m), 2)
        self.assertEqual([cmd for cmd, _ in m], ["/skill deploy-tool", "/skill my-linter"])
        self.assertEqual(m[0][1], "[project] Deploy app to production")
        self.assertEqual(m[1][1], "[global] Lint code with ruff")

        # 3. Matching with partial skill name
        state.input_buffer = "/skill my"
        m = state.get_matching_commands()
        self.assertEqual(len(m), 1)
        self.assertEqual(m[0][0], "/skill my-linter")

        # 4. Tab autocompletion of single matching skill
        completed = state.complete_selected_command()
        self.assertEqual(completed, "/skill my-linter")
        self.assertEqual(state.input_buffer, "/skill my-linter")

        # 5. Curses drawing renders 'Available Skills' header
        state.input_buffer = "/skill "
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)
        tui = CursesTUI(state)
        tui.draw(mock_stdscr)

        skill_border_calls = [
            c for c in mock_stdscr.addstr.call_args_list if "Available Skills" in str(c)
        ]
        self.assertGreaterEqual(len(skill_border_calls), 1)
        skill_item_calls = [
            c for c in mock_stdscr.addstr.call_args_list if "/skill deploy-tool" in str(c)
        ]
        self.assertGreaterEqual(len(skill_item_calls), 1)

    def test_direct_skill_slash_command_autocomplete(self):
        """Invariant: Discovered skills are registered as direct /{skill} commands in the catalog and autocompleted."""
        state = TUIState()
        skills = {
            name: Skill(name, summary, path, scope, instructions)
            for name, summary, path, scope, instructions in (
                (
                    "deploy-tool",
                    "Deploy app to production",
                    "skills/deploy/SKILL.md",
                    "project",
                    "deploy instructions",
                ),
                (
                    "my-linter",
                    "Lint code with ruff",
                    "skills/lint/SKILL.md",
                    "global",
                    "lint instructions",
                ),
            )
        }
        state.set_skills(skills)

        # 1. Matching /dep matches direct skill /deploy-tool
        state.input_buffer = "/dep"
        m = state.get_matching_commands()
        self.assertEqual(len(m), 1)
        self.assertEqual(m[0][0], "/deploy-tool")
        self.assertEqual(m[0][1], "Skill [project] Deploy app to production")

        # 2. Matching /my matches direct skill /my-linter
        state.input_buffer = "/my"
        m = state.get_matching_commands()
        self.assertEqual(len(m), 1)
        self.assertEqual(m[0][0], "/my-linter")
        self.assertEqual(m[0][1], "Skill [global] Lint code with ruff")

        # 3. Tab completion completes direct skill name
        completed = state.complete_selected_command()
        self.assertEqual(completed, "/my-linter")
        self.assertEqual(state.input_buffer, "/my-linter")

        # 4. Custom command overrides skill if name collides
        state.set_custom_commands(
            {"deploy-tool": Command("deploy-tool", "Override deploy", "echo override", "workspace")}
        )
        state.input_buffer = "/dep"
        m = state.get_matching_commands()
        self.assertEqual(len(m), 1)
        self.assertEqual(m[0][0], "/deploy-tool")
        self.assertEqual(m[0][1], "Custom command [workspace]")

    def test_reasoning_subcommand_autocomplete_and_draw(self):
        """Invariant: /reasoning offers levels popup menu and draws title."""
        state = TUIState()
        state.input_buffer = "/reasoning "
        matches = state.get_matching_commands()
        self.assertGreaterEqual(len(matches), 5)
        names = [cmd for cmd, _ in matches]
        self.assertIn("/reasoning off", names)
        self.assertIn("/reasoning low", names)
        self.assertIn("/reasoning medium", names)
        self.assertIn("/reasoning high", names)
        self.assertIn("/reasoning xhigh", names)
        self.assertIn("/reasoning max", names)

        # Curses drawing renders 'Reasoning / Thinking Effort' header
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)
        tui = CursesTUI(state)
        tui.draw(mock_stdscr)
        header_calls = [
            c for c in mock_stdscr.addstr.call_args_list if "Reasoning / Thinking Effort" in str(c)
        ]
        self.assertGreaterEqual(len(header_calls), 1)

    def test_inline_markdown_parsing_and_styling(self):
        """Invariant: parse_inline_segments correctly classifies bold, italic, code, and preserves snake_case."""
        # 1. Empty or plain text
        self.assertEqual(parse_inline_segments(""), [("", "normal")])
        self.assertEqual(parse_inline_segments("plain text"), [("plain text", "normal")])

        # 2. Asterisks bold and underscores bold
        self.assertEqual(parse_inline_segments("**bold text**"), [("bold text", "bold")])
        self.assertEqual(parse_inline_segments("__bold text__"), [("bold text", "bold")])

        # 3. Asterisks italic and underscores italic
        self.assertEqual(parse_inline_segments("*italic text*"), [("italic text", "italic")])
        self.assertEqual(parse_inline_segments("_italic text_"), [("italic text", "italic")])

        # 4. Bold italic combinations
        self.assertEqual(
            parse_inline_segments("***bold italic***"), [("bold italic", "bold_italic")]
        )
        self.assertEqual(
            parse_inline_segments("___bold italic___"), [("bold italic", "bold_italic")]
        )

        # 5. Inline code
        self.assertEqual(parse_inline_segments("`code snippet`"), [("code snippet", "code")])

        # 6. Mixed text in a single line
        mixed = "Check **important** and *crucial* with `git status`!"
        segments = parse_inline_segments(mixed)
        expected = [
            ("Check ", "normal"),
            ("important", "bold"),
            (" and ", "normal"),
            ("crucial", "italic"),
            (" with ", "normal"),
            ("git status", "code"),
            ("!", "normal"),
        ]
        self.assertEqual(segments, expected)

        # 7. Preserve snake_case identifiers without treating underscores as italic
        ident = "use micro_harness_v2 and test_case_runner now"
        self.assertEqual(parse_inline_segments(ident), [(ident, "normal")])

    def test_tui_draw_renders_inline_markdown_with_curses_attributes(self):
        """Invariant: CursesTUI.draw applies curses bold and italic attributes and strips markdown markers."""
        import curses

        state = TUIState()
        state.add_agent("Result: **strong result** and *careful note*")

        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)
        tui = CursesTUI(state)
        tui.draw(mock_stdscr)

        # Check call arguments of addstr
        calls = mock_stdscr.addstr.call_args_list

        # Verify raw ** and * markers are NOT in any text rendered
        rendered_texts = [
            c.args[2] for c in calls if len(c.args) >= 3 and isinstance(c.args[2], str)
        ]
        for t in rendered_texts:
            self.assertNotIn("**", t)

        # Verify that bold text was rendered with curses.A_BOLD
        bold_calls = [
            c
            for c in calls
            if len(c.args) >= 4 and (c.args[3] & curses.A_BOLD) and c.args[2] == "strong result"
        ]
        self.assertGreaterEqual(len(bold_calls), 1)

        # Verify that italic text was rendered with italic attribute (A_ITALIC or fallback A_UNDERLINE)
        italic_attr = getattr(curses, "A_ITALIC", 0) or curses.A_UNDERLINE
        italic_calls = [
            c
            for c in calls
            if len(c.args) >= 4 and (c.args[3] & italic_attr) and c.args[2] == "careful note"
        ]
        self.assertGreaterEqual(len(italic_calls), 1)

    def test_file_tag_query_detection_and_matching(self):
        """Invariant: TUIState detects @file tag queries and matches workspace files with ranking."""
        state = TUIState()
        state.set_workspace_files(
            [
                "core/harness.py",
                "core/tui.py",
                "tests/test_tui.py",
                "README.md",
            ]
        )

        # 1. Detection at beginning
        state.input_buffer = "@"
        state.cursor_pos = 1
        self.assertEqual(state.get_current_file_tag_query(), (0, ""))

        state.input_buffer = "@co"
        state.cursor_pos = 3
        self.assertEqual(state.get_current_file_tag_query(), (0, "co"))

        # 2. Detection in sentence
        state.input_buffer = "Review @tui"
        state.cursor_pos = len(state.input_buffer)
        self.assertEqual(state.get_current_file_tag_query(), (7, "tui"))

        # 3. Negative detection: email address or plain text
        state.input_buffer = "email@test.com"
        state.cursor_pos = len(state.input_buffer)
        self.assertIsNone(state.get_current_file_tag_query())

        state.input_buffer = "plain text"
        state.cursor_pos = len(state.input_buffer)
        self.assertIsNone(state.get_current_file_tag_query())

        # 4. Matching file tags
        state.input_buffer = "Review @tui"
        state.cursor_pos = len(state.input_buffer)
        matches = state.get_matching_file_tags()
        self.assertEqual(len(matches), 2)
        # Matches core/tui.py and tests/test_tui.py
        matched_tags = [tag for tag, _ in matches]
        self.assertIn("@core/tui.py", matched_tags)
        self.assertIn("@tests/test_tui.py", matched_tags)

        # 5. Autocompleting chosen file tag in-place with trailing space
        state.selected_command_idx = 0
        completed = state.complete_selected_file_tag()
        self.assertEqual(completed, matches[0][0])
        self.assertEqual(state.input_buffer, f"Review {matches[0][0]} ")
        # After completion (trailing space), query is inactive
        self.assertIsNone(state.get_current_file_tag_query())

    def test_shift_enter_multiline_editing_and_submit(self):
        """Invariant: Shift+Enter and Alt+Enter insert newlines, while Enter submits full multiline text."""
        state = TUIState()
        tui = CursesTUI(state)
        submitted: list[str] = []

        def dummy_submit(text: str) -> None:
            submitted.append(text)

        # 1. Type first line
        state.handle_input_char("First line")
        self.assertEqual(state.input_buffer, "First line")

        # 2. Shift+Enter via CSI-u sequence \x1b[13;2u
        ret = tui.handle_key("\x1b[13;2u", dummy_submit)
        self.assertTrue(ret)
        self.assertEqual(submitted, [])
        self.assertEqual(state.input_buffer, "First line\n")

        # 3. Type second line
        state.handle_input_char("Second line")
        self.assertEqual(state.input_buffer, "First line\nSecond line")

        # 4. Alt/Option+Enter via \x1b\r
        ret = tui.handle_key("\x1b\r", dummy_submit)
        self.assertTrue(ret)
        self.assertEqual(submitted, [])
        self.assertEqual(state.input_buffer, "First line\nSecond line\n")

        # 5. Type third line
        state.handle_input_char("Third line")
        self.assertEqual(state.input_buffer, "First line\nSecond line\nThird line")

        # 6. Backspace removes across characters
        state.handle_backspace()
        self.assertEqual(state.input_buffer, "First line\nSecond line\nThird lin")

        # 7. Standard Enter submits complete multiline text and clears buffer
        ret = tui.handle_key("\n", dummy_submit)
        self.assertTrue(ret)
        self.assertEqual(submitted, ["First line\nSecond line\nThird lin"])
        self.assertEqual(state.input_buffer, "")

    def test_multiline_input_rendering_and_file_autocomplete_menu(self):
        """Invariant: CursesTUI.draw renders multiline input prompts and Workspace Files menu."""
        state = TUIState()
        state.set_workspace_files(["core/harness.py", "core/tui.py"])
        state.input_buffer = "Line 1\nLine 2 @core"
        state.cursor_pos = len(state.input_buffer)

        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)
        tui = CursesTUI(state)
        tui.draw(mock_stdscr)

        calls = mock_stdscr.addstr.call_args_list

        # Verify multiline prompt prefix (> and continuation space)
        rendered_texts = [
            c.args[2] for c in calls if len(c.args) >= 3 and isinstance(c.args[2], str)
        ]
        self.assertIn("> ", rendered_texts)
        self.assertIn("Line 1", rendered_texts)
        self.assertIn("Line 2 @core", rendered_texts)

        # Verify Workspace Files popup menu is rendered
        ws_menu_calls = [c for c in calls if "Workspace Files" in str(c)]
        self.assertGreaterEqual(len(ws_menu_calls), 1)

        # Verify file item @core/harness.py in menu
        item_calls = [c for c in calls if "@core/harness.py" in str(c)]
        self.assertGreaterEqual(len(item_calls), 1)

        # Escape key dismisses the file tag query
        tui.handle_key(27, lambda text: None)
        self.assertEqual(state.input_buffer, "Line 1\nLine 2 ")

    def test_shift_2_and_terminal_sequence_decoding_for_at_symbol(self):
        """Invariant: Shift+2 produces '@' via normal character or decoded escape sequences."""
        # 1. Direct decoder assertions
        self.assertEqual(decode_terminal_sequence("\x1b[27;2;50~"), "@")  # modifyOtherKeys Shift+2
        self.assertEqual(decode_terminal_sequence("\x1b[50;2u"), "@")  # CSI-u Shift+2
        self.assertEqual(
            decode_terminal_sequence("\x1b[64;2u"), "@"
        )  # CSI-u codepoint 64 with shift
        self.assertEqual(decode_terminal_sequence("\x1b[64u"), "@")  # CSI-u codepoint 64
        self.assertEqual(decode_terminal_sequence("\x1b[27;2;49~"), "!")  # Shift+1
        self.assertEqual(decode_terminal_sequence("\x1b[27;2;51~"), "#")  # Shift+3
        self.assertIsNone(decode_terminal_sequence("\x1b[13;2u"))  # Enter is not character
        self.assertIsNone(decode_terminal_sequence("plain"))

        state = TUIState()
        state.set_workspace_files(["core/tui.py"])
        tui = CursesTUI(state)

        # 2. Standard character input "@"
        tui.handle_key("@", lambda text: None)
        self.assertEqual(state.input_buffer, "@")
        self.assertEqual(len(state.get_matching_file_tags()), 1)

        # 3. Encoded modifyOtherKeys Shift+2 sequence "\x1b[27;2;50~"
        state.clear_input()
        tui.handle_key("\x1b[27;2;50~", lambda text: None)
        self.assertEqual(state.input_buffer, "@")
        self.assertEqual(len(state.get_matching_file_tags()), 1)

        # 4. Encoded CSI-u Shift+2 sequence "\x1b[50;2u"
        state.clear_input()
        tui.handle_key("\x1b[50;2u", lambda text: None)
        self.assertEqual(state.input_buffer, "@")
        self.assertEqual(len(state.get_matching_file_tags()), 1)

    def test_model_and_resume_subcommand_autocomplete(self):
        """Invariant: /model and /resume provide subcommand autocomplete for models and previous runs."""
        state = TUIState()
        models = [
            {
                "name": "fast",
                "model": "gemini-2.5-flash",
                "provider": "google",
                "description": "Fast flash model",
            },
            {
                "name": "smart",
                "model": "claude-3-5-sonnet",
                "provider": "anthropic",
                "description": "Smart sonnet",
            },
        ]
        state.set_available_models(models)

        sessions = [
            {
                "run_id": "run-2026-10-03-alpha",
                "total_steps": 5,
                "preview": "Fix caching bug in harness",
            },
            {"run_id": "run-2026-10-02-beta", "total_steps": 12, "preview": "Refactor discovery"},
        ]
        state.set_available_sessions(sessions)

        # 1. /model with space matches all available models
        state.input_buffer = "/model "
        m = state.get_matching_commands()
        self.assertEqual(len(m), 2)
        self.assertEqual(m[0][0], "/model fast")
        self.assertEqual(m[0][1], "[google] Fast flash model")
        self.assertEqual(m[1][0], "/model smart")

        # 2. /model fa matches fast
        state.input_buffer = "/model fa"
        m_fa = state.get_matching_commands()
        self.assertEqual(len(m_fa), 1)
        self.assertEqual(m_fa[0][0], "/model fast")

        # 3. Tab completion on /model fa completes buffer to /model fast
        completed = state.complete_selected_command()
        self.assertEqual(completed, "/model fast")
        self.assertEqual(state.input_buffer, "/model fast")

        # 4. /resume with space matches all available sessions
        state.input_buffer = "/resume "
        s = state.get_matching_commands()
        self.assertEqual(len(s), 2)
        self.assertEqual(s[0][0], "/resume run-2026-10-03-alpha")
        self.assertEqual(s[0][1], "(5 steps) Fix caching bug in harness")

        # 5. /resume run-2026-10-02 matches beta
        state.input_buffer = "/resume run-2026-10-02"
        s_beta = state.get_matching_commands()
        self.assertEqual(len(s_beta), 1)
        self.assertEqual(s_beta[0][0], "/resume run-2026-10-02-beta")

        # 6. Tab completion completes session id
        completed_sess = state.complete_selected_command()
        self.assertEqual(completed_sess, "/resume run-2026-10-02-beta")
        self.assertEqual(state.input_buffer, "/resume run-2026-10-02-beta")

        # 7. /model without space also reveals models list
        state.input_buffer = "/model"
        m_bare = state.get_matching_commands()
        self.assertEqual(len(m_bare), 3)  # /model root + 2 models
        self.assertEqual(m_bare[0][0], "/model")
        self.assertEqual(m_bare[1][0], "/model fast")
        self.assertEqual(m_bare[2][0], "/model smart")

        # 8. /resume without space also reveals recent sessions
        state.input_buffer = "/resume"
        s_bare = state.get_matching_commands()
        self.assertEqual(len(s_bare), 3)  # /resume root + 2 sessions
        self.assertEqual(s_bare[0][0], "/resume")
        self.assertEqual(s_bare[1][0], "/resume run-2026-10-03-alpha")

        # 9. Tab on unique /mod prefix completes with trailing space directly into /model [space]
        tui = CursesTUI(state)
        submitted: list[str] = []
        state.input_buffer = "/mod"
        state.selected_command_idx = 0
        tui.handle_key("\t", lambda text: submitted.append(text))
        self.assertEqual(state.input_buffer, "/model ")

        # 10. Enter on /model [space] selects and submits the highlighted model in one press
        state.selected_command_idx = 0  # fast
        tui.handle_key("\n", lambda text: submitted.append(text))
        self.assertEqual(submitted, ["/model fast"])
        self.assertEqual(state.input_buffer, "")

        # 11. CursesTUI draw renders correct titles
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (30, 100)
        state.input_buffer = "/model "
        tui.draw(mock_stdscr)
        model_border_calls = [
            c for c in mock_stdscr.addstr.call_args_list if "Available Models" in str(c)
        ]
        self.assertGreaterEqual(len(model_border_calls), 1)

        state.input_buffer = "/resume "
        tui.draw(mock_stdscr)
        resume_border_calls = [
            c for c in mock_stdscr.addstr.call_args_list if "Previous Sessions" in str(c)
        ]
        self.assertGreaterEqual(len(resume_border_calls), 1)

    def test_harness_run_tui_resume_continues_step_numbering(self):
        """Invariant: run_tui(resume=...) must continue step numbering past the resumed session."""
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from core.harness import Harness
        from core.model import MockModel
        from core.types import ToolCall

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            runs_dir = tmp_path / "runs"

            def build_harness() -> Harness:
                return Harness(
                    model=MockModel(script=[("working", []), ("done", [])]),
                    workspace_dir=tmp_path / "workspace",
                    global_dir=tmp_path / "global",
                    runs_dir=runs_dir,
                    sandbox=False,
                    verbose=False,
                )

            # Produce a prior session with exactly 2 recorded steps.
            seed = build_harness()
            _, _, _, tracer, loop, prior_run = seed._setup_run(
                task_id="prior",
                system_prompt="SYS",
                initial_instruction="prior work",
                initial_files={},
            )
            script = [
                (
                    "step one",
                    [
                        ToolCall(
                            id="c1", name="write_file", arguments={"path": "a.txt", "content": "x"}
                        )
                    ],
                ),
                ("step two", []),
            ]
            seed.model = MockModel(script=script)
            loop.model = seed.model
            for idx in range(2):
                _, trace = loop.step(step_index=idx)
                tracer.record_step(trace)
            tracer.finalize(finish_reason="completed")
            self.assertEqual(len(tracer.steps), 2)

            # Resume it in TUI mode; the first step of the new turn must be step 3.
            harness = build_harness()
            observed_step_indices: list[int] = []
            real_step = None

            def mock_tui_run(tui_instance, on_user_submit, initial_instruction=None):
                on_user_submit("continue please")

            from core.loop import AgentLoop

            real_step = AgentLoop.step

            def recording_step(self, step_index=None, **kwargs):
                observed_step_indices.append(step_index)
                return real_step(self, step_index=step_index, **kwargs)

            with (
                patch("core.tui.CursesTUI.run", side_effect=mock_tui_run, autospec=True),
                patch.object(AgentLoop, "step", recording_step),
            ):
                harness.run_tui(resume=prior_run.name)

            self.assertTrue(observed_step_indices, "expected at least one step to run after resume")
            self.assertEqual(observed_step_indices[0], 3)
            self.assertEqual(observed_step_indices, sorted(set(observed_step_indices)))

    def test_harness_run_tui_announces_cancelling_and_survives(self):
        """Invariant: a cancel seen during a request announces 'Cancelling...' once and keeps the session."""
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from core.harness import Harness
        from core.model import CancellableModel, ModelCancelledError

        class CancellingModel:
            """Stands in for HttpChatModel: probes, reports a cancel, then raises."""

            model = "cancelling"
            provider = "test"

            def __init__(self) -> None:
                self.probe = None
                self.probe_calls = 0

            def set_cancel_probe(self, probe):
                self.probe = probe

            def generate(self, messages, tools):
                self.probe_calls += 1
                if self.probe is not None and self.probe():
                    raise ModelCancelledError("cancelled mid-request")
                return "done", []

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            model = CancellingModel()
            harness = Harness(
                model=model,
                workspace_dir=tmp / "ws",
                global_dir=tmp / "g",
                runs_dir=tmp / "r",
                sandbox=False,
                verbose=False,
            )
            self.assertIsInstance(model, CancellableModel)

            captured = []

            def mock_tui_run(tui_instance, on_user_submit, initial_instruction=None):
                captured.append(tui_instance.state)
                # Esc is "pressed" from the third poll onward: the probe must see it.
                on_user_submit("do the thing")
                on_user_submit("/status")

            polls = {"n": 0}

            def fake_cancel(self):
                # Per iteration the harness polls once at the loop boundary (odd
                # polls) and once from inside the request via the probe (even
                # polls). Report a cancel only on probe polls so the
                # mid-request path is what gets exercised.
                polls["n"] += 1
                return polls["n"] % 2 == 0

            with (
                patch("core.tui.CursesTUI.run", side_effect=mock_tui_run, autospec=True),
                patch("core.tui.CursesTUI.check_cancel_requested", fake_cancel),
            ):
                harness.run_tui()

            self.assertTrue(captured)
            lines = [ln.text for ln in captured[0].lines]

            announcing = [t for t in lines if "Cancelling" in t]
            self.assertEqual(
                len(announcing), 1, f"expected exactly one announcement, got {announcing}"
            )
            self.assertIn("aborting the active request", announcing[0])
            self.assertNotIn("Ctrl+C cancels immediately", announcing[0])

            # The turn was cancelled, not aborted: the session still responds afterwards.
            self.assertTrue(
                any("cancelled by user" in t for t in lines),
                f"expected a cancellation notice, got {lines[-6:]}",
            )
            self.assertTrue(
                any("Context Tokens:" in t for t in lines), "session should still be usable"
            )
            self.assertFalse(captured[0].turn_active)
            # The probe must be detached once the turn ends.
            self.assertIsNone(model.probe)


if __name__ == "__main__":
    unittest.main()


class TestCommandCatalog(unittest.TestCase):
    """The autocomplete catalog and the router must not drift apart."""

    def test_catalog_covers_every_routable_command(self):
        """Invariant: the TUI offers exactly the commands the router can execute."""
        state = TUIState()
        state.input_buffer = "/"
        self.assertEqual(
            [name for name, _ in state.get_matching_commands()],
            [spec.canonical for spec in COMMAND_SPECS],
        )

    def test_catalog_survives_custom_command_and_skill_rebuilds(self):
        """Invariant: adding resources keeps the built-in entries and appends the new ones."""
        from core.commands import Command
        from core.skills import Skill

        state = TUIState()
        state.set_custom_commands({"review": Command("review", "Review PR", "t", "project")})
        state.set_skills({"deploy": Skill("deploy", "Deploy app", "d/SKILL.md", "project", "body")})

        names = [name for name, _ in state.command_catalog]
        self.assertEqual(names[: len(COMMAND_SPECS)], [s.canonical for s in COMMAND_SPECS])
        self.assertIn("/review", names)
        self.assertIn("/deploy", names)

    def test_skill_menu_shows_summary_and_scope_from_the_dataclass(self):
        """Invariant: the /skill menu reads Skill fields, so summaries are not lost."""
        from core.skills import Skill

        state = TUIState()
        state.set_skills(
            {
                "deploy-tool": Skill(
                    "deploy-tool", "Deploy app to production", "d/SKILL.md", "global", "body"
                )
            }
        )
        state.input_buffer = "/skill "
        matches = dict(state.get_matching_commands())

        self.assertEqual(matches["/skill deploy-tool"], "[global] Deploy app to production")

    def test_model_menu_reuses_the_shared_description_formatter(self):
        """Invariant: the /model menu describes a model exactly like the /model listing."""
        from core.interactive import format_model_desc

        state = TUIState()
        state.set_available_models(
            [{"name": "fast", "model": "gemini", "provider": "google", "description": "Fast"}]
        )
        state.input_buffer = "/model fast"
        command, desc = state.get_matching_commands()[0]
        self.assertEqual(command, "/model fast")
        self.assertEqual(desc, format_model_desc(state.available_models[0]))

    def test_session_menu_truncates_long_previews(self):
        """Invariant: the /resume menu keeps previews inside its narrow column."""
        state = TUIState()
        state.set_available_sessions([{"run_id": "abc", "total_steps": 3, "preview": "x" * 80}])
        state.input_buffer = "/resume abc"
        _, desc = state.get_matching_commands()[0]
        self.assertEqual(desc, "(3 steps) " + "x" * 35)

    def test_login_and_logout_subcommand_menus(self):
        """Invariant: /login offers all providers with source status; /logout offers only auth.json entries."""
        state = TUIState()
        state.set_available_providers(
            [
                {
                    "provider": "openrouter",
                    "effective_source": "auth.json",
                    "has_auth_json": True,
                    "auth_json_masked": "sk-o...1234",
                },
                {
                    "provider": "vercel",
                    "effective_source": "not configured",
                    "has_auth_json": False,
                    "auth_json_masked": "",
                },
            ]
        )

        state.input_buffer = "/login "
        self.assertEqual(
            state.get_matching_commands(),
            [
                ("/login openrouter", "[auth.json]"),
                ("/login vercel", "[not configured]"),
            ],
        )

        state.input_buffer = "/login ver"
        self.assertEqual(state.get_matching_commands(), [("/login vercel", "[not configured]")])

        state.input_buffer = "/logout "
        self.assertEqual(
            state.get_matching_commands(),
            [("/logout openrouter", "[auth.json: sk-o...1234]")],
        )

        state.input_buffer = "/logout ver"
        self.assertEqual(state.get_matching_commands(), [])

    def test_curses_tui_masked_secret_prompt_lifecycle(self):
        """Invariant: masked secret prompt buffers typed chars, hides plaintext in draw, and handles Esc/Enter."""
        import curses
        import threading
        import time

        state = TUIState()
        tui = CursesTUI(state)
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)
        tui.stdscr = mock_stdscr

        results: list[str | None] = []
        worker = threading.Thread(
            target=lambda: results.append(tui.request_secret("API key for vercel: ")),
            daemon=True,
        )
        worker.start()

        # Wait briefly until prompt is active
        deadline = time.monotonic() + 2.0
        while tui._secret_prompt is None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(tui._secret_prompt, "API key for vercel: ")

        submitted: list[str] = []
        for ch in "secX":
            tui.handle_key(ch, submitted.append)
        tui.handle_key(curses.KEY_BACKSPACE, submitted.append)
        tui.handle_key("r", submitted.append)

        # Draw while prompting: must show asterisks, never plaintext secret
        tui.draw(mock_stdscr)
        drawn_texts = [
            c.args[2]
            for c in mock_stdscr.addstr.call_args_list
            if len(c.args) >= 3 and isinstance(c.args[2], str)
        ]
        self.assertIn("API key for vercel: ", drawn_texts)
        self.assertIn("****", drawn_texts)
        self.assertFalse(any("sec" in t for t in drawn_texts))

        tui.handle_key("\n", submitted.append)
        worker.join(timeout=2.0)
        self.assertEqual(results, ["secr"])
        self.assertEqual(submitted, [])
        self.assertIsNone(tui._secret_prompt)

        # Esc cancels prompt with None
        results.clear()
        worker2 = threading.Thread(
            target=lambda: results.append(tui.request_secret("API key: ")),
            daemon=True,
        )
        worker2.start()
        deadline = time.monotonic() + 2.0
        while tui._secret_prompt is None and time.monotonic() < deadline:
            time.sleep(0.01)
        tui.handle_key("a", submitted.append)
        tui.handle_key(27, submitted.append)
        worker2.join(timeout=2.0)
        self.assertEqual(results, [None])

    def test_bare_words_without_slash_do_not_activate_commands_or_exit_in_tui(self):
        """Invariant: TUI commands require a leading '/'; bare words like 'resume' or 'exit' go to the model."""
        import tempfile
        from pathlib import Path

        from core.harness import Harness
        from core.model import MockModel

        # 1. CursesTUI.handle_key: bare 'exit'/'quit' submit as text and return True; '/exit'/'/quit' return False
        state = TUIState()
        tui = CursesTUI(state)
        submitted: list[str] = []
        for bare in ("exit", "quit"):
            state.input_buffer = bare
            state.cursor_pos = len(bare)
            self.assertTrue(tui.handle_key("\n", submitted.append))
        self.assertEqual(submitted, ["exit", "quit"])

        for cmd in ("/exit", "/quit"):
            state.input_buffer = cmd
            state.cursor_pos = len(cmd)
            self.assertFalse(tui.handle_key("\n", submitted.append))
        self.assertEqual(submitted, ["exit", "quit"])

        # 2. Harness.run_tui: bare 'resume' / 'status' / 'model' trigger model turns instead of commands
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            model = MockModel(script=[("Resumed work.", []), ("Status noted.", [])])
            harness = Harness(
                model=model,
                workspace_dir=tmp_path / "ws",
                global_dir=tmp_path / "global",
                runs_dir=tmp_path / "runs",
                sandbox=False,
                verbose=False,
            )
            captured = []

            def mock_tui_run(tui_instance, on_user_submit, initial_instruction=None):
                captured.append(tui_instance.state)
                on_user_submit("resume")
                on_user_submit("status")
                on_user_submit("/status")

            with patch("core.tui.CursesTUI.run", side_effect=mock_tui_run, autospec=True):
                harness.run_tui()

            lines = [ln.text for ln in captured[0].lines]
            self.assertIn("> resume", lines)
            self.assertIn("Resumed work.", lines)
            self.assertIn("> status", lines)
            self.assertIn("Status noted.", lines)
            self.assertTrue(any("Context Tokens:" in ln for ln in lines))

    def test_mouse_wheel_raw_page_keys_scroll_clamping_and_scrollbar(self):
        """Invariant: mouse wheel, raw PgUp/PgDn, and modified arrows scroll; scroll_offset clamps; scrollbar draws on overflow."""
        import curses

        state = TUIState()
        tui = CursesTUI(state)
        for i in range(30):
            state.add_action(f"step {i}")

        # 1. Raw PageUp / PageDown and Ctrl/Alt+Arrow scroll sequences
        tui.handle_key("\x1b[5~", lambda _: None)
        self.assertEqual(state.scroll_offset, 5)
        tui.handle_key("\x1b[6~", lambda _: None)
        self.assertEqual(state.scroll_offset, 0)

        tui.handle_key("\x1b[1;5A", lambda _: None)
        self.assertEqual(state.scroll_offset, 5)
        tui.handle_key("\x1b[1;5B", lambda _: None)
        self.assertEqual(state.scroll_offset, 0)

        tui.handle_key("\x1b[1;3A", lambda _: None)
        self.assertEqual(state.scroll_offset, 1)
        tui.handle_key("\x1b[1;3B", lambda _: None)
        self.assertEqual(state.scroll_offset, 0)

        # 2. SGR mouse wheel sequences scroll by 3 and non-wheel mouse sequences are ignored
        tui.handle_key("\x1b[<64;10;5M", lambda _: None)
        self.assertEqual(state.scroll_offset, 3)
        tui.handle_key("\x1b[<65;10;5M", lambda _: None)
        self.assertEqual(state.scroll_offset, 0)
        tui.handle_key("\x1b[<0;10;5M", lambda _: None)
        self.assertEqual(state.input_buffer, "")
        self.assertEqual(state.scroll_offset, 0)

        # 3. curses KEY_MOUSE wheel events
        button5 = getattr(curses, "BUTTON5_PRESSED", 0)
        mouse_events = [(0, 5, 5, 0, curses.BUTTON4_PRESSED)]
        if button5:
            mouse_events.append((0, 5, 5, 0, button5))
        with patch("core.tui.runner.curses.getmouse", side_effect=mouse_events):
            tui.handle_key(curses.KEY_MOUSE, lambda _: None)
            self.assertEqual(state.scroll_offset, 3)
            if button5:
                tui.handle_key(curses.KEY_MOUSE, lambda _: None)
                self.assertEqual(state.scroll_offset, 0)
            else:
                state.scroll_offset = 0

        # 4. Scroll offset clamps to max_scroll on draw and draws scrollbar on overflow
        state.scroll_up(500)
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (14, 60)  # transcript height = 14 - 4 - 2 = 8
        tui.draw(mock_stdscr)
        self.assertEqual(state.scroll_offset, 22)  # 30 lines - 8 visible rows

        scrollbar_cells = [
            c
            for c in mock_stdscr.addstr.call_args_list
            if len(c.args) >= 3 and c.args[1] == 59 and c.args[2] in ("│", "┃")
        ]
        self.assertEqual(len(scrollbar_cells), 8)
        self.assertTrue(any(c.args[2] == "┃" for c in scrollbar_cells))

    def test_enter_selects_in_one_press_while_tab_and_right_complete_and_resets_selection(self):
        """Invariant: Enter opens subcommand roots and selects leaf options in 1 press; Tab/Right complete without running."""
        import curses

        state = TUIState()
        state.set_available_models(
            [
                {"name": "fast", "model": "gemini", "provider": "google", "description": "Fast"},
                {
                    "name": "smart",
                    "model": "claude",
                    "provider": "anthropic",
                    "description": "Smart",
                },
            ]
        )
        tui = CursesTUI(state)
        submitted: list[str] = []

        # 1. Enter on '/m' opens '/model ' (same as Tab/Right) instead of running bare '/model'
        state.input_buffer = "/m"
        state.cursor_pos = 2
        tui.handle_key("\n", submitted.append)
        self.assertEqual(state.input_buffer, "/model ")
        self.assertEqual(submitted, [])
        self.assertEqual(state.selected_command_idx, 0)

        # 2. Navigating to 'smart' and pressing Enter selects and submits '/model smart' in 1 press
        tui.handle_key(curses.KEY_DOWN, submitted.append)
        self.assertEqual(state.selected_command_idx, 1)
        tui.handle_key("\n", submitted.append)
        self.assertEqual(submitted, ["/model smart"])
        self.assertEqual(state.input_buffer, "")
        self.assertEqual(state.selected_command_idx, 0)

        # 3. Tab on a single match ('/model sm') completes into input without submitting
        state.input_buffer = "/model sm"
        state.cursor_pos = len(state.input_buffer)
        tui.handle_key("\t", submitted.append)
        self.assertEqual(state.input_buffer, "/model smart")
        self.assertEqual(submitted, ["/model smart"])

        # 4. Footer shows 'Enter: Select' on concrete options and 'Enter: Open' on unopened subcommand roots
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)
        tui.draw(mock_stdscr)
        footer_texts = [
            c.args[2]
            for c in mock_stdscr.addstr.call_args_list
            if len(c.args) >= 3 and isinstance(c.args[2], str) and "Navigate" in c.args[2]
        ]
        self.assertTrue(any("Enter: Select" in t for t in footer_texts))

        mock_stdscr.reset_mock()
        state.input_buffer = "/m"
        state.cursor_pos = 2
        tui.draw(mock_stdscr)
        open_footer_texts = [
            c.args[2]
            for c in mock_stdscr.addstr.call_args_list
            if len(c.args) >= 3 and isinstance(c.args[2], str) and "Navigate" in c.args[2]
        ]
        self.assertTrue(any("Enter: Open" in t for t in open_footer_texts))

        # 5. Typing resets a non-zero selected_command_idx back to 0
        state.input_buffer = "/"
        state.cursor_pos = 1
        tui.handle_key(curses.KEY_DOWN, submitted.append)
        self.assertEqual(state.selected_command_idx, 1)
        tui.handle_key("s", submitted.append)
        self.assertEqual(state.selected_command_idx, 0)

    def test_transcript_visual_separation_gutters_and_256_color_surfaces(self):
        """Invariant: user, thought, action, error, and agent blocks get distinct gutters, turn dividers, and 256-color background fills."""
        import curses

        state = TUIState()
        state.add_user("Fix `core/tui.py`")
        state.add_thought("Inspecting code")
        state.add_action("$ pytest (0.2s)")
        state.add_error("$ false (exit 1: boom)")
        state.add_agent("Done.")
        state.add_user("Follow up")

        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)

        # 1. With 256-color support, _init_colors enables extended surface pairs and fills rows
        tui = CursesTUI(state)
        with (
            patch("core.tui.runner.curses.has_colors", return_value=True),
            patch("core.tui.runner.curses.start_color"),
            patch("core.tui.runner.curses.use_default_colors"),
            patch("core.tui.runner.curses.init_pair"),
            patch("core.tui.runner.curses.color_pair", side_effect=lambda p: p << 8),
            patch("core.tui.runner.curses.COLORS", 256, create=True),
            patch("core.tui.runner.curses.COLOR_PAIRS", 64, create=True),
        ):
            tui._init_colors()
            self.assertTrue(tui.has_colors)
            self.assertTrue(tui.has_extended_colors)
            tui.draw(mock_stdscr)

        calls = mock_stdscr.addstr.call_args_list
        # Left-gutter markers identify each operation kind
        gutter_glyphs = [c.args[2] for c in calls if len(c.args) >= 3 and c.args[1] == 0]
        self.assertIn("▎", gutter_glyphs)
        self.assertIn("◌", gutter_glyphs)
        self.assertIn("▸", gutter_glyphs)
        self.assertIn("✖", gutter_glyphs)
        self.assertIn("◆", gutter_glyphs)

        # Turn divider appears before the follow-up user turn
        divider_calls = [
            c
            for c in calls
            if len(c.args) >= 3
            and isinstance(c.args[2], str)
            and c.args[1] == 2
            and c.args[2].startswith("─" * 10)
        ]
        self.assertEqual(len(divider_calls), 1)

        # Full-width surface fills (78 cols = w - 2) for user, action, and error rows
        bg_fills = [
            ((c.args[3] & ~curses.A_BOLD) >> 8, c.args[2])
            for c in calls
            if len(c.args) >= 4 and c.args[1] == 1 and c.args[2] == " " * 78
        ]
        self.assertEqual(
            [pair for pair, _ in bg_fills],
            [7, 9, 11, 7],
        )

        # Inline code inside user message preserves the user surface background (pair 7)
        code_in_user = [
            c
            for c in calls
            if len(c.args) >= 4
            and c.args[2] == "core/tui.py"
            and ((c.args[3] & ~curses.A_BOLD) >> 8) == 7
        ]
        self.assertEqual(len(code_in_user), 1)

        # 2. Fallback on 8-color terminal disables extended surfaces cleanly
        tui_basic = CursesTUI(state)
        with (
            patch("core.tui.runner.curses.has_colors", return_value=True),
            patch("core.tui.runner.curses.start_color"),
            patch("core.tui.runner.curses.use_default_colors"),
            patch("core.tui.runner.curses.init_pair"),
            patch("core.tui.runner.curses.COLORS", 8, create=True),
            patch("core.tui.runner.curses.COLOR_PAIRS", 64, create=True),
        ):
            tui_basic._init_colors()
            self.assertTrue(tui_basic.has_colors)
            self.assertFalse(tui_basic.has_extended_colors)

    def test_mode_subcommand_menu_and_confirm_prompt_lifecycle(self):
        """Invariant: /mode offers permission modes, status bar shows non-auto mode, and request_confirm handles y/n/Esc."""
        import threading
        import time

        state = TUIState()
        state.input_buffer = "/mode "
        self.assertEqual(
            [cmd for cmd, _ in state.get_matching_commands()],
            ["/mode auto", "/mode ask", "/mode read-only"],
        )
        state.input_buffer = "/mode re"
        self.assertEqual(
            [cmd for cmd, _ in state.get_matching_commands()],
            ["/mode read-only"],
        )

        tui = CursesTUI(state)
        state.permission_mode = "auto"
        self.assertFalse(any(p.startswith("mode:") for p in tui._status_parts()))
        state.permission_mode = "ask"
        self.assertIn("mode: ask", tui._status_parts())

        # Without stdscr, request_confirm fails closed (False)
        self.assertFalse(tui.request_confirm("Allow bash? ls"))

        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)
        tui.stdscr = mock_stdscr

        results: list[bool] = []
        worker_yes = threading.Thread(
            target=lambda: results.append(tui.request_confirm("Allow write_file? a.py")),
            daemon=True,
        )
        worker_yes.start()
        deadline = time.monotonic() + 2.0
        while tui._confirm_prompt is None and time.monotonic() < deadline:
            time.sleep(0.01)
        tui.draw(mock_stdscr)
        drawn_texts = [
            c.args[2]
            for c in mock_stdscr.addstr.call_args_list
            if len(c.args) >= 3 and isinstance(c.args[2], str)
        ]
        self.assertTrue(any("Allow write_file? a.py [y/N]" in t for t in drawn_texts))
        tui.handle_key("y", lambda _: None)
        worker_yes.join(timeout=2.0)
        self.assertEqual(results, [True])

        # Esc denies confirmation
        results.clear()
        worker_esc = threading.Thread(
            target=lambda: results.append(tui.request_confirm("Allow bash? rm -rf .")),
            daemon=True,
        )
        worker_esc.start()
        deadline = time.monotonic() + 2.0
        while tui._confirm_prompt is None and time.monotonic() < deadline:
            time.sleep(0.01)
        tui.handle_key(27, lambda _: None)
        worker_esc.join(timeout=2.0)
        self.assertEqual(results, [False])

    def test_read_pending_without_gettimeout_restores_explicit_timeout(self):
        """Invariant: real curses windows lack gettimeout(); _read_pending must restore timeout_ms instead of switching to blocking mode."""
        import curses

        class RealLikeWindow:
            def __init__(self) -> None:
                self.calls: list[tuple[str, Any]] = []
                self._pending = ["[", "A"]

            def nodelay(self, enabled: bool) -> None:
                self.calls.append(("nodelay", enabled))

            def timeout(self, ms: int) -> None:
                self.calls.append(("timeout", ms))

            def get_wch(self) -> str:
                if self._pending:
                    return self._pending.pop(0)
                raise curses.error("no input")

        win = RealLikeWindow()
        self.assertEqual(_read_pending(win, timeout_ms=50), ["[", "A"])
        self.assertEqual(win.calls, [("nodelay", True), ("timeout", 50)])

        # Without timeout_ms fallback, a window lacking gettimeout still falls back to blocking
        win2 = RealLikeWindow()
        win2._pending = []
        self.assertEqual(_read_pending(win2), [])
        self.assertEqual(win2.calls, [("nodelay", True), ("nodelay", False)])

    def test_split_escape_events_and_x10_mouse_and_sgr_fallback_scroll(self):
        """Invariant: concatenated SGR/X10 scroll bursts split cleanly and SGR fallback runs when BUTTON5_PRESSED is 0."""
        import curses as _curses

        # 1. Splitting concatenated SGR bursts, X10 mouse, CSI keys, Alt+char, and trailing chars
        self.assertEqual(
            _split_escape_events("\x1b[<64;10;5M\x1b[<65;10;5M\x1b[<65;10;5Ma"),
            ["\x1b[<64;10;5M", "\x1b[<65;10;5M", "\x1b[<65;10;5M", "a"],
        )
        self.assertEqual(
            _split_escape_events("\x1b[M`**\x1b[Ma**"),
            ["\x1b[M`**", "\x1b[Ma**"],
        )
        self.assertEqual(_split_escape_events("\x1b[M"), ["\x1b[M"])
        self.assertEqual(_split_escape_events("\x1b\x1b[A"), ["\x1b", "\x1b[A"])

        # 2. X10 mouse wheel and KEY_SPREVIOUS / KEY_SNEXT scroll both up and down
        state = TUIState()
        tui = CursesTUI(state)
        for i in range(30):
            state.add_action(f"line {i}")
        tui.handle_key("\x1b[M\x60\x2a\x25", lambda _: None)
        self.assertEqual(state.scroll_offset, 3)
        tui.handle_key("\x1b[M\x61\x2a\x25", lambda _: None)
        self.assertEqual(state.scroll_offset, 0)
        tui.handle_key("\x1b[M\x20\x2a\x25", lambda _: None)
        self.assertEqual(state.scroll_offset, 0)

        sprev = getattr(_curses, "KEY_SPREVIOUS", -1)
        snext = getattr(_curses, "KEY_SNEXT", -1)
        if sprev != -1 and snext != -1:
            tui.handle_key(sprev, lambda _: None)
            self.assertEqual(state.scroll_offset, 5)
            tui.handle_key(snext, lambda _: None)
            self.assertEqual(state.scroll_offset, 0)

        # 3. In run(), when BUTTON5_PRESSED == 0 (macOS ncurses 5), direct SGR mouse tracking
        #    is enabled/disabled, concatenated scroll bursts work, and Escape preserves timeout(50).
        class ScriptedWindow:
            def __init__(self) -> None:
                self.timeouts: list[int] = []
                self.nodelays: list[bool] = []
                # Simulate: Esc -> drained '[' '<' '6' '4' ... (scroll up 6) -> timeout -> scroll down 3 -> /exit
                self._events: list[Any] = [
                    "\x1b",
                    "[",
                    "<",
                    "6",
                    "4",
                    ";",
                    "1",
                    "0",
                    ";",
                    "5",
                    "M",
                    "\x1b",
                    "[",
                    "<",
                    "6",
                    "4",
                    ";",
                    "1",
                    "0",
                    ";",
                    "5",
                    "M",
                    _curses.error("timeout"),
                    "\x1b",
                    "[",
                    "<",
                    "6",
                    "5",
                    ";",
                    "1",
                    "0",
                    ";",
                    "5",
                    "M",
                    "/",
                    "e",
                    "x",
                    "i",
                    "t",
                    "\n",
                ]

            def erase(self) -> None:
                pass

            def addstr(self, *_args: Any) -> None:
                pass

            def move(self, *_args: Any) -> None:
                pass

            def refresh(self) -> None:
                pass

            def getmaxyx(self) -> tuple[int, int]:
                return (24, 80)

            def keypad(self, _v: bool) -> None:
                pass

            def timeout(self, ms: int) -> None:
                self.timeouts.append(ms)

            def nodelay(self, v: bool) -> None:
                self.nodelays.append(v)

            def get_wch(self) -> Any:
                if not self._events:
                    raise EOFError
                item = self._events.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        scr = ScriptedWindow()
        tui2 = CursesTUI(state)
        stdout_buf = io.StringIO()
        draw_calls = 0
        orig_draw = tui2.draw

        def counting_draw(w: Any) -> None:
            nonlocal draw_calls
            if state.turn_active:
                draw_calls += 1
            orig_draw(w)
            # End active turn once the post-scroll timeout tick has drawn so /exit submits cleanly
            if state.scroll_offset == 6 and draw_calls >= 2:
                state.turn_active = False

        state.turn_active = True
        with (
            patch.object(tui2, "draw", counting_draw),
            patch.object(_curses, "wrapper", lambda fn: fn(scr)),
            patch.object(_curses, "cbreak", lambda: None),
            patch.object(_curses, "curs_set", lambda _v: None),
            patch.object(_curses, "BUTTON5_PRESSED", 0, create=True),
            patch.object(_curses, "mousemask") as mock_mousemask,
            patch.object(tui2, "_init_colors", lambda: None),
            contextlib.redirect_stdout(stdout_buf),
        ):
            tui2.run(on_user_submit=lambda _t: None)

        mock_mousemask.assert_not_called()
        out = stdout_buf.getvalue()
        self.assertIn("\x1b[?1000h\x1b[?1006h", out)
        self.assertIn("\x1b[?1006l\x1b[?1000l", out)
        # Scroll up twice (+6) then down once (-3) => +3 (never stuck!)
        self.assertEqual(state.scroll_offset, 3)
        # Timeout was restored after every _read_pending drain, never left blocking
        self.assertTrue(scr.timeouts)
        self.assertTrue(all(t == INPUT_TIMEOUT_MS for t in scr.timeouts))
        self.assertNotIn(False, scr.nodelays)
        # Timeout tick during active turn triggered redraw
        self.assertGreaterEqual(draw_calls, 1)

    def test_mouse_click_moves_cursor_in_single_and_multiline_scrolled_input(self):
        """Invariant: left clicks inside the input box move the caret accurately across SGR, X10, and curses events without inserting gibberish."""
        import curses

        state = TUIState()
        tui = CursesTUI(state)
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)

        # 1. Single-line input: SGR click moves cursor; release and outside clicks do not insert or move
        state.input_buffer = "hello world"
        state.cursor_pos = len(state.input_buffer)
        tui.draw(mock_stdscr)

        # Row 23 (1-based 24) is input_start_row; col 8 (1-based 9) minus prompt "> " (2) -> index 6
        tui.handle_key("\x1b[<0;9;24M", lambda _: None)
        self.assertEqual(state.cursor_pos, 6)
        self.assertEqual(state.input_buffer, "hello world")

        # Mouse release does not move cursor or insert characters
        tui.handle_key("\x1b[<0;3;24m", lambda _: None)
        self.assertEqual(state.cursor_pos, 6)

        # Clicking on prompt gutter (x=0 -> 1-based 1) moves to index 0
        tui.handle_key("\x1b[<0;1;24M", lambda _: None)
        self.assertEqual(state.cursor_pos, 0)

        # Clicking past end of text clamps to len(input_buffer)
        tui.handle_key("\x1b[<0;50;24M", lambda _: None)
        self.assertEqual(state.cursor_pos, 11)

        # Negative: clicking in transcript area leaves cursor unchanged and inserts nothing
        tui.handle_key("\x1b[<0;5;5M", lambda _: None)
        self.assertEqual(state.cursor_pos, 11)
        self.assertEqual(state.input_buffer, "hello world")

        # 2. X10 left-click moves cursor and X10 release is ignored
        x10_col_3 = chr(32 + 1 + 3)  # 1-based col 4 -> x=3 -> offset 1 ("h|ello world")
        x10_row_23 = chr(32 + 1 + 23)
        tui.handle_key(f"\x1b[M\x20{x10_col_3}{x10_row_23}", lambda _: None)
        self.assertEqual(state.cursor_pos, 1)
        tui.handle_key(f"\x1b[M\x23{x10_col_3}{x10_row_23}", lambda _: None)
        self.assertEqual(state.cursor_pos, 1)
        self.assertEqual(state.input_buffer, "hello world")

        # 3. curses KEY_MOUSE click and release
        with patch(
            "core.tui.runner.curses.getmouse",
            side_effect=[
                (0, 6, 23, 0, curses.BUTTON1_PRESSED),
                (0, 2, 23, 0, curses.BUTTON1_RELEASED),
            ],
        ):
            tui.handle_key(curses.KEY_MOUSE, lambda _: None)
            self.assertEqual(state.cursor_pos, 4)
            tui.handle_key(curses.KEY_MOUSE, lambda _: None)
            self.assertEqual(state.cursor_pos, 4)

        # 4. Vertically scrolled multiline input (8 lines -> box_height=6, showing lines 2..7)
        state.input_buffer = "\n".join(f"line{i}" for i in range(8))
        state.cursor_pos = len(state.input_buffer)
        tui.draw(mock_stdscr)
        # input_start_row = 24 - 6 = 18; row 19 (1-based 20) is line3; x=5 (1-based 6) is col 3
        tui.handle_key("\x1b[<0;6;20M", lambda _: None)
        expected_line3_offset = sum(len(f"line{i}") + 1 for i in range(3)) + 3
        self.assertEqual(state.cursor_pos, expected_line3_offset)

        # 5. Horizontally scrolled long single line (w=40 -> available=36, len=100 -> start=64)
        mock_stdscr.getmaxyx.return_value = (24, 40)
        state.input_buffer = "x" * 100
        state.cursor_pos = 100
        tui.draw(mock_stdscr)
        tui.handle_key("\x1b[<0;8;24M", lambda _: None)  # x=7 -> 2 + 5 -> start(64) + 5 = 69
        self.assertEqual(state.cursor_pos, 69)

    def test_mouse_click_selects_menu_items_and_ignores_modal_clicks(self):
        """Invariant: clicking a popup menu item selects/opens it and clicking modal prompts never leaks input."""
        state = TUIState()
        state.set_available_models(
            [
                {"name": "fast", "model": "gemini", "provider": "google", "description": "Fast"},
                {
                    "name": "smart",
                    "model": "claude",
                    "provider": "anthropic",
                    "description": "Smart",
                },
            ]
        )
        state.set_workspace_files(["README.md", "core/tui.py"])
        tui = CursesTUI(state)
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)
        submitted: list[str] = []

        # 1. Command menu: clicking '/model' opens the '/model ' submenu
        state.input_buffer = "/mod"
        state.cursor_pos = 4
        tui.draw(mock_stdscr)
        matches = state.get_matching_commands()
        model_idx = next(i for i, (cmd, _d) in enumerate(matches) if cmd == "/model")
        # separator_row = 20; box_height = len(matches) + 4; top = 20 - box_height
        top = 20 - (len(matches) + 4)
        click_y_1based = (top + 1 + model_idx) + 1
        tui.handle_key(f"\x1b[<0;5;{click_y_1based}M", submitted.append)
        self.assertEqual(state.input_buffer, "/model ")
        self.assertEqual(submitted, [])

        # 2. Subcommand menu: 1st click on 'smart' completes '/model smart'; 2nd click submits it
        tui.draw(mock_stdscr)
        sub_matches = state.get_matching_commands()
        smart_idx = next(i for i, (cmd, _d) in enumerate(sub_matches) if cmd == "/model smart")
        sub_top = 20 - (len(sub_matches) + 4)
        smart_y_1based = (sub_top + 1 + smart_idx) + 1
        tui.handle_key(f"\x1b[<0;5;{smart_y_1based}M", submitted.append)
        self.assertEqual(state.input_buffer, "/model smart")
        self.assertEqual(submitted, [])

        # Clicking the completed leaf item again submits it
        tui.draw(mock_stdscr)
        single_matches = state.get_matching_commands()
        single_top = 20 - (len(single_matches) + 4)
        single_y_1based = (single_top + 1) + 1
        tui.handle_key(f"\x1b[<0;5;{single_y_1based}M", submitted.append)
        self.assertEqual(submitted, ["/model smart"])
        self.assertEqual(state.input_buffer, "")

        # 3. @file menu: clicking 'core/tui.py' completes '@core/tui.py '
        state.input_buffer = "see @"
        state.cursor_pos = 5
        tui.draw(mock_stdscr)
        file_matches = state.get_matching_file_tags()
        tui_idx = next(i for i, (tag, _d) in enumerate(file_matches) if tag == "@core/tui.py")
        file_top = 20 - (len(file_matches) + 4)
        file_y_1based = (file_top + 1 + tui_idx) + 1
        # Negative: clicking the top border does nothing
        tui.handle_key(f"\x1b[<0;5;{file_top + 1}M", submitted.append)
        self.assertEqual(state.input_buffer, "see @")
        # Clicking the entry completes the tag
        tui.handle_key(f"\x1b[<0;5;{file_y_1based}M", submitted.append)
        self.assertEqual(state.input_buffer, "see @core/tui.py ")
        self.assertEqual(state.cursor_pos, len("see @core/tui.py "))

        # 4. Negative: mouse clicks during secret/confirm prompts neither type gibberish nor dismiss
        tui._secret_prompt = "API Key: "
        tui._secret_buffer = "sk-"
        tui.handle_key("\x1b[<0;5;24M", submitted.append)
        self.assertEqual(tui._secret_buffer, "sk-")
        tui._secret_prompt = None
        tui._secret_buffer = ""

        tui._confirm_prompt = "Proceed?"
        tui.handle_key("\x1b[<0;5;24M", submitted.append)
        self.assertEqual(tui._confirm_prompt, "Proceed?")
        tui._confirm_prompt = None

    def test_failed_key_mouse_drains_payload_without_gibberish_and_read_pending_skips_key_codes(
        self,
    ):
        """Invariant: failed curses.getmouse() drains X10/SGR tail bytes cleanly and _read_pending never turns KEY_* ints into Unicode text."""
        import curses

        state = TUIState()
        state.input_buffer = "abcdef"
        state.cursor_pos = 6
        tui = CursesTUI(state)

        # 1. Simulate X10 click where ncurses consumed '\x1b[M' -> KEY_MOUSE, getmouse() raised ERR,
        #    and the 3 payload bytes (' ', '$', '8' -> x=3, y=23) remained in stdscr.
        class X10TailWindow:
            def __init__(self, items: list[Any]) -> None:
                self._items = list(items)

            def getmaxyx(self) -> tuple[int, int]:
                return (24, 80)

            def nodelay(self, _v: bool) -> None:
                pass

            def timeout(self, _ms: int) -> None:
                pass

            def get_wch(self) -> Any:
                if not self._items:
                    raise curses.error("empty")
                return self._items.pop(0)

        tui.stdscr = X10TailWindow([" ", "$", "8"])
        with patch(
            "core.tui.runner.curses.getmouse", side_effect=curses.error("getmouse() returned ERR")
        ):
            tui.handle_key(curses.KEY_MOUSE, lambda _: None)
        self.assertEqual(state.input_buffer, "abcdef")
        self.assertEqual(state.cursor_pos, 1)  # x=3 minus prompt(2) -> 1

        # 2. Simulate SGR click where ncurses consumed '\x1b[<' -> KEY_MOUSE, getmouse() raised ERR,
        #    and '0;7;24M' remained in stdscr (x=6 -> cursor_pos 4).
        tui.stdscr = X10TailWindow(list("0;7;24M"))
        with patch(
            "core.tui.runner.curses.getmouse", side_effect=curses.error("getmouse() returned ERR")
        ):
            tui.handle_key(curses.KEY_MOUSE, lambda _: None)
        self.assertEqual(state.input_buffer, "abcdef")
        self.assertEqual(state.cursor_pos, 4)

        # 3. _read_pending never turns KEY_MOUSE (409 -> 'ƙ') or KEY_UP (259 -> 'ă') into text
        pending_win = X10TailWindow([curses.KEY_MOUSE, " ", "$", "8", curses.KEY_UP, "z"])
        with (
            patch("core.tui.input.curses.getmouse", side_effect=curses.error("err")),
            patch("core.tui.input.curses.tigetstr", return_value=b"\x1b[M"),
        ):
            drained = _read_pending(pending_win, timeout_ms=50)
        self.assertEqual(drained, ["\x1b[M", " ", "$", "8", "z"])
        self.assertEqual(_split_escape_events("".join(drained)), ["\x1b[M $8", "z"])

        # 4. Private CSI sequences with '<', '=', '>' are kept intact by _split_escape_events
        self.assertEqual(
            _split_escape_events("\x1b[>4;0m\x1b[?0u\x1b[<0;5;5M"),
            ["\x1b[>4;0m", "\x1b[?0u", "\x1b[<0;5;5M"],
        )

    def test_bracketed_paste_inserts_multiline_without_submitting_first_line(self):
        """Invariant: bracketed paste inserts multiline text (CR, LF, CRLF, tabs) without running the first line or triggering key bindings."""
        import curses

        state = TUIState()
        state.set_workspace_files(["README.md", "core/tui.py"])
        tui = CursesTUI(state)
        submitted: list[str] = []

        # 1. Multiline paste with CR, CRLF, LF, tabs, leading '/', '@' tag, and embedded ANSI escapes
        tui.handle_key(BRACKETED_PASTE_START, submitted.append)
        for item in [
            "line 1",
            13,  # CR alone -> newline
            "line 2",
            13,
            10,  # CR + LF -> single newline
            "line 3",
            "\n",
            "\t",
            "indented",
            "\x1b",
            "\x1b[A",
            "\x1b[<0;1;1M",
            "\n",
            "/not-a-cmd @README.md",
            curses.KEY_ENTER,
            "after-enter",
        ]:
            tui.handle_key(item, submitted.append)
        self.assertEqual(submitted, [])
        tui.handle_key(BRACKETED_PASTE_END, submitted.append)
        self.assertEqual(submitted, [])
        self.assertEqual(
            state.input_buffer,
            "line 1\nline 2\nline 3\n    indented\n/not-a-cmd @README.md\nafter-enter",
        )

        # Pressing Enter after paste ends submits the entire multiline message
        tui.handle_key("\n", submitted.append)
        self.assertEqual(
            submitted,
            ["line 1\nline 2\nline 3\n    indented\n/not-a-cmd @README.md\nafter-enter"],
        )
        self.assertEqual(state.input_buffer, "")

        # 2. Negative: secret & confirm modals stay safe during bracketed paste
        tui._secret_prompt = "API Key: "
        tui._secret_buffer = ""
        tui.handle_key(BRACKETED_PASTE_START, submitted.append)
        for ch in "sk-123\r\n":
            tui.handle_key(ch, submitted.append)
        tui.handle_key(BRACKETED_PASTE_END, submitted.append)
        self.assertEqual(tui._secret_prompt, "API Key: ")
        self.assertEqual(tui._secret_buffer, "sk-123")
        tui._secret_prompt = None
        tui._secret_buffer = ""

        tui._confirm_prompt = "Proceed?"
        tui.handle_key(BRACKETED_PASTE_START, submitted.append)
        for ch in "y\n":
            tui.handle_key(ch, submitted.append)
        tui.handle_key(BRACKETED_PASTE_END, submitted.append)
        self.assertEqual(tui._confirm_prompt, "Proceed?")
        tui._confirm_prompt = None

        # 3. Ctrl+V clipboard text fallback also normalizes CRLF, CR, and tabs
        with (
            patch("core.tui.runner.read_clipboard_image", return_value=None),
            patch("core.tui.runner.read_clipboard_text", return_value="a\r\nb\rc\n\td"),
        ):
            tui.handle_key("\x16", submitted.append)
        self.assertEqual(state.input_buffer, "a\nb\nc\n    d")

    def test_bracketed_paste_in_run_loop_handles_chunked_paste_and_toggles_mode(self):
        """Invariant: CursesTUI.run enables/disables bracketed paste mode and preserves multiline chunked pastes until Enter."""
        import curses as _curses

        class ScriptedPasteWindow:
            def __init__(self) -> None:
                # Chunk 1 ends right after '\r'; Chunk 2 starts with '\n' and ends paste,
                # then an explicit '\n' submits the whole multiline prompt, then '/exit\n'.
                self._events: list[Any] = [
                    *list(BRACKETED_PASTE_START),
                    *list("first line\r"),
                    _curses.error("timeout"),
                    *list("\nsecond line\n/literal\r\rthird"),
                    *list(BRACKETED_PASTE_END),
                    "\n",
                    _curses.error("timeout"),
                    *list("/exit\n"),
                ]

            def erase(self) -> None:
                pass

            def addstr(self, *_args: Any) -> None:
                pass

            def move(self, *_args: Any) -> None:
                pass

            def refresh(self) -> None:
                pass

            def getmaxyx(self) -> tuple[int, int]:
                return (24, 80)

            def keypad(self, _v: bool) -> None:
                pass

            def timeout(self, _ms: int) -> None:
                pass

            def nodelay(self, _v: bool) -> None:
                pass

            def get_wch(self) -> Any:
                if not self._events:
                    raise EOFError
                item = self._events.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        state = TUIState()
        tui = CursesTUI(state)
        scr = ScriptedPasteWindow()
        submitted: list[str] = []
        stdout_buf = io.StringIO()

        with (
            patch.object(_curses, "wrapper", lambda fn: fn(scr)),
            patch.object(_curses, "cbreak", lambda: None),
            patch.object(_curses, "curs_set", lambda _v: None),
            patch.object(_curses, "BUTTON5_PRESSED", 0, create=True),
            patch.object(_curses, "mousemask"),
            patch.object(tui, "_init_colors", lambda: None),
            contextlib.redirect_stdout(stdout_buf),
        ):
            tui.run(on_user_submit=submitted.append)

        out = stdout_buf.getvalue()
        self.assertIn(BRACKETED_PASTE_ENABLE, out)
        self.assertIn(BRACKETED_PASTE_DISABLE, out)
        # Bracketed paste must stay disabled on exit (not re-enabled after finally).
        self.assertGreater(out.rfind(BRACKETED_PASTE_DISABLE), out.rfind(BRACKETED_PASTE_ENABLE))
        self.assertEqual(submitted, ["first line\nsecond line\n/literal\n\nthird"])
        self.assertFalse(tui._in_bracketed_paste)

        # Standalone '\n' after '\r' consumes the CRLF pair without dropping a subsequent blank line.
        state2 = TUIState()
        tui2 = CursesTUI(state2)
        tui2._insert_pasted_text("a\r")
        tui2._insert_pasted_text("\n")
        tui2._insert_pasted_text("\nb")
        self.assertEqual(state2.input_buffer, "a\n\nb")

    def test_run_loop_handles_split_paste_markers_and_unbracketed_burst_paste(self):
        """Invariant: split bracketed-paste markers and unbracketed multiline bursts insert intact without running line 1."""
        import curses as _curses

        class SplitAndBurstWindow:
            def __init__(self) -> None:
                self._events: list[Any] = [
                    # 1. Start marker split across reads: '\x1b[200' then '~'
                    *list("\x1b[200"),
                    _curses.error("timeout"),  # wait: only split across read calls without timeout
                ]

            def erase(self) -> None:
                pass

            def addstr(self, *_args: Any) -> None:
                pass

            def move(self, *_args: Any) -> None:
                pass

            def refresh(self) -> None:
                pass

            def getmaxyx(self) -> tuple[int, int]:
                return (24, 80)

            def keypad(self, _v: bool) -> None:
                pass

            def timeout(self, _ms: int) -> None:
                pass

            def nodelay(self, _v: bool) -> None:
                pass

            def get_wch(self) -> Any:
                if not self._events:
                    raise EOFError
                item = self._events.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        # Test split markers using two-step queue where _read_pending returns first chunk only
        class ChunkedReadWindow(SplitAndBurstWindow):
            def __init__(self, chunks: list[list[Any]]) -> None:
                super().__init__()
                self._chunks = chunks
                self._cur: list[Any] = []
                self._in_nodelay = False

            def nodelay(self, v: bool) -> None:
                self._in_nodelay = v

            def timeout(self, _ms: int) -> None:
                self._in_nodelay = False

            def get_wch(self) -> Any:
                if self._cur:
                    return self._cur.pop(0)
                if self._in_nodelay:
                    raise _curses.error("nodelay empty")
                if not self._chunks:
                    raise EOFError
                self._cur = list(self._chunks.pop(0))
                if not self._cur:
                    raise _curses.error("timeout")
                item = self._cur.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        scr = ChunkedReadWindow(
            [
                # Chunk 1: split BRACKETED_PASTE_START ('\x1b[200')
                list("\x1b[200"),
                # Chunk 2: '~', body with split end prefix '\x1b[201'
                list("~line one\r\nline two\x1b[201"),
                # Chunk 3: '~' completes BRACKETED_PASTE_END, followed by Enter to submit
                list("~\n"),
                [],  # timeout tick before next paste
                # Chunk 4: Unbracketed multiline paste burst (no \x1b[200~ markers)
                list("burst 1\rburst 2\nburst 3"),
                # Chunk 5: trailing Enter submits the whole unbracketed burst
                ["\n"],
                [],
                # Chunk 6: single-line command '/exit\n' still submits and exits normally
                list("/exit\n"),
            ]
        )

        state = TUIState()
        tui = CursesTUI(state)
        submitted: list[str] = []
        stdout_buf = io.StringIO()

        with (
            patch.object(_curses, "wrapper", lambda fn: fn(scr)),
            patch.object(_curses, "cbreak", lambda: None),
            patch.object(_curses, "curs_set", lambda _v: None),
            patch.object(_curses, "BUTTON5_PRESSED", 0, create=True),
            patch.object(_curses, "mousemask"),
            patch.object(tui, "_init_colors", lambda: None),
            contextlib.redirect_stdout(stdout_buf),
        ):
            tui.run(on_user_submit=submitted.append)

        out = stdout_buf.getvalue()
        self.assertGreater(out.rfind(BRACKETED_PASTE_DISABLE), out.rfind(BRACKETED_PASTE_ENABLE))
        self.assertEqual(submitted, ["line one\nline two", "burst 1\nburst 2\nburst 3"])
        self.assertFalse(tui._in_bracketed_paste)
        self.assertEqual(tui._pending_escape, "")


class TestTUISubpackageArchitecture(unittest.TestCase):
    def test_pure_submodules_have_no_curses_dependency(self):
        """Invariant: markdown and state submodules stay pure and free of curses imports."""
        import ast
        from pathlib import Path

        tui_dir = Path(__file__).resolve().parent.parent / "core" / "tui"
        for filename in ("markdown.py", "state.py"):
            tree = ast.parse((tui_dir / filename).read_text(encoding="utf-8"))
            imported_roots: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported_roots.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_roots.add(node.module.split(".")[0])
            self.assertNotIn("curses", imported_roots, f"{filename} must not import curses")

    def test_facade_reexports_match_submodule_objects(self):
        """Invariant: core.tui facade re-exports identical symbols from its submodules."""
        import core.tui as tui_pkg
        from core.tui import input as tui_input
        from core.tui import markdown as tui_markdown
        from core.tui import runner as tui_runner
        from core.tui import state as tui_state

        self.assertIs(tui_pkg.TUILine, tui_markdown.TUILine)
        self.assertIs(tui_pkg.parse_markdown_to_tui_lines, tui_markdown.parse_markdown_to_tui_lines)
        self.assertIs(tui_pkg.render_markdown_table, tui_markdown.render_markdown_table)
        self.assertIs(tui_pkg.parse_inline_segments, tui_markdown.parse_inline_segments)
        self.assertIs(tui_pkg.TUIState, tui_state.TUIState)
        self.assertIs(tui_pkg.ScreenLayout, tui_state.ScreenLayout)
        self.assertIs(tui_pkg.decode_terminal_sequence, tui_input.decode_terminal_sequence)
        self.assertIs(tui_pkg._read_pending, tui_input._read_pending)
        self.assertIs(tui_pkg._split_escape_events, tui_input._split_escape_events)
        self.assertIs(tui_pkg.CursesTUI, tui_runner.CursesTUI)

        for name in tui_pkg.__all__:
            self.assertTrue(hasattr(tui_pkg, name), f"Missing __all__ export: {name}")


class TestTUIFixesMcpCopyEscOverflow(unittest.TestCase):
    def test_mcp_copy_mouse_subcommand_autocomplete(self):
        """Invariant: /mcp, /copy, and /mouse expose value menus and filter cleanly."""
        state = TUIState()
        state.set_available_mcp_servers(
            [
                {
                    "name": "docs",
                    "status": "connected",
                    "transport": "http",
                    "scope": "global",
                    "mode": "progressive",
                    "tool_count": 3,
                },
                {
                    "name": "github",
                    "status": "failed",
                    "transport": "stdio",
                    "scope": "project",
                    "detail": "missing token",
                },
            ]
        )

        state.input_buffer = "/mcp "
        matches = state.get_matching_commands()
        self.assertEqual([m[0] for m in matches], ["/mcp docs", "/mcp github"])
        self.assertIn("🟢 connected", matches[0][1])
        self.assertIn("❌ failed", matches[1][1])

        state.input_buffer = "/mcp gi"
        self.assertEqual([m[0] for m in state.get_matching_commands()], ["/mcp github"])

        state.input_buffer = "/copy "
        self.assertEqual(
            [m[0] for m in state.get_matching_commands()],
            ["/copy last", "/copy code", "/copy all"],
        )

        state.input_buffer = "/mouse "
        self.assertEqual(
            [m[0] for m in state.get_matching_commands()],
            ["/mouse on", "/mouse off"],
        )

    def test_escape_dismisses_selection_and_menus_before_cancelling_active_turn(self):
        """Invariant: Esc dismisses active selection, @file menu, or / menu before cancelling a running turn."""
        state = TUIState()
        state.set_workspace_files(["README.md", "core/tui/runner.py"])
        state.set_available_models([{"name": "fast", "provider": "google", "description": "Fast"}])
        state.add_agent("Hello world from assistant")
        state.turn_active = True
        tui = CursesTUI(state)
        tui._last_screen_size = (24, 80)

        # 1. Active drag selection: Esc clears selection, does NOT cancel running turn
        tui._sel_anchor = (1, 0)
        tui._sel_end = (1, 5)
        tui.handle_key("\x1b", lambda _: None)
        self.assertFalse(tui._has_selection())
        self.assertFalse(tui._cancel_requested)

        # 2. Open @file menu while turn is active: Esc dismisses tag menu, does NOT cancel turn
        state.input_buffer = "check @RE"
        state.cursor_pos = len(state.input_buffer)
        self.assertTrue(bool(state.get_matching_file_tags()))
        tui.handle_key("\x1b", lambda _: None)
        self.assertEqual(state.input_buffer, "check ")
        self.assertFalse(tui._cancel_requested)

        # 3. Open / command menu while turn is active: Esc clears menu, does NOT cancel turn
        state.input_buffer = "/mc"
        state.cursor_pos = 3
        self.assertTrue(bool(state.get_matching_commands()))
        tui.handle_key("\x1b", lambda _: None)
        self.assertEqual(state.input_buffer, "")
        self.assertFalse(tui._cancel_requested)

        # 4. Open /model subcommand menu while turn is active: Esc clears menu, does NOT cancel turn
        state.input_buffer = "/model "
        state.cursor_pos = 7
        self.assertTrue(bool(state.get_matching_commands()))
        tui.handle_key("\x1b", lambda _: None)
        self.assertEqual(state.input_buffer, "")
        self.assertFalse(tui._cancel_requested)

        # 5. Zero-width anchor (e.g. click without drag) does NOT swallow Esc turn cancellation
        tui._sel_anchor = (1, 2)
        tui._sel_end = (1, 2)
        tui.handle_key("\x1b", lambda _: None)
        self.assertTrue(tui._cancel_requested)
        self.assertIsNone(tui._sel_anchor)

        # 6. Idle input without menus: Esc clears plain input buffer
        state.turn_active = False
        tui._cancel_requested = False
        state.input_buffer = "draft message"
        state.cursor_pos = len(state.input_buffer)
        tui.handle_key("\x1b", lambda _: None)
        self.assertEqual(state.input_buffer, "")
        self.assertFalse(tui._cancel_requested)

    def test_drag_select_copies_text_highlights_reverse_and_ctrl_y_works(self):
        """Invariant: mouse drag selects & copies transcript text cleanly (soft wraps joined), single click does not copy, and Ctrl+Y copies selection or last response."""
        import curses as _curses

        from core.tui import SGR_MOUSE_DISABLE, SGR_MOUSE_ENABLE, write_osc52_clipboard

        state = TUIState()
        state.add_agent("Alpha **bold** gamma")
        state.add_agent("Second line of output")
        tui = CursesTUI(state)

        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)
        tui.stdscr = mock_stdscr
        tui.draw(mock_stdscr)

        # Locate the wrapped row for "Alpha bold gamma"
        wrapped = state.get_wrapped_lines(80)
        alpha_idx = next(i for i, (t, _tag) in enumerate(wrapped) if "Alpha" in t)
        screen_y = 2 + alpha_idx  # 0-based
        y_1based = screen_y + 1

        copied: list[str] = []
        with patch(
            "core.tui.runner.write_clipboard_text", side_effect=lambda t: copied.append(t) or True
        ):
            # 1. Single click + release at same cell -> no copy
            tui.handle_key(f"\x1b[<0;3;{y_1based}M", lambda _: None)
            tui.handle_key(f"\x1b[<0;3;{y_1based}m", lambda _: None)
            self.assertEqual(copied, [])
            self.assertFalse(tui._has_selection())

            # 2. Press at col 2 ('A'), drag to col 12 (through 'Alpha bold'), draw & verify A_REVERSE highlight, release
            tui.handle_key(f"\x1b[<0;3;{y_1based}M", lambda _: None)
            tui.handle_key(f"\x1b[<32;13;{y_1based}M", lambda _: None)
            self.assertTrue(tui._has_selection())

            mock_stdscr.addstr.reset_mock()
            tui.draw(mock_stdscr)
            highlighted = [
                call.args[2]
                for call in mock_stdscr.addstr.call_args_list
                if len(call.args) >= 4
                and call.args[0] == screen_y
                and (call.args[3] & _curses.A_REVERSE)
            ]
            self.assertEqual(highlighted, ["Alpha bold"])

            tui.handle_key(f"\x1b[<0;13;{y_1based}m", lambda _: None)
            self.assertEqual(copied, ["Alpha bold"])
            self.assertIn("Copied 10 chars", state.active_status_notice())

            # 3. Ctrl+Y while selection is still highlighted copies selection and clears it
            tui.handle_key("\x19", lambda _: None)
            self.assertEqual(copied[-1], "Alpha bold")
            self.assertFalse(tui._has_selection())

            # 4. Ctrl+Y with no selection copies the last assistant response
            tui.handle_key("\x19", lambda _: None)
            self.assertEqual(copied[-1], "Second line of output")

        # 5. Negative: Ctrl+Y on empty state sets notice without copying
        empty_tui = CursesTUI(TUIState())
        with patch("core.tui.runner.write_clipboard_text", return_value=True) as mock_clip:
            empty_tui.handle_key("\x19", lambda _: None)
            mock_clip.assert_not_called()
            self.assertIn("Nothing to copy", empty_tui.state.active_status_notice())

        # 6. Runtime mouse toggle emits SGR disable/enable sequences
        out_buf = io.StringIO()
        tui._direct_sgr_mouse_active = True
        with (
            contextlib.redirect_stdout(out_buf),
            patch.object(_curses, "BUTTON5_PRESSED", 0, create=True),
        ):
            self.assertFalse(tui.set_mouse_enabled(False))
            self.assertFalse(tui.mouse_enabled)
            self.assertTrue(tui.set_mouse_enabled(True))
            self.assertTrue(tui.mouse_enabled)
        self.assertIn(SGR_MOUSE_DISABLE, out_buf.getvalue())
        self.assertIn(SGR_MOUSE_ENABLE, out_buf.getvalue())

        # 7. OSC 52 helper encodes base64 and enforces negative cases (empty / oversized)
        osc_buf = io.StringIO()
        with contextlib.redirect_stdout(osc_buf):
            self.assertTrue(write_osc52_clipboard("hello"))
            self.assertFalse(write_osc52_clipboard(""))
            self.assertFalse(write_osc52_clipboard("abcdef", max_bytes=4))
        self.assertEqual(osc_buf.getvalue(), "\x1b]52;c;aGVsbG8=\x07")

        # 8. Soft-wrapped line whose space falls right at wrap boundary rejoins with space intact
        wrap_state = TUIState()
        wrap_state.add_agent("0123456789 secondword")
        wrap_tui = CursesTUI(wrap_state)
        # width=13 -> eff_width=10 -> line 1 is "0123456789", boundary space dropped, line 2 is "secondword"
        w_lines = wrap_state.get_wrapped_lines_with_breaks(13)
        first_idx = next(i for i, (t, _tag, _sep) in enumerate(w_lines) if t == "0123456789")
        self.assertEqual(w_lines[first_idx + 1][0], "secondword")
        self.assertEqual(w_lines[first_idx + 1][2], " ")
        wrap_tui._sel_anchor = (first_idx, 0)
        wrap_tui._sel_end = (first_idx + 1, 10)
        self.assertEqual(wrap_tui._extract_selected_text(13), "0123456789 secondword")

        # 9. Transient status notice reports expiration for idle redraw clearing
        wrap_state.set_status_notice("📋 Copied", duration=0.0)
        wrap_state._status_notice_until = 0.0
        self.assertTrue(wrap_state.has_expired_status_notice())
        self.assertEqual(wrap_state.active_status_notice(), "")
        self.assertFalse(wrap_state.has_expired_status_notice())

    def test_thinking_transcript_and_status_never_overflow_onto_writing_line(self):
        """Invariant: multiline/ANSI/tab/wide-Unicode thinking text and status bars never overflow onto the input line."""
        from core.tui import _dwidth

        state = TUIState(title="microharness · 🚀" + "X" * 60)
        state.turn_active = True
        state.provider_name = "anthropic"
        state.model_name = "claude-sonnet-4-20250514"
        state.cache_ttl = "5M"
        state.reasoning = "HIGH"
        state.cwd = "/very/long/path/with/emoji/🚀/" + "dir/" * 15
        state.git_branch = "feature/wide-branch-name"
        state.add_pending_image(
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}, "shot.png"
        )
        state.add_thought("first line\nsecond\tline\r\n\x1b[31mred\x1b[0m " + "⚠️" * 30 + "中" * 30)
        state.begin_stream()
        state.append_stream_reasoning(
            "step 1\nstep 2\twith\ttabs\r\n" + "🚀" * 35 + "\x1b[1mbold\x1b[0m"
        )
        state.input_buffer = "l1\nl2\nl3\nl4\n" + "🚀" * 25
        state.cursor_pos = len(state.input_buffer)

        tui = CursesTUI(state)

        for height, width in ((8, 40), (12, 40), (20, 60)):
            writes: list[tuple[int, int, str]] = []

            class RecordingWindow:
                def erase(self) -> None:
                    pass

                def refresh(self) -> None:
                    pass

                def getmaxyx(self) -> tuple[int, int]:
                    return (height, width)

                def addstr(self, y: int, x: int, text: str, *_args: Any) -> None:
                    writes.append((y, x, text))

                def move(self, _y: int, _x: int) -> None:
                    pass

            layout = tui._screen_layout(height)
            self.assertGreaterEqual(layout.separator_row, 3)
            self.assertLess(layout.telemetry_row, layout.input_start_row)

            tui.draw(RecordingWindow())

            for y, x, text in writes:
                self.assertNotIn("\n", text, f"Newline leaked into addstr at ({y}, {x}): {text!r}")
                self.assertNotIn("\r", text, f"CR leaked into addstr at ({y}, {x}): {text!r}")
                self.assertNotIn("\t", text, f"Tab leaked into addstr at ({y}, {x}): {text!r}")
                self.assertNotIn("\x1b", text, f"ANSI escape leaked at ({y}, {x}): {text!r}")
                self.assertLessEqual(
                    x + _dwidth(text),
                    width,
                    f"Row {y} overflowed width {width}: x={x}, dwidth={_dwidth(text)}, text={text!r}",
                )

            # Writing line rows must ONLY contain the input prompt / buffer text, never Thinking or status
            input_rows = [text for y, _x, text in writes if y >= layout.input_start_row]
            for text in input_rows:
                self.assertNotIn("Thinking:", text)
                self.assertNotIn("running", text)
                self.assertNotIn("context:", text)

    def test_rate_limit_notice_uses_status_reporter_instead_of_stdout(self):
        """Invariant: HttpChatModel routes 429 rate-limit wait notices through status_reporter so TUI stdout stays clean."""
        import email.message
        import urllib.error

        from core.model import HttpChatModel

        model = HttpChatModel(base_url="http://localhost:8000/v1/chat/completions", model="demo")
        notices: list[str] = []
        model.set_status_reporter(notices.append)

        headers = email.message.Message()
        headers["Retry-After"] = "1"
        err = urllib.error.HTTPError(model.endpoint, 429, "Too Many Requests", headers, None)
        stdout_buf = io.StringIO()
        with (
            contextlib.redirect_stdout(stdout_buf),
            patch.object(model, "_wait_or_cancel") as mock_wait,
        ):
            model._wait_out_rate_limit(err, "rate limited", attempt=0)

        self.assertEqual(stdout_buf.getvalue(), "")
        self.assertEqual(len(notices), 1)
        self.assertIn("Rate Limit 429", notices[0])
        mock_wait.assert_called_once_with(1.0)

    def test_worker_thread_marshals_mouse_and_osc52_and_prefers_sgr_on_ncurses_v2(self):
        """Invariant: worker-thread /mouse and OSC 52 writes marshal to UI thread, and direct SGR enables drag on ncurses v2."""
        import curses as _curses
        import threading

        from core.tui import SGR_MOUSE_DISABLE, SGR_MOUSE_ENABLE

        state = TUIState()
        tui = CursesTUI(state)
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)
        tui.stdscr = mock_stdscr

        # Direct SGR mouse mode is enabled even when BUTTON4_PRESSED and BUTTON5_PRESSED are both non-zero
        cfg_buf = io.StringIO()
        with (
            contextlib.redirect_stdout(cfg_buf),
            patch.object(_curses, "BUTTON4_PRESSED", 0x10000, create=True),
            patch.object(_curses, "BUTTON5_PRESSED", 0x200000, create=True),
            patch.object(_curses, "mousemask") as mock_mousemask,
        ):
            curses_on, sgr_on = tui._configure_mouse()
        self.assertFalse(curses_on)
        self.assertTrue(sgr_on)
        mock_mousemask.assert_not_called()
        self.assertEqual(cfg_buf.getvalue(), SGR_MOUSE_ENABLE)
        tui._curses_mouse_active = curses_on
        tui._direct_sgr_mouse_active = sgr_on

        # Worker-thread calls marshal mouse disable/enable and OSC 52 without touching stdout off-thread
        worker_out = io.StringIO()
        worker_results: list[bool] = []

        def _worker() -> None:
            with (
                contextlib.redirect_stdout(worker_out),
                patch("core.tui.runner.write_clipboard_text", return_value=False),
                patch.object(_curses, "mousemask") as w_mousemask,
            ):
                worker_results.append(tui.set_mouse_enabled(False))
                worker_results.append(tui.copy_text("hello"))
                worker_results.append(tui.copy_text(""))  # negative: empty rejected
                w_mousemask.assert_not_called()

        t = threading.Thread(target=_worker)
        t.start()
        t.join(timeout=2.0)

        self.assertEqual(worker_results, [False, True, False])
        self.assertEqual(worker_out.getvalue(), "")
        self.assertFalse(tui.mouse_enabled)
        self.assertTrue(tui._direct_sgr_mouse_active)  # not yet torn down until UI thread drains
        self.assertTrue(tui._redraw_requested)

        # UI thread drains pending mouse transition and OSC 52 write during read timeout
        ui_out = io.StringIO()
        with contextlib.redirect_stdout(ui_out), patch.object(tui, "draw"):
            self.assertTrue(tui._handle_read_timeout(mock_stdscr, lambda _s: None))
        self.assertFalse(tui._direct_sgr_mouse_active)
        self.assertIn(SGR_MOUSE_DISABLE, ui_out.getvalue())
        self.assertIn("\x1b]52;c;aGVsbG8=\x07", ui_out.getvalue())

        # Headless mode (stdscr is None) still executes immediately on caller thread
        headless_tui = CursesTUI(TUIState())
        headless_out = io.StringIO()
        with (
            contextlib.redirect_stdout(headless_out),
            patch("core.tui.runner.write_clipboard_text", return_value=False),
        ):
            self.assertTrue(headless_tui.copy_text("hi"))
        self.assertEqual(headless_out.getvalue(), "\x1b]52;c;aGk=\x07")

        # Direct UI-thread set_mouse_enabled clears any stale worker-queued transition
        tui._pending_mouse_mode = True
        tui._direct_sgr_mouse_active = True
        override_out = io.StringIO()
        with contextlib.redirect_stdout(override_out):
            self.assertFalse(tui.set_mouse_enabled(False))
            tui._flush_pending_terminal_actions()
        self.assertFalse(tui.mouse_enabled)
        self.assertFalse(tui._direct_sgr_mouse_active)
        self.assertNotIn(SGR_MOUSE_ENABLE, override_out.getvalue())

        # _restore_terminal flushes OSC 52 queued by worker during shutdown without re-enabling mouse
        shutdown_out = io.StringIO()

        def _late_copy() -> None:
            with patch("core.tui.runner.write_clipboard_text", return_value=False):
                tui.set_mouse_enabled(True)
                tui.copy_text("bye")

        tui.worker_thread = threading.Thread(target=_late_copy)
        tui.worker_thread.start()
        with contextlib.redirect_stdout(shutdown_out):
            tui._restore_terminal(False, True, None)
        self.assertIn("\x1b]52;c;Ynll\x07", shutdown_out.getvalue())
        self.assertNotIn(SGR_MOUSE_ENABLE, shutdown_out.getvalue())
        self.assertIn(SGR_MOUSE_DISABLE, shutdown_out.getvalue())

    def test_selection_clears_on_resize_width_change_and_end_stream(self):
        """Invariant: stale wrapped-row selections clear on KEY_RESIZE, width change, and end_stream()."""
        import curses as _curses

        state = TUIState()
        state.add_agent("Alpha beta gamma delta")
        tui = CursesTUI(state)
        mock_stdscr = MagicMock()
        mock_stdscr.getmaxyx.return_value = (24, 80)
        tui.stdscr = mock_stdscr
        tui.draw(mock_stdscr)

        wrapped = state.get_wrapped_lines(80)
        alpha_idx = next(i for i, (t, _tag) in enumerate(wrapped) if "Alpha" in t)
        y_1based = 2 + alpha_idx + 1

        # 1. Selection clears on KEY_RESIZE
        tui.handle_key(f"\x1b[<0;3;{y_1based}M", lambda _: None)
        tui.handle_key(f"\x1b[<32;10;{y_1based}M", lambda _: None)
        self.assertTrue(tui._has_selection())
        tui.handle_key(_curses.KEY_RESIZE, lambda _: None)
        self.assertFalse(tui._has_selection())

        # 2. Selection clears when draw() observes a changed terminal width
        tui.handle_key(f"\x1b[<0;3;{y_1based}M", lambda _: None)
        tui.handle_key(f"\x1b[<32;10;{y_1based}M", lambda _: None)
        self.assertTrue(tui._has_selection())
        mock_stdscr.getmaxyx.return_value = (24, 60)
        tui.draw(mock_stdscr)
        self.assertFalse(tui._has_selection())

        # 3. Idle end_stream() does NOT invalidate selection; active end_stream() DOES
        mock_stdscr.getmaxyx.return_value = (24, 80)
        tui.draw(mock_stdscr)
        tui.handle_key(f"\x1b[<0;3;{y_1based}M", lambda _: None)
        tui.handle_key(f"\x1b[<32;10;{y_1based}M", lambda _: None)
        self.assertTrue(tui._has_selection())
        state.end_stream()
        self.assertTrue(tui._has_selection())

        state.begin_stream()
        state.append_stream_text("streaming chunk")
        tui.draw(mock_stdscr)
        tui.handle_key(f"\x1b[<0;3;{y_1based}M", lambda _: None)
        tui.handle_key(f"\x1b[<32;10;{y_1based}M", lambda _: None)
        self.assertTrue(tui._has_selection())
        state.end_stream()
        self.assertFalse(tui._has_selection())
        self.assertIsNone(tui._selection_bounds(width=80))

        # 4. Drag start discards stale pos when layout_version bumps mid-_screen_to_transcript_pos
        orig_screen_to_pos = tui._screen_to_transcript_pos

        def _bumped_pos(x: int, y: int, *, clamp_y: bool = False):
            pos = orig_screen_to_pos(x, y, clamp_y=clamp_y)
            state.layout_version += 1
            return pos

        with patch.object(tui, "_screen_to_transcript_pos", side_effect=_bumped_pos):
            tui.handle_key(f"\x1b[<0;3;{y_1based}M", lambda _: None)
        self.assertFalse(tui._sel_dragging)
        self.assertIsNone(tui._sel_anchor)
