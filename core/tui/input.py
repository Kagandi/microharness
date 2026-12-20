"""Terminal escape, mouse, paste, and raw-key decoding helpers for the TUI."""

from __future__ import annotations

import base64
import curses
import re
import sys
from typing import Any

from core.defaults import load_defaults

_DEFAULTS = load_defaults()
DEFAULT_OSC52_MAX_BYTES: int = int(_DEFAULTS["tui_osc52_max_bytes"])

try:
    import termios as _termios
except ImportError:  # Windows
    _termios = None  # type: ignore[assignment]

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
# SGR mouse tracking: 1000 (press/release/wheel) + 1006 (SGR coords) + 1002 (button-drag motion).
SGR_MOUSE_ENABLE = "\x1b[?1000h\x1b[?1006h\x1b[?1002h"
SGR_MOUSE_DISABLE = "\x1b[?1002l\x1b[?1006l\x1b[?1000l"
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
    if bstate & getattr(curses, "REPORT_MOUSE_POSITION", 0):
        return f"\x1b[<32;{mx + 1};{my + 1}M"
    if bstate & getattr(curses, "BUTTON1_RELEASED", 0):
        return f"\x1b[<0;{mx + 1};{my + 1}m"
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


def encode_osc52_sequence(text: str, *, max_bytes: int = DEFAULT_OSC52_MAX_BYTES) -> str | None:
    """Encodes ``text`` as an OSC 52 escape sequence, or ``None`` if empty or oversized."""
    if not text:
        return None
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    if max_bytes > 0 and len(encoded) > max_bytes:
        return None
    return f"\x1b]52;c;{encoded}\x07"


def write_osc52_clipboard(text: str, *, max_bytes: int = DEFAULT_OSC52_MAX_BYTES) -> bool:
    """Copies ``text`` to the terminal clipboard via an OSC 52 escape sequence.

    Works even over SSH/tmux when the terminal supports OSC 52. Returns ``False``
    if ``text`` is empty or its UTF-8 base64 payload exceeds ``max_bytes``.
    """
    sequence = encode_osc52_sequence(text, max_bytes=max_bytes)
    if sequence is None:
        return False
    _write_terminal_control(sequence)
    return True


def _reset_key_reporting() -> None:
    """Restores normal key reporting so typing "Shift+2" reaches us as "@".

    Terminals left in modifyOtherKeys mode deliver shifted keys as escape
    sequences, which would turn ordinary typing into navigation.
    """
    _write_terminal_control("\x1b[>4;0m")


def _disable_termios_vlnext() -> tuple[int, list[Any]] | None:
    """Disables POSIX VLNEXT (Ctrl+V literal-next) on stdin so Ctrl+V reaches the TUI."""
    if _termios is None or not sys.stdin.isatty():
        return None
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
        return (fd, old_attrs)
    except Exception:
        return None


def _restore_termios_attrs(saved: tuple[int, list[Any]] | None) -> None:
    """Restores saved POSIX termios attributes if available."""
    if saved is None or _termios is None:
        return
    fd, old_attrs = saved
    try:
        _termios.tcsetattr(fd, _termios.TCSANOW, old_attrs)
    except Exception:
        pass
