from __future__ import annotations

import base64
import binascii
import copy
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.defaults import load_defaults

_DEFAULTS = load_defaults()
DEFAULT_MAX_IMAGE_BYTES: int = int(_DEFAULTS["max_image_bytes"])
DEFAULT_IMAGE_TOKEN_ESTIMATE: int = int(_DEFAULTS["image_token_estimate"])
ALLOWED_IMAGE_MIME_TYPES: frozenset[str] = frozenset(
    str(m).strip().lower() for m in _DEFAULTS["allowed_image_mime_types"]
)

_MIME_ALIASES: dict[str, str] = {"image/jpg": "image/jpeg"}
IMAGE_FILE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})
_INLINE_DATA_URI_RE = re.compile(
    r"data:(image/[a-zA-Z0-9.+_-]+);base64,([A-Za-z0-9+/=\s]{64,})",
    re.IGNORECASE,
)


def _split_data_uri(uri: str) -> tuple[str | None, bool, str] | None:
    """Splits a ``data:`` URI into ``(mime_type, is_base64, payload)`` or ``None``."""
    stripped = uri.strip()
    if not stripped.lower().startswith("data:"):
        return None
    header, sep, payload = stripped[5:].partition(",")
    if not sep:
        return None, False, ""
    tokens = [tok.strip() for tok in header.split(";") if tok.strip()]
    is_b64 = any(tok.lower() == "base64" for tok in tokens)
    mime = tokens[0] if tokens and tokens[0].lower() != "base64" and "/" in tokens[0] else None
    return mime, is_b64, payload


ContentPart = dict[str, Any]
MessageContent = str | list[ContentPart]


def utc_timestamp() -> str:
    """Returns the current UTC time as an ISO-8601 string with millisecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


ASSISTANT_EXTRA_KEYS: tuple[str, ...] = ("reasoning_content", "reasoning", "reasoning_details")

STREAM_TEXT = "text"
STREAM_REASONING = "reasoning"
STREAM_TOOL_CALL = "tool_call"
STREAM_USAGE = "usage"
STREAM_DONE = "done"

DOOM_LOOP = "doom_loop"
ENVIRONMENT_ERROR = "environment_error"
HOOK_BLOCKED = "hook_blocked"
RUNAWAY_GENERATION = "runaway_generation"

_PERMISSION_MODE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "ask": "ask",
    "read-only": "read-only",
    "readonly": "read-only",
    "read_only": "read-only",
    "ro": "read-only",
}


def normalize_permission_mode(mode: str | None) -> str:
    """Normalizes a permission mode to ``'auto'``, ``'ask'``, or ``'read-only'``."""
    if mode is None:
        return "auto"
    val = str(mode).strip().lower()
    if not val:
        return "auto"
    canonical = _PERMISSION_MODE_ALIASES.get(val)
    if canonical is not None:
        return canonical
    raise ValueError(
        f"Unsupported permission_mode: '{mode}'. Valid options: 'auto', 'ask', 'read-only'."
    )


def _format_byte_size(size_bytes: int) -> str:
    """Formats an image byte count concisely for placeholders and trace previews."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    return f"{size_bytes / 1024:.1f} KB"


def sniff_image_mime_type(data: bytes) -> str | None:
    """Detects an allowed image MIME type from raw magic bytes using Python stdlib only."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def normalize_image_mime_type(
    mime_type: str | None,
    *,
    allowed: frozenset[str] = ALLOWED_IMAGE_MIME_TYPES,
) -> str:
    """Normalizes and validates an image MIME type against ``allowed``."""
    raw = (mime_type or "").strip().split(";", 1)[0].strip().lower()
    canonical = _MIME_ALIASES.get(raw, raw)
    if canonical not in allowed:
        supported = ", ".join(sorted(allowed))
        raise ValueError(f"Unsupported image MIME type {mime_type!r}. Supported: {supported}.")
    return canonical


def decode_base64_image(
    data: str,
    mime_type: str | None = None,
    *,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> tuple[bytes, str, str]:
    """Validates and decodes a base64 image string or ``data:`` URI.

    Returns:
        ``(decoded_bytes, normalized_mime_type, clean_base64)``
    """
    if not isinstance(data, str) or not data.strip():
        raise ValueError("Image base64 payload must be a non-empty string.")

    raw_str = data.strip()
    uri_mime: str | None = None
    split_res = _split_data_uri(raw_str)
    if split_res is not None:
        uri_mime, is_b64, b64_body = split_res
        if not is_b64:
            raise ValueError("Image data URI must be base64-encoded (data:<mime>;base64,...).")
    else:
        b64_body = raw_str

    clean_b64 = re.sub(r"\s+", "", b64_body)
    if not clean_b64:
        raise ValueError("Empty image base64 payload.")

    padding = 2 if clean_b64.endswith("==") else (1 if clean_b64.endswith("=") else 0)
    approx_bytes = max(0, (len(clean_b64) * 3) // 4 - padding)
    if max_bytes > 0 and approx_bytes > max_bytes:
        raise ValueError(
            f"Image payload ({approx_bytes} bytes) exceeds max_image_bytes ({max_bytes})."
        )

    try:
        decoded = base64.b64decode(clean_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc

    if not decoded:
        raise ValueError("Decoded image payload is empty.")
    if max_bytes > 0 and len(decoded) > max_bytes:
        raise ValueError(
            f"Image payload ({len(decoded)} bytes) exceeds max_image_bytes ({max_bytes})."
        )

    explicit_mime = (mime_type or uri_mime or "").strip().split(";", 1)[0].strip().lower()
    if explicit_mime in ("", "image/*", "application/octet-stream"):
        sniffed = sniff_image_mime_type(decoded)
        if sniffed is None:
            raise ValueError("Unable to detect a supported image MIME type from payload bytes.")
        norm_mime = normalize_image_mime_type(sniffed)
    else:
        norm_mime = normalize_image_mime_type(explicit_mime)

    return decoded, norm_mime, clean_b64


def parse_image_data_uri(
    uri: str,
    *,
    max_bytes: int | None = DEFAULT_MAX_IMAGE_BYTES,
) -> tuple[str, str, int] | None:
    """Parses and validates a ``data:image/...;base64,...`` URI, or returns ``None`` for non-data URIs."""
    if not isinstance(uri, str) or not uri.strip().lower().startswith("data:"):
        return None
    effective_max = DEFAULT_MAX_IMAGE_BYTES if max_bytes is None else max_bytes
    decoded, norm_mime, clean_b64 = decode_base64_image(uri, max_bytes=effective_max)
    return norm_mime, clean_b64, len(decoded)


def build_image_data_uri(
    data: str,
    mime_type: str | None = None,
    *,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> str:
    """Validates an image payload and returns a canonical ``data:<mime>;base64,...`` URI."""
    _, norm_mime, clean_b64 = decode_base64_image(data, mime_type=mime_type, max_bytes=max_bytes)
    return f"data:{norm_mime};base64,{clean_b64}"


def build_image_part_from_base64(
    data: str,
    mime_type: str | None = None,
    *,
    detail: str | None = None,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> ContentPart:
    """Builds a validated OpenAI-style ``image_url`` content part from base64 data."""
    data_uri = build_image_data_uri(data, mime_type=mime_type, max_bytes=max_bytes)
    image_obj: dict[str, Any] = {"url": data_uri}
    if isinstance(detail, str) and detail.strip():
        image_obj["detail"] = detail.strip()
    return {"type": "image_url", "image_url": image_obj}


def is_image_file_path(path: Path | str) -> bool:
    """True when ``path`` has a supported raster image file extension."""
    return Path(path).suffix.lower() in IMAGE_FILE_EXTENSIONS


def load_image_file(
    path: Path | str,
    *,
    detail: str | None = None,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> ContentPart:
    """Reads and validates an image file from disk into an OpenAI-style ``image_url`` part."""
    img_path = Path(path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    file_size = img_path.stat().st_size
    if file_size <= 0:
        raise ValueError(f"Image file is empty: {path}")
    if max_bytes > 0 and file_size > max_bytes:
        raise ValueError(
            f"Image file '{path}' ({file_size} bytes) exceeds max_image_bytes ({max_bytes})."
        )
    raw = img_path.read_bytes()
    sniffed = sniff_image_mime_type(raw)
    if sniffed is None:
        supported = ", ".join(sorted(ALLOWED_IMAGE_MIME_TYPES))
        raise ValueError(
            f"Unsupported or unrecognized image format for '{path}'. Supported: {supported}."
        )
    b64 = base64.b64encode(raw).decode("ascii")
    return build_image_part_from_base64(b64, sniffed, detail=detail, max_bytes=max_bytes)


def _load_clipboard_file_candidate(
    raw_text: str, *, max_bytes: int = DEFAULT_MAX_IMAGE_BYTES
) -> tuple[ContentPart, str] | None:
    """Loads an image if ``raw_text`` is a single-line path to an existing image file."""
    cleaned = raw_text.strip()
    if not cleaned or "\n" in cleaned or "\r" in cleaned:
        return None
    if (cleaned.startswith("'") and cleaned.endswith("'")) or (
        cleaned.startswith('"') and cleaned.endswith('"')
    ):
        cleaned = cleaned[1:-1].strip()
    candidate = Path(cleaned).expanduser()
    if not candidate.is_file() or not is_image_file_path(candidate):
        return None
    part = load_image_file(candidate, max_bytes=max_bytes)
    return part, f"{candidate.name} ({_format_byte_size(candidate.stat().st_size)})"


def read_clipboard_text(*, timeout: float = 3.0) -> str | None:
    """Reads plain UTF-8 text from the OS clipboard using pure-stdlib platform tools."""
    try:
        if sys.platform == "darwin" and shutil.which("pbpaste"):
            proc = subprocess.run(
                ["pbpaste"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            return proc.stdout if proc.returncode == 0 and proc.stdout else None
        if sys.platform.startswith("linux"):
            if shutil.which("wl-paste"):
                proc = subprocess.run(
                    ["wl-paste", "--no-newline"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                )
                if proc.returncode == 0 and proc.stdout:
                    return proc.stdout
            if shutil.which("xclip"):
                proc = subprocess.run(
                    ["xclip", "-selection", "clipboard", "-o"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                )
                if proc.returncode == 0 and proc.stdout:
                    return proc.stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def write_clipboard_text(text: str, *, timeout: float = 3.0) -> bool:
    """Writes plain UTF-8 text to the OS clipboard using pure-stdlib platform tools.

    Returns ``True`` if a native clipboard utility accepted the payload, else ``False``.
    """
    if not text:
        return False

    commands: list[list[str]] = []
    if sys.platform == "darwin":
        if shutil.which("pbcopy"):
            commands.append(["pbcopy"])
    elif sys.platform.startswith("linux"):
        if shutil.which("wl-copy"):
            commands.append(["wl-copy"])
        if shutil.which("xclip"):
            commands.append(["xclip", "-selection", "clipboard"])
        if shutil.which("xsel"):
            commands.append(["xsel", "--clipboard", "--input"])
    elif sys.platform == "win32" and shutil.which("clip"):
        commands.append(["clip"])

    for cmd in commands:
        try:
            proc = subprocess.run(
                cmd,
                input=text,
                text=True,
                encoding="utf-8",
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
            )
            if proc.returncode == 0:
                return True
        except (OSError, subprocess.SubprocessError):
            continue
    return False


def _read_darwin_clipboard_image(
    tmp_dir: Path, *, timeout: float = 3.0, max_bytes: int = DEFAULT_MAX_IMAGE_BYTES
) -> tuple[ContentPart, str] | None:
    if not shutil.which("osascript"):
        return None
    clip_png = tmp_dir / "clipboard.png"
    clip_jpg = tmp_dir / "clipboard.jpg"
    clip_tiff = tmp_dir / "clipboard.tiff"
    script = f"""
try
    set imgData to the clipboard as «class PNGf»
    set fp to open for access POSIX file "{clip_png}" with write permission
    set eof of fp to 0
    write imgData to fp
    close access fp
    return "png"
end try
try
    set imgData to the clipboard as JPEG picture
    set fp to open for access POSIX file "{clip_jpg}" with write permission
    set eof of fp to 0
    write imgData to fp
    close access fp
    return "jpg"
end try
try
    set imgData to the clipboard as TIFF picture
    set fp to open for access POSIX file "{clip_tiff}" with write permission
    set eof of fp to 0
    write imgData to fp
    close access fp
    return "tiff"
end try
try
    return "file:" & POSIX path of (the clipboard as «class furl»)
end try
return "none"
"""
    try:
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    status = proc.stdout.strip()
    if status == "png" and clip_png.is_file():
        part = load_image_file(clip_png, max_bytes=max_bytes)
        return part, f"clipboard ({_format_byte_size(clip_png.stat().st_size)})"
    if status == "jpg" and clip_jpg.is_file():
        part = load_image_file(clip_jpg, max_bytes=max_bytes)
        return part, f"clipboard ({_format_byte_size(clip_jpg.stat().st_size)})"
    if status == "tiff" and clip_tiff.is_file() and shutil.which("sips"):
        try:
            conv = subprocess.run(
                ["sips", "-s", "format", "png", str(clip_tiff), "--out", str(clip_png)],
                capture_output=True,
                timeout=timeout,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if conv.returncode == 0 and clip_png.is_file():
            part = load_image_file(clip_png, max_bytes=max_bytes)
            return part, f"clipboard ({_format_byte_size(clip_png.stat().st_size)})"
    if status.startswith("file:"):
        return _load_clipboard_file_candidate(status[5:], max_bytes=max_bytes)
    return None


def _read_linux_clipboard_image(
    *, timeout: float = 3.0, max_bytes: int = DEFAULT_MAX_IMAGE_BYTES
) -> tuple[ContentPart, str] | None:
    commands: list[tuple[list[str], str]] = []
    if shutil.which("wl-paste"):
        commands.extend(
            [
                (["wl-paste", "--type", "image/png"], "image/png"),
                (["wl-paste", "--type", "image/jpeg"], "image/jpeg"),
                (["wl-paste", "--type", "image/webp"], "image/webp"),
            ]
        )
    if shutil.which("xclip"):
        commands.extend(
            [
                (["xclip", "-selection", "clipboard", "-t", "image/png", "-o"], "image/png"),
                (["xclip", "-selection", "clipboard", "-t", "image/jpeg", "-o"], "image/jpeg"),
                (["xclip", "-selection", "clipboard", "-t", "image/webp", "-o"], "image/webp"),
            ]
        )
    for cmd, mime in commands:
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0 and proc.stdout:
            if max_bytes > 0 and len(proc.stdout) > max_bytes:
                raise ValueError(
                    f"Clipboard image ({len(proc.stdout)} bytes) exceeds max_image_bytes ({max_bytes})."
                )
            sniffed = sniff_image_mime_type(proc.stdout) or mime
            b64 = base64.b64encode(proc.stdout).decode("ascii")
            part = build_image_part_from_base64(b64, sniffed, max_bytes=max_bytes)
            return part, f"clipboard ({_format_byte_size(len(proc.stdout))})"
    return None


def read_clipboard_image(
    *, max_bytes: int = DEFAULT_MAX_IMAGE_BYTES, timeout: float = 3.0
) -> tuple[ContentPart, str] | None:
    """Reads an image (or copied image file path) from the OS clipboard using stdlib tools.

    Returns ``(image_part, display_label)`` or ``None`` when no image is present.
    Raises ``ValueError`` if a clipboard image exceeds ``max_bytes`` or is invalid.
    """
    if sys.platform == "darwin":
        with tempfile.TemporaryDirectory(prefix="mh_clip_") as tmp:
            found = _read_darwin_clipboard_image(Path(tmp), timeout=timeout, max_bytes=max_bytes)
            if found is not None:
                return found
    elif sys.platform.startswith("linux"):
        found = _read_linux_clipboard_image(timeout=timeout, max_bytes=max_bytes)
        if found is not None:
            return found

    clip_text = read_clipboard_text(timeout=timeout)
    if clip_text:
        return _load_clipboard_file_candidate(clip_text, max_bytes=max_bytes)
    return None


def is_image_part(part: Any) -> bool:
    """True when ``part`` represents a multimodal image block."""
    return isinstance(part, dict) and part.get("type") in ("image_url", "image")


def has_image_parts(content: Any) -> bool:
    """True when ``content`` is a structured part list containing at least one image block."""
    return isinstance(content, list) and any(is_image_part(part) for part in content)


def _estimate_b64_bytes(b64_payload: str) -> int:
    clean = re.sub(r"\s+", "", b64_payload or "")
    if not clean:
        return 0
    padding = 2 if clean.endswith("==") else (1 if clean.endswith("=") else 0)
    return max(0, (len(clean) * 3) // 4 - padding)


def _inspect_image_part_metadata(part: dict[str, Any]) -> dict[str, Any]:
    """Extracts non-secret display/trace metadata from an image part without raising."""
    ptype = part.get("type")
    if ptype == "image":
        raw_mime = str(part.get("mimeType") or part.get("mime_type") or "image/*").strip()
        canon_mime = _MIME_ALIASES.get(raw_mime.lower(), raw_mime.lower()) or "image/*"
        size = _estimate_b64_bytes(str(part.get("data") or ""))
        return {"kind": "data", "mime_type": canon_mime, "size_bytes": size}

    raw_img = part.get("image_url")
    url = (
        raw_img.get("url")
        if isinstance(raw_img, dict)
        else (raw_img if isinstance(raw_img, str) else "")
    )
    url_str = str(url or "").strip()
    detail = raw_img.get("detail") if isinstance(raw_img, dict) else None
    meta: dict[str, Any] = {}
    if isinstance(detail, str) and detail.strip():
        meta["detail"] = detail.strip()

    split_res = _split_data_uri(url_str)
    if split_res is not None:
        parsed_mime, _, b64_body = split_res
        raw_mime = (parsed_mime or "image/*").strip().lower()
        canon_mime = _MIME_ALIASES.get(raw_mime, raw_mime) or "image/*"
        return {
            **meta,
            "kind": "data",
            "mime_type": canon_mime,
            "size_bytes": _estimate_b64_bytes(b64_body),
        }
    return {**meta, "kind": "url", "url": url_str}


def describe_image_part(part: dict[str, Any]) -> str:
    """Formats a concise human-readable placeholder for an image block (never raw base64)."""
    if not isinstance(part, dict):
        return "[image]"
    info = _inspect_image_part_metadata(part)
    if info.get("kind") == "data":
        mime = info.get("mime_type") or "image/*"
        size_bytes = int(info.get("size_bytes") or 0)
        return f"[image: {mime}, {_format_byte_size(size_bytes)}]"
    url = str(info.get("url") or "").strip()
    if url:
        if len(url) > 120:
            url = f"{url[:117]}..."
        return f"[image: {url}]"
    return "[image]"


def summarize_image_part(part: dict[str, Any]) -> dict[str, Any]:
    """Returns compact metadata for ``trace.json`` and tool telemetry without raw base64."""
    info = _inspect_image_part_metadata(part)
    summary: dict[str, Any] = {"type": "image_url"}
    if info.get("kind") == "data":
        summary["mime_type"] = info.get("mime_type") or "image/*"
        summary["size_bytes"] = int(info.get("size_bytes") or 0)
    elif info.get("url"):
        summary["url"] = info["url"]
    if "detail" in info:
        summary["detail"] = info["detail"]
    return summary


def redact_data_uris(text: str) -> str:
    """Replaces inline base64 image data URIs in plain text with concise placeholders."""
    if not text or "data:image/" not in text.lower():
        return text

    def _repl(match: re.Match[str]) -> str:
        raw_mime = (match.group(1) or "image/*").strip().lower()
        mime = _MIME_ALIASES.get(raw_mime, raw_mime)
        size = _estimate_b64_bytes(match.group(2) or "")
        return f"[image: {mime}, {_format_byte_size(size)}]"

    return _INLINE_DATA_URI_RE.sub(_repl, text)


def extract_text(content: Any) -> str:
    """Extracts plain text from ``str`` or multimodal content part lists."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str) and part:
                parts.append(part)
            elif isinstance(part, dict) and part.get("type", "text") == "text":
                text = part.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


def render_content_text(content: Any, *, include_images: bool = True) -> str:
    """Renders ``str`` or multimodal content parts into clean display/compaction text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return redact_data_uris(content)
    if isinstance(content, list):
        rendered: list[str] = []
        for part in content:
            if isinstance(part, str):
                if part:
                    rendered.append(redact_data_uris(part))
            elif isinstance(part, dict):
                if is_image_part(part):
                    if include_images:
                        rendered.append(describe_image_part(part))
                elif part.get("type", "text") == "text":
                    text = part.get("text")
                    if isinstance(text, str) and text:
                        rendered.append(redact_data_uris(text))
                else:
                    rendered.append(json.dumps(part, default=str))
        return "\n".join(rendered)
    return redact_data_uris(str(content))


def normalize_image_part(
    part: dict[str, Any],
    *,
    validate_images: bool = True,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> ContentPart:
    """Normalizes an ``image_url`` or MCP ``image`` block into canonical OpenAI ``image_url`` shape."""
    if not isinstance(part, dict):
        raise ValueError(f"Expected image part dict, got {type(part).__name__}.")
    ptype = part.get("type")
    if ptype == "image":
        raw_data = part.get("data")
        raw_mime = part.get("mimeType") or part.get("mime_type")
        detail = part.get("detail")
        if validate_images:
            return build_image_part_from_base64(
                str(raw_data or ""),
                str(raw_mime) if raw_mime is not None else None,
                detail=str(detail) if isinstance(detail, str) else None,
                max_bytes=max_image_bytes,
            )
        norm_mime = _MIME_ALIASES.get(
            str(raw_mime or "image/png").lower(), str(raw_mime or "image/png").lower()
        )
        clean_b64 = re.sub(r"\s+", "", str(raw_data or ""))
        image_obj: dict[str, Any] = {"url": f"data:{norm_mime};base64,{clean_b64}"}
        if isinstance(detail, str) and detail.strip():
            image_obj["detail"] = detail.strip()
        return {"type": "image_url", "image_url": image_obj}

    if ptype == "image_url":
        raw_img = part.get("image_url")
        if isinstance(raw_img, str):
            url_str = raw_img.strip()
            detail_val = part.get("detail")
            extra_img: dict[str, Any] = {}
        elif isinstance(raw_img, dict):
            url_str = str(raw_img.get("url") or "").strip()
            detail_val = raw_img.get("detail")
            extra_img = {
                k: copy.deepcopy(v)
                for k, v in raw_img.items()
                if k not in ("url", "detail") and v is not None
            }
        else:
            raise ValueError("Invalid 'image_url' part: expected dict with 'url' or string URL.")

        if not url_str:
            raise ValueError("Invalid 'image_url' part: 'url' cannot be empty.")

        if url_str.lower().startswith("data:"):
            if validate_images:
                _, norm_mime, clean_b64 = decode_base64_image(url_str, max_bytes=max_image_bytes)
                canonical_url = f"data:{norm_mime};base64,{clean_b64}"
            else:
                canonical_url = url_str
        else:
            parsed = urllib.parse.urlsplit(url_str)
            if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
                raise ValueError(
                    f"Unsupported image_url scheme or URL {url_str!r}; expected http(s):// or data: URI."
                )
            canonical_url = url_str

        image_payload: dict[str, Any] = {"url": canonical_url, **extra_img}
        if isinstance(detail_val, str) and detail_val.strip():
            image_payload["detail"] = detail_val.strip()
        normalized: ContentPart = {"type": "image_url", "image_url": image_payload}
        for key, value in part.items():
            if key not in ("type", "image_url", "detail") and value is not None:
                normalized[key] = copy.deepcopy(value)
        return normalized

    raise ValueError(f"Unsupported image part type: {ptype!r}")


def normalize_content_parts(
    content: Any,
    *,
    validate_images: bool = True,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> MessageContent:
    """Normalizes ``Message.content`` (plain ``str`` or structured multimodal part list)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    normalized: list[ContentPart] = []
    for item in content:
        if isinstance(item, str):
            normalized.append({"type": "text", "text": item})
            continue
        if not isinstance(item, dict):
            normalized.append({"type": "text", "text": str(item)})
            continue
        if is_image_part(item):
            normalized.append(
                normalize_image_part(
                    item,
                    validate_images=validate_images,
                    max_image_bytes=max_image_bytes,
                )
            )
        elif item.get("type", "text") == "text":
            copied = copy.deepcopy(item)
            copied.setdefault("type", "text")
            copied["text"] = "" if copied.get("text") is None else str(copied["text"])
            normalized.append(copied)
        else:
            normalized.append(copy.deepcopy(item))
    return normalized


def build_multimodal_content(
    text: MessageContent | None,
    images: Sequence[ContentPart],
) -> MessageContent:
    """Combines text (or existing content parts) with image parts cleanly."""
    clean_images = [normalize_image_part(img, validate_images=True) for img in (images or ())]
    if not clean_images:
        if isinstance(text, list):
            return normalize_content_parts(text)
        return text or ""

    parts: list[ContentPart] = []
    if isinstance(text, list):
        normalized = normalize_content_parts(text)
        if isinstance(normalized, list):
            parts.extend(normalized)
    elif isinstance(text, str) and text:
        parts.append({"type": "text", "text": text})
    parts.extend(clean_images)
    return parts


def sanitize_message_for_trace(msg_dict: dict[str, Any]) -> dict[str, Any]:
    """Returns a copy of a serialized message dict with raw base64 image blobs replaced by metadata."""
    sanitized = copy.deepcopy(msg_dict)
    raw_content = sanitized.get("content")
    if isinstance(raw_content, str):
        sanitized["content"] = redact_data_uris(raw_content)
        return sanitized
    if not isinstance(raw_content, list):
        return sanitized

    new_parts: list[Any] = []
    for part in raw_content:
        if isinstance(part, dict) and is_image_part(part):
            info = _inspect_image_part_metadata(part)
            if info.get("kind") == "data":
                new_parts.append({"type": "text", "text": describe_image_part(part)})
            else:
                new_parts.append(part)
        elif (
            isinstance(part, dict)
            and part.get("type", "text") == "text"
            and isinstance(part.get("text"), str)
        ):
            updated = dict(part)
            updated["text"] = redact_data_uris(part["text"])
            new_parts.append(updated)
        else:
            new_parts.append(part)
    sanitized["content"] = new_parts
    return sanitized


class ToolOutput(str):
    """A tool output string carrying optional validated multimodal image parts.

    Subclasses ``str`` so callers expecting ``tuple[int, str]`` (including hooks,
    ``code_mode`` bridges, and existing tests) operate on plain text while
    ``ToolRegistry.dispatch`` forwards ``.images`` into ``ToolResult``.
    """

    images: tuple[ContentPart, ...]

    def __new__(
        cls,
        text: str = "",
        *,
        images: Sequence[ContentPart] = (),
    ) -> ToolOutput:
        instance = super().__new__(cls, text)
        instance.images = tuple(copy.deepcopy(img) for img in images)
        return instance


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    extra_content: dict[str, Any] | None = None


@dataclass(frozen=True)
class StreamEvent:
    """One incremental event emitted while streaming a model generation step."""

    kind: str  # "text" | "reasoning" | "tool_call" | "usage" | "done"
    text: str = ""
    tool_index: int | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    arguments_delta: str = ""
    usage: dict[str, Any] | None = None


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: MessageContent
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] | None = None
    raw_log_path: str | None = None
    extra_fields: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        if isinstance(self.content, list):
            serialized_content: Any = copy.deepcopy(self.content) if self.content else ""
        else:
            serialized_content = self.content or ""
        data: dict[str, Any] = {"role": self.role, "content": serialized_content}
        if self.tool_call_id:
            data["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            calls_list: list[dict[str, Any]] = []
            for tc in self.tool_calls:
                call_data: dict[str, Any] = {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": (
                            json.dumps(tc.arguments)
                            if isinstance(tc.arguments, dict)
                            else str(tc.arguments or "{}")
                        ),
                    },
                }
                if tc.extra_content:
                    call_data["extra_content"] = tc.extra_content
                calls_list.append(call_data)
            data["tool_calls"] = calls_list
        if self.extra_fields:
            for key, value in self.extra_fields.items():
                if key not in data and value is not None:
                    data[key] = value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        role = data.get("role", "user")
        raw_content = data.get("content", "")
        if raw_content is None:
            content: MessageContent = ""
        elif isinstance(raw_content, list):
            content = normalize_content_parts(raw_content, validate_images=True)
        else:
            content = str(raw_content)
        tool_call_id = data.get("tool_call_id")
        raw_log_path = data.get("raw_log_path")
        tool_calls: list[ToolCall] | None = None
        raw_calls = data.get("tool_calls")
        if raw_calls and isinstance(raw_calls, list):
            tool_calls = []
            for tc in raw_calls:
                if isinstance(tc, dict):
                    cid = tc.get("id", "")
                    fn = tc.get("function") or {}
                    name = fn.get("name") or tc.get("name", "")
                    raw_args = fn.get("arguments") or tc.get("arguments") or {}
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args)
                        except Exception:
                            args = {"raw": raw_args}
                    elif isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        args = {}
                    tool_calls.append(
                        ToolCall(
                            id=cid,
                            name=name,
                            arguments=args,
                            extra_content=tc.get("extra_content"),
                        )
                    )
        raw_extra = data.get("extra_fields")
        extra_fields: dict[str, Any] = dict(raw_extra) if isinstance(raw_extra, dict) else {}
        for key in ASSISTANT_EXTRA_KEYS:
            if key in data and data[key] is not None:
                extra_fields[key] = data[key]
        return cls(
            role=role,
            content=content,
            tool_call_id=tool_call_id,
            tool_calls=tool_calls,
            raw_log_path=raw_log_path,
            extra_fields=extra_fields or None,
        )


@dataclass
class ToolResult:
    call_id: str
    output: str
    exit_code: int = 0
    was_truncated: bool = False
    raw_log_path: str | None = None
    images: list[ContentPart] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "call_id": self.call_id,
            "output": redact_data_uris(self.output),
            "exit_code": self.exit_code,
            "was_truncated": self.was_truncated,
            "raw_log_path": self.raw_log_path,
        }
        if self.images:
            data["images"] = [summarize_image_part(img) for img in self.images]
        return data


@dataclass
class Task:
    id: str
    instruction: str
    system_prompt: str | None = None
    initial_files: dict[str, str] = field(default_factory=dict)
    images: list[ContentPart] = field(default_factory=list)
    max_steps: int = 15
    timeout_seconds: float = 60.0
    docker_image: str | None = None
    init_workdir: str | None = None
    require_finish_tool: bool = False
    docker_network: str | None = None
    allow_network_tools: bool = True
    bash_timeout: float | None = None
    max_cost_usd: float | None = None
    max_context_tokens: int | None = None
    trigger_ratio: float | None = None


@dataclass
class StepTrace:
    step_index: int
    prompt_messages: list[dict[str, Any]]
    model_response: dict[str, Any]
    tool_results: list[dict[str, Any]]
    compaction_applied: bool = False
    duration_s: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None
    stop_detail: str | None = None
    timestamp: str = field(default_factory=utc_timestamp)


@dataclass
class EvalResult:
    passed: bool
    score: float
    feedback: str
    raw_output: str | None = None


@dataclass
class RunResult:
    task_id: str
    passed: bool
    score: float
    total_steps: int
    duration_s: float
    finish_reason: str  # "completed" | "max_steps_exceeded" | "timeout" | "cost_limit" | "error" | "environment_error" | "interrupted" | "rate_limited" | "doom_loop" | "hook_blocked" | "runaway_generation"
    trace_path: str
    workspace_path: str
    eval_result: EvalResult | None = None
    patch_path: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cache_hit_rate_pct: float = 0.0
    rate_limit_wait_s: float = 0.0
    total_cost_usd: float | None = None
    subagent_steps: int = 0
    subagent_prompt_tokens: int = 0
    subagent_completion_tokens: int = 0
    subagent_cached_tokens: int = 0
    parent_cost_usd: float | None = None
    subagent_cost_usd: float | None = None
