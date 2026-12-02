"""First-party zero-dependency background shell process management plugin."""

from __future__ import annotations

from plugins.background_shell.config import (
    BG_TOOL_NAMES,
    BackgroundShellConfig,
    get_bg_default,
    load_bg_defaults,
)
from plugins.background_shell.manager import (
    BG_CODE_MODE_HELPER,
    BackgroundProcessHandle,
    BackgroundShellToolProvider,
    BgKillTool,
    BgStartTool,
    BgStatusTool,
    BgWriteTool,
    create_background_shell_provider,
)

__all__ = [
    "BG_CODE_MODE_HELPER",
    "BG_TOOL_NAMES",
    "BackgroundProcessHandle",
    "BackgroundShellConfig",
    "BackgroundShellToolProvider",
    "BgKillTool",
    "BgStartTool",
    "BgStatusTool",
    "BgWriteTool",
    "create_background_shell_provider",
    "get_bg_default",
    "load_bg_defaults",
]
