"""CLI subcommands for managing plugin bundles (`microharness plugin`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from core.config import ConfigLayers, resolve_project_tool_trust
from core.harness import get_default_global_dir
from core.plugins import (
    format_plugin_listing,
    install_plugin,
    list_plugin_statuses,
    remove_plugin,
    set_plugin_enabled,
    update_plugins,
)


def _build_plugin_arg_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--global-dir",
        default=argparse.SUPPRESS,
        help="Global configuration and plugins directory (default: ~/.microharness)",
    )
    common.add_argument(
        "-d",
        "--dir",
        default=argparse.SUPPRESS,
        help="Target project directory (default: '.')",
    )

    parser = argparse.ArgumentParser(
        prog="microharness plugin",
        description="Install, list, enable, disable, update, or remove plugins.",
        parents=[common],
    )
    subparsers = parser.add_subparsers(dest="plugin_command", metavar="command")

    list_parser = subparsers.add_parser(
        "list",
        aliases=["ls"],
        parents=[common],
        help="List discovered plugins and their status",
    )
    list_parser.add_argument(
        "--trust-project-tools",
        action="store_true",
        default=None,
        help="Treat project plugins as trusted when reporting status",
    )
    list_parser.add_argument(
        "--json",
        action="store_true",
        help="Output plugin status list as JSON",
    )

    install_parser = subparsers.add_parser(
        "install",
        parents=[common],
        help="Install a plugin from a git URL or local directory",
    )
    install_parser.add_argument("source", help="Git URL or local plugin directory path")
    install_parser.add_argument("--name", default=None, help="Override installed plugin ID")
    install_parser.add_argument("--ref", default=None, help="Git branch or tag to install")
    install_parser.add_argument(
        "--project",
        action="store_true",
        help="Install into <workspace>/.microharness/plugins instead of ~/.microharness/plugins",
    )
    install_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing plugin with the same name",
    )

    enable_parser = subparsers.add_parser(
        "enable",
        parents=[common],
        help="Enable a discovered plugin",
    )
    enable_parser.add_argument("name", help="Plugin ID to enable")
    enable_parser.add_argument(
        "--project",
        action="store_true",
        help="Persist state in <workspace>/.microharness/plugins.json",
    )

    disable_parser = subparsers.add_parser(
        "disable",
        parents=[common],
        help="Disable a discovered plugin",
    )
    disable_parser.add_argument("name", help="Plugin ID to disable")
    disable_parser.add_argument(
        "--project",
        action="store_true",
        help="Persist state in <workspace>/.microharness/plugins.json",
    )

    update_parser = subparsers.add_parser(
        "update",
        parents=[common],
        help="Update installed plugin(s) from their recorded source",
    )
    update_parser.add_argument("name", nargs="?", default=None, help="Plugin ID to update")
    update_parser.add_argument("--all", action="store_true", help="Update all installed plugins")
    update_parser.add_argument(
        "--project",
        action="store_true",
        help="Update project-scoped plugins instead of global plugins",
    )

    remove_parser = subparsers.add_parser(
        "remove",
        aliases=["uninstall"],
        parents=[common],
        help="Remove an installed plugin",
    )
    remove_parser.add_argument("name", help="Plugin ID to remove")
    remove_parser.add_argument(
        "--project",
        action="store_true",
        help="Remove from <workspace>/.microharness/plugins instead of global plugins",
    )
    return parser


def run_plugin_cli(argv: Sequence[str]) -> int:
    """Executes the ``microharness plugin`` subcommand CLI and returns an exit code."""
    parser = _build_plugin_arg_parser()
    args = parser.parse_args(list(argv))
    cmd = getattr(args, "plugin_command", None)
    if not cmd:
        parser.print_help()
        return 1

    global_dir = (
        Path(args.global_dir).resolve()
        if getattr(args, "global_dir", None)
        else get_default_global_dir()
    )
    workspace = Path(getattr(args, "dir", ".")).resolve()
    layers = ConfigLayers.load(global_dir, workspace)
    trust_project, _ = resolve_project_tool_trust(
        getattr(args, "trust_project_tools", None), layers
    )
    enable_ep = bool(layers.merged.get("enable_entrypoint_plugins", False))

    if cmd in ("list", "ls"):
        statuses = list_plugin_statuses(
            workspace=workspace,
            global_dir=global_dir,
            layers=layers,
            trust_project_tools=trust_project,
            enable_entrypoint_plugins=enable_ep,
        )
        if getattr(args, "json", False):
            payload = [
                {
                    "id": s.id,
                    "name": s.name,
                    "version": s.version,
                    "description": s.description,
                    "scope": s.scope,
                    "path": str(s.path),
                    "enabled": s.enabled,
                    "trusted": s.trusted,
                    "source": s.source,
                }
                for s in statuses
            ]
            print(json.dumps(payload, indent=2))
        else:
            print(format_plugin_listing(statuses))
        return 0

    try:
        if cmd == "install":
            res = install_plugin(
                args.source,
                global_dir=global_dir,
                workspace=workspace,
                project=args.project,
                name=args.name,
                ref=args.ref,
                force=args.force,
            )
            print(f"✅ Installed plugin '{res.id}' [{res.scope}] at {res.path}")
            return 0

        if cmd in ("enable", "disable"):
            enabled = cmd == "enable"
            st = set_plugin_enabled(
                args.name,
                enabled,
                global_dir=global_dir,
                workspace=workspace,
                project=args.project,
                enable_entrypoint_plugins=enable_ep,
            )
            verb = "Enabled" if enabled else "Disabled"
            print(f"✅ {verb} plugin '{st.id}' ({'project' if args.project else 'global'}).")
            return 0

        if cmd == "update":
            results = update_plugins(
                args.name,
                all_plugins=args.all,
                global_dir=global_dir,
                workspace=workspace,
                project=args.project,
            )
            for res in results:
                print(f"✅ Updated plugin '{res.id}' [{res.scope}] at {res.path}")
            return 0

        if cmd in ("remove", "uninstall"):
            removed = remove_plugin(
                args.name,
                global_dir=global_dir,
                workspace=workspace,
                project=args.project,
            )
            print(f"✅ Removed plugin '{args.name}' from {removed}")
            return 0
    except Exception as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 1
