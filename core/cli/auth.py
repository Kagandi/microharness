"""CLI subcommands for managing global per-provider credentials (`microharness auth`)."""

from __future__ import annotations

import argparse
import getpass
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from core.auth_store import get_auth_store_path
from core.cli.context import load_cli_model_plugins
from core.config import ConfigLayers, resolve_project_tool_trust
from core.harness import get_default_global_dir
from core.protocols import AuthFlowProvider
from core.providers import (
    format_provider_auth_line,
    inspect_provider_auth_statuses,
    load_provider_registry,
    login_provider_credential,
    login_provider_with_flow,
    logout_provider_credential,
    resolve_auth_flow,
    resolve_auth_provider,
)


def _build_auth_arg_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--global-dir",
        default=argparse.SUPPRESS,
        help="Global configuration and credentials directory (default: ~/.microharness)",
    )
    common.add_argument(
        "-d",
        "--dir",
        default=argparse.SUPPRESS,
        help="Target project directory for project providers.json (default: '.')",
    )

    parser = argparse.ArgumentParser(
        prog="microharness auth",
        description="Manage global per-provider API credentials in ~/.microharness/auth.json.",
        parents=[common],
    )
    subparsers = parser.add_subparsers(dest="auth_command", metavar="command")

    login_parser = subparsers.add_parser(
        "login",
        parents=[common],
        help="Store or update an API key for a provider in auth.json",
    )
    login_parser.add_argument(
        "provider",
        nargs="?",
        default=None,
        help="Provider name or alias (e.g. openrouter, vercel, vercel-token-pass, google-ai-studio, openai, anthropic)",
    )

    subparsers.add_parser(
        "list",
        parents=[common],
        help="List providers and credential status/source without revealing secrets",
    )

    logout_parser = subparsers.add_parser(
        "logout",
        parents=[common],
        help="Remove stored credentials for a provider from auth.json",
    )
    logout_parser.add_argument(
        "provider",
        help="Provider name or alias to remove from auth.json",
    )
    return parser


def _auth_login(
    provider_arg: str | None,
    global_dir: Path,
    registry: dict[str, dict[str, Any]],
    config: dict[str, Any],
    *,
    auth_flows: tuple[AuthFlowProvider, ...] | list[AuthFlowProvider] | None = None,
) -> int:
    statuses = inspect_provider_auth_statuses(registry, config, global_dir, auth_flows=auth_flows)
    if not provider_arg:
        print("Available providers:")
        for index, entry in enumerate(statuses, start=1):
            print(format_provider_auth_line(entry, index=index))
        try:
            chosen = input("Select provider (name or number): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.", file=sys.stderr)
            return 1
        if not chosen:
            print("❌ Aborted: no provider selected.", file=sys.stderr)
            return 1
        provider_arg = chosen

    ok, canonical, error = resolve_auth_provider(
        provider_arg,
        registry,
        config,
        global_dir,
        statuses=statuses,
        auth_flows=auth_flows,
    )
    if not ok:
        print(f"❌ {error}", file=sys.stderr)
        return 1

    flow = resolve_auth_flow(canonical, auth_flows)
    if flow is not None:
        saved, _, message = login_provider_with_flow(
            canonical,
            flow,
            registry=registry,
            config=config,
            global_dir=global_dir,
            prompt_fn=input,
            secret_fn=getpass.getpass,
        )
        if not saved:
            print(f"❌ {message}", file=sys.stderr)
            return 1
        print(f"✅ {message}")
        return 0

    try:
        api_key = getpass.getpass(f"API key for {canonical}: ")
    except (EOFError, KeyboardInterrupt):
        print("\nAborted.", file=sys.stderr)
        return 1

    saved, _, message = login_provider_credential(
        canonical,
        api_key,
        registry=registry,
        config=config,
        global_dir=global_dir,
    )
    if not saved:
        print(f"❌ {message}", file=sys.stderr)
        return 1
    print(f"✅ {message}")
    return 0


def _auth_list(
    global_dir: Path,
    registry: dict[str, dict[str, Any]],
    config: dict[str, Any],
    *,
    auth_flows: tuple[AuthFlowProvider, ...] | list[AuthFlowProvider] | None = None,
) -> int:
    auth_path = get_auth_store_path(global_dir)
    exists_label = "exists" if auth_path and auth_path.is_file() else "not created yet"
    print(f"Credential store: {auth_path} ({exists_label})")
    for entry in inspect_provider_auth_statuses(
        registry, config, global_dir, auth_flows=auth_flows
    ):
        print(format_provider_auth_line(entry))
    return 0


def _auth_logout(
    provider_arg: str,
    global_dir: Path,
    registry: dict[str, dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> int:
    ok, removed, _, message = logout_provider_credential(
        provider_arg,
        registry=registry,
        config=config,
        global_dir=global_dir,
    )
    if not ok:
        print(f"❌ {message}", file=sys.stderr)
        return 1
    prefix = "✅" if removed else "ℹ️ "
    print(f"{prefix} {message}")
    return 0


def run_auth_cli(argv: Sequence[str]) -> int:
    """Executes the ``microharness auth`` subcommand CLI and returns an exit code."""
    parser = _build_auth_arg_parser()
    args = parser.parse_args(list(argv))
    if not args.auth_command:
        parser.print_help()
        return 0

    raw_global = getattr(args, "global_dir", None)
    raw_dir = getattr(args, "dir", ".")
    global_dir = Path(raw_global).resolve() if raw_global else get_default_global_dir()
    target_dir = Path(raw_dir).resolve()

    layers = ConfigLayers.load(global_dir, target_dir)
    config = layers.merged
    trust_project_tools, _ = resolve_project_tool_trust(
        getattr(args, "trust_project_tools", None), layers
    )
    model_contrib = load_cli_model_plugins(
        layers,
        global_dir=global_dir,
        target_dir=target_dir,
        trust_project_tools=trust_project_tools,
    )
    registry = load_provider_registry(
        global_dir=global_dir,
        project_dir=target_dir,
        inline_providers=config.get("providers"),
        plugin_providers=model_contrib.provider_profiles,
    )
    auth_flows = tuple(model_contrib.auth_flows)

    if args.auth_command == "login":
        return _auth_login(args.provider, global_dir, registry, config, auth_flows=auth_flows)
    if args.auth_command == "list":
        return _auth_list(global_dir, registry, config, auth_flows=auth_flows)
    if args.auth_command == "logout":
        return _auth_logout(args.provider, global_dir, registry, config)
    parser.print_help()
    return 1
