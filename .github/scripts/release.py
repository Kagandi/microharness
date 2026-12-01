"""Release preparation and changelog utilities for microharness."""

from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import sys
from pathlib import Path

import tomllib

_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_PYPROJECT_VERSION_RE = re.compile(r'^(version\s*=\s*")([^"]+)(")', re.MULTILINE)
_DUNDER_VERSION_RE = re.compile(r'^(__version__\s*=\s*")([^"]+)(")', re.MULTILINE)
_DOCS_INDEX_HEADING_RE = re.compile(
    r"^(# microharness \(`v)([^`]+)(`)(?:\s*·\s*([^)]+))?(\))",
    re.MULTILINE,
)
_DOCS_STATUS_BADGE_RE = re.compile(
    r"(\[!\[Status:\s*)([^\]]+)(\]\(https://img\.shields\.io/badge/status-)([^)]+)(\.svg\)\])"
)
_UNRELEASED_HEADING_RE = re.compile(r"^## \[Unreleased\][ \t]*$", re.MULTILINE)
_SECTION_HEADING_RE = re.compile(r"^## \[([^\]]+)\]", re.MULTILINE)

_DEV_STATUS_STAGES: dict[str, tuple[str, str]] = {
    "Development Status :: 2 - Pre-Alpha": ("Pre-Alpha", "red"),
    "Development Status :: 3 - Alpha": ("Alpha", "red"),
    "Development Status :: 4 - Beta": ("Beta", "orange"),
    "Development Status :: 5 - Production/Stable": ("Stable", "brightgreen"),
    "Development Status :: 6 - Mature": ("Mature", "green"),
}


class ReleaseError(RuntimeError):
    """Raised when release metadata or changelog validation fails."""


def parse_semver(version: str) -> tuple[int, int, int]:
    """Parse a strict X.Y.Z semantic version string."""
    match = _SEMVER_RE.fullmatch(version.strip())
    if match is None:
        raise ReleaseError(f"Invalid semantic version {version!r}; expected X.Y.Z.")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def compute_next_version(current: str, target: str) -> str:
    """Compute the next semantic version from a bump kind or explicit X.Y.Z target."""
    major, minor, patch = parse_semver(current)
    normalized = target.strip()
    if normalized == "patch":
        return f"{major}.{minor}.{patch + 1}"
    if normalized == "minor":
        return f"{major}.{minor + 1}.0"
    if normalized == "major":
        return f"{major + 1}.0.0"

    candidate = parse_semver(normalized)
    if candidate <= (major, minor, patch):
        raise ReleaseError(
            f"Target version {normalized!r} must be greater than current version {current!r}."
        )
    return normalized


def read_package_version(repo_root: Path) -> str:
    """Read [project].version from pyproject.toml."""
    pyproject_path = repo_root / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    version = data.get("project", {}).get("version")
    if not isinstance(version, str):
        raise ReleaseError("Missing [project].version in pyproject.toml.")
    parse_semver(version)
    return version


def read_development_status(repo_root: Path) -> tuple[str, str] | None:
    """Read PyPI Development Status label and badge color from pyproject.toml classifiers."""
    pyproject_path = repo_root / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    classifiers = data.get("project", {}).get("classifiers", [])
    if not isinstance(classifiers, list):
        return None
    for classifier in classifiers:
        if isinstance(classifier, str) and classifier in _DEV_STATUS_STAGES:
            return _DEV_STATUS_STAGES[classifier]
    return None


def update_docs_index(
    text: str,
    version: str,
    stage: tuple[str, str] | None = None,
) -> str:
    """Update the version (and optional release stage heading/badge) in docs/index.md."""
    matches = list(_DOCS_INDEX_HEADING_RE.finditer(text))
    if len(matches) != 1:
        raise ReleaseError(
            f"Expected exactly 1 docs/index.md heading version match, found {len(matches)}."
        )
    match = matches[0]
    existing_stage = match.group(4)
    stage_suffix = ""
    if stage is not None and existing_stage is not None:
        stage_suffix = f" · {stage[0]}"
    elif existing_stage is not None:
        stage_suffix = f" · {existing_stage}"

    updated_heading = f"{match.group(1)}{version}{match.group(3)}{stage_suffix}{match.group(5)}"
    updated = f"{text[: match.start()]}{updated_heading}{text[match.end() :]}"

    if stage is not None:
        badge_matches = list(_DOCS_STATUS_BADGE_RE.finditer(updated))
        if len(badge_matches) > 1:
            raise ReleaseError(
                f"Expected at most 1 docs/index.md status badge match, found {len(badge_matches)}."
            )
        if len(badge_matches) == 1:
            b = badge_matches[0]
            label, color = stage
            escaped_label = label.replace("-", "--")
            updated = (
                f"{updated[: b.start()]}"
                f"{b.group(1)}{label}{b.group(3)}{escaped_label}-{color}{b.group(5)}"
                f"{updated[b.end() :]}"
            )
    return updated


def _replace_unique(
    text: str,
    pattern: re.Pattern[str],
    new_version: str,
    description: str,
) -> str:
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise ReleaseError(f"Expected exactly 1 {description} match, found {len(matches)}.")
    match = matches[0]
    return f"{text[: match.start(2)]}{new_version}{text[match.end(2) :]}"


def extract_unreleased_notes(text: str) -> str:
    """Return the body of the ## [Unreleased] section, or empty string if absent."""
    match = _UNRELEASED_HEADING_RE.search(text)
    if match is None:
        return ""
    after_heading = text[match.end() :]
    next_heading = _SECTION_HEADING_RE.search(after_heading)
    body = after_heading[: next_heading.start()] if next_heading else after_heading
    return body.strip()


def promote_changelog(
    text: str,
    version: str,
    release_date: str,
    fallback_notes: str = "",
    allow_empty_unreleased: bool = False,
) -> str:
    """Promote ## [Unreleased] in a Keep a Changelog file into ## [version] - date."""
    parse_semver(version)
    existing_headings = {m.group(1) for m in _SECTION_HEADING_RE.finditer(text)}
    if version in existing_headings:
        raise ReleaseError(f"Changelog already contains version [{version}].")

    unreleased_match = _UNRELEASED_HEADING_RE.search(text)
    if unreleased_match is not None:
        prefix = text[: unreleased_match.start()]
        after_heading = text[unreleased_match.end() :]
        next_heading = _SECTION_HEADING_RE.search(after_heading)
        raw_body = after_heading[: next_heading.start()] if next_heading else after_heading
        suffix = after_heading[next_heading.start() :] if next_heading else ""
        body = raw_body.strip()
    else:
        first_heading = _SECTION_HEADING_RE.search(text)
        prefix = text[: first_heading.start()] if first_heading else f"{text.rstrip()}\n\n"
        suffix = text[first_heading.start() :] if first_heading else ""
        body = ""

    if not body:
        if fallback_notes.strip():
            body = fallback_notes.strip()
        elif allow_empty_unreleased:
            body = f"### Changed\n- Release `v{version}`."
        else:
            raise ReleaseError(
                "No release notes found under '## [Unreleased]'. "
                "Add entries or pass --allow-empty-unreleased."
            )

    promoted_block = f"## [Unreleased]\n\n## [{version}] - {release_date}\n\n{body}\n"
    if suffix:
        return f"{prefix}{promoted_block}\n{suffix.lstrip()}"
    return f"{prefix}{promoted_block}"


def extract_release_notes(text: str, version: str) -> str:
    """Extract the changelog section body for a given released version."""
    parse_semver(version)
    heading_re = re.compile(rf"^## \[{re.escape(version)}\][^\n]*$", re.MULTILINE)
    match = heading_re.search(text)
    if match is None:
        raise ReleaseError(f"Version [{version}] not found in changelog.")
    after_heading = text[match.end() :]
    next_heading = _SECTION_HEADING_RE.search(after_heading)
    body = after_heading[: next_heading.start()] if next_heading else after_heading
    stripped = body.strip()
    if not stripped:
        raise ReleaseError(f"Release section [{version}] in changelog is empty.")
    return stripped


def prepare_release(
    repo_root: Path,
    target: str,
    release_date: str | None = None,
    fallback_notes: str = "",
    allow_empty_unreleased: bool = False,
    dry_run: bool = False,
    run_uv_lock: bool = False,
) -> str:
    """Bump package versions and promote changelogs atomically for a release."""
    current_version = read_package_version(repo_root)
    next_version = compute_next_version(current_version, target)
    stage = read_development_status(repo_root)
    effective_date = release_date or dt.datetime.now(dt.timezone.utc).date().isoformat()

    pyproject_path = repo_root / "pyproject.toml"
    pkg_init_path = repo_root / "microharness" / "__init__.py"
    core_init_path = repo_root / "core" / "__init__.py"
    docs_index_path = repo_root / "docs" / "index.md"
    changelog_path = repo_root / "CHANGELOG.md"
    docs_changelog_path = repo_root / "docs" / "changelog.md"

    changelog_text = changelog_path.read_text(encoding="utf-8")
    docs_changelog_text = docs_changelog_path.read_text(encoding="utf-8")
    primary_unreleased = extract_unreleased_notes(changelog_text)
    docs_fallback = primary_unreleased or fallback_notes

    updates: dict[Path, str] = {
        pyproject_path: _replace_unique(
            pyproject_path.read_text(encoding="utf-8"),
            _PYPROJECT_VERSION_RE,
            next_version,
            "pyproject.toml version",
        ),
        pkg_init_path: _replace_unique(
            pkg_init_path.read_text(encoding="utf-8"),
            _DUNDER_VERSION_RE,
            next_version,
            "microharness/__init__.py __version__",
        ),
        core_init_path: _replace_unique(
            core_init_path.read_text(encoding="utf-8"),
            _DUNDER_VERSION_RE,
            next_version,
            "core/__init__.py __version__",
        ),
        docs_index_path: update_docs_index(
            docs_index_path.read_text(encoding="utf-8"),
            next_version,
            stage=stage,
        ),
        changelog_path: promote_changelog(
            changelog_text,
            next_version,
            effective_date,
            fallback_notes=fallback_notes,
            allow_empty_unreleased=allow_empty_unreleased,
        ),
        docs_changelog_path: promote_changelog(
            docs_changelog_text,
            next_version,
            effective_date,
            fallback_notes=docs_fallback,
            allow_empty_unreleased=allow_empty_unreleased,
        ),
    }

    if not dry_run:
        for path, content in updates.items():
            path.write_text(content, encoding="utf-8")
        if run_uv_lock:
            subprocess.run(["uv", "lock"], cwd=repo_root, check=True)

    return next_version


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="microharness release helper")
    subparsers = parser.add_subparsers(dest="command", required=True)

    next_cmd = subparsers.add_parser("next-version", help="Compute next SemVer version")
    next_cmd.add_argument("--target", required=True, help="patch, minor, major, or X.Y.Z")
    next_cmd.add_argument("--repo-root", type=Path, default=Path("."))

    prep_cmd = subparsers.add_parser("prepare", help="Prepare release version and changelog")
    prep_cmd.add_argument("--target", required=True, help="patch, minor, major, or X.Y.Z")
    prep_cmd.add_argument(
        "--date", default=None, help="Release date YYYY-MM-DD (UTC today default)"
    )
    prep_cmd.add_argument(
        "--fallback-notes", default="", help="Fallback notes if Unreleased is empty"
    )
    prep_cmd.add_argument("--allow-empty-unreleased", action="store_true")
    prep_cmd.add_argument(
        "--uv-lock", action="store_true", help="Run `uv lock` after updating files"
    )
    prep_cmd.add_argument("--dry-run", action="store_true")
    prep_cmd.add_argument("--repo-root", type=Path, default=Path("."))

    notes_cmd = subparsers.add_parser("extract-notes", help="Extract changelog notes for a version")
    notes_cmd.add_argument(
        "--version", default=None, help="Version X.Y.Z (defaults to pyproject.toml)"
    )
    notes_cmd.add_argument("--changelog", type=Path, default=None)
    notes_cmd.add_argument("--output", type=Path, default=None)
    notes_cmd.add_argument("--repo-root", type=Path, default=Path("."))

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    try:
        if args.command == "next-version":
            current = read_package_version(repo_root)
            print(compute_next_version(current, args.target))
            return 0

        if args.command == "prepare":
            next_version = prepare_release(
                repo_root=repo_root,
                target=args.target,
                release_date=args.date,
                fallback_notes=args.fallback_notes,
                allow_empty_unreleased=args.allow_empty_unreleased,
                dry_run=args.dry_run,
                run_uv_lock=args.uv_lock,
            )
            print(next_version)
            return 0

        if args.command == "extract-notes":
            version = args.version or read_package_version(repo_root)
            changelog_path = args.changelog or (repo_root / "CHANGELOG.md")
            notes = extract_release_notes(
                changelog_path.read_text(encoding="utf-8"),
                version,
            )
            if args.output is not None:
                args.output.write_text(f"{notes}\n", encoding="utf-8")
            else:
                print(notes)
            return 0
    except ReleaseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
