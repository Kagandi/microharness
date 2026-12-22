# AGENTS.md

Instructions and project conventions for AI agents operating on `microharness`.

## Guiding Principles
- **Zero Runtime Dependencies**: The core harness must only rely on Python's standard library. Do not add runtime dependencies to `pyproject.toml`.
- **Pluggability**: Components must implement minimal protocols (`Model`, `Tool`, `Evaluator`). Never introduce provider-specific subclasses or hardcoded branching.
- **Declarative Defaults (No Hardcoded Constants)**: Never duplicate or hardcode operational magic numbers (token budgets, timeouts, retry counts, guard thresholds) inline across modules. Define defaults declaratively in JSON (`core/defaults.json`, `core/providers.json`) and load them via `core/defaults.py` / `core/config.py`. Keep `core/config.py` focused strictly on configuration loading, precedence, and normalization.
- **Anti-Bloat / Evidence-Gated Core**: Keep `core/` small and genuinely generic. Do not add heuristic, parser, or guardrail logic to `core/` unless a benchmark ablation proves it measurably improves pass rate or cost—prefer deleting or simplifying over patching edge-case symptoms. Reserve `plugins/` for capabilities/abilities (tools, MCP, worktrees, background shells), not policy guardrails.
- **Testing Standard**: Every feature must include rigorous unit tests in `tests/`. Never write tautological "pass-through" assertions (`assertIn(result, [A, B, C])`). Always use strict equality and test negative failure cases.
- **Changelog & Versioning (Multi-PR Releases)**: Regular feature/fix PRs must **not** bump the package version—only document user-facing or functional changes under `## [Unreleased]` in `CHANGELOG.md` and `docs/changelog.md`. Version bumping (`pyproject.toml`, `microharness/__init__.py`, `core/__init__.py`, `docs/index.md`, `uv.lock`, and promoting `## [Unreleased]` in `CHANGELOG.md` / `docs/changelog.md`) happens when preparing a release via `.github/scripts/release.py` or `.github/workflows/release.yml`.
- **Documentation Sync**: Any PR that adds or modifies user-facing features, plugins, tools, CLI flags, config keys/defaults, presets, or repository layout must update the relevant documentation (`README.md` and `docs/*.md`, plus `mkdocs.yml` if adding a page)—never leave updates limited to `CHANGELOG.md` and `docs/changelog.md`.
- **Benchmark & Chart Sync**: Whenever new benchmark evaluations are run for publication or benchmark/experiment formatting changes, regenerate the published Markdown tables (`uv run microharness experiments export ... --write docs/benchmarks.md`), regenerate the progression SVG (`--write-svg docs/assets/deepswe_progression.svg`), and update the accompanying summary/economics notes in `docs/benchmarks.md`—never leave published tables or charts stale after a benchmark sweep.
- **Verification**: Run `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .` (or `uv run pre-commit run --all-files`), and `uv run ty check` before concluding any changes; when editing `docs/` or `mkdocs.yml`, also run `uv run --group docs mkdocs build --strict`.

## CI & Quality Automation

- **PR and Push CI (`.github/workflows/ci.yml`)**:
  - Automatically runs on pull requests targeting `main` and pushes to `main`.
  - Jobs:
    - `lint`: Validates style, formatting, and static types with `ruff check .`, `ruff format --check .`, and `ty check`.
    - `test`: Executes `pytest` across Python versions (`3.11`, `3.12`, `3.13`).
    - `ci-status`: Umbrella status check aggregating `lint` and `test` results to configure as a required status check in GitHub branch protection rulesets.
- **Security Scanning (`.github/workflows/codeql.yml`)**:
  - Runs GitHub CodeQL static analysis for Python on pushes to `main`, PRs to `main`, and scheduled weekly scans.
- **Pre-commit Hooks (`.pre-commit-config.yaml`)**:
  - Configured with file integrity checks (trailing whitespace, end of file, YAML, TOML) and Astral Ruff linting + formatting.
  - Run locally across all files using `uv run pre-commit run --all-files`.

## Packaging & Publishing to PyPI

- **Packaging Setup**:
  - The project uses `hatchling` as the build backend via PEP 621.
  - The wheel target must include packages `["core", "plugins", "benchmarks", "microharness"]` and force-include `"main.py"` so CLI entrypoints (`microharness`) and top-level imports resolve cleanly.
  - Test package builds using `uv build` and verify artifacts in clean environments.

- **Automated Publishing via GitHub Actions & PyPI Trusted Publishing (OIDC)**:
  - Workflow path: `.github/workflows/publish.yml`
  - Uses `pypa/gh-action-pypi-publish@release/v1` with OIDC Trusted Publishing and zero stored secrets (`permissions: id-token: write` and `environment: pypi`), uploading PEP 740 provenance attestations alongside distributions.
  - **PyPI Trusted Publisher Configuration** (configured at https://pypi.org/manage/project/microharness/settings/publishing/):
    - **Owner**: `Kagandi`
    - **Repository name**: `microharness`
    - **Workflow name**: `publish.yml`
    - **Environment name**: `pypi`
  - **Release Rules**:
    - Regular PRs accumulate under `## [Unreleased]`; normal merges to `main` never publish to PyPI.
    - **Prepare Release (`.github/workflows/release.yml`)**: Run `workflow_dispatch` (`patch` | `minor` | `major` | explicit `version`) to promote `## [Unreleased]` into `## [X.Y.Z] - YYYY-MM-DD`, sync `pyproject.toml`, `microharness/__init__.py`, `core/__init__.py`, `docs/index.md`, `CHANGELOG.md`, `docs/changelog.md`, and `uv.lock`, verify CI checks, and open a `release`-labeled PR targeting `main`. (Set optional `RELEASE_TOKEN` secret if branch protection requires PR workflows to auto-trigger on bot-created PRs.)
    - **Apply Release (`.github/workflows/publish.yml`)**: Merging a `release`-labeled PR into `main` runs lint/type/test/build, creates tag `vX.Y.Z` + GitHub Release `vX.Y.Z` from `CHANGELOG.md`, and publishes to PyPI via Trusted Publishing (OIDC).
    - `publish.yml` also validates `github.event.release.tag_name == "v<version>"` when triggered by a manual GitHub Release and supports `workflow_dispatch` with `dry_run: true` by default.
    - For an extra approval gate, configure **Required reviewers** on the `pypi` GitHub environment in repository Settings.
  - **Release Triggers**:
    - Merging a `release`-labeled Release PR prepared by `.github/workflows/release.yml` (creates tag, GitHub Release, and publishes to PyPI).
    - Publishing a GitHub Release matching `vX.Y.Z` (e.g. `gh release create v0.2.0 --generate-notes`).
    - Manual trigger via GitHub Actions `workflow_dispatch` (defaults to `dry_run: true`; uncheck `dry_run` to publish to PyPI).
  - The pipeline automatically runs lint, formatting, static type checks (`ty`), and `pytest` before building and publishing.
