# AGENTS.md

Instructions and project conventions for AI agents operating on `microharness`.

## Guiding Principles
- **Zero Runtime Dependencies**: The core harness must only rely on Python's standard library. Do not add runtime dependencies to `pyproject.toml`.
- **Pluggability**: Components must implement minimal protocols (`Model`, `Tool`, `Evaluator`). Never introduce provider-specific subclasses or hardcoded branching.
- **Declarative Defaults (No Hardcoded Constants)**: Never duplicate or hardcode operational magic numbers (token budgets, timeouts, retry counts, guard thresholds) inline across modules. Define defaults declaratively in JSON (`core/defaults.json`, `core/providers.json`) and load them via `core/defaults.py` / `core/config.py`. Keep `core/config.py` focused strictly on configuration loading, precedence, and normalization.
- **Testing Standard**: Every feature must include rigorous unit tests in `tests/`. Never write tautological "pass-through" assertions (`assertIn(result, [A, B, C])`). Always use strict equality and test negative failure cases.
- **Version Bumping & Changelog**: Bump the package version (SemVer patch/minor/major as appropriate) when making user-facing or functional changes, keeping `pyproject.toml`, `microharness/__init__.py`, `core/__init__.py`, `tests/test_package.py`, `CHANGELOG.md`, `docs/changelog.md`, `docs/index.md`, and `uv.lock` (via `uv lock`) in sync. Update `CHANGELOG.md` and `docs/changelog.md` on every PR with user-facing changes.
- **Verification**: Run `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .` (or `uv run pre-commit run --all-files`), and `uv run ty check` before concluding any changes.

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
  - The wheel target must include packages `["core", "benchmarks", "microharness"]` and force-include `"main.py"` so CLI entrypoints (`microharness`, `mini-harness`) and top-level imports resolve cleanly.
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
    - Releases are **explicit and manual**: never auto-publish on branch pushes or PR merges.
    - Before cutting a release (`vX.Y.Z`), ensure `main` is green (`CI` and `Docs` workflows passing) and all version files (`pyproject.toml`, `microharness/__init__.py`, `core/__init__.py`, `tests/test_package.py`, `CHANGELOG.md`, `docs/changelog.md`, `docs/index.md`, `uv.lock`) match `X.Y.Z`.
    - `publish.yml` verifies `github.event.release.tag_name == "v<version>"` and runs `ruff`, `ty`, `pytest`, and `uv build` before publishing.
    - For an extra approval gate, configure **Required reviewers** on the `pypi` GitHub environment in repository Settings.
  - **Release Triggers**:
    - Publishing a GitHub Release matching `vX.Y.Z` (e.g. `gh release create v0.2.0 --generate-notes`).
    - Manual trigger via GitHub Actions `workflow_dispatch` (defaults to `dry_run: true`; uncheck `dry_run` to publish to PyPI).
  - The pipeline automatically runs lint, formatting, static type checks (`ty`), and `pytest` before building and publishing.
