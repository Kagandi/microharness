import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / ".github" / "scripts" / "release.py"


def _load_release_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("microharness_release_script", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


release = _load_release_module()


def _create_repo_fixture(
    root: Path,
    version: str = "0.2.1",
    unreleased_body: str = "### Added\n- Feature A\n- Feature B",
    docs_unreleased_body: str | None = None,
) -> None:
    (root / "microharness").mkdir(parents=True, exist_ok=True)
    (root / "core").mkdir(parents=True, exist_ok=True)
    (root / "docs").mkdir(parents=True, exist_ok=True)

    (root / "pyproject.toml").write_text(
        f'[project]\nname = "microharness"\nversion = "{version}"\n\n[tool.ruff]\ntarget-version = "py310"\n',
        encoding="utf-8",
    )
    (root / "microharness" / "__init__.py").write_text(
        f'__version__ = "{version}"\n',
        encoding="utf-8",
    )
    (root / "core" / "__init__.py").write_text(
        f'__version__ = "{version}"\n',
        encoding="utf-8",
    )
    (root / "docs" / "index.md").write_text(
        f"# microharness (`v{version}`)\n\nDocs body.\n",
        encoding="utf-8",
    )

    unreleased_section = (
        f"## [Unreleased]\n\n{unreleased_body}\n\n" if unreleased_body else "## [Unreleased]\n\n"
    )
    docs_body = unreleased_body if docs_unreleased_body is None else docs_unreleased_body
    docs_unreleased_section = (
        f"## [Unreleased]\n\n{docs_body}\n\n" if docs_body else "## [Unreleased]\n\n"
    )

    (root / "CHANGELOG.md").write_text(
        f"# Changelog\n\n{unreleased_section}## [{version}] - 2026-11-29\n\n### Added\n- Initial release.\n",
        encoding="utf-8",
    )
    (root / "docs" / "changelog.md").write_text(
        f"# Changelog\n\n{docs_unreleased_section}## [{version}] - 2026-11-29\n\n### Added\n- Initial release.\n",
        encoding="utf-8",
    )


class TestReleaseScript(unittest.TestCase):
    def test_compute_next_version_bumps_and_explicit(self):
        self.assertEqual(release.compute_next_version("0.2.1", "patch"), "0.2.2")
        self.assertEqual(release.compute_next_version("0.2.1", "minor"), "0.3.0")
        self.assertEqual(release.compute_next_version("0.2.1", "major"), "1.0.0")
        self.assertEqual(release.compute_next_version("0.2.1", "0.2.5"), "0.2.5")

    def test_compute_next_version_rejects_invalid_or_non_increasing(self):
        for bad_target in ("0.2.1", "0.2.0", "0.1.9", "v0.2.2", "0.2.2-rc1", "invalid"):
            with self.assertRaises(release.ReleaseError):
                release.compute_next_version("0.2.1", bad_target)

    def test_prepare_release_updates_all_files_and_promotes_unreleased(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_repo_fixture(root)

            next_version = release.prepare_release(
                repo_root=root,
                target="minor",
                release_date="2026-12-01",
            )
            self.assertEqual(next_version, "0.3.0")
            self.assertEqual(release.read_package_version(root), "0.3.0")
            self.assertEqual(
                (root / "microharness" / "__init__.py").read_text(encoding="utf-8"),
                '__version__ = "0.3.0"\n',
            )
            self.assertEqual(
                (root / "core" / "__init__.py").read_text(encoding="utf-8"),
                '__version__ = "0.3.0"\n',
            )
            self.assertEqual(
                (root / "docs" / "index.md").read_text(encoding="utf-8"),
                "# microharness (`v0.3.0`)\n\nDocs body.\n",
            )
            expected_changelog = (
                "# Changelog\n\n"
                "## [Unreleased]\n\n"
                "## [0.3.0] - 2026-12-01\n\n"
                "### Added\n"
                "- Feature A\n"
                "- Feature B\n\n"
                "## [0.2.1] - 2026-11-29\n\n"
                "### Added\n"
                "- Initial release.\n"
            )
            self.assertEqual(
                (root / "CHANGELOG.md").read_text(encoding="utf-8"), expected_changelog
            )
            self.assertEqual(
                (root / "docs" / "changelog.md").read_text(encoding="utf-8"), expected_changelog
            )
            self.assertEqual(
                release.extract_release_notes(
                    (root / "CHANGELOG.md").read_text(encoding="utf-8"), "0.3.0"
                ),
                "### Added\n- Feature A\n- Feature B",
            )

    def test_prepare_release_syncs_docs_changelog_from_root_when_docs_unreleased_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_repo_fixture(
                root, unreleased_body="### Fixed\n- Bugfix", docs_unreleased_body=""
            )

            next_version = release.prepare_release(
                repo_root=root,
                target="patch",
                release_date="2026-12-01",
            )
            self.assertEqual(next_version, "0.2.2")
            self.assertEqual(
                release.extract_release_notes(
                    (root / "docs" / "changelog.md").read_text(encoding="utf-8"), "0.2.2"
                ),
                "### Fixed\n- Bugfix",
            )

    def test_prepare_release_fails_atomically_when_unreleased_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_repo_fixture(root, unreleased_body="")
            before_pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")

            with self.assertRaises(release.ReleaseError):
                release.prepare_release(repo_root=root, target="patch", release_date="2026-12-01")

            self.assertEqual(
                (root / "pyproject.toml").read_text(encoding="utf-8"), before_pyproject
            )

    def test_prepare_release_dry_run_makes_no_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_repo_fixture(root)
            before_pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")

            next_version = release.prepare_release(
                repo_root=root,
                target="patch",
                release_date="2026-12-01",
                dry_run=True,
            )
            self.assertEqual(next_version, "0.2.2")
            self.assertEqual(
                (root / "pyproject.toml").read_text(encoding="utf-8"), before_pyproject
            )

    def test_extract_release_notes_fails_when_missing_or_empty(self):
        sample = "# Changelog\n\n## [0.2.1] - 2026-11-29\n\n"
        with self.assertRaises(release.ReleaseError):
            release.extract_release_notes(sample, "0.2.1")
        with self.assertRaises(release.ReleaseError):
            release.extract_release_notes(sample, "9.9.9")

    def test_cli_extract_notes_on_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "notes.md"
            exit_code = release.main(
                [
                    "extract-notes",
                    "--repo-root",
                    str(_REPO_ROOT),
                    "--version",
                    "0.2.1",
                    "--output",
                    str(output_path),
                ]
            )
            self.assertEqual(exit_code, 0)
            notes = output_path.read_text(encoding="utf-8")
            self.assertIn("Benchmark docs exporter", notes)

    def test_prepare_release_updates_docs_stage_heading_and_badge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_repo_fixture(root, version="0.2.2")
            (root / "pyproject.toml").write_text(
                '[project]\nname = "microharness"\nversion = "0.2.2"\n'
                'classifiers = ["Development Status :: 5 - Production/Stable"]\n',
                encoding="utf-8",
            )
            (root / "docs" / "index.md").write_text(
                "# microharness (`v0.2.2` · Beta)\n\n"
                "[![Status: Beta](https://img.shields.io/badge/status-Beta-orange.svg)]"
                "(https://pypi.org/project/microharness/)\n",
                encoding="utf-8",
            )

            next_version = release.prepare_release(
                repo_root=root,
                target="minor",
                release_date="2026-12-01",
            )
            self.assertEqual(next_version, "0.3.0")
            self.assertEqual(
                (root / "docs" / "index.md").read_text(encoding="utf-8"),
                "# microharness (`v0.3.0` · Stable)\n\n"
                "[![Status: Stable](https://img.shields.io/badge/status-Stable-brightgreen.svg)]"
                "(https://pypi.org/project/microharness/)\n",
            )

    def test_update_docs_index_rejects_duplicate_heading_or_badge(self):
        with self.assertRaises(release.ReleaseError):
            release.update_docs_index(
                "# microharness (`v0.2.2`)\n# microharness (`v0.2.2`)\n",
                "0.3.0",
            )
        with self.assertRaises(release.ReleaseError):
            release.update_docs_index(
                "# microharness (`v0.2.2` · Beta)\n"
                "[![Status: Beta](https://img.shields.io/badge/status-Beta-orange.svg)]\n"
                "[![Status: Beta](https://img.shields.io/badge/status-Beta-orange.svg)]\n",
                "0.3.0",
                stage=("Stable", "brightgreen"),
            )


if __name__ == "__main__":
    unittest.main()
