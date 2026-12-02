import re
import unittest
from pathlib import Path

import tomllib

import microharness
from core.harness import Harness
from core.types import RunResult, Task, ToolCall

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CHANGELOG_HEADING_RE = re.compile(r"^## \[([^\]]+)\]", re.MULTILINE)
_DOCS_INDEX_HEADING_RE = re.compile(
    r"^# microharness \(`v([^`]+)`(?:\s*·\s*([^)]+))?\)", re.MULTILINE
)
_DOCS_STATUS_BADGE_RE = re.compile(r"\[!\[Status:\s*([^\]]+)\]\(")
_STAGE_BY_CLASSIFIER = {
    "Development Status :: 2 - Pre-Alpha": "Pre-Alpha",
    "Development Status :: 3 - Alpha": "Alpha",
    "Development Status :: 4 - Beta": "Beta",
    "Development Status :: 5 - Production/Stable": "Stable",
    "Development Status :: 6 - Mature": "Mature",
}


def _read_pyproject_metadata() -> tuple[str, str]:
    data = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = data["project"]["version"]
    assert isinstance(version, str)
    classifiers = data["project"].get("classifiers", [])
    stage = next(
        (_STAGE_BY_CLASSIFIER[c] for c in classifiers if c in _STAGE_BY_CLASSIFIER),
        "",
    )
    assert stage, "Missing Development Status classifier in pyproject.toml"
    return version, stage


class TestPackageExports(unittest.TestCase):
    def test_package_metadata(self):
        import core

        expected_version, _ = _read_pyproject_metadata()
        self.assertEqual(microharness.__version__, expected_version)
        self.assertEqual(core.__version__, expected_version)
        self.assertEqual(
            microharness.__all__, ["Harness", "Task", "ToolCall", "RunResult", "__version__"]
        )

    def test_changelog_and_docs_versions_in_sync(self):
        expected_version, expected_stage = _read_pyproject_metadata()
        for rel_path in ("CHANGELOG.md", "docs/changelog.md"):
            text = (_REPO_ROOT / rel_path).read_text(encoding="utf-8")
            headings = _CHANGELOG_HEADING_RE.findall(text)
            released = [heading for heading in headings if heading != "Unreleased"]
            self.assertTrue(released, f"Missing released version heading in {rel_path}")
            self.assertEqual(released[0], expected_version)

        docs_index = (_REPO_ROOT / "docs/index.md").read_text(encoding="utf-8")
        index_match = _DOCS_INDEX_HEADING_RE.search(docs_index)
        self.assertIsNotNone(index_match, "Missing version heading in docs/index.md")
        assert index_match is not None
        self.assertEqual(index_match.group(1), expected_version)
        self.assertEqual(index_match.group(2), expected_stage)

        badge_match = _DOCS_STATUS_BADGE_RE.search(docs_index)
        self.assertIsNotNone(badge_match, "Missing Status badge in docs/index.md")
        assert badge_match is not None
        self.assertEqual(badge_match.group(1), expected_stage)

    def test_package_exports(self):
        self.assertIs(microharness.Harness, Harness)
        self.assertIs(microharness.Task, Task)
        self.assertIs(microharness.ToolCall, ToolCall)
        self.assertIs(microharness.RunResult, RunResult)

    def test_cli_entrypoint_excludes_legacy_mini_harness(self):
        data = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(data["project"]["scripts"], {"microharness": "main:main"})

    def test_missing_attribute_raises(self):
        with self.assertRaises(AttributeError):
            _ = microharness.NonExistentClass


if __name__ == "__main__":
    unittest.main()
