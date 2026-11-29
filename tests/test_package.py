import re
import unittest
from pathlib import Path

import tomllib

import microharness
from core.harness import Harness
from core.types import RunResult, Task, ToolCall

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CHANGELOG_HEADING_RE = re.compile(r"^## \[([^\]]+)\]", re.MULTILINE)
_DOCS_INDEX_HEADING_RE = re.compile(r"^# microharness \(`v([^`]+)`\)", re.MULTILINE)


def _read_pyproject_version() -> str:
    data = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = data["project"]["version"]
    assert isinstance(version, str)
    return version


class TestPackageExports(unittest.TestCase):
    def test_package_metadata(self):
        import core

        expected_version = _read_pyproject_version()
        self.assertEqual(microharness.__version__, expected_version)
        self.assertEqual(core.__version__, expected_version)
        self.assertEqual(
            microharness.__all__, ["Harness", "Task", "ToolCall", "RunResult", "__version__"]
        )

    def test_changelog_and_docs_versions_in_sync(self):
        expected_version = _read_pyproject_version()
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

    def test_package_exports(self):
        self.assertIs(microharness.Harness, Harness)
        self.assertIs(microharness.Task, Task)
        self.assertIs(microharness.ToolCall, ToolCall)
        self.assertIs(microharness.RunResult, RunResult)

    def test_missing_attribute_raises(self):
        with self.assertRaises(AttributeError):
            _ = microharness.NonExistentClass


if __name__ == "__main__":
    unittest.main()
