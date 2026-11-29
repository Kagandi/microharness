import re
import unittest
from pathlib import Path

import microharness
from core.harness import Harness
from core.types import RunResult, Task, ToolCall

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CHANGELOG_HEADING_RE = re.compile(r"^## \[([^\]]+)\]", re.MULTILINE)
_DOCS_INDEX_HEADING_RE = re.compile(r"^# microharness \(`v([^`]+)`\)", re.MULTILINE)


class TestPackageExports(unittest.TestCase):
    def test_package_metadata(self):
        import core

        self.assertEqual(microharness.__version__, "0.2.1")
        self.assertEqual(core.__version__, "0.2.1")
        self.assertEqual(
            microharness.__all__, ["Harness", "Task", "ToolCall", "RunResult", "__version__"]
        )

    def test_changelog_and_docs_versions_in_sync(self):
        for rel_path in ("CHANGELOG.md", "docs/changelog.md"):
            text = (_REPO_ROOT / rel_path).read_text(encoding="utf-8")
            match = _CHANGELOG_HEADING_RE.search(text)
            self.assertIsNotNone(match, f"Missing version heading in {rel_path}")
            assert match is not None
            self.assertEqual(match.group(1), microharness.__version__)

        docs_index = (_REPO_ROOT / "docs/index.md").read_text(encoding="utf-8")
        index_match = _DOCS_INDEX_HEADING_RE.search(docs_index)
        self.assertIsNotNone(index_match, "Missing version heading in docs/index.md")
        assert index_match is not None
        self.assertEqual(index_match.group(1), microharness.__version__)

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
