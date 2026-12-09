---
name: spec-contract
description: Extract exact public APIs, CLI/flag names, parsing rules, and clause interactions before editing
---
# Spec Contract Extraction

Before editing implementation files, extract a concrete checklist from the task prompt and existing codebase:

1. **Exact Identifiers & Contracts**
   - List every required file path, package/module name, exported class/function/method name, CLI flag, magic/subcommand name, config key, and error type verbatim from the task instruction.
   - Verify whether any existing files or tests already reference those names or conventions. Never rename or approximate a requested symbol, flag, or format.

2. **Input Parsing & Edge-Case Rules**
   - Check how inputs are parsed and normalized: quoted vs. unquoted paths/arguments, whitespace trimming, escaping, case sensitivity, empty/zero/nil inputs, and default vs. explicit option values.
   - For structured protocols, wire formats, or delimited fields (e.g., `a:b:c` sub-parameters), check what omitted, empty, or sentinel sub-fields mean—do not fall back to copying a primary field into an omitted optional field unless explicitly specified.
   - Check whether the task specifies branch/commit expectations or working-tree behavior, and note existing `git status` / branch state.

3. **Feature Interactions & Precedence**
   - List every place the new feature interacts with existing behavior (e.g., operator precedence/chaining, modifier combinations, key aliases, counters/metrics, caching, reset/cleanup hooks, fallback paths).
   - Check existing implementations of sibling features in the repo so your new code hooks into the same dispatch, registry, or lifecycle paths rather than bypassing them.

4. **Canonical Test Runner & Build Verification**
   - Inspect repository test configs (`tox.ini`, `.stestr.conf`, `Makefile`, `pyproject.toml`, `package.json`, `.github/workflows/`) to identify the **canonical** test runner before running edits (e.g., `stestr run` vs. `unittest` or `pytest`, or `go test -race`). Never rely on a subset runner that omits parts of the suite.
   - Verify a baseline test and build/compile/typecheck run cleanly before editing.
