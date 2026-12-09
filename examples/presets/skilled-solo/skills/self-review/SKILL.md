---
name: self-review
description: Mandatory pre-finish self-review of git diff, spec clauses, suspicious fast-paths, and final tests
---
# Mandatory Pre-Finish Self-Review

Perform this review **after** your implementation and tests are written, and **before** calling `finish`. Read your actual diff carefully—do not trust memory.

1. **Inspect Diff & Workspace Hygiene**
   - Run `git status` and inspect `git diff` (and `git diff --cached` / `git log -n 3` if you committed) to review every changed line and untracked file.
   - Remove any temporary debug files, scratch scripts, or unrelated edits.
   - For compiled languages (Go, TypeScript, Rust), verify the full affected binary/packages and test packages compile cleanly without broken imports or signature mismatches.

2. **Line-by-Line Spec Audit**
   - Re-read the original task instruction sentence by sentence and check each requirement against your actual diff:
     - Do all exported names, package paths, CLI flags, subcommands, magic names, and return formats match the prompt verbatim?
     - Are all documented edge cases (e.g., quoted arguments, zero/empty values, error types, metrics/counters, aliases) actually handled in the code path that runs?

3. **Hunt for Suspicious Fast-Paths & Missing Branches**
   - Inspect every early `return`, `continue`, length/zero guard, regex/tokenizer rule, and fallback branch in your diff.
   - Check whether an early return skips required transforms, state updates, cleanup, or alias/metadata population, or whether a fallback populates an omitted optional field with a default/primary value when it should stay `None`/`null`.
   - Check whether sibling code paths (e.g., another parser, formatter, modifier, or API handler) also need the same update.

4. **Final Post-Edit Verification**
   - Confirm that the full relevant test suite (both new tests and existing repo tests) ran and passed **after** your very last edit, with 0 failures and no skipped/unbuilt test targets.
   - If you modified any file during this review, fix any remaining issues and re-run the tests before calling `finish`.
