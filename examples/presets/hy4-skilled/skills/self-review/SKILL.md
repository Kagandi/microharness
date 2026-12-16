---
name: self-review
description: Mandatory pre-finish self-review of git diff, coverage matrix, fast-paths, and unfiltered final tests
---
# Mandatory Pre-Finish Self-Review

Perform this review **after** your implementation and tests are written, and **before** calling `finish`. Read your actual diff carefully—do not trust memory.

1. **Inspect Diff & Workspace Hygiene**
   - Run `git status` and inspect `git diff` (and `git diff --cached` / `git log -n 3` if you committed) to review every changed line and untracked file.
   - Remove any temporary debug files, scratch scripts, or unrelated edits, and verify new test file/function names are unique and non-colliding.
   - For compiled languages (Go, TypeScript, Rust), verify the full affected binary/packages and test packages compile cleanly without broken imports or signature mismatches.

2. **Coverage-Matrix Spec Audit**
   - Re-read the original task instruction sentence by sentence and audit every row of your coverage matrix against your actual diff and **executed** test assertions (do not mark any clause verified from reading code alone):
     - Do all exported names, package paths, CLI flags, subcommands, magic names, and return formats match the prompt verbatim?
     - Are negations (`"must not"`, `"no X emitted"`), zero-width/limit-`0` cases, exact metric/counter distinctions (specific vs. blanket), typed error unwrapping/classification, and baseline-parity modes (including multi-format stdout & file outputs) all verified by executed probes?
   - Finding and fixing one or two gaps does not finish the audit—verify every remaining matrix row before moving on.

3. **Hunt for Suspicious Fast-Paths & Missing Branches**
   - Inspect every early `return`, `continue`, length/zero guard, regex/tokenizer rule, and fallback branch in your diff.
   - Check whether an early return skips required transforms, final resets/closures, state updates, cleanup, or alias/metadata population, or whether a fallback populates an omitted optional field with a default/primary value when it should stay `None`/`null`.
   - Check whether sibling code paths (e.g., `Eval` vs. `Compile`, `Style` vs. `Output`, another parser, formatter, modifier, or API handler) also need the same update.

4. **Final Unfiltered Post-Edit Verification**
   - Confirm that the full relevant test suite (both new tests and existing repo tests, unfiltered) ran and passed **after** your very last edit, with 0 failures and no skipped/unbuilt test targets.
   - If you modified any file during this review, fix any remaining issues and re-run the unfiltered suite before calling `finish`.
