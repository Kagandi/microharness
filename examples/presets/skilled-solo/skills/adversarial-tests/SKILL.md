---
name: adversarial-tests
description: Write boundary sweeps, exact metric assertions, differential parity, and non-colliding tests beyond the happy path
---
# Adversarial & Interaction Testing

After your core implementation works on basic cases, expand your tests to catch the subtle 1–5% misses that break verification suites:

1. **Numeric Sweeps, Zero-Width Tokens & Degenerate Inputs**
   - Sweep every numeric limit/width/threshold at **`0`, `1`, `limit-1`, `limit`, and `limit+1`**, plus negative, empty string, empty collection, `nil`/`None`/`undefined`, and single-element inputs.
   - A `0` limit/width does **not** necessarily mean empty output: explicitly verify whether zero-width/invisible tokens (ANSI SGR escapes, OSC hyperlinks, markers) must still be emitted, preserved, or closed at width/limit `0`.
   - Test unchanged/no-op states (e.g., operations when nothing changed, entities that never matched, already-reset or uninitialized state).

2. **Exact Metric/Counter, Error-Identity, Quoting & Escaping Probes**
   - For every named metric or counter, assert its **EXACT** value for each category and combination the spec distinguishes—including categories that must **NOT** increment it or must remain distinct from a blanket/default category (`"nonzero"` or `"present"` is not verification).
   - Test error identity and unwrapping across boundaries (do not let stringification erase typed errors before classification).
   - Test quoted strings/paths (e.g., `"path"` or `'path'` or spaces), special characters, ANSI/escape sequences, and lowercase/uppercase/alias variants, plus invalid/malformed inputs producing exact expected errors/fallbacks.

3. **Cross-Feature & End-to-End Differential Parity Testing**
   - Test combining the new feature with existing operators, modifiers, fallbacks, flags, or counters (e.g., nil-coalescing/conditionals, combined modifiers, multi-line statements, metrics/skipped counts, alias generation).
   - Wherever the spec defines equivalence to a baseline (unbounded, default, legacy, or pre-change mode), write **end-to-end differential oracle tests** (exercising the real CLI/binary as well as unit APIs) comparing **stdout, file outputs, stderr, and exit codes** byte-for-byte across the full parameter grid: every format/mode combination, multi-format combinations, stdout **and** file destinations, and **default parallelism/worker counts** (not only a pinned single worker), with repeated runs to expose ordering nondeterminism.
   - Verify existing regression tests (`P2P`) in modified and neighboring packages still pass without relaxing or deleting any assertions.

4. **Lifecycle, Failure Recovery & Non-Colliding Test Names**
   - Test partial failures, rollback/cleanup invariants (no leaked state or half-applied mutations), repeated sequential invocations, and state/world reset.
   - Give new test files and test functions **project-specific / non-colliding names** (never generic names like `TestFeature` or `TestEmbedString` that could clash with external verification suites).
