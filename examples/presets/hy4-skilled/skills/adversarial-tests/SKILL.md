---
name: adversarial-tests
description: Write edge-case, boundary, and cross-feature interaction tests beyond the happy path
---
# Adversarial & Interaction Testing

After your core implementation works on basic cases, expand your tests to catch the subtle 1–5% misses that break verification suites:

1. **Boundary & Degenerate Inputs**
   - Zero, empty string, empty collection, `nil`/`None`/`undefined`, single-element, and exact-threshold inputs.
   - Unchanged/no-op states (e.g., operations when nothing changed, entities that never matched, already-reset or uninitialized state).

2. **Parsing, Quoting & Escaping**
   - Quoted strings/paths (e.g., `"path"` or `'path'` or spaces), special characters, ANSI/escape sequences, and lowercase/uppercase/alias variants.
   - Invalid or malformed inputs producing the exact expected error/fallback behavior.

3. **Cross-Feature & Differential Parity Testing**
   - Test combining the new feature with existing operators, modifiers, fallbacks, flags, or counters (e.g., nil-coalescing/conditionals, combined modifiers, metrics/skipped counts, alias generation).
   - When adding a bounded, streaming, or optimized mode (e.g., `--bounded-memory`, `--format-multi`, `csv-stream`), write a **differential oracle test** comparing its stdout, file outputs, and stderr byte-for-byte against the existing unbounded/legacy mode on the exact same inputs rather than only asserting against synthetic expected strings.
   - Verify existing regression tests (`P2P`) in modified and neighboring packages still pass without relaxing or deleting any assertions.

4. **Lifecycle & Failure Recovery**
   - Partial failures and rollback/cleanup invariants (no leaked state or half-applied mutations).
   - Repeated sequential invocations, state reset / world reset, and re-enabling after disable/stop.
