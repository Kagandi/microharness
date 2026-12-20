# microharness (`v0.8.0` · Beta)

**A minimalist, zero-dependency, and pluggable AI agent microframework in Python.**

[![PyPI version](https://img.shields.io/pypi/v/microharness.svg)](https://pypi.org/project/microharness/)
[![Status: Beta](https://img.shields.io/badge/status-Beta-orange.svg)](https://pypi.org/project/microharness/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/Kagandi/microharness/blob/main/LICENSE)

`microharness` is built exclusively on Python's standard library (`dependencies = []`, Python 3.11+) to demonstrate and enforce clean architectural boundaries in agentic systems—while remaining practical for real-world coding workflows, interactive TUI sessions, and containerized SWE benchmarks. See the [Changelog](changelog.md) for release notes.

---

## Core Mental Model: Loop vs. Harness

`microharness` separates the core reasoning loop from the surrounding runtime chassis:

```mermaid
flowchart LR
    U[User / Benchmark Task] --> H[Harness Chassis]
    H --> L[Agent Loop]
    L <--> M[Model Protocol]
    L <--> T[ToolRegistry]
    T --> E[Environment / Sandbox / Docker]
    T --> MCP[MCP ToolProvider & Code Mode]
    T --> SA[Subagent Delegation]
    H --> MEM[Memory & 80% Compaction]
    H --> HK[Lifecycle Hooks & Checkpoints]
    H --> TR[Tracer & Evaluator]
```

| Component | Responsibility | Module |
| :--- | :--- | :--- |
| **Agent Loop** *(The Engine)* | Pure Thought → Action → Observation cycle. Agnostic to benchmarks, sandboxes, and concrete LLM providers. | [`core/loop.py`](https://github.com/Kagandi/microharness/blob/main/core/loop.py) |
| **Harness** *(The Chassis)* | Workspace environment, sandboxing, token budgets, KV-cache-friendly memory compaction, hooks, checkpoints, tracing, and grading. | [`core/harness.py`](https://github.com/Kagandi/microharness/blob/main/core/harness.py) |
| **Interactive Router** | Unified slash-command table (`/model`, `/resume`, `/compact`, `/agent`, ...) shared by the CLI session and full-screen TUI. | [`core/interactive.py`](https://github.com/Kagandi/microharness/blob/main/core/interactive.py) |

---

## Design Principles

- **Zero Runtime Dependencies**: Core functionality and all built-in transports (HTTP chat completions, SigV4 signing, Docker orchestration, MCP `stdio`/HTTP/SSE, ACP `stdio`, curses TUI) use Python's standard library only.
- **Protocol-Based Pluggability**: Models, capability opt-ins, tools, tool providers, hooks, request signers, and evaluators implement minimal `typing.Protocol` interfaces—no inheritance required.
- **Declarative Defaults**: Operational thresholds, timeouts, retry counts, and provider profiles live in [`core/defaults.json`](https://github.com/Kagandi/microharness/blob/main/core/defaults.json) and [`core/providers.json`](https://github.com/Kagandi/microharness/blob/main/core/providers.json), not scattered inline.
- **Cascading & Safe Extensibility**: Global (`~/.microharness/`) and project-local (`.microharness/`) configs, instructions (`AGENTS.md`), progressive skills, slash commands, subagents, presets, and tool plugins layer predictably with explicit trust boundaries.
- **KV-Cache Economics**: Memory stays prefix-immutable until the 80% compaction threshold so provider prompt caching maintains high cache hit rates across multi-turn sessions.

---

## Explore the Documentation

- **[Getting Started](getting-started.md)** — Install with `pip` or `uv`, configure provider credentials, and run your first interactive or Docker-sandboxed session.
- **[Configuration & Extensibility](configuration.md)** — Layered JSONC configs, `AGENTS.md`, progressive skills, custom slash commands, and Python tool plugins.
- **[Interactive CLI & TUI](interactive-tui.md)** — Built-in slash commands, `@file` tagging, session resumption, and mid-request `Esc` / `Ctrl+C` cancellation.
- **[Subagents](subagents.md)** — Built-in `explore`, `reviewer`, and `worker` presets, custom `.md` subagents, and parallel delegation.
- **[Agent Config Presets](presets.md)** — Self-contained portable agent bundles (`agent.md` + subagents, tools, skills, commands).
- **[MCP & Python Code Mode](mcp.md)** — Lazy-loaded stdlib MCP client (`stdio`, Streamable HTTP, `/sse`) and loopback Python batching.
- **[Agent Client Protocol (ACP)](acp.md)** — Zero-dependency JSON-RPC 2.0 `stdio` backend (`microharness acp`) for editors and orchestrators.
- **[Architecture & Internals](architecture.md)** — Sandboxing, memory compaction, prompt caching, lifecycle hooks, and checkpoints.
- **[Python API & Pluggability](pluggability.md)** — Extending `Harness` with custom `Model`, `Tool`, `ToolProvider`, `Evaluator`, and `HookProtocol` components.
- **[Benchmarks & Experiments](benchmarks.md)** — Mini-SWE sanity suite, DeepSWE-mini / Harbor Docker evaluation, and CSV experiment tracking.
