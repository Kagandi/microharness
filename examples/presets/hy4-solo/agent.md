---
name: hy4-solo
description: Clean solo HY4 Flash baseline (no subagents, no skills)
model: hy4-flash
reasoning_effort: high
max_steps: 500
bash_timeout: 300
include_builtin_subagents: false
inherit_global: false
inherit_project: false
include_workspace_agents_md: true
include_tool_docs: false
tools: [bash, read_file, write_file, edit_file]
---
