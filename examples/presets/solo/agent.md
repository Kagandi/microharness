---
name: solo
description: Model-agnostic isolated solo baseline (no subagents, no skills, no finish gate)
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
