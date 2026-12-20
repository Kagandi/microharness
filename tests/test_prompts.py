import tempfile
import unittest
from pathlib import Path

from core.environment import Environment
from core.presets import load_preset
from core.prompts import (
    DEFAULT_SYSTEM_PROMPT,
    TOOL_CATALOGUE_ANCHOR,
    assemble_harness_system_prompt,
    build_system_prompt,
    collect_provider_prompt_summaries,
    discover_context_commands,
    discover_context_skills,
    discover_context_subagents,
    load_agents_instructions,
    load_preset_agents_instructions,
    resolve_base_system_prompt,
)
from core.tools import ReadFileTool, ToolCallTool, ToolRegistry, ToolSearchTool


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


class TestLoadAgentsInstructions(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.workspace = self.tmp / "ws"
        self.global_dir = self.tmp / "global"
        self.workspace.mkdir()
        self.global_dir.mkdir()

    def test_no_files_yields_empty_string(self):
        """Invariant: a project with no steering files adds nothing to the prompt."""
        self.assertEqual(load_agents_instructions(self.workspace, self.global_dir), "")

    def test_project_only(self):
        """Invariant: a project AGENTS.md is included under its own header."""
        _write(self.workspace / "AGENTS.md", "Use tabs.")
        result = load_agents_instructions(self.workspace, self.global_dir)
        self.assertIn("--- Project Instructions (AGENTS.md) ---", result)
        self.assertIn("Use tabs.", result)

    def test_project_namespace_file_wins_over_root(self):
        """Invariant: .microharness/AGENTS.md specializes the root file and takes precedence."""
        _write(self.workspace / "AGENTS.md", "root rules")
        _write(self.workspace / ".microharness" / "AGENTS.md", "namespaced rules")
        result = load_agents_instructions(self.workspace, self.global_dir)
        self.assertIn("namespaced rules", result)
        self.assertNotIn("root rules", result)

    def test_global_baseline_comes_before_project(self):
        """Invariant: cascading order puts the user baseline first and the project last."""
        _write(self.global_dir / "AGENTS.md", "global rules")
        _write(self.workspace / "AGENTS.md", "project rules")
        result = load_agents_instructions(self.workspace, self.global_dir)
        self.assertLess(result.index("global rules"), result.index("project rules"))
        self.assertIn("--- Global User Instructions (~/.microharness/AGENTS.md) ---", result)

    def test_works_without_a_global_dir(self):
        """Invariant: project steering loads even when no global directory exists."""
        _write(self.workspace / "AGENTS.md", "project rules")
        self.assertIn("project rules", load_agents_instructions(self.workspace, None))

    def test_empty_files_are_ignored(self):
        """Invariant: a blank steering file does not add an empty section."""
        _write(self.global_dir / "AGENTS.md", "   \n")
        self.assertEqual(load_agents_instructions(self.workspace, self.global_dir), "")


class TestBuildSystemPrompt(unittest.TestCase):
    def test_base_prompt_only(self):
        """Invariant: with no extras the prompt is exactly the base prompt."""
        self.assertEqual(build_system_prompt("BASE"), "BASE")

    def test_sections_are_joined_in_precedence_order(self):
        """Invariant: tools, then project context, then steering, then skills."""
        prompt = build_system_prompt(
            "BASE",
            tool_docs="TOOLS",
            workspace=Path("/ws"),
            sandboxed=False,
            agents_instructions="AGENTS",
            skills_index="SKILLS",
        )
        self.assertEqual(
            prompt,
            "BASE\n\nTOOLS\n\nContext:\nYou are working directly in "
            "an existing project directory at `/ws`.\nInspect existing "
            "files and git history to understand the codebase before "
            "making changes.\n\nAGENTS\n\nSKILLS",
        )

    def test_tool_docs_are_not_duplicated(self):
        """Invariant: a base prompt that already catalogues its tools is left alone."""
        base = f"BASE\n{TOOL_CATALOGUE_ANCHOR}\n  - bash"
        self.assertEqual(build_system_prompt(base, tool_docs="TOOLS"), base)

    def test_sandboxed_prompts_omit_project_context(self):
        """Invariant: in a disposable sandbox there is no existing project to inspect."""
        prompt = build_system_prompt("BASE", workspace=Path("/ws"), sandboxed=True)
        self.assertEqual(prompt, "BASE")

    def test_blank_sections_are_skipped(self):
        """Invariant: empty extras never produce stray blank-line runs."""
        prompt = build_system_prompt("BASE", tool_docs="", agents_instructions="", skills_index="")
        self.assertEqual(prompt, "BASE")

    def test_default_system_prompt_is_non_empty(self):
        """Invariant: the shipped default prompt states the agent's working guidelines."""
        self.assertIn("autonomous software engineering assistant", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("Keep changes clean", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("remove any temporary files", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("Run tests to verify", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("call your next tool directly", DEFAULT_SYSTEM_PROMPT)
        self.assertNotIn("brief progress note", DEFAULT_SYSTEM_PROMPT)

    def test_require_finish_tool_replaces_default_stop_instruction(self):
        """Invariant: require_finish_tool swaps 'without calling any more tools' for finish guidance."""
        from core.prompts import (
            DEFAULT_FINISH_TOOL_BULLET,
            FINISH_TOOL_BULLET,
            FINISH_TOOL_INSTRUCTION,
        )

        prompt = build_system_prompt(DEFAULT_SYSTEM_PROMPT, require_finish_tool=True)
        self.assertIn(FINISH_TOOL_BULLET, prompt)
        self.assertNotIn(DEFAULT_FINISH_TOOL_BULLET, prompt)
        self.assertNotIn(FINISH_TOOL_INSTRUCTION, prompt)

    def test_require_finish_tool_appends_guidance_to_custom_prompt(self):
        """Invariant: custom prompts without the default bullet receive a completion section."""
        from core.prompts import FINISH_TOOL_INSTRUCTION

        prompt = build_system_prompt("CUSTOM", tool_docs="TOOLS", require_finish_tool=True)
        self.assertEqual(prompt, f"CUSTOM\n\nTOOLS\n\n{FINISH_TOOL_INSTRUCTION}")


class TestHarnessContextAssemblyHelpers(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mh_prompts_ctx_"))
        self.workspace = self.tmp / "ws"
        self.global_dir = self.tmp / "global"
        self.logs_dir = self.tmp / "logs"
        self.workspace.mkdir(parents=True)
        self.global_dir.mkdir(parents=True)
        self.logs_dir.mkdir(parents=True)

    def test_resolve_base_and_preset_agents_instructions(self):
        """Invariant: preset system_prompt and AGENTS.md inheritance flags govern base assembly."""
        _write(self.global_dir / "AGENTS.md", "GLOBAL_RULES")
        _write(self.workspace / "AGENTS.md", "WS_RULES")
        preset_dir = self.tmp / "preset-isolated"
        _write(
            preset_dir / "agent.md",
            "---\nname: Isolated\ninherit_global: false\ninclude_workspace_agents_md: false\n---\nCUSTOM_BASE\n",
        )
        preset = load_preset(preset_dir)

        self.assertEqual(resolve_base_system_prompt(None), DEFAULT_SYSTEM_PROMPT)
        self.assertEqual(resolve_base_system_prompt(preset), "CUSTOM_BASE")
        self.assertEqual(
            load_preset_agents_instructions(self.workspace, self.global_dir, preset=preset),
            "",
        )
        full_agents = load_preset_agents_instructions(self.workspace, self.global_dir, preset=None)
        self.assertIn("GLOBAL_RULES", full_agents)
        self.assertIn("WS_RULES", full_agents)

    def test_layered_context_discovery_and_provider_summaries(self):
        """Invariant: skills, commands, subagents, and active provider summaries respect scope flags."""
        _write(
            self.global_dir / "skills" / "gskill" / "SKILL.md",
            "---\ndescription: Global skill\n---\nBody\n",
        )
        _write(
            self.workspace / ".microharness" / "skills" / "pskill" / "SKILL.md",
            "---\ndescription: Project skill\n---\nBody\n",
        )
        _write(self.global_dir / "commands" / "gcmd.md", "Global cmd")
        _write(self.workspace / ".microharness" / "commands" / "pcmd.md", "Project cmd")
        _write(self.workspace / ".microharness" / "agents" / "custom.md", "Custom subagent")

        preset_dir = self.tmp / "preset-scoped"
        _write(
            preset_dir / "agent.md",
            "---\nname: Scoped\ninherit_global: false\ninherit_project: false\ninclude_builtin_subagents: false\n---\n",
        )
        _write(
            preset_dir / "skills" / "prskill" / "SKILL.md",
            "---\ndescription: Preset skill\n---\nBody\n",
        )
        _write(preset_dir / "commands" / "prcmd.md", "Preset cmd")
        _write(preset_dir / "agents" / "pragent.md", "Preset subagent")
        preset = load_preset(preset_dir)

        self.assertEqual(
            set(discover_context_skills(self.workspace, self.global_dir, preset=preset).keys()),
            {"prskill"},
        )
        self.assertEqual(
            set(discover_context_commands(self.workspace, self.global_dir, preset=preset).keys()),
            {"prcmd"},
        )
        self.assertEqual(
            set(discover_context_subagents(self.workspace, self.global_dir, preset=preset).keys()),
            {"pragent"},
        )

        env = Environment(workspace_dir=self.workspace, logs_dir=self.logs_dir)
        registry = ToolRegistry(env=env)
        read_tool = ReadFileTool(env)
        registry.register(read_tool)

        class _InactiveProvider:
            name = "inactive"

            def startup(self, env):
                return None

            def get_tools(self):
                return []

            def prompt_summary(self):
                return "SHOULD_NOT_APPEAR"

            def teardown(self):
                return None

        class _ActiveProvider:
            name = "active"

            def startup(self, env):
                return None

            def get_tools(self):
                return [read_tool]

            def prompt_summary(self):
                return "  Active summary  "

            def teardown(self):
                return None

        class _DeferredDummyTool:
            name = "hidden_tool"
            description = "Hidden"
            parameters = {"type": "object", "properties": {}}
            parallel_safe = True
            modifies_files = False

            def execute(self, **kwargs):
                return 0, "ok"

        self.assertEqual(
            collect_provider_prompt_summaries([_InactiveProvider(), _ActiveProvider()], registry),
            ["Active summary"],
        )
        registry.register(_DeferredDummyTool(), deferred=True)
        # Without tool_search registered, no deferred summary hint is appended.
        self.assertEqual(
            collect_provider_prompt_summaries([_ActiveProvider()], registry),
            ["Active summary"],
        )
        registry.register(ToolSearchTool(registry))
        summaries = collect_provider_prompt_summaries([_ActiveProvider()], registry)
        self.assertEqual(len(summaries), 2)
        self.assertIn("Deferred tools available (1 tools hidden", summaries[1])
        self.assertIn("activate matching tools", summaries[1])

        registry.register(ToolCallTool(registry))
        static_summaries = collect_provider_prompt_summaries([_ActiveProvider()], registry)
        self.assertEqual(len(static_summaries), 2)
        self.assertIn("use `tool_search` to inspect schemas and `tool_call`", static_summaries[1])

        registry.register(ToolSearchTool(registry, keep_schemas_static=False))
        dyn_summaries = collect_provider_prompt_summaries([_ActiveProvider()], registry)
        self.assertEqual(len(dyn_summaries), 2)
        self.assertIn("activate matching tools", dyn_summaries[1])

        prompt = assemble_harness_system_prompt(
            workspace=self.workspace,
            config_ws=self.workspace,
            base_prompt="BASE_SYS",
            tool_registry=registry,
            sandboxed=True,
            global_dir=self.global_dir,
            preset=None,
            include_tool_docs=False,
            require_finish_tool=True,
            agents_instructions="",
            skills_index="SKILLS_IDX",
            provider_summaries=summaries,
        )
        self.assertIn("BASE_SYS", prompt)
        self.assertIn("SKILLS_IDX", prompt)
        self.assertIn("Active summary", prompt)
        self.assertNotIn("subagent", prompt.lower())


if __name__ == "__main__":
    unittest.main()
