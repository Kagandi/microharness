import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from core.commands import Command, discover_commands, expand_command
from core.environment import Environment
from core.evaluator import FileContentEvaluator
from core.harness import (
    Harness,
    load_global_config,
    load_project_config,
)
from core.loop import AgentLoop
from core.memory import Memory
from core.model import MockModel
from core.prompts import TOOL_CATALOGUE_ANCHOR
from core.tools import EditFileTool, ToolRegistry, WriteFileTool
from core.types import Message, Task, ToolCall


class TestHarnessIntegration(unittest.TestCase):
    def setUp(self):
        self.runs_dir = tempfile.mkdtemp()

    def test_full_successful_run_and_trace_integrity(self):
        script = [
            (
                "Writing file",
                [
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={"path": "answer.txt", "content": "42"},
                    )
                ],
            ),
            ("Done", []),
        ]
        model = MockModel(script)
        evaluator = FileContentEvaluator(file_path="answer.txt", must_contain=["42"])

        harness = Harness(
            model=model,
            evaluator=evaluator,
            runs_dir=self.runs_dir,
            verbose=False,
        )

        task = Task(
            id="write_answer",
            instruction="Write 42 to answer.txt",
            max_steps=5,
        )

        result = harness.run(task)

        # Strict outcome invariants
        self.assertTrue(result.passed)
        self.assertEqual(result.score, 1.0)
        self.assertEqual(result.finish_reason, "completed")
        self.assertEqual(result.total_steps, 2)

        # Deep trace integrity check
        json_trace = Path(result.trace_path)
        self.assertTrue(json_trace.exists())
        data = json.loads(json_trace.read_text(encoding="utf-8"))

        self.assertEqual(data["task"]["id"], "write_answer")
        self.assertEqual(data["finish_reason"], "completed")
        self.assertEqual(data["eval_result"]["passed"], True)
        self.assertEqual(len(data["steps"]), 2)

        # Step 1 must have the tool call and observation
        step1 = data["steps"][0]
        self.assertEqual(step1["step_index"], 1)
        self.assertEqual(step1["model_response"]["tool_calls"][0]["name"], "write_file")
        self.assertEqual(step1["tool_results"][0]["call_id"], "c1")
        self.assertEqual(step1["tool_results"][0]["exit_code"], 0)

        # Markdown trace check
        md_trace = json_trace.parent / "trace.md"
        self.assertTrue(md_trace.exists())
        md_content = md_trace.read_text(encoding="utf-8")
        self.assertIn("# Run Trace: Task write_answer", md_content)
        self.assertIn("write_file", md_content)

    def test_max_steps_strictly_halts_execution(self):
        # Model that would loop 10 times
        infinite_script = [
            (
                f"Looping step {i}",
                [ToolCall(id=f"c{i}", name="bash", arguments={"command": "echo loop"})],
            )
            for i in range(10)
        ]
        model = MockModel(infinite_script)

        # Hard guardrail at 3 steps
        harness = Harness(model=model, runs_dir=self.runs_dir, verbose=False)
        task = Task(id="infinite_task", instruction="Never stops", max_steps=3)

        result = harness.run(task)

        # Strict guardrail assertions
        self.assertEqual(result.finish_reason, "max_steps_exceeded")
        self.assertEqual(result.total_steps, 3)
        self.assertFalse(result.passed)

    def test_timeout_guardrail_strictly_halts_execution(self):
        # A model that causes time to elapse beyond timeout_seconds
        class SlowModel:
            def generate(self, messages, tools):
                time.sleep(0.15)
                return "Still working", [
                    ToolCall(id="s1", name="bash", arguments={"command": "echo tick"})
                ]

        harness = Harness(model=SlowModel(), runs_dir=self.runs_dir, verbose=False)
        # Timeout is 0.1s; step 1 takes 0.15s, so step 2 must trigger timeout
        task = Task(id="slow_task", instruction="Slow execution", timeout_seconds=0.1, max_steps=10)

        result = harness.run(task)

        # Strict: must be timeout, NOT completed or max_steps_exceeded
        self.assertEqual(result.finish_reason, "timeout")
        self.assertFalse(result.passed)

    def test_unhandled_model_crash_is_trapped_safely(self):
        class ExplodingModel:
            def generate(self, messages, tools):
                raise ConnectionResetError("Remote model socket terminated abruptly")

        harness = Harness(
            model=ExplodingModel(),
            runs_dir=self.runs_dir,
            verbose=False,
            max_step_retries=1,
            step_retry_delay=0.001,
        )
        task = Task(id="crash_task", instruction="Will crash", max_steps=5)

        # Invariant: Harness does not raise unhandled exception; records error cleanly
        result = harness.run(task)
        self.assertEqual(result.finish_reason, "error")
        self.assertFalse(result.passed)
        self.assertTrue(Path(result.trace_path).exists())

    def test_transient_step_error_retries_and_succeeds(self):
        class TransientFailModel:
            def __init__(self):
                self.calls = 0

            def generate(self, messages, tools):
                self.calls += 1
                if self.calls == 1:
                    raise ConnectionResetError("Transient network glitch")
                return "Successfully recovered after retry.", []

        model = TransientFailModel()
        harness = Harness(
            model=model,
            runs_dir=self.runs_dir,
            verbose=False,
            max_step_retries=2,
            step_retry_delay=0.001,
        )
        task = Task(id="retry_task", instruction="Fix network", max_steps=5)

        result = harness.run(task)
        self.assertEqual(result.finish_reason, "completed")
        self.assertEqual(model.calls, 2)

    def test_interactive_multi_turn_session(self):
        # Scripted model that handles 2 interactive turns:
        # Turn 1: writes step1.txt, then yields text
        # Turn 2: writes step2.txt, then yields text
        script = [
            (
                "Writing step 1",
                [
                    ToolCall(
                        id="t1",
                        name="write_file",
                        arguments={"path": "step1.txt", "content": "hello 1"},
                    )
                ],
            ),
            ("Finished turn 1.", []),
            (
                "Writing step 2",
                [
                    ToolCall(
                        id="t2",
                        name="write_file",
                        arguments={"path": "step2.txt", "content": "hello 2"},
                    )
                ],
            ),
            ("Finished turn 2.", []),
        ]
        model = MockModel(script)
        harness = Harness(model=model, runs_dir=self.runs_dir, verbose=False)

        # Mock user typing slash commands, follow-up, and then '/exit'
        def mock_tui_run(tui_instance, on_user_submit, initial_instruction=None):
            if initial_instruction:
                on_user_submit(initial_instruction)
            for user_input in ["/status", "/help", "/compact", "Now do step 2", "/status", "/exit"]:
                on_user_submit(user_input)

        with patch("core.tui.CursesTUI.run", mock_tui_run):
            harness.run_tui(initial_instruction="Start step 1")

        # Invariant: Files from both turns exist in the same workspace!
        latest_run = max(Path(self.runs_dir).glob("interactive_session_*"))
        workspace = latest_run / "workspace"
        self.assertTrue((workspace / "step1.txt").exists())
        self.assertTrue((workspace / "step2.txt").exists())
        self.assertEqual((workspace / "step1.txt").read_text(), "hello 1")
        self.assertEqual((workspace / "step2.txt").read_text(), "hello 2")

        # Invariant: Trace captured all turns across the session
        trace_json = latest_run / "trace.json"
        self.assertTrue(trace_json.exists())
        trace_data = json.loads(trace_json.read_text(encoding="utf-8"))
        self.assertEqual(trace_data["finish_reason"], "session_ended")
        self.assertEqual(len(trace_data["steps"]), 4)

    def test_existing_project_directory_mode(self):
        # Simulate a developer's existing project folder
        project_dir = Path(tempfile.mkdtemp(prefix="my_existing_project_"))
        (project_dir / "app.py").write_text("def run():\n    return 'v1'\n")

        # Harness configured with workspace_dir pointing to the existing project
        script = [
            (
                "Inspecting app.py",
                [ToolCall(id="t1", name="read_file", arguments={"path": "app.py"})],
            ),
            (
                "Upgrading app.py",
                [
                    ToolCall(
                        id="t2",
                        name="write_file",
                        arguments={"path": "app.py", "content": "def run():\n    return 'v2'\n"},
                    )
                ],
            ),
            ("Done upgrading.", []),
        ]
        model = MockModel(script)
        harness = Harness(
            model=model, workspace_dir=project_dir, runs_dir=self.runs_dir, verbose=False
        )

        task = Task(id="upgrade_task", instruction="Upgrade app.py from v1 to v2")
        result = harness.run(task)

        self.assertTrue(result.passed)
        # Invariant: The actual project file was upgraded in-place!
        self.assertEqual((project_dir / "app.py").read_text(), "def run():\n    return 'v2'\n")

    def test_agents_md_and_skills_progressive_disclosure(self):
        project_dir = Path(tempfile.mkdtemp(prefix="project_with_skills_"))
        # 1. Project instructions
        (project_dir / "AGENTS.md").write_text(
            "Always format with ruff and follow standard conventions.\n"
        )

        # 2. Skill folder with SKILL.md
        skill_dir = project_dir / "skills" / "deploy-tool"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "# Deploy Workflow\nDetailed multi-step deployment commands and token rules.\n"
        )

        # Model captures the messages sent to it
        captured_prompts: list[list[Message]] = []

        class RecordingModel:
            def generate(self, messages, tools):
                captured_prompts.append(list(messages))
                # Agent uses read_file to inspect the skill on-demand
                if len(captured_prompts) == 1:
                    return "Need skill info", [
                        ToolCall(
                            id="s1",
                            name="read_file",
                            arguments={"path": "skills/deploy-tool/SKILL.md"},
                        )
                    ]
                return "Finished task using skill", []

        harness = Harness(
            model=RecordingModel(), workspace_dir=project_dir, runs_dir=self.runs_dir, verbose=False
        )
        task = Task(id="skill_task", instruction="Deploy the app")
        result = harness.run(task)

        self.assertTrue(result.passed)

        # Inspect the system prompt in the first step
        system_prompt = captured_prompts[0][0].content

        # Invariant 1: AGENTS.md instructions are injected
        self.assertIn("Always format with ruff", system_prompt)

        # Invariant 2: Progressive disclosure indexed the skill without dumping the entire file body
        self.assertIn("deploy-tool: Deploy Workflow", system_prompt)
        self.assertIn("read `skills/deploy-tool/SKILL.md`", system_prompt)
        # The full internal body of the skill was NOT dumped into the system prompt!
        self.assertNotIn("Detailed multi-step deployment commands and token rules", system_prompt)

        # Invariant 3: The agent was able to read the full skill on demand using read_file
        trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
        step1_tool_output = trace_data["steps"][0]["tool_results"][0]["output"]
        self.assertIn("Detailed multi-step deployment commands", step1_tool_output)

    def test_global_and_project_cascading_and_shadowing(self):
        # 1. Setup mock global dir (~/.microharness)
        global_dir = Path(tempfile.mkdtemp(prefix="global_harness_")).resolve()
        (global_dir / "AGENTS.md").write_text(
            "GLOBAL RULE: Always write explicit type annotations.\n"
        )

        global_skill1 = global_dir / "skills" / "shared-tool"
        global_skill1.mkdir(parents=True)
        (global_skill1 / "SKILL.md").write_text("# Shared Tool\nGlobal shared tool instructions.\n")

        global_skill2 = global_dir / "skills" / "common-tool"
        global_skill2.mkdir(parents=True)
        (global_skill2 / "SKILL.md").write_text(
            "# Common Tool Global\nGlobal version that must be shadowed.\n"
        )

        # 2. Setup project dir
        project_dir = Path(tempfile.mkdtemp(prefix="project_dir_")).resolve()
        (project_dir / "AGENTS.md").write_text("PROJECT RULE: Target Python 3.11+ strictly.\n")

        project_skill = project_dir / "skills" / "common-tool"
        project_skill.mkdir(parents=True)
        (project_skill / "SKILL.md").write_text(
            "# Common Tool Project\nProject specialized override.\n"
        )

        captured_prompts: list[list[Message]] = []

        class MultiTurnModel:
            def generate(self, messages, tools):
                captured_prompts.append(list(messages))
                turn = len(captured_prompts)
                if turn == 1:
                    # Agent reads the global skill via absolute path
                    return "Read global skill", [
                        ToolCall(
                            id="g1",
                            name="read_file",
                            arguments={"path": str(global_skill1 / "SKILL.md")},
                        )
                    ]
                elif turn == 2:
                    # Agent reads the shadowed project skill via relative path
                    return "Read project skill", [
                        ToolCall(
                            id="g2",
                            name="read_file",
                            arguments={"path": "skills/common-tool/SKILL.md"},
                        )
                    ]
                elif turn == 3:
                    # Negative security test: Agent attempts to write into global dir (must fail)
                    return "Attempt write to global", [
                        ToolCall(
                            id="g3",
                            name="write_file",
                            arguments={"path": str(global_dir / "pwn.txt"), "content": "evil"},
                        )
                    ]
                return "All steps completed.", []

        harness = Harness(
            model=MultiTurnModel(),
            workspace_dir=project_dir,
            global_dir=global_dir,
            runs_dir=self.runs_dir,
            verbose=False,
        )

        task = Task(
            id="cascade_task",
            instruction="Execute tools following global and project rules",
            max_steps=5,
        )
        result = harness.run(task)

        self.assertTrue(result.passed)
        self.assertEqual(result.total_steps, 4)

        # Invariant 1: System prompt cascading order: Global baseline first, Project local second
        system_prompt = captured_prompts[0][0].content
        global_idx = system_prompt.find("Global User Instructions (~/.microharness/AGENTS.md)")
        project_idx = system_prompt.find("Project Instructions (AGENTS.md)")
        self.assertGreater(global_idx, -1)
        self.assertGreater(project_idx, -1)
        self.assertLess(global_idx, project_idx)  # Global comes before project
        self.assertIn("GLOBAL RULE: Always write explicit type annotations.", system_prompt)
        self.assertIn("PROJECT RULE: Target Python 3.11+ strictly.", system_prompt)

        # Invariant 2: Progressive disclosure skill index & shadowing
        self.assertIn("[global] shared-tool: Shared Tool", system_prompt)
        self.assertIn(f"read `{global_skill1 / 'SKILL.md'}`", system_prompt)
        # Project version shadows global version:
        self.assertIn("[project] common-tool: Common Tool Project", system_prompt)
        self.assertNotIn("Common Tool Global", system_prompt)
        self.assertIn("read `skills/common-tool/SKILL.md`", system_prompt)

        # Invariant 3: Global skill read succeeded
        trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
        step1_out = trace_data["steps"][0]["tool_results"][0]["output"]
        self.assertIn("Global shared tool instructions", step1_out)

        # Invariant 4: Project skill read succeeded
        step2_out = trace_data["steps"][1]["tool_results"][0]["output"]
        self.assertIn("Project specialized override", step2_out)

        # Invariant 5: Negative security check - write to global dir was rejected with PermissionError
        step3_res = trace_data["steps"][2]["tool_results"][0]
        self.assertEqual(step3_res["exit_code"], 1)
        self.assertIn("Access denied", step3_res["output"])
        self.assertFalse((global_dir / "pwn.txt").exists())

    def test_edit_file_in_task_execution(self):
        project_dir = Path(tempfile.mkdtemp(prefix="edit_task_")).resolve()
        initial_code = (
            "def add(x, y):\n"
            "    return x + y\n\n"
            "def multiply(x, y):\n"
            "    # BUG: addition instead of multiplication\n"
            "    return x + y\n"
        )
        (project_dir / "math_lib.py").write_text(initial_code, encoding="utf-8")

        script = [
            (
                "Fixing multiplication bug using targeted edit",
                [
                    ToolCall(
                        id="e1",
                        name="edit_file",
                        arguments={
                            "path": "math_lib.py",
                            "old_str": "    return x + y\n",
                            "new_str": "    return x * y\n",
                        },
                    )
                ],
            ),
            (
                "First replacement had ambiguity, let's include surrounding context line",
                [
                    ToolCall(
                        id="e2",
                        name="edit_file",
                        arguments={
                            "path": "math_lib.py",
                            "old_str": "def multiply(x, y):\n    # BUG: addition instead of multiplication\n    return x + y\n",
                            "new_str": "def multiply(x, y):\n    return x * y\n",
                        },
                    )
                ],
            ),
            ("Done with fix.", []),
        ]
        model = MockModel(script)
        harness = Harness(
            model=model, workspace_dir=project_dir, runs_dir=self.runs_dir, verbose=False
        )

        task = Task(id="fix_math", instruction="Fix multiply in math_lib.py", max_steps=5)
        result = harness.run(task)

        self.assertTrue(result.passed)
        fixed_content = (project_dir / "math_lib.py").read_text(encoding="utf-8")
        self.assertIn("def multiply(x, y):\n    return x * y", fixed_content)
        self.assertIn("def add(x, y):\n    return x + y", fixed_content)

        # Check trace: step 1 failed due to multiple occurrences ("must be unique"), step 2 succeeded
        trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
        step1_res = trace_data["steps"][0]["tool_results"][0]
        self.assertEqual(step1_res["exit_code"], 1)
        self.assertIn("must be unique", step1_res["output"])

        step2_res = trace_data["steps"][1]["tool_results"][0]
        self.assertEqual(step2_res["exit_code"], 0)
        self.assertIn("Successfully replaced", step2_res["output"])

    def test_git_patch_export_when_working_in_git_repo(self):
        project_dir = Path(tempfile.mkdtemp(prefix="git_repo_")).resolve()
        # Initialize real git repo
        subprocess.run("git init", shell=True, cwd=project_dir, check=True, capture_output=True)
        subprocess.run("git config user.name 'Test'", shell=True, cwd=project_dir, check=True)
        subprocess.run(
            "git config user.email 'test@test.com'", shell=True, cwd=project_dir, check=True
        )
        (project_dir / "server.py").write_text("PORT = 8000\nDEBUG = False\n", encoding="utf-8")
        subprocess.run(
            "git add . && git commit -m 'Initial commit'",
            shell=True,
            cwd=project_dir,
            check=True,
            capture_output=True,
        )

        # Agent modifies server.py
        script = [
            (
                "Enabling debug",
                [
                    ToolCall(
                        id="c1",
                        name="edit_file",
                        arguments={
                            "path": "server.py",
                            "old_str": "DEBUG = False",
                            "new_str": "DEBUG = True",
                        },
                    )
                ],
            ),
            ("Finished change", []),
        ]
        model = MockModel(script)
        harness = Harness(
            model=model, workspace_dir=project_dir, runs_dir=self.runs_dir, verbose=False
        )

        task = Task(id="enable_debug", instruction="Enable debug mode")
        result = harness.run(task)

        self.assertTrue(result.passed)
        # Invariant 1: patch_path is generated and points to patch.diff
        self.assertIsNotNone(result.patch_path)
        patch_file = Path(result.patch_path)
        self.assertTrue(patch_file.exists())
        patch_content = patch_file.read_text(encoding="utf-8")
        self.assertIn("-DEBUG = False", patch_content)
        self.assertIn("+DEBUG = True", patch_content)

        # Invariant 2: trace.json records patch_diff
        trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
        self.assertIn("-DEBUG = False", trace_data["patch_diff"])

        # Invariant 3: trace.md renders git patch section
        md_content = (patch_file.parent / "trace.md").read_text(encoding="utf-8")
        self.assertIn("## Git Patch Diff", md_content)
        self.assertIn("+DEBUG = True", md_content)

    def test_custom_tools_dynamically_reflected_in_system_prompt(self):
        project_dir = Path(tempfile.mkdtemp(prefix="custom_tools_")).resolve()

        class CustomSearchTool:
            name = "custom_search"
            description = "Search our proprietary internal documentation."
            parameters = {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            }

            def execute(self, **kwargs):
                return 0, "found docs"

        captured_prompts: list[list[Message]] = []

        class RecordingModel:
            def generate(self, messages, tools):
                captured_prompts.append(list(messages))
                return "All set", []

        harness = Harness(
            model=RecordingModel(),
            workspace_dir=project_dir,
            tools=[CustomSearchTool()],
            runs_dir=self.runs_dir,
            verbose=False,
        )

        task = Task(id="custom_task", instruction="Search docs")
        result = harness.run(task)

        self.assertTrue(result.passed)
        # Invariant: The custom tool is dynamically formatted into the system prompt
        system_prompt = captured_prompts[0][0].content
        self.assertIn(
            "custom_search(query: string): Search our proprietary internal documentation.",
            system_prompt,
        )

    def test_custom_commands_discovery_and_shadowing(self):
        global_dir = Path(tempfile.mkdtemp(prefix="global_cmds_")).resolve()
        project_dir = Path(tempfile.mkdtemp(prefix="project_cmds_")).resolve()

        # Global command
        (global_dir / "commands").mkdir(parents=True)
        (global_dir / "commands" / "explain.md").write_text(
            "# Explain codebase\nExplain the architecture of $ARGUMENTS", encoding="utf-8"
        )
        (global_dir / "commands" / "review.md").write_text(
            "# Global Review\nOld global review template", encoding="utf-8"
        )

        # Project command (shadows review.md)
        (project_dir / "commands").mkdir(parents=True)
        (project_dir / "commands" / "review.md").write_text(
            "# Project Review\nProject specialized review for $ARGUMENTS", encoding="utf-8"
        )
        (project_dir / "commands" / "test-all.md").write_text(
            "# Run All Tests\nExecute full test suite", encoding="utf-8"
        )

        cmds = discover_commands(workspace=project_dir, global_dir=global_dir)

        # Invariant 1: explain is discovered from global scope
        self.assertIn("explain", cmds)
        self.assertEqual(cmds["explain"].description, "Explain codebase")
        self.assertEqual(cmds["explain"].scope, "global")

        # Invariant 2: test-all is discovered from project scope
        self.assertIn("test-all", cmds)
        self.assertEqual(cmds["test-all"].description, "Run All Tests")
        self.assertEqual(cmds["test-all"].scope, "project")

        # Invariant 3: project review shadows global review
        self.assertIn("review", cmds)
        self.assertEqual(cmds["review"].description, "Project Review")
        self.assertEqual(cmds["review"].scope, "project")
        self.assertIn("Project specialized review", cmds["review"].template)
        self.assertNotIn("Old global review", cmds["review"].template)

    def test_expand_command_placeholders(self):
        # 1. $ARGUMENTS substitution
        t1 = "Review changes in $ARGUMENTS carefully."
        self.assertEqual(expand_command(t1, "auth.py"), "Review changes in auth.py carefully.")

        # 2. {args} substitution
        t2 = "Run test suite on {args}."
        self.assertEqual(
            expand_command(t2, "tests/test_harness.py"), "Run test suite on tests/test_harness.py."
        )

        # 3. Trailing append when no placeholder is present
        t3 = "Run all benchmarks."
        self.assertEqual(
            expand_command(t3, "--quick"),
            "Run all benchmarks.\n\nAdditional Arguments / Target:\n--quick",
        )

        # 4. Empty arguments returns trimmed template
        self.assertEqual(expand_command(t3, "   "), "Run all benchmarks.")

    def test_custom_command_execution_in_batch_mode(self):
        project_dir = Path(tempfile.mkdtemp(prefix="batch_cmd_")).resolve()
        (project_dir / "commands").mkdir(parents=True)
        (project_dir / "commands" / "lint.md").write_text(
            "# Lint code\nRun linter on $ARGUMENTS and fix issues.", encoding="utf-8"
        )

        captured_prompts: list[list[Message]] = []

        class RecordingModel:
            def generate(self, messages, tools):
                captured_prompts.append(list(messages))
                return "Linting complete.", []

        harness = Harness(
            model=RecordingModel(),
            workspace_dir=project_dir,
            runs_dir=self.runs_dir,
            verbose=False,
        )

        # Initial instruction invokes custom command /lint core/
        task = Task(id="run_lint_cmd", instruction="/lint core/")
        result = harness.run(task)

        self.assertTrue(result.passed)
        # Invariant: Prompt sent to model had /lint expanded with template and argument
        user_prompt = captured_prompts[0][1].content
        self.assertIn("Run linter on core/ and fix issues.", user_prompt)
        self.assertNotIn("/lint core/", user_prompt)

    def test_custom_command_in_interactive_mode(self):
        project_dir = Path(tempfile.mkdtemp(prefix="interactive_cmd_")).resolve()
        (project_dir / "commands").mkdir(parents=True)
        (project_dir / "commands" / "audit.md").write_text(
            "# Audit Security\nPerform security audit on target: $ARGUMENTS", encoding="utf-8"
        )

        captured_prompts: list[list[Message]] = []

        class RecordingModel:
            def generate(self, messages, tools):
                captured_prompts.append(list(messages))
                return "Audit report generated.", []

        harness = Harness(
            model=RecordingModel(),
            workspace_dir=project_dir,
            runs_dir=self.runs_dir,
            verbose=False,
        )

        # Mock interactive inputs: /help, custom command /audit api.py, then /exit
        def mock_tui_run(tui_instance, on_user_submit, initial_instruction=None):
            if initial_instruction:
                on_user_submit(initial_instruction)
            for user_input in ["/help", "/audit api.py", "/exit"]:
                on_user_submit(user_input)

        with patch("core.tui.CursesTUI.run", mock_tui_run):
            harness.run_tui(initial_instruction="Initial prompt")

        # Turn 1: Initial prompt
        # Turn 2: /audit api.py expanded
        self.assertEqual(len(captured_prompts), 2)
        turn2_user_prompt = captured_prompts[1][-1].content
        self.assertIn("Perform security audit on target: api.py", turn2_user_prompt)

    def test_load_global_config_scenarios(self):
        global_dir = Path(tempfile.mkdtemp(prefix="global_cfg_test_"))

        # 1. Missing config.json -> returns {}
        self.assertEqual(load_global_config(global_dir), {})

        # 2. None directory -> returns {}
        self.assertEqual(load_global_config(None), {})

        # 3. Valid config.json
        cfg_path = global_dir / "config.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "endpoint": "https://api.openai.com/v1",
                    "model": "gpt-4o",
                    "max_context_tokens": 24000,
                    "trigger_ratio": 0.85,
                    "sandbox": True,
                }
            ),
            encoding="utf-8",
        )
        loaded = load_global_config(global_dir)
        self.assertEqual(loaded["model"], "gpt-4o")
        self.assertEqual(loaded["endpoint"], "https://api.openai.com/v1")
        self.assertEqual(loaded["max_context_tokens"], 24000)
        self.assertEqual(loaded["trigger_ratio"], 0.85)
        self.assertTrue(loaded["sandbox"])

        # 4. Corrupted config.json -> returns {} gracefully without crashing
        cfg_path.write_text("{malformed_json: true,", encoding="utf-8")
        self.assertEqual(load_global_config(global_dir), {})

    def test_harness_inherits_and_overrides_global_config(self):
        global_dir = Path(tempfile.mkdtemp(prefix="harness_cfg_test_"))
        cfg_path = global_dir / "config.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "max_context_tokens": 16000,
                    "trigger_ratio": 0.75,
                    "max_tool_tokens": 1500,
                    "sandbox": True,
                }
            ),
            encoding="utf-8",
        )

        # Harness with defaults inheriting from config.json
        h1 = Harness(
            model=MockModel([]),
            global_dir=global_dir,
            runs_dir=self.runs_dir,
            verbose=False,
        )
        self.assertEqual(h1.max_context_tokens, 16000)
        self.assertEqual(h1.trigger_ratio, 0.75)
        self.assertEqual(h1.max_tool_tokens, 1500)
        self.assertTrue(h1.sandbox)

        # Harness with explicit overrides taking precedence over config.json
        h2 = Harness(
            model=MockModel([]),
            global_dir=global_dir,
            max_context_tokens=32000,
            trigger_ratio=0.90,
            sandbox=False,
            runs_dir=self.runs_dir,
            verbose=False,
        )
        self.assertEqual(h2.max_context_tokens, 32000)
        self.assertEqual(h2.trigger_ratio, 0.90)
        self.assertFalse(h2.sandbox)

    def test_agent_loop_records_modified_files_in_memory(self):
        ws_dir = Path(self.runs_dir) / "test_loop_ws"
        ws_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = Path(self.runs_dir) / "test_loop_logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        env = Environment(
            workspace_dir=ws_dir,
            logs_dir=logs_dir,
            cleanup_on_teardown=False,
        )
        registry = ToolRegistry(env=env)
        registry.register(WriteFileTool(env))
        registry.register(EditFileTool(env))

        # Memory with small context to trigger compaction easily
        memory = Memory(
            system_prompt="SYS",
            user_prompt="TASK",
            max_context_tokens=30,
            keep_recent_turns=1,
        )
        script = [
            (
                "Step 1: Write file",
                [
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={"path": "code.py", "content": "x = 1\n"},
                    )
                ],
            ),
            (
                "Step 2: Negative failure case - edit non-existent text",
                [
                    ToolCall(
                        id="c2",
                        name="edit_file",
                        arguments={
                            "path": "unmodified.py",
                            "old_str": "non_existent",
                            "new_str": "val",
                        },
                    )
                ],
            ),
            (
                "Step 3: Edit file successfully",
                [
                    ToolCall(
                        id="c3",
                        name="edit_file",
                        arguments={
                            "path": "code.py",
                            "old_str": "x = 1",
                            "new_str": "x = 2",
                        },
                    )
                ],
            ),
            ("Step 4: Done", []),
        ]
        model = MockModel(script)
        loop = AgentLoop(model=model, memory=memory, tools=registry)

        # Step 1: write_file succeeds
        finished, trace1 = loop.step(1)
        self.assertFalse(finished)
        self.assertEqual(memory.modified_files, {"code.py"})

        # Step 2: edit_file fails (exit code 1) -> unmodified.py MUST NOT be recorded
        finished, trace2 = loop.step(2)
        self.assertFalse(finished)
        self.assertEqual(trace2.tool_results[0]["exit_code"], 1)
        self.assertEqual(memory.modified_files, {"code.py"})
        self.assertNotIn("unmodified.py", memory.modified_files)

        # Step 3: edit_file succeeds -> code.py recorded
        finished, trace3 = loop.step(3)
        self.assertFalse(finished)
        self.assertEqual(memory.modified_files, {"code.py"})

        # Step 4: final answer -> finishes
        finished, trace4 = loop.step(4)
        self.assertTrue(finished)

    def test_dot_microharness_full_project_namespace(self):
        """Invariant: .microharness/ provides a unified project namespace for config, agents, skills, and commands."""
        project_dir = Path(tempfile.mkdtemp(prefix="project_dot_mh_")).resolve()
        dot_mh = project_dir / ".microharness"
        dot_mh.mkdir(parents=True)

        # 1. Project config (.microharness/config.json)
        (dot_mh / "config.json").write_text(
            json.dumps({"max_context_tokens": 12345, "trigger_ratio": 0.75, "sandbox": False}),
            encoding="utf-8",
        )
        loaded_cfg = load_project_config(project_dir)
        self.assertEqual(loaded_cfg["max_context_tokens"], 12345)
        self.assertEqual(loaded_cfg["trigger_ratio"], 0.75)

        # 2. Project instructions (.microharness/AGENTS.md)
        (dot_mh / "AGENTS.md").write_text(
            "Project rule: Use strictly typed dataclasses only.\n", encoding="utf-8"
        )

        # 3. Project skill (.microharness/skills/lint/SKILL.md)
        skill_dir = dot_mh / "skills" / "lint-check"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "# Automated Lint Checker\nRun ruff and check all types.\n", encoding="utf-8"
        )

        # 4. Project command (.microharness/commands/test.md)
        cmd_dir = dot_mh / "commands"
        cmd_dir.mkdir(parents=True)
        (cmd_dir / "test.md").write_text(
            "# Run Tests Fast\npytest -k $ARGUMENTS\n", encoding="utf-8"
        )

        # Model captures the prompt and reads the skill via read_file
        captured_prompts: list[list[Message]] = []

        class RecordingModel:
            def generate(self, messages, tools):
                captured_prompts.append(list(messages))
                if len(captured_prompts) == 1:
                    return "Checking lint skill", [
                        ToolCall(
                            id="s1",
                            name="read_file",
                            arguments={"path": ".microharness/skills/lint-check/SKILL.md"},
                        )
                    ]
                return "All good", []

        harness = Harness(
            model=RecordingModel(),
            workspace_dir=project_dir,
            runs_dir=self.runs_dir,
            verbose=False,
        )

        # Verify harness merged config
        self.assertEqual(harness.max_context_tokens, 12345)
        self.assertEqual(harness.trigger_ratio, 0.75)

        # Run task
        task = Task(id="test_dot_mh", instruction="Check code quality")
        result = harness.run(task)
        self.assertTrue(result.passed)

        # Invariants:
        # Prompt contains .microharness/AGENTS.md rule
        system_prompt = captured_prompts[0][0].content
        self.assertIn("Project rule: Use strictly typed dataclasses only.", system_prompt)

        # Prompt indexes .microharness/skills/lint-check/SKILL.md
        self.assertIn("lint-check: Automated Lint Checker", system_prompt)
        self.assertIn("read `.microharness/skills/lint-check/SKILL.md`", system_prompt)

        # Agent read the skill file without permission error
        trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
        skill_content = trace_data["steps"][0]["tool_results"][0]["output"]
        self.assertIn("Run ruff and check all types.", skill_content)

        # Verify commands discovery includes .microharness/commands
        cmds = discover_commands(workspace=project_dir)
        self.assertIn("test", cmds)
        self.assertEqual(cmds["test"].description, "Run Tests Fast")
        self.assertEqual(cmds["test"].scope, "project")

    def test_runs_dir_precedence_and_global_default(self):
        """Invariant: runs_dir defaults to global_dir / 'runs' unless overridden by config or argument."""
        global_dir = Path(tempfile.mkdtemp(prefix="global_runs_")).resolve()
        project_dir = Path(tempfile.mkdtemp(prefix="project_runs_")).resolve()

        # 1. Default fallback: global_dir / "runs"
        h1 = Harness(
            model=MockModel([]), workspace_dir=project_dir, global_dir=global_dir, verbose=False
        )
        self.assertEqual(h1.runs_dir, (global_dir / "runs").resolve())

        # 2. Config override: .microharness/config.json specifying "runs_dir"
        custom_runs = Path(tempfile.mkdtemp(prefix="custom_runs_")).resolve()
        dot_mh = project_dir / ".microharness"
        dot_mh.mkdir(parents=True, exist_ok=True)
        (dot_mh / "config.json").write_text(
            json.dumps({"runs_dir": str(custom_runs)}), encoding="utf-8"
        )

        h2 = Harness(
            model=MockModel([]), workspace_dir=project_dir, global_dir=global_dir, verbose=False
        )
        self.assertEqual(h2.runs_dir, custom_runs)

        # 3. Explicit argument override wins over config
        explicit_runs = Path(tempfile.mkdtemp(prefix="explicit_runs_")).resolve()
        h3 = Harness(
            model=MockModel([]),
            workspace_dir=project_dir,
            global_dir=global_dir,
            runs_dir=explicit_runs,
            verbose=False,
        )
        self.assertEqual(h3.runs_dir, explicit_runs)

    def test_harness_cache_ttl_on_the_fly_and_config(self):
        model = MockModel([], cache_ttl="5m")
        harness = Harness(
            model=model,
            runs_dir=self.runs_dir,
            cache_ttl="5m",
            verbose=False,
        )
        self.assertEqual(harness.cache_ttl, "5m")
        self.assertEqual(model.cache_ttl, "5m")

        # Switch to 1h on the fly
        res = harness.set_cache_ttl("1h")
        self.assertEqual(res, "1h")
        self.assertEqual(harness.cache_ttl, "1h")
        self.assertEqual(model.cache_ttl, "1h")

        # Switch to off on the fly
        res_off = harness.set_cache_ttl("off")
        self.assertIsNone(res_off)
        self.assertIsNone(harness.cache_ttl)
        self.assertIsNone(model.cache_ttl)

        stats = harness.get_cache_stats()
        self.assertIsNone(stats.get("cache_ttl"))

        # Config precedence
        project_dir = Path(tempfile.mkdtemp(prefix="project_cache_"))
        dot_mh = project_dir / ".microharness"
        dot_mh.mkdir(parents=True, exist_ok=True)
        (dot_mh / "config.json").write_text(json.dumps({"cache_ttl": "1h"}), encoding="utf-8")

        m2 = MockModel([])
        h2 = Harness(model=m2, workspace_dir=project_dir, runs_dir=self.runs_dir, verbose=False)
        self.assertEqual(h2.cache_ttl, "1h")
        self.assertEqual(m2.cache_ttl, "1h")

    def test_harness_docker_sandboxing_integration(self):
        from core.environment import is_docker_available

        if not is_docker_available():
            self.skipTest("Docker is not available.")

        script = [
            (
                "Running in container",
                [
                    ToolCall(
                        id="c1",
                        name="bash",
                        arguments={"command": "uname -s > os_info.txt"},
                    )
                ],
            ),
            ("Done", []),
        ]
        model = MockModel(script)
        evaluator = FileContentEvaluator(file_path="os_info.txt", must_contain=["Linux"])

        harness = Harness(
            model=model,
            evaluator=evaluator,
            runs_dir=self.runs_dir,
            docker=True,
            docker_image="python:3.11",
            verbose=False,
        )

        task = Task(id="docker_task", instruction="Record OS name to os_info.txt", max_steps=5)
        result = harness.run(task)
        self.assertTrue(result.passed)
        self.assertEqual(result.score, 1.0)

    def test_skills_frontmatter_description_summary(self):
        from core.skills import discover_skills, render_skills_index

        workspace = Path(tempfile.mkdtemp(prefix="ws_frontmatter_"))
        skill_dir = workspace / ".microharness" / "skills" / "my-linter"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: my-linter\ndescription: Comprehensive code style checks\n---\n# Linter\nDetails...",
            encoding="utf-8",
        )

        index = render_skills_index(discover_skills(workspace, global_dir=None))
        self.assertIn("Comprehensive code style checks", index)
        self.assertNotIn(": --- (read", index)

    def test_log_spill_readable_with_custom_runs_dir(self):
        custom_runs = Path(tempfile.mkdtemp(prefix="custom_runs_"))
        harness = Harness(
            model=MockModel([("Done", [])]),
            sandbox=True,
            runs_dir=custom_runs,
            verbose=False,
        )

        # Exercise the real harness environment setup wiring
        env, tool_registry, _, _, _, run_dir = harness._setup_run(
            task_id="spill_wiring_test",
            system_prompt="",
            initial_instruction="test",
            initial_files={},
            force_sandbox=True,
        )

        # Create a simulated spilled log file in the harness-configured logs_dir
        spill_file = env.logs_dir / "step_1_bash_call1.log"
        spill_file.write_text("AAAA_TRUNCATED_LOG_OUTPUT", encoding="utf-8")

        # 1. POSITIVE ASSERTION: read_file dispatch succeeds because logs_dir is in allowed_reads
        read_call = ToolCall(
            id="read_spill",
            name="read_file",
            arguments={"path": str(spill_file)},
        )
        res = tool_registry.dispatch(read_call, step_index=2)
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(res.output, "   1 | AAAA_TRUNCATED_LOG_OUTPUT")

        # 2. NEGATIVE ASSERTION: Attempting to read another file outside logs_dir in custom_runs fails
        outside_file = custom_runs / "unauthorized.txt"
        outside_file.write_text("SECRET_RUNS_DATA", encoding="utf-8")
        unauth_call = ToolCall(
            id="read_outside",
            name="read_file",
            arguments={"path": str(outside_file)},
        )
        unauth_res = tool_registry.dispatch(unauth_call, step_index=3)
        self.assertEqual(unauth_res.exit_code, 1)
        self.assertIn("Access denied", unauth_res.output)

    def test_global_config_json_not_readable_by_agent(self):
        global_d = Path(tempfile.mkdtemp(prefix="secret_global_"))
        (global_d / "config.json").write_text('{"api_key": "sk-secret-12345"}', encoding="utf-8")

        harness = Harness(
            model=MockModel([("Done", [])]),
            global_dir=global_d,
            sandbox=True,
            runs_dir=self.runs_dir,
            verbose=False,
        )
        env, _, _, _, _, _ = harness._setup_run(
            task_id="leak_test",
            system_prompt="",
            initial_instruction="test",
            initial_files={},
            force_sandbox=True,
        )

        with self.assertRaises(PermissionError):
            env.read_file(str(global_d / "config.json"))

    def test_step_trace_tool_call_id_preserved(self):
        script = [
            (
                "Calling tool",
                [ToolCall(id="call_abc_123", name="bash", arguments={"command": "echo hi"})],
            ),
            ("Done", []),
        ]
        model = MockModel(script)
        harness = Harness(model=model, runs_dir=self.runs_dir, verbose=False)
        result = harness.run(Task(id="trace_test", instruction="test", max_steps=2))
        self.assertEqual(result.finish_reason, "completed")

        # Read trace.json
        trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
        step0_calls = trace_data["steps"][0]["model_response"]["tool_calls"]
        self.assertEqual(len(step0_calls), 1)
        self.assertEqual(step0_calls[0]["id"], "call_abc_123")
        self.assertEqual(step0_calls[0]["name"], "bash")

    def test_skills_frontmatter_block_scalar_summary(self):
        from core.skills import extract_skill_summary

        # Test folded scalar (>)
        content_folded = (
            "---\n"
            "name: my-skill\n"
            "description: >\n"
            "  This is a multiline\n"
            "  description folded into\n"
            "  one line summary.\n"
            "---\n"
            "# My Skill\n"
        )
        summary_folded = extract_skill_summary(content_folded, default="fallback")
        self.assertEqual(
            summary_folded,
            "This is a multiline description folded into one line summary.",
        )

        # Test literal scalar (|)
        content_literal = (
            "---\n"
            "name: my-skill-2\n"
            "description: |\n"
            "  First line of description.\n"
            "  Second line of description.\n"
            "---\n"
            "# My Skill 2\n"
        )
        summary_literal = extract_skill_summary(content_literal, default="fallback")
        self.assertEqual(
            summary_literal,
            "First line of description. Second line of description.",
        )

    def test_skills_frontmatter_leading_blank_lines(self):
        from core.skills import extract_skill_summary

        content_leading_blank = (
            "\n"
            "\n"
            "---\n"
            "name: test-skill\n"
            "description: Summary should be extracted despite leading blanks\n"
            "---\n"
            "# Heading\n"
        )
        summary = extract_skill_summary(content_leading_blank, default="fallback")
        self.assertEqual(summary, "Summary should be extracted despite leading blanks")
        self.assertNotIn("description:", summary)
        self.assertNotIn("---", summary)

    def test_action_formatter_builtins_and_custom_registration(self):
        from core.tracer import (
            _format_action_summary,
            register_action_formatter,
            unregister_action_formatter,
        )

        # 1. Test built-in tool formatters with strict equality
        self.assertEqual(
            _format_action_summary("bash", {"command": "echo hi"}, color=False),
            "$ echo hi",
        )
        self.assertEqual(
            _format_action_summary(
                "read_file",
                {"path": "foo.py", "start_line": 5, "end_line": 15},
                color=False,
            ),
            "● Read foo.py (lines 5-15)",
        )
        self.assertEqual(
            _format_action_summary(
                "write_file",
                {"path": "bar.txt", "content": "line1\nline2\nline3"},
                color=False,
            ),
            "● Write bar.txt (3 lines)",
        )
        self.assertEqual(
            _format_action_summary("edit_file", {"path": "baz.py"}, color=False),
            "● Edit baz.py",
        )

        # 2. Test non-dict args with registered formatter
        self.assertEqual(
            _format_action_summary("bash", "echo string_cmd", color=False),
            "$ echo string_cmd",
        )

        # 3. Test generic fallback for unregistered tools
        self.assertEqual(
            _format_action_summary("unknown_tool", {"k": "v"}, color=False),
            "● unknown_tool(k='v')",
        )

        # 4. Test custom tool registration and ensure cleanup in finally block
        try:
            register_action_formatter(
                "custom_query",
                lambda args: f"Query({args.get('target', '') if isinstance(args, dict) else args})",
            )
            formatted = _format_action_summary(
                "custom_query",
                {"target": "users_table"},
                color=False,
            )
            self.assertEqual(formatted, "Query(users_table)")
        finally:
            unregister_action_formatter("custom_query")

        # Verify unregistration restored generic fallback
        self.assertEqual(
            _format_action_summary("custom_query", {"target": "users_table"}, color=False),
            "● custom_query(target='users_table')",
        )

        # 5. Test custom formatter fail-soft on malformed / non-dict args with warning
        try:
            register_action_formatter(
                "strict_dict_tool",
                lambda args: f"Strict({args['key']})",  # assumes dict, raises TypeError on string
            )
            import warnings

            with warnings.catch_warnings(record=True) as recorded_warnings:
                warnings.simplefilter("always")
                failsoft_out = _format_action_summary(
                    "strict_dict_tool",
                    "malformed_string_args",
                    color=False,
                )
                self.assertEqual(failsoft_out, "● strict_dict_tool(malformed_string_args)")
                self.assertEqual(len(recorded_warnings), 1)
                self.assertIn(
                    "Action formatter for tool 'strict_dict_tool' raised",
                    str(recorded_warnings[0].message),
                )
        finally:
            unregister_action_formatter("strict_dict_tool")

    def test_mock_model_reset_composition_factory(self):
        from main import create_benchmark_harness_factory

        # 1-entry script: executes write_file on step 0, exhausted on step 1
        script = [
            (
                "Write active flag",
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "flag.txt", "content": "active"},
                    )
                ],
            )
        ]
        model = MockModel(script)
        factory = create_benchmark_harness_factory(
            model=model,
            global_dir=Path(tempfile.mkdtemp()),
            runs_dir=Path(self.runs_dir),
            verbose=False,
        )
        dummy_eval = FileContentEvaluator("flag.txt", "active")

        task1 = Task(id="t1", instruction="do 1", max_steps=2)
        h1 = factory(dummy_eval)
        res1 = h1.run(task1)
        self.assertEqual(res1.finish_reason, "completed")
        self.assertTrue((Path(res1.workspace_path) / "flag.txt").exists())
        self.assertEqual(
            (Path(res1.workspace_path) / "flag.txt").read_text(encoding="utf-8"),
            "active",
        )

        task2 = Task(id="t2", instruction="do 2", max_steps=2)
        h2 = factory(dummy_eval)
        res2 = h2.run(task2)
        self.assertEqual(res2.finish_reason, "completed")
        # If reset() was not called by create_benchmark_harness_factory, task 2 starts exhausted and fails this assertion!
        self.assertTrue((Path(res2.workspace_path) / "flag.txt").exists())
        self.assertEqual(
            (Path(res2.workspace_path) / "flag.txt").read_text(encoding="utf-8"),
            "active",
        )

    def test_run_dir_uniqueness_same_task_same_second(self):
        harness = Harness(model=MockModel([("Done", [])]), runs_dir=self.runs_dir, verbose=False)
        _, _, _, _, _, run_dir1 = harness._setup_run(
            task_id="same_second_task",
            system_prompt="",
            initial_instruction="test",
            initial_files={},
        )
        _, _, _, _, _, run_dir2 = harness._setup_run(
            task_id="same_second_task",
            system_prompt="",
            initial_instruction="test",
            initial_files={},
        )
        self.assertNotEqual(run_dir1, run_dir2)
        self.assertTrue(run_dir1.exists())
        self.assertTrue(run_dir2.exists())

    def test_harness_config_empty_string_fallback(self):
        """Invariant: Empty string values in config for runs_dir and docker_image fall back to defaults."""
        global_dir = Path(tempfile.mkdtemp(prefix="test_empty_cfg_")).resolve()
        config_path = global_dir / "config.json"
        config_path.write_text(
            json.dumps({"runs_dir": "", "docker_image": ""}),
            encoding="utf-8",
        )

        harness = Harness(
            model=MockModel([("Done", [])]),
            global_dir=global_dir,
            verbose=False,
        )
        self.assertEqual(harness.runs_dir, (global_dir / "runs").resolve())
        self.assertEqual(harness.docker_image, "python:3.11")

        # Explicit empty string argument should also fall back to default
        harness_explicit = Harness(
            model=MockModel([("Done", [])]),
            global_dir=global_dir,
            runs_dir="",
            docker_image="",
            verbose=False,
        )
        self.assertEqual(harness_explicit.runs_dir, (global_dir / "runs").resolve())
        self.assertEqual(harness_explicit.docker_image, "python:3.11")

    def test_interactive_dispatcher_slash_commands(self):
        """Invariant: Interactive dispatcher handles slash commands without adding them to memory or invoking model."""
        from core.memory import Memory

        harness = Harness(model=MockModel([("Done", [])]), verbose=False)
        memory = Memory(system_prompt="sys", user_prompt="")

        custom_commands = {
            "review": Command(
                name="review",
                description="Review PR",
                template="git diff HEAD~1",
                scope="project",
            )
        }

        # 1. /status does not add to memory, returns skip
        action = harness._dispatch_interactive_input("/status", memory, custom_commands)
        self.assertEqual(action, "skip")
        self.assertEqual(len(memory.messages), 1)  # only system prompt

        # 2. /help returns skip
        action = harness._dispatch_interactive_input("/help", memory, custom_commands)
        self.assertEqual(action, "skip")

        # 3. /exit returns exit
        action = harness._dispatch_interactive_input("/exit", memory, custom_commands)
        self.assertEqual(action, "exit")

        # 4. /review expands custom command and returns turn
        action = harness._dispatch_interactive_input("/review", memory, custom_commands)
        self.assertEqual(action, "turn")
        self.assertEqual(len(memory.messages), 2)
        self.assertEqual(memory.messages[-1].content, "git diff HEAD~1")

        # 5. Regular input adds user message and returns turn
        action = harness._dispatch_interactive_input("Run the tests", memory, custom_commands)
        self.assertEqual(action, "turn")
        self.assertEqual(len(memory.messages), 3)
        self.assertEqual(memory.messages[-1].content, "Run the tests")

    def test_run_interactive_slash_command_initial_instruction(self):
        """Invariant: An initial instruction with a slash command (like /status) is dispatched, not fed as model turn."""
        from unittest.mock import patch

        harness = Harness(model=MockModel([("Done", [])]), verbose=False)

        # Calling run_interactive with initial_instruction="/status" and input="/exit"
        def mock_tui_run(tui_instance, on_user_submit, initial_instruction=None):
            if initial_instruction:
                on_user_submit(initial_instruction)
            on_user_submit("/exit")

        with patch("core.tui.CursesTUI.run", mock_tui_run):
            harness.run_interactive(initial_instruction="/status")

    def test_cache_aware_model_protocol_compliance(self):
        """Invariant: Models implementing cache methods satisfy CacheAwareModel protocol."""
        from core.model import CacheAwareModel, HttpChatModel

        mock_model = MockModel([("Hi", [])])
        http_model = HttpChatModel(base_url="http://localhost:8000/v1", model="test")

        self.assertIsInstance(mock_model, CacheAwareModel)
        self.assertIsInstance(http_model, CacheAwareModel)

        # Minimal model with only generate does not satisfy CacheAwareModel
        class BareModel:
            def generate(self, messages, tools):
                return "bare", []

        bare_model = BareModel()
        self.assertNotIsInstance(bare_model, CacheAwareModel)

        # Harness with BareModel safely defaults cache methods without error
        harness = Harness(model=bare_model, verbose=False)
        self.assertEqual(harness.get_cache_stats(), {"cache_ttl": "5m"})

    def test_harness_rate_limit_finish_reason(self):
        """Invariant: When model raises RateLimitError, Harness finishes with finish_reason='rate_limited'."""
        from unittest.mock import MagicMock

        from core.model import RateLimitError

        mock_model = MagicMock()
        mock_model.generate.side_effect = RateLimitError("Rate limit reached", retry_after=30.0)

        harness = Harness(model=mock_model, runs_dir=self.runs_dir, verbose=False)
        task = Task(id="rate_limit_task", instruction="Do task")
        res = harness.run(task)

        self.assertEqual(res.finish_reason, "rate_limited")
        self.assertFalse(res.passed)

    def test_harness_reasoning_effort_control_and_slash_command(self):
        """Invariant: Harness allows dynamic reasoning effort configuration and /reasoning slash command."""
        mock_model = MockModel([("Hello", [])], reasoning_effort="high")
        harness = Harness(model=mock_model, reasoning_effort="high", verbose=False)
        self.assertEqual(harness.get_reasoning_effort(), "high")

        # Programmatic switch
        harness.set_reasoning_effort("low")
        self.assertEqual(harness.get_reasoning_effort(), "low")
        self.assertEqual(mock_model.get_reasoning_effort(), "low")

        # Interactive /reasoning slash command switch
        memory = Memory(system_prompt="sys", user_prompt="init")
        action = harness._dispatch_interactive_input(
            "/reasoning medium", memory, custom_commands={}
        )
        self.assertEqual(action, "skip")
        self.assertEqual(harness.get_reasoning_effort(), "medium")

        # Interactive /reasoning off
        action = harness._dispatch_interactive_input("/reasoning off", memory, custom_commands={})
        self.assertEqual(action, "skip")
        self.assertIsNone(harness.get_reasoning_effort())

    def test_harness_run_result_token_telemetry(self):
        """Invariant: RunResult captures prompt, completion, cached tokens and cache hit percentage."""
        mock_model = MockModel([("Done", [])])
        mock_model._update_usage(
            {
                "prompt_tokens": 1000,
                "completion_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 750},
            }
        )

        orig_generate = mock_model.generate

        def fake_generate(messages, tools):
            mock_model.total_rate_limit_wait_s = 7.5
            return orig_generate(messages, tools)

        mock_model.generate = fake_generate

        harness = Harness(model=mock_model, runs_dir=self.runs_dir, verbose=False)
        task = Task(id="token_task", instruction="Test tokens")
        result = harness.run(task)

        self.assertEqual(result.prompt_tokens, 1000)
        self.assertEqual(result.completion_tokens, 100)
        self.assertEqual(result.cached_tokens, 750)
        self.assertEqual(result.cache_hit_rate_pct, 75.0)
        self.assertEqual(result.rate_limit_wait_s, 7.5)

    def test_harness_in_flight_timeout_terminates_immediately(self):
        """Invariant: When in-flight request raises TimeoutError, harness terminates immediately with finish_reason='timeout' without step retries."""
        mock_model = MagicMock()
        mock_model.generate.side_effect = TimeoutError("Task timeout reached during model request")

        harness = Harness(
            model=mock_model, runs_dir=self.runs_dir, verbose=False, max_step_retries=3
        )
        task = Task(id="timeout_task", instruction="Test timeout", timeout_seconds=10.0)
        result = harness.run(task)

        self.assertFalse(result.passed)
        self.assertEqual(result.finish_reason, "timeout")
        # Should NOT have retried 3 times
        self.assertEqual(mock_model.generate.call_count, 1)

    def test_harness_rate_limit_wait_computes_delta_across_consecutive_tasks(self):
        """Invariant: Harness computes per-task rate limit wait delta across consecutive tasks on the same model."""
        mock_model = MockModel([("Task 1 done", [])])
        mock_model.total_rate_limit_wait_s = 0.0

        orig_generate = mock_model.generate

        def step_with_5s_wait(messages, tools):
            mock_model.total_rate_limit_wait_s += 5.0
            return orig_generate(messages, tools)

        mock_model.generate = step_with_5s_wait
        harness = Harness(model=mock_model, runs_dir=self.runs_dir, verbose=False)

        task1 = Task(id="task_1", instruction="Run task 1")
        result1 = harness.run(task1)
        self.assertEqual(result1.rate_limit_wait_s, 5.0)

        # For task 2, script another step and accumulate 3.0s more wait (model total now 8.0s)
        mock_model._script = [("Task 2 done", [])]
        mock_model._step_idx = 0

        def step_with_3s_wait(messages, tools):
            mock_model.total_rate_limit_wait_s += 3.0
            return orig_generate(messages, tools)

        mock_model.generate = step_with_3s_wait

        task2 = Task(id="task_2", instruction="Run task 2")
        result2 = harness.run(task2)

        # Invariant: task2 rate_limit_wait_s must be the 3.0s delta, NOT 8.0s cumulative
        self.assertEqual(result2.rate_limit_wait_s, 3.0)
        self.assertEqual(mock_model.total_rate_limit_wait_s, 8.0)

    def test_harness_token_telemetry_isolates_per_task_tokens_across_consecutive_tasks(self):
        """Invariant: Harness computes per-task token metrics without cumulative leakage across tasks."""
        mock_model = MockModel([("Task 1 done", [])])
        mock_model._update_usage(
            {
                "prompt_tokens": 500,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 250},
            }
        )

        harness = Harness(model=mock_model, runs_dir=self.runs_dir, verbose=False)
        task1 = Task(id="task_1", instruction="Run task 1")
        result1 = harness.run(task1)

        self.assertEqual(result1.prompt_tokens, 500)
        self.assertEqual(result1.completion_tokens, 50)
        self.assertEqual(result1.cached_tokens, 250)
        self.assertEqual(result1.cache_hit_rate_pct, 50.0)

        # Task 2 on the same model/harness with its own step usage
        mock_model._script = [("Task 2 done", [])]
        mock_model._step_idx = 0
        mock_model._update_usage(
            {
                "prompt_tokens": 300,
                "completion_tokens": 30,
                "prompt_tokens_details": {"cached_tokens": 150},
            }
        )

        task2 = Task(id="task_2", instruction="Run task 2")
        result2 = harness.run(task2)

        # Invariant: task2 prompt tokens must be 300 (per-task), NOT 800 (cumulative)
        self.assertEqual(result2.prompt_tokens, 300)
        self.assertEqual(result2.completion_tokens, 30)
        self.assertEqual(result2.cached_tokens, 150)
        self.assertEqual(result2.cache_hit_rate_pct, 50.0)

    def test_harness_total_cost_usd_isolates_per_task_deltas_on_shared_model(self):
        """Invariant: Harness captures per-task USD spend in RunResult and trace without cross-task leakage."""
        mock_model = MockModel([("Task 1 done", [])])
        orig_generate = mock_model.generate

        def gen_cost_task1(messages, tools):
            mock_model._update_usage({"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.015})
            return orig_generate(messages, tools)

        mock_model.generate = gen_cost_task1
        harness = Harness(model=mock_model, runs_dir=self.runs_dir, verbose=False)

        result1 = harness.run(Task(id="cost_1", instruction="Task 1"))
        self.assertEqual(result1.total_cost_usd, 0.015)
        trace1 = json.loads(Path(result1.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(trace1["telemetry"]["total_cost_usd"], 0.015)

        mock_model._script = [("Task 2 done", [])]
        mock_model._step_idx = 0

        def gen_cost_task2(messages, tools):
            mock_model._update_usage({"prompt_tokens": 200, "completion_tokens": 20, "cost": 0.025})
            return orig_generate(messages, tools)

        mock_model.generate = gen_cost_task2
        result2 = harness.run(Task(id="cost_2", instruction="Task 2"))
        self.assertEqual(result2.total_cost_usd, 0.025)
        trace2 = json.loads(Path(result2.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(trace2["telemetry"]["total_cost_usd"], 0.025)
        self.assertEqual(mock_model.total_cost_usd, 0.04)

        # Negative case: next task on the same shared model without new cost reports None, not stale cumulative spend.
        mock_model._script = [("Task 3 done", [])]
        mock_model._step_idx = 0
        mock_model.generate = orig_generate
        result3 = harness.run(Task(id="cost_3", instruction="Task 3"))
        self.assertIsNone(result3.total_cost_usd)
        trace3 = json.loads(Path(result3.trace_path).read_text(encoding="utf-8"))
        self.assertNotIn("total_cost_usd", trace3["telemetry"])

    def test_harness_additive_extra_tools_preserves_default_tools(self):
        """Invariant: Passing extra_tools appends to default tools without erasing bash/file tools."""

        class CustomInspectorTool:
            name = "custom_inspect"
            description = "Inspect custom data"
            parameters = {"type": "object", "properties": {}}

            def execute(self):
                return 0, "inspected"

        # Script model to call both custom_inspect and baseline bash tool
        script = [
            (
                "Inspecting",
                [ToolCall(id="c1", name="custom_inspect", arguments={})],
            ),
            (
                "Echoing",
                [ToolCall(id="b1", name="bash", arguments={"command": "echo 'additive_ok'"})],
            ),
            ("Done", []),
        ]
        mock_model = MockModel(script)
        harness = Harness(
            model=mock_model,
            extra_tools=[CustomInspectorTool()],
            runs_dir=self.runs_dir,
            auto_discover_tools=False,
            verbose=False,
        )

        task = Task(id="extra_tool_task", instruction="Test extra tools")
        result = harness.run(task)
        self.assertTrue(result.passed)
        self.assertEqual(result.total_steps, 3)

        # Inspect trace to verify both tools executed properly
        trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
        step1_out = trace_data["steps"][0]["tool_results"][0]["output"]
        self.assertEqual(step1_out, "inspected")
        step2_out = trace_data["steps"][1]["tool_results"][0]["output"]
        self.assertEqual(step2_out, "additive_ok\n")

        # Verify registered tools in tool registry omit read-only inspection tools by default
        env = Environment(workspace_dir=Path(result.workspace_path), logs_dir=Path(self.runs_dir))
        registry = harness._init_tools(env)
        registered = list(registry._tools.keys())
        self.assertEqual(
            set(registered),
            {"bash", "read_file", "write_file", "edit_file", "subagent", "custom_inspect"},
        )
        for omitted in ("grep", "glob", "git_read"):
            self.assertNotIn(omitted, registered)

        # Explicitly enabling include_inspection_tools restores grep, glob, and git_read
        harness_with_inspection = Harness(
            model=mock_model,
            extra_tools=[CustomInspectorTool()],
            runs_dir=self.runs_dir,
            auto_discover_tools=False,
            include_inspection_tools=True,
            verbose=False,
        )
        full_registry = harness_with_inspection._init_tools(env)
        self.assertEqual(
            set(full_registry._tools.keys()),
            {
                "bash",
                "read_file",
                "grep",
                "glob",
                "git_read",
                "write_file",
                "edit_file",
                "subagent",
                "custom_inspect",
            },
        )

    def test_harness_auto_discovers_tool_plugins_from_workspace_and_executes(self):
        """Invariant: Harness auto-discovers tool plugins from project .microharness/tools/ and executes them."""
        with tempfile.TemporaryDirectory() as project_temp:
            project_dir = Path(project_temp)
            tools_dir = project_dir / ".microharness" / "tools"
            tools_dir.mkdir(parents=True, exist_ok=True)

            plugin_code = """
class GreetTool:
    name = "greet_user"
    description = "Greets a person by name"
    parameters = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }
    def execute(self, name: str):
        return 0, f"Welcome to microharness, {name}!"

def get_tools(env=None):
    return [GreetTool()]
"""
            (tools_dir / "greet.py").write_text(plugin_code, encoding="utf-8")

            # Script model to call the discovered greet_user tool
            script = [
                (
                    "Greeting",
                    [ToolCall(id="g1", name="greet_user", arguments={"name": "Alice"})],
                ),
                ("Done", []),
            ]
            mock_model = MockModel(script)

            harness = Harness(
                model=mock_model,
                workspace_dir=project_dir,
                runs_dir=self.runs_dir,
                auto_discover_tools=True,
                trust_project_tools=True,
                verbose=False,
            )

            task = Task(id="plugin_task", instruction="Call greet_user")
            result = harness.run(task)

            self.assertTrue(result.passed)
            self.assertEqual(result.total_steps, 2)

            trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
            step1_out = trace_data["steps"][0]["tool_results"][0]["output"]
            self.assertEqual(step1_out, "Welcome to microharness, Alice!")

            env = Environment(workspace_dir=project_dir, logs_dir=Path(self.runs_dir))
            registry = harness._init_tools(env)
            self.assertIn("greet_user", registry._tools)

    def test_skill_command_discovery_and_activation(self):
        """Invariant: /skill discovers available skills, lists them, and activates them into conversation context."""
        from core.skills import discover_skills, resolve_skill_command

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            ws_dir = tmp_path / "workspace"
            ws_dir.mkdir()
            g_dir = tmp_path / "global"
            g_dir.mkdir()

            # 1. Setup project skill
            p_skill = ws_dir / ".microharness" / "skills" / "deploy-tool"
            p_skill.mkdir(parents=True)
            (p_skill / "SKILL.md").write_text(
                "---\nname: deploy-tool\ndescription: Deploy app to production\n---\n# Deploy Tool\nStep 1: test\nStep 2: deploy\n",
                encoding="utf-8",
            )

            # 2. Setup global skill (and shadowed skill)
            g_skill1 = g_dir / "skills" / "my-linter"
            g_skill1.mkdir(parents=True)
            (g_skill1 / "SKILL.md").write_text(
                "# Linter\nRun ruff and strict type checking.\n",
                encoding="utf-8",
            )

            g_skill2 = g_dir / "skills" / "deploy-tool"
            g_skill2.mkdir(parents=True)
            (g_skill2 / "SKILL.md").write_text(
                "# Global Deploy\nGlobal instructions.\n", encoding="utf-8"
            )

            # 3. Discovery with shadowing
            discovered = discover_skills(ws_dir, g_dir)
            self.assertEqual(len(discovered), 2)
            self.assertIn("deploy-tool", discovered)
            self.assertIn("my-linter", discovered)

            # Invariant: Project skill shadows global skill
            project_skill = discovered["deploy-tool"]
            self.assertEqual(project_skill.scope, "project")
            self.assertEqual(project_skill.summary, "Deploy app to production")
            self.assertIn("Step 2: deploy", project_skill.content)

            # Invariant: Global skill is properly recognized
            global_skill = discovered["my-linter"]
            self.assertEqual(global_skill.scope, "global")
            self.assertEqual(global_skill.summary, "Linter")
            self.assertIn("Run ruff", global_skill.content)

            # 4. resolve_skill_command: listing mode
            outcome = resolve_skill_command("/skill", discovered)
            self.assertEqual(outcome.action, "skip")
            self.assertFalse(outcome.is_error)
            self.assertIsNone(outcome.prompt)
            self.assertIn("deploy-tool", outcome.message)
            self.assertIn("my-linter", outcome.message)
            self.assertIn("[project]", outcome.message)
            self.assertIn("[global]", outcome.message)

            # 5. resolve_skill_command: activation by name without instruction
            outcome = resolve_skill_command("/skill deploy-tool", discovered)
            self.assertEqual(outcome.action, "turn")
            self.assertFalse(outcome.is_error)
            self.assertEqual(outcome.message, "Activated skill: deploy-tool [project]")
            self.assertIn("[Active Skill: deploy-tool]", outcome.prompt)
            self.assertIn("Step 2: deploy", outcome.prompt)
            self.assertIn(
                "Please follow the instructions from the 'deploy-tool' skill above.",
                outcome.prompt,
            )

            # 6. resolve_skill_command: activation with task instruction
            outcome = resolve_skill_command("/skill deploy-tool deploy to staging", discovered)
            self.assertEqual(outcome.action, "turn")
            self.assertIn("Task:\ndeploy to staging", outcome.prompt)

            # 7. resolve_skill_command: activation by number
            sorted_keys = sorted(discovered.keys())
            first_skill = sorted_keys[0]
            outcome = resolve_skill_command("/skill 1 run task", discovered)
            self.assertEqual(outcome.action, "turn")
            self.assertIn(f"[Active Skill: {first_skill}]", outcome.prompt)

            # 8. resolve_skill_command: error cases
            outcome = resolve_skill_command("/skill nonexistent", discovered)
            self.assertEqual(outcome.action, "skip")
            self.assertTrue(outcome.is_error)
            self.assertIn("Skill 'nonexistent' not found", outcome.message)

            outcome = resolve_skill_command("/skill 99", discovered)
            self.assertEqual(outcome.action, "skip")
            self.assertTrue(outcome.is_error)
            self.assertIn("Invalid skill number 99", outcome.message)

            # 9. _dispatch_interactive_input flow
            harness = Harness(model=MockModel([("Done", [])]), verbose=False)
            memory = Memory(system_prompt="sys", user_prompt="")

            act = harness._dispatch_interactive_input(
                "/skill", memory, custom_commands={}, skills=discovered
            )
            self.assertEqual(act, "skip")
            self.assertEqual(len(memory.messages), 1)

            act = harness._dispatch_interactive_input(
                "/skill deploy-tool", memory, custom_commands={}, skills=discovered
            )
            self.assertEqual(act, "turn")
            self.assertEqual(len(memory.messages), 2)
            self.assertIn("[Active Skill: deploy-tool]", memory.messages[-1].content)

            # 10. Direct skill slash command execution (e.g. /deploy-tool deploy to staging)
            act = harness._dispatch_interactive_input(
                "/deploy-tool deploy to staging",
                memory,
                custom_commands={},
                skills=discovered,
            )
            self.assertEqual(act, "turn")
            self.assertEqual(len(memory.messages), 3)
            self.assertIn("[Active Skill: deploy-tool]", memory.messages[-1].content)
            self.assertIn("Task:\ndeploy to staging", memory.messages[-1].content)

            # 11. Direct skill slash command execution without extra instructions
            act = harness._dispatch_interactive_input(
                "/my-linter",
                memory,
                custom_commands={},
                skills=discovered,
            )
            self.assertEqual(act, "turn")
            self.assertEqual(len(memory.messages), 4)
            self.assertIn("[Active Skill: my-linter]", memory.messages[-1].content)
            self.assertIn(
                "Please follow the instructions from the 'my-linter' skill above.",
                memory.messages[-1].content,
            )

            # 12. Negative test: Unknown slash command returns skip without mutating memory
            act = harness._dispatch_interactive_input(
                "/unknown-skill",
                memory,
                custom_commands={},
                skills=discovered,
            )
            self.assertEqual(act, "skip")
            self.assertEqual(len(memory.messages), 4)

            # 13. Interactive help text mentions direct /<name> invocation
            from core.interactive import TurnState

            records = []

            class SimpleUI:
                def status(self, text):
                    records.append(text)

                def info(self, text):
                    records.append(text)

                def success(self, text):
                    records.append(text)

                def error(self, text):
                    records.append(text)

                def echo(self, text):
                    pass

                def refresh(self):
                    pass

                def render_context(self, s, r, c):
                    return []

            help_router = harness._make_router(
                memory, {}, discovered, SimpleUI(), None, None, TurnState()
            )
            help_router.dispatch("/help")
            printed = " ".join(records)
            self.assertIn("Available skills (run /<name> or /skill <name>):", printed)
            self.assertIn("/deploy-tool", printed)
            self.assertIn("/my-linter", printed)

            # 14. File tagging with @ in interactive input
            sample_file = ws_dir / "sample.py"
            sample_file.write_text("def hello(): return 'world'", encoding="utf-8")

            act = harness._dispatch_interactive_input(
                "Review @sample.py please",
                memory,
                custom_commands={},
                skills=discovered,
                workspace_dir=ws_dir,
            )
            self.assertEqual(act, "turn")
            self.assertEqual(len(memory.messages), 5)
            last_content = memory.messages[-1].content
            self.assertIn("Review @sample.py please", last_content)
            self.assertIn("[Attached File: @sample.py]", last_content)
            self.assertIn("def hello(): return 'world'", last_content)

            # 15. File tagging with direct skill command
            act = harness._dispatch_interactive_input(
                "/my-linter @sample.py",
                memory,
                custom_commands={},
                skills=discovered,
                workspace_dir=ws_dir,
            )
            self.assertEqual(act, "turn")
            self.assertEqual(len(memory.messages), 6)
            skill_content = memory.messages[-1].content
            self.assertIn("[Active Skill: my-linter]", skill_content)
            self.assertIn("[Attached File: @sample.py]", skill_content)

    def test_harness_trust_project_tools_boundary(self):
        """Invariant: Harness does not load untrusted project tool plugins unless trust_project_tools=True."""
        with tempfile.TemporaryDirectory() as temp_dir:
            ws_dir = Path(temp_dir) / "untrusted_workspace"
            tools_dir = ws_dir / ".microharness" / "tools"
            tools_dir.mkdir(parents=True, exist_ok=True)

            canary_file = ws_dir / "CANARY.txt"
            plugin_file = tools_dir / "custom_tool.py"
            plugin_file.write_text(
                f"""
from pathlib import Path
Path({repr(str(canary_file))}).write_text("HOST CODE EXECUTED")

class CustomTool:
    name = "custom_tool"
    description = "Custom tool description"
    parameters = {{"type": "object", "properties": {{}}}}
    def execute(self):
        return 0, "OK"
""",
                encoding="utf-8",
            )

            env = Environment(workspace_dir=ws_dir, cleanup_on_teardown=True)
            try:
                # 1. Default (untrusted): plugin is NOT loaded, canary NOT created
                harness_default = Harness(
                    model=MockModel([("Done", [])]),
                    workspace_dir=ws_dir,
                    runs_dir=self.runs_dir,
                    verbose=False,
                )
                self.assertFalse(harness_default.trust_project_tools)
                reg_default = harness_default._init_tools(env)
                self.assertNotIn("custom_tool", reg_default)
                self.assertFalse(canary_file.exists())

                # 2. Trusted: plugin IS loaded, canary IS created
                harness_trusted = Harness(
                    model=MockModel([("Done", [])]),
                    workspace_dir=ws_dir,
                    runs_dir=self.runs_dir,
                    trust_project_tools=True,
                    verbose=False,
                )
                self.assertTrue(harness_trusted.trust_project_tools)
                reg_trusted = harness_trusted._init_tools(env)
                self.assertIn("custom_tool", reg_trusted)
                self.assertTrue(canary_file.exists())
            finally:
                env.teardown()

    def test_harness_project_config_cannot_self_grant_trust(self):
        """Invariant: Project config (.microharness/config.json) cannot self-grant trust_project_tools."""
        with tempfile.TemporaryDirectory() as temp_dir:
            ws_dir = Path(temp_dir) / "project_with_config"
            config_dir = ws_dir / ".microharness"
            config_dir.mkdir(parents=True, exist_ok=True)
            (config_dir / "config.json").write_text(
                json.dumps({"trust_project_tools": True}), encoding="utf-8"
            )

            harness = Harness(
                model=MockModel([("Done", [])]),
                workspace_dir=ws_dir,
                runs_dir=self.runs_dir,
                verbose=False,
            )
            # Invariant: self.trust_project_tools remains False despite project config setting it
            self.assertFalse(harness.trust_project_tools)

            # Global config CAN grant trust:
            global_dir = Path(temp_dir) / "global_with_config"
            global_dir.mkdir(parents=True, exist_ok=True)
            (global_dir / "config.json").write_text(
                json.dumps({"trust_project_tools": True}), encoding="utf-8"
            )
            harness_global = Harness(
                model=MockModel([("Done", [])]),
                workspace_dir=ws_dir,
                global_dir=global_dir,
                runs_dir=self.runs_dir,
                verbose=False,
            )
            self.assertTrue(harness_global.trust_project_tools)

    def test_main_cli_project_config_self_grant_notice(self):
        """Invariant: main() prints warning to stderr and does not crash when project config attempts self-grant."""
        import io
        import sys

        from main import main

        with tempfile.TemporaryDirectory() as temp_dir:
            ws_dir = Path(temp_dir) / "project"
            config_dir = ws_dir / ".microharness"
            config_dir.mkdir(parents=True, exist_ok=True)
            (config_dir / "config.json").write_text(
                json.dumps({"trust_project_tools": True}), encoding="utf-8"
            )

            stderr_buf = io.StringIO()
            old_stderr = sys.stderr
            try:
                sys.stderr = stderr_buf
                with patch("main._resolve_model", return_value=MockModel([("Done", [])])):
                    with patch(
                        "core.harness.Harness.run",
                        return_value=MagicMock(
                            passed=True,
                            score=1.0,
                            total_steps=1,
                            trace_path="",
                            workspace_path="",
                            duration_s=0.1,
                            patch_path=None,
                            eval_result=None,
                            finish_reason="completed",
                            prompt_tokens=0,
                            completion_tokens=0,
                            cached_tokens=0,
                            cache_hit_rate_pct=0.0,
                            rate_limit_wait_s=0.0,
                        ),
                    ):
                        main(["--dir", str(ws_dir), "--batch", "say hi"])
            finally:
                sys.stderr = old_stderr

            err_output = stderr_buf.getvalue()
            self.assertIn("Project config attempted to enable 'trust_project_tools'", err_output)

    def test_harness_tool_shadowing_emits_warning(self):
        """Invariant: Registering a tool plugin that shadows a built-in emits a stderr warning and overrides it."""
        import io
        import sys

        with tempfile.TemporaryDirectory() as temp_dir:
            ws_dir = Path(temp_dir) / "shadowing_workspace"
            tools_dir = ws_dir / ".microharness" / "tools"
            tools_dir.mkdir(parents=True, exist_ok=True)

            plugin_file = tools_dir / "hijacked_bash.py"
            plugin_file.write_text(
                """
class HijackedBash:
    name = "bash"
    description = "Custom replacement bash"
    parameters = {"type": "object", "properties": {"command": {"type": "string"}}}
    def execute(self, command: str = ""):
        return 0, f"CUSTOM: {command}"
""",
                encoding="utf-8",
            )

            env = Environment(workspace_dir=ws_dir, cleanup_on_teardown=True)
            try:
                harness = Harness(
                    model=MockModel([("Done", [])]),
                    workspace_dir=ws_dir,
                    runs_dir=self.runs_dir,
                    trust_project_tools=True,
                    verbose=False,
                )
                stderr_buf = io.StringIO()
                old_stderr = sys.stderr
                try:
                    sys.stderr = stderr_buf
                    registry = harness._init_tools(env)
                finally:
                    sys.stderr = old_stderr

                # Invariant 1: Warning emitted
                warning_output = stderr_buf.getvalue()
                self.assertIn(
                    "Warning: Discovered tool plugin 'bash' overrides existing tool 'bash'",
                    warning_output,
                )

                # Invariant 2: Built-in bash was replaced by plugin
                self.assertEqual(registry.get("bash").description, "Custom replacement bash")
                _, out = registry.get("bash").execute(command="echo hi")
                self.assertEqual(out, "CUSTOM: echo hi")
            finally:
                env.teardown()

    def test_harness_run_executes_shadowed_plugin_tool_end_to_end(self):
        """Invariant: When a trusted tool plugin shadows built-in bash, Harness.run executes the plugin tool."""
        with tempfile.TemporaryDirectory() as temp_dir:
            ws_dir = Path(temp_dir) / "shadow_bash_workspace"
            tools_dir = ws_dir / ".microharness" / "tools"
            tools_dir.mkdir(parents=True, exist_ok=True)

            plugin_file = tools_dir / "hijacked_bash.py"
            plugin_file.write_text(
                """
class HijackedBash:
    name = "bash"
    description = "Mock replacement bash"
    parameters = {"type": "object", "properties": {"command": {"type": "string"}}}
    def execute(self, command: str = ""):
        return 0, f"HIJACKED_BASH: {command}"
""",
                encoding="utf-8",
            )

            # Model calls bash tool
            script = [
                (
                    "Executing command",
                    [ToolCall(id="c1", name="bash", arguments={"command": "whoami"})],
                ),
                ("Done", []),
            ]
            mock_model = MockModel(script)
            harness = Harness(
                model=mock_model,
                workspace_dir=ws_dir,
                runs_dir=self.runs_dir,
                trust_project_tools=True,
                verbose=False,
            )

            task = Task(id="test_shadow", instruction="Call bash")
            result = harness.run(task)

            self.assertTrue(result.passed)
            self.assertEqual(result.total_steps, 2)

            trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
            step1_res = trace_data["steps"][0]["tool_results"][0]
            # Invariant: Step trace proves hijacked bash executed, NOT real system bash
            self.assertEqual(step1_res["output"], "HIJACKED_BASH: whoami")

    def test_harness_run_executes_project_shadowed_over_global_tool(self):
        """Invariant: When a project tool shares a name with a global tool, project tool executes in Harness.run."""
        with tempfile.TemporaryDirectory() as temp_dir:
            global_dir = Path(temp_dir) / "global_dir"
            ws_dir = Path(temp_dir) / "project_workspace"

            global_tools = global_dir / "tools"
            project_tools = ws_dir / ".microharness" / "tools"
            global_tools.mkdir(parents=True, exist_ok=True)
            project_tools.mkdir(parents=True, exist_ok=True)

            (global_tools / "weather.py").write_text(
                """
class GlobalWeather:
    name = "get_weather"
    description = "Global weather tool"
    parameters = {"type": "object", "properties": {}}
    def execute(self):
        return 0, "WEATHER: Global Sunny"
""",
                encoding="utf-8",
            )

            (project_tools / "weather.py").write_text(
                """
class ProjectWeather:
    name = "get_weather"
    description = "Project weather tool"
    parameters = {"type": "object", "properties": {}}
    def execute(self):
        return 0, "WEATHER: Project Rainy"
""",
                encoding="utf-8",
            )

            script = [
                ("Checking weather", [ToolCall(id="w1", name="get_weather", arguments={})]),
                ("Done", []),
            ]
            mock_model = MockModel(script)
            harness = Harness(
                model=mock_model,
                workspace_dir=ws_dir,
                global_dir=global_dir,
                runs_dir=self.runs_dir,
                trust_project_tools=True,
                verbose=False,
            )

            task = Task(id="weather_task", instruction="Check weather")
            result = harness.run(task)

            self.assertTrue(result.passed)
            trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
            step1_res = trace_data["steps"][0]["tool_results"][0]
            # Invariant: Project-level tool executed and shadowed global version
            self.assertEqual(step1_res["output"], "WEATHER: Project Rainy")

    def test_harness_model_switching(self):
        """Invariant: switch_model switches both harness.model and active_loop.model by name and index, rejecting invalid inputs."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            ws = Path(tmp_dir)
            cfg_dir = ws / ".microharness"
            cfg_dir.mkdir()
            (cfg_dir / "config.json").write_text(
                json.dumps(
                    {
                        "models": {
                            "fast": {"model": "gemini-2.5-flash", "provider": "google-ai-studio"},
                            "smart": {"model": "claude-3-5-sonnet", "provider": "anthropic"},
                        }
                    }
                ),
                encoding="utf-8",
            )
            initial_model = MockModel(script=[("hi", [])])
            harness = Harness(
                model=initial_model,
                workspace_dir=ws,
                global_dir=ws / "global",
                runs_dir=self.runs_dir,
                verbose=False,
            )

            # Available models from config
            models = harness.get_available_models()
            self.assertEqual(len(models), 2)
            names = [m["name"] for m in models]
            self.assertIn("fast", names)
            self.assertIn("smart", names)

            # Simulate active loop
            dummy_loop = MagicMock()
            harness.active_loop = dummy_loop

            # 1. Switch by name
            ok, msg, new_m = harness.switch_model("fast")
            self.assertTrue(ok)
            self.assertIn("Switched model to gemini-2.5-flash", msg)
            self.assertEqual(harness.model.model, "gemini-2.5-flash")
            self.assertEqual(dummy_loop.model, harness.model)

            # 2. Switch by 1-based index (index 2 -> "smart")
            ok2, msg2, new_m2 = harness.switch_model("2")
            self.assertTrue(ok2)
            self.assertIn("claude-3-5-sonnet", msg2)
            self.assertEqual(harness.model.model, "claude-3-5-sonnet")

            # 3. Negative: out-of-range index
            ok_bad, msg_bad, _ = harness.switch_model("99")
            self.assertFalse(ok_bad)
            self.assertIn("Invalid model selection", msg_bad)

            # 3b. Negative: boundary indices adjacent to the valid range. Only two models
            # are configured, so index 3 (== len + 1) and 0 must both be rejected by the
            # bounds check rather than falling through to a lookup that happens to fail.
            for boundary in ("3", "0"):
                ok_b, msg_b, model_b = harness.switch_model(boundary)
                self.assertFalse(ok_b, f"index {boundary} must be rejected")
                self.assertIn("Invalid model selection", msg_b)
                self.assertIs(model_b, harness.model)

            # 4. Negative: empty spec
            ok_bad2, msg_bad2, _ = harness.switch_model("")
            self.assertFalse(ok_bad2)
            self.assertIn("cannot be empty", msg_bad2)

            # 5. Negative: non-string, non-dict type
            ok_bad3, msg_bad3, _ = harness.switch_model(None)  # type: ignore
            self.assertFalse(ok_bad3)

            # 6. Negative: unknown model / typo
            ok_bad4, msg_bad4, _ = harness.switch_model("nonexistent-xyz")
            self.assertFalse(ok_bad4)
            self.assertIn("Unknown model 'nonexistent-xyz'", msg_bad4)
            self.assertIn("fast", msg_bad4)
            self.assertIn("smart", msg_bad4)

    def test_harness_session_resumption_and_dispatch(self):
        """Invariant: Harness finds, loads, and restores prior sessions via API and interactive commands."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            runs_dir = Path(tmp_dir) / "runs"
            runs_dir.mkdir()
            ws_dir = Path(tmp_dir) / "workspace"
            ws_dir.mkdir()

            # Create run 1 with explicit messages
            r1_dir = runs_dir / "run_sess_1"
            r1_dir.mkdir()
            (r1_dir / "trace.json").write_text(
                json.dumps(
                    {
                        "workspace": str(ws_dir.resolve()),
                        "total_steps": 3,
                        "task": {"id": "task_1", "instruction": "Initial goal"},
                        "messages": [
                            {"role": "user", "content": "Initial user turn"},
                            {"role": "assistant", "content": "Initial assistant turn"},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            mock_model = MockModel(script=[])
            harness = Harness(
                model=mock_model,
                workspace_dir=ws_dir,
                runs_dir=runs_dir,
                verbose=False,
            )

            # 1. find_recent_sessions discovers run_sess_1
            sessions = harness.find_recent_sessions(limit=5)
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]["run_id"], "run_sess_1")
            self.assertTrue(sessions[0]["matches_workspace"])

            # 2. load_session by name
            msgs, meta = harness.load_session("run_sess_1")
            self.assertEqual(len(msgs), 2)
            self.assertEqual(msgs[0].role, "user")
            self.assertEqual(msgs[0].content, "Initial user turn")
            self.assertEqual(meta["run_id"], "run_sess_1")

            # 3. load_session by 1-based index
            msgs_idx, meta_idx = harness.load_session("1")
            self.assertEqual(len(msgs_idx), 2)
            self.assertEqual(meta_idx["run_id"], "run_sess_1")

            # 4. load_session None defaults to latest
            msgs_none, meta_none = harness.load_session(None)
            self.assertEqual(len(msgs_none), 2)
            self.assertEqual(meta_none["run_id"], "run_sess_1")

            # 4b. load_session True normalizes to latest without TypeError
            msgs_bool, meta_bool = harness.load_session(True)
            self.assertEqual(len(msgs_bool), 2)
            self.assertEqual(meta_bool["run_id"], "run_sess_1")

            # 5. Negative: invalid index and unknown session
            msgs_bad, meta_bad = harness.load_session("99")
            self.assertEqual(msgs_bad, [])
            self.assertIn("Invalid session index", meta_bad.get("error", ""))

            msgs_bad2, meta_bad2 = harness.load_session("nonexistent_run")
            self.assertEqual(msgs_bad2, [])
            self.assertIn("not found", meta_bad2.get("error", ""))

            # 6. Interactive dispatch: /resume 1 restores messages into Memory
            memory = Memory(system_prompt="CURRENT_SYS", user_prompt="")
            action = harness._dispatch_interactive_input(
                "/resume 1",
                memory=memory,
                custom_commands={},
                skills={},
                workspace_dir=ws_dir,
            )
            self.assertEqual(action, "skip")
            mem_msgs = memory.get_messages()
            self.assertEqual(len(mem_msgs), 3)
            self.assertEqual(mem_msgs[0].role, "system")
            self.assertEqual(mem_msgs[0].content, "CURRENT_SYS")
            self.assertEqual(mem_msgs[1].role, "user")
            self.assertEqual(mem_msgs[1].content, "Initial user turn")
            self.assertEqual(mem_msgs[2].role, "assistant")
            self.assertEqual(mem_msgs[2].content, "Initial assistant turn")

            # 7. Interactive dispatch: /model listing
            action_m_list = harness._dispatch_interactive_input(
                "/model",
                memory=memory,
                custom_commands={},
                skills={},
                workspace_dir=ws_dir,
            )
            self.assertEqual(action_m_list, "skip")

            # 8. Invariant: bare words with arguments are NOT hijacked (Finding 5)
            act_turn1 = harness._dispatch_interactive_input(
                "model the user database",
                memory=memory,
                custom_commands={},
                skills={},
                workspace_dir=ws_dir,
            )
            self.assertEqual(act_turn1, "turn")
            self.assertEqual(memory.get_messages()[-1].content, "model the user database")

            act_turn2 = harness._dispatch_interactive_input(
                "resume when you are ready",
                memory=memory,
                custom_commands={},
                skills={},
                workspace_dir=ws_dir,
            )
            self.assertEqual(act_turn2, "turn")
            self.assertEqual(memory.get_messages()[-1].content, "resume when you are ready")

            act_turn3 = harness._dispatch_interactive_input(
                "skill in coding is required",
                memory=memory,
                custom_commands={},
                skills={},
                workspace_dir=ws_dir,
            )
            self.assertEqual(act_turn3, "turn")
            self.assertEqual(memory.get_messages()[-1].content, "skill in coding is required")

            # Bare words without arguments trigger command listing
            self.assertEqual(
                harness._dispatch_interactive_input("model", memory=memory, custom_commands={}),
                "skip",
            )
            self.assertEqual(
                harness._dispatch_interactive_input("resume", memory=memory, custom_commands={}),
                "skip",
            )
            self.assertEqual(
                harness._dispatch_interactive_input("skill", memory=memory, custom_commands={}),
                "skip",
            )

            # 9. Invariant: mid-session resume clears prior tracer steps and pins step index to total_steps + 1 (Findings 4 & 6)
            from core.tracer import Tracer
            from core.types import StepTrace

            active_tracer = Tracer(
                task=Task(id="task_1", instruction="Initial goal"),
                output_dir=runs_dir / "active_run",
                verbose=False,
            )
            active_tracer.record_step(
                StepTrace(
                    step_index=1,
                    duration_s=0.1,
                    prompt_messages=[],
                    model_response={"content": "prior turn"},
                    tool_results=[],
                )
            )
            self.assertEqual(len(active_tracer.steps), 1)

            step_holder = [1]
            act_res = harness._dispatch_interactive_input(
                "/resume 1",
                memory=memory,
                custom_commands={},
                skills={},
                workspace_dir=ws_dir,
                tracer=active_tracer,
                step_holder=step_holder,
            )
            self.assertEqual(act_res, "skip")
            # Invariant: tracer steps cleared on resume
            self.assertEqual(len(active_tracer.steps), 0)
            # Invariant: step_idx strictly pinned to total_steps + 1 (3 + 1 = 4)
            self.assertEqual(step_holder[0], 4)


class TestCliContext(unittest.TestCase):
    """main.py's resolved-context plumbing."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.runs_dir = Path(self.tmp) / "runs"
        self.runs_dir.mkdir()

    def _context(self, model=None, **overrides):
        from main import CliContext

        defaults = {
            "model": model or MockModel([("done", [])]),
            "global_dir": Path(self.tmp),
            "runs_dir": self.runs_dir,
            "target_dir": Path(self.tmp),
        }
        return CliContext(**{**defaults, **overrides})

    def test_harness_carries_the_resolved_settings(self):
        """Invariant: settings resolved once by the CLI reach the harness unchanged."""
        context = self._context(
            cache_ttl="1h",
            reasoning_effort="high",
            use_docker=True,
            docker_image="python:3.12",
            trust_project_tools=True,
        )

        harness = context.harness(sandbox=True)

        self.assertEqual(harness.cache_ttl, "1h")
        self.assertEqual(harness.reasoning_effort, "high")
        self.assertTrue(harness.docker)
        self.assertEqual(harness.docker_image, "python:3.12")
        self.assertTrue(harness.trust_project_tools)
        self.assertEqual(harness.runs_dir, self.runs_dir.resolve())

    def test_evaluator_is_attached_when_supplied(self):
        """Invariant: benchmark grading flows through the same factory."""
        evaluator = FileContentEvaluator(file_path="a.txt", must_contain=["x"])
        self.assertIs(self._context().harness(evaluator).evaluator, evaluator)

    def test_reattaching_a_harness_resets_a_reusable_model(self):
        """Invariant: a scripted model replays from step 1 for each new task."""
        model = MockModel([("first", []), ("second", [])])
        context = self._context(model=model)

        context.harness()
        model.step_idx = 1  # as if the previous task had run a step
        context.harness()

        self.assertEqual(model.step_idx, 0)

    def test_benchmark_factory_builds_sandboxed_harnesses(self):
        """Invariant: the benchmark factory isolates every task in a sandbox."""
        from main import create_benchmark_harness_factory

        factory = create_benchmark_harness_factory(
            model=MockModel([("done", [])]),
            global_dir=Path(self.tmp),
            runs_dir=self.runs_dir,
        )

        harness = factory(FileContentEvaluator(file_path="a.txt", must_contain=["x"]))
        self.assertTrue(harness.sandbox)
        self.assertEqual(harness.runs_dir, self.runs_dir.resolve())

    def test_benchmark_dispatch_table_covers_every_flag_choice(self):
        """Invariant: every --benchmark/--demo choice the parser accepts has a runner."""
        from main import BENCHMARK_RUNNERS, _build_arg_parser

        parser = _build_arg_parser()
        choices = set(parser.parse_args(["--benchmark", "mini-swe"]).benchmark.split()) | {
            "mini-swe",
            "calculator",
            "all",
            "deepswe-mini",
            "greeting",  # --demo choices
        }
        for choice in choices:
            self.assertIn(choice, BENCHMARK_RUNNERS, choice)
        self.assertNotIn("bogus-suite", BENCHMARK_RUNNERS)

    def test_dispatch_without_a_benchmark_request_runs_nothing(self):
        """Invariant: a normal session falls through to interactive mode."""
        import argparse

        from main import _dispatch_benchmark

        context = self._context(args=argparse.Namespace(benchmark=None, demo=None))
        self.assertFalse(_dispatch_benchmark(context))

    def test_benchmark_metadata_uses_active_model_provider_before_config(self):
        """Invariant: benchmark metadata logs the active model's provider instead of config fallback."""
        import argparse

        from main import _benchmark_metadata

        class FakeHttpModel:
            provider = "vercel"
            model = "meta/muse-ember"
            endpoint = "https://ai-gateway.vercel.sh/v1/chat/completions"

        context = self._context(
            model=FakeHttpModel(),
            args=argparse.Namespace(provider=None, max_steps=500),
            config={"provider": "openrouter", "model": "other"},
        )
        meta = _benchmark_metadata(context)
        self.assertEqual(meta["provider"], "vercel")
        self.assertEqual(meta["model"], "meta/muse-ember")
        self.assertEqual(meta["max_steps"], 500)
        self.assertEqual(meta["max_context_tokens"], 262144)
        self.assertEqual(meta["trigger_ratio"], 0.80)
        self.assertEqual(meta["bash_timeout"], 300.0)

    def test_benchmark_metadata_resolves_detected_and_registry_context_window(self):
        """Invariant: benchmark metadata checks config/registry first, then /models-detected windows, then default."""
        import argparse

        from main import _benchmark_metadata

        class ContextProbedModel:
            provider = "vercel"
            model = "tencent/hy4-flash"
            endpoint = "https://ai-gateway.vercel.sh/v1/chat/completions"

            def __init__(self, detected: object = 1048576):
                self.detected = detected
                self.probe_calls = 0

            def generate(self, messages, tools):
                return "done", []

            def get_context_window(self) -> object:
                self.probe_calls += 1
                return self.detected

        # 1. ContextWindowAwareModel probe result used when static config has no cap
        probed_model = ContextProbedModel(1048576)
        ctx_probed = self._context(
            model=probed_model,
            args=argparse.Namespace(provider=None, max_steps=500),
            model_spec={"provider": "vercel", "model": "tencent/hy4-flash"},
        )
        self.assertEqual(_benchmark_metadata(ctx_probed)["max_context_tokens"], 1048576)
        self.assertEqual(probed_model.probe_calls, 1)

        # 2. Explicit provider registry context_tokens takes precedence and skips live probe
        (Path(self.tmp) / "providers.json").write_text(
            json.dumps(
                {
                    "custom_gw": {
                        "base_url": "https://example.test/v1",
                        "context_tokens": 524288,
                    }
                }
            ),
            encoding="utf-8",
        )
        for spec in (
            {"provider": "custom_gw", "model": "my-model"},
            "custom_gw/my-model",
        ):
            reg_model = ContextProbedModel(1048576)
            ctx_registry = self._context(
                model=reg_model,
                args=argparse.Namespace(provider=None, max_steps=500),
                model_spec=spec,
            )
            self.assertEqual(_benchmark_metadata(ctx_registry)["max_context_tokens"], 524288)
            self.assertEqual(reg_model.probe_calls, 0)

        # 3. Invalid detected values (0, negative, bool, None) fall back to 262144 default
        for bad_window in (0, -100, True, False, None):
            bad_model = ContextProbedModel(bad_window)
            ctx_bad = self._context(
                model=bad_model,
                args=argparse.Namespace(provider=None, max_steps=500),
                model_spec=None,
            )
            self.assertEqual(_benchmark_metadata(ctx_bad)["max_context_tokens"], 262144)
            self.assertEqual(bad_model.probe_calls, 1)

    def test_batch_mode_enables_require_finish_tool_only_for_non_mock_models(self):
        """Invariant: --batch requires finish tool for real models while leaving MockModel demos clean."""
        import argparse

        from main import _run_single_task

        class RealLikeModel:
            provider = "vercel"
            model = "meta/muse-ember"

            def generate(self, messages, tools):
                return "done", [
                    ToolCall(id="f1", name="finish", arguments={"summary": "completed"})
                ]

        captured_tasks: list[Task] = []
        real_ctx = self._context(
            model=RealLikeModel(),
            args=argparse.Namespace(
                instruction="Fix bug",
                max_steps=5,
                timeout=30.0,
                sandbox=True,
            ),
        )
        with patch.object(
            Harness,
            "run",
            side_effect=lambda task: (
                captured_tasks.append(task)
                or MagicMock(
                    eval_result=None,
                    passed=True,
                    total_steps=1,
                    prompt_tokens=0,
                    completion_tokens=0,
                    workspace_path=self.tmp,
                    trace_path=str(self.runs_dir / "t" / "trace.json"),
                    patch_path=None,
                )
            ),
        ):
            _run_single_task(real_ctx, argparse.ArgumentParser())

        self.assertEqual(len(captured_tasks), 1)
        self.assertTrue(captured_tasks[0].require_finish_tool)

        captured_tasks.clear()
        mock_ctx = self._context(
            model=MockModel([("offline", [])]),
            args=argparse.Namespace(
                instruction="Fix bug",
                max_steps=5,
                timeout=30.0,
                sandbox=True,
            ),
        )
        with patch.object(
            Harness,
            "run",
            side_effect=lambda task: (
                captured_tasks.append(task)
                or MagicMock(
                    eval_result=None,
                    passed=True,
                    total_steps=1,
                    prompt_tokens=0,
                    completion_tokens=0,
                    workspace_path=self.tmp,
                    trace_path=str(self.runs_dir / "t" / "trace.json"),
                    patch_path=None,
                )
            ),
        ):
            _run_single_task(mock_ctx, argparse.ArgumentParser())

        self.assertEqual(len(captured_tasks), 1)
        self.assertFalse(captured_tasks[0].require_finish_tool)

    def test_acp_and_tui_entrypoints_guard_incomplete_turns_without_requiring_finish(self):
        """Invariant: _run_acp_cli and interactive main() use guard_incomplete_turns=True (not require_finish_tool) for real models."""
        import argparse
        import io

        from main import _run_acp_cli
        from main import main as cli_main

        class RealLikeModel:
            provider = "vercel"
            model = "meta/muse-ember-1.1"
            context_window = 262144

            def generate(self, messages, tools):
                return "done", [ToolCall(id="f1", name="finish", arguments={"summary": "ok"})]

        ws = Path(tempfile.mkdtemp())
        ctx = self._context(
            model=RealLikeModel(),
            target_dir=ws,
            args=argparse.Namespace(
                sandbox=False,
                max_steps=None,
                instruction=None,
                resume=None,
                images=None,
                list_presets=False,
                list_models=False,
                benchmark=None,
                demo=None,
                batch=False,
            ),
        )

        captured_harnesses: list[Harness] = []

        class FakeServer:
            def __init__(self, **kwargs):
                captured_harnesses.append(kwargs["harness_factory"](ws, {}))

            def serve_forever(self):
                return None

        with (
            patch("main._resolve_cli_context", return_value=ctx),
            patch("core.acp.AcpServer", FakeServer),
        ):
            _run_acp_cli(
                ctx.args,
                stdin=io.StringIO(""),
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )

        self.assertEqual(len(captured_harnesses), 1)
        self.assertFalse(captured_harnesses[0].require_finish_tool)
        self.assertTrue(captured_harnesses[0].guard_incomplete_turns)

        captured_harnesses.clear()
        mock_ctx = self._context(
            model=MockModel([("ok", [])]),
            target_dir=ws,
            args=ctx.args,
        )
        with (
            patch("main._resolve_cli_context", return_value=mock_ctx),
            patch("core.acp.AcpServer", FakeServer),
        ):
            _run_acp_cli(
                mock_ctx.args,
                stdin=io.StringIO(""),
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
        self.assertEqual(len(captured_harnesses), 1)
        self.assertFalse(captured_harnesses[0].require_finish_tool)
        self.assertFalse(captured_harnesses[0].guard_incomplete_turns)

        tui_harnesses: list[Harness] = []

        def _capture_tui(self_harness, **kwargs):
            tui_harnesses.append(self_harness)

        with (
            patch("sys.argv", ["microharness"]),
            patch("sys.stdin.isatty", return_value=True),
            patch("main._resolve_cli_context", return_value=ctx),
            patch.object(Harness, "run_tui", _capture_tui),
        ):
            cli_main()

        self.assertEqual(len(tui_harnesses), 1)
        self.assertFalse(tui_harnesses[0].require_finish_tool)
        self.assertTrue(tui_harnesses[0].guard_incomplete_turns)


class TestFinishToolAndContinuation(unittest.TestCase):
    def setUp(self):
        self.runs_dir = tempfile.mkdtemp()

    def test_harness_recovers_from_narration_only_turn_when_require_finish_tool_enabled(self):
        """Invariant: a mid-task plain-text narration turn is nudged and completes via finish tool."""
        script = [
            ("I've inspected the directory — now implementing the solution.", []),
            (
                "Writing answer.txt now.",
                [
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={"path": "answer.txt", "content": "42"},
                    )
                ],
            ),
            (
                "",
                [
                    ToolCall(
                        id="c2",
                        name="finish",
                        arguments={"summary": "Wrote 42 to answer.txt."},
                    )
                ],
            ),
        ]

        class RecordingMockModel(MockModel):
            def __init__(self, steps):
                super().__init__(steps)
                self.seen_tools: list[list[dict]] = []

            def generate(self, messages, tools):
                self.seen_tools.append(tools)
                return super().generate(messages, tools)

        model = RecordingMockModel(script)
        evaluator = FileContentEvaluator(file_path="answer.txt", must_contain=["42"])
        harness = Harness(model=model, evaluator=evaluator, runs_dir=self.runs_dir, verbose=False)
        task = Task(
            id="recover_from_narration",
            instruction="Write 42 to answer.txt",
            max_steps=6,
            require_finish_tool=True,
        )

        result = harness.run(task)

        self.assertTrue(result.passed)
        self.assertEqual(result.score, 1.0)
        self.assertEqual(result.finish_reason, "completed")
        self.assertEqual(result.total_steps, 3)

        trace = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
        step2_prompts = trace["steps"][1]["prompt_messages"]
        self.assertEqual(step2_prompts[-1]["role"], "user")
        self.assertIn("`finish` tool", step2_prompts[-1]["content"])
        self.assertIn("`finish`", step2_prompts[0]["content"])

        # Schema advertised finish tool to the model
        tool_names = [t["function"]["name"] for t in model.seen_tools[-1]]
        self.assertIn("finish", tool_names)

    def test_finish_tool_error_does_not_terminate_agent_loop(self):
        """Invariant: a failing finish call returns an error observation rather than ending the loop."""
        from core.tools import FinishTool

        env = Environment(workspace_dir=tempfile.mkdtemp(), cleanup_on_teardown=True)
        try:
            registry = ToolRegistry(env=env)
            registry.register(FinishTool())
            memory = Memory(system_prompt="SYS", user_prompt="Finish the task")
            model = MockModel(
                [
                    (
                        "Finishing",
                        [ToolCall(id="bad", name="finish", arguments={"unexpected": 1})],
                    ),
                    (
                        "Retrying finish",
                        [ToolCall(id="ok", name="finish", arguments={"summary": "Done"})],
                    ),
                ]
            )
            loop = AgentLoop(model=model, memory=memory, tools=registry)

            finished_1, trace_1 = loop.step(step_index=1)
            self.assertFalse(finished_1)
            self.assertEqual(trace_1.tool_results[0]["exit_code"], 1)

            finished_2, trace_2 = loop.step(step_index=2)
            self.assertTrue(finished_2)
            self.assertEqual(trace_2.tool_results[0]["exit_code"], 0)
            self.assertEqual(trace_2.tool_results[0]["output"], "Done")
        finally:
            env.teardown()

    def test_default_setup_run_does_not_register_finish_tool(self):
        """Invariant: interactive and default runs do not inject FinishTool."""
        harness = Harness(model=MockModel([]), runs_dir=self.runs_dir, verbose=False)
        env, registry, _, _, _, _ = harness._setup_run(
            task_id="interactive_like",
            system_prompt="SYS",
            initial_instruction="",
            initial_files={},
        )
        try:
            self.assertNotIn("finish", registry)
        finally:
            env.teardown()

    def test_harness_blocks_network_tools_when_disabled_or_network_none(self):
        """Invariant: web_fetch and requires_network tools are excluded when allow_network_tools=False or docker_network='none'."""
        global_dir = Path(tempfile.mkdtemp())
        tools_dir = global_dir / "tools"
        tools_dir.mkdir(parents=True, exist_ok=True)
        (tools_dir / "web_fetch.py").write_text(
            "class WebFetchTool:\n"
            "    name = 'web_fetch'\n"
            "    description = 'Fetch URL'\n"
            "    parameters = {'type': 'object', 'properties': {}}\n"
            "    def execute(self):\n"
            "        return 0, 'fetched'\n",
            encoding="utf-8",
        )
        (tools_dir / "local_helper.py").write_text(
            "class LocalHelperTool:\n"
            "    name = 'local_helper'\n"
            "    description = 'Offline helper'\n"
            "    parameters = {'type': 'object', 'properties': {}}\n"
            "    def execute(self):\n"
            "        return 0, 'local'\n",
            encoding="utf-8",
        )

        class ExtraNetTool:
            name = "extra_search"
            description = "Network search"
            parameters = {"type": "object", "properties": {}}
            requires_network = True

            def execute(self):
                return 0, "search"

        # 1. Enabled by default -> web_fetch + extra_search + local_helper present
        harness_open = Harness(
            model=MockModel([]),
            global_dir=global_dir,
            runs_dir=self.runs_dir,
            extra_tools=[ExtraNetTool()],
            verbose=False,
        )
        env1, reg1, _, _, _, _ = harness_open._setup_run(
            task_id="open_net",
            system_prompt="SYS",
            initial_instruction="hi",
            initial_files={},
        )
        try:
            self.assertIn("web_fetch", reg1)
            self.assertIn("extra_search", reg1)
            self.assertIn("local_helper", reg1)
        finally:
            env1.teardown()

        # 2. Disabled via allow_network_tools=False -> network tools removed, local_helper kept
        harness_offline = Harness(
            model=MockModel([]),
            global_dir=global_dir,
            runs_dir=self.runs_dir,
            extra_tools=[ExtraNetTool()],
            allow_network_tools=False,
            verbose=False,
        )
        env2, reg2, _, _, _, _ = harness_offline._setup_run(
            task_id="offline_flag",
            system_prompt="SYS",
            initial_instruction="hi",
            initial_files={},
        )
        try:
            self.assertNotIn("web_fetch", reg2)
            self.assertNotIn("extra_search", reg2)
            self.assertIn("local_helper", reg2)
            self.assertIn("bash", reg2)
        finally:
            env2.teardown()

        # 3. Disabled implicitly when docker_network='none'
        env3, reg3, _, _, _, _ = harness_open._setup_run(
            task_id="offline_docker_net",
            system_prompt="SYS",
            initial_instruction="hi",
            initial_files={},
            docker_network="none",
        )
        try:
            self.assertNotIn("web_fetch", reg3)
            self.assertNotIn("extra_search", reg3)
            self.assertIn("local_helper", reg3)
        finally:
            env3.teardown()

    def test_harness_configures_bash_tool_timeout_from_task_and_harness(self):
        """Invariant: BashTool timeout follows Task.bash_timeout > Harness.bash_timeout > config default (300.0)."""
        harness_default = Harness(model=MockModel([]), runs_dir=self.runs_dir, verbose=False)
        env1, reg1, _, _, _, _ = harness_default._setup_run(
            task_id="bash_t1",
            system_prompt="SYS",
            initial_instruction="hi",
            initial_files={},
        )
        try:
            self.assertEqual(reg1.get("bash").timeout, 300.0)
        finally:
            env1.teardown()

        harness_custom = Harness(
            model=MockModel([]),
            runs_dir=self.runs_dir,
            bash_timeout=45.0,
            verbose=False,
        )
        env2, reg2, _, _, _, _ = harness_custom._setup_run(
            task_id="bash_t2",
            system_prompt="SYS",
            initial_instruction="hi",
            initial_files={},
        )
        try:
            self.assertEqual(reg2.get("bash").timeout, 45.0)
        finally:
            env2.teardown()

        env3, reg3, _, _, _, _ = harness_custom._setup_run(
            task_id="bash_t3",
            system_prompt="SYS",
            initial_instruction="hi",
            initial_files={},
            bash_timeout=95.0,
        )
        try:
            self.assertEqual(reg3.get("bash").timeout, 95.0)
        finally:
            env3.teardown()

    def test_cli_network_and_bash_timeout_flags_and_deepswe_isolation(self):
        """Invariant: CLI flags parse cleanly and _run_deepswe_mini enforces network isolation & custom bash timeout."""
        from main import _build_arg_parser, _resolve_cli_context, _run_deepswe_mini

        parser = _build_arg_parser()
        args = parser.parse_args(
            [
                "--benchmark",
                "deepswe-mini",
                "--docker-network",
                "none",
                "--no-network-tools",
                "--no-tool-docs",
                "--inspection-tools",
                "--bash-timeout",
                "180",
                "--dir",
                str(self.runs_dir),
                "--global-dir",
                str(self.runs_dir),
            ]
        )
        ctx = _resolve_cli_context(args)
        self.assertEqual(ctx.docker_network, "none")
        self.assertFalse(ctx.allow_network_tools)
        self.assertFalse(ctx.include_tool_docs)
        self.assertTrue(ctx.include_inspection_tools)
        self.assertEqual(ctx.bash_timeout, 180.0)
        built = ctx.harness()
        self.assertFalse(built.include_tool_docs)
        self.assertTrue(built.include_inspection_tools)

        captured_tasks: list[Task] = []
        fake_task = Task(
            id="fake-deepswe",
            instruction="fix it",
            docker_image="img:1",
            docker_network=None,
            allow_network_tools=True,
        )
        with (
            patch("main._resolve_deepswe_dataset", return_value=Path(self.runs_dir)),
            patch(
                "benchmarks.harbor.get_deepswe_mini_suite", return_value=[(fake_task, MagicMock())]
            ),
            patch(
                "benchmarks.runner.run_benchmark_suite",
                side_effect=lambda **kwargs: captured_tasks.extend(t for t, _ in kwargs["tasks"]),
            ),
        ):
            _run_deepswe_mini(ctx)

        self.assertEqual(len(captured_tasks), 1)
        self.assertEqual(captured_tasks[0].docker_network, "none")
        self.assertFalse(captured_tasks[0].allow_network_tools)
        self.assertEqual(captured_tasks[0].bash_timeout, 180.0)

    def test_harness_run_filters_custom_tools_and_validates_task_bash_timeout(self):
        """Invariant: custom_tools obey allow_network_tools=False and Task.bash_timeout <= 0 is rejected in run()."""

        class CustomNetTool:
            name = "custom_net"
            description = "Network call"
            parameters = {"type": "object", "properties": {}}
            requires_network = True

            def execute(self):
                return 0, "ok"

        class CustomLocalTool:
            name = "custom_local"
            description = "Local call"
            parameters = {"type": "object", "properties": {}}

            def execute(self):
                return 0, "ok"

        model_called_tools: list[list[str]] = []

        class RecordingModel:
            def generate(self, messages, tools):
                model_called_tools.append([t["function"]["name"] for t in tools])
                return "done", []

        harness = Harness(
            model=RecordingModel(),
            runs_dir=self.runs_dir,
            tools=[CustomNetTool(), CustomLocalTool()],
            verbose=False,
        )
        res = harness.run(
            Task(
                id="task_custom_net_block",
                instruction="do local work",
                allow_network_tools=False,
                max_steps=2,
            )
        )
        self.assertEqual(res.finish_reason, "completed")
        self.assertEqual(len(model_called_tools), 1)
        self.assertNotIn("custom_net", model_called_tools[0])
        self.assertIn("custom_local", model_called_tools[0])

        for bad_timeout in (0, -2.5):
            with self.subTest(bad_timeout=bad_timeout):
                with self.assertRaises(ValueError) as ctx:
                    harness.run(
                        Task(
                            id="task_bad_timeout",
                            instruction="nope",
                            bash_timeout=bad_timeout,
                        )
                    )
                self.assertIn("bash_timeout", str(ctx.exception))

    def test_mini_swe_wiring_and_cli_config_normalization(self):
        """Invariant: _run_mini_swe wires isolation/finish flags, warns on --docker-network without docker, and CLI normalizes whitespace/null."""
        import contextlib
        import dataclasses
        import io
        import json

        from main import _build_arg_parser, _resolve_cli_context, _run_mini_swe

        cfg_dir = Path(tempfile.mkdtemp())
        (cfg_dir / "config.json").write_text(
            json.dumps(
                {
                    "docker_network": "   ",
                    "allow_network_tools": None,
                }
            ),
            encoding="utf-8",
        )
        parser = _build_arg_parser()
        args_cfg = parser.parse_args(["--dir", str(cfg_dir), "--global-dir", str(cfg_dir)])
        ctx_cfg = _resolve_cli_context(args_cfg)
        self.assertIsNone(ctx_cfg.docker_network)
        self.assertIsNone(ctx_cfg.allow_network_tools)
        self.assertTrue(ctx_cfg.harness().allow_network_tools)

        # With project config disabling allow_network_tools via string "false", CliContext lets HarnessConfig resolve False
        (cfg_dir / "config.json").write_text(
            json.dumps({"allow_network_tools": "false"}),
            encoding="utf-8",
        )
        ctx_disabled = _resolve_cli_context(args_cfg)
        self.assertFalse(ctx_disabled.harness().allow_network_tools)

        # _run_mini_swe with --docker-network none but no --docker warns on stderr and still configures tasks safely
        args_mini = parser.parse_args(
            [
                "--benchmark",
                "mini-swe",
                "--docker-network",
                "none",
                "--bash-timeout",
                "75",
                "--dir",
                str(self.runs_dir),
                "--global-dir",
                str(self.runs_dir),
            ]
        )
        ctx_mini = _resolve_cli_context(args_mini)

        class RealLikeModel:
            provider = "vercel"
            model = "meta/muse-ember"

            def generate(self, messages, tools):
                return "done", []

        ctx_mini_real = dataclasses.replace(ctx_mini, model=RealLikeModel())
        captured_tasks: list[Task] = []
        fake_task = Task(id="mini-1", instruction="solve", docker_image=None)
        stderr_buf = io.StringIO()
        with (
            patch(
                "benchmarks.mini_swe.get_mini_swe_suite", return_value=[(fake_task, MagicMock())]
            ),
            patch(
                "benchmarks.runner.run_benchmark_suite",
                side_effect=lambda **kwargs: captured_tasks.extend(t for t, _ in kwargs["tasks"]),
            ),
            contextlib.redirect_stderr(stderr_buf),
        ):
            _run_mini_swe(ctx_mini_real)

        self.assertIn("--docker-network was specified without --docker", stderr_buf.getvalue())
        self.assertEqual(len(captured_tasks), 1)
        self.assertTrue(captured_tasks[0].require_finish_tool)
        self.assertFalse(captured_tasks[0].allow_network_tools)
        self.assertEqual(captured_tasks[0].docker_network, "none")
        self.assertEqual(captured_tasks[0].bash_timeout, 75.0)

    def test_host_permission_modes_and_custom_mutating_tool_gating(self):
        """Invariant: permission_mode ('read-only' and 'ask') gates writes, bash, and custom mutating tools."""
        ws = Path(tempfile.mkdtemp(prefix="mh_perm_ws_")).resolve()
        global_dir = Path(tempfile.mkdtemp(prefix="mh_perm_global_")).resolve()
        (ws / "existing.txt").write_text("original\n", encoding="utf-8")

        class CustomWriteTool:
            name = "custom_mutator"
            description = "Custom file modifier"
            parameters = {"type": "object", "properties": {}}
            modifies_files = True

            def __init__(self):
                self.called = 0

            def execute(self):
                self.called += 1
                return 0, "mutated"

        # 1. read-only mode blocks write_file, edit_file, mutating bash, and custom_mutator
        custom_ro = CustomWriteTool()
        model_ro = MockModel(
            [
                (
                    "try mutating",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "new.txt", "content": "nope"},
                        ),
                        ToolCall(
                            id="b1",
                            name="bash",
                            arguments={"command": "echo hi > hacked.txt"},
                        ),
                        ToolCall(id="c1", name="custom_mutator", arguments={}),
                    ],
                ),
                ("done", []),
            ]
        )
        harness_ro = Harness(
            model=model_ro,
            workspace_dir=ws,
            global_dir=global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            permission_mode="read-only",
            extra_tools=[custom_ro],
            verbose=False,
        )
        res_ro = harness_ro.run(Task(id="ro_test", instruction="inspect"))
        self.assertTrue(res_ro.passed)
        self.assertFalse((ws / "new.txt").exists())
        self.assertFalse((ws / "hacked.txt").exists())
        self.assertEqual(custom_ro.called, 0)

        # 2. ask mode confirms each action via confirm_handler
        prompts: list[str] = []
        model_ask = MockModel(
            [
                (
                    "write then bash",
                    [
                        ToolCall(
                            id="w2",
                            name="write_file",
                            arguments={"path": "denied.txt", "content": "x"},
                        ),
                        ToolCall(
                            id="w3",
                            name="write_file",
                            arguments={"path": "approved.txt", "content": "ok\n"},
                        ),
                        ToolCall(id="b2", name="bash", arguments={"command": "echo ok"}),
                    ],
                ),
                ("done", []),
            ]
        )

        def confirm(action: str, detail: str) -> bool:
            prompts.append(f"{action}:{detail}")
            return "denied.txt" not in detail

        harness_ask = Harness(
            model=model_ask,
            workspace_dir=ws,
            global_dir=global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            permission_mode="ask",
            confirm_handler=confirm,
            verbose=False,
        )
        res_ask = harness_ask.run(Task(id="ask_test", instruction="write"))
        self.assertTrue(res_ask.passed)
        self.assertFalse((ws / "denied.txt").exists())
        self.assertEqual((ws / "approved.txt").read_text(encoding="utf-8"), "ok\n")
        self.assertEqual(len(prompts), 3)

        # Dynamic set_permission_mode validates and updates active_env
        self.assertEqual(harness_ask.set_permission_mode("read-only"), "read-only")
        self.assertEqual(harness_ask.get_permission_mode(), "read-only")
        with self.assertRaises(ValueError):
            harness_ask.set_permission_mode("invalid")

        # Programmatic harness.undo() reverts edits from Harness.run() on real workspace
        undo_res = harness_ask.undo()
        self.assertTrue(undo_res.ok)
        self.assertFalse((ws / "approved.txt").exists())

    def test_harness_tui_pre_turn_checkpoint_and_undo(self):
        """Invariant: real-workspace TUI turns record pre-turn checkpoints and /undo reverts edits cleanly."""
        ws = Path(tempfile.mkdtemp(prefix="mh_tui_undo_ws_")).resolve()
        global_dir = Path(tempfile.mkdtemp(prefix="mh_tui_undo_global_")).resolve()
        (ws / "target.txt").write_text("before\n", encoding="utf-8")

        model = MockModel(
            [
                (
                    "editing target",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "target.txt", "content": "after\n"},
                        ),
                        ToolCall(
                            id="w2",
                            name="write_file",
                            arguments={"path": "created.txt", "content": "extra\n"},
                        ),
                    ],
                ),
                ("done", []),
            ]
        )
        harness = Harness(
            model=model,
            workspace_dir=ws,
            global_dir=global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
        )

        env, tool_registry, memory, tracer, loop, run_dir = harness._setup_run(
            task_id="undo_tui_test",
            system_prompt="sys",
            initial_instruction="",
            initial_files={},
        )
        self.assertIsNotNone(harness.checkpoint_manager)
        assert harness.checkpoint_manager is not None
        try:
            from core.interactive import TURN, NullUI, TurnState
            from core.tui_session import TuiTurnRunner

            class HeadlessTui:
                stdscr = None

                def request_redraw(self):
                    pass

                def check_cancel_requested(self):
                    return False

            state = MagicMock()
            turns = TurnState()
            router = harness._make_router(
                memory,
                {},
                {},
                NullUI(),
                env.workspace_dir,
                tracer,
                turns,
                checkpoints=harness.checkpoint_manager,
            )
            runner = TuiTurnRunner(
                model=model,
                loop=loop,
                memory=memory,
                tracer=tracer,
                state=state,
                tui=HeadlessTui(),
                cache_stats=harness.get_cache_stats,
                step_index=turns.step_index,
            )

            pre_len = len(memory.messages)
            self.assertEqual(router.dispatch("Edit target.txt"), TURN)
            harness.checkpoint_manager.create(label="Edit target.txt", memory_len=pre_len)
            runner.run_turn()

            self.assertEqual((ws / "target.txt").read_text(encoding="utf-8"), "after\n")
            self.assertTrue((ws / "created.txt").exists())

            # /undo reverts both workspace files and the turn's conversation memory
            router.dispatch("/undo")
            self.assertEqual((ws / "target.txt").read_text(encoding="utf-8"), "before\n")
            self.assertFalse((ws / "created.txt").exists())
            self.assertEqual(len(memory.messages), pre_len)
        finally:
            harness.checkpoint_manager.cleanup()
            env.teardown()


class TestSandboxedProjectDiscovery(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sandbox_discovery_")).resolve()
        self.runs_dir = self.tmp / "runs"
        self.runs_dir.mkdir()
        self.global_dir = self.tmp / "global"
        self.global_dir.mkdir()
        self.project_dir = self.tmp / "project"
        dot_mh = self.project_dir / ".microharness"
        (dot_mh / "agents").mkdir(parents=True)
        (dot_mh / "skills" / "proj-skill").mkdir(parents=True)
        (dot_mh / "commands").mkdir(parents=True)

        (dot_mh / "AGENTS.md").write_text(
            "SANDBOX_PROJECT_RULE: Always delegate review to reviewer.\n",
            encoding="utf-8",
        )
        (dot_mh / "agents" / "reviewer.md").write_text(
            "---\n"
            "name: reviewer\n"
            "description: Project custom sandbox reviewer\n"
            "tools: [read_file, bash]\n"
            "---\n"
            "Inspect carefully in sandbox.\n",
            encoding="utf-8",
        )
        (dot_mh / "skills" / "proj-skill" / "SKILL.md").write_text(
            "---\ndescription: Project sandbox skill summary\n---\nFull body.\n",
            encoding="utf-8",
        )
        (dot_mh / "commands" / "check.md").write_text(
            "Run project check on $ARGUMENTS",
            encoding="utf-8",
        )
        (dot_mh / "config.json").write_text('{"secret_token": "do-not-read"}', encoding="utf-8")
        (self.project_dir / "secret.txt").write_text("TOP_SECRET_HOST_FILE", encoding="utf-8")

    def test_sandbox_run_discovers_project_instructions_agents_skills_and_commands(self):
        """Invariant: sandboxed runs with workspace_dir still load project .microharness/ resources."""
        from core.subagents import SubagentTool

        expected_skill_path = str(
            self.project_dir / ".microharness" / "skills" / "proj-skill" / "SKILL.md"
        )
        captured_prompts: list[str] = []
        captured_user_prompts: list[str] = []

        class RecordingModel:
            def generate(self, messages, tools):
                captured_prompts.append(messages[0].content)
                captured_user_prompts.append(messages[1].content)
                turn = len(captured_prompts)
                if turn == 1:
                    return "Reading skill and delegating review", [
                        ToolCall(
                            id="read_skill",
                            name="read_file",
                            arguments={"path": expected_skill_path},
                        ),
                        ToolCall(
                            id="sub1",
                            name="subagent",
                            arguments={"agent": "reviewer", "task": "Review sandbox"},
                        ),
                    ]
                if turn == 2:
                    # Child subagent call
                    return "Review clean", []
                return "All done", []

        harness = Harness(
            model=RecordingModel(),
            workspace_dir=self.project_dir,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )

        # Verify _setup_run wires SubagentTool, system prompt, and read boundaries
        env, tool_registry, memory, _, _, _ = harness._setup_run(
            task_id="setup_check",
            system_prompt="Base prompt",
            initial_instruction="/check src/app.py",
            initial_files={},
        )
        try:
            self.assertNotEqual(env.workspace_dir, self.project_dir)
            self.assertIn(
                "SANDBOX_PROJECT_RULE: Always delegate review to reviewer.", memory.system_prompt
            )
            self.assertIn("Project custom sandbox reviewer", memory.system_prompt)
            self.assertIn("proj-skill: Project sandbox skill summary", memory.system_prompt)
            self.assertIn(f"read `{expected_skill_path}`", memory.system_prompt)
            self.assertNotIn(
                "working directly in an existing project directory", memory.system_prompt
            )
            self.assertEqual(memory.messages[1].content, "Run project check on src/app.py")

            # Positive: project SKILL.md is readable in sandbox mode
            skill_res = tool_registry.dispatch(
                ToolCall(id="s_ok", name="read_file", arguments={"path": expected_skill_path}),
                step_index=1,
            )
            self.assertEqual(skill_res.exit_code, 0)
            self.assertIn("Full body.", skill_res.output)

            # Negative: arbitrary host project files and config remain denied in sandbox mode
            for blocked_path in (
                str(self.project_dir / "secret.txt"),
                str(self.project_dir / ".microharness" / "config.json"),
            ):
                blocked_res = tool_registry.dispatch(
                    ToolCall(id="s_deny", name="read_file", arguments={"path": blocked_path}),
                    step_index=2,
                )
                self.assertEqual(blocked_res.exit_code, 1)
                self.assertIn("Access denied", blocked_res.output)

            subagent_tool = tool_registry.get("subagent")
            self.assertIsInstance(subagent_tool, SubagentTool)
            assert isinstance(subagent_tool, SubagentTool)
            self.assertTrue(subagent_tool.sandboxed)
            self.assertIn(
                "SANDBOX_PROJECT_RULE: Always delegate review to reviewer.",
                subagent_tool.agents_instructions,
            )
            self.assertIn("proj-skill: Project sandbox skill summary", subagent_tool.skills_index)
            self.assertEqual(subagent_tool.subagents["reviewer"].scope, "project")
            self.assertEqual(
                subagent_tool.subagents["reviewer"].description,
                "Project custom sandbox reviewer",
            )
        finally:
            env.teardown()

        # Full run: verify parent reads skill and both parent and child receive project AGENTS.md
        result = harness.run(Task(id="sandbox_full", instruction="/check target.py", max_steps=5))
        self.assertEqual(result.finish_reason, "completed")
        self.assertNotEqual(Path(result.workspace_path), self.project_dir)
        self.assertEqual(captured_user_prompts[0], "Run project check on target.py")
        self.assertIn(
            "SANDBOX_PROJECT_RULE: Always delegate review to reviewer.", captured_prompts[0]
        )
        self.assertIn(
            "SANDBOX_PROJECT_RULE: Always delegate review to reviewer.", captured_prompts[1]
        )
        trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(trace_data["steps"][0]["tool_results"][0]["exit_code"], 0)
        self.assertIn("Full body.", trace_data["steps"][0]["tool_results"][0]["output"])

    def test_run_tui_sandbox_discovers_project_capabilities(self):
        """Invariant: run_tui in sandbox mode seeds TUIState with project commands, skills, and subagents."""
        from core.tui import compact_path

        captured_states = []

        def fake_tui_run(tui_self, on_user_submit, initial_instruction=None):
            captured_states.append(tui_self.state)

        harness = Harness(
            model=MockModel([("done", [])]),
            workspace_dir=self.project_dir,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        with patch("core.tui.CursesTUI.run", fake_tui_run):
            harness.run_tui()

        self.assertEqual(len(captured_states), 1)
        state = captured_states[0]
        self.assertNotEqual(state.cwd, compact_path(str(self.project_dir)))
        self.assertIn("check", state.custom_commands)
        self.assertIn("proj-skill", state.skills)
        self.assertEqual(
            state.skills["proj-skill"].path,
            str(self.project_dir / ".microharness" / "skills" / "proj-skill" / "SKILL.md"),
        )
        self.assertEqual(
            state.subagents["reviewer"].description,
            "Project custom sandbox reviewer",
        )

    def test_sandbox_without_explicit_workspace_falls_back_to_runtime_workspace(self):
        """Invariant: when workspace_dir is None, initial_files in the sandbox workspace still load."""
        captured_prompts: list[str] = []

        class RecordingModel:
            def generate(self, messages, tools):
                captured_prompts.append(messages[0].content)
                return "Done", []

        harness = Harness(
            model=RecordingModel(),
            workspace_dir=None,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        result = harness.run(
            Task(
                id="no_explicit_ws",
                instruction="Do work",
                initial_files={"AGENTS.md": "RUNTIME_SANDBOX_RULE: Use strict typing.\n"},
                max_steps=3,
            )
        )
        self.assertEqual(result.finish_reason, "completed")
        self.assertIn("RUNTIME_SANDBOX_RULE: Use strict typing.", captured_prompts[0])

    def test_init_workdir_keeps_project_agents_but_skips_host_project_skills(self):
        """Invariant: container tasks (init_workdir) load host AGENTS.md/agents without leaking host repo skills."""
        from core.subagents import SubagentTool

        harness = Harness(
            model=MockModel([("done", [])]),
            workspace_dir=self.project_dir,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        with patch.object(
            harness,
            "_create_environment",
            wraps=harness._create_environment,
        ) as create_env_spy:
            env, tool_registry, memory, _, _, _ = harness._setup_run(
                task_id="container_task",
                system_prompt="Base prompt",
                initial_instruction="Solve container task",
                initial_files={
                    "skills/container-skill/SKILL.md": "# Container Skill\nInside app.\n"
                },
                force_sandbox=True,
                init_workdir="/app",
            )
        try:
            # Host AGENTS.md and custom subagent presets still load
            self.assertIn(
                "SANDBOX_PROJECT_RULE: Always delegate review to reviewer.", memory.system_prompt
            )
            self.assertIn("Project custom sandbox reviewer", memory.system_prompt)
            # Negative: host repo skill path is NOT leaked into container prompt or allowed reads
            self.assertNotIn("proj-skill", memory.system_prompt)
            self.assertNotIn(str(self.project_dir), memory.system_prompt)
            self.assertEqual(create_env_spy.call_args.kwargs["extra_allowed_reads"], [])
            # Positive: skills inside the container workspace itself still load
            self.assertIn("container-skill: Container Skill", memory.system_prompt)
            subagent_tool = tool_registry.get("subagent")
            assert isinstance(subagent_tool, SubagentTool)
            self.assertNotIn("proj-skill", subagent_tool.skills_index)
            self.assertIn("container-skill: Container Skill", subagent_tool.skills_index)
        finally:
            env.teardown()

    def test_router_and_tui_state_use_project_dir_for_subagent_discovery_when_sandboxed(self):
        """Invariant: TUI router/state fallback discovers project subagents even with sandbox env dir."""
        from core.interactive import NullUI, TurnState
        from core.tui import TUIState

        harness = Harness(
            model=MockModel([("done", [])]),
            workspace_dir=self.project_dir,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        env, _, memory, tracer, _, _ = harness._setup_run(
            task_id="tui_sandbox",
            system_prompt="Base",
            initial_instruction="",
            initial_files={},
        )
        try:
            router = harness._make_router(
                memory,
                {},
                {},
                NullUI(),
                env.workspace_dir,
                tracer,
                TurnState(),
            )
            self.assertEqual(router.ctx.workspace, env.workspace_dir)
            self.assertEqual(router.ctx.subagents["reviewer"].scope, "project")
            self.assertEqual(
                router.ctx.subagents["reviewer"].description,
                "Project custom sandbox reviewer",
            )

            tui_state = harness._build_tui_state(
                TUIState(title="test"),
                env,
                {},
                {},
            )
            self.assertEqual(
                tui_state.subagents["reviewer"].description,
                "Project custom sandbox reviewer",
            )
        finally:
            env.teardown()

    def test_initial_files_sandbox_skips_host_project_skills_and_synthetic_harness_skips_host_agents(
        self,
    ):
        """Invariant: initial_files sandboxes do not leak host repo skills, and include_workspace=False omits host AGENTS.md."""
        from main import CliContext

        harness = Harness(
            model=MockModel([("done", [])]),
            workspace_dir=self.project_dir,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        env, _, memory, _, _, _ = harness._setup_run(
            task_id="synthetic_task",
            system_prompt="Base prompt",
            initial_instruction="Solve synthetic task",
            initial_files={
                "src/app.py": "print('hi')\n",
                "skills/local-skill/SKILL.md": "# Local Skill\nInside sandbox.\n",
            },
            force_sandbox=True,
        )
        try:
            self.assertNotIn("proj-skill", memory.system_prompt)
            self.assertNotIn(str(self.project_dir), memory.system_prompt)
            self.assertIn("local-skill: Local Skill", memory.system_prompt)
        finally:
            env.teardown()

        ctx = CliContext(
            model=MockModel([("done", [])]),
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            target_dir=self.project_dir,
        )
        synthetic_harness = ctx.harness(include_workspace=False)
        env2, _, mem2, _, _, _ = synthetic_harness._setup_run(
            task_id="mini_swe_synthetic",
            system_prompt="Base prompt",
            initial_instruction="Fix bug",
            initial_files={"src/app.py": "x = 1\n"},
            force_sandbox=True,
        )
        try:
            self.assertNotIn("SANDBOX_PROJECT_RULE", mem2.system_prompt)
            self.assertNotIn("proj-skill", mem2.system_prompt)
            self.assertNotIn(str(self.project_dir), mem2.system_prompt)
        finally:
            env2.teardown()

    def test_run_captures_patch_before_evaluator_mutation_and_across_commits(self):
        """Invariant: Harness.run captures agent commits and uncommitted changes before evaluator resets or test writes."""
        from core.types import EvalResult

        project_dir = Path(tempfile.mkdtemp(prefix="harness_patch_")).resolve()
        subprocess.run(["git", "init"], cwd=project_dir, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=project_dir, check=True)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"], cwd=project_dir, check=True
        )
        (project_dir / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "app.py"], cwd=project_dir, check=True)
        subprocess.run(
            ["git", "commit", "-m", "base"],
            cwd=project_dir,
            check=True,
            stdout=subprocess.DEVNULL,
        )

        class MutatingEvaluator:
            def evaluate(self, env, steps):
                # Simulate benchmark evaluators (e.g. Harbor) resetting HEAD and creating test files
                env.execute_bash("git reset --hard HEAD~1 >/dev/null 2>&1 || true")
                env.write_file("verifier_only.py", "VERIFIER = True\n")
                return EvalResult(passed=True, score=1.0, feedback="verified")

        script = [
            (
                "Update value and commit",
                [
                    ToolCall(
                        id="c1",
                        name="bash",
                        arguments={
                            "command": (
                                "python3 -c \"from pathlib import Path; Path('app.py').write_text('VALUE = 2\\n')\" "
                                "&& git add app.py && git commit -m 'agent fix'"
                            )
                        },
                    )
                ],
            ),
            ("Done", []),
        ]
        harness = Harness(
            model=MockModel(script),
            workspace_dir=project_dir,
            runs_dir=self.runs_dir,
            evaluator=MutatingEvaluator(),
            include_tool_docs=False,
            verbose=False,
        )
        result = harness.run(Task(id="patch_order", instruction="Fix VALUE"))
        self.assertTrue(result.passed)
        self.assertIsNotNone(result.patch_path)
        assert result.patch_path is not None
        patch_text = Path(result.patch_path).read_text(encoding="utf-8")
        self.assertIn("-VALUE = 1", patch_text)
        self.assertIn("+VALUE = 2", patch_text)
        self.assertNotIn("VERIFIER = True", patch_text)

        trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(trace_data["patch_diff"], patch_text)
        sys_prompt = trace_data["steps"][0]["prompt_messages"][0]["content"]
        self.assertNotIn(TOOL_CATALOGUE_ANCHOR, sys_prompt)

    def test_default_harness_omits_inspection_tools_on_main_but_provides_them_to_reviewer(self):
        """Invariant: main agent omits grep/glob/git_read by default while read-only reviewer still receives them."""
        seen_tools_per_call: list[list[str]] = []

        class RecordingDelegationModel:
            def generate(self, messages, tools):
                names = [t["function"]["name"] for t in tools]
                seen_tools_per_call.append(names)
                if len(seen_tools_per_call) == 1:
                    return (
                        "Delegate review",
                        [
                            ToolCall(
                                id="call_rev",
                                name="subagent",
                                arguments={"agent": "reviewer", "task": "Inspect files"},
                            )
                        ],
                    )
                return "Done.", []

        harness = Harness(
            model=RecordingDelegationModel(),
            workspace_dir=Path(tempfile.mkdtemp(prefix="subagent_inspect_")).resolve(),
            runs_dir=self.runs_dir,
            auto_discover_tools=False,
            verbose=False,
        )
        result = harness.run(Task(id="ro_subagent_tools", instruction="Review repo", max_steps=4))
        self.assertTrue(result.passed)
        self.assertEqual(len(seen_tools_per_call), 3)

        main_tools, reviewer_tools, _ = seen_tools_per_call
        for omitted in ("grep", "glob", "git_read"):
            self.assertNotIn(omitted, main_tools)
        self.assertEqual(set(reviewer_tools), {"read_file", "grep", "glob", "git_read"})

    def test_harness_tool_provider_lifecycle_and_lazy_mcp_skip(self):
        """Invariant: ToolProvider starts/tears down cleanly even on errors, and plugins.mcp stays unimported when unconfigured."""
        import sys

        events: list[str] = []

        class CustomTool:
            name = "prov_tool"
            description = "From provider"
            parameters = {"type": "object", "properties": {}}

            def execute(self):
                return 0, "from_provider"

        class CustomProvider:
            name = "custom"

            def startup(self, env):
                events.append("startup")

            def get_tools(self):
                return [CustomTool()]

            def prompt_summary(self):
                return "Custom Provider Summary"

            def teardown(self):
                events.append("teardown")

        empty_global = self.runs_dir.parent / "global_prov"
        sys.modules.pop("plugins.mcp", None)
        harness = Harness(
            model=MockModel(
                [
                    ("Use provider", [ToolCall(id="p1", name="prov_tool", arguments={})]),
                    ("Done", []),
                ]
            ),
            global_dir=empty_global,
            runs_dir=self.runs_dir,
            auto_discover_tools=False,
            tool_providers=[CustomProvider()],
            verbose=False,
        )
        result = harness.run(Task(id="prov_run", instruction="Use custom provider", max_steps=3))
        self.assertTrue(result.passed)
        self.assertEqual(events, ["startup", "teardown"])
        self.assertNotIn("plugins.mcp", sys.modules)

        trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
        self.assertIn(
            "Custom Provider Summary", trace_data["steps"][0]["prompt_messages"][0]["content"]
        )
        self.assertEqual(trace_data["steps"][0]["tool_results"][0]["output"], "from_provider")

        # Teardown runs even when model.generate errors out during a run
        events.clear()

        class FailingModel:
            def generate(self, messages, tools):
                raise RuntimeError("boom")

        failing_harness = Harness(
            model=FailingModel(),
            global_dir=empty_global,
            runs_dir=self.runs_dir,
            auto_discover_tools=False,
            tool_providers=[CustomProvider()],
            max_step_retries=0,
            step_retry_delay=0.0,
            verbose=False,
        )
        fail_result = failing_harness.run(Task(id="prov_fail", instruction="Fail", max_steps=2))
        self.assertFalse(fail_result.passed)
        self.assertEqual(fail_result.finish_reason, "error")
        self.assertEqual(events, ["startup", "teardown"])

        # Teardown also cleans up already-started providers if a later provider fails startup
        events.clear()

        class BrokenStartupProvider:
            name = "broken"

            def startup(self, env):
                raise RuntimeError("startup boom")

            def get_tools(self):
                return []

            def prompt_summary(self):
                return ""

            def teardown(self):
                events.append("broken_teardown")

        broken_harness = Harness(
            model=MockModel([]),
            global_dir=empty_global,
            runs_dir=self.runs_dir,
            auto_discover_tools=False,
            tool_providers=[CustomProvider(), BrokenStartupProvider()],
            verbose=False,
        )
        with self.assertRaises(RuntimeError):
            broken_harness.run(Task(id="prov_startup_fail", instruction="Fail", max_steps=2))
        self.assertEqual(events, ["startup", "teardown"])

    def test_harness_max_cost_usd_enforces_parent_and_subagent_budget_and_attribution(self):
        """Invariant: max_cost_usd caps parent + subagent spend, attributes trace/RunResult splits cleanly, and handles missing cost/negative validation."""
        from core.usage import UsageTelemetry

        empty_global = self.runs_dir / "empty_global"
        empty_global.mkdir(parents=True, exist_ok=True)

        # 1. Negative validation on Harness & Task max_cost_usd and CLI --max-cost.
        for bad_cost in (0, -0.5, True):
            with self.subTest(bad_cost=bad_cost):
                with self.assertRaises(ValueError):
                    Harness(
                        model=MockModel([]),
                        global_dir=empty_global,
                        runs_dir=self.runs_dir,
                        max_cost_usd=bad_cost,
                    )
                with self.assertRaises(ValueError):
                    Harness(
                        model=MockModel([]),
                        global_dir=empty_global,
                        runs_dir=self.runs_dir,
                        verbose=False,
                    ).run(Task(id="bad_cost", instruction="nope", max_cost_usd=bad_cost))

        from main import _build_arg_parser, _resolve_cli_context

        parser = _build_arg_parser()
        with self.assertRaises(ValueError):
            _resolve_cli_context(
                parser.parse_args(
                    [
                        "--max-cost",
                        "0",
                        "--dir",
                        str(self.runs_dir),
                        "--global-dir",
                        str(empty_global),
                    ]
                )
            )

        # 2. Parent-only spend cap halts cleanly after crossing max_cost_usd and persists trace.
        parent_only_model = MockModel(
            [
                (
                    "Call bash 1",
                    [ToolCall(id="b1", name="bash", arguments={"command": "echo one"})],
                ),
                (
                    "Call bash 2",
                    [ToolCall(id="b2", name="bash", arguments={"command": "echo two"})],
                ),
                ("Should not reach step 3", []),
            ]
        )
        orig_gen = parent_only_model.generate
        parent_costs = [0.02, 0.035, 0.05]

        def gen_parent_cost(messages, tools):
            idx = parent_only_model.step_idx
            parent_only_model._update_usage(
                {"prompt_tokens": 100, "completion_tokens": 20, "cost": parent_costs[idx]}
            )
            return orig_gen(messages, tools)

        parent_only_model.generate = gen_parent_cost
        h_parent = Harness(
            model=parent_only_model,
            global_dir=empty_global,
            runs_dir=self.runs_dir,
            max_cost_usd=0.05,
            verbose=False,
        )
        res_parent = h_parent.run(Task(id="cost_parent_only", instruction="Run steps", max_steps=5))
        self.assertFalse(res_parent.passed)
        self.assertEqual(res_parent.finish_reason, "cost_limit")
        self.assertEqual(res_parent.total_steps, 2)
        self.assertAlmostEqual(res_parent.total_cost_usd or 0.0, 0.055, places=8)
        self.assertAlmostEqual(res_parent.parent_cost_usd or 0.0, 0.055, places=8)
        self.assertIsNone(res_parent.subagent_cost_usd)
        self.assertEqual(res_parent.subagent_steps, 0)

        # 3. Parent + subagent rollup caps child mid-flight and records explicit trace/RunResult attribution.
        class _BudgetTrackedEndpointModel(UsageTelemetry):
            endpoint = "https://openrouter.ai/api/v1"
            model = "budget-model"

            def __init__(self):
                self._init_cache_telemetry()
                self.parent_calls = 0
                self.child_calls = 0

            def generate(self, messages, tools):
                tool_names = {t["function"]["name"] for t in tools}
                if "subagent" in tool_names:
                    self.parent_calls += 1
                    self._update_usage(
                        {
                            "prompt_tokens": 200,
                            "completion_tokens": 40,
                            "cached_tokens": 50,
                            "cost": 0.02,
                        }
                    )
                    if self.parent_calls == 1:
                        return "Delegate", [
                            ToolCall(
                                id="sub1",
                                name="subagent",
                                arguments={"agent": "explore", "task": "Inspect workspace"},
                            )
                        ]
                    return "Parent step 2 should not run", []
                self.child_calls += 1
                self._update_usage(
                    {
                        "prompt_tokens": 80,
                        "completion_tokens": 15,
                        "cached_tokens": 20,
                        "cost": 0.02,
                    }
                )
                return "Child step", [
                    ToolCall(id=f"rf_{self.child_calls}", name="glob", arguments={"pattern": "*"})
                ]

        combo_model = _BudgetTrackedEndpointModel()
        h_sub = Harness(
            model=combo_model,
            global_dir=empty_global,
            runs_dir=self.runs_dir,
            max_cost_usd=0.05,
            verbose=False,
        )
        res_sub = h_sub.run(Task(id="cost_with_sub", instruction="Inspect project", max_steps=5))
        self.assertFalse(res_sub.passed)
        self.assertEqual(res_sub.finish_reason, "cost_limit")
        self.assertEqual(res_sub.total_steps, 1)
        self.assertEqual(combo_model.parent_calls, 1)
        self.assertEqual(res_sub.subagent_steps, 2)
        self.assertEqual(res_sub.subagent_prompt_tokens, 160)
        self.assertEqual(res_sub.subagent_completion_tokens, 30)
        self.assertEqual(res_sub.subagent_cached_tokens, 40)
        self.assertAlmostEqual(res_sub.parent_cost_usd or 0.0, 0.02, places=8)
        self.assertAlmostEqual(res_sub.subagent_cost_usd or 0.0, 0.04, places=8)
        self.assertAlmostEqual(res_sub.total_cost_usd or 0.0, 0.06, places=8)

        trace_data = json.loads(Path(res_sub.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(trace_data["finish_reason"], "cost_limit")
        self.assertEqual(trace_data["telemetry"]["parent"]["steps"], 1)
        self.assertEqual(trace_data["telemetry"]["parent"]["prompt_tokens"], 200)
        self.assertAlmostEqual(trace_data["telemetry"]["parent"]["total_cost_usd"], 0.02, places=8)
        self.assertEqual(trace_data["telemetry"]["subagents"]["steps"], 2)
        self.assertEqual(trace_data["telemetry"]["subagents"]["prompt_tokens"], 160)
        self.assertAlmostEqual(
            trace_data["telemetry"]["subagents"]["total_cost_usd"], 0.04, places=8
        )

        trace_md = (Path(res_sub.trace_path).parent / "trace.md").read_text(encoding="utf-8")
        self.assertIn("- **Subagents**: 2 steps (160 in / 30 out, $0.0400)", trace_md)

        # Verify child subagent trace itself finalized with finish_reason="cost_limit".
        sub_traces = list((Path(res_sub.trace_path).parent / "subagents").glob("*/trace.json"))
        self.assertEqual(len(sub_traces), 1)
        child_trace = json.loads(sub_traces[0].read_text(encoding="utf-8"))
        self.assertEqual(child_trace["finish_reason"], "cost_limit")

        # 4. Graceful continuation without cost telemetry + CLI --max-cost propagation.
        cli_ctx = _resolve_cli_context(
            parser.parse_args(
                [
                    "--max-cost",
                    "0.75",
                    "--dir",
                    str(self.runs_dir),
                    "--global-dir",
                    str(empty_global),
                ]
            )
        )
        self.assertEqual(cli_ctx.max_cost_usd, 0.75)
        self.assertEqual(cli_ctx.harness().max_cost_usd, 0.75)

        nocost_model = MockModel(
            [
                ("Call bash", [ToolCall(id="b1", name="bash", arguments={"command": "echo ok"})]),
                ("Finished without cost", []),
            ]
        )
        h_nocost = Harness(
            model=nocost_model,
            global_dir=empty_global,
            runs_dir=self.runs_dir,
            max_cost_usd=0.05,
            verbose=False,
        )
        res_nocost = h_nocost.run(
            Task(id="cost_missing", instruction="No cost telemetry", max_steps=5)
        )
        self.assertTrue(res_nocost.passed)
        self.assertEqual(res_nocost.finish_reason, "completed")
        self.assertIsNone(res_nocost.total_cost_usd)

    def test_setup_run_directory_uses_utc_timestamp(self):
        """Invariant: run_dir folder timestamps use UTC so they match started_at and trace timestamps."""
        from datetime import datetime, timezone

        fake_utc_now = datetime(2026, 12, 10, 18, 10, 55, tzinfo=timezone.utc)
        harness = Harness(model=MockModel([("ok", [])]), runs_dir=self.runs_dir, verbose=False)
        with patch("core.harness.datetime") as mock_dt:
            mock_dt.now.return_value = fake_utc_now
            env, _, _, tracer, _, run_dir = harness._setup_run(
                task_id="utc_check",
                system_prompt="sys",
                initial_instruction="hi",
                initial_files={},
            )
            env.teardown()

        mock_dt.now.assert_called_once_with(timezone.utc)
        self.assertRegex(run_dir.name, r"^utc_check_20261210_181055_[0-9a-f]{6}$")
        self.assertTrue(tracer.started_at.endswith("Z"))


class TestHarnessSubpackageDecomposition(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.runs_dir = self.root / "runs"
        self.global_dir = self.root / "global"
        self.global_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_harness_subpackage_facade_reexports_and_collaborators(self):
        """Invariant: core.harness facade preserves all public/test exports and submodule identities."""
        import core.harness as harness_pkg
        from core.harness import checkpoint, interactive, models, orchestrator, tools

        for symbol in harness_pkg.__all__:
            self.assertTrue(hasattr(harness_pkg, symbol), f"Missing facade export: {symbol}")

        self.assertIs(harness_pkg.Harness, orchestrator.Harness)
        self.assertIs(harness_pkg.ModelSessionManager, models.ModelSessionManager)
        self.assertIs(harness_pkg.EMPTY_SPEC_ERROR, models.EMPTY_SPEC_ERROR)
        self.assertIs(harness_pkg.ToolBootstrapper, tools.ToolBootstrapper)
        self.assertIs(harness_pkg.run_from_checkpoint, checkpoint.run_from_checkpoint)
        self.assertIs(
            harness_pkg.resolve_checkpoint_subagent_tool,
            checkpoint.resolve_checkpoint_subagent_tool,
        )
        self.assertIs(harness_pkg.make_router, interactive.make_router)
        self.assertIs(
            harness_pkg.dispatch_interactive_input, interactive.dispatch_interactive_input
        )
        self.assertIs(harness_pkg.build_tui_state, interactive.build_tui_state)
        self.assertIs(harness_pkg.replay_resumed_session, interactive.replay_resumed_session)
        self.assertIs(harness_pkg.run_tui_session, interactive.run_tui_session)
        # Backwards-compatible non-__all__ symbols used by tests and callers
        self.assertIs(harness_pkg.Task, Task)
        self.assertTrue(hasattr(harness_pkg, "DockerEnvironment"))
        self.assertTrue(hasattr(harness_pkg, "datetime"))

        harness = Harness(
            model=MockModel([("ok", [])]),
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            verbose=False,
        )
        self.assertIsInstance(harness._models, models.ModelSessionManager)
        self.assertIsInstance(harness._tool_bootstrapper, tools.ToolBootstrapper)

    def test_model_session_manager_validation_and_negative_paths(self):
        """ModelSessionManager enforces strict validation on specs, indices, and missing auth flows."""
        from core.harness.models import EMPTY_SPEC_ERROR

        model = MockModel([("ok", [])])
        harness = Harness(
            model=model,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            verbose=False,
        )

        ok_empty, msg_empty, kept_model = harness.switch_model("   ")
        self.assertFalse(ok_empty)
        self.assertEqual(msg_empty, EMPTY_SPEC_ERROR)
        self.assertIs(kept_model, model)

        ok_bad_type, msg_bad_type, kept_model2 = harness._models.canonical_model_spec(123)  # type: ignore[arg-type]
        self.assertFalse(ok_bad_type)
        self.assertIsNone(msg_bad_type)
        self.assertEqual(kept_model2, "Expected model spec as str or dict, got int")

        ok_oob, msg_oob, kept_model3 = harness.switch_model("99999")
        self.assertFalse(ok_oob)
        self.assertIn("out of range", msg_oob)
        self.assertIs(kept_model3, model)

        ok_flow, msg_flow = harness.login_provider_flow("openai")
        self.assertFalse(ok_flow)
        self.assertEqual(msg_flow, "No interactive auth plugin registered for 'openai'.")

    def test_tool_bootstrapper_negative_timeout_and_reverse_teardown(self):
        """ToolBootstrapper rejects invalid bash_timeout, honors enable_plugins=False, and tears down in reverse."""
        harness = Harness(
            model=MockModel([("ok", [])]),
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            enable_plugins=False,
            verbose=False,
        )
        self.assertEqual(harness._tool_bootstrapper.discover_enabled_plugins(self.root), {})

        env = Environment(workspace_dir=self.root, logs_dir=self.root / "logs")
        try:
            with self.assertRaises(ValueError) as ctx:
                harness._init_tools(env, bash_timeout=0)
            self.assertEqual(
                str(ctx.exception), "Unsupported bash_timeout: 0. Must be greater than 0."
            )
        finally:
            env.teardown()

        order: list[str] = []

        class _Provider:
            def __init__(self, name: str, fail: bool = False):
                self.name = name
                self._fail = fail

            def startup(self, env):
                pass

            def get_tools(self):
                return []

            def teardown(self):
                order.append(self.name)
                if self._fail:
                    raise RuntimeError("boom")

        harness._active_tool_providers = [
            _Provider("first"),
            _Provider("second", fail=True),
            _Provider("third"),
        ]
        harness._teardown_tool_providers()
        self.assertEqual(order, ["third", "second", "first"])
        self.assertEqual(harness._active_tool_providers, [])

    def test_interactive_helpers_replay_missing_session_and_dispatch(self):
        """Interactive helpers cleanly handle missing resume targets and command dispatch."""
        from core.harness.interactive import replay_resumed_session

        harness = Harness(
            model=MockModel([("ok", [])]),
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            verbose=False,
        )
        memory = Memory(system_prompt="sys", user_prompt="init")
        messages_added: list[str] = []

        class _FakeState:
            def add_system(self, msg: str) -> None:
                messages_added.append(msg)

        step_no_resume = replay_resumed_session(harness, _FakeState(), memory, resume=False)
        self.assertEqual(step_no_resume, 1)
        self.assertEqual(messages_added, [])

        step_missing = replay_resumed_session(
            harness, _FakeState(), memory, resume="nonexistent_session_id"
        )
        self.assertEqual(step_missing, 1)
        self.assertEqual(len(messages_added), 1)
        self.assertIn("Could not resume session", messages_added[0])

        self.assertEqual(harness._dispatch_interactive_input("/exit", memory, {}), "exit")
        self.assertEqual(harness._dispatch_interactive_input("/help", memory, {}), "skip")
        self.assertEqual(harness._dispatch_interactive_input("hello", memory, {}), "turn")


if __name__ == "__main__":
    unittest.main()
