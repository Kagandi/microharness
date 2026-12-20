import tempfile
import unittest
from pathlib import Path

from core.defaults import load_defaults
from core.harness import Harness
from core.loop import AgentLoop
from core.memory import (
    COMPACTION_BRIDGE_CONTENT,
    COMPACTION_CONTINUE_CONTENT,
    COMPACTION_SUMMARY_HEADER,
    DEFAULT_COMPACTION_SOFT_PRUNE_MIN_CHARS,
    DEFAULT_COMPACTION_SUMMARY_ITEM_MAX_CHARS,
    DEFAULT_COMPACTION_SUMMARY_MAX_ACTIONS,
    DEFAULT_COMPACTION_SUMMARY_MAX_CHARS,
    DEFAULT_COMPACTION_SUMMARY_MAX_ERRORS,
    DEFAULT_COMPACTION_SUMMARY_MAX_FINDINGS,
    DEFAULT_COMPACTION_SUMMARY_MAX_FOLLOWUPS,
    DEFAULT_COMPACTION_SUMMARY_MIN_CHARS,
    DEFAULT_COMPACTION_TARGET_RATIO,
    DEFAULT_COMPACTION_TOMBSTONE_PREVIEW_CHARS,
    TOOL_TOMBSTONE_PREFIX,
    HeuristicCompactor,
    Memory,
    format_compact_num,
)
from core.model import MockModel
from core.tools import ToolRegistry
from core.types import Message, Task, ToolCall, ToolResult


class TestMemory(unittest.TestCase):
    def test_initial_messages(self):
        mem = Memory(system_prompt="SYS", user_prompt="TASK")
        msgs = mem.get_messages()
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0].role, "system")
        self.assertEqual(msgs[0].content, "SYS")
        self.assertEqual(msgs[1].role, "user")
        self.assertEqual(msgs[1].content, "TASK")

    def test_compaction_inert_when_under_budget(self):
        mem = Memory(
            system_prompt="System instructions",
            user_prompt="Task goal",
            max_context_tokens=250,
        )
        mem.add_assistant("Short response")
        mem.add_tool_result(ToolResult(call_id="c1", output="Short output"))

        # Invariant: Compaction does nothing when below max_context_tokens
        compacted = mem.compact_if_needed()
        self.assertFalse(compacted)
        self.assertEqual(mem.messages[-1].content, "Short output")

    def test_compaction_never_corrupts_system_or_task_prompts(self):
        huge_system = "SYSTEM_CRITICAL_INVARIANT_" * 50
        huge_task = "TASK_CRITICAL_GOAL_" * 50

        # Budget is lower than initial prompts
        mem = Memory(
            system_prompt=huge_system,
            user_prompt=huge_task,
            max_context_tokens=25,
            keep_recent_turns=2,
        )
        mem.add_assistant("Step 1 thought")
        mem.add_tool_result(ToolResult(call_id="c1", output="Bloated log " * 50))
        mem.add_assistant("Recent thought")
        mem.add_tool_result(ToolResult(call_id="c2", output="Recent observation"))

        compacted = mem.compact_if_needed()
        self.assertTrue(compacted)

        # Invariant: System and Task prompts are 100% byte-for-byte identical
        self.assertEqual(mem.messages[0].content, huge_system)
        self.assertEqual(mem.messages[1].content, huge_task)

    def test_compaction_preserves_recent_turns_and_summarizes_middle(self):
        mem = Memory(
            system_prompt="SYS",
            user_prompt="GOAL",
            max_context_tokens=40,
            keep_recent_turns=2,
        )

        # Middle turn
        mem.add_assistant("My crucial plan for step 1")
        mem.add_tool_result(ToolResult(call_id="c1", output="X" * 300))

        # Recent turns
        mem.add_assistant("Recent turn thought")
        mem.add_tool_result(ToolResult(call_id="c2", output="Recent observation"))

        compacted = mem.compact_if_needed()
        self.assertTrue(compacted)

        # Invariant: Prefix stays immutable and middle is collapsed into a role-hygienic summary
        self.assertEqual(mem.messages[0].content, "SYS")
        self.assertEqual(mem.messages[1].content, "GOAL")
        self.assertEqual(len(mem.messages), 6)
        self.assertEqual(
            [m.role for m in mem.messages],
            ["system", "user", "assistant", "user", "assistant", "tool"],
        )
        self.assertEqual(mem.messages[2].content, COMPACTION_BRIDGE_CONTENT)
        self.assertTrue(mem.messages[3].content.startswith(COMPACTION_SUMMARY_HEADER))
        self.assertIn("My crucial plan for step 1", mem.messages[3].content)
        self.assertNotIn("X" * 300, mem.messages[3].content)

        # Invariant: Recent turns are NOT pruned
        self.assertEqual(mem.messages[-2].content, "Recent turn thought")
        self.assertEqual(mem.messages[-1].content, "Recent observation")

    def test_stats_metrics(self):
        mem = Memory(
            system_prompt="SYS",
            user_prompt="TASK",
            max_context_tokens=250,
            trigger_ratio=0.80,
        )
        mem.add_assistant("reply", [])
        mem.add_tool_result(ToolResult(call_id="c1", output="tool_out"))

        s = mem.stats()
        self.assertEqual(s["total_messages"], 4)
        self.assertEqual(s["by_role"]["system"], 1)
        self.assertEqual(s["by_role"]["user"], 1)
        self.assertEqual(s["by_role"]["assistant"], 1)
        self.assertEqual(s["by_role"]["tool"], 1)
        self.assertEqual(s["trigger_ratio"], 0.80)
        self.assertEqual(s["trigger_threshold_tokens"], 200)
        self.assertEqual(s["max_context_tokens"], 250)
        self.assertGreater(s["estimated_tokens"], 0)
        self.assertGreater(s["usage_pct"], 0.0)

    def test_compaction_triggers_at_high_water_mark_ratio(self):
        # max_context_tokens = 250, trigger_ratio = 0.80 -> threshold is 200 tokens (800 chars)
        mem = Memory(
            system_prompt="SYS",
            user_prompt="GOAL",
            max_context_tokens=250,
            trigger_ratio=0.80,
            keep_recent_turns=1,
        )
        # Add 750 characters of middle tool output -> total chars ~ 760 (< 800)
        mem.add_assistant("Plan")
        mem.add_tool_result(ToolResult(call_id="c1", output="X" * 750))
        mem.add_assistant("Recent")

        # 760 chars <= 800 chars -> should not trigger yet
        self.assertFalse(mem.compact_if_needed(force=False))

        # Add another 100 chars -> total chars ~ 860 (> 800 chars threshold, but < 1000 chars max)
        mem.add_tool_result(ToolResult(call_id="c2", output="Y" * 100))
        mem.add_assistant("Latest")

        # Invariant: Compaction triggers proactively at 80% (200 tokens / 800 chars), well before hitting 100%
        self.assertTrue(mem.compact_if_needed(force=False))
        # Verify middle turns were replaced by role-hygienic structured summary
        self.assertEqual(mem.messages[2].role, "assistant")
        self.assertEqual(mem.messages[2].content, COMPACTION_BRIDGE_CONTENT)
        self.assertEqual(mem.messages[3].role, "user")
        self.assertTrue(mem.messages[3].content.startswith(COMPACTION_SUMMARY_HEADER))
        self.assertNotIn("X" * 750, mem.messages[3].content)
        self.assertEqual(mem.messages[-1].content, "Latest")

    def test_drop_incomplete_tool_turn_removes_dangling_tool_calls(self):
        """Invariant: an interrupted tool turn is trimmed so the next request stays valid."""
        mem = Memory(system_prompt="SYS", user_prompt="TASK")
        mem.add_assistant("working", [ToolCall(id="c1", name="bash", arguments={"command": "ls"})])
        self.assertEqual([m.role for m in mem.get_messages()], ["system", "user", "assistant"])

        removed = mem.drop_incomplete_tool_turn()

        self.assertEqual(removed, 1)
        self.assertEqual(
            [m.role for m in mem.get_messages()],
            ["system", "user"],
            "the unmatched assistant tool_call must not survive an interruption",
        )

    def test_drop_incomplete_tool_turn_keeps_complete_turns(self):
        """Invariant: a fully answered tool turn is never discarded."""
        mem = Memory(system_prompt="SYS", user_prompt="TASK")
        mem.add_assistant("working", [ToolCall(id="c1", name="bash", arguments={"command": "ls"})])
        mem.add_tool_result(ToolResult(call_id="c1", output="files"))

        self.assertEqual(mem.drop_incomplete_tool_turn(), 0)
        self.assertEqual(
            [m.role for m in mem.get_messages()], ["system", "user", "assistant", "tool"]
        )

    def test_drop_incomplete_tool_turn_noop_without_tool_calls(self):
        """Invariant: a plain assistant reply (no tool calls) is left intact."""
        mem = Memory(system_prompt="SYS", user_prompt="TASK")
        mem.add_assistant("all done", [])
        self.assertEqual(mem.drop_incomplete_tool_turn(), 0)
        self.assertEqual(len(mem.get_messages()), 3)

    def test_reset_and_force_compact(self):
        mem = Memory(
            system_prompt="SYS_PROMPT",
            user_prompt="INITIAL",
            max_context_tokens=1250,
            keep_recent_turns=2,
        )
        mem.add_assistant("Plan", [ToolCall(id="c1", name="bash", arguments={})])
        mem.add_tool_result(ToolResult(call_id="c1", output="A" * 200))
        mem.add_assistant("Recent", [])
        mem.add_tool_result(ToolResult(call_id="c2", output="Recent obs"))

        # Under budget: standard compact does nothing
        self.assertFalse(mem.compact_if_needed(force=False))

        # Force compact: summarizes middle even under budget
        self.assertTrue(mem.compact_if_needed(force=True))
        self.assertEqual(mem.messages[2].role, "assistant")
        self.assertEqual(mem.messages[2].content, COMPACTION_BRIDGE_CONTENT)
        self.assertEqual(mem.messages[3].role, "user")
        self.assertTrue(mem.messages[3].content.startswith(COMPACTION_SUMMARY_HEADER))
        self.assertNotIn("A" * 200, mem.messages[3].content)

        # Reset: preserves system prompt, clears history
        mem.reset(new_instruction="FRESH_START")
        msgs = mem.get_messages()
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0].content, "SYS_PROMPT")
        self.assertEqual(msgs[1].content, "FRESH_START")

    def test_add_user(self):
        mem = Memory(system_prompt="SYS", user_prompt="Initial")
        mem.add_user("Next turn from user")
        msgs = mem.get_messages()
        self.assertEqual(len(msgs), 3)
        self.assertEqual(msgs[-1].role, "user")
        self.assertEqual(msgs[-1].content, "Next turn from user")

    def test_compaction_with_no_system_prompt(self):
        # When system_prompt is empty, only initial user prompt is at index 0
        mem = Memory(
            system_prompt="", user_prompt="TASK", max_context_tokens=25, keep_recent_turns=1
        )
        mem.add_assistant("Step 1")
        mem.add_tool_result(ToolResult(call_id="c1", output="A" * 300))
        mem.add_assistant("Recent")

        self.assertTrue(mem.compact_if_needed(force=True))
        # Initial user task is preserved
        self.assertEqual(mem.messages[0].role, "user")
        self.assertEqual(mem.messages[0].content, "TASK")
        # Middle turns replaced by role-hygienic structured compaction summary
        self.assertEqual(mem.messages[1].role, "assistant")
        self.assertEqual(mem.messages[1].content, COMPACTION_BRIDGE_CONTENT)
        self.assertEqual(mem.messages[2].role, "user")
        self.assertTrue(mem.messages[2].content.startswith(COMPACTION_SUMMARY_HEADER))
        self.assertNotIn("A" * 300, mem.messages[2].content)
        # Recent turn is preserved
        self.assertEqual(mem.messages[-1].content, "Recent")

    def test_compaction_prunes_thinking_tags_and_extra_fields(self):
        mem = Memory(
            system_prompt="SYS",
            user_prompt="TASK",
            max_context_tokens=25,
            keep_recent_turns=4,
        )
        # Turn 1 (compacted): thinking with actual response and tool call
        mem.add_assistant(
            "<think>Analyzing dependencies and planning changes...</think>I will now inspect the project.",
            [ToolCall(id="c1", name="bash", arguments={"command": "ls"})],
            extra_fields={"reasoning_content": "secret chain 1"},
        )
        mem.add_tool_result(ToolResult(call_id="c1", output="output1"))

        # Turn 2 (retained older assistant turn): thinking + extra_fields reasoning
        mem.add_assistant(
            "<thinking>\nInternal step-by-step reasoning that should be discarded.\n</thinking>Checked status.",
            [ToolCall(id="c2", name="bash", arguments={"command": "pwd"})],
            extra_fields={
                "reasoning_content": "stale reasoning text",
                "reasoning": "stale summary",
                "reasoning_details": [{"type": "reasoning.text", "text": "detail"}],
                "provider_tag": "keep_me",
            },
        )
        mem.add_tool_result(ToolResult(call_id="c2", output="output2"))

        # Turn 3 (latest active assistant turn): should keep thinking and extra_fields intact
        mem.add_assistant(
            "<think>Recent reasoning stream</think>Recent answer",
            [ToolCall(id="c3", name="bash", arguments={"command": "echo ok"})],
            extra_fields={"reasoning_content": "active reasoning"},
        )
        mem.add_tool_result(ToolResult(call_id="c3", output="recent output"))

        self.assertTrue(mem.compact_if_needed(force=True))

        messages = mem.get_messages()
        # Compacted summary preserves visible finding and drops <think> content
        self.assertEqual(messages[2].role, "assistant")
        self.assertEqual(messages[2].content, COMPACTION_BRIDGE_CONTENT)
        summary = messages[3].content
        self.assertTrue(summary.startswith(COMPACTION_SUMMARY_HEADER))
        self.assertIn("I will now inspect the project.", summary)
        self.assertNotIn("Analyzing dependencies", summary)

        # Older retained assistant turn: <thinking> and reasoning extra_fields pruned, non-reasoning kept
        older_asst = messages[4]
        self.assertEqual(older_asst.content, "Checked status.")
        self.assertEqual(older_asst.extra_fields, {"provider_tag": "keep_me"})

        # Latest active assistant turn: reasoning intact
        latest_asst = messages[6]
        self.assertEqual(latest_asst.content, "<think>Recent reasoning stream</think>Recent answer")
        self.assertEqual(latest_asst.extra_fields, {"reasoning_content": "active reasoning"})

    def test_compaction_retains_structured_findings_errors_and_log_paths(self):
        mem = Memory(
            system_prompt="SYS",
            user_prompt="TASK",
            max_context_tokens=2000,
            keep_recent_turns=1,
        )
        mem.add_assistant(
            "Running tests",
            [ToolCall(id="c1", name="bash", arguments={"command": "pytest -q"})],
        )
        mem.add_tool_result(
            ToolResult(
                call_id="c1",
                output="Log line\n" * 30,
                raw_log_path="/logs/step_01_bash_c1.log",
            )
        )
        mem.add_assistant(
            "Inspecting failure",
            [ToolCall(id="c2", name="read_file", arguments={"path": "core/app.py"})],
        )
        mem.add_tool_result(
            ToolResult(
                call_id="c2",
                output="def broken():\n    raise ValueError('bad config')\n",
                raw_log_path=None,
            )
        )
        mem.add_assistant("Recent")

        self.assertTrue(mem.compact_if_needed(force=True))

        msgs = mem.get_messages()
        self.assertEqual(len(msgs), 5)
        self.assertEqual(msgs[2].role, "assistant")
        self.assertEqual(msgs[2].content, COMPACTION_BRIDGE_CONTENT)
        summary = msgs[3].content
        self.assertTrue(summary.startswith(COMPACTION_SUMMARY_HEADER))
        self.assertIn("bash(pytest -q)", summary)
        self.assertIn("/logs/step_01_bash_c1.log", summary)
        self.assertIn("read_file(core/app.py)", summary)
        self.assertIn("bad config", summary)
        self.assertIn("Errors / warnings:", summary)

    def test_prefix_immutability_across_normal_turns_and_compaction_boundaries(self):
        mem = Memory(
            system_prompt="SYS",
            user_prompt="TASK",
            max_context_tokens=500,
            keep_recent_turns=1,
        )
        mem.record_modified_file("src/main.py")
        mem.add_assistant("Step 1")
        mem.add_tool_result(ToolResult(call_id="c1", output="ok1"))

        # Normal turns under budget must NOT insert index-2 ledger or mutate prefix
        self.assertFalse(mem.compact_if_needed(force=False))
        self.assertEqual(len(mem.messages), 4)
        self.assertEqual(mem.messages[0].content, "SYS")
        self.assertEqual(mem.messages[1].content, "TASK")
        self.assertEqual(mem.messages[2].content, "Step 1")
        self.assertEqual(mem.messages[3].content, "ok1")

        # Recording another modified file during normal turns leaves messages untouched
        mem.record_modified_file("src/utils.py")
        self.assertFalse(mem.compact_if_needed(force=False))
        self.assertEqual([m.content for m in mem.messages], ["SYS", "TASK", "Step 1", "ok1"])

        # Add recent turn and force compaction boundary
        mem.add_assistant("Recent")
        self.assertTrue(mem.compact_if_needed(force=True))

        msgs = mem.get_messages()
        self.assertEqual(msgs[0].role, "system")
        self.assertEqual(msgs[0].content, "SYS")
        self.assertEqual(msgs[1].role, "user")
        self.assertEqual(msgs[1].content, "TASK")
        self.assertEqual(msgs[2].role, "assistant")
        self.assertEqual(msgs[2].content, COMPACTION_BRIDGE_CONTENT)
        summary1 = msgs[3].content
        self.assertTrue(summary1.startswith(COMPACTION_SUMMARY_HEADER))
        self.assertIn("Modified files: src/main.py, src/utils.py", summary1)

        # Normal turns after compaction must NOT mutate summary1 in-place
        mem.record_modified_file("tests/test_main.py")
        mem.add_tool_result(ToolResult(call_id="c2", output="ok2"))
        self.assertFalse(mem.compact_if_needed(force=False))
        self.assertEqual(mem.messages[3].content, summary1)

        # Calling compact_if_needed(force=True) with no new middle turns is a no-op (keeps summary1 immutable)
        mem2_msgs_before = [m.content for m in mem.messages]
        # Note: here recent is [assistant("Recent"), tool("ok2")] with keep_recent_turns=1;
        # walking back avoids orphaning tool("ok2") so split_idx lands after summary1 -> no new middle turns.
        self.assertFalse(mem.compact_if_needed(force=True))
        self.assertEqual([m.content for m in mem.messages], mem2_msgs_before)

        # Adding another turn moves [Recent, ok2] into middle and updates summary at new boundary
        mem.add_assistant("Latest")
        self.assertTrue(mem.compact_if_needed(force=True))
        msgs_after = mem.get_messages()
        self.assertEqual(msgs_after[0].content, "SYS")
        self.assertEqual(msgs_after[1].content, "TASK")
        self.assertEqual(msgs_after[2].content, COMPACTION_BRIDGE_CONTENT)
        self.assertIn(
            "Modified files: src/main.py, src/utils.py, tests/test_main.py",
            msgs_after[3].content,
        )
        self.assertNotIn(COMPACTION_BRIDGE_CONTENT, msgs_after[3].content)
        self.assertEqual(msgs_after[-1].content, "Latest")

        # Stats reflect modified files and reset clears them
        self.assertEqual(
            mem.stats()["modified_files"],
            ["src/main.py", "src/utils.py", "tests/test_main.py"],
        )
        mem.reset(new_instruction="NEW_TASK")
        self.assertEqual(mem.stats()["modified_files"], [])
        self.assertIsNone(mem.stats()["calibrated_prompt_tokens"])

    def test_message_from_dict_deserialization(self):
        """Invariant: Message.from_dict deserializes all message shapes, tool calls, and handles malformed args."""
        # 1. Plain user message
        m1 = Message.from_dict({"role": "user", "content": "hello world"})
        self.assertEqual(m1.role, "user")
        self.assertEqual(m1.content, "hello world")
        self.assertIsNone(m1.tool_calls)
        self.assertIsNone(m1.tool_call_id)

        # 2. Assistant message with function tool call (JSON string arguments)
        m2 = Message.from_dict(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command": "pwd"}'},
                        "extra_content": "some_extra",
                    }
                ],
            }
        )
        self.assertEqual(m2.role, "assistant")
        self.assertIsNotNone(m2.tool_calls)
        self.assertEqual(len(m2.tool_calls), 1)
        tc1 = m2.tool_calls[0]
        self.assertEqual(tc1.id, "call_1")
        self.assertEqual(tc1.name, "bash")
        self.assertEqual(tc1.arguments, {"command": "pwd"})
        self.assertEqual(tc1.extra_content, "some_extra")

        # 3. Direct dictionary arguments (non-standard / alternative format)
        m3 = Message.from_dict(
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "call_2", "name": "read_file", "arguments": {"path": "a.txt"}}
                ],
            }
        )
        self.assertEqual(m3.tool_calls[0].arguments, {"path": "a.txt"})

        # 4. Malformed JSON string arguments fallback
        m4 = Message.from_dict(
            {
                "role": "assistant",
                "tool_calls": [{"id": "call_3", "name": "custom", "arguments": "not valid json"}],
            }
        )
        self.assertEqual(m4.tool_calls[0].arguments, {"raw": "not valid json"})

        # 5. Tool result message with tool_call_id and raw_log_path
        m5 = Message.from_dict(
            {
                "role": "tool",
                "content": "output text",
                "tool_call_id": "call_1",
                "raw_log_path": "/tmp/raw.log",
            }
        )
        self.assertEqual(m5.role, "tool")
        self.assertEqual(m5.content, "output text")
        self.assertEqual(m5.tool_call_id, "call_1")
        self.assertEqual(m5.raw_log_path, "/tmp/raw.log")

    def test_memory_restore_messages(self):
        """Invariant: restore_messages reconstructs history and properly handles system prompt refresh."""
        mem = Memory(system_prompt="OLD_SYSTEM", user_prompt="OLD_USER")

        # 1. Restoring empty list is a no-op
        mem.restore_messages([])
        self.assertEqual(len(mem.get_messages()), 2)

        # 2. Restoring with refresh_system_prompt when messages start with system message
        restored = [
            Message(role="system", content="OLD_PERSISTED_SYSTEM"),
            Message(role="user", content="Turn 1 prompt"),
            Message(role="assistant", content="Turn 1 reply"),
        ]
        mem.restore_messages(restored, refresh_system_prompt="NEW_UPDATED_SYSTEM")
        msgs = mem.get_messages()
        self.assertEqual(len(msgs), 3)
        self.assertEqual(msgs[0].role, "system")
        self.assertEqual(msgs[0].content, "NEW_UPDATED_SYSTEM")
        self.assertEqual(msgs[1].content, "Turn 1 prompt")
        self.assertEqual(msgs[2].content, "Turn 1 reply")

        # 3. Restoring when messages lack system message at index 0 prepends refreshed system message
        no_sys = [
            Message(role="user", content="Direct prompt"),
            Message(role="assistant", content="Direct reply"),
        ]
        mem.restore_messages(no_sys, refresh_system_prompt="PREPENDED_SYSTEM")
        msgs_prepended = mem.get_messages()
        self.assertEqual(len(msgs_prepended), 3)
        self.assertEqual(msgs_prepended[0].role, "system")
        self.assertEqual(msgs_prepended[0].content, "PREPENDED_SYSTEM")
        self.assertEqual(msgs_prepended[1].content, "Direct prompt")

    def test_token_estimation_counts_tool_calls_and_extra_fields(self):
        """Invariant: estimated_tokens accounts for tool_calls arguments and extra_fields."""
        mem = Memory(system_prompt="", user_prompt="")
        mem.add_assistant(
            content="",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    name="write_file",
                    arguments={"path": "big.py", "content": "A" * 400},
                )
            ],
            extra_fields={"reasoning_content": "B" * 200},
        )
        tokens = mem.estimated_tokens()
        # content is empty, yet tool_calls + extra_fields contribute > 150 tokens
        self.assertGreaterEqual(tokens, 150)

    def test_token_calibration_and_agent_loop_telemetry(self):
        """Invariant: AgentLoop calibrates Memory from actual prompt_tokens and scales across compaction."""
        from unittest.mock import MagicMock

        class TelemetryModel:
            def __init__(self):
                self.last_usage = {}
                self.step = 0

            def generate(self, messages, tools):
                self.step += 1
                if self.step == 1:
                    self.last_usage = {"prompt_tokens": 1200, "completion_tokens": 50}
                    return "Step 1", [ToolCall(id="c1", name="echo", arguments={"text": "hi"})]
                self.last_usage = {"input_tokens": 2400, "output_tokens": 40}
                return "Done", []

            def get_last_step_usage(self):
                return dict(self.last_usage)

        class EchoTool:
            name = "echo"
            description = "Echo"
            parameters = {"type": "object", "properties": {"text": {"type": "string"}}}

            def execute(self, text: str = "") -> tuple[int, str]:
                return 0, "R" * 400  # 100 raw tokens

        mem = Memory(
            system_prompt="SYS",
            user_prompt="TASK",
            max_context_tokens=5000,
            keep_recent_turns=1,
        )
        registry = ToolRegistry(env=MagicMock())
        registry.register(EchoTool())
        loop = AgentLoop(model=TelemetryModel(), memory=mem, tools=registry)

        raw_before_step1 = mem.raw_estimated_tokens()
        finished1, _ = loop.step(1)
        self.assertFalse(finished1)
        self.assertEqual(mem.stats()["calibrated_prompt_tokens"], 1200)
        # Estimate reflects actual 1200 prompt tokens + delta from step 1 assistant & tool result
        expected_delta = mem.raw_estimated_tokens() - raw_before_step1
        self.assertEqual(mem.estimated_tokens(), 1200 + expected_delta)

        # Negative test: invalid / zero calibration does not overwrite valid calibration
        mem.calibrate_tokens(0)
        self.assertEqual(mem.stats()["calibrated_prompt_tokens"], 1200)

        # Second step reports Anthropic-style input_tokens=2400
        finished2, _ = loop.step(2)
        self.assertTrue(finished2)
        self.assertEqual(mem.stats()["calibrated_prompt_tokens"], 2400)

        # Compaction shrinks raw tokens and calibrated estimate scales down proportionally
        before_compact = mem.estimated_tokens()
        self.assertTrue(mem.compact_if_needed(force=True))
        after_compact = mem.estimated_tokens()
        self.assertLess(after_compact, before_compact)

        # restore_messages clears calibration
        mem.restore_messages([Message(role="user", content="12345678")])
        self.assertIsNone(mem.stats()["calibrated_prompt_tokens"])
        self.assertEqual(mem.estimated_tokens(), 2)

    def test_compaction_handles_assistant_tool_call_dominated_sessions(self):
        """Invariant: compaction shrinks sessions dominated by assistant/tool-call payloads without orphaning tool results."""
        mem = Memory(
            system_prompt="SYS",
            user_prompt="GOAL",
            max_context_tokens=150,
            trigger_ratio=0.80,
            keep_recent_turns=1,
        )
        for idx in range(5):
            mem.add_assistant(
                f"Applying edit {idx}",
                [
                    ToolCall(
                        id=f"c{idx}",
                        name="write_file",
                        arguments={
                            "path": f"file_{idx}.py",
                            "content": f"x_{idx} = " + ("1" * 200),
                        },
                    )
                ],
                extra_fields={"reasoning_content": "R" * 160},
            )
            mem.add_tool_result(ToolResult(call_id=f"c{idx}", output="ok"))

        before_tokens = mem.estimated_tokens()
        self.assertTrue(mem.compact_if_needed())
        after_tokens = mem.estimated_tokens()
        self.assertLess(after_tokens, before_tokens)

        msgs = mem.get_messages()
        # Prefix preserved, role-hygienic summary emitted, recent [assistant, tool] pair kept intact (not orphaned!)
        self.assertEqual(msgs[0].content, "SYS")
        self.assertEqual(msgs[1].content, "GOAL")
        self.assertEqual(msgs[2].role, "assistant")
        self.assertEqual(msgs[2].content, COMPACTION_BRIDGE_CONTENT)
        self.assertEqual(msgs[3].role, "user")
        self.assertTrue(msgs[3].content.startswith(COMPACTION_SUMMARY_HEADER))
        self.assertEqual(msgs[4].role, "assistant")
        self.assertEqual(msgs[5].role, "tool")

    def test_compaction_prunes_assistant_reasoning_followed_by_user_message(self):
        """Invariant: an assistant turn followed by a user turn is stale and gets reasoning pruned."""
        mem = Memory(
            system_prompt="SYS",
            user_prompt="GOAL",
            max_context_tokens=500,
            keep_recent_turns=4,
        )
        mem.add_assistant(
            "Done part 1",
            extra_fields={"reasoning_content": "stale thinking", "reasoning_details": [{"x": 1}]},
        )
        mem.add_user("Now do part 2")

        self.assertTrue(mem.compact_if_needed(force=True))
        msgs = mem.get_messages()
        self.assertEqual(msgs[2].content, "Done part 1")
        self.assertIsNone(msgs[2].extra_fields)

    def _assert_no_adjacent_user_or_assistant(self, messages: list[Message]) -> None:
        for prev, curr in zip(messages, messages[1:], strict=False):
            if prev.role in ("user", "assistant"):
                self.assertNotEqual(
                    prev.role,
                    curr.role,
                    f"Adjacent {prev.role!r} messages found: {prev!r} -> {curr!r}",
                )

    def test_compaction_defaults_loaded_declaratively_from_defaults_json(self):
        """Invariant: all compaction thresholds and summary limits sync with core/defaults.json."""
        defaults = load_defaults()
        self.assertEqual(DEFAULT_COMPACTION_TARGET_RATIO, defaults["compaction_target_ratio"])
        self.assertEqual(
            DEFAULT_COMPACTION_SOFT_PRUNE_MIN_CHARS,
            defaults["compaction_soft_prune_min_chars"],
        )
        self.assertEqual(
            DEFAULT_COMPACTION_TOMBSTONE_PREVIEW_CHARS,
            defaults["compaction_tombstone_preview_chars"],
        )
        self.assertEqual(
            DEFAULT_COMPACTION_SUMMARY_MIN_CHARS, defaults["compaction_summary_min_chars"]
        )
        self.assertEqual(
            DEFAULT_COMPACTION_SUMMARY_MAX_CHARS, defaults["compaction_summary_max_chars"]
        )
        self.assertEqual(
            DEFAULT_COMPACTION_SUMMARY_MAX_FOLLOWUPS,
            defaults["compaction_summary_max_followups"],
        )
        self.assertEqual(
            DEFAULT_COMPACTION_SUMMARY_MAX_ACTIONS, defaults["compaction_summary_max_actions"]
        )
        self.assertEqual(
            DEFAULT_COMPACTION_SUMMARY_MAX_FINDINGS, defaults["compaction_summary_max_findings"]
        )
        self.assertEqual(
            DEFAULT_COMPACTION_SUMMARY_MAX_ERRORS, defaults["compaction_summary_max_errors"]
        )
        self.assertEqual(
            DEFAULT_COMPACTION_SUMMARY_ITEM_MAX_CHARS,
            defaults["compaction_summary_item_max_chars"],
        )

    def test_tier1_soft_prune_reclaims_large_tool_outputs_without_losing_assistant_turns(self):
        """Invariant: Tier 1 prunes stale reasoning and large old tool outputs into log-preserving tombstones while preserving assistant plans and recent turns."""
        calls: list[list[Message]] = []

        class SpyCompactor:
            def compact(self, messages, *, modified_files=(), max_context_tokens=0):
                calls.append(list(messages))
                return Message(role="user", content=f"{COMPACTION_SUMMARY_HEADER}\nspy")

        # max_context_tokens=1000 -> trigger=800 tokens (3200 chars), target=650 tokens (2600 chars)
        mem = Memory(
            system_prompt="SYS",
            user_prompt="Fix multi-module bug",
            max_context_tokens=1000,
            trigger_ratio=0.80,
            compaction_target_ratio=0.65,
            keep_recent_turns=2,
            compactor=SpyCompactor(),
        )
        # Old Turn 1: large tool output with raw_log_path + error line + stale reasoning
        mem.add_assistant(
            "<think>Old private thought</think>Hypothesis A: check auth middleware.",
            [ToolCall(id="c1", name="bash", arguments={"command": "pytest tests/test_auth.py"})],
            extra_fields={"reasoning_content": "stale chain", "custom_meta": "keep"},
        )
        mem.add_tool_result(
            ToolResult(
                call_id="c1",
                output="Running suite\nAssertionError: token mismatch\n" + ("log line\n" * 240),
                raw_log_path="/runs/logs/step_01_bash_c1.log",
            )
        )
        # Old Turn 2: small tool output (< 800 chars) should NOT be tombstoned
        mem.add_assistant(
            "Hypothesis B: inspect config defaults.",
            [ToolCall(id="c2", name="read_file", arguments={"path": "src/cfg.py"})],
        )
        mem.add_tool_result(ToolResult(call_id="c2", output="DEFAULT_TIMEOUT = 30\n"))
        # Old Turn 3: large tool output without raw_log_path
        mem.add_assistant(
            "Hypothesis C: read verbose trace.",
            [ToolCall(id="c3", name="read_file", arguments={"path": "trace.txt"})],
        )
        mem.add_tool_result(
            ToolResult(
                call_id="c3",
                output="Header line\nTraceback: ValueError in parser\n" + ("detail\n" * 240),
                raw_log_path=None,
            )
        )
        # Recent working window (2 messages: assistant + tool) must remain untouched
        mem.add_assistant(
            "<think>Active thought</think>Applying final patch.",
            [ToolCall(id="c4", name="read_file", arguments={"path": "src/auth.py"})],
            extra_fields={"reasoning_content": "active chain"},
        )
        recent_big = "R" * 1200
        mem.add_tool_result(ToolResult(call_id="c4", output=recent_big))

        before_tokens = mem.estimated_tokens()
        self.assertGreater(before_tokens, 800)

        compacted = mem.compact_if_needed(force=False)
        self.assertTrue(compacted)
        # Tier 1 brought usage <= 650 tokens, so Tier 2 Compactor was NEVER invoked!
        self.assertEqual(calls, [])
        self.assertLessEqual(mem.estimated_tokens(), 650)

        stats = mem.stats()
        self.assertEqual(stats["last_compaction_tier"], 1)
        self.assertEqual(stats["tier1_compactions"], 1)
        self.assertEqual(stats["tier2_compactions"], 0)

        msgs = mem.get_messages()
        # All 10 messages remain (no middle collapse!); assistant plans stay intact.
        self.assertEqual(len(msgs), 10)
        self.assertEqual(msgs[0].content, "SYS")
        self.assertEqual(msgs[1].content, "Fix multi-module bug")
        self.assertEqual(msgs[2].content, "Hypothesis A: check auth middleware.")
        self.assertEqual(msgs[2].extra_fields, {"custom_meta": "keep"})
        self.assertTrue(msgs[3].content.startswith(TOOL_TOMBSTONE_PREFIX))
        self.assertIn("/runs/logs/step_01_bash_c1.log", msgs[3].content)
        self.assertIn("AssertionError: token mismatch", msgs[3].content)
        self.assertEqual(msgs[3].raw_log_path, "/runs/logs/step_01_bash_c1.log")
        # Small tool output kept verbatim
        self.assertEqual(msgs[4].content, "Hypothesis B: inspect config defaults.")
        self.assertEqual(msgs[5].content, "DEFAULT_TIMEOUT = 30\n")
        # Large tool output without log path tombstoned with preview + error
        self.assertEqual(msgs[6].content, "Hypothesis C: read verbose trace.")
        self.assertTrue(msgs[7].content.startswith(TOOL_TOMBSTONE_PREFIX))
        self.assertIn("Header line", msgs[7].content)
        self.assertIn("Traceback: ValueError in parser", msgs[7].content)
        # Recent working window + active assistant reasoning completely untouched
        self.assertEqual(msgs[8].content, "<think>Active thought</think>Applying final patch.")
        self.assertEqual(msgs[8].extra_fields, {"reasoning_content": "active chain"})
        self.assertEqual(msgs[9].content, recent_big)

        # Idempotency: calling compact_if_needed again under budget is a no-op
        snapshot_after_t1 = [m.content for m in mem.get_messages()]
        self.assertFalse(mem.compact_if_needed(force=False))
        self.assertEqual([m.content for m in mem.get_messages()], snapshot_after_t1)

    def test_tier2_fallback_receives_original_tool_outputs_when_tier1_insufficient(self):
        """Invariant: when Tier 1 does not reach target ratio, Memory escalates to Tier 2 and passes un-tombstoned middle outputs to the Compactor."""
        seen_middle_contents: list[object] = []

        class InspectingCompactor:
            def compact(self, messages, *, modified_files=(), max_context_tokens=0):
                for m in messages:
                    if m.role == "tool":
                        seen_middle_contents.append(m.content)
                return Message(
                    role="user",
                    content=f"{COMPACTION_SUMMARY_HEADER}\nCollapsed {len(messages)} messages.",
                )

        # max_context_tokens=600 -> trigger=480 tokens (1920 chars), target=390 tokens (1560 chars)
        mem = Memory(
            system_prompt="SYS",
            user_prompt="TASK",
            max_context_tokens=600,
            trigger_ratio=0.80,
            compaction_target_ratio=0.65,
            keep_recent_turns=2,
            compactor=InspectingCompactor(),
        )
        # Middle has large assistant prose + large tool output; pruning tool output alone won't get below 1560 chars.
        raw_tool_payload = "RAW_TOOL_SENTINEL_" + ("Z" * 1200)
        mem.add_assistant(
            "Detailed architecture analysis: " + ("A" * 1000),
            [ToolCall(id="c1", name="bash", arguments={"command": "pytest"})],
        )
        mem.add_tool_result(
            ToolResult(call_id="c1", output=raw_tool_payload, raw_log_path="/logs/t1.log")
        )
        mem.add_assistant("Second long analysis: " + ("B" * 900))
        mem.add_assistant("Recent turn")
        mem.add_tool_result(ToolResult(call_id="c2", output="Recent ok"))

        self.assertTrue(mem.compact_if_needed(force=False))
        # Tier 2 ran and received the FULL un-tombstoned tool payload!
        self.assertEqual(seen_middle_contents, [raw_tool_payload])
        self.assertEqual(mem.stats()["last_compaction_tier"], 2)
        self.assertEqual(mem.stats()["tier1_compactions"], 0)
        self.assertEqual(mem.stats()["tier2_compactions"], 1)
        self._assert_no_adjacent_user_or_assistant(mem.get_messages())

    def test_progressive_tier1_then_tier2_escalation_across_session(self):
        """Invariant: a growing session first soft-prunes at Tier 1, then escalates to Tier 2 once Tier 1 can no longer hit target ratio."""
        # max_context_tokens=700 -> trigger=560 tokens (2240 chars), target=455 tokens (1820 chars)
        mem = Memory(
            system_prompt="SYS",
            user_prompt="TASK",
            max_context_tokens=700,
            trigger_ratio=0.80,
            compaction_target_ratio=0.65,
            keep_recent_turns=2,
        )
        # Phase 1: large tool output triggers Tier 1 and easily drops below 455 tokens
        mem.add_assistant(
            "Step 1 plan",
            [ToolCall(id="c1", name="read_file", arguments={"path": "big.log"})],
        )
        mem.add_tool_result(
            ToolResult(call_id="c1", output="L" * 2400, raw_log_path="/logs/big.log")
        )
        mem.add_assistant("Step 2 recent")
        mem.add_tool_result(ToolResult(call_id="c2", output="ok"))

        self.assertTrue(mem.compact_if_needed(force=False))
        self.assertEqual(mem.stats()["last_compaction_tier"], 1)
        self.assertEqual(mem.stats()["tier1_compactions"], 1)
        self.assertEqual(mem.stats()["tier2_compactions"], 0)
        self.assertIn("/logs/big.log", mem.messages[3].content)

        # Phase 2: accumulate heavy assistant turns that Tier 1 cannot shrink below 455 tokens
        for idx in range(3):
            mem.add_assistant(f"Long assistant synthesis {idx}: " + ("S" * 700))
        mem.add_assistant("Latest recent step")
        mem.add_tool_result(ToolResult(call_id="c_last", output="ok_last"))

        self.assertTrue(mem.compact_if_needed(force=False))
        self.assertEqual(mem.stats()["last_compaction_tier"], 2)
        self.assertEqual(mem.stats()["tier1_compactions"], 1)
        self.assertEqual(mem.stats()["tier2_compactions"], 1)
        msgs = mem.get_messages()
        self.assertEqual(msgs[2].role, "assistant")
        self.assertEqual(msgs[2].content, COMPACTION_BRIDGE_CONTENT)
        self.assertEqual(msgs[3].role, "user")
        self.assertTrue(msgs[3].content.startswith(COMPACTION_SUMMARY_HEADER))
        self.assertIn("/logs/big.log", msgs[3].content)
        self._assert_no_adjacent_user_or_assistant(msgs)

    def test_custom_compactor_injection_and_harness_passthrough(self):
        """Invariant: custom Compactor receives filtered middle messages, sorted modified_files, and works through Harness."""
        recorded_calls: list[dict[str, object]] = []

        class StructuredCustomCompactor:
            def compact(self, messages, *, modified_files=(), max_context_tokens=0):
                recorded_calls.append(
                    {
                        "roles": [m.role for m in messages],
                        "contents": [m.content for m in messages],
                        "modified_files": list(modified_files),
                        "max_context_tokens": max_context_tokens,
                    }
                )
                return Message(
                    role="user",
                    content=f"CUSTOM_DIGEST(files={','.join(modified_files)}, n={len(messages)})",
                )

        compactor = StructuredCustomCompactor()
        mem = Memory(
            system_prompt="SYS",
            user_prompt="GOAL",
            max_context_tokens=500,
            keep_recent_turns=1,
            compactor=compactor,
        )
        mem.record_modified_file("b.py")
        mem.record_modified_file("a.py")
        mem.add_assistant("Working on a.py")
        mem.add_tool_result(ToolResult(call_id="c1", output="done"))
        mem.add_assistant("Recent reply")

        self.assertTrue(mem.compact_if_needed(force=True))
        self.assertEqual(len(recorded_calls), 1)
        self.assertEqual(recorded_calls[0]["modified_files"], ["a.py", "b.py"])
        self.assertEqual(recorded_calls[0]["max_context_tokens"], 500)
        self.assertEqual(recorded_calls[0]["roles"], ["assistant", "tool"])
        self.assertEqual(mem.messages[3].content, "CUSTOM_DIGEST(files=a.py,b.py, n=2)")

        # Repeat force=True with no new middle turns recognizes custom summary without COMPACTION_SUMMARY_HEADER
        self.assertFalse(mem.compact_if_needed(force=True))
        self.assertEqual(len(recorded_calls), 1)

        # Adding a new turn compacts again and does NOT feed synthetic COMPACTION_BRIDGE_CONTENT to compactor
        mem.add_assistant("Brand new reply")
        self.assertTrue(mem.compact_if_needed(force=True))
        self.assertEqual(len(recorded_calls), 2)
        self.assertNotIn(COMPACTION_BRIDGE_CONTENT, recorded_calls[1]["contents"])
        self.assertIn("CUSTOM_DIGEST(files=a.py,b.py, n=2)", recorded_calls[1]["contents"])

        # Harness pass-through wires compactor into run Memory
        with tempfile.TemporaryDirectory() as tmp_dir:
            harness = Harness(
                model=MockModel([("Finished", [])]),
                global_dir=Path(tmp_dir) / "global",
                runs_dir=Path(tmp_dir) / "runs",
                sandbox=True,
                verbose=False,
                compactor=compactor,
            )
            harness.run(Task(id="compactor_wire", instruction="Do work"))
            assert harness.active_loop is not None
            self.assertIs(harness.active_loop.memory.compactor, compactor)

    def test_role_hygiene_across_all_compaction_boundary_shapes(self):
        """Invariant: compacted histories never contain consecutive user or consecutive assistant roles while keeping prefix immutable."""
        # Case 1: [system, initial_user] + summary + [user(followup), assistant] -> summary emitted as assistant
        mem_sandwiched = Memory(
            system_prompt="SYS",
            user_prompt="INIT",
            max_context_tokens=500,
            keep_recent_turns=2,
        )
        mem_sandwiched.add_assistant("Step 1")
        mem_sandwiched.add_tool_result(ToolResult(call_id="c1", output="obs1"))
        mem_sandwiched.add_user("Follow-up question")
        mem_sandwiched.add_assistant("Recent answer")

        self.assertTrue(mem_sandwiched.compact_if_needed(force=True))
        msgs = mem_sandwiched.get_messages()
        self.assertEqual(
            [m.role for m in msgs],
            ["system", "user", "assistant", "user", "assistant"],
        )
        self.assertEqual(msgs[0].content, "SYS")
        self.assertEqual(msgs[1].content, "INIT")
        self.assertTrue(msgs[2].content.startswith(COMPACTION_SUMMARY_HEADER))
        self.assertEqual(msgs[3].content, "Follow-up question")
        self.assertEqual(msgs[4].content, "Recent answer")
        self._assert_no_adjacent_user_or_assistant(msgs)

        # Case 2: [system, initial_user] + summary + [] (keep_recent_turns=0) -> bridge + user summary
        mem_empty_recent = Memory(
            system_prompt="SYS",
            user_prompt="INIT",
            max_context_tokens=500,
            keep_recent_turns=0,
        )
        mem_empty_recent.add_assistant("Step 1")
        self.assertTrue(mem_empty_recent.compact_if_needed(force=True))
        msgs2 = mem_empty_recent.get_messages()
        self.assertEqual([m.role for m in msgs2], ["system", "user", "assistant", "user"])
        self.assertEqual(msgs2[2].content, COMPACTION_BRIDGE_CONTENT)
        self.assertTrue(msgs2[3].content.startswith(COMPACTION_SUMMARY_HEADER))
        self._assert_no_adjacent_user_or_assistant(msgs2)

        # Case 3: [system] (no initial user) + summary + [user(followup)] -> user summary + assistant bridge
        mem_no_init_user = Memory(
            system_prompt="SYS",
            user_prompt="",
            max_context_tokens=500,
            keep_recent_turns=1,
        )
        mem_no_init_user.add_assistant("Early note")
        mem_no_init_user.add_user("Latest user message")
        self.assertTrue(mem_no_init_user.compact_if_needed(force=True))
        msgs3 = mem_no_init_user.get_messages()
        self.assertEqual([m.role for m in msgs3], ["system", "user", "assistant", "user"])
        self.assertTrue(msgs3[1].content.startswith(COMPACTION_SUMMARY_HEADER))
        self.assertEqual(msgs3[2].content, COMPACTION_BRIDGE_CONTENT)
        self.assertEqual(msgs3[3].content, "Latest user message")
        self._assert_no_adjacent_user_or_assistant(msgs3)

        # Case 4: Custom compactor returning role="assistant" before recent assistant -> inserts user continue bridge
        class AssistantRoleCompactor:
            def compact(self, messages, *, modified_files=(), max_context_tokens=0):
                return Message(role="assistant", content=f"{COMPACTION_SUMMARY_HEADER}\nasst-mode")

        mem_asst_summary = Memory(
            system_prompt="SYS",
            user_prompt="INIT",
            max_context_tokens=500,
            keep_recent_turns=1,
            compactor=AssistantRoleCompactor(),
        )
        mem_asst_summary.add_assistant("Middle work")
        mem_asst_summary.add_assistant("Recent work")
        self.assertTrue(mem_asst_summary.compact_if_needed(force=True))
        msgs4 = mem_asst_summary.get_messages()
        self.assertEqual(
            [m.role for m in msgs4],
            ["system", "user", "assistant", "user", "assistant"],
        )
        self.assertEqual(msgs4[2].content, f"{COMPACTION_SUMMARY_HEADER}\nasst-mode")
        self.assertEqual(msgs4[3].content, COMPACTION_CONTINUE_CONTENT)
        self.assertEqual(msgs4[4].content, "Recent work")
        self._assert_no_adjacent_user_or_assistant(msgs4)

    def test_memory_and_compactor_negative_validation_cases(self):
        """Invariant: invalid compaction parameters and misbehaving compactors fail loudly with clear errors."""
        # Non-Compactor rejected by Memory and Harness
        with self.assertRaises(TypeError):
            Memory(system_prompt="SYS", user_prompt="TASK", compactor=object())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Harness(model=MockModel([("ok", [])]), compactor=object())  # type: ignore[arg-type]

        # Invalid compaction_target_ratio
        for bad_ratio in (0.0, -0.2, 1.1, float("nan"), float("inf"), True, "0.65"):
            with self.assertRaises(ValueError):
                Memory(
                    system_prompt="SYS",
                    user_prompt="TASK",
                    compaction_target_ratio=bad_ratio,  # type: ignore[arg-type]
                )

        # Invalid soft_prune_min_chars
        for bad_chars in (-1, True, 12.5, "800"):
            with self.assertRaises(ValueError):
                Memory(
                    system_prompt="SYS",
                    user_prompt="TASK",
                    soft_prune_min_chars=bad_chars,  # type: ignore[arg-type]
                )

        # Compactor returning non-Message raises TypeError
        class BadReturnCompactor:
            def compact(self, messages, *, modified_files=(), max_context_tokens=0):
                return "not a Message"  # type: ignore[return-value]

        mem_bad_ret = Memory(
            system_prompt="SYS",
            user_prompt="TASK",
            keep_recent_turns=1,
            compactor=BadReturnCompactor(),
        )
        mem_bad_ret.add_assistant("Step 1")
        mem_bad_ret.add_assistant("Recent")
        with self.assertRaises(TypeError):
            mem_bad_ret.compact_if_needed(force=True)

        # Compactor returning unsupported role ("tool" / "system") raises ValueError
        for bad_role in ("tool", "system"):

            class BadRoleCompactor:
                def __init__(self, role: str):
                    self._role = role

                def compact(self, messages, *, modified_files=(), max_context_tokens=0):
                    return Message(role=self._role, content="bad")

            mem_bad_role = Memory(
                system_prompt="SYS",
                user_prompt="TASK",
                keep_recent_turns=1,
                compactor=BadRoleCompactor(bad_role),
            )
            mem_bad_role.add_assistant("Step 1")
            mem_bad_role.add_assistant("Recent")
            with self.assertRaises(ValueError):
                mem_bad_role.compact_if_needed(force=True)

        # Low trigger_ratio (< compaction_target_ratio) caps effective target at trigger_threshold_tokens
        mem_low_trigger = Memory(
            system_prompt="SYS",
            user_prompt="TASK",
            max_context_tokens=1000,
            trigger_ratio=0.50,
            compaction_target_ratio=0.65,
        )
        self.assertEqual(mem_low_trigger.stats()["trigger_threshold_tokens"], 500)
        self.assertEqual(mem_low_trigger.stats()["compaction_target_tokens"], 500)
        self.assertIsInstance(mem_low_trigger.compactor, HeuristicCompactor)

    def test_tier1_soft_prune_with_calibrated_prompt_tokens(self):
        """Invariant: Tier 1 scales provider-calibrated estimates proportionally and avoids Tier 2 when target is met."""
        mem = Memory(
            system_prompt="SYS",
            user_prompt="TASK",
            max_context_tokens=1000,
            trigger_ratio=0.80,
            compaction_target_ratio=0.65,
            keep_recent_turns=2,
        )
        mem.add_assistant(
            "Step 1", [ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})]
        )
        mem.add_tool_result(ToolResult(call_id="c1", output="X" * 2000, raw_log_path="/logs/a.log"))
        mem.add_assistant("Recent")
        mem.add_tool_result(ToolResult(call_id="c2", output="ok"))
        # Simulate provider reporting higher actual tokens (900 > 800 trigger)
        mem.calibrate_tokens(900)
        self.assertEqual(mem.estimated_tokens(), 900)

        self.assertTrue(mem.compact_if_needed(force=False))
        self.assertEqual(mem.stats()["last_compaction_tier"], 1)
        self.assertLessEqual(mem.estimated_tokens(), 650)
        self.assertEqual(len(mem.get_messages()), 6)
        self.assertIn("/logs/a.log", mem.messages[3].content)

    def test_drop_incomplete_tool_turn_handles_tool_images_and_never_wipes_later_turns(self):
        """Invariant: drop_incomplete_tool_turn scans through attached tool-image follow-ups
        but stops at any normal user or non-tool assistant message."""
        img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}

        # Incomplete turn with tool result + attached tool images IS dropped.
        mem_img = Memory(system_prompt="sys", user_prompt="task")
        mem_img.add_assistant(
            "inspect",
            tool_calls=[
                ToolCall(id="c1", name="read_file", arguments={"path": "a.png"}),
                ToolCall(id="c2", name="read_file", arguments={"path": "b.png"}),
            ],
        )
        mem_img.add_tool_result(ToolResult(call_id="c1", output="ok"))
        mem_img.add_tool_images([img], sources=["read_file (c1)"])
        self.assertEqual(mem_img.drop_incomplete_tool_turn(), 3)
        self.assertEqual(len(mem_img.messages), 2)

        # Intervening completed user + assistant turn MUST stop backward scan.
        mem_later = Memory(system_prompt="sys", user_prompt="turn 1")
        mem_later.add_assistant(
            "dangling",
            tool_calls=[ToolCall(id="c_old", name="bash", arguments={"command": "ls"})],
        )
        mem_later.add_user("turn 2")
        mem_later.add_assistant("completed turn 2")
        self.assertEqual(mem_later.drop_incomplete_tool_turn(), 0)
        self.assertEqual(len(mem_later.messages), 5)

        # Intervening normal user prompt alone MUST stop backward scan.
        mem_user = Memory(system_prompt="sys", user_prompt="turn 1")
        mem_user.add_assistant(
            "dangling",
            tool_calls=[ToolCall(id="c_old", name="bash", arguments={"command": "ls"})],
        )
        mem_user.add_user("turn 2")
        self.assertEqual(mem_user.drop_incomplete_tool_turn(), 0)
        self.assertEqual(len(mem_user.messages), 4)

    def test_prune_stale_reasoning_preserves_active_tool_turn_with_tool_images(self):
        """Invariant: tool-image follow-up messages after tool results do not count as a new
        user boundary that strips signed reasoning_details from the active assistant turn."""
        img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
        signed = [{"type": "thinking", "thinking": "keep me", "signature": "sig123"}]
        mem = Memory(system_prompt="sys", user_prompt="task")
        mem.add_assistant(
            "",
            tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "img.png"})],
            extra_fields={"reasoning_details": signed},
        )
        mem.add_tool_result(ToolResult(call_id="c1", output="loaded image"))
        mem.add_tool_images([img], sources=["read_file (c1)"])

        changed = mem._prune_stale_reasoning(mem.messages[2:])
        self.assertFalse(changed)
        self.assertEqual(mem.messages[2].extra_fields, {"reasoning_details": signed})

        # Once a genuine follow-up user message arrives, the prior turn IS stale.
        mem.add_user("Now describe it")
        changed_after = mem._prune_stale_reasoning(mem.messages[2:])
        self.assertTrue(changed_after)
        self.assertIsNone(mem.messages[2].extra_fields)

    def test_tier2_fallback_restores_assistant_reasoning_for_compactor_and_on_error(self):
        """Invariant: when Tier 1 does not reach target and Tier 2 runs, pruned assistant
        content and extra_fields are restored before compactor.compact() and stay restored on error."""
        seen_middle_extras = []

        class _FailingCompactor:
            def compact(self, messages, *, modified_files=(), max_context_tokens=0):
                for m in messages:
                    if m.role == "assistant":
                        seen_middle_extras.append((m.content, m.extra_fields))
                raise RuntimeError("compactor failed")

        mem = Memory(
            system_prompt="sys",
            user_prompt="TASK",
            max_context_tokens=200,
            trigger_ratio=0.5,
            compaction_target_ratio=0.3,
            keep_recent_turns=1,
            compactor=_FailingCompactor(),
        )
        old_extra = {"reasoning": "deep thought " * 20, "reasoning_details": [{"sig": "abc"}]}
        mem.add_assistant(
            "<thinking>secret plan</thinking>Step 1",
            tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})],
            extra_fields=old_extra,
        )
        mem.add_tool_result(ToolResult(call_id="c1", output="Z" * 1000))
        mem.add_assistant("Recent answer " * 40)

        with self.assertRaisesRegex(RuntimeError, "compactor failed"):
            mem.compact_if_needed(force=False)

        self.assertEqual(len(seen_middle_extras), 1)
        self.assertEqual(seen_middle_extras[0][0], "<thinking>secret plan</thinking>Step 1")
        self.assertEqual(seen_middle_extras[0][1], old_extra)
        self.assertEqual(mem.messages[2].content, "<thinking>secret plan</thinking>Step 1")
        self.assertEqual(mem.messages[2].extra_fields, old_extra)

    def test_heuristic_compactor_tiny_budget_chars_does_not_negative_slice(self):
        """Invariant: HeuristicCompactor.compact() respects budget_chars < 3 without negative slicing."""
        msgs = [
            Message(role="user", content="Follow up request with lots of detail"),
            Message(role="assistant", content="Detailed findings " * 20),
        ]
        for budget in (1, 2):
            compactor = HeuristicCompactor(min_summary_chars=budget, max_summary_chars=budget)
            summary = compactor.compact(msgs, max_context_tokens=0)
            self.assertIsInstance(summary.content, str)
            self.assertLessEqual(len(summary.content), budget)
            self.assertEqual(len(summary.content), budget)


class TestFormatCompactNum(unittest.TestCase):
    def test_small_numbers(self):
        """Invariant: numbers below 1000 format as exact integers."""
        self.assertEqual(format_compact_num(0), "0")
        self.assertEqual(format_compact_num(1), "1")
        self.assertEqual(format_compact_num(500), "500")
        self.assertEqual(format_compact_num(999), "999")

    def test_thousands_k_suffix(self):
        """Invariant: numbers >= 1000 use 'k' suffix with single decimal when non-round."""
        self.assertEqual(format_compact_num(1000), "1k")
        self.assertEqual(format_compact_num(1420), "1.4k")
        self.assertEqual(format_compact_num(8000), "8k")
        self.assertEqual(format_compact_num(8500), "8.5k")
        self.assertEqual(format_compact_num(128000), "128k")
        self.assertEqual(format_compact_num(999900), "999.9k")

    def test_millions_m_suffix(self):
        """Invariant: numbers >= 1,000,000 use 'M' suffix."""
        self.assertEqual(format_compact_num(1000000), "1M")
        self.assertEqual(format_compact_num(1500000), "1.5M")
        self.assertEqual(format_compact_num(2000000), "2M")

    def test_edge_cases_and_non_numbers(self):
        """Invariant: None or invalid values degrade safely without exceptions."""
        self.assertEqual(format_compact_num(None), "0")
        self.assertEqual(format_compact_num("non-numeric"), "non-numeric")


if __name__ == "__main__":
    unittest.main()
