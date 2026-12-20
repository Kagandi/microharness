from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from core.defaults import get_default
from core.environment import Environment, GuardedEnvironment, ReadOnlyEnvironment
from core.loop import AgentLoop
from core.memory import Memory
from core.model import MockModel
from core.protocols import ModelCancelledError
from core.tools import (
    BashTool,
    EditFileTool,
    GitReadTool,
    ReadFileTool,
    ToolRegistry,
    WriteFileTool,
)
from core.types import ToolCall


def _make_standard_registry(env: Environment) -> ToolRegistry:
    registry = ToolRegistry(env=env)
    registry.register(ReadFileTool(env))
    registry.register(WriteFileTool(env))
    registry.register(EditFileTool(env))
    registry.register(BashTool(env))
    registry.register(GitReadTool(env))
    return registry


def _tool_message_call_ids(memory: Memory) -> list[str]:
    return [
        str(msg.tool_call_id)
        for msg in memory.get_messages()
        if msg.role == "tool" and msg.tool_call_id is not None
    ]


class TestAgentLoopParallelBatches(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp_dir.name)
        self.env = Environment(workspace_dir=self.workspace, cleanup_on_teardown=False)

    def tearDown(self) -> None:
        self.env.teardown()
        self.temp_dir.cleanup()

    def test_max_parallel_tool_workers_loaded_from_defaults_and_validated(self) -> None:
        expected_default = get_default("max_parallel_tool_workers")
        self.assertIsInstance(expected_default, int)
        self.assertEqual(expected_default, 4)

        reg = _make_standard_registry(self.env)
        model = MockModel(script=[("done", [])])
        memory = Memory(system_prompt="sys", user_prompt="go")

        default_loop = AgentLoop(model=model, memory=memory, tools=reg)
        self.assertEqual(default_loop.max_parallel_tool_workers, expected_default)

        custom_loop = AgentLoop(model=model, memory=memory, tools=reg, max_parallel_tool_workers=2)
        self.assertEqual(custom_loop.max_parallel_tool_workers, 2)

        for bad_value in (0, -1, True, False, 1.5, "2"):
            with self.assertRaises(ValueError):
                AgentLoop(
                    model=model,
                    memory=memory,
                    tools=reg,
                    max_parallel_tool_workers=bad_value,  # type: ignore[arg-type]
                )

    def test_mixed_read_bash_read_parallelizes_contiguous_runs_with_barriers_and_order(
        self,
    ) -> None:
        first_barrier = threading.Barrier(2, timeout=2.0)
        second_barrier = threading.Barrier(2, timeout=2.0)
        b_done = threading.Event()
        d_done = threading.Event()
        events_lock = threading.Lock()
        events: list[str] = []

        class SynchronizedEnv(Environment):
            def read_file(self, path_str: str, start_line: int = 1, end_line: int = -1) -> str:
                with events_lock:
                    events.append(f"read:{path_str}:start")
                if path_str in ("a.txt", "b.txt"):
                    first_barrier.wait()
                    if path_str == "a.txt":
                        if not b_done.wait(timeout=2.0):
                            raise TimeoutError("b.txt did not finish before a.txt")
                elif path_str in ("c.txt", "d.txt"):
                    second_barrier.wait()
                    if path_str == "c.txt":
                        if not d_done.wait(timeout=2.0):
                            raise TimeoutError("d.txt did not finish before c.txt")
                result = super().read_file(path_str, start_line=start_line, end_line=end_line)
                with events_lock:
                    events.append(f"read:{path_str}:end")
                if path_str == "b.txt":
                    b_done.set()
                elif path_str == "d.txt":
                    d_done.set()
                return result

            def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                with events_lock:
                    events.append("bash:start")
                res = super().execute_bash(command, timeout=timeout)
                with events_lock:
                    events.append("bash:end")
                return res

        sync_env = SynchronizedEnv(workspace_dir=self.workspace, cleanup_on_teardown=False)
        try:
            sync_env.populate_files(
                {
                    "a.txt": "alpha\n",
                    "b.txt": "beta\n",
                    "c.txt": "gamma\n",
                    "d.txt": "delta\n",
                }
            )
            reg = _make_standard_registry(sync_env)
            model = MockModel(
                script=[
                    (
                        "Inspect, run bash barrier, inspect again.",
                        [
                            ToolCall(id="r1", name="read_file", arguments={"path": "a.txt"}),
                            ToolCall(id="r2", name="read_file", arguments={"path": "b.txt"}),
                            ToolCall(
                                id="b1", name="bash", arguments={"command": "echo barrier-ok"}
                            ),
                            ToolCall(id="r3", name="read_file", arguments={"path": "c.txt"}),
                            ToolCall(id="r4", name="read_file", arguments={"path": "d.txt"}),
                        ],
                    )
                ]
            )
            memory = Memory(system_prompt="sys", user_prompt="run mixed batches")
            loop = AgentLoop(model=model, memory=memory, tools=reg)

            terminated, trace = loop.step(1)
            self.assertFalse(terminated)

            # Exact original call/result order preserved despite b finishing before a and d before c
            self.assertEqual(
                [r["call_id"] for r in trace.tool_results],
                ["r1", "r2", "b1", "r3", "r4"],
            )
            self.assertEqual(_tool_message_call_ids(memory), ["r1", "r2", "b1", "r3", "r4"])
            self.assertEqual(trace.tool_results[0]["output"], "   1 | alpha\n")
            self.assertEqual(trace.tool_results[1]["output"], "   1 | beta\n")
            self.assertEqual(trace.tool_results[2]["output"].strip(), "barrier-ok")
            self.assertEqual(trace.tool_results[3]["output"], "   1 | gamma\n")
            self.assertEqual(trace.tool_results[4]["output"], "   1 | delta\n")

            # Strict barrier semantics around bash
            bash_start = events.index("bash:start")
            bash_end = events.index("bash:end")
            self.assertLess(events.index("read:a.txt:end"), bash_start)
            self.assertLess(events.index("read:b.txt:end"), bash_start)
            self.assertLess(bash_end, events.index("read:c.txt:start"))
            self.assertLess(bash_end, events.index("read:d.txt:start"))
            # Prove completion order inside batches was actually reversed (b before a, d before c)
            self.assertLess(events.index("read:b.txt:end"), events.index("read:a.txt:end"))
            self.assertLess(events.index("read:d.txt:end"), events.index("read:c.txt:end"))
        finally:
            sync_env.teardown()

    def test_mixed_reads_followed_by_disjoint_edits_preserve_pre_edit_reads_and_parallelize_both(
        self,
    ) -> None:
        read_barrier = threading.Barrier(2, timeout=2.0)
        write_barrier = threading.Barrier(2, timeout=2.0)
        events_lock = threading.Lock()
        events: list[str] = []

        class BarrierEnv(Environment):
            def read_file(self, path_str: str, start_line: int = 1, end_line: int = -1) -> str:
                with events_lock:
                    events.append(f"read:{path_str}:start")
                read_barrier.wait()
                out = super().read_file(path_str, start_line=start_line, end_line=end_line)
                with events_lock:
                    events.append(f"read:{path_str}:end")
                return out

            def edit_file(
                self,
                rel_path: str,
                old_str: str = "",
                new_str: str = "",
                *,
                edits: Any = None,
            ) -> tuple[int, str]:
                with events_lock:
                    events.append(f"edit:{rel_path}:start")
                write_barrier.wait()
                res = super().edit_file(rel_path, old_str, new_str, edits=edits)
                with events_lock:
                    events.append(f"edit:{rel_path}:end")
                return res

            def write_file(self, rel_path: str, content: str) -> None:
                with events_lock:
                    events.append(f"write:{rel_path}:start")
                write_barrier.wait()
                super().write_file(rel_path, content)
                with events_lock:
                    events.append(f"write:{rel_path}:end")

        b_env = BarrierEnv(workspace_dir=self.workspace, cleanup_on_teardown=False)
        try:
            self.env.populate_files({"a.txt": "old_a\n", "b.txt": "old_b\n"})
            reg = _make_standard_registry(b_env)
            model = MockModel(
                script=[
                    (
                        "Read then update both files.",
                        [
                            ToolCall(id="r1", name="read_file", arguments={"path": "a.txt"}),
                            ToolCall(id="r2", name="read_file", arguments={"path": "b.txt"}),
                            ToolCall(
                                id="e1",
                                name="edit_file",
                                arguments={
                                    "path": "a.txt",
                                    "edits": [{"old_str": "old_a", "new_str": "new_a"}],
                                },
                            ),
                            ToolCall(
                                id="w1",
                                name="write_file",
                                arguments={"path": "b.txt", "content": "new_b\n"},
                            ),
                        ],
                    )
                ]
            )
            memory = Memory(system_prompt="sys", user_prompt="read and write")
            loop = AgentLoop(model=model, memory=memory, tools=reg)

            terminated, trace = loop.step(1)
            self.assertFalse(terminated)
            self.assertEqual([r["call_id"] for r in trace.tool_results], ["r1", "r2", "e1", "w1"])
            self.assertEqual(_tool_message_call_ids(memory), ["r1", "r2", "e1", "w1"])
            self.assertEqual(trace.tool_results[0]["output"], "   1 | old_a\n")
            self.assertEqual(trace.tool_results[1]["output"], "   1 | old_b\n")
            self.assertEqual(trace.tool_results[2]["exit_code"], 0)
            self.assertEqual(trace.tool_results[3]["exit_code"], 0)
            self.assertEqual(self.env.read_file("a.txt"), "   1 | new_a\n")
            self.assertEqual(self.env.read_file("b.txt"), "   1 | new_b\n")

            # Both reads completed before either write began
            last_read_end = max(events.index("read:a.txt:end"), events.index("read:b.txt:end"))
            first_write_start = min(
                events.index("edit:a.txt:start"), events.index("write:b.txt:start")
            )
            self.assertLess(last_read_end, first_write_start)
        finally:
            b_env.teardown()

    def test_disjoint_path_edits_execute_concurrently_with_deterministic_result_order(
        self,
    ) -> None:
        barrier = threading.Barrier(3, timeout=2.0)
        c_done = threading.Event()
        b_done = threading.Event()
        completion_order: list[str] = []
        order_lock = threading.Lock()

        class ConcurrentWriteEnv(Environment):
            def edit_file(
                self,
                rel_path: str,
                old_str: str = "",
                new_str: str = "",
                *,
                edits: Any = None,
            ) -> tuple[int, str]:
                barrier.wait()
                if rel_path == "a.txt":
                    if not b_done.wait(timeout=2.0):
                        raise TimeoutError("b.txt did not finish before a.txt")
                res = super().edit_file(rel_path, old_str, new_str, edits=edits)
                with order_lock:
                    completion_order.append(rel_path)
                if rel_path == "c.txt":
                    c_done.set()
                return res

            def write_file(self, rel_path: str, content: str) -> None:
                barrier.wait()
                if not c_done.wait(timeout=2.0):
                    raise TimeoutError("c.txt did not finish before b.txt")
                super().write_file(rel_path, content)
                with order_lock:
                    completion_order.append(rel_path)
                b_done.set()

        cw_env = ConcurrentWriteEnv(workspace_dir=self.workspace, cleanup_on_teardown=False)
        try:
            self.env.populate_files({"a.txt": "a0\n", "c.txt": "c0\n"})
            reg = _make_standard_registry(cw_env)
            model = MockModel(
                script=[
                    (
                        "Update three disjoint files.",
                        [
                            ToolCall(
                                id="w_a",
                                name="edit_file",
                                arguments={
                                    "path": "a.txt",
                                    "edits": [{"old_str": "a0", "new_str": "a1"}],
                                },
                            ),
                            ToolCall(
                                id="w_b",
                                name="write_file",
                                arguments={"path": "b.txt", "content": "b1\n"},
                            ),
                            ToolCall(
                                id="w_c",
                                name="edit_file",
                                arguments={
                                    "path": "c.txt",
                                    "edits": [{"old_str": "c0", "new_str": "c1"}],
                                },
                            ),
                        ],
                    )
                ]
            )
            memory = Memory(system_prompt="sys", user_prompt="disjoint writes")
            loop = AgentLoop(model=model, memory=memory, tools=reg)

            _, trace = loop.step(1)
            self.assertEqual(completion_order, ["c.txt", "b.txt", "a.txt"])
            self.assertEqual([r["call_id"] for r in trace.tool_results], ["w_a", "w_b", "w_c"])
            self.assertEqual(_tool_message_call_ids(memory), ["w_a", "w_b", "w_c"])
            self.assertEqual(self.env.read_file("a.txt"), "   1 | a1\n")
            self.assertEqual(self.env.read_file("b.txt"), "   1 | b1\n")
            self.assertEqual(self.env.read_file("c.txt"), "   1 | c1\n")
            self.assertEqual(memory.modified_files, {"a.txt", "b.txt", "c.txt"})
        finally:
            cw_env.teardown()

    def test_overlapping_path_edits_are_strictly_serialized(self) -> None:
        self.env.populate_files({"a.txt": "v0\n"})
        (self.workspace / "sub").mkdir()
        link_path = self.workspace / "link_a.txt"
        os.symlink(self.workspace / "a.txt", link_path)

        lock = threading.Lock()
        active = 0
        max_active = 0

        class OverlapTrackingEnv(Environment):
            def edit_file(
                self,
                rel_path: str,
                old_str: str = "",
                new_str: str = "",
                *,
                edits: Any = None,
            ) -> tuple[int, str]:
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    time.sleep(0.03)
                    return super().edit_file(rel_path, old_str, new_str, edits=edits)
                finally:
                    with lock:
                        active -= 1

        t_env = OverlapTrackingEnv(workspace_dir=self.workspace, cleanup_on_teardown=False)
        try:
            reg = _make_standard_registry(t_env)
            model = MockModel(
                script=[
                    (
                        "Chain overlapping edits via canonical, relative, and symlink paths.",
                        [
                            ToolCall(
                                id="e1",
                                name="edit_file",
                                arguments={
                                    "path": "a.txt",
                                    "edits": [{"old_str": "v0", "new_str": "v1"}],
                                },
                            ),
                            ToolCall(
                                id="e2",
                                name="edit_file",
                                arguments={
                                    "path": "./sub/../a.txt",
                                    "edits": [{"old_str": "v1", "new_str": "v2"}],
                                },
                            ),
                            ToolCall(
                                id="e3",
                                name="edit_file",
                                arguments={
                                    "path": "link_a.txt",
                                    "edits": [{"old_str": "v2", "new_str": "v3"}],
                                },
                            ),
                        ],
                    )
                ]
            )
            memory = Memory(system_prompt="sys", user_prompt="overlapping edits")
            loop = AgentLoop(model=model, memory=memory, tools=reg)

            _, trace = loop.step(1)
            self.assertEqual(max_active, 1)
            self.assertEqual([r["call_id"] for r in trace.tool_results], ["e1", "e2", "e3"])
            self.assertEqual([r["exit_code"] for r in trace.tool_results], [0, 0, 0])
            self.assertEqual(self.env.read_file("a.txt"), "   1 | v3\n")
        finally:
            t_env.teardown()

    def test_ancestor_descendant_write_paths_are_strictly_serialized(self) -> None:
        lock = threading.Lock()
        active = 0
        max_active = 0

        class TrackingWriteEnv(Environment):
            def write_file(self, rel_path: str, content: str) -> None:
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    time.sleep(0.03)
                    super().write_file(rel_path, content)
                finally:
                    with lock:
                        active -= 1

        t_env = TrackingWriteEnv(workspace_dir=self.workspace, cleanup_on_teardown=False)
        try:
            reg = _make_standard_registry(t_env)
            model = MockModel(
                script=[
                    (
                        "Write file then nested child under same path.",
                        [
                            ToolCall(
                                id="w1",
                                name="write_file",
                                arguments={"path": "conflict_node", "content": "file\n"},
                            ),
                            ToolCall(
                                id="w2",
                                name="write_file",
                                arguments={
                                    "path": "conflict_node/child.txt",
                                    "content": "child\n",
                                },
                            ),
                        ],
                    )
                ]
            )
            memory = Memory(system_prompt="sys", user_prompt="ancestor conflict")
            loop = AgentLoop(model=model, memory=memory, tools=reg)

            _, trace = loop.step(1)
            self.assertEqual(max_active, 1)
            self.assertEqual([r["call_id"] for r in trace.tool_results], ["w1", "w2"])
            self.assertEqual(trace.tool_results[0]["exit_code"], 0)
            self.assertEqual(trace.tool_results[1]["exit_code"], 1)
        finally:
            t_env.teardown()

    def test_mixed_disjoint_and_overlapping_edit_acts_as_barrier(self) -> None:
        first_pair_barrier = threading.Barrier(2, timeout=2.0)
        events_lock = threading.Lock()
        events: list[str] = []

        class BarrierEditEnv(Environment):
            def edit_file(
                self,
                rel_path: str,
                old_str: str = "",
                new_str: str = "",
                *,
                edits: Any = None,
            ) -> tuple[int, str]:
                tag = f"{rel_path}:{edits[0][0]}"
                with events_lock:
                    events.append(f"{tag}:start")
                if tag in ("a.txt:a0", "b.txt:b0"):
                    first_pair_barrier.wait()
                res = super().edit_file(rel_path, old_str, new_str, edits=edits)
                with events_lock:
                    events.append(f"{tag}:end")
                return res

        b_env = BarrierEditEnv(workspace_dir=self.workspace, cleanup_on_teardown=False)
        try:
            self.env.populate_files({"a.txt": "a0\n", "b.txt": "b0\n"})
            reg = _make_standard_registry(b_env)
            model = MockModel(
                script=[
                    (
                        "Edit a and b concurrently, then edit a again after barrier.",
                        [
                            ToolCall(
                                id="e1",
                                name="edit_file",
                                arguments={
                                    "path": "a.txt",
                                    "edits": [{"old_str": "a0", "new_str": "a1"}],
                                },
                            ),
                            ToolCall(
                                id="e2",
                                name="edit_file",
                                arguments={
                                    "path": "b.txt",
                                    "edits": [{"old_str": "b0", "new_str": "b1"}],
                                },
                            ),
                            ToolCall(
                                id="e3",
                                name="edit_file",
                                arguments={
                                    "path": "a.txt",
                                    "edits": [{"old_str": "a1", "new_str": "a2"}],
                                },
                            ),
                        ],
                    )
                ]
            )
            memory = Memory(system_prompt="sys", user_prompt="disjoint then overlapping")
            loop = AgentLoop(model=model, memory=memory, tools=reg)

            _, trace = loop.step(1)
            self.assertEqual([r["call_id"] for r in trace.tool_results], ["e1", "e2", "e3"])
            self.assertEqual([r["exit_code"] for r in trace.tool_results], [0, 0, 0])
            self.assertEqual(self.env.read_file("a.txt"), "   1 | a2\n")
            self.assertEqual(self.env.read_file("b.txt"), "   1 | b1\n")

            third_start = events.index("a.txt:a1:start")
            self.assertLess(events.index("a.txt:a0:end"), third_start)
            self.assertLess(events.index("b.txt:b0:end"), third_start)
        finally:
            b_env.teardown()

    def test_unresolvable_write_paths_and_read_only_env_act_as_sequential_barriers(
        self,
    ) -> None:
        lock = threading.Lock()
        active = 0
        max_active = 0

        class TrackingEnv(Environment):
            def write_file(self, rel_path: str, content: str) -> None:
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    time.sleep(0.02)
                    super().write_file(rel_path, content)
                finally:
                    with lock:
                        active -= 1

        t_env = TrackingEnv(workspace_dir=self.workspace, cleanup_on_teardown=False)
        try:
            reg = _make_standard_registry(t_env)
            model = MockModel(
                script=[
                    (
                        "Write valid, then outside workspace, then malformed, then valid.",
                        [
                            ToolCall(
                                id="w1",
                                name="write_file",
                                arguments={"path": "a.txt", "content": "ok_a\n"},
                            ),
                            ToolCall(
                                id="w_bad",
                                name="write_file",
                                arguments={"path": "../escape.txt", "content": "nope\n"},
                            ),
                            ToolCall(
                                id="w_raw",
                                name="write_file",
                                arguments={"_raw_arguments": '{"path": "x.txt"'},
                            ),
                            ToolCall(
                                id="w2",
                                name="write_file",
                                arguments={"path": "b.txt", "content": "ok_b\n"},
                            ),
                        ],
                    )
                ]
            )
            memory = Memory(system_prompt="sys", user_prompt="barrier on invalid paths")
            loop = AgentLoop(model=model, memory=memory, tools=reg)

            _, trace = loop.step(1)
            self.assertEqual(max_active, 1)
            self.assertEqual(
                [r["call_id"] for r in trace.tool_results],
                ["w1", "w_bad", "w_raw", "w2"],
            )
            self.assertEqual([r["exit_code"] for r in trace.tool_results], [0, 1, 1, 0])
            self.assertIn("Access denied", trace.tool_results[1]["output"])
            self.assertIn("Invalid JSON arguments", trace.tool_results[2]["output"])
            self.assertEqual(self.env.read_file("a.txt"), "   1 | ok_a\n")
            self.assertEqual(self.env.read_file("b.txt"), "   1 | ok_b\n")
        finally:
            t_env.teardown()

        # ReadOnlyEnvironment also falls back cleanly to sequential and blocks writes
        ro_env = ReadOnlyEnvironment(self.env)
        ro_reg = _make_standard_registry(ro_env)
        ro_model = MockModel(
            script=[
                (
                    "Attempt writes in read-only env.",
                    [
                        ToolCall(
                            id="ro1",
                            name="write_file",
                            arguments={"path": "x.txt", "content": "x"},
                        ),
                        ToolCall(
                            id="ro2",
                            name="write_file",
                            arguments={"path": "y.txt", "content": "y"},
                        ),
                    ],
                )
            ]
        )
        ro_loop = AgentLoop(
            model=ro_model,
            memory=Memory(system_prompt="sys", user_prompt="ro"),
            tools=ro_reg,
        )
        _, ro_trace = ro_loop.step(1)
        self.assertEqual([r["call_id"] for r in ro_trace.tool_results], ["ro1", "ro2"])
        self.assertEqual([r["exit_code"] for r in ro_trace.tool_results], [1, 1])

    def test_ask_mode_serializes_disjoint_writes_and_git_read_while_keeping_reads_parallel(
        self,
    ) -> None:
        self.env.populate_files({"a.txt": "a0\n", "b.txt": "b0\n"})
        confirm_lock = threading.Lock()
        active_confirms = 0
        max_active_confirms = 0
        confirm_log: list[tuple[str, str]] = []

        def confirm_handler(action: str, detail: str) -> bool:
            nonlocal active_confirms, max_active_confirms
            with confirm_lock:
                active_confirms += 1
                max_active_confirms = max(max_active_confirms, active_confirms)
                confirm_log.append((action, detail))
            try:
                time.sleep(0.03)
                return True
            finally:
                with confirm_lock:
                    active_confirms -= 1

        read_barrier = threading.Barrier(2, timeout=2.0)

        class ReadBarrierEnv(Environment):
            def read_file(self, path_str: str, start_line: int = 1, end_line: int = -1) -> str:
                read_barrier.wait()
                return super().read_file(path_str, start_line=start_line, end_line=end_line)

            def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                return 0, f"ran:{command}"

        inner = ReadBarrierEnv(workspace_dir=self.workspace, cleanup_on_teardown=False)
        guarded = GuardedEnvironment(inner, mode="ask", confirm_handler=confirm_handler)
        try:
            reg = _make_standard_registry(guarded)
            model = MockModel(
                script=[
                    (
                        "Reads run concurrently; disjoint writes and git_read serialize in ask mode.",
                        [
                            ToolCall(id="r1", name="read_file", arguments={"path": "a.txt"}),
                            ToolCall(id="r2", name="read_file", arguments={"path": "b.txt"}),
                            ToolCall(
                                id="e1",
                                name="edit_file",
                                arguments={
                                    "path": "a.txt",
                                    "edits": [{"old_str": "a0", "new_str": "a1"}],
                                },
                            ),
                            ToolCall(
                                id="w1",
                                name="write_file",
                                arguments={"path": "b.txt", "content": "b1\n"},
                            ),
                            ToolCall(id="g1", name="git_read", arguments={"action": "status"}),
                            ToolCall(id="g2", name="git_read", arguments={"action": "branch"}),
                        ],
                    )
                ]
            )
            memory = Memory(system_prompt="sys", user_prompt="ask mode safety")
            loop = AgentLoop(model=model, memory=memory, tools=reg)

            _, trace = loop.step(1)
            self.assertEqual(max_active_confirms, 1)
            self.assertEqual(
                confirm_log,
                [
                    ("edit_file", "Edit 'a.txt' (1 edits)"),
                    ("write_file", "Write 'b.txt'"),
                    ("bash", "git status"),
                    ("bash", "git branch"),
                ],
            )
            self.assertEqual(
                [r["call_id"] for r in trace.tool_results],
                ["r1", "r2", "e1", "w1", "g1", "g2"],
            )
            self.assertEqual([r["exit_code"] for r in trace.tool_results], [0, 0, 0, 0, 0, 0])
            self.assertEqual(self.env.read_file("a.txt"), "   1 | a1\n")
            self.assertEqual(self.env.read_file("b.txt"), "   1 | b1\n")
        finally:
            guarded.teardown()

    def test_switching_guarded_env_from_ask_to_auto_enables_disjoint_write_parallelism(
        self,
    ) -> None:
        write_barrier = threading.Barrier(2, timeout=2.0)

        class WriteBarrierEnv(Environment):
            def write_file(self, rel_path: str, content: str) -> None:
                if rel_path in ("c.txt", "d.txt"):
                    write_barrier.wait()
                super().write_file(rel_path, content)

        inner = WriteBarrierEnv(workspace_dir=self.workspace, cleanup_on_teardown=False)
        guarded = GuardedEnvironment(inner, mode="ask", confirm_handler=lambda _a, _d: True)
        try:
            reg = _make_standard_registry(guarded)
            model = MockModel(
                script=[
                    (
                        "Step 1 in ask mode.",
                        [
                            ToolCall(
                                id="a1",
                                name="write_file",
                                arguments={"path": "a.txt", "content": "a"},
                            ),
                            ToolCall(
                                id="b1",
                                name="write_file",
                                arguments={"path": "b.txt", "content": "b"},
                            ),
                        ],
                    ),
                    (
                        "Step 2 in auto mode.",
                        [
                            ToolCall(
                                id="c1",
                                name="write_file",
                                arguments={"path": "c.txt", "content": "c"},
                            ),
                            ToolCall(
                                id="d1",
                                name="write_file",
                                arguments={"path": "d.txt", "content": "d"},
                            ),
                        ],
                    ),
                ]
            )
            memory = Memory(system_prompt="sys", user_prompt="toggle mode")
            loop = AgentLoop(model=model, memory=memory, tools=reg)

            _, trace1 = loop.step(1)
            self.assertEqual([r["exit_code"] for r in trace1.tool_results], [0, 0])

            guarded.mode = "auto"
            _, trace2 = loop.step(2)
            self.assertEqual([r["exit_code"] for r in trace2.tool_results], [0, 0])
            self.assertEqual(self.env.read_file("c.txt"), "   1 | c")
            self.assertEqual(self.env.read_file("d.txt"), "   1 | d")
        finally:
            guarded.teardown()

    def test_parallel_batch_respects_max_parallel_tool_workers_bound(self) -> None:
        lock = threading.Lock()
        active = 0
        max_active = 0

        class BoundedTool:
            name = "bounded_read"
            parallel_safe = True
            description = "Tracks concurrency bound."
            parameters = {"type": "object", "properties": {"idx": {"type": "integer"}}}

            def execute(self, idx: int) -> tuple[int, str]:
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    time.sleep(0.03)
                    return 0, f"item:{idx}"
                finally:
                    with lock:
                        active -= 1

        reg = ToolRegistry(env=self.env)
        reg.register(BoundedTool())
        calls = [ToolCall(id=f"c{i}", name="bounded_read", arguments={"idx": i}) for i in range(6)]
        model = MockModel(script=[("Run 6 bounded parallel calls.", calls)])
        memory = Memory(system_prompt="sys", user_prompt="bound check")
        loop = AgentLoop(model=model, memory=memory, tools=reg, max_parallel_tool_workers=2)

        _, trace = loop.step(1)
        self.assertEqual(max_active, 2)
        self.assertEqual([r["call_id"] for r in trace.tool_results], [f"c{i}" for i in range(6)])
        self.assertEqual([r["output"] for r in trace.tool_results], [f"item:{i}" for i in range(6)])

    def test_cancellation_aborts_unstarted_queued_calls_in_parallel_batch(self) -> None:
        first_wave_barrier = threading.Barrier(2, timeout=2.0)
        cancelled = threading.Event()
        started_lock = threading.Lock()
        started: list[str] = []

        class QueueCancelTool:
            name = "slow_read"
            parallel_safe = True
            description = "Synchronizes first wave then cancels."
            parameters = {"type": "object", "properties": {"label": {"type": "string"}}}

            def execute(self, label: str) -> tuple[int, str]:
                with started_lock:
                    started.append(label)
                if label in ("c1", "c2"):
                    first_wave_barrier.wait()
                    cancelled.set()
                return 0, f"done:{label}"

        reg = ToolRegistry(env=self.env)
        reg.register(QueueCancelTool())
        model = MockModel(
            script=[
                (
                    "Queue 4 parallel calls across 2 workers.",
                    [
                        ToolCall(id="c1", name="slow_read", arguments={"label": "c1"}),
                        ToolCall(id="c2", name="slow_read", arguments={"label": "c2"}),
                        ToolCall(id="c3", name="slow_read", arguments={"label": "c3"}),
                        ToolCall(id="c4", name="slow_read", arguments={"label": "c4"}),
                    ],
                )
            ]
        )
        memory = Memory(system_prompt="sys", user_prompt="cancel queued")
        loop = AgentLoop(
            model=model,
            memory=memory,
            tools=reg,
            cancel_probe=cancelled.is_set,
            max_parallel_tool_workers=2,
        )

        with self.assertRaises(ModelCancelledError):
            loop.step(1)

        self.assertEqual(set(started), {"c1", "c2"})

    def test_cancellation_between_batches_skips_following_batch(self) -> None:
        read_barrier = threading.Barrier(2, timeout=2.0)
        cancelled = threading.Event()
        bash_invoked = False

        class CancelBetweenBatchesEnv(Environment):
            def read_file(self, path_str: str, start_line: int = 1, end_line: int = -1) -> str:
                read_barrier.wait()
                cancelled.set()
                return super().read_file(path_str, start_line=start_line, end_line=end_line)

            def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                nonlocal bash_invoked
                bash_invoked = True
                return 0, "should not run"

        c_env = CancelBetweenBatchesEnv(workspace_dir=self.workspace, cleanup_on_teardown=False)
        try:
            self.env.populate_files({"a.txt": "a\n", "b.txt": "b\n"})
            reg = _make_standard_registry(c_env)
            model = MockModel(
                script=[
                    (
                        "Reads then bash.",
                        [
                            ToolCall(id="r1", name="read_file", arguments={"path": "a.txt"}),
                            ToolCall(id="r2", name="read_file", arguments={"path": "b.txt"}),
                            ToolCall(id="b1", name="bash", arguments={"command": "echo never"}),
                        ],
                    )
                ]
            )
            memory = Memory(system_prompt="sys", user_prompt="cancel between batches")
            loop = AgentLoop(
                model=model,
                memory=memory,
                tools=reg,
                cancel_probe=cancelled.is_set,
            )

            with self.assertRaises(ModelCancelledError):
                loop.step(1)

            self.assertFalse(bash_invoked)
        finally:
            c_env.teardown()

    def test_worker_raised_model_cancelled_error_aborts_unstarted_queued_calls(self) -> None:
        first_wave_barrier = threading.Barrier(2, timeout=2.0)
        c1_raising = threading.Event()
        started_lock = threading.Lock()
        started: list[str] = []

        class RaisingCancelTool:
            name = "cancel_raising_read"
            parallel_safe = True
            description = "First worker raises ModelCancelledError directly."
            parameters = {"type": "object", "properties": {"label": {"type": "string"}}}

            def execute(self, label: str) -> tuple[int, str]:
                with started_lock:
                    started.append(label)
                if label in ("c1", "c2"):
                    first_wave_barrier.wait()
                    if label == "c1":
                        c1_raising.set()
                        raise ModelCancelledError("tool cancelled directly")
                    if not c1_raising.wait(timeout=2.0):
                        raise TimeoutError("c1 did not signal before raising")
                    time.sleep(0.05)
                return 0, f"done:{label}"

        reg = ToolRegistry(env=self.env)
        reg.register(RaisingCancelTool())
        model = MockModel(
            script=[
                (
                    "Four parallel calls where c1 raises ModelCancelledError.",
                    [
                        ToolCall(id="c1", name="cancel_raising_read", arguments={"label": "c1"}),
                        ToolCall(id="c2", name="cancel_raising_read", arguments={"label": "c2"}),
                        ToolCall(id="c3", name="cancel_raising_read", arguments={"label": "c3"}),
                        ToolCall(id="c4", name="cancel_raising_read", arguments={"label": "c4"}),
                    ],
                )
            ]
        )
        memory = Memory(system_prompt="sys", user_prompt="worker raises cancel")
        loop = AgentLoop(model=model, memory=memory, tools=reg, max_parallel_tool_workers=2)

        with self.assertRaises(ModelCancelledError):
            loop.step(1)

        self.assertEqual(set(started), {"c1", "c2"})

    def test_pre_cancelled_probe_aborts_before_any_tool_executes(self) -> None:
        called = False

        class NeverRunTool:
            name = "never_run"
            parallel_safe = True
            description = "Must not run when pre-cancelled."
            parameters = {"type": "object", "properties": {}}

            def execute(self) -> tuple[int, str]:
                nonlocal called
                called = True
                return 0, "ran"

        reg = ToolRegistry(env=self.env)
        reg.register(NeverRunTool())
        model = MockModel(
            script=[
                (
                    "Two tools when already cancelled.",
                    [
                        ToolCall(id="c1", name="never_run", arguments={}),
                        ToolCall(id="c2", name="never_run", arguments={}),
                    ],
                )
            ]
        )
        loop = AgentLoop(
            model=model,
            memory=Memory(system_prompt="sys", user_prompt="pre-cancelled"),
            tools=reg,
            cancel_probe=lambda: True,
        )

        with self.assertRaises(ModelCancelledError):
            loop.step(1)
        self.assertFalse(called)

    def test_magic_mock_environment_terminates_without_infinite_unwrap(self) -> None:
        from unittest.mock import MagicMock

        class EchoTool:
            name = "echo"
            description = "Echo"
            parameters = {"type": "object", "properties": {"text": {"type": "string"}}}

            def execute(self, text: str = "") -> tuple[int, str]:
                return 0, text

        reg = ToolRegistry(env=MagicMock())
        reg.register(EchoTool())
        model = MockModel(
            script=[
                (
                    "Echo once.",
                    [ToolCall(id="c1", name="echo", arguments={"text": "ok"})],
                )
            ]
        )
        loop = AgentLoop(
            model=model,
            memory=Memory(system_prompt="sys", user_prompt="mock env"),
            tools=reg,
        )
        terminated, trace = loop.step(1)
        self.assertFalse(terminated)
        self.assertEqual([r["call_id"] for r in trace.tool_results], ["c1"])
        self.assertEqual(trace.tool_results[0]["output"], "ok")


class TestAuditLoopFixes(unittest.TestCase):
    def test_partition_serializes_subagent_in_ask_mode_and_respects_call_parallel_safety(self):
        """Invariant: subagent is serialized in ask mode, and write-capable subagent calls are
        never batched alongside read tools even in auto mode."""
        from core.environment import Environment, GuardedEnvironment

        class _CallAwareSubagent:
            name = "subagent"
            parallel_safe = True
            modifies_files = False
            terminates_loop = False
            description = "subagent"
            parameters = {"type": "object", "properties": {}}

            def is_call_parallel_safe(self, arguments):
                return isinstance(arguments, dict) and arguments.get("agent") in (
                    "explore",
                    "reviewer",
                )

            def execute(self, **kwargs):
                return 0, "ok"

        class _ReadTool:
            name = "read_file"
            parallel_safe = True
            modifies_files = False
            terminates_loop = False
            description = "read"
            parameters = {"type": "object", "properties": {}}

            def execute(self, **kwargs):
                return 0, "ok"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_env = Environment(workspace_dir=root / "ws", logs_dir=root / "logs")
            ask_env = GuardedEnvironment(base_env, mode="ask", confirm_handler=lambda a, d: True)
            auto_env = GuardedEnvironment(base_env, mode="auto")

            for env, expect_explore_parallel in ((ask_env, False), (auto_env, True)):
                reg = ToolRegistry(env=env)
                reg.register(_ReadTool())
                reg.register(_CallAwareSubagent())
                loop = AgentLoop(
                    model=MockModel([]),
                    memory=Memory(system_prompt="sys", user_prompt="test"),
                    tools=reg,
                )
                read_call = ToolCall(id="r1", name="read_file", arguments={"path": "a.py"})
                explore_call = ToolCall(
                    id="s1", name="subagent", arguments={"agent": "explore", "task": "scan"}
                )
                worker_call = ToolCall(
                    id="s2", name="subagent", arguments={"agent": "worker", "task": "edit"}
                )
                review_fix_call = ToolCall(
                    id="s3", name="subagent", arguments={"agent": "review-fix", "task": "fix"}
                )

                batches_ro = loop._partition_tool_calls([read_call, explore_call], env)
                if expect_explore_parallel:
                    self.assertEqual(len(batches_ro), 1)
                    self.assertTrue(batches_ro[0].parallel)
                else:
                    self.assertEqual(len(batches_ro), 2)
                    self.assertFalse(batches_ro[0].parallel)
                    self.assertFalse(batches_ro[1].parallel)

                batches_rw = loop._partition_tool_calls(
                    [read_call, worker_call, explore_call, review_fix_call], env
                )
                self.assertEqual([b.parallel for b in batches_rw], [False, False, False, False])
                self.assertEqual(
                    [[c.id for c in b.calls] for b in batches_rw],
                    [["r1"], ["s2"], ["s1"], ["s3"]],
                )

    def test_paths_overlap_detects_hardlinks_case_aliases_and_keeps_disjoint_new_files(self):
        """Invariant: _paths_overlap catches hard links and case-insensitive aliases without
        falsely overlapping a new file against a sibling existing subdirectory file."""
        import os
        from unittest import mock

        from core.loop import _paths_overlap

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.py"
            target.write_text("x = 1\n", encoding="utf-8")
            hardlink = root / "hardlink.py"
            os.link(target, hardlink)
            existing_dir = root / "pkg"
            existing_dir.mkdir()
            existing_sub = existing_dir / "mod.py"
            existing_sub.write_text("y = 2\n", encoding="utf-8")

            self.assertTrue(_paths_overlap(hardlink, [target]))
            self.assertFalse(_paths_overlap(root / "new_a.py", [existing_sub]))
            self.assertTrue(_paths_overlap(existing_dir, [existing_sub]))

            # Simulate case-insensitive filesystem (e.g. macOS APFS / Windows) portably on Linux too.
            with mock.patch("core.loop._is_case_insensitive_dir", return_value=True):
                self.assertTrue(_paths_overlap(root / "Foo.py", [root / "foo.py"]))
                self.assertTrue(_paths_overlap(root / "DIR" / "a.py", [root / "dir" / "A.py"]))
                self.assertTrue(_paths_overlap(root / "dir", [root / "DIR" / "nested.py"]))
                self.assertFalse(_paths_overlap(root / "foo.py", [root / "bar.py"]))

            # On a case-sensitive filesystem, distinct-case non-existent names remain disjoint.
            with (
                mock.patch("core.loop._is_case_insensitive_dir", return_value=False),
                mock.patch("core.loop.os.path.normcase", side_effect=lambda s: s),
            ):
                self.assertFalse(_paths_overlap(root / "NewA.py", [root / "newa.py"]))


if __name__ == "__main__":
    unittest.main()
