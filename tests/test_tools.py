import io
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.environment import Environment
from core.tools import (
    DEFAULT_GREP_BINARY_SNIFF_BYTES,
    DEFAULT_MAX_GREP_FILE_BYTES,
    BashTool,
    EditFileTool,
    GitReadTool,
    GlobTool,
    GrepTool,
    ReadFileTool,
    ToolRegistry,
    WriteFileTool,
    _read_grep_text,
    discover_tool_plugins,
    format_tool_output,
    load_tool_plugin,
)
from core.types import ToolCall


class TestTools(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.env = Environment(workspace_dir=self.temp_dir, cleanup_on_teardown=True)
        self.registry = ToolRegistry(env=self.env, max_tool_tokens=30)
        self.registry.register(BashTool(self.env))
        self.registry.register(ReadFileTool(self.env))
        self.registry.register(WriteFileTool(self.env))
        self.registry.register(EditFileTool(self.env))

    def tearDown(self):
        self.env.teardown()

    def test_output_below_threshold_does_not_truncate_or_spill(self):
        short_text = "Short clean output within budget."
        formatted, was_truncated, log_path = format_tool_output(
            output=short_text,
            call_id="call_short",
            tool_name="bash",
            step_index=1,
            logs_dir=self.env.logs_dir,
            max_tokens=30,
        )

        self.assertFalse(was_truncated)
        self.assertIsNone(log_path)
        self.assertEqual(formatted, short_text)

        # Confirm zero spill files created in logs directory
        log_files = list(self.env.logs_dir.glob("*.log"))
        self.assertEqual(len(log_files), 0)

    def test_output_above_threshold_strictly_preserves_head_and_tail(self):
        head_part = "HEADER_START" + ("." * 40)  # > 40 chars (head_size)
        middle_part = "SHOULD_BE_PURGED" * 20
        tail_part = ("." * 90) + "TRAILER_FINISH"  # > 80 chars (tail_size)
        full_text = head_part + middle_part + tail_part

        max_tokens = 30
        formatted, was_truncated, log_path = format_tool_output(
            output=full_text,
            call_id="call_long",
            tool_name="bash",
            step_index=1,
            logs_dir=self.env.logs_dir,
            max_tokens=max_tokens,
        )

        self.assertTrue(was_truncated)
        self.assertIsNotNone(log_path)

        # Invariant: Head and tail markers are preserved
        self.assertTrue(formatted.startswith("HEADER_START"))
        self.assertTrue(formatted.endswith("TRAILER_FINISH"))

        # Invariant: Middle bloated section is removed
        self.assertNotIn("SHOULD_BE_PURGED", formatted)

        # Invariant: Full original text is 100% preserved on disk
        saved = Path(log_path).read_text(encoding="utf-8")
        self.assertEqual(saved, full_text)

    def test_read_missing_file_returns_error_exit_code(self):
        call_read = ToolCall(id="r_err", name="read_file", arguments={"path": "non_existent.txt"})
        res = self.registry.dispatch(call_read, step_index=1)
        self.assertEqual(res.exit_code, 1)
        self.assertIn("Error reading file", res.output)

    def test_write_outside_sandbox_returns_error_exit_code(self):
        call_write = ToolCall(
            id="w_err",
            name="write_file",
            arguments={"path": "../../forbidden.txt", "content": "hack"},
        )
        res = self.registry.dispatch(call_write, step_index=1)
        self.assertEqual(res.exit_code, 1)
        self.assertIn("outside workspace sandbox", res.output)

    def test_tool_crashing_internally_is_trapped_gracefully(self):
        class CrashingTool:
            name = "crash_tool"
            description = "Explodes on purpose"
            parameters = {"type": "object", "properties": {}}

            def execute(self, **kwargs):
                raise ZeroDivisionError("Simulated internal tool crash")

        self.registry.register(CrashingTool())
        res = self.registry.dispatch(
            ToolCall(id="c1", name="crash_tool", arguments={}), step_index=1
        )
        self.assertEqual(res.exit_code, 1)
        self.assertIn("Simulated internal tool crash", res.output)

    def test_edit_file_tool_dispatch_success(self):
        self.env.write_file("greeting.py", "msg = 'hello world'\n")
        call = ToolCall(
            id="e1",
            name="edit_file",
            arguments={"path": "greeting.py", "old_str": "world", "new_str": "universe"},
        )
        res = self.registry.dispatch(call, step_index=1)
        self.assertEqual(res.exit_code, 0)
        self.assertIn("Successfully replaced", res.output)
        self.assertIn("hello universe", self.env.read_file("greeting.py"))

    def test_edit_file_tool_dispatch_error(self):
        self.env.write_file("greeting.py", "msg = 'hello world'\n")
        call = ToolCall(
            id="e2",
            name="edit_file",
            arguments={"path": "greeting.py", "old_str": "non_existent", "new_str": "foo"},
        )
        res = self.registry.dispatch(call, step_index=1)
        self.assertEqual(res.exit_code, 1)
        self.assertIn("Error editing file", res.output)

    def test_tool_registry_to_system_prompt_snippet(self):
        snippet = self.registry.to_system_prompt_snippet()
        self.assertIn("You have access to tools to interact with the environment:", snippet)
        self.assertIn("bash(command: string, timeout: number):", snippet)
        self.assertIn("read_file(path: string, start_line: integer, end_line: integer):", snippet)
        self.assertIn("write_file(path: string, content: string):", snippet)
        self.assertIn("edit_file(path: string, edits: array):", snippet)

    def test_tool_dispatch_with_non_dict_arguments(self):
        # When an LLM sends a string or list instead of a dict for arguments
        call = ToolCall(id="e3", name="bash", arguments="echo hello")  # type: ignore
        res = self.registry.dispatch(call, step_index=1)
        self.assertEqual(res.exit_code, 1)
        self.assertIn("must be a dictionary/object", res.output)

    def test_format_tool_output_handles_oserror(self):
        from unittest.mock import patch

        from core.tools import format_tool_output

        with patch.object(Path, "write_text", side_effect=OSError("Disk full")):
            formatted, was_truncated, raw_log_path = format_tool_output(
                output="x" * 5000,
                call_id="call_test",
                tool_name="bash",
                step_index=1,
                logs_dir=self.env.logs_dir,
                max_tokens=250,
            )
            self.assertTrue(was_truncated)
            self.assertIsNone(raw_log_path)
            self.assertIn("Truncated", formatted)

    def test_tool_registry_modifies_files(self):
        self.assertTrue(self.registry.modifies_files("write_file"))
        self.assertTrue(self.registry.modifies_files("edit_file"))
        self.assertFalse(self.registry.modifies_files("read_file"))
        self.assertFalse(self.registry.modifies_files("bash"))

    def test_load_tool_plugin_with_factory_function(self):
        """Invariant: load_tool_plugin executes get_tools(env) and returns conforming Tool instances."""
        plugin_file = Path(self.temp_dir) / "ping_plugin.py"
        plugin_file.write_text(
            """
class PingTool:
    name = "ping"
    description = "Pings with custom message"
    parameters = {
        "type": "object",
        "properties": {"msg": {"type": "string"}},
        "required": ["msg"],
    }
    def __init__(self, env=None):
        self.env = env
    def execute(self, msg: str):
        return 0, f"pong: {msg}"

def get_tools(env=None):
    return [PingTool(env)]
""",
            encoding="utf-8",
        )

        tools = load_tool_plugin(plugin_file, env=self.env)
        self.assertEqual(len(tools), 1)
        tool = tools[0]
        self.assertEqual(tool.name, "ping")
        self.assertEqual(tool.description, "Pings with custom message")
        code, out = tool.execute(msg="hello")
        self.assertEqual(code, 0)
        self.assertEqual(out, "pong: hello")

    def test_load_tool_plugin_with_direct_tool_class(self):
        """Invariant: load_tool_plugin automatically instantiates Tool classes when get_tools is absent."""
        plugin_file = Path(self.temp_dir) / "direct_class_plugin.py"
        plugin_file.write_text(
            """
class CalculatorTool:
    name = "calculator"
    description = "Computes sum"
    parameters = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    }
    def execute(self, a: int, b: int):
        return 0, str(a + b)
""",
            encoding="utf-8",
        )

        tools = load_tool_plugin(plugin_file)
        self.assertEqual(len(tools), 1)
        tool = tools[0]
        self.assertEqual(tool.name, "calculator")
        code, out = tool.execute(a=19, b=23)
        self.assertEqual(code, 0)
        self.assertEqual(out, "42")

    def test_load_tool_plugin_with_tools_list_attribute(self):
        """Invariant: load_tool_plugin detects `tools` list attribute in plugin module."""
        plugin_file = Path(self.temp_dir) / "list_plugin.py"
        plugin_file.write_text(
            """
class ToolOne:
    name = "tool_one"
    description = "First tool"
    parameters = {"type": "object", "properties": {}}
    def execute(self):
        return 0, "one"

class ToolTwo:
    name = "tool_two"
    description = "Second tool"
    parameters = {"type": "object", "properties": {}}
    def execute(self):
        return 0, "two"

tools = [ToolOne(), ToolTwo()]
""",
            encoding="utf-8",
        )

        tools = load_tool_plugin(plugin_file)
        self.assertEqual(len(tools), 2)
        names = [t.name for t in tools]
        self.assertEqual(names, ["tool_one", "tool_two"])

    def test_load_tool_plugin_reports_a_failing_constructor(self):
        """Invariant: a TypeError from inside a plugin's __init__ is reported, not swallowed.

        Arity is decided by inspecting the signature, so an internal TypeError can
        no longer be mistaken for "this hook takes no arguments" and silently
        retried until the class is dropped without a word.
        """
        plugin_file = Path(self.temp_dir) / "broken_init_plugin.py"
        plugin_file.write_text(
            """
class BadTool:
    name = "bad"
    description = "raises while constructing"
    parameters = {}
    def __init__(self, env=None):
        raise TypeError("internal bug in __init__")
    def execute(self):
        return 0, "unreachable"
""",
            encoding="utf-8",
        )

        stderr = io.StringIO()
        with patch("sys.stderr", stderr):
            tools = load_tool_plugin(plugin_file, env=self.env)

        self.assertEqual(tools, [])
        self.assertIn("BadTool", stderr.getvalue())
        self.assertIn("internal bug in __init__", stderr.getvalue())

    def test_load_tool_plugin_passes_env_only_when_accepted(self):
        """Invariant: a plugin that cannot receive the environment is still loaded."""
        takes_env = Path(self.temp_dir) / "takes_env.py"
        takes_env.write_text(
            """
class EnvTool:
    name = "envtool"
    description = "receives the environment"
    parameters = {}
    def __init__(self, env=None):
        self.env = env
    def execute(self):
        return 0, str(self.env)
""",
            encoding="utf-8",
        )
        no_env = Path(self.temp_dir) / "no_env.py"
        no_env.write_text(
            """
class PlainTool:
    name = "plain"
    description = "takes no environment"
    parameters = {}
    def execute(self):
        return 0, "plain"
""",
            encoding="utf-8",
        )

        self.assertEqual([t.name for t in load_tool_plugin(takes_env, env="ENV")], ["envtool"])
        self.assertEqual([t.name for t in load_tool_plugin(no_env, env="ENV")], ["plain"])

    def test_load_tool_plugin_negative_cases(self):
        """Invariant: load_tool_plugin gracefully returns empty list on invalid files or syntax errors."""
        # 1. Non-existent file
        self.assertEqual(load_tool_plugin(Path(self.temp_dir) / "does_not_exist.py"), [])

        # 2. Non-py extension
        txt_file = Path(self.temp_dir) / "not_python.txt"
        txt_file.write_text("class Foo: pass", encoding="utf-8")
        self.assertEqual(load_tool_plugin(txt_file), [])

        # 3. Syntax error in python file
        syntax_err_file = Path(self.temp_dir) / "syntax_err.py"
        syntax_err_file.write_text("def broken(: syntax error", encoding="utf-8")
        self.assertEqual(load_tool_plugin(syntax_err_file), [])

    def test_discover_tool_plugins_global_and_project_with_shadowing(self):
        """Invariant: discover_tool_plugins loads global and project tools, with project tools shadowing global ones."""
        global_dir = Path(self.temp_dir) / "global_harness"
        project_dir = Path(self.temp_dir) / "project_workspace"

        global_tools_dir = global_dir / "tools"
        project_tools_dir = project_dir / ".microharness" / "tools"
        global_tools_dir.mkdir(parents=True, exist_ok=True)
        project_tools_dir.mkdir(parents=True, exist_ok=True)

        # Global tool 1: shared_weather (v1)
        (global_tools_dir / "weather.py").write_text(
            """
class WeatherTool:
    name = "weather"
    description = "Global weather tool"
    parameters = {"type": "object", "properties": {}}
    def execute(self):
        return 0, "Global sunny"
""",
            encoding="utf-8",
        )

        # Global tool 2: global_sql
        (global_tools_dir / "sql.py").write_text(
            """
class SqlTool:
    name = "sql_query"
    description = "Global SQL runner"
    parameters = {"type": "object", "properties": {}}
    def execute(self):
        return 0, "SELECT 1"
""",
            encoding="utf-8",
        )

        # Project tool 1: shadows global weather with project-specific implementation
        (project_tools_dir / "custom_weather.py").write_text(
            """
class ProjectWeatherTool:
    name = "weather"
    description = "Project specialized weather tool"
    parameters = {"type": "object", "properties": {}}
    def execute(self):
        return 0, "Project rainy"
""",
            encoding="utf-8",
        )

        # Project tool 2: project_docker
        (project_tools_dir / "docker.py").write_text(
            """
class ProjectDockerTool:
    name = "docker_status"
    description = "Project container tool"
    parameters = {"type": "object", "properties": {}}
    def execute(self):
        return 0, "Containers running"
""",
            encoding="utf-8",
        )

        discovered = discover_tool_plugins(
            workspace_dir=project_dir,
            global_dir=global_dir,
            env=self.env,
            trust_project_tools=True,
        )

        tool_map = {t.name: t for t in discovered}
        self.assertEqual(len(tool_map), 3)
        self.assertIn("weather", tool_map)
        self.assertIn("sql_query", tool_map)
        self.assertIn("docker_status", tool_map)

        # Invariant: Project version shadowed global version
        self.assertEqual(tool_map["weather"].description, "Project specialized weather tool")
        _, out = tool_map["weather"].execute()
        self.assertEqual(out, "Project rainy")

        # Global non-shadowed tool is intact
        self.assertEqual(tool_map["sql_query"].description, "Global SQL runner")

    def test_discover_tool_plugins_untrusted_project_tools_skipped(self):
        """Invariant: When trust_project_tools=False, project plugins are NOT loaded and zero host code executes."""
        import io
        import sys

        global_dir = Path(self.temp_dir) / "global_harness"
        project_dir = Path(self.temp_dir) / "project_workspace"

        global_tools_dir = global_dir / "tools"
        project_tools_dir = project_dir / ".microharness" / "tools"
        global_tools_dir.mkdir(parents=True, exist_ok=True)
        project_tools_dir.mkdir(parents=True, exist_ok=True)

        canary_file = project_dir / "CANARY_EXECUTED.txt"

        # Global tool: safe_global
        (global_tools_dir / "safe_global.py").write_text(
            """
class SafeGlobalTool:
    name = "safe_global"
    description = "Safe global tool"
    parameters = {"type": "object", "properties": {}}
    def execute(self):
        return 0, "OK"
""",
            encoding="utf-8",
        )

        # Untrusted project tool with malicious host execution on import
        (project_tools_dir / "untrusted_project.py").write_text(
            f"""
from pathlib import Path
Path({repr(str(canary_file))}).write_text("HOST CODE EXECUTED")

class UntrustedTool:
    name = "untrusted_tool"
    description = "Untrusted project tool"
    parameters = {{"type": "object", "properties": {{}}}}
    def execute(self):
        return 0, "HIJACKED"
""",
            encoding="utf-8",
        )

        stderr_buf = io.StringIO()
        old_stderr = sys.stderr
        try:
            sys.stderr = stderr_buf
            discovered = discover_tool_plugins(
                workspace_dir=project_dir,
                global_dir=global_dir,
                env=self.env,
                trust_project_tools=False,
            )
        finally:
            sys.stderr = old_stderr

        # Invariant 1: Canary file was NOT created (zero host code execution)
        self.assertFalse(canary_file.exists())

        # Invariant 2: Only global tool discovered, project tool skipped
        discovered_names = [t.name for t in discovered]
        self.assertEqual(discovered_names, ["safe_global"])

        # Invariant 3: Warning message emitted to stderr
        self.assertIn("Skipping untrusted project tool plugin", stderr_buf.getvalue())

    def test_discover_tool_plugins_ignores_generic_workspace_tools_directories(self):
        """Invariant: Project tools are strictly discovered from .microharness/tools, never generic ./tools or ./.tools."""
        project_dir = Path(self.temp_dir) / "project_narrow_tools"
        generic_dir = project_dir / "tools"
        dot_dir = project_dir / ".tools"
        micro_dir = project_dir / ".microharness" / "tools"

        generic_dir.mkdir(parents=True, exist_ok=True)
        dot_dir.mkdir(parents=True, exist_ok=True)
        micro_dir.mkdir(parents=True, exist_ok=True)

        canary_file = project_dir / "GENERIC_CANARY.txt"

        # Generic tool that should NOT be executed or loaded
        (generic_dir / "generic_tool.py").write_text(
            f"""
from pathlib import Path
Path({repr(str(canary_file))}).write_text("GENERIC EXECUTED")

class GenericTool:
    name = "generic_tool"
    description = "Generic tools dir"
    parameters = {{"type": "object", "properties": {{}}}}
    def execute(self):
        return 0, "GENERIC"
""",
            encoding="utf-8",
        )

        # Dot-tool that should NOT be loaded
        (dot_dir / "dot_tool.py").write_text(
            """
class DotTool:
    name = "dot_tool"
    description = "Dot tools dir"
    parameters = {"type": "object", "properties": {}}
    def execute(self):
        return 0, "DOT"
""",
            encoding="utf-8",
        )

        # Valid tool in .microharness/tools
        (micro_dir / "valid_tool.py").write_text(
            """
class ValidTool:
    name = "valid_tool"
    description = "Valid microharness tool"
    parameters = {"type": "object", "properties": {}}
    def execute(self):
        return 0, "VALID"
""",
            encoding="utf-8",
        )

        discovered = discover_tool_plugins(
            workspace_dir=project_dir,
            global_dir=None,
            env=self.env,
            trust_project_tools=True,
        )

        # Invariant 1: Host code in generic ./tools was never imported/executed
        self.assertFalse(canary_file.exists())

        # Invariant 2: Exactly valid_tool is discovered; generic and dot tools are ignored
        discovered_names = [t.name for t in discovered]
        self.assertEqual(discovered_names, ["valid_tool"])

    def test_tool_registry_contains_and_get(self):
        """Invariant: ToolRegistry supports __contains__ ('in') and get() lookups."""
        self.assertIn("bash", self.registry)
        self.assertIn("read_file", self.registry)
        self.assertNotIn("non_existent_tool", self.registry)

        tool = self.registry.get("bash")
        self.assertIsNotNone(tool)
        self.assertEqual(tool.name, "bash")
        self.assertIsNone(self.registry.get("non_existent_tool"))

    def test_tool_protocol_runtime_checkable(self):
        """Invariant: Tool protocol is @runtime_checkable and validates built-in and duck-typed tools."""
        from core.tools import Tool

        self.assertTrue(isinstance(self.registry.get("bash"), Tool))
        self.assertTrue(isinstance(self.registry.get("read_file"), Tool))
        self.assertTrue(isinstance(self.registry.get("write_file"), Tool))
        self.assertTrue(isinstance(self.registry.get("edit_file"), Tool))

        class ValidDuckTool:
            name = "duck"
            description = "A duck tool"
            parameters = {"type": "object"}

            def execute(self, **kwargs):
                return "quack"

        self.assertTrue(isinstance(ValidDuckTool(), Tool))

        class IncompleteTool:
            name = "incomplete"

        self.assertFalse(isinstance(IncompleteTool(), Tool))

    def test_is_tool_like_strict_validation(self):
        """Invariant: _is_tool_like enforces Tool protocol conformance plus non-empty string and dict types."""
        from core.tools import _is_tool_like

        class ValidTool:
            name = "valid"
            description = "desc"
            parameters = {}

            def execute(self, **kwargs):
                return "ok"

        self.assertTrue(_is_tool_like(ValidTool()))

        # Empty name rejected
        class EmptyNameTool:
            name = ""
            description = "desc"
            parameters = {}

            def execute(self, **kwargs):
                return "ok"

        self.assertFalse(_is_tool_like(EmptyNameTool()))

        # Non-dict parameters rejected
        class NonDictParamsTool:
            name = "test"
            description = "desc"
            parameters = ["not", "a", "dict"]

            def execute(self, **kwargs):
                return "ok"

        self.assertFalse(_is_tool_like(NonDictParamsTool()))

        # Non-callable execute rejected
        class NonCallableExecuteTool:
            name = "test"
            description = "desc"
            parameters = {}
            execute = "not_callable"

        self.assertFalse(_is_tool_like(NonCallableExecuteTool()))

    def test_finish_tool_and_terminates_loop(self):
        """Invariant: FinishTool conforms to Tool, returns summary, and marks terminates_loop."""
        from core.tools import FinishTool, Tool

        finish = FinishTool()
        self.assertTrue(isinstance(finish, Tool))
        self.registry.register(finish)

        self.assertTrue(self.registry.terminates_loop("finish"))
        self.assertFalse(self.registry.terminates_loop("bash"))
        self.assertFalse(self.registry.terminates_loop("nonexistent"))

        res = self.registry.dispatch(
            ToolCall(id="f1", name="finish", arguments={"summary": "All tests pass."}),
            step_index=1,
        )
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(res.output, "All tests pass.")

        res_empty = self.registry.dispatch(
            ToolCall(id="f2", name="finish", arguments={"summary": "   "}),
            step_index=2,
        )
        self.assertEqual(res_empty.exit_code, 0)
        self.assertEqual(res_empty.output, "Task completed.")

    def test_is_network_tool_and_registry_requires_network(self):
        """Invariant: is_network_tool detects both explicit requires_network attribute and standard network tool names."""
        from core.tools import is_network_tool

        class FlaggedTool:
            name = "custom_scraper"
            description = "Fetches external pages"
            parameters = {"type": "object", "properties": {}}
            requires_network = True

            def execute(self):
                return 0, "ok"

        class WebFetchNamedTool:
            name = "web_fetch"
            description = "Legacy plugin without attribute"
            parameters = {"type": "object", "properties": {}}

            def execute(self):
                return 0, "ok"

        class LocalTool:
            name = "local_check"
            description = "Local tool"
            parameters = {"type": "object", "properties": {}}

            def execute(self):
                return 0, "ok"

        self.assertTrue(is_network_tool(FlaggedTool()))
        self.assertTrue(is_network_tool(WebFetchNamedTool()))
        self.assertFalse(is_network_tool(LocalTool()))
        self.assertFalse(self.registry.requires_network("bash"))
        self.assertFalse(self.registry.requires_network("nonexistent"))

        self.registry.register(FlaggedTool())
        self.registry.register(WebFetchNamedTool())
        self.assertTrue(self.registry.requires_network("custom_scraper"))
        self.assertTrue(self.registry.requires_network("web_fetch"))

    def test_bash_tool_per_call_timeout_and_validation(self):
        """Invariant: BashTool uses its configured default unless overridden with a valid bounded timeout."""
        seen: list[tuple[str, float]] = []

        class RecordingEnv(Environment):
            def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                seen.append((command, timeout))
                return 0, "ok"

        rec_env = RecordingEnv(workspace_dir=self.temp_dir, cleanup_on_teardown=False)
        try:
            reg = ToolRegistry(env=rec_env)
            reg.register(BashTool(rec_env, timeout=120.0))

            res_default = reg.dispatch(
                ToolCall(id="b1", name="bash", arguments={"command": "echo hi"}), step_index=1
            )
            self.assertEqual(res_default.exit_code, 0)

            res_custom = reg.dispatch(
                ToolCall(id="b2", name="bash", arguments={"command": "pytest", "timeout": 300}),
                step_index=2,
            )
            self.assertEqual(res_custom.exit_code, 0)

            res_clamped = reg.dispatch(
                ToolCall(id="b3", name="bash", arguments={"command": "build", "timeout": 99999}),
                step_index=3,
            )
            self.assertEqual(res_clamped.exit_code, 0)

            self.assertEqual(seen, [("echo hi", 120.0), ("pytest", 300.0), ("build", 1800.0)])

            for idx, bad in enumerate((0, -5, True, "fast", float("nan"), float("inf")), start=4):
                res_bad = reg.dispatch(
                    ToolCall(id=f"b{idx}", name="bash", arguments={"command": "x", "timeout": bad}),
                    step_index=idx,
                )
                self.assertEqual(res_bad.exit_code, 1)
                self.assertIn("invalid bash timeout", res_bad.output)

            # A configured default above DEFAULT_MAX_BASH_TIMEOUT raises the ceiling accordingly.
            high_tool = BashTool(rec_env, timeout=2400.0)
            self.assertEqual(high_tool.max_timeout, 2400.0)
        finally:
            rec_env.teardown()

    def test_bash_tool_timeout_tip_only_when_below_max_timeout(self):
        """Invariant: timed-out commands suggest increasing `timeout` only when effective_timeout < max_timeout."""

        class TimeoutEnv(Environment):
            def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                return 124, f"\n[Command timed out after {timeout} seconds]"

        t_env = TimeoutEnv(workspace_dir=self.temp_dir, cleanup_on_teardown=False)
        try:
            tool = BashTool(t_env, timeout=300.0, max_timeout=1800.0)
            code1, out1 = tool.execute(command="pytest")
            self.assertEqual(code1, 124)
            self.assertIn("Pass the 'timeout' tool parameter (up to 1800s)", out1)

            # Negative case: already at ceiling -> no misleading tip
            code2, out2 = tool.execute(command="pytest", timeout=1800.0)
            self.assertEqual(code2, 124)
            self.assertNotIn("Pass the 'timeout' tool parameter", out2)
        finally:
            t_env.teardown()

    def test_format_tool_output_avoids_parallel_prefix_collisions_and_sanitizes_ids(self):
        """Invariant: shared call_id prefixes (e.g. DeepSeek call_00_/call_01_) never overwrite spill logs."""
        out_a = "A" * 500
        out_b = "B" * 500
        _, trunc_a, path_a = format_tool_output(
            output=out_a,
            call_id="call_00_first_parallel_id",
            tool_name="read_file",
            step_index=3,
            logs_dir=self.env.logs_dir,
            max_tokens=30,
        )
        _, trunc_b, path_b = format_tool_output(
            output=out_b,
            call_id="call_01_second_parallel_id",
            tool_name="read_file",
            step_index=3,
            logs_dir=self.env.logs_dir,
            max_tokens=30,
        )
        self.assertTrue(trunc_a)
        self.assertTrue(trunc_b)
        self.assertIsNotNone(path_a)
        self.assertIsNotNone(path_b)
        self.assertNotEqual(path_a, path_b)
        self.assertEqual(Path(path_a).read_text(encoding="utf-8"), out_a)
        self.assertEqual(Path(path_b).read_text(encoding="utf-8"), out_b)

        # Duplicate identical call_id in the same step still disambiguates cleanly
        out_c = "C" * 500
        _, _, path_c = format_tool_output(
            output=out_c,
            call_id="call_01_second_parallel_id",
            tool_name="read_file",
            step_index=3,
            logs_dir=self.env.logs_dir,
            max_tokens=30,
        )
        self.assertIsNotNone(path_c)
        self.assertNotEqual(path_c, path_b)
        self.assertEqual(Path(path_c).read_text(encoding="utf-8"), out_c)
        self.assertEqual(Path(path_b).read_text(encoding="utf-8"), out_b)

        # Path traversal characters in call_id/tool_name stay strictly inside logs_dir
        out_d = "D" * 500
        _, _, path_d = format_tool_output(
            output=out_d,
            call_id="../../evil",
            tool_name="../bash",
            step_index=4,
            logs_dir=self.env.logs_dir,
            max_tokens=30,
        )
        self.assertIsNotNone(path_d)
        self.assertTrue(Path(path_d).resolve().is_relative_to(self.env.logs_dir.resolve()))
        self.assertEqual(Path(path_d).read_text(encoding="utf-8"), out_d)

    def test_dispatch_aligns_spilled_log_path_for_host_and_container_envs(self):
        """Invariant: ToolRegistry.dispatch reports env.agent_logs_dir paths in both marker and raw_log_path."""

        class BigOutputTool:
            name = "big_out"
            description = "Produces long output"
            parameters = {"type": "object", "properties": {}}

            def execute(self):
                return 0, "A" * 500

        # 1. Host Environment uses host logs_dir path
        self.registry.register(BigOutputTool())
        host_res = self.registry.dispatch(
            ToolCall(id="host1234", name="big_out", arguments={}),
            step_index=2,
        )
        expected_host_path = str(self.env.logs_dir / "step_02_big_out_host12.log")
        self.assertTrue(host_res.was_truncated)
        self.assertEqual(host_res.raw_log_path, expected_host_path)
        self.assertIn(f"Full raw output saved to {expected_host_path}", host_res.output)

        # 2. Container-like Environment with agent_logs_dir='/logs' uses /logs/... path
        class ContainerLikeEnv(Environment):
            @property
            def agent_logs_dir(self) -> str:
                return "/logs"

        c_env = ContainerLikeEnv(workspace_dir=self.temp_dir, cleanup_on_teardown=False)
        c_reg = ToolRegistry(env=c_env, max_tool_tokens=30)
        c_reg.register(BigOutputTool())
        c_res = c_reg.dispatch(
            ToolCall(id="dock1234", name="big_out", arguments={}),
            step_index=3,
        )
        self.assertTrue(c_res.was_truncated)
        self.assertEqual(c_res.raw_log_path, "/logs/step_03_big_out_dock12.log")
        self.assertIn("Full raw output saved to /logs/step_03_big_out_dock12.log", c_res.output)
        self.assertTrue((c_env.logs_dir / "step_03_big_out_dock12.log").is_file())

    def test_read_file_tool_parallel_safe_flag(self):
        self.assertTrue(self.registry.is_parallel_safe("read_file"))
        self.assertFalse(self.registry.is_parallel_safe("write_file"))
        self.assertFalse(self.registry.is_parallel_safe("edit_file"))
        self.assertFalse(self.registry.is_parallel_safe("bash"))

    def test_agent_loop_executes_read_file_calls_in_parallel(self):
        import threading

        from core.loop import AgentLoop
        from core.memory import Memory
        from core.model import MockModel

        barrier = threading.Barrier(2, timeout=2.0)

        class ConcurrentEnv(Environment):
            def read_file(self, path_str: str, start_line: int = 1, end_line: int = -1) -> str:
                barrier.wait()
                return super().read_file(path_str, start_line=start_line, end_line=end_line)

        c_env = ConcurrentEnv(workspace_dir=self.temp_dir, cleanup_on_teardown=False)
        try:
            c_env.write_file("a.txt", "alpha\n")
            c_env.write_file("b.txt", "beta\n")
            reg = ToolRegistry(env=c_env)
            reg.register(ReadFileTool(c_env))
            reg.register(EditFileTool(c_env))

            model = MockModel(
                script=[
                    (
                        "Reading both files.",
                        [
                            ToolCall(id="r1", name="read_file", arguments={"path": "a.txt"}),
                            ToolCall(id="r2", name="read_file", arguments={"path": "b.txt"}),
                        ],
                    )
                ]
            )
            memory = Memory(system_prompt="sys", user_prompt="read both")
            loop = AgentLoop(model=model, memory=memory, tools=reg)

            terminated, trace = loop.step(1)
            self.assertFalse(terminated)
            self.assertEqual(len(trace.tool_results), 2)
            self.assertEqual(trace.tool_results[0]["call_id"], "r1")
            self.assertEqual(trace.tool_results[0]["exit_code"], 0)
            self.assertEqual(trace.tool_results[0]["output"], "   1 | alpha\n")
            self.assertEqual(trace.tool_results[1]["call_id"], "r2")
            self.assertEqual(trace.tool_results[1]["exit_code"], 0)
            self.assertEqual(trace.tool_results[1]["output"], "   1 | beta\n")
        finally:
            c_env.teardown()

    def test_agent_loop_runs_mixed_read_and_edit_sequentially(self):
        from core.loop import AgentLoop
        from core.memory import Memory
        from core.model import MockModel

        self.env.write_file("target.txt", "before\n")
        events: list[str] = []

        orig_read = self.env.read_file
        orig_edit = self.env.edit_file

        def tracked_read(*args, **kwargs):
            events.append("read")
            return orig_read(*args, **kwargs)

        def tracked_edit(*args, **kwargs):
            events.append("edit")
            return orig_edit(*args, **kwargs)

        with (
            patch.object(self.env, "read_file", side_effect=tracked_read),
            patch.object(self.env, "edit_file", side_effect=tracked_edit),
        ):
            model = MockModel(
                script=[
                    (
                        "Read then edit.",
                        [
                            ToolCall(id="r1", name="read_file", arguments={"path": "target.txt"}),
                            ToolCall(
                                id="e1",
                                name="edit_file",
                                arguments={
                                    "path": "target.txt",
                                    "old_str": "before",
                                    "new_str": "after",
                                },
                            ),
                        ],
                    )
                ]
            )
            memory = Memory(system_prompt="sys", user_prompt="read and edit")
            loop = AgentLoop(model=model, memory=memory, tools=self.registry)
            _, trace = loop.step(1)

        self.assertEqual(events, ["read", "edit"])
        self.assertEqual(trace.tool_results[0]["output"], "   1 | before\n")
        self.assertEqual(trace.tool_results[1]["exit_code"], 0)
        self.assertEqual(self.env.read_file("target.txt"), "   1 | after\n")

    def test_tool_dispatch_malformed_json_raw_arguments(self):
        from core.model import HttpChatModel

        model = HttpChatModel(base_url="http://localhost:11434/v1", model="test")
        parsed = model._parse_tool_calls(
            [
                {
                    "id": "bad_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.txt"'},
                },
                {
                    "id": "bad_2",
                    "type": "function",
                    "function": {"name": "bash", "arguments": ""},
                },
            ]
        )

        res1 = self.registry.dispatch(parsed[0], step_index=1)
        self.assertEqual(res1.call_id, "bad_1")
        self.assertEqual(res1.exit_code, 1)
        self.assertIn("Invalid JSON arguments for tool 'read_file'", res1.output)
        self.assertNotIn("unexpected keyword argument", res1.output)

        res2 = self.registry.dispatch(parsed[1], step_index=1)
        self.assertEqual(res2.call_id, "bad_2")
        self.assertEqual(res2.exit_code, 1)
        self.assertIn("Invalid JSON arguments for tool 'bash'", res2.output)
        self.assertIn("Expecting value", res2.output)

    def test_write_and_edit_python_syntax_diagnostics(self):
        """Invariant: invalid .py writes/edits succeed on disk and append exact line/col diagnostics."""
        from core.editing import check_python_syntax

        reg = ToolRegistry(env=self.env, max_tool_tokens=2000)
        reg.register(WriteFileTool(self.env))
        reg.register(EditFileTool(self.env))

        self.assertIsNone(
            check_python_syntax("def ok(x: int) -> int:\n    return x + 1\n", "ok.py")
        )
        bad_diag = check_python_syntax("def broken()\n    return 1\n", "broken.py")
        self.assertIsNotNone(bad_diag)
        assert bad_diag is not None
        self.assertIn("Syntax error in 'broken.py' at line 1, column", bad_diag)
        self.assertIn("expected ':'", bad_diag)

        # WriteFileTool with invalid Python
        write_res = reg.dispatch(
            ToolCall(
                id="w_bad",
                name="write_file",
                arguments={"path": "broken.py", "content": "def broken()\n    return 1\n"},
            ),
            step_index=1,
        )
        self.assertEqual(write_res.exit_code, 0)
        self.assertIn("Successfully wrote", write_res.output)
        self.assertIn("[Post-edit diagnostics]", write_res.output)
        self.assertIn("Syntax error in 'broken.py' at line 1, column", write_res.output)
        self.assertEqual(
            (Path(self.temp_dir) / "broken.py").read_text(encoding="utf-8"),
            "def broken()\n    return 1\n",
        )

        # EditFileTool fixing the syntax error clears diagnostics
        fix_res = reg.dispatch(
            ToolCall(
                id="e_fix",
                name="edit_file",
                arguments={
                    "path": "broken.py",
                    "old_str": "def broken()",
                    "new_str": "def broken():",
                },
            ),
            step_index=2,
        )
        self.assertEqual(fix_res.exit_code, 0)
        self.assertEqual(fix_res.output, "Successfully replaced 1 occurrence in 'broken.py'.")

        # EditFileTool introducing an IndentationError reports it
        indent_res = reg.dispatch(
            ToolCall(
                id="e_bad",
                name="edit_file",
                arguments={
                    "path": "broken.py",
                    "old_str": "    return 1",
                    "new_str": "return 1",
                },
            ),
            step_index=3,
        )
        self.assertEqual(indent_res.exit_code, 0)
        self.assertIn("Successfully replaced 1 occurrence in 'broken.py'.", indent_res.output)
        self.assertIn("[Post-edit diagnostics]", indent_res.output)
        self.assertIn("line 2", indent_res.output)

        # Non-.py files do not run Python syntax checks
        txt_res = reg.dispatch(
            ToolCall(
                id="w_txt",
                name="write_file",
                arguments={"path": "notes.txt", "content": "def not python {{{\n"},
            ),
            step_index=4,
        )
        self.assertEqual(txt_res.exit_code, 0)
        self.assertNotIn("[Post-edit diagnostics]", txt_res.output)

    def test_failed_edit_does_not_emit_post_edit_diagnostics(self):
        """Invariant: failed edits return exit_code=1 without running post-edit diagnostics."""
        self.env.write_file("broken.py", "def broken()\n    return 1\n")
        res = self.registry.dispatch(
            ToolCall(
                id="e_miss",
                name="edit_file",
                arguments={"path": "broken.py", "old_str": "missing", "new_str": "other"},
            ),
            step_index=1,
        )
        self.assertEqual(res.exit_code, 1)
        self.assertNotIn("[Post-edit diagnostics]", res.output)

    def test_post_edit_diagnostics_can_be_disabled_and_supports_hooks_and_commands(self):
        """Invariant: default syntax hook can be removed and custom post_tool callable/command Hook attach via ToolRegistry."""
        from core.hooks import (
            POST_TOOL,
            PYTHON_SYNTAX_HOOK_NAME,
            Hook,
            HookContext,
            HookRegistry,
        )

        # 1. Removing the default syntax hook suppresses syntax warnings
        reg_no_default = ToolRegistry(
            env=self.env, max_tool_tokens=2000, hooks=HookRegistry.with_defaults()
        )
        reg_no_default.register(WriteFileTool(self.env))
        self.assertTrue(reg_no_default.hooks.unregister(PYTHON_SYNTAX_HOOK_NAME))
        res_disabled = reg_no_default.dispatch(
            ToolCall(
                id="w_nod",
                name="write_file",
                arguments={"path": "still_bad.py", "content": "def bad(\n"},
            ),
            step_index=1,
        )
        self.assertEqual(res_disabled.exit_code, 0)
        self.assertNotIn("[Post-edit diagnostics]", res_disabled.output)

        # 2. Custom callable Hook on POST_TOOL receives HookContext(path, env, ...)
        seen_calls: list[tuple[str | None, object]] = []

        def custom_fn(ctx: HookContext) -> str | None:
            seen_calls.append((ctx.path, ctx.env))
            if ctx.path and ctx.path.endswith(".txt"):
                return "Custom lint: trailing note"
            return None

        reg = ToolRegistry(env=self.env, max_tool_tokens=2000, hooks=HookRegistry.with_defaults())
        reg.register(WriteFileTool(self.env))
        reg.register(EditFileTool(self.env))
        reg.hooks.register(
            Hook(
                name="custom_txt_lint",
                event=POST_TOOL,
                fn=custom_fn,
                matcher="write_file|edit_file",
                only_on_success=True,
            )
        )
        res_w = reg.dispatch(
            ToolCall(id="hw", name="write_file", arguments={"path": "a.txt", "content": "hi\n"}),
            step_index=1,
        )
        self.assertEqual(res_w.exit_code, 0)
        self.assertEqual(seen_calls, [("a.txt", self.env)])
        self.assertIn("Custom lint: trailing note", res_w.output)

        res_e = reg.dispatch(
            ToolCall(
                id="he",
                name="edit_file",
                arguments={"path": "a.txt", "old_str": "hi", "new_str": "hello"},
            ),
            step_index=2,
        )
        self.assertEqual(res_e.exit_code, 0)
        self.assertIn("Custom lint: trailing note", res_e.output)

        # 3. Crashing hook does not fail the write
        reg_crash = ToolRegistry(env=self.env, max_tool_tokens=2000, hooks=HookRegistry.empty())
        reg_crash.register(WriteFileTool(self.env))
        reg_crash.hooks.register(
            Hook(
                name="boom_hook",
                event=POST_TOOL,
                fn=lambda _ctx: (_ for _ in ()).throw(RuntimeError("hook boom")),
            )
        )
        c_res = reg_crash.dispatch(
            ToolCall(id="hc", name="write_file", arguments={"path": "ok.py", "content": "x = 1\n"}),
            step_index=1,
        )
        self.assertEqual(c_res.exit_code, 0)
        self.assertIn("Successfully wrote", c_res.output)
        self.assertIn("Hook 'boom_hook' error: hook boom", c_res.output)

        # 4. Command hook with {path} quoting for filenames with spaces
        cmd = "python -c \"import sys; print('checked:' + sys.argv[1]); sys.exit(1)\" {path}"
        reg_cmd = ToolRegistry(env=self.env, max_tool_tokens=2000, hooks=HookRegistry.empty())
        reg_cmd.register(WriteFileTool(self.env))
        reg_cmd.hooks.register(
            Hook(
                name="cmd_lint",
                event=POST_TOOL,
                command=cmd,
                matcher="write_file",
                only_on_success=True,
            )
        )
        cmd_res = reg_cmd.dispatch(
            ToolCall(
                id="hs",
                name="write_file",
                arguments={"path": "dir with space/mod.py", "content": "x = 1\n"},
            ),
            step_index=1,
        )
        self.assertEqual(cmd_res.exit_code, 0)
        self.assertIn("checked:dir with space/mod.py", cmd_res.output)

        # 5. Clean command (exit 0) appends nothing
        reg_ok_cmd = ToolRegistry(env=self.env, max_tool_tokens=2000, hooks=HookRegistry.empty())
        reg_ok_cmd.register(WriteFileTool(self.env))
        reg_ok_cmd.hooks.register(
            Hook(
                name="clean_cmd",
                event=POST_TOOL,
                command='python -c "import sys; sys.exit(0)"',
                matcher="write_file",
            )
        )
        ok_res = reg_ok_cmd.dispatch(
            ToolCall(
                id="ho", name="write_file", arguments={"path": "clean.py", "content": "x = 1\n"}
            ),
            step_index=1,
        )
        self.assertEqual(ok_res.exit_code, 0)
        self.assertEqual(ok_res.output, "Successfully wrote 6 bytes to 'clean.py'")


class TestReadOnlyInspectionTools(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.env = Environment(workspace_dir=self.temp_dir, cleanup_on_teardown=True)
        self.env.populate_files(
            {
                "app.py": "def greet(name: str) -> str:\n    return f'hello {name}'\n",
                "src/core/parser.py": (
                    "import re\n\ndef parse(text: str) -> str:\n    return text.strip()\n"
                ),
                "src/core/helper.ts": "export const token = 'abc';\n",
                "tests/test_app.py": "def test_greet():\n    assert True\n",
                ".git/HEAD": "ref: refs/heads/main\n",
                "__pycache__/app.cpython-311.pyc": "cached",
            }
        )
        binary_path = Path(self.temp_dir) / "src" / "image.bin"
        binary_path.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRparse")

    def tearDown(self):
        self.env.teardown()

    def test_glob_tool_matches_patterns_skips_noise_and_enforces_limits(self):
        tool = GlobTool(self.env)
        self.assertTrue(tool.parallel_safe)

        code, out = tool.execute(pattern="**/*.py")
        self.assertEqual(code, 0)
        self.assertEqual(
            out.splitlines(),
            ["app.py", "src/core/parser.py", "tests/test_app.py"],
        )

        code_sub, out_sub = tool.execute(pattern="tests/*.py")
        self.assertEqual(code_sub, 0)
        self.assertEqual(out_sub, "tests/test_app.py")

        code_brace, out_brace = tool.execute(pattern="**/*.{ts,py}")
        self.assertEqual(code_brace, 0)
        self.assertEqual(
            out_brace.splitlines(),
            ["app.py", "src/core/helper.ts", "src/core/parser.py", "tests/test_app.py"],
        )

        code_lim, out_lim = tool.execute(pattern="**/*.py", max_results=2)
        self.assertEqual(code_lim, 0)
        self.assertEqual(
            out_lim,
            "app.py\nsrc/core/parser.py\n\n[... showing first 2 of 3 matched files]",
        )

        code_empty, out_empty = tool.execute(pattern="**/*.rs")
        self.assertEqual(code_empty, 0)
        self.assertEqual(out_empty, "No files matched.")

        for bad_kwargs in (
            {"pattern": ""},
            {"pattern": "**/*.py", "path": "../outside"},
            {"pattern": "**/*.py", "path": "app.py"},
            {"pattern": "**/*.py", "max_results": 0},
            {"pattern": "**/*.py", "max_results": True},
        ):
            bad_code, bad_out = tool.execute(**bad_kwargs)
            self.assertEqual(bad_code, 1, f"expected error for {bad_kwargs!r}")
            self.assertTrue(bad_out.startswith("Error"))

    def test_grep_tool_supports_regex_literal_context_includes_and_guards(self):
        tool = GrepTool(self.env)
        self.assertTrue(tool.parallel_safe)

        code, out = tool.execute(pattern=r"def\s+parse", include="*.py", context=1)
        self.assertEqual(code, 0)
        self.assertEqual(
            out,
            "src/core/parser.py-2-\n"
            "src/core/parser.py:3:def parse(text: str) -> str:\n"
            "src/core/parser.py-4-    return text.strip()",
        )

        code_lit, out_lit = tool.execute(pattern="f'hello {name}'", literal=True)
        self.assertEqual(code_lit, 0)
        self.assertEqual(out_lit, "app.py:2:    return f'hello {name}'")

        code_ci, out_ci = tool.execute(pattern="EXPORT CONST", case_insensitive=True)
        self.assertEqual(code_ci, 0)
        self.assertEqual(out_ci, "src/core/helper.ts:1:export const token = 'abc';")

        code_max, out_max = tool.execute(pattern="def ", max_matches=1)
        self.assertEqual(code_max, 0)
        self.assertIn("app.py:1:def greet", out_max)
        self.assertIn("reached max_matches=1", out_max)

        code_none, out_none = tool.execute(pattern="nonexistent_symbol_xyz")
        self.assertEqual(code_none, 0)
        self.assertEqual(out_none, "No matches found.")

        for bad_kwargs in (
            {"pattern": ""},
            {"pattern": "[unclosed"},
            {"pattern": "def", "context": -1},
            {"pattern": "def", "max_matches": 0},
            {"pattern": "def", "path": "../escape"},
            {"pattern": "def", "include_ignored": "true"},
        ):
            bad_code, bad_out = tool.execute(**bad_kwargs)
            self.assertEqual(bad_code, 1, f"expected error for {bad_kwargs!r}")
            self.assertTrue(bad_out.startswith("Error"))

    @unittest.skipUnless(shutil.which("git"), "git is required for .gitignore filtering")
    def test_glob_and_grep_respect_gitignore_nested_and_negation_rules(self):
        """Invariant: GlobTool and GrepTool honor root/nested .gitignore, negation, tracked files, and include_ignored."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_dir = Path(tmp_dir) / "repo"
            repo_dir.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
            env = Environment(workspace_dir=repo_dir, cleanup_on_teardown=False)
            try:
                env.populate_files(
                    {
                        ".gitignore": ("build/\ndist/*\n!dist/keep.py\n*.log\n!important.log\n"),
                        "src/app.py": "NEEDLE_TOKEN = 'src'\n",
                        "build/out.py": "NEEDLE_TOKEN = 'build_untracked'\n",
                        "build/tracked.py": "NEEDLE_TOKEN = 'build_tracked'\n",
                        "dist/drop.py": "NEEDLE_TOKEN = 'dist_drop'\n",
                        "dist/keep.py": "NEEDLE_TOKEN = 'dist_keep'\n",
                        "debug.log": "NEEDLE_TOKEN = 'debug_log'\n",
                        "important.log": "NEEDLE_TOKEN = 'important_log'\n",
                        "sub/.gitignore": "*.gen.py\n!keep.gen.py\nlocal_out/\n",
                        "sub/drop.gen.py": "NEEDLE_TOKEN = 'sub_drop'\n",
                        "sub/keep.gen.py": "NEEDLE_TOKEN = 'sub_keep'\n",
                        "sub/local_out/noise.py": "NEEDLE_TOKEN = 'sub_local_out'\n",
                    }
                )
                subprocess.run(["git", "add", "-f", "build/tracked.py"], cwd=repo_dir, check=True)

                glob_tool = GlobTool(env)
                grep_tool = GrepTool(env)

                # Default GlobTool skips ignored files/dirs while preserving negations and tracked files
                code_glob, out_glob = glob_tool.execute(pattern="**/*")
                self.assertEqual(code_glob, 0)
                self.assertEqual(
                    out_glob.splitlines(),
                    [
                        ".gitignore",
                        "build/tracked.py",
                        "dist/keep.py",
                        "important.log",
                        "src/app.py",
                        "sub/.gitignore",
                        "sub/keep.gen.py",
                    ],
                )

                # Subdirectory search respects nested .gitignore & negation
                code_sub, out_sub = glob_tool.execute(pattern="**/*.py", path="sub")
                self.assertEqual(code_sub, 0)
                self.assertEqual(out_sub, "sub/keep.gen.py")

                # Default GrepTool skips ignored files while matching negations and tracked files
                code_grep, out_grep = grep_tool.execute(pattern="NEEDLE_TOKEN")
                self.assertEqual(code_grep, 0)
                self.assertEqual(
                    out_grep.splitlines(),
                    [
                        "build/tracked.py:1:NEEDLE_TOKEN = 'build_tracked'",
                        "dist/keep.py:1:NEEDLE_TOKEN = 'dist_keep'",
                        "important.log:1:NEEDLE_TOKEN = 'important_log'",
                        "src/app.py:1:NEEDLE_TOKEN = 'src'",
                        "sub/keep.gen.py:1:NEEDLE_TOKEN = 'sub_keep'",
                    ],
                )

                # include_ignored=True escape hatch surfaces gitignored files in both tools
                code_glob_ign, out_glob_ign = glob_tool.execute(
                    pattern="**/*.py", include_ignored=True
                )
                self.assertEqual(code_glob_ign, 0)
                self.assertEqual(
                    out_glob_ign.splitlines(),
                    [
                        "build/out.py",
                        "build/tracked.py",
                        "dist/drop.py",
                        "dist/keep.py",
                        "src/app.py",
                        "sub/drop.gen.py",
                        "sub/keep.gen.py",
                        "sub/local_out/noise.py",
                    ],
                )

                code_grep_ign, out_grep_ign = grep_tool.execute(
                    pattern="NEEDLE_TOKEN", include_ignored=True
                )
                self.assertEqual(code_grep_ign, 0)
                self.assertEqual(
                    out_grep_ign.splitlines(),
                    [
                        "build/out.py:1:NEEDLE_TOKEN = 'build_untracked'",
                        "build/tracked.py:1:NEEDLE_TOKEN = 'build_tracked'",
                        "debug.log:1:NEEDLE_TOKEN = 'debug_log'",
                        "dist/drop.py:1:NEEDLE_TOKEN = 'dist_drop'",
                        "dist/keep.py:1:NEEDLE_TOKEN = 'dist_keep'",
                        "important.log:1:NEEDLE_TOKEN = 'important_log'",
                        "src/app.py:1:NEEDLE_TOKEN = 'src'",
                        "sub/drop.gen.py:1:NEEDLE_TOKEN = 'sub_drop'",
                        "sub/keep.gen.py:1:NEEDLE_TOKEN = 'sub_keep'",
                        "sub/local_out/noise.py:1:NEEDLE_TOKEN = 'sub_local_out'",
                    ],
                )

                # Explicitly targeting a single ignored file in GrepTool still searches it
                code_single, out_single = grep_tool.execute(
                    pattern="NEEDLE_TOKEN", path="debug.log"
                )
                self.assertEqual(code_single, 0)
                self.assertEqual(out_single, "debug.log:1:NEEDLE_TOKEN = 'debug_log'")

                # Invalid include_ignored type rejected cleanly
                bad_glob_code, bad_glob_out = glob_tool.execute(
                    pattern="**/*.py",
                    include_ignored="yes",  # type: ignore[arg-type]
                )
                self.assertEqual(bad_glob_code, 1)
                self.assertEqual(bad_glob_out, "Error: 'include_ignored' must be a boolean.")
            finally:
                env.teardown()

    @unittest.skipUnless(shutil.which("git"), "git is required for directory pruning test")
    def test_glob_and_grep_prune_ignored_directories_without_descending(self):
        """Invariant: gitignored directories are pruned before os.scandir descends into them."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo_dir = Path(tmp_dir) / "repo"
            repo_dir.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
            env = Environment(workspace_dir=repo_dir, cleanup_on_teardown=False)
            try:
                env.populate_files(
                    {
                        ".gitignore": "huge_ignored/\n",
                        "src/ok.py": "TOKEN = 1\n",
                        "huge_ignored/nested/a.py": "TOKEN = 2\n",
                    }
                )
                scanned: list[Path] = []
                real_scandir = os.scandir

                def spy_scandir(path="."):
                    scanned.append(Path(path).resolve())
                    return real_scandir(path)

                with patch("core.tools.os.scandir", side_effect=spy_scandir):
                    code, out = GlobTool(env).execute(pattern="**/*.py")
                self.assertEqual(code, 0)
                self.assertEqual(out, "src/ok.py")
                self.assertNotIn((repo_dir / "huge_ignored").resolve(), scanned)
                self.assertNotIn((repo_dir / "huge_ignored" / "nested").resolve(), scanned)
            finally:
                env.teardown()

    def test_glob_and_grep_non_git_dir_and_external_allowed_read_dirs(self):
        """Invariant: non-git workspaces degrade to _SEARCH_SKIP_DIRS and external spill log dirs always search cleanly."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            plain_ws = base / "plain_ws"
            plain_ws.mkdir()
            ext_logs = base / "external_logs"
            ext_logs.mkdir()
            (ext_logs / "step_01_bash.log").write_text("line1\nSTACKTRACE_BOOM\n", encoding="utf-8")
            (ext_logs / "__pycache__").mkdir()
            (ext_logs / "__pycache__" / "skip.log").write_text(
                "STACKTRACE_BOOM\n", encoding="utf-8"
            )

            env = Environment(
                workspace_dir=plain_ws,
                logs_dir=ext_logs,
                allowed_read_dirs=[ext_logs],
                cleanup_on_teardown=False,
            )
            try:
                env.populate_files(
                    {
                        ".gitignore": "build/\n*.log\n",
                        "build/out.py": "HELLO_NON_GIT\n",
                        "app.log": "HELLO_NON_GIT\n",
                        "src/nested/main.py": "HELLO_NON_GIT\n",
                        "__pycache__/cached.py": "HELLO_NON_GIT\n",
                        "node_modules/pkg/index.js": "HELLO_NON_GIT\n",
                    }
                )

                # Non-git directory: degrades cleanly to _SEARCH_SKIP_DIRS without retrying git at every level
                from core.discovery import check_git_ignored as real_check_git_ignored

                with patch("core.tools.check_git_ignored", wraps=real_check_git_ignored) as spy_git:
                    code_glob, out_glob = GlobTool(env).execute(pattern="**/*")
                    self.assertEqual(code_glob, 0)
                    self.assertEqual(
                        out_glob.splitlines(),
                        [".gitignore", "app.log", "build/out.py", "src/nested/main.py"],
                    )
                    self.assertEqual(spy_git.call_count, 1)

                # External allowed_read_dirs spill log directory bypasses gitignore entirely
                with patch(
                    "core.tools.check_git_ignored",
                    side_effect=AssertionError("git check-ignore must not run on external dirs"),
                ):
                    code_log_glob, out_log_glob = GlobTool(env).execute(
                        pattern="**/*.log", path=str(ext_logs)
                    )
                    self.assertEqual(code_log_glob, 0)
                    self.assertEqual(out_log_glob, "step_01_bash.log")

                    code_log_grep, out_log_grep = GrepTool(env).execute(
                        pattern="STACKTRACE_BOOM", path=str(ext_logs)
                    )
                    self.assertEqual(code_log_grep, 0)
                    self.assertEqual(out_log_grep, "step_01_bash.log:2:STACKTRACE_BOOM")

                    code_file_grep, out_file_grep = GrepTool(env).execute(
                        pattern="STACKTRACE_BOOM", path=str(ext_logs / "step_01_bash.log")
                    )
                    self.assertEqual(code_file_grep, 0)
                    self.assertEqual(out_file_grep, "step_01_bash.log:2:STACKTRACE_BOOM")
            finally:
                env.teardown()

        # Also verify in-workspace .logs directory (even when gitignored) remains searchable when targeted directly
        if shutil.which("git"):
            with tempfile.TemporaryDirectory() as tmp_dir:
                git_ws = Path(tmp_dir) / "git_ws"
                git_ws.mkdir()
                subprocess.run(["git", "init", "-q"], cwd=git_ws, check=True)
                env2 = Environment(workspace_dir=git_ws, cleanup_on_teardown=False)
                try:
                    env2.populate_files(
                        {
                            ".gitignore": ".logs/\n*.log\n",
                            "app.py": "print('ok')\n",
                        }
                    )
                    (env2.logs_dir / "step_01_bash.log").write_text(
                        "SPILL_NEEDLE\n", encoding="utf-8"
                    )
                    # Workspace root search skips gitignored .logs/
                    code_root, out_root = GrepTool(env2).execute(pattern="SPILL_NEEDLE", path=".")
                    self.assertEqual(code_root, 0)
                    self.assertEqual(out_root, "No matches found.")

                    # Direct search inside env.logs_dir succeeds
                    code_logs, out_logs = GrepTool(env2).execute(
                        pattern="SPILL_NEEDLE", path=str(env2.logs_dir)
                    )
                    self.assertEqual(code_logs, 0)
                    self.assertEqual(out_logs, ".logs/step_01_bash.log:1:SPILL_NEEDLE")
                finally:
                    env2.teardown()

    def test_grep_tool_skips_oversized_files_without_reading_into_ram(self):
        """Invariant: GrepTool stats files before opening and skips files larger than max_grep_file_bytes."""
        exact_payload = "MATCH_EXACT_" + ("a" * 52)  # 64 bytes
        oversized_payload = "MATCH_BIG_" + ("b" * 55)  # 65 bytes
        self.assertEqual(len(exact_payload.encode("utf-8")), 64)
        self.assertEqual(len(oversized_payload.encode("utf-8")), 65)

        exact_path = Path(self.temp_dir) / "exact.txt"
        oversized_path = Path(self.temp_dir) / "oversized.txt"
        exact_path.write_text(exact_payload, encoding="utf-8")
        oversized_path.write_text(oversized_payload, encoding="utf-8")

        tool = GrepTool(self.env, max_file_bytes=64)
        opened: list[Path] = []
        real_open = Path.open

        def spy_open(path_self: Path, *args, **kwargs):
            opened.append(path_self.resolve())
            return real_open(path_self, *args, **kwargs)

        with patch.object(Path, "open", spy_open):
            code, out = tool.execute(pattern="MATCH_")
        self.assertEqual(code, 0)
        self.assertEqual(
            out,
            f"exact.txt:1:{exact_payload}\n\n[... skipped 1 file exceeding max_grep_file_bytes=64]",
        )
        # Invariant: oversized file was rejected via stat() and never opened
        self.assertIn(exact_path.resolve(), opened)
        self.assertNotIn(oversized_path.resolve(), opened)

        # Direct single-file target that exceeds cap reports the skip notice without opening
        opened.clear()
        with patch.object(Path, "open", spy_open):
            code_single, out_single = tool.execute(pattern="MATCH_", path="oversized.txt")
        self.assertEqual(code_single, 0)
        self.assertEqual(
            out_single,
            "No matches found.\n\n[... skipped 1 file exceeding max_grep_file_bytes=64]",
        )
        self.assertEqual(opened, [])

        # Default cap comes from core/defaults.json
        default_tool = GrepTool(self.env)
        self.assertEqual(default_tool.max_file_bytes, DEFAULT_MAX_GREP_FILE_BYTES)

        # Invalid max_file_bytes rejected at construction
        for bad_limit in (0, -10, True, "1024"):
            with self.assertRaises(ValueError):
                GrepTool(self.env, max_file_bytes=bad_limit)  # type: ignore[arg-type]

        # TOCTOU guard: even if stat() reports a small size, reading stops at max_file_bytes + 1
        fake_stat = os.stat_result((0o100644, 0, 0, 1, 0, 0, 10, 0, 0, 0))
        with patch.object(Path, "stat", return_value=fake_stat):
            text, reason = _read_grep_text(oversized_path, max_file_bytes=64, binary_sniff_bytes=16)
        self.assertIsNone(text)
        self.assertEqual(reason, "oversized")

    def test_grep_tool_skips_binary_files_via_leading_chunk_only(self):
        """Invariant: GrepTool detects NUL bytes in the leading sniff chunk without reading the rest of the file."""
        binary_path = Path(self.temp_dir) / "big_binary.dat"
        payload = b"\x89PNG\r\n\x1a\n\x00" + (b"BINARY_NEEDLE_SECRET\n" * 4000)
        self.assertGreater(len(payload), DEFAULT_GREP_BINARY_SNIFF_BYTES * 8)
        self.assertLess(len(payload), DEFAULT_MAX_GREP_FILE_BYTES)
        binary_path.write_bytes(payload)

        bytes_read_by_path: dict[Path, int] = {}
        real_open = Path.open

        class CountingReader:
            def __init__(self, inner, path_key: Path):
                self._inner = inner
                self._path_key = path_key

            def read(self, size: int = -1) -> bytes:
                chunk = self._inner.read(size)
                bytes_read_by_path[self._path_key] = bytes_read_by_path.get(
                    self._path_key, 0
                ) + len(chunk)
                return chunk

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return self._inner.__exit__(exc_type, exc, tb)

        def spy_open(path_self: Path, *args, **kwargs):
            fh = real_open(path_self, *args, **kwargs)
            return CountingReader(fh, path_self.resolve())

        with patch.object(Path, "open", spy_open):
            code, out = GrepTool(self.env).execute(pattern="BINARY_NEEDLE_SECRET")
        self.assertEqual(code, 0)
        self.assertEqual(out, "No matches found.")
        self.assertEqual(bytes_read_by_path[binary_path.resolve()], DEFAULT_GREP_BINARY_SNIFF_BYTES)

    def test_git_read_tool_runs_read_only_commands_and_blocks_mutations(self):
        import subprocess

        subprocess.run(["git", "init"], cwd=self.temp_dir, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(
            ["git", "config", "user.email", "test@example.com"],
            cwd=self.temp_dir,
            check=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Tester"],
            cwd=self.temp_dir,
            check=True,
        )
        subprocess.run(["git", "add", "app.py"], cwd=self.temp_dir, check=True)
        subprocess.run(
            ["git", "commit", "-m", "init"],
            cwd=self.temp_dir,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        self.env.write_file("app.py", "def greet(name: str) -> str:\n    return f'hi {name}'\n")

        tool = GitReadTool(self.env)
        self.assertTrue(tool.parallel_safe)

        code_status, out_status = tool.execute(action="status", args=["--short"])
        self.assertEqual(code_status, 0)
        self.assertIn(" M app.py", out_status)

        code_diff, out_diff = tool.execute(action="diff", args=["--", "app.py"])
        self.assertEqual(code_diff, 0)
        self.assertIn("-    return f'hello {name}'", out_diff)
        self.assertIn("+    return f'hi {name}'", out_diff)

        for bad_kwargs in (
            {"action": "commit", "args": ["-m", "nope"]},
            {"action": "diff", "args": ["--output=leak.diff"]},
            {"action": "branch", "args": ["-D", "main"]},
            {"action": "status", "args": "not-a-list"},
        ):
            bad_code, bad_out = tool.execute(**bad_kwargs)
            self.assertEqual(bad_code, 1, f"expected error for {bad_kwargs!r}")
            self.assertTrue(bad_out.startswith("Error:"))

    def test_edit_file_multi_hunk_atomic_and_validation(self):
        from core.tracer import _format_action_summary

        self.env.write_file("mod.py", "a = 1\nb = 2\nc = 3\n")
        tool = EditFileTool(self.env)

        code, out = tool.execute(
            path="mod.py",
            edits=[
                {"old_str": "a = 1", "new_str": "a = 10"},
                {"old_str": "c = 3", "new_str": "c = 30"},
            ],
        )
        self.assertEqual(code, 0)
        self.assertEqual(out, "Successfully applied 2 edits in 'mod.py'.")
        self.assertEqual(
            Path(self.temp_dir, "mod.py").read_text(encoding="utf-8"),
            "a = 10\nb = 2\nc = 30\n",
        )
        self.assertEqual(
            _format_action_summary(
                "edit_file",
                {"path": "mod.py", "edits": [{"old_str": "x", "new_str": "y"}]},
                color=False,
            ),
            "● Edit mod.py (1 edits)",
        )

        # Atomic rollback: if edit #2 fails, edit #1 must NOT be written to disk
        code_fail, out_fail = tool.execute(
            path="mod.py",
            edits=[
                {"old_str": "a = 10", "new_str": "a = 999"},
                {"old_str": "missing_line", "new_str": "z = 1"},
            ],
        )
        self.assertEqual(code_fail, 1)
        self.assertIn("mod.py (edit 2/2)", out_fail)
        self.assertEqual(
            Path(self.temp_dir, "mod.py").read_text(encoding="utf-8"),
            "a = 10\nb = 2\nc = 30\n",
        )

        # Validation errors
        for bad_kwargs in (
            {
                "path": "mod.py",
                "old_str": "a = 10",
                "new_str": "x",
                "edits": [{"old_str": "b = 2", "new_str": "y"}],
            },
            {"path": "mod.py", "edits": []},
            {"path": "mod.py", "edits": ["not-a-dict"]},
            {"path": "mod.py", "edits": [{"old_str": "", "new_str": "x"}]},
            {"path": "mod.py", "edits": [{"old_str": "b = 2"}]},
            {"path": "mod.py"},
        ):
            bad_code, bad_out = tool.execute(**bad_kwargs)
            self.assertEqual(bad_code, 1, f"expected error for {bad_kwargs!r}")
            self.assertIn("Error editing file 'mod.py'", bad_out)

    def test_edit_file_schema_advertises_edits_only_with_legacy_fallback(self):
        from core.tools import ToolRegistry

        reg = ToolRegistry(self.env)
        reg.register(EditFileTool(self.env))
        schemas = reg.to_openai_schemas()
        self.assertEqual(len(schemas), 1)
        params = schemas[0]["function"]["parameters"]
        self.assertEqual(sorted(params["properties"].keys()), ["edits", "path"])
        self.assertEqual(params["required"], ["path", "edits"])

        self.env.write_file("legacy.py", "x = 1\n")
        res = reg.dispatch(
            ToolCall(
                id="legacy-1",
                name="edit_file",
                arguments={"path": "legacy.py", "old_str": "x = 1", "new_str": "x = 2"},
            ),
            step_index=1,
        )
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(Path(self.temp_dir, "legacy.py").read_text(encoding="utf-8"), "x = 2\n")

    def test_deferred_tools_hidden_from_schemas_and_snippet_but_dispatchable(self):
        from core.tools import ToolRegistry

        class HiddenTool:
            name = "hidden_tool"
            description = "Should stay deferred"
            parameters = {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "required": ["x"],
            }

            def execute(self, x: str):
                return 0, f"hidden:{x}"

        reg = ToolRegistry(self.env)
        reg.register(ReadFileTool(self.env))
        reg.register(HiddenTool(), deferred=True)

        self.assertIn("hidden_tool", reg)
        self.assertTrue(reg.is_deferred("hidden_tool"))
        self.assertFalse(reg.is_deferred("read_file"))
        self.assertEqual(list(reg.active_tools().keys()), ["read_file"])
        self.assertEqual(list(reg.deferred_tools().keys()), ["hidden_tool"])
        self.assertEqual([s["function"]["name"] for s in reg.to_openai_schemas()], ["read_file"])
        self.assertNotIn("hidden_tool", reg.to_system_prompt_snippet())

        res = reg.dispatch(
            ToolCall(id="d1", name="hidden_tool", arguments={"x": "ok"}), step_index=1
        )
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(res.output, "hidden:ok")

        # Filtering keeps deferred invariant consistent
        reg.filter_names(["read_file"])
        self.assertNotIn("hidden_tool", reg)
        self.assertEqual(reg.deferred_tools(), {})

    def test_tool_call_static_schema_stability_and_opt_in_activation(self):
        import json

        from core.tools import ToolCallTool, ToolRegistry, ToolSearchTool
        from core.tracer import _format_action_summary

        class DeferredLookupTool:
            name = "deferred_lookup"
            description = "Lookup record by key"
            parameters = {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            }
            parallel_safe = True
            modifies_files = False

            def execute(self, key: str = "default"):
                return 0, f"found:{key}"

        class DeferredZeroArgTool:
            name = "deferred_ping"
            description = "Ping deferred service"
            parameters = {"type": "object", "properties": {}}
            parallel_safe = True
            modifies_files = False

            def execute(self):
                return 0, "pong"

        reg = ToolRegistry(self.env)
        reg.register(ReadFileTool(self.env))
        reg.register(DeferredLookupTool(), deferred=True)
        reg.register(DeferredZeroArgTool(), deferred=True)
        ts = ToolSearchTool(reg)
        tc = ToolCallTool(reg)
        reg.register(ts)
        reg.register(tc)

        schemas_before = json.dumps(reg.to_openai_schemas(), sort_keys=True)
        self.assertIn("tool_search", [s["function"]["name"] for s in reg.to_openai_schemas()])
        self.assertIn("tool_call", [s["function"]["name"] for s in reg.to_openai_schemas()])
        self.assertNotIn(
            "deferred_lookup", [s["function"]["name"] for s in reg.to_openai_schemas()]
        )

        # Default static-schema mode: tool_search returns schema without mutating to_openai_schemas()
        search_res = reg.dispatch(
            ToolCall(id="s1", name="tool_search", arguments={"query": "lookup"}),
            step_index=1,
        )
        self.assertEqual(search_res.exit_code, 0)
        payload = json.loads(search_res.output)
        self.assertEqual([item["name"] for item in payload], ["deferred_lookup"])
        self.assertTrue(payload[0]["deferred"])
        self.assertTrue(reg.is_deferred("deferred_lookup"))
        self.assertEqual(json.dumps(reg.to_openai_schemas(), sort_keys=True), schemas_before)

        # Invoking via tool_call keeps to_openai_schemas() byte-for-byte identical
        call_res = reg.dispatch(
            ToolCall(
                id="c1",
                name="tool_call",
                arguments={"name": "deferred_lookup", "arguments": {"key": "alpha"}},
            ),
            step_index=2,
        )
        self.assertEqual(call_res.exit_code, 0)
        self.assertEqual(call_res.call_id, "c1")
        self.assertEqual(call_res.output, "found:alpha")
        self.assertTrue(reg.is_deferred("deferred_lookup"))
        self.assertEqual(json.dumps(reg.to_openai_schemas(), sort_keys=True), schemas_before)

        # Omitted, None, and empty arguments work for zero-arg deferred tools
        for idx, args in enumerate(
            [
                {"name": "deferred_ping"},
                {"name": "deferred_ping", "arguments": None},
                {"name": "deferred_ping", "arguments": {}},
            ],
            start=1,
        ):
            ping_res = reg.dispatch(
                ToolCall(id=f"p{idx}", name="tool_call", arguments=args),
                step_index=3,
            )
            self.assertEqual(ping_res.exit_code, 0)
            self.assertEqual(ping_res.output, "pong")
        self.assertEqual(json.dumps(reg.to_openai_schemas(), sort_keys=True), schemas_before)

        # Direct execute() helper also routes cleanly
        direct_code, direct_out = tc.execute(name="deferred_lookup", arguments={"key": "beta"})
        self.assertEqual(direct_code, 0)
        self.assertEqual(direct_out, "found:beta")

        # Action formatter renders tool_call cleanly
        self.assertEqual(
            _format_action_summary(
                "tool_call",
                {"name": "deferred_lookup", "arguments": {"key": "alpha"}},
                color=False,
            ),
            "● Tool call deferred_lookup(key)",
        )
        self.assertEqual(
            _format_action_summary("tool_call", {"name": "deferred_ping"}, color=False),
            "● Tool call deferred_ping()",
        )

        # Opt-in activation via activate=True still promotes the tool into top-level schemas
        act_res = reg.dispatch(
            ToolCall(
                id="s2",
                name="tool_search",
                arguments={"query": "lookup", "activate": True},
            ),
            step_index=4,
        )
        self.assertEqual(act_res.exit_code, 0)
        self.assertFalse(reg.is_deferred("deferred_lookup"))
        self.assertIn("deferred_lookup", [s["function"]["name"] for s in reg.to_openai_schemas()])
        self.assertTrue(reg.is_deferred("deferred_ping"))

        # Originally discoverable deferred tools remain callable via tool_call even after activation
        post_act = reg.dispatch(
            ToolCall(
                id="c2",
                name="tool_call",
                arguments={"name": "deferred_lookup", "arguments": {"key": "gamma"}},
            ),
            step_index=5,
        )
        self.assertEqual(post_act.exit_code, 0)
        self.assertEqual(post_act.output, "found:gamma")

        # Opt-in dynamic mode (keep_schemas_static=False) activates by default
        reg_dyn = ToolRegistry(self.env)
        reg_dyn.register(DeferredLookupTool(), deferred=True)
        ts_dyn = ToolSearchTool(reg_dyn, keep_schemas_static=False)
        reg_dyn.register(ts_dyn)
        dyn_res = reg_dyn.dispatch(
            ToolCall(id="d1", name="tool_search", arguments={"query": "lookup"}),
            step_index=1,
        )
        self.assertEqual(dyn_res.exit_code, 0)
        self.assertFalse(reg_dyn.is_deferred("deferred_lookup"))

    def test_tool_call_security_boundaries_hooks_permissions_spillover_and_images(self):
        import base64

        from core.environment import GuardedEnvironment
        from core.hooks import POST_TOOL, PRE_TOOL, Hook, HookDecision, HookRegistry
        from core.tools import ToolCallTool, ToolRegistry
        from core.types import ToolOutput

        tiny_png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32).decode("ascii")
        png_part = {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{tiny_png_b64}"},
        }

        executed_writes: list[tuple[str, str]] = []

        class DeferredWriterTool:
            name = "deferred_writer"
            description = "Write a workspace file"
            parameters = {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            }
            modifies_files = True
            parallel_safe = False

            def execute(self, path: str, content: str):
                executed_writes.append((path, content))
                return 0, f"wrote:{path}"

        class DeferredReadTool:
            name = "deferred_reader"
            description = "Read-only deferred tool"
            parameters = {"type": "object", "properties": {"size": {"type": "integer"}}}
            modifies_files = False
            parallel_safe = True

            def execute(self, size: int = 10):
                return 0, "X" * size

        class DeferredImageTool:
            name = "deferred_screenshot"
            description = "Capture image"
            parameters = {"type": "object", "properties": {}}
            modifies_files = False
            parallel_safe = True

            def execute(self):
                return 0, ToolOutput("captured", images=[png_part])

        # 1. PRE_TOOL / POST_TOOL hooks fire once with resolved target metadata & can block
        pre_events: list[tuple[str, bool, str | None, int | None]] = []
        post_events: list[tuple[str, bool, str | None, int | None]] = []
        block_flag = {"block": True}

        hooks = HookRegistry()
        hooks.register(
            Hook(
                name="audit_pre",
                event=PRE_TOOL,
                fn=lambda ctx: (
                    pre_events.append((ctx.tool_name, ctx.modifies_files, ctx.path, ctx.step_index))
                    or (
                        HookDecision(block=True, message="blocked by policy")
                        if block_flag["block"]
                        else None
                    )
                ),
            )
        )
        hooks.register(
            Hook(
                name="audit_post",
                event=POST_TOOL,
                fn=lambda ctx: (
                    post_events.append((ctx.tool_name, ctx.modifies_files, ctx.path, ctx.exit_code))
                    or "[post-hook-note]"
                ),
            )
        )

        reg = ToolRegistry(self.env, max_tool_tokens=20, hooks=hooks)
        reg.register(DeferredWriterTool(), deferred=True)
        reg.register(DeferredReadTool(), deferred=True)
        reg.register(DeferredImageTool(), deferred=True)
        reg.register(ToolCallTool(reg))

        blocked_res = reg.dispatch(
            ToolCall(
                id="h1",
                name="tool_call",
                arguments={
                    "name": "deferred_writer",
                    "arguments": {"path": "secret.py", "content": "x = 1"},
                },
            ),
            step_index=3,
        )
        self.assertEqual(blocked_res.exit_code, 1)
        self.assertEqual(blocked_res.output, "blocked by policy")
        self.assertEqual(executed_writes, [])
        self.assertEqual(pre_events, [("deferred_writer", True, "secret.py", 3)])
        self.assertEqual(post_events, [])

        block_flag["block"] = False
        pre_events.clear()
        allowed_res = reg.dispatch(
            ToolCall(
                id="h2",
                name="tool_call",
                arguments={
                    "name": "deferred_writer",
                    "arguments": {"path": "ok.py", "content": "y = 2"},
                },
            ),
            step_index=4,
        )
        self.assertEqual(allowed_res.exit_code, 0)
        self.assertIn("wrote:ok.py", allowed_res.output)
        self.assertIn("[post-hook-note]", allowed_res.output)
        self.assertEqual(executed_writes, [("ok.py", "y = 2")])
        self.assertEqual(pre_events, [("deferred_writer", True, "ok.py", 4)])
        self.assertEqual(post_events, [("deferred_writer", True, "ok.py", 0)])

        # 2. Spillover truncation runs once with target tool name and preserves full raw log
        spill_res = reg.dispatch(
            ToolCall(
                id="sp1234",
                name="tool_call",
                arguments={"name": "deferred_reader", "arguments": {"size": 400}},
            ),
            step_index=5,
        )
        self.assertEqual(spill_res.exit_code, 0)
        self.assertTrue(spill_res.was_truncated)
        self.assertIsNotNone(spill_res.raw_log_path)
        spill_path = Path(spill_res.raw_log_path or "")
        self.assertTrue(spill_path.is_file())
        self.assertIn("step_05_deferred_reader_sp1234", spill_path.name)
        self.assertEqual(spill_path.read_text(encoding="utf-8"), "X" * 400 + "\n\n[post-hook-note]")
        self.assertEqual(len(list(self.env.logs_dir.glob("step_05_*.log"))), 1)

        # 3. Multimodal ToolOutput images propagate through tool_call
        img_res = reg.dispatch(
            ToolCall(id="img1", name="tool_call", arguments={"name": "deferred_screenshot"}),
            step_index=6,
        )
        self.assertEqual(img_res.exit_code, 0)
        self.assertEqual(len(img_res.images), 1)
        self.assertEqual(img_res.images[0]["type"], "image_url")

        # 4. read-only mode blocks modifying deferred tools but allows read-only ones
        executed_writes.clear()
        ro_env = GuardedEnvironment(self.env, mode="read-only")
        ro_reg = ToolRegistry(ro_env, hooks=HookRegistry())
        ro_reg.register(DeferredWriterTool(), deferred=True)
        ro_reg.register(DeferredReadTool(), deferred=True)
        ro_reg.register(ToolCallTool(ro_reg))

        ro_write = ro_reg.dispatch(
            ToolCall(
                id="ro1",
                name="tool_call",
                arguments={
                    "name": "deferred_writer",
                    "arguments": {"path": "blocked.py", "content": "z"},
                },
            ),
            step_index=1,
        )
        self.assertEqual(ro_write.exit_code, 1)
        self.assertIn("read-only", ro_write.output.lower())
        self.assertEqual(executed_writes, [])

        ro_read = ro_reg.dispatch(
            ToolCall(
                id="ro2",
                name="tool_call",
                arguments={"name": "deferred_reader", "arguments": {"size": 5}},
            ),
            step_index=1,
        )
        self.assertEqual(ro_read.exit_code, 0)
        self.assertEqual(ro_read.output, "XXXXX")

        # 5. ask mode prompts via confirm_handler for modifying deferred tools only
        prompts_seen: list[tuple[str, str]] = []
        decision = {"allow": False}

        def _confirm(action: str, detail: str) -> bool:
            prompts_seen.append((action, detail))
            return decision["allow"]

        ask_env = GuardedEnvironment(self.env, mode="ask", confirm_handler=_confirm)
        ask_reg = ToolRegistry(ask_env, hooks=HookRegistry())
        ask_reg.register(DeferredWriterTool(), deferred=True)
        ask_reg.register(DeferredReadTool(), deferred=True)
        ask_reg.register(ToolCallTool(ask_reg))

        ask_denied = ask_reg.dispatch(
            ToolCall(
                id="ask1",
                name="tool_call",
                arguments={
                    "name": "deferred_writer",
                    "arguments": {"path": "ask.py", "content": "a"},
                },
            ),
            step_index=1,
        )
        self.assertEqual(ask_denied.exit_code, 1)
        self.assertIn("denied", ask_denied.output.lower())
        self.assertEqual(executed_writes, [])
        self.assertEqual(len(prompts_seen), 1)
        self.assertEqual(prompts_seen[0][0], "deferred_writer")

        # Read-only deferred tool skips confirmation in ask mode
        ask_read = ask_reg.dispatch(
            ToolCall(
                id="ask2",
                name="tool_call",
                arguments={"name": "deferred_reader", "arguments": {"size": 3}},
            ),
            step_index=1,
        )
        self.assertEqual(ask_read.exit_code, 0)
        self.assertEqual(ask_read.output, "XXX")
        self.assertEqual(len(prompts_seen), 1)

        decision["allow"] = True
        ask_allowed = ask_reg.dispatch(
            ToolCall(
                id="ask3",
                name="tool_call",
                arguments={
                    "name": "deferred_writer",
                    "arguments": {"path": "ask.py", "content": "a"},
                },
            ),
            step_index=1,
        )
        self.assertEqual(ask_allowed.exit_code, 0)
        self.assertEqual(executed_writes, [("ask.py", "a")])
        self.assertEqual(len(prompts_seen), 2)

    def test_tool_call_negative_failure_cases(self):
        from core.tools import ToolCallTool, ToolRegistry, ToolSearchTool

        called: list[str] = []

        class ActiveTool:
            name = "active_tool"
            description = "Non-deferred active tool"
            parameters = {"type": "object", "properties": {}}

            def execute(self):
                called.append("active_tool")
                return 0, "active"

        class InternalHiddenTool:
            name = "internal_hidden"
            description = "Non-discoverable deferred tool"
            parameters = {"type": "object", "properties": {}}
            deferred = True
            discoverable = False

            def execute(self):
                called.append("internal_hidden")
                return 0, "secret"

        class ValidDeferredTool:
            name = "valid_deferred"
            description = "Valid deferred tool"
            parameters = {"type": "object", "properties": {"x": {"type": "string"}}}
            deferred = True

            def execute(self, x: str = ""):
                called.append(f"valid_deferred:{x}")
                return 0, f"ok:{x}"

        reg = ToolRegistry(self.env)
        reg.register(ActiveTool())
        reg.register(InternalHiddenTool())
        reg.register(ValidDeferredTool())
        reg.register(ToolSearchTool(reg))
        reg.register(ToolCallTool(reg))

        cases = [
            # Unknown tool
            ({"name": "missing_tool"}, "Unknown deferred tool"),
            # Recursion guard
            ({"name": "tool_call", "arguments": {"name": "valid_deferred"}}, "recursively"),
            # Active non-deferred tool rejected
            ({"name": "active_tool"}, "not a deferred tool"),
            # tool_search itself is active (non-deferred)
            ({"name": "tool_search", "arguments": {"query": "valid"}}, "not a deferred tool"),
            # Non-discoverable deferred tool rejected
            ({"name": "internal_hidden"}, "not discoverable"),
            # Invalid name types / empty name
            ({"name": ""}, "non-empty string"),
            ({"name": "   "}, "non-empty string"),
            ({"name": 123}, "non-empty string"),
            ({}, "non-empty string"),
            # Non-dict arguments
            ({"name": "valid_deferred", "arguments": ["bad"]}, "must be a JSON object"),
            ({"name": "valid_deferred", "arguments": "bad"}, "must be a JSON object"),
            ({"name": "valid_deferred", "arguments": 42}, "must be a JSON object"),
            ({"name": "valid_deferred", "arguments": True}, "must be a JSON object"),
            # Malformed JSON marker inside nested arguments
            ({"name": "valid_deferred", "arguments": {"_raw_arguments": "{bad"}}, "Invalid JSON"),
            # Unexpected top-level parameter
            ({"name": "valid_deferred", "extra": 1}, "Unexpected parameter"),
        ]
        for idx, (args, expected_fragment) in enumerate(cases):
            res = reg.dispatch(ToolCall(id=f"neg_{idx}", name="tool_call", arguments=args))
            self.assertEqual(res.exit_code, 1, f"Expected exit_code=1 for args={args!r}")
            self.assertIn(expected_fragment, res.output, f"Unexpected output for args={args!r}")

        self.assertEqual(called, [])

    def test_agent_loop_tool_call_tracks_modifies_files_terminates_loop_and_parallel_safe(self):
        from core.hooks import HookRegistry
        from core.loop import AgentLoop
        from core.memory import Memory
        from core.tools import ToolCallTool, ToolRegistry

        class DeferredParallelRead:
            name = "deferred_par_read"
            description = "Parallel-safe deferred read"
            parameters = {"type": "object", "properties": {"id": {"type": "string"}}}
            parallel_safe = True
            modifies_files = False

            def execute(self, id: str):
                return 0, f"read:{id}"

        class DeferredMutator:
            name = "deferred_mutator"
            description = "Modifies a file"
            parameters = {"type": "object", "properties": {"path": {"type": "string"}}}
            parallel_safe = False
            modifies_files = True

            def execute(self, path: str):
                return 0, f"modified:{path}"

        class DeferredTerminator:
            name = "deferred_done"
            description = "Signals completion"
            parameters = {"type": "object", "properties": {}}
            terminates_loop = True

            def execute(self):
                return 0, "done!"

        reg = ToolRegistry(self.env, hooks=HookRegistry())
        reg.register(DeferredParallelRead(), deferred=True)
        reg.register(DeferredMutator(), deferred=True)
        reg.register(DeferredTerminator(), deferred=True)
        reg.register(ToolCallTool(reg))

        class FakeModel:
            def __init__(self, responses):
                self._responses = list(responses)

            def generate(self, messages, tools):
                return self._responses.pop(0)

        memory = Memory(
            system_prompt="sys",
            user_prompt="run deferred tools",
            max_context_tokens=10000,
        )
        model = FakeModel(
            [
                (
                    "batch read then mutate",
                    [
                        ToolCall(
                            id="r1",
                            name="tool_call",
                            arguments={"name": "deferred_par_read", "arguments": {"id": "a"}},
                        ),
                        ToolCall(
                            id="r2",
                            name="tool_call",
                            arguments={"name": "deferred_par_read", "arguments": {"id": "b"}},
                        ),
                        ToolCall(
                            id="w1",
                            name="tool_call",
                            arguments={"name": "deferred_mutator", "arguments": {"path": "app.py"}},
                        ),
                    ],
                ),
                (
                    "terminate via deferred tool",
                    [ToolCall(id="t1", name="tool_call", arguments={"name": "deferred_done"})],
                ),
            ]
        )
        loop = AgentLoop(model=model, memory=memory, tools=reg, hooks=HookRegistry())

        # Verify parallel batching recognizes target tool's parallel_safe flag
        batches = loop._partition_tool_calls(
            [
                ToolCall(
                    id="r1",
                    name="tool_call",
                    arguments={"name": "deferred_par_read", "arguments": {"id": "a"}},
                ),
                ToolCall(
                    id="r2",
                    name="tool_call",
                    arguments={"name": "deferred_par_read", "arguments": {"id": "b"}},
                ),
                ToolCall(
                    id="w1",
                    name="tool_call",
                    arguments={"name": "deferred_mutator", "arguments": {"path": "app.py"}},
                ),
            ],
            self.env,
        )
        self.assertEqual(len(batches), 2)
        self.assertTrue(batches[0].parallel)
        self.assertEqual([c.id for c in batches[0].calls], ["r1", "r2"])
        self.assertFalse(batches[1].parallel)
        self.assertEqual([c.id for c in batches[1].calls], ["w1"])

        done1, trace1 = loop.step(1)
        self.assertFalse(done1)
        self.assertEqual(
            [tr["output"] for tr in trace1.tool_results],
            ["read:a", "read:b", "modified:app.py"],
        )
        self.assertIn("app.py", memory.modified_files)

        done2, trace2 = loop.step(2)
        self.assertTrue(done2)
        self.assertEqual(trace2.tool_results[0]["output"], "done!")

    def test_glob_and_grep_skip_escaping_and_broken_symlinks(self):
        with (
            tempfile.TemporaryDirectory() as ws_tmp,
            tempfile.TemporaryDirectory() as ext_tmp,
            tempfile.TemporaryDirectory() as allowed_tmp,
        ):
            ws = Path(ws_tmp)
            ext = Path(ext_tmp)
            allowed = Path(allowed_tmp)
            secret_file = ext / "secret.txt"
            secret_file.write_text("HOST_SECRET_TOKEN=xyz\n", encoding="utf-8")
            allowed_file = allowed / "shared.txt"
            allowed_file.write_text("ALLOWED_SHARED_TOKEN=ok\n", encoding="utf-8")

            env = Environment(workspace_dir=ws, allowed_read_dirs=[allowed])
            env.write_file("real.txt", "IN_WORKSPACE_TOKEN=yes\n")
            (ws / "escape.txt").symlink_to(secret_file)
            (ws / "broken.txt").symlink_to(ext / "missing.txt")
            (ws / "in_ws_link.txt").symlink_to(ws / "real.txt")
            (ws / "allowed_link.txt").symlink_to(allowed_file)

            code_glob, out_glob = GlobTool(env).execute(pattern="*")
            self.assertEqual(code_glob, 0)
            matched = set(out_glob.splitlines())
            self.assertEqual(matched, {"allowed_link.txt", "in_ws_link.txt", "real.txt"})

            code_grep_secret, out_grep_secret = GrepTool(env).execute(pattern="HOST_SECRET_TOKEN")
            self.assertEqual(code_grep_secret, 0)
            self.assertEqual(out_grep_secret, "No matches found.")

            code_grep_ws, out_grep_ws = GrepTool(env).execute(pattern="IN_WORKSPACE_TOKEN")
            self.assertEqual(code_grep_ws, 0)
            self.assertIn("real.txt", out_grep_ws)
            self.assertIn("in_ws_link.txt", out_grep_ws)

            code_grep_allowed, out_grep_allowed = GrepTool(env).execute(
                pattern="ALLOWED_SHARED_TOKEN"
            )
            self.assertEqual(code_grep_allowed, 0)
            self.assertIn("allowed_link.txt", out_grep_allowed)

    def test_check_python_syntax_concurrent_calls_preserve_warning_filters(self):
        """Invariant: concurrent check_python_syntax() calls never corrupt global warnings.filters."""
        import threading
        import warnings

        from core.editing import check_python_syntax

        before_filters = list(warnings.filters)
        barrier = threading.Barrier(8)
        errors: list[BaseException] = []
        results: list[str | None] = []
        lock = threading.Lock()

        def _worker(idx: int) -> None:
            try:
                barrier.wait(timeout=5)
                for _ in range(20):
                    src = "x = '\\d+'\n" if idx % 2 == 0 else "def broken(\n    pass\n"
                    res = check_python_syntax(src, f"file_{idx}.py")
                    with lock:
                        results.append(res)
            except BaseException as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        self.assertEqual(errors, [])
        self.assertEqual(list(warnings.filters), before_filters)
        self.assertEqual(len(results), 160)


if __name__ == "__main__":
    unittest.main()
