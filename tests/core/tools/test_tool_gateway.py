"""Tool Gateway: ToolExecutor.execute() enforces the agent -> tool permission matrix
before scope validation and before touching the tool or the driver."""

import json
import tomllib

import pytest

from exodus.agent_engine import AgentEngine
from exodus.cli.session import ChatSession, _create_fallback_agent
from exodus.core.memory.local_json_memory import LocalJsonMemoryManager
from exodus.core.models.agent import AgentDefinition
from exodus.core.models.events import AgentChange, AutomatedEvent, ToolResultEvent
from exodus.core.models.llm import LLMConfig, LLMProvider, LLMProviderResponse
from exodus.core.registries import agent_registry, tool_registry
from exodus.core.scope import Scope, ScopeViolation
from exodus.core.tools.permissions import AGENT_TOOL_PERMISSIONS, ToolPermissionDenied
from exodus.core.tools.tool_executor import ToolExecutor
from exodus.engines.automated.engine import AutomatedAgentEngine
from exodus.settings import BASE_DIR, settings

AGENTS_DIR = BASE_DIR / "exodus" / "agents" / "single"
CURRENT_GRANTS = [(a, t) for a, tools in AGENT_TOOL_PERMISSIONS.items() for t in sorted(tools)]


class _Call:
    def __init__(self, name, call_id="c1", **args):
        self.function = type("F", (), {"name": name, "arguments": json.dumps(args)})()
        self.id = call_id
        self.type = "function"


class _Response(LLMProviderResponse):
    def __init__(self, content=None, tool_calls=None):
        super().__init__(response=None)
        self._content = content
        self._tool_calls = tool_calls

    def get_content(self):
        return self._content

    def is_tool_call(self):
        return self._tool_calls is not None

    def get_tool_calls(self):
        return self._tool_calls


class _Provider(LLMProvider):
    """Scripted turns (a list of calls, or a final text), repeating the last one."""

    def __init__(self, *turns):
        super().__init__(LLMConfig(api_key="x", model="fake/model"))
        self._turns = turns
        self._next = 0

    async def generate(self, messages, tools_schema=None, output_schema=None, **kwargs):
        task = {"id": "t1", "description": "d", "success_criteria": "ok"}
        return _Response(json.dumps({"goal": "g", "context": "", "tasks": [task]}))

    async def generate_stream(self, messages, tools_schema=None, output_schema=None, **kwargs):
        return
        yield  # pragma: no cover  (makes this an async generator)

    def rebuild_response(self, chunks):
        turn = self._turns[min(self._next, len(self._turns) - 1)]
        self._next += 1
        return _Response(turn) if isinstance(turn, str) else _Response("", turn)

    def count_tokens(self, messages):
        return 0

    async def close(self):
        pass


class _SpyDriver:
    def __init__(self):
        self.calls = []

    async def execute(self, tool_type, tool_function, **tool_args):
        self.calls.append((tool_function.tool_name, tool_args))
        return "ran"


@pytest.fixture
def executor(monkeypatch):
    """Executor with the REAL matrix and tools, but a driver that runs nothing."""
    monkeypatch.setitem(settings._config.setdefault("agent", {}), "execution_mode", "local")
    tool_registry.load_from_plugins()
    ex = ToolExecutor()
    ex.driver = _SpyDriver()
    ex.scope = Scope()
    return ex


def _agent(name, tools):
    return AgentDefinition(
        name=name,
        description="test",
        system_prompt="test",
        tools=tools,
        config={},
        llm_config=LLMConfig(api_key="x", model="fake/model", max_context_tokens=None),
    )


def _results(events):
    return [e.result for e in events if isinstance(e, ToolResultEvent)]


def test_matrix_matches_current_agents():
    expected = {"DefaultChatAgent": set(_create_fallback_agent().tools)}
    for path in AGENTS_DIR.glob("*.toml"):
        agent = tomllib.loads(path.read_text(encoding="utf-8"))["agent"]
        expected[agent["name"]] = set(agent["tools"])

    assert {name: set(tools) for name, tools in AGENT_TOOL_PERMISSIONS.items()} == expected


def test_matrix_exact_grants():
    """Written out by hand: the test above only proves that matrix and TOMLs agree."""
    assert {name: set(tools) for name, tools in AGENT_TOOL_PERMISSIONS.items()} == {
        "triage_agent": set(),
        "recon_agent": {"scan", "wait"},
        "exploit_agent": {"shell", "wait"},
        "web_exploit_agent": {"shell", "wait"},
        "privesc_agent": {"shell", "wait"},
        "assistant_agent": {"shell", "wait"},
        "DefaultChatAgent": set(),
    }


@pytest.mark.asyncio
async def test_recon_scan_reaches_the_driver(executor):
    args = {"target": "10.10.10.5", "profile": "service_version", "ports": "22,80"}
    assert await executor.execute("scan", args, agent_name="recon_agent") == "ran"
    assert executor.driver.calls == [("scan", args)]


@pytest.mark.asyncio
async def test_recon_shell_is_denied(executor):
    args = {"action": "create", "session_name": "s", "command": "id"}
    with pytest.raises(ToolPermissionDenied):
        await executor.execute("shell", args, agent_name="recon_agent")
    assert executor.driver.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_name", ["exploit_agent", "web_exploit_agent", "privesc_agent", "assistant_agent"]
)
async def test_other_agents_keep_shell(executor, agent_name):
    args = {"action": "create", "session_name": "s", "command": "id"}
    assert await executor.execute("shell", args, agent_name=agent_name) == "ran"
    assert executor.driver.calls == [("shell", args)]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["chat", "auto"])
async def test_recon_cannot_smuggle_shell_through_handoff(executor, monkeypatch, tmp_path, mode):
    """[transfer_to_exploit_agent, shell] in one batch, with the real agents and matrix:
    recon's shell never runs, under any identity; exploit's own shell still does."""
    recon = AgentDefinition.from_toml(AGENTS_DIR / "recon_agent.toml")
    exploit = AgentDefinition.from_toml(AGENTS_DIR / "exploit_agent.toml")
    monkeypatch.setitem(agent_registry._agents, "exploit_agent", exploit)
    memory = LocalJsonMemoryManager()

    def shell(command, call_id):
        return _Call("shell", call_id, action="create", session_name="s", command=command)

    turns = [
        [_Call("transfer_to_exploit_agent", "t1", reason="test"), shell("smuggled", "s1")],
        [shell("own", "s2")],
    ]
    if mode == "auto":
        automated_cfg = settings._config["agent"].setdefault("automated", {})
        monkeypatch.setitem(automated_cfg, "max_iterations_per_task", 2)
        engine = AutomatedAgentEngine(
            _Provider(*turns), memory, executor, recon, checkpoint_dir=tmp_path
        )
        events = [e async for e in engine.run_automated(objective="go", session_id="v")]
    else:
        ### Real session handoff logic, without its LLM/API key setup.
        session = ChatSession.__new__(ChatSession)
        session.approval_callback = None
        session.agent_definition = recon
        session.llm_provider = _Provider(*turns, "done")
        session.memory_manager = memory
        session.tool_executor = executor
        session.agent_engine = AgentEngine(session.llm_provider, memory, executor, recon)
        events = [e async for e in session.send_message_stream("go")]

    assert [e.new_agent_name for e in events if isinstance(e, AgentChange)] == ["exploit_agent"]
    assert _results(events)[0].startswith("SKIPPED")
    assert {(name, args["command"]) for name, args in executor.driver.calls} == {("shell", "own")}


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name,tool_name", CURRENT_GRANTS)
async def test_current_grants_reach_the_driver(executor, agent_name, tool_name):
    assert await executor.execute(tool_name, {}, agent_name=agent_name) == "ran"
    assert executor.driver.calls == [(tool_name, {})]


@pytest.mark.asyncio
async def test_denied_tool_is_neither_resolved_nor_executed(executor):
    class _NoLookups:
        def get_tool(self, name):
            pytest.fail("a denied tool must not be resolved")

    executor.permissions = {"restricted_agent": {"wait"}}
    executor.tool_registry = _NoLookups()

    with pytest.raises(ToolPermissionDenied) as exc:
        await executor.execute("shell", {"command": "id"}, agent_name="restricted_agent")

    assert (exc.value.agent_name, exc.value.tool_name) == ("restricted_agent", "shell")
    assert executor.driver.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name", ["unknown_agent", "", None, 7, ["recon_agent"]])
async def test_unknown_or_missing_identity_is_denied(executor, agent_name):
    with pytest.raises(ToolPermissionDenied):
        await executor.execute("shell", {}, agent_name=agent_name)
    assert executor.driver.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name", sorted(AGENT_TOOL_PERMISSIONS))
@pytest.mark.parametrize("tool_name", ["sum", "nope", "transfer_to_exploit_agent", None])
async def test_tool_outside_matrix_is_denied(executor, agent_name, tool_name):
    with pytest.raises(ToolPermissionDenied):
        await executor.execute(tool_name, {}, agent_name=agent_name)
    assert executor.driver.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "matrix",
    [None, {}, [], "recon_agent", {"recon_agent": None}, {"recon_agent": "shell"},
     {"recon_agent": ["shell"]}],
)
async def test_missing_or_malformed_matrix_denies(executor, matrix):
    executor.permissions = matrix
    with pytest.raises(ToolPermissionDenied):
        await executor.execute("shell", {}, agent_name="recon_agent")
    assert executor.driver.calls == []


@pytest.mark.asyncio
async def test_allowed_tool_still_goes_through_scope(executor):
    executor.scope = Scope(allow=["10.10.10.0/24"])
    with pytest.raises(ScopeViolation):
        await executor.execute("scan", {"target": "8.8.8.8"}, agent_name="recon_agent")
    assert executor.driver.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name", ["triage_agent", "DefaultChatAgent", "recon_agent"])
async def test_tools_override_cannot_exceed_matrix(executor, agent_name):
    """`--tools shell` overwrites AgentDefinition.tools; the matrix is still the ceiling.

    The target is also out of scope: the denial must come first, without asking the
    operator for approval or widening the scope.
    """
    executor.scope = Scope(allow=["10.10.10.0/24"])
    asked = []
    memory = LocalJsonMemoryManager()
    call = _Call("shell", action="create", session_name="s", command="nmap 8.8.8.8")
    engine = AgentEngine(
        _Provider([call], "done"),
        memory,
        executor,
        _agent(agent_name, tools=["shell"]),
        approval_callback=lambda *args: asked.append(args) or True,
    )

    events = [e async for e in engine.run_loop("go")]

    assert len(_results(events)) == 1 and "PERMISSION DENIED" in _results(events)[0]
    assert executor.driver.calls == []
    assert asked == []
    assert not executor.scope.is_in_scope("8.8.8.8")
    ### The loop went on and the history is paired.
    assert [m.role for m in memory.get_memory()] == ["user", "assistant", "tool", "assistant"]
    assert memory.get_memory()[2].tool_call_id == "c1"


@pytest.mark.asyncio
async def test_automated_engine_continues_after_denial(executor, monkeypatch, tmp_path):
    automated_cfg = settings._config["agent"].setdefault("automated", {})
    monkeypatch.setitem(automated_cfg, "max_iterations_per_task", 2)
    engine = AutomatedAgentEngine(
        _Provider([_Call("sum", a=1, b=2)], [_Call("wait", seconds=1)]),
        LocalJsonMemoryManager(),
        executor,
        _agent("recon_agent", tools=["wait"]),
        checkpoint_dir=tmp_path,
    )

    events = [e async for e in engine.run_automated(objective="go", session_id="gw")]

    assert "PERMISSION DENIED" in _results(events)[0]
    assert {name for name, _ in executor.driver.calls} == {"wait"}
    assert not [
        e
        for e in events
        if isinstance(e, AutomatedEvent) and e.event_type == "escalation_requested"
    ]
