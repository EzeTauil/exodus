"""The engines must hand ToolExecutor.execute() the name of the ACTIVE agent, taken
from the AgentDefinition and never from LLM-controlled tool arguments.

No network and no docker: scripted LLM provider + local execution of a harmless tool.
"""

import json

import pytest

from exodus.agent_engine import AgentEngine
from exodus.core.decorators import tool
from exodus.core.memory.local_json_memory import LocalJsonMemoryManager
from exodus.core.models.agent import AgentDefinition
from exodus.core.models.events import ToolResultEvent
from exodus.core.models.llm import LLMConfig, LLMProvider, LLMProviderResponse
from exodus.core.registries import agent_registry, tool_registry
from exodus.core.scope import Scope
from exodus.core.tools.tool_executor import ToolExecutor
from exodus.engines.automated.engine import AutomatedAgentEngine
from exodus.settings import settings

PROBE = "identity_probe"
IN_SCOPE = "10.10.10.5"
OUT_OF_SCOPE = "8.8.8.8"


class _Function:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _ToolCall:
    def __init__(self, name, args, call_id="call_1"):
        self.function = _Function(name, json.dumps(args))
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


class _ScriptedProvider(LLMProvider):
    """Plays (content, tool_calls) turns in order, repeating the last one."""

    def __init__(self, *turns):
        super().__init__(LLMConfig(api_key="x", model="fake/model"))
        self._turns = turns
        self._next = 0

    async def generate(self, messages, tools_schema=None, output_schema=None, **kwargs):
        plan = {
            "goal": "probe",
            "context": "",
            "tasks": [
                {
                    "id": "task_1",
                    "description": "probe",
                    "success_criteria": "ok",
                    "dependencies": [],
                    "max_attempts": 3,
                }
            ],
        }
        return _Response(content=json.dumps(plan))

    async def generate_stream(self, messages, tools_schema=None, output_schema=None, **kwargs):
        return
        yield  # pragma: no cover  (makes this an async generator)

    def rebuild_response(self, chunks):
        content, tool_calls = self._turns[min(self._next, len(self._turns) - 1)]
        self._next += 1
        return _Response(content, tool_calls)

    def count_tokens(self, messages):
        return 0

    async def close(self):
        pass


class _SpyExecutor(ToolExecutor):
    """Real executor that also records the identity received on each call."""

    def __init__(self):
        super().__init__()
        self.agent_names = []

    async def execute(self, tool_name, tool_args, *, agent_name):
        self.agent_names.append(agent_name)
        return await super().execute(tool_name, tool_args, agent_name=agent_name)


@tool(name=PROBE, type="python", description="harmless identity test tool")
def _identity_probe(target: str, agent_name: str = "") -> str:
    return f"probed {target} agent_name={agent_name}"


@pytest.fixture
def spy(monkeypatch):
    monkeypatch.setitem(settings._config.setdefault("agent", {}), "execution_mode", "local")
    tool_registry.register_tool(PROBE, _identity_probe)
    executor = _SpyExecutor()
    executor.scope = Scope(allow=["10.10.10.0/24"])
    executor.permissions = {"alpha_agent": {PROBE}, "beta_agent": {PROBE}}
    return executor


def _agent(name, handoffs=()):
    return AgentDefinition(
        name=name,
        description="test",
        system_prompt="You are a test agent.",
        tools=[PROBE],
        config={},
        llm_config=LLMConfig(api_key="x", model="fake/model", max_context_tokens=None),
        handoffs=list(handoffs),
    )


def _probe_turn(**args):
    return ("", [_ToolCall(PROBE, args)])


def _results(events):
    return [e.result for e in events if isinstance(e, ToolResultEvent)]


@pytest.mark.asyncio
async def test_interactive_engine_passes_active_agent(spy):
    provider = _ScriptedProvider(_probe_turn(target=IN_SCOPE), ("done", None))
    engine = AgentEngine(provider, LocalJsonMemoryManager(), spy, _agent("alpha_agent"))

    events = [e async for e in engine.run_loop("probe")]

    assert spy.agent_names == ["alpha_agent"]
    assert _results(events) == [f"probed {IN_SCOPE} agent_name="]


@pytest.mark.asyncio
async def test_retry_after_scope_approval_passes_same_agent(spy):
    provider = _ScriptedProvider(_probe_turn(target=OUT_OF_SCOPE), ("done", None))
    engine = AgentEngine(
        provider,
        LocalJsonMemoryManager(),
        spy,
        _agent("alpha_agent"),
        approval_callback=lambda target, name, args: True,
    )

    events = [e async for e in engine.run_loop("probe")]

    ### First attempt (ScopeViolation) + the single retry after approval.
    assert spy.agent_names == ["alpha_agent", "alpha_agent"]
    assert _results(events) == [f"probed {OUT_OF_SCOPE} agent_name="]


@pytest.mark.asyncio
async def test_automated_engine_follows_handoff(spy, monkeypatch, tmp_path):
    automated_cfg = settings._config["agent"].setdefault("automated", {})
    monkeypatch.setitem(automated_cfg, "max_iterations_per_task", 2)
    monkeypatch.setitem(agent_registry._agents, "beta_agent", _agent("beta_agent"))
    provider = _ScriptedProvider(
        _probe_turn(target=IN_SCOPE),
        ("", [_ToolCall("transfer_to_beta_agent", {"reason": "test"})]),
        _probe_turn(target=IN_SCOPE),  # repeated until the per-task limit
    )
    engine = AutomatedAgentEngine(
        provider,
        LocalJsonMemoryManager(),
        spy,
        _agent("alpha_agent", handoffs=["beta_agent"]),
        checkpoint_dir=tmp_path,
    )

    events = [e async for e in engine.run_automated(objective="probe", session_id="identity")]

    assert spy.agent_names[0] == "alpha_agent"
    assert len(spy.agent_names) > 1
    assert set(spy.agent_names[1:]) == {"beta_agent"}
    assert set(_results(events)) == {f"probed {IN_SCOPE} agent_name="}


@pytest.mark.asyncio
async def test_tool_args_cannot_spoof_identity(spy):
    provider = _ScriptedProvider(
        _probe_turn(target=IN_SCOPE, agent_name="exploit_agent"), ("done", None)
    )
    engine = AgentEngine(provider, LocalJsonMemoryManager(), spy, _agent("alpha_agent"))

    events = [e async for e in engine.run_loop("probe")]

    assert spy.agent_names == ["alpha_agent"]
    ### The tool's own argument still reaches the tool untouched.
    assert _results(events) == [f"probed {IN_SCOPE} agent_name=exploit_agent"]
