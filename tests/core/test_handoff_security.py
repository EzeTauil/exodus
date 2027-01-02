"""Handoffs must not let an agent borrow another agent's identity, in either engine:
calls left in the batch after a handoff never run, and the target must be allowed."""

import json

import pytest

from exodus.agent_engine import AgentEngine
from exodus.cli.session import ChatSession
from exodus.core.decorators import tool
from exodus.core.memory.local_json_memory import LocalJsonMemoryManager
from exodus.core.models.agent import AgentDefinition
from exodus.core.models.events import AgentChange, ToolResultEvent
from exodus.core.models.llm import LLMConfig, LLMProvider, LLMProviderResponse
from exodus.core.registries import agent_registry, tool_registry
from exodus.core.scope import Scope
from exodus.core.tools.tool_executor import ToolExecutor
from exodus.engines.automated.engine import AutomatedAgentEngine
from exodus.settings import settings

PROBE = "handoff_probe"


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


class _SpyExecutor(ToolExecutor):
    """Real executor that records (agent, label) for every requested execution."""

    def __init__(self):
        super().__init__()
        self.calls = []

    async def execute(self, tool_name, tool_args, *, agent_name):
        self.calls.append((agent_name, tool_args.get("label")))
        return await super().execute(tool_name, tool_args, agent_name=agent_name)


@tool(name=PROBE, type="python", description="harmless handoff test tool")
def _handoff_probe(label: str) -> str:
    return f"ran {label}"


def _agent(name, handoffs=()):
    return AgentDefinition(
        name=name,
        description="test",
        system_prompt="test",
        tools=[PROBE],
        config={},
        llm_config=LLMConfig(api_key="x", model="fake/model", max_context_tokens=None),
        handoffs=list(handoffs),
    )


class _Harness:
    """Runs scripted turns from alpha_agent, which may only hand off to beta_agent (and
    to ghost_agent, which is not registered)."""

    def __init__(self, mode, tmp_path):
        self.mode = mode
        self.tmp_path = tmp_path
        self.executor = _SpyExecutor()
        self.executor.scope = Scope()
        self.executor.permissions = {
            name: {PROBE} for name in ("alpha_agent", "beta_agent", "gamma_agent")
        }
        self.memory = LocalJsonMemoryManager()
        self.active = None

    async def run(self, *turns):
        alpha = _agent("alpha_agent", handoffs=["beta_agent", "ghost_agent"])
        if self.mode == "auto":
            ### Never finishes on its own: the last turn repeats up to the task limit.
            engine = AutomatedAgentEngine(
                _Provider(*turns), self.memory, self.executor, alpha, checkpoint_dir=self.tmp_path
            )
            events = [e async for e in engine.run_automated(objective="go", session_id="h")]
            self.active = engine.agent_definition.name
            return events

        ### Real session handoff logic, without its LLM/API key setup.
        session = ChatSession.__new__(ChatSession)
        session.approval_callback = None
        session.agent_definition = alpha
        session.llm_provider = _Provider(*turns, "done")
        session.memory_manager = self.memory
        session.tool_executor = self.executor
        session.agent_engine = AgentEngine(
            session.llm_provider, self.memory, self.executor, alpha
        )
        events = [e async for e in session.send_message_stream("go")]
        self.active = session.agent_definition.name
        return events

    def assert_valid_history(self):
        """Each assistant tool_call is answered, in order, right after its message."""
        messages = self.memory.get_memory()
        expected = []
        for message in messages:
            if expected:
                assert (message.role, message.tool_call_id) == ("tool", expected.pop(0))
                continue
            assert message.role != "tool"
            if message.tool_calls:
                expected = [call.id for call in message.tool_calls]
        assert expected == []


@pytest.fixture(params=["chat", "auto"])
def harness(request, monkeypatch, tmp_path):
    agent_cfg = settings._config.setdefault("agent", {})
    monkeypatch.setitem(agent_cfg, "execution_mode", "local")
    monkeypatch.setitem(agent_cfg.setdefault("automated", {}), "max_iterations_per_task", 2)
    tool_registry.register_tool(PROBE, _handoff_probe)
    for name in ("beta_agent", "gamma_agent"):
        monkeypatch.setitem(agent_registry._agents, name, _agent(name))
    return _Harness(request.param, tmp_path)


def _probe(label, call_id="p1"):
    return _Call(PROBE, call_id, label=label)


def _transfer(target, call_id="t1"):
    return _Call(f"transfer_to_{target}", call_id, reason="test")


def _changes(events):
    return [e.new_agent_name for e in events if isinstance(e, AgentChange)]


def _results(events):
    return [e.result for e in events if isinstance(e, ToolResultEvent)]


@pytest.mark.asyncio
async def test_allowed_handoff_works(harness):
    events = await harness.run([_transfer("beta_agent")], [_probe("own")])

    assert _changes(events) == ["beta_agent"]
    assert harness.active == "beta_agent"
    assert set(harness.executor.calls) == {("beta_agent", "own")}
    harness.assert_valid_history()


@pytest.mark.asyncio
async def test_calls_after_handoff_are_skipped(harness):
    events = await harness.run(
        [
            _transfer("beta_agent"),
            _probe("smuggled", "p1"),
            _transfer("gamma_agent", "t2"),
            _probe("smuggled", "p2"),
        ],
        [_probe("own")],
    )

    assert _changes(events) == ["beta_agent"]
    assert harness.active == "beta_agent"
    ### Nothing smuggled ran, under any identity; the new agent's own call did.
    assert set(harness.executor.calls) == {("beta_agent", "own")}
    assert len([r for r in _results(events) if r.startswith("SKIPPED")]) == 3
    harness.assert_valid_history()


@pytest.mark.asyncio
async def test_calls_before_handoff_keep_original_identity(harness):
    await harness.run([_probe("before"), _transfer("beta_agent")], [_probe("own")])

    assert harness.executor.calls[0] == ("alpha_agent", "before")
    assert set(harness.executor.calls[1:]) == {("beta_agent", "own")}
    harness.assert_valid_history()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target",
    [
        "gamma_agent",  # registered, but not in alpha's handoffs
        "ghost_agent",  # in alpha's handoffs, but not registered
        "nobody",  # neither
    ],
)
async def test_invalid_target_is_rejected(harness, target):
    events = await harness.run([_transfer(target), _probe("same_batch")], [_probe("next_turn")])

    assert _changes(events) == []
    assert harness.active == "alpha_agent"
    assert _results(events)[0].startswith("HANDOFF DENIED")
    assert "Allowed targets: beta_agent." in _results(events)[0]
    ### The batch goes on, still as the original agent.
    assert set(harness.executor.calls) == {
        ("alpha_agent", "same_batch"),
        ("alpha_agent", "next_turn"),
    }
    harness.assert_valid_history()
