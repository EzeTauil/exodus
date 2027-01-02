"""Tests for scope enforcement (#2a): Scope model, target extraction, the
ToolExecutor hook, and the engine behaviours (chat BLOCKED, auto ESCALATE).

The negative/engine tests need NO docker: an out-of-scope target is blocked BEFORE
the execution driver is ever reached, so no container/LLM is required.
"""

import json

import pytest

from exodus.core.models.agent import AgentDefinition
from exodus.core.models.events import AutomatedEvent, ToolResultEvent
from exodus.core.models.llm import LLMConfig, LLMProvider, LLMProviderResponse
from exodus.core.scope import Scope, ScopeViolation, extract_targets


# --------------------------------------------------------------------------- #
# Unit: extract_targets
# --------------------------------------------------------------------------- #
def test_extract_ipv4_from_command():
    assert extract_targets("nmap -p- --open 10.10.10.5") == ["10.10.10.5"]


def test_extract_url_host_and_ignores_wordlist_path():
    targets = extract_targets(
        "gobuster dir -u http://10.10.10.5:8080 -w /usr/share/wordlists/dirb/common.txt"
    )
    assert "10.10.10.5:8080" in targets
    ### The wordlist path / filename must NOT be treated as a target.
    assert not any("common" in t for t in targets)
    assert not any("wordlists" in t for t in targets)


def test_extract_domain_but_not_filenames():
    targets = extract_targets("curl http://target.example.com/report.md && cat linpeas.sh")
    assert "target.example.com" in targets
    assert "report.md" not in targets
    assert "linpeas.sh" not in targets


def test_extract_ignores_localhost():
    assert extract_targets("curl http://127.0.0.1:8000 ; nc localhost 4444") == []


# --------------------------------------------------------------------------- #
# Unit: Scope.is_in_scope
# --------------------------------------------------------------------------- #
def test_ip_in_and_out_of_cidr():
    s = Scope(allow=["10.10.10.0/24"])
    assert s.is_in_scope("10.10.10.5") is True
    assert s.is_in_scope("10.10.11.5") is False


def test_domain_and_subdomain():
    s = Scope(allow=["example.com"])
    assert s.is_in_scope("example.com") is True
    assert s.is_in_scope("api.example.com") is True
    assert s.is_in_scope("evil.com") is False
    assert s.is_in_scope("notexample.com") is False


def test_ports_optional():
    s = Scope(allow=["10.0.0.5"], ports=[80, 443])
    assert s.is_in_scope("10.0.0.5") is True          # no port -> ignored
    assert s.is_in_scope("10.0.0.5:80") is True
    assert s.is_in_scope("10.0.0.5:22") is False


def test_localhost_always_in_scope():
    s = Scope(allow=["10.0.0.0/24"])
    assert s.is_in_scope("127.0.0.1") is True
    assert s.is_in_scope("localhost") is True


def test_deny_wins_over_allow():
    s = Scope(allow=["10.10.10.0/24"], deny=["10.10.10.1"])
    assert s.is_in_scope("10.10.10.5") is True
    assert s.is_in_scope("10.10.10.1") is False


def test_disabled_when_empty_allows_everything():
    s = Scope()
    assert s.is_enabled() is False
    assert s.is_in_scope("1.2.3.4") is True


def test_enforce_empty_allowlist_denies_all():
    s = Scope(enforce=True)
    assert s.is_enabled() is True
    assert s.is_in_scope("1.2.3.4") is False
    assert s.is_in_scope("127.0.0.1") is True  # loopback still allowed


def test_add_target_extends_scope():
    s = Scope(allow=["10.0.0.0/24"])
    assert s.is_in_scope("8.8.8.8") is False
    s.add_target("8.8.8.8")
    assert s.is_in_scope("8.8.8.8") is True


# --------------------------------------------------------------------------- #
# Unit: ToolExecutor hook raises ScopeViolation before executing
# --------------------------------------------------------------------------- #
@pytest.fixture
def local_executor():
    """A ToolExecutor forced to 'local' with a known scope (no docker needed)."""
    from exodus.core.registries import tool_registry
    from exodus.core.tools.tool_executor import ToolExecutor
    from exodus.settings import settings

    settings._config.setdefault("agent", {})["execution_mode"] = "local"
    tool_registry.load_from_plugins()
    ex = ToolExecutor()
    ex.scope = Scope(allow=["10.10.10.0/24"])
    ex.permissions = {"test_agent": {"shell"}}
    return ex


def test_validate_scope_raises_out_of_scope(local_executor):
    with pytest.raises(ScopeViolation) as exc:
        local_executor._validate_scope(
            "shell", {"action": "create", "session_name": "s", "command": "nmap 45.33.32.156"}
        )
    assert exc.value.target == "45.33.32.156"


def test_validate_scope_passes_in_scope(local_executor):
    ### Must NOT raise for an in-scope target.
    local_executor._validate_scope(
        "shell", {"command": "nmap -p- 10.10.10.5", "session_name": "s"}
    )


@pytest.mark.asyncio
async def test_execute_raises_scope_violation(local_executor):
    with pytest.raises(ScopeViolation):
        await local_executor.execute(
            "shell", {"command": "curl http://8.8.8.8"}, agent_name="test_agent"
        )


# --------------------------------------------------------------------------- #
# Fake LLM provider for engine tests (no network, no docker)
# --------------------------------------------------------------------------- #
class _FakeFunction:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, name, arguments, call_id="call_1"):
        self.function = _FakeFunction(name, arguments)
        self.id = call_id
        self.type = "function"


class _FakeResponse(LLMProviderResponse):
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


class FakeProvider(LLMProvider):
    """Returns scripted responses. `scripts` is a list of (content, tool_calls) used
    turn by turn via rebuild_response. `plan_json` is returned for structured planning."""

    def __init__(self, scripts, plan_json=None):
        super().__init__(LLMConfig(api_key="x", model="fake/model"))
        self._scripts = scripts
        self._turn = 0
        self._plan_json = plan_json

    async def generate(self, messages, tools_schema=None, output_schema=None, **kwargs):
        if output_schema is not None and getattr(output_schema, "__name__", "") == "LLMGeneratedPlan":
            return _FakeResponse(content=self._plan_json)
        return _FakeResponse(content="{}")

    async def generate_stream(self, messages, tools_schema=None, output_schema=None, **kwargs):
        return
        yield  # pragma: no cover  (makes this an async generator that yields nothing)

    def rebuild_response(self, chunks):
        idx = min(self._turn, len(self._scripts) - 1)
        self._turn += 1
        content, tool_calls = self._scripts[idx]
        return _FakeResponse(content=content, tool_calls=tool_calls)

    def count_tokens(self, messages):
        return 0

    async def close(self):
        pass


def _agent_def():
    return AgentDefinition(
        name="exploit_agent",  # must be granted `shell` by the real permission matrix
        description="test",
        system_prompt="You are a test agent.",
        tools=["shell"],
        config={"max_iterations": 10},
        llm_config=LLMConfig(api_key="x", model="fake/model", max_context_tokens=None),
        handoffs=[],
    )


def _tool_executor_in_scope():
    from exodus.core.registries import tool_registry
    from exodus.core.tools.tool_executor import ToolExecutor
    from exodus.settings import settings

    settings._config.setdefault("agent", {})["execution_mode"] = "local"
    tool_registry.load_from_plugins()
    ex = ToolExecutor()
    ex.scope = Scope(allow=["10.10.10.0/24"])
    return ex


# --------------------------------------------------------------------------- #
# Engine negative test: chat -> BLOCKED tool result, session not cut
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_chat_blocks_out_of_scope():
    from exodus.agent_engine import AgentEngine
    from exodus.core.memory.local_json_memory import LocalJsonMemoryManager

    out_of_scope_args = json.dumps(
        {"action": "create", "session_name": "s", "command": "nmap -p- 45.33.32.156"}
    )
    provider = FakeProvider(
        scripts=[
            ("", [_FakeToolCall("shell", out_of_scope_args)]),  # turn 0: out-of-scope tool call
            ("All done.", None),                                # turn 1: finish
        ]
    )
    engine = AgentEngine(
        llm_provider=provider,
        memory_manager=LocalJsonMemoryManager(),
        tool_executor=_tool_executor_in_scope(),
        agent_definition=_agent_def(),
    )

    events = [e async for e in engine.run_loop("scan 45.33.32.156")]

    blocked = [
        e for e in events if isinstance(e, ToolResultEvent) and "BLOCKED" in e.result
    ]
    assert blocked, "expected a BLOCKED tool result"
    assert "45.33.32.156" in blocked[0].result
    ### Session kept going and finished normally: a later assistant message exists.
    ### (FakeProvider returns the final content via rebuild_response, not as streamed
    ### deltas, so we assert on memory rather than on a yielded text event.)
    msgs = engine.memory_manager.get_memory()
    assert any(
        m.role == "assistant" and m.content and "done" in m.content.lower() for m in msgs
    )


# --------------------------------------------------------------------------- #
# Engine negative test: auto -> ESCALATE + checkpoint, nothing executed
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_auto_escalates_out_of_scope(tmp_path):
    from exodus.core.memory.local_json_memory import LocalJsonMemoryManager
    from exodus.engines.automated.engine import AutomatedAgentEngine

    plan_json = json.dumps(
        {
            "goal": "scan target",
            "context": "",
            "tasks": [
                {
                    "id": "task_1",
                    "description": "scan the target",
                    "success_criteria": "ports found",
                    "dependencies": [],
                    "max_attempts": 3,
                }
            ],
        }
    )
    out_of_scope_args = json.dumps(
        {"action": "create", "session_name": "s", "command": "nmap -p- 45.33.32.156"}
    )
    provider = FakeProvider(
        scripts=[("", [_FakeToolCall("shell", out_of_scope_args)])],
        plan_json=plan_json,
    )
    engine = AutomatedAgentEngine(
        llm_provider=provider,
        memory_manager=LocalJsonMemoryManager(),
        tool_executor=_tool_executor_in_scope(),
        agent_definition=_agent_def(),
        checkpoint_dir=tmp_path,
    )

    events = [
        e
        async for e in engine.run_automated(objective="scan 45.33.32.156", session_id="neg_test")
    ]

    escalations = [
        e
        for e in events
        if isinstance(e, AutomatedEvent) and e.event_type == "escalation_requested"
    ]
    assert escalations, "expected an escalation_requested event"
    assert escalations[0].data.get("target") == "45.33.32.156"
    assert escalations[0].data.get("scope_violation") is True
    ### Nothing was actually executed: no ToolResultEvent with command output.
    assert not [e for e in events if isinstance(e, ToolResultEvent)]
    ### Checkpoint was saved for resume.
    assert (tmp_path / "plan_neg_test.json").exists()


# --------------------------------------------------------------------------- #
# #2b: interactive approval in chat
# --------------------------------------------------------------------------- #
from exodus.core.decorators import tool as _tool_dec  # noqa: E402

_PROBE_CALLS = {"n": 0}


@_tool_dec(name="probe", type="python", description="test probe tool")
def _probe(target: str) -> str:
    _PROBE_CALLS["n"] += 1
    return f"probed {target}"


def _tool_executor_with_probe():
    from exodus.core.registries import tool_registry
    from exodus.core.tools.tool_executor import ToolExecutor
    from exodus.settings import settings

    settings._config.setdefault("agent", {})["execution_mode"] = "local"
    tool_registry.register_tool("probe", _probe)
    ex = ToolExecutor()
    ex.scope = Scope(allow=["10.10.10.0/24"])
    ex.permissions = {"recon_agent": {"probe"}}
    return ex


def _agent_def_probe():
    return AgentDefinition(
        name="recon_agent",
        description="test",
        system_prompt="You are a test agent.",
        tools=["probe"],
        config={"max_iterations": 10},
        llm_config=LLMConfig(api_key="x", model="fake/model", max_context_tokens=None),
        handoffs=[],
    )


@pytest.mark.asyncio
async def test_chat_approval_yes_executes_once():
    from exodus.agent_engine import AgentEngine
    from exodus.core.memory.local_json_memory import LocalJsonMemoryManager

    _PROBE_CALLS["n"] = 0
    asked = {"n": 0}

    def approve(target, name, args):
        asked["n"] += 1
        return True

    args = json.dumps({"target": "8.8.8.8"})
    provider = FakeProvider(scripts=[("", [_FakeToolCall("probe", args)]), ("done", None)])
    tx = _tool_executor_with_probe()
    engine = AgentEngine(
        provider, LocalJsonMemoryManager(), tx, _agent_def_probe(), approval_callback=approve
    )

    events = [e async for e in engine.run_loop("probe 8.8.8.8")]
    results = [e for e in events if isinstance(e, ToolResultEvent)]

    assert asked["n"] == 1                       # asked once
    assert _PROBE_CALLS["n"] == 1                 # executed exactly once (no double run)
    assert results and "probed 8.8.8.8" in results[0].result
    assert tx.scope.is_in_scope("8.8.8.8") is True  # added to session scope


@pytest.mark.asyncio
async def test_chat_approval_no_blocks():
    from exodus.agent_engine import AgentEngine
    from exodus.core.memory.local_json_memory import LocalJsonMemoryManager

    _PROBE_CALLS["n"] = 0

    def deny(target, name, args):
        return False

    args = json.dumps({"target": "8.8.8.8"})
    provider = FakeProvider(scripts=[("", [_FakeToolCall("probe", args)]), ("done", None)])
    engine = AgentEngine(
        provider, LocalJsonMemoryManager(), _tool_executor_with_probe(),
        _agent_def_probe(), approval_callback=deny,
    )

    events = [e async for e in engine.run_loop("probe 8.8.8.8")]
    results = [e for e in events if isinstance(e, ToolResultEvent)]

    assert _PROBE_CALLS["n"] == 0                 # never executed
    assert results and "BLOCKED" in results[0].result


@pytest.mark.asyncio
async def test_chat_approved_target_not_reprompted():
    from exodus.agent_engine import AgentEngine
    from exodus.core.memory.local_json_memory import LocalJsonMemoryManager

    _PROBE_CALLS["n"] = 0
    asked = {"n": 0}

    def approve(target, name, args):
        asked["n"] += 1
        return True

    args = json.dumps({"target": "8.8.8.8"})
    provider = FakeProvider(
        scripts=[
            ("", [_FakeToolCall("probe", args, "c1")]),  # out-of-scope -> prompt + approve
            ("", [_FakeToolCall("probe", args, "c2")]),  # same target -> already in scope
            ("done", None),
        ]
    )
    engine = AgentEngine(
        provider, LocalJsonMemoryManager(), _tool_executor_with_probe(),
        _agent_def_probe(), approval_callback=approve,
    )

    _ = [e async for e in engine.run_loop("probe twice")]

    assert asked["n"] == 1        # prompted only on the first occurrence
    assert _PROBE_CALLS["n"] == 2  # both calls executed


def test_confirm_scope_returns_false_without_tty(monkeypatch):
    from exodus.cli import display

    class _NoTTY:
        def isatty(self):
            return False

    monkeypatch.setattr(display.sys, "stdin", _NoTTY())
    assert display.confirm_scope("1.2.3.4", "shell", {"command": "nmap 1.2.3.4"}) is False


# --------------------------------------------------------------------------- #
# #7: avg_score + iteration-limit semantics
# --------------------------------------------------------------------------- #
def test_avg_score_is_mean_of_completed_scores():
    from exodus.core.models.plan import Plan, Task, TaskStatus

    plan = Plan(goal="g", tasks=[
        Task(id="t1", description="d", status=TaskStatus.COMPLETED, score=0.8),
        Task(id="t2", description="d", status=TaskStatus.COMPLETED, score=0.4),
        Task(id="t3", description="d", status=TaskStatus.FAILED, score=0.0),
        Task(id="t4", description="d", status=TaskStatus.PENDING),
    ])
    summary = plan.get_progress_summary()
    assert summary["completed"] == 2
    assert abs(summary["avg_score"] - 0.6) < 1e-9   # real mean, not 1.0
    assert summary["avg_score"] != 1


def test_avg_score_no_completed_tasks_is_zero_no_crash():
    from exodus.core.models.plan import Plan, Task, TaskStatus

    assert Plan(goal="g").get_progress_summary()["avg_score"] == 0.0
    all_zero = Plan(goal="g", tasks=[
        Task(id="z", description="d", status=TaskStatus.COMPLETED, score=0.0)
    ])
    assert all_zero.get_progress_summary()["avg_score"] == 0.0


@pytest.mark.asyncio
async def test_chat_loop_stops_at_max_iterations(monkeypatch):
    from exodus.agent_engine import AgentEngine
    from exodus.core.memory.local_json_memory import LocalJsonMemoryManager
    from exodus.settings import settings

    monkeypatch.setitem(settings._config.setdefault("agent", {}), "max_iterations", 3)
    _PROBE_CALLS["n"] = 0
    args = json.dumps({"target": "10.10.10.5"})  # in scope -> always executes
    ### single-entry script -> provider always returns a tool call (never finishes)
    provider = FakeProvider(scripts=[("", [_FakeToolCall("probe", args)])])
    engine = AgentEngine(
        provider, LocalJsonMemoryManager(), _tool_executor_with_probe(), _agent_def_probe()
    )

    _ = [e async for e in engine.run_loop("loop forever")]
    ### chat budget is per user message: exactly max_iterations cycles, then stop.
    assert _PROBE_CALLS["n"] == 3


@pytest.mark.asyncio
async def test_auto_per_task_limit_uses_dedicated_key(monkeypatch, tmp_path):
    from exodus.engines.automated.engine import AutomatedAgentEngine
    from exodus.core.memory.local_json_memory import LocalJsonMemoryManager
    from exodus.settings import settings

    agent_cfg = settings._config.setdefault("agent", {})
    ### legacy says 99, dedicated says 2 -> the dedicated key must win (bounded run)
    monkeypatch.setitem(agent_cfg, "max_iterations", 99)
    monkeypatch.setitem(agent_cfg.setdefault("automated", {}), "max_iterations_per_task", 2)

    plan_json = json.dumps({"goal": "scan", "context": "", "tasks": [
        {"id": "task_1", "description": "scan", "success_criteria": "ok",
         "dependencies": [], "max_attempts": 3}]})
    args = json.dumps({"target": "10.10.10.5"})  # in scope -> executes, never completes
    _PROBE_CALLS["n"] = 0
    provider = FakeProvider(scripts=[("", [_FakeToolCall("probe", args)])], plan_json=plan_json)
    engine = AutomatedAgentEngine(
        provider, LocalJsonMemoryManager(), _tool_executor_with_probe(),
        _agent_def_probe(), checkpoint_dir=tmp_path,
    )

    _ = [e async for e in engine.run_automated(objective="scan", session_id="lim")]
    ### Bounded by per-task=2 (~3 executions); legacy 99 would run ~100 times.
    assert 2 <= _PROBE_CALLS["n"] <= 5


# --------------------------------------------------------------------------- #
# #8: retry wrapper (transient vs permanent) + malformed/invalid tool args
# --------------------------------------------------------------------------- #
import litellm  # noqa: E402
from exodus.core.providers.retry import call_with_retry  # noqa: E402


@pytest.mark.asyncio
async def test_retry_transient_then_success():
    slept = []

    async def fake_sleep(d):
        slept.append(d)

    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] <= 2:
            raise litellm.RateLimitError("rate", "prov", "model")
        return "ok"

    res = await call_with_retry(flaky, retries=3, base_delay=0.01,
                                sleep=fake_sleep, rng=lambda: 0.5)
    assert res == "ok"
    assert calls["n"] == 3        # 1 try + 2 retries
    assert len(slept) == 2        # backed off before each retry
    assert slept[1] >= slept[0]   # exponential growth


@pytest.mark.asyncio
async def test_retry_permanent_fails_fast():
    slept = []

    async def fake_sleep(d):
        slept.append(d)

    calls = {"n": 0}

    async def perm():
        calls["n"] += 1
        raise litellm.AuthenticationError("bad key", "prov", "model")

    with pytest.raises(litellm.AuthenticationError):
        await call_with_retry(perm, retries=3, base_delay=0.01, sleep=fake_sleep)
    assert calls["n"] == 1        # never retried
    assert slept == []            # never slept


@pytest.mark.asyncio
async def test_retry_transient_exhausts_and_raises():
    slept = []

    async def fake_sleep(d):
        slept.append(d)

    async def always_429():
        raise litellm.RateLimitError("rate", "prov", "model")

    with pytest.raises(litellm.RateLimitError):
        await call_with_retry(always_429, retries=2, base_delay=0.01,
                              sleep=fake_sleep, rng=lambda: 0.0)
    assert len(slept) == 2        # slept exactly `retries` times


@pytest.mark.asyncio
async def test_malformed_args_do_not_crash_loop():
    from exodus.agent_engine import AgentEngine
    from exodus.core.memory.local_json_memory import LocalJsonMemoryManager

    _PROBE_CALLS["n"] = 0
    provider = FakeProvider(scripts=[
        ("", [_FakeToolCall("probe", "{not valid json", "cZ")]),
        ("done", None),
    ])
    mem = LocalJsonMemoryManager()
    engine = AgentEngine(provider, mem, _tool_executor_with_probe(), _agent_def_probe())

    events = [e async for e in engine.run_loop("do it")]
    results = [e for e in events if isinstance(e, ToolResultEvent)]

    assert _PROBE_CALLS["n"] == 0                       # not executed
    assert results and "could not parse" in results[0].result
    ### tool-result paired with the failing tool_call_id -> valid history
    tool_msgs = [m for m in mem.get_memory()
                 if getattr(m, "role", None) == "tool"
                 and getattr(m, "tool_call_id", None) == "cZ"]
    assert len(tool_msgs) == 1
    ### session kept going and produced the next-turn final answer
    assert any(getattr(m, "role", None) == "assistant" and "done" in (m.content or "")
               for m in mem.get_memory())


@pytest.mark.asyncio
async def test_schema_mismatch_returns_clear_error():
    from exodus.agent_engine import AgentEngine
    from exodus.core.memory.local_json_memory import LocalJsonMemoryManager

    _PROBE_CALLS["n"] = 0
    ### valid JSON but missing required 'target' -> pydantic validation fails
    provider = FakeProvider(scripts=[
        ("", [_FakeToolCall("probe", "{}", "cY")]),
        ("done", None),
    ])
    engine = AgentEngine(
        provider, LocalJsonMemoryManager(), _tool_executor_with_probe(), _agent_def_probe()
    )

    events = [e async for e in engine.run_loop("do it")]
    results = [e for e in events if isinstance(e, ToolResultEvent)]

    assert _PROBE_CALLS["n"] == 0
    assert results and "do not match its schema" in results[0].result


# --------------------------------------------------------------------------- #
# #5: context compression must not split tool_call/tool groups
# --------------------------------------------------------------------------- #
from datetime import datetime as _dt  # noqa: E402
from exodus.agent_engine import AgentEngine as _AE  # noqa: E402
from exodus.core.models.memory import Message as _Msg  # noqa: E402


def _msg(role, content="x", tool_calls=None, tool_call_id=None):
    return _Msg(role=role, content=content, timestamp=_dt.now(),
                tool_calls=tool_calls, tool_call_id=tool_call_id)


def _valid_pairing(msgs):
    """Every role=tool must have a preceding assistant whose tool_calls include its id."""
    seen = set()
    for m in msgs:
        if m.role == "assistant" and m.tool_calls:
            for tc in m.tool_calls:
                seen.add(getattr(tc, "id", None))
        if m.role == "tool" and m.tool_call_id not in seen:
            return False
    return True


def test_adjust_boundary_never_splits_tool_group():
    adj = _AE._adjust_compress_boundary
    g = [_msg("user"), _msg("assistant"),
         _msg("assistant", tool_calls=[_FakeToolCall("probe", "{}", "a"),
                                       _FakeToolCall("probe", "{}", "b")]),
         _msg("tool", tool_call_id="a"), _msg("tool", tool_call_id="b"),
         _msg("user"), _msg("assistant")]
    assert adj(g, 3) == 5   # boundary mid-group -> past all tools
    assert adj(g, 4) == 5   # several tools per assistant -> not split
    assert adj(g, 2) == 2   # on the assistant -> group kept whole, unchanged
    assert adj(g, 5) == 5   # on a user -> unchanged


def test_adjust_boundary_caps_at_len():
    adj = _AE._adjust_compress_boundary
    allt = [_msg("assistant", tool_calls=[_FakeToolCall("p", "{}", "x")]),
            _msg("tool", tool_call_id="x"), _msg("tool", tool_call_id="x")]
    assert adj(allt, 1) == 3  # all remaining are tool -> capped at len


@pytest.mark.asyncio
async def test_compression_keeps_pairing_and_reduces_tokens():
    from exodus.core.memory.local_json_memory import LocalJsonMemoryManager

    class CompProvider(LLMProvider):
        def __init__(self):
            super().__init__(LLMConfig(api_key="x", model="fake/model"))

        async def generate(self, messages, tools_schema=None, output_schema=None, **kw):
            return _CompResp("SHORT SUMMARY")

        async def generate_stream(self, *a, **k):
            return
            yield

        def rebuild_response(self, chunks):
            return _CompResp("")

        def count_tokens(self, messages):
            return sum(len(str(m.get("content") or "")) for m in messages)

        async def close(self):
            pass

    ### len=10 -> int(0.6*10)=6 lands on a role=tool (idx6) -> must advance to 8
    hist = [_msg("user", "task " + str(i) * 10) for i in range(5)]
    hist.append(_msg("assistant", "calling",
                     tool_calls=[_FakeToolCall("probe", "{}", "t1"),
                                 _FakeToolCall("probe", "{}", "t2")]))
    hist.append(_msg("tool", "res one " * 5, tool_call_id="t1"))
    hist.append(_msg("tool", "res two " * 5, tool_call_id="t2"))
    hist.append(_msg("assistant", "final " * 5))
    hist.append(_msg("user", "thanks " * 5))
    assert len(hist) == 10 and int(len(hist) * 0.6) == 6

    mem = LocalJsonMemoryManager()
    mem.replace_memory(hist)
    agent = AgentDefinition(
        name="a", description="t", system_prompt="s", tools=[],
        config={"max_iterations": 10},
        llm_config=LLMConfig(api_key="x", model="fake/model", max_context_tokens=1),
        handoffs=[],
    )
    prov = CompProvider()
    before = prov.count_tokens([m.to_openai_format() for m in mem.get_memory()])
    engine = _AE(prov, mem, _tool_executor_with_probe(), agent)
    await engine._check_and_compress_context()

    new = mem.get_memory()
    after = prov.count_tokens([m.to_openai_format() for m in new])
    assert len(new) < len(hist)                 # compression ran
    assert new[0].role == "assistant"           # the summary
    assert all(m.role != "tool" for m in new[:1]) and new[1].role != "tool"
    assert _valid_pairing(new)                  # no orphan tool
    assert {m.tool_call_id for m in new if m.role == "tool"} == set()  # split group summarized whole
    assert after < before                       # tokens reduced


class _CompResp(LLMProviderResponse):
    def __init__(self, content):
        super().__init__(response=None)
        self._c = content

    def get_content(self):
        return self._c

    def is_tool_call(self):
        return False

    def get_tool_calls(self):
        return None
