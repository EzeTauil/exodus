"""Agent -> tool permission matrix enforced by the Tool Gateway (ToolExecutor.execute).

This matrix is the CEILING of what each agent can run. An agent's TOML `tools` list and
the `--tools` CLI flag only choose what is OFFERED to the LLM; neither can grant a tool
that is not listed here. To give an agent a new tool, edit this matrix.

Everything not listed is denied. Handoffs (transfer_to_*) are not tools: the engines
handle them before reaching the executor, so they do not belong here.
"""

from collections.abc import Mapping, Set
from types import MappingProxyType
from typing import Any

AGENT_TOOL_PERMISSIONS: Mapping[str, Set[str]] = MappingProxyType(
    {
        "triage_agent": frozenset(),
        "recon_agent": frozenset({"shell", "wait"}),
        "exploit_agent": frozenset({"shell", "wait"}),
        "web_exploit_agent": frozenset({"shell", "wait"}),
        "privesc_agent": frozenset({"shell", "wait"}),
        "assistant_agent": frozenset({"shell", "wait"}),
        ### Fallback agent of the interactive session (exodus/cli/session.py): no tools.
        "DefaultChatAgent": frozenset(),
    }
)


class ToolPermissionDenied(Exception):
    """Raised when an agent requests a tool that the permission matrix does not grant.

    Deliberately NOT a ScopeViolation: it must never trigger the scope approval or
    escalation flows.
    """

    def __init__(self, agent_name: Any, tool_name: Any):
        self.agent_name = agent_name
        self.tool_name = tool_name
        super().__init__(
            f"PERMISSION DENIED: agent '{agent_name}' is not allowed to use tool "
            f"'{tool_name}'. The tool was NOT executed."
        )


def is_tool_allowed(permissions: Any, agent_name: Any, tool_name: Any) -> bool:
    """Deny by default: True only if a well-formed matrix explicitly grants the tool."""
    if not isinstance(permissions, Mapping):
        return False
    if not isinstance(agent_name, str) or not isinstance(tool_name, str):
        return False
    allowed = permissions.get(agent_name)
    ### Must be a real set: `in` on a plain string would match substrings.
    return isinstance(allowed, Set) and tool_name in allowed
