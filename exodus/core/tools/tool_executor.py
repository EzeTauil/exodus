import sys

from exodus.core.registries import tool_registry
from exodus.core.scope import Scope, ScopeViolation, extract_targets
from exodus.core.tools.drivers.docker_executor_driver import DockerExecutorDriver
from exodus.core.tools.drivers.local_executor_driver import LocalExecutorDriver
from exodus.core.tools.permissions import (
    AGENT_TOOL_PERMISSIONS,
    ToolPermissionDenied,
    is_tool_allowed,
)
from exodus.logs import logger
from exodus.settings import settings


class ToolExecutor:
    def __init__(self):
        ### Default execution mode is "docker" (isolated). "local" must be chosen explicitly.
        self.execution_mode = settings.get("agent.execution_mode", "docker")
        self.tool_registry = tool_registry

        ### Tool Gateway: agent -> tools matrix (deny by default).
        self.permissions = AGENT_TOOL_PERMISSIONS

        ### Scope enforcement (allow-list). Mutable at runtime (session scope).
        self.scope = Scope.from_settings(settings)

        if self.execution_mode in ["local", "python"]:
            self._warn_local_execution()
            self.driver = LocalExecutorDriver()
        elif self.execution_mode == "docker":
            self.driver = DockerExecutorDriver()
        else:
            raise ValueError(f"Invalid execution mode: {self.execution_mode}")

    @staticmethod
    def _warn_local_execution() -> None:
        """Print a loud, level-independent warning when running without isolation.

        Uses stderr directly (not the logger) so the warning is visible even when
        the logging level hides WARNING messages (default logging.level is ERROR).
        """
        banner = (
            "\n"
            "!!! ======================================================================= !!!\n"
            "!!!  WARNING: EXODUS execution_mode = 'local' (NO ISOLATION)                 !!!\n"
            "!!!  Offensive commands run DIRECTLY ON THIS HOST, with your user,           !!!\n"
            "!!!  your network and your credentials. There is NO sandbox.                 !!!\n"
            "!!!  Use execution_mode = 'docker' for isolated execution.                   !!!\n"
            "!!! ======================================================================= !!!\n"
        )
        print(banner, file=sys.stderr, flush=True)

    def _check_permission(self, agent_name: str, tool_name: str) -> None:
        """Tool Gateway: raise ToolPermissionDenied unless the matrix grants the tool."""
        if not is_tool_allowed(self.permissions, agent_name, tool_name):
            logger.warning(f"Permission denied: agent '{agent_name}' requested tool '{tool_name}'")
            raise ToolPermissionDenied(agent_name, tool_name)

    def _validate_scope(self, tool_name: str, tool_args: dict) -> None:
        """Enforce the scope allow-list BEFORE execution.

        Extracts candidate targets from the tool's string arguments and raises
        ScopeViolation if any is out of scope. Raised BEFORE the execution try/except
        so callers (engines) can catch ScopeViolation distinctly from tool errors.
        """
        if not self.scope.is_enabled():
            return

        text = " ".join(
            str(v) for v in (tool_args or {}).values() if isinstance(v, (str, int, float))
        )
        for target in extract_targets(text):
            if not self.scope.is_in_scope(target):
                logger.warning(
                    f"Scope violation: tool '{tool_name}' targets out-of-scope '{target}'"
                )
                raise ScopeViolation(target, tool_name=tool_name)

    async def execute(self, tool_name: str, tool_args: dict, *, agent_name: str):
        ### agent_name is the identity of the ACTIVE agent. Callers must take it from the
        ### AgentDefinition, never from LLM-controlled data (e.g. tool_args). It is not
        ### forwarded to the driver.
        ### Permission goes BEFORE scope, so a forbidden tool can never trigger a scope
        ### approval. Both are raised outside the try so callers can tell them apart.
        self._check_permission(agent_name, tool_name)
        ### Scope is validated in code, before any execution (also covers
        ### post-handoff and post-replanning since all tools pass through here).
        self._validate_scope(tool_name, tool_args)
        try:
            tool_function = self.tool_registry.get_tool(tool_name)
            tool_type = getattr(tool_function, "tool_type", "python")

            return await self.driver.execute(
                tool_type=tool_type, tool_function=tool_function, **tool_args
            )
        except Exception as e:
            raise ValueError(f"Failed to execute tool {tool_name}: {e}")
