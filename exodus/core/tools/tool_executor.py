import sys

from exodus.core.registries import tool_registry
from exodus.core.tools.drivers.docker_executor_driver import DockerExecutorDriver
from exodus.core.tools.drivers.local_executor_driver import LocalExecutorDriver
from exodus.settings import settings


class ToolExecutor:
    def __init__(self):
        ### Default execution mode is "docker" (isolated). "local" must be chosen explicitly.
        self.execution_mode = settings.get("agent.execution_mode", "docker")
        self.tool_registry = tool_registry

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

    async def execute(self, tool_name: str, tool_args: dict):
        try:
            tool_function = self.tool_registry.get_tool(tool_name)
            tool_type = getattr(tool_function, "tool_type", "python")

            return await self.driver.execute(
                tool_type=tool_type, tool_function=tool_function, **tool_args
            )
        except Exception as e:
            raise ValueError(f"Failed to execute tool {tool_name}: {e}")
