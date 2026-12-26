try:
    import tomllib
except ImportError:
    # Fallback for older python versions if needed, though project requires >= 3.11
    import tomli as tomllib
import os
from pathlib import Path
from typing import Any, Dict

BASE_DIR = Path(__file__).resolve().parent.parent

### --- Centralized iteration-budget defaults ---------------------------------
### These are two DIFFERENT limits (not the same thing):
###  * DEFAULT_MAX_ITERATIONS: general/interactive loop budget — the max number of
###    LLM<->tool cycles spent on ONE user message (AgentEngine.run_loop, where
###    loop_count is reset per user query). Config key: `agent.max_iterations`.
###  * DEFAULT_MAX_ITERATIONS_PER_TASK: automated engine budget — the max number of
###    cycles spent on ONE plan task (loop_count is reset per task). Config key:
###    `agent.automated.max_iterations_per_task` (falls back to `agent.max_iterations`
###    for backward compatibility, then to this default).
DEFAULT_MAX_ITERATIONS = 100
DEFAULT_MAX_ITERATIONS_PER_TASK = 50

### Priority: CWD > Package Root (for dev/editable installs)
HOME_SETTINGS = Path.home() / ".exodus" / "settings.toml"
CWD_SETTINGS = Path.cwd() / "settings.toml"
PACKAGE_SETTINGS = BASE_DIR / "settings.toml"

if HOME_SETTINGS.exists():
    SETTINGS_FILE = HOME_SETTINGS
elif CWD_SETTINGS.exists():
    SETTINGS_FILE = CWD_SETTINGS
else:
    SETTINGS_FILE = PACKAGE_SETTINGS


class Settings:
    _instance = None
    _config: Dict[str, Any] = {}
    _settings_file: Path = SETTINGS_FILE

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(Settings, cls).__new__(cls)
            cls._instance._load()
        return cls._instance

    def _load(self):
        """Load settings from TOML file and environment variables."""
        if self._settings_file.exists():
            with open(self._settings_file, "rb") as f:
                try:
                    self._config = tomllib.load(f)
                except tomllib.TOMLDecodeError:
                    self._config = {}
        else:
            self._config = {}

        ### Environment variables override the TOML file (useful to keep secrets
        ### out of settings.toml). Applied after loading the TOML so env always wins.
        self._override_from_env()

    ### Maps environment variable -> dotted path in the config. Add more as needed.
    _ENV_OVERRIDES = {
        ### API key for the LLM provider. Takes priority over
        ### [llm.default_provider_config].api_key in settings.toml.
        "EXODUS_API_KEY": ("llm", "default_provider_config", "api_key"),
    }

    def _override_from_env(self) -> None:
        """Override config values from environment variables (env wins over TOML)."""
        for env_var, path in self._ENV_OVERRIDES.items():
            value = os.environ.get(env_var)
            if not value:
                continue
            node = self._config
            for key in path[:-1]:
                existing = node.get(key)
                if not isinstance(existing, dict):
                    existing = {}
                    node[key] = existing
                node = existing
            node[path[-1]] = value

    def settings_file_path(self) -> Path:
        return self._settings_file

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a setting value using dot notation (e.g., 'llm.default_model')."""
        keys = key.split(".")
        value = self._config
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default

    def __getitem__(self, item):
        return self.get(item)


settings = Settings()
