"""`scan` tool: a reconnaissance-only nmap wrapper for the recon agent.

This is a `cli` tool. The builder runs IN PROCESS and returns a single command
STRING that the driver then executes (local: via a shell; docker: in the executor
container). Because a `cli` tool's return value is handed to a shell, NOTHING that
the LLM supplies may reach that string unvalidated:

- `target`   : must be a single, well-formed IP / CIDR / hostname token. Any shell
               metacharacter, whitespace or extra token is rejected. Scope MEMBERSHIP
               is enforced centrally (ToolExecutor._validate_scope); this tool only
               guarantees the token is syntactically a host and injection-free.
- `profile`  : a closed enum that maps to a FIXED list of nmap flags. No free-form flags.
- `ports`    : digits, commas and ranges only (or the sentinel "all" -> -p-).
- `scripts`  : only names from ALLOWED_SCRIPTS, every one tagged "safe" by nmap and
               verified NOT to execute commands on the target. No `--script-args` is
               ever constructible, so NSE command-execution vectors (e.g.
               distcc-cve2004-2687 ... cmd=id) are impossible by construction.

On any invalid input the builder RAISES ValueError (it never returns an error string,
which a shell would try to run). The driver turns the exception into a message for the
model and nothing is executed.
"""

import ipaddress
import re
import shlex
from typing import List, Literal, Optional

from exodus.core.decorators import tool

### The ONE vetted script set used everywhere in this tool (both the `default_scripts`
### profile and the `scripts` param draw from here). Every entry is tagged "safe" by
### nmap (never "intrusive"/"exploit"/"vuln") and performs detection only — it does not
### execute commands on the target.
ALLOWED_SCRIPTS = frozenset(
    {
        "http-title",
        "http-headers",
        "ssl-cert",
        "ssh-hostkey",
        "smb-os-discovery",
        "ftp-anon",
        "banner",
    }
)

### Scan technique bundles. Closed set; values are FIXED flag lists (never port flags,
### never --script: ports and scripts are handled separately so there is one source of
### truth for each).
_PROFILES = {
    "quick": ["-T4", "--open", "-Pn", "-n"],
    "service_version": ["-sV", "-Pn", "-n"],
    "default_scripts": ["-sV", "-Pn", "-n"],
    "udp_top": ["-sU", "--top-ports", "100", "-Pn", "-n"],
}

_PORTS_RE = re.compile(r"^\d{1,5}(?:-\d{1,5})?(?:,\d{1,5}(?:-\d{1,5})?)*$")
_HOSTNAME_RE = re.compile(
    r"^(?=.{1,253}$)(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)*"
    r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?$"
)


def _validate_target(target: str) -> str:
    """Return a single, injection-free host token (IP / CIDR / hostname) or raise."""
    if not isinstance(target, str):
        raise ValueError("scan: 'target' must be a string.")
    t = target.strip()
    if not t or len(t.split()) != 1:
        raise ValueError("scan: 'target' must be a single host token (no spaces).")
    ### IP or CIDR?
    try:
        ipaddress.ip_network(t, strict=False)
        return t
    except ValueError:
        pass
    ### Otherwise a hostname. The regex admits only DNS-legal characters, so shell
    ### metacharacters (; | & ` $ ( ) > < etc.) can never pass.
    if _HOSTNAME_RE.match(t):
        return t
    raise ValueError(
        f"scan: 'target' {target!r} is not a valid IP, CIDR or hostname. "
        f"Free-form shell strings are not allowed."
    )


def _validate_ports(ports: str) -> str:
    """Return the validated -p value, or '-' for the 'all' sentinel; raise otherwise."""
    p = ports.strip()
    if p == "all":
        return "-"
    if not _PORTS_RE.match(p):
        raise ValueError(
            f"scan: 'ports' {ports!r} is invalid. Use 'all', a list and/or ranges "
            f"like '22,80,443' or '1-1000'."
        )
    for chunk in p.split(","):
        bounds = chunk.split("-")
        nums = [int(b) for b in bounds]
        if any(not (1 <= n <= 65535) for n in nums):
            raise ValueError(f"scan: 'ports' {ports!r} has a value outside 1-65535.")
        if len(nums) == 2 and nums[0] > nums[1]:
            raise ValueError(f"scan: 'ports' {ports!r} has a descending range.")
    return p


def _resolve_scripts(profile: str, scripts: Optional[List[str]]) -> List[str]:
    """Union of the profile's implied scripts and the explicit `scripts`, all vetted."""
    chosen = set(ALLOWED_SCRIPTS) if profile == "default_scripts" else set()
    if scripts:
        if not isinstance(scripts, list):
            raise ValueError("scan: 'scripts' must be a list of allowed script names.")
        for name in scripts:
            if name not in ALLOWED_SCRIPTS:
                raise ValueError(
                    f"scan: script {name!r} is not allowed. Only vetted detection "
                    f"scripts may be used: {', '.join(sorted(ALLOWED_SCRIPTS))}. "
                    f"Exploit/intrusive scripts and --script-args are forbidden."
                )
            chosen.add(name)
    return sorted(chosen)


@tool(
    name="scan",
    type="cli",
    description=(
        "Reconnaissance-only network scanner (nmap). Detects open ports, service "
        "versions and runs a fixed set of SAFE detection NSE scripts. It CANNOT run "
        "exploits, open interactive sessions/shells, connect to services, or run "
        "arbitrary nmap scripts/args. Parameters: target (one IP/CIDR/hostname), "
        "profile (quick|service_version|default_scripts|udp_top), ports (e.g. 'all', "
        "'22,80,443', '1-1000'), scripts (subset of the allowed detection scripts). "
        "No free-form shell input is accepted."
    ),
)
def scan(
    target: str,
    profile: Literal["quick", "service_version", "default_scripts", "udp_top"] = "service_version",
    ports: Optional[str] = None,
    scripts: Optional[List[str]] = None,
) -> str:
    """Build a safe nmap command string from structured, validated parameters."""
    if profile not in _PROFILES:
        raise ValueError(
            f"scan: unknown profile {profile!r}. Valid: {', '.join(_PROFILES)}."
        )

    host = _validate_target(target)
    flags = list(_PROFILES[profile])
    selected_scripts = _resolve_scripts(profile, scripts)

    port_tokens: List[str] = []
    if ports is not None:
        if profile == "udp_top":
            raise ValueError(
                "scan: profile 'udp_top' manages its own ports (--top-ports); do not "
                "pass 'ports' with it."
            )
        port_tokens = ["-p", _validate_ports(ports)]

    script_tokens: List[str] = []
    if selected_scripts:
        script_tokens = ["--script", ",".join(selected_scripts)]

    ### Every token here is either a fixed constant from our tables or a value that
    ### passed a strict whitelist. shlex.quote is belt-and-suspenders.
    tokens = ["nmap"] + flags + port_tokens + script_tokens + [host]
    return " ".join(shlex.quote(t) for t in tokens)
