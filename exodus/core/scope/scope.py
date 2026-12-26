"""Scope enforcement (allow-list) for EXODUS.

Validates that targets (IPs/CIDRs, domains/subdomains, optional ports) touched by a
tool are authorized, in CODE and before execution — it does not rely on the LLM.

This is a GUARDRAIL, not a hard security boundary: `extract_targets` parses targets
out of free-form shell commands with conservative regexes, so an adversarial or
obfuscated command can evade it. The real blast-radius limit is the Docker container.

#2a scope: no DNS resolution and no network egress control (both deferred).
"""

import ipaddress
import re
from typing import List, Optional, Tuple

### Common file extensions that collide with ccTLDs (e.g. report.md, linpeas.sh,
### exploit.py). We drop domain-looking tokens whose last label is one of these to
### avoid treating filenames as targets.
_FILE_EXT_DENY = {
    "md", "sh", "py", "txt", "html", "htm", "php", "js", "json", "conf", "cfg",
    "log", "bak", "xml", "png", "jpg", "jpeg", "gif", "css", "csv", "yml", "yaml",
    "ini", "sql", "zip", "tar", "gz", "c", "cpp", "go", "rb", "pl", "ps1", "bat",
    "exe", "dll", "so", "out", "db", "pcap", "pem", "key", "crt", "lst", "rc",
}

_URL_RE = re.compile(r"\bhttps?://([^/\s'\"]+)", re.IGNORECASE)
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:/\d{1,2})?\b"
)
_DOMAIN_RE = re.compile(
    r"\b(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,24}\b"
)


class ScopeViolation(Exception):
    """Raised when a tool would act on a target outside the authorized scope."""

    def __init__(self, target: str, tool_name: Optional[str] = None):
        self.target = target
        self.tool_name = tool_name
        super().__init__(
            f"Target '{target}' is out of scope"
            + (f" (tool: {tool_name})" if tool_name else "")
        )


def _split_host_port(target: str) -> Tuple[str, Optional[int]]:
    """Normalize a raw target token to (host, port|None), lowercased, no scheme/path."""
    t = target.strip()
    if "://" in t:
        t = t.split("://", 1)[1]
    t = t.split("/", 1)[0]  ### drop any path/CIDR suffix for host matching
    if "@" in t:
        t = t.rsplit("@", 1)[1]  ### drop userinfo
    port: Optional[int] = None
    if t.count(":") == 1:  ### host:port (ipv6 with ports is not handled in #2a)
        host, maybe_port = t.split(":")
        if maybe_port.isdigit():
            port = int(maybe_port)
            t = host
    return t.lower(), port


def _is_loopback(host: str) -> bool:
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def extract_targets(text: str) -> List[str]:
    """Conservatively pull candidate targets (IP/CIDR/domain) out of a command string.

    Skips flags, file paths and filename-like tokens. Loopback/localhost tokens are
    intentionally NOT emitted (they are always in scope and need no approval).
    """
    if not text:
        return []

    found: List[str] = []

    ### URLs first (strongest signal): take the host[:port] part.
    for host in _URL_RE.findall(text):
        if "@" in host:
            host = host.rsplit("@", 1)[-1]
        found.append(host)

    ### Bare IPv4 / CIDR.
    for ip in _IPV4_RE.findall(text):
        found.append(ip)

    ### Bare domains, filtering out filename-like tokens.
    for dom in _DOMAIN_RE.findall(text):
        last_label = dom.rsplit(".", 1)[-1].lower()
        if last_label in _FILE_EXT_DENY:
            continue
        found.append(dom)

    ### Dedup (case-insensitive) and drop loopback/localhost tokens.
    seen = set()
    result: List[str] = []
    for tok in found:
        host, _ = _split_host_port(tok)
        if not host or _is_loopback(host):
            continue
        key = tok.lower()
        if key not in seen:
            seen.add(key)
            result.append(tok)
    return result


class Scope:
    """An allow/deny list of targets. Enforcement is active when it has any allow
    rule, or when `enforce=True` is set (which makes an empty allow-list deny-all)."""

    def __init__(self, allow=None, deny=None, ports=None, enforce: bool = False):
        self._allow_networks: List = []
        self._allow_domains: List[str] = []
        self._deny_networks: List = []
        self._deny_domains: List[str] = []
        self.ports = {int(p) for p in (ports or [])}
        self.enforce = bool(enforce)

        for entry in allow or []:
            self._add(entry, self._allow_networks, self._allow_domains)
        for entry in deny or []:
            self._add(entry, self._deny_networks, self._deny_domains)

    @staticmethod
    def _add(entry: str, networks: List, domains: List[str]) -> None:
        e = str(entry).strip().lower()
        if "://" in e:
            e = e.split("://", 1)[1]
        if not e:
            return
        ### Try an IP/CIDR first so the mask (e.g. /24) is preserved.
        try:
            networks.append(ipaddress.ip_network(e, strict=False))
            return
        except ValueError:
            pass
        ### Otherwise treat it as a domain: drop any path/userinfo/port.
        host, _ = _split_host_port(e)
        if host:
            domains.append(host)

    @classmethod
    def from_settings(cls, settings) -> "Scope":
        raw = settings.get("scope", {}) or {}
        return cls(
            allow=raw.get("allow", []) or [],
            deny=raw.get("deny", []) or [],
            ports=raw.get("ports", []) or [],
            enforce=bool(raw.get("enforce", False)),
        )

    def is_enabled(self) -> bool:
        return bool(self._allow_networks or self._allow_domains or self.enforce)

    def add_target(self, target: str) -> None:
        """Add a target to the (session) allow-list. Used by the approval flow (#2b)."""
        self._add(target, self._allow_networks, self._allow_domains)

    @staticmethod
    def _host_matches(host: str, networks: List, domains: List[str]) -> bool:
        try:
            ip = ipaddress.ip_address(host)
            return any(ip in net for net in networks)
        except ValueError:
            return any(host == d or host.endswith("." + d) for d in domains)

    def is_in_scope(self, target: str) -> bool:
        host, port = _split_host_port(target)
        if not host:
            return True
        if _is_loopback(host):
            return True
        ### Explicit deny wins over everything.
        if self._host_matches(host, self._deny_networks, self._deny_domains):
            return False
        if not self.is_enabled():
            return True
        if not self._host_matches(host, self._allow_networks, self._allow_domains):
            return False
        if self.ports and port is not None and port not in self.ports:
            return False
        return True
