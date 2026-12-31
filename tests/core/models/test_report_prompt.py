from exodus.core.models.agent import AgentDefinition
from exodus.settings import BASE_DIR

AGENTS = sorted((BASE_DIR / "exodus" / "agents" / "single").glob("*.toml"))


def test_every_agent_gets_the_report_format():
    assert len(AGENTS) == 6
    for path in AGENTS:
        prompt = AgentDefinition.from_toml(path).system_prompt
        ### The central looks for these exact lines to capture the report.
        lines = prompt.splitlines()
        assert "# Informe de seguridad" in lines, path.name
        assert "<!-- FIN DEL INFORME -->" in lines, path.name


def test_partial_notes_do_not_go_to_the_report_file():
    for path in AGENTS:
        prompt = AgentDefinition.from_toml(path).system_prompt
        for line in prompt.splitlines():
            assert "report.md" not in line or "never in `report.md`" in line, path.name


def test_severity_scale_is_the_same_everywhere():
    prompts = BASE_DIR / "exodus" / "agents" / "prompts"
    report = (prompts / "report_format.md").read_text(encoding="utf-8")
    web = (prompts / "web_exploit_agent.md").read_text(encoding="utf-8")
    levels = ["Crítico", "Alto", "Medio", "Bajo", "Informativo"]
    positions = [report.index(f"| {level} |") for level in levels]
    assert positions == sorted(positions)
    assert " / ".join(reversed(levels)) in web
