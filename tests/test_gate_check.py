"""Tests for the Publishable-Paper v2 loop automation (gate_check + gemini_consult + subagents)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_gate_check_status_json():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "gate_check.py"), "status", "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    reports = json.loads(proc.stdout)
    assert [r["gate"] for r in reports] == ["G0", "G1", "G2", "G3", "G4", "G5"]
    for rep in reports:
        split_checks = [c for c in rep["checks"] if c["name"] == "holdout_split_integrity"]
        assert len(split_checks) == 1
        assert split_checks[0]["ok"] is True


def test_gate_check_packet_external_path(tmp_path):
    pkt = tmp_path / "G0_test_packet.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "gate_check.py"),
            "packet",
            "G0",
            "--member",
            "parth",
            "--out",
            str(pkt),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "wrote" in proc.stdout
    content = pkt.read_text(encoding="utf-8")
    assert "Gate G0 Checkpoint Packet" in content
    assert "Antigravity Review Prompt" in content


def test_gemini_consult_emit_bundle(tmp_path):
    bundle = tmp_path / "bundle.md"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "gemini_consult.py"),
            "--mode",
            "c3-lab",
            "--files",
            "CLAUDE.md",
            "--prompt",
            "Audit C3 forced commit fallback",
            "--emit-bundle",
            "--out",
            str(bundle),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    txt = bundle.read_text(encoding="utf-8")
    assert "Audit C3 forced commit fallback" in txt
    assert "CLAUDE.md" in txt


def test_stop_hook_ignores_recursive_active_flag():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "gemini_consult.py"), "--stop-hook"],
        input=json.dumps({"stop_hook_active": True}),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == ""


def test_claude_subagents_and_commands_present():
    agents_dir = ROOT / ".claude" / "agents"
    cmds_dir = ROOT / ".claude" / "commands"
    expected_agents = {
        "code-implementer.md": "model: sonnet",
        "c3-policy-lab.md": "model: opus",
        "stat-verifier.md": "model: opus",
        "experiment-runner.md": "model: sonnet",
        "gemini-reviewer.md": "model: sonnet",
        "paper-writer.md": "model: sonnet",
        "bus-coordinator.md": "model: sonnet",
    }
    expected_cmds = {
        "loop-step.md",
        "gate-packet.md",
        "sync-team.md",
        "gemini-critique.md",
    }
    present_agents = {p.name: p.read_text(encoding="utf-8") for p in agents_dir.glob("*.md")}
    assert set(expected_agents).issubset(present_agents)
    for fname, model_tag in expected_agents.items():
        assert model_tag in present_agents[fname], f"{fname} missing {model_tag}"
    assert expected_cmds.issubset({p.name for p in cmds_dir.glob("*.md")})

    settings = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert "Stop" in settings["hooks"]
