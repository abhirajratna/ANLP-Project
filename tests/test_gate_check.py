"""Tests for the Publishable-Paper v2 loop automation (gate_check + gemini_consult + subagents)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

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


def _tool(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stop_hook_is_opt_in(monkeypatch):
    g = _tool("gemini_consult")
    monkeypatch.delenv("C3_GEMINI_HOOK", raising=False)
    monkeypatch.setattr(g, "invoke_gemini", lambda *a, **k: (_ for _ in ()).throw(AssertionError("sent")))
    assert g.run_stop_hook("m") == 0


def test_stop_hook_blocks_only_on_needs_fix(monkeypatch, tmp_path, capsys):
    import io
    g = _tool("gemini_consult")
    monkeypatch.setenv("C3_GEMINI_HOOK", "1")
    monkeypatch.setattr(g, "ROOT", tmp_path)
    monkeypatch.setattr(g, "_git_common_dir", lambda: tmp_path)
    for fp, verdict in (("a", "PASS"), ("b", "NEEDS_FIX")):
        monkeypatch.setattr(g.sys, "stdin", io.StringIO("{}"))
        monkeypatch.setattr(g, "collect_auto_diff_context", lambda fp=fp: (fp, "diff"))

        def fake(*a, fp=fp, verdict=verdict, **k):       # the fingerprint is saved before the call
            assert json.loads((tmp_path / "gemini-hook-state.json").read_text())["last_fingerprint"] == fp
            return True, "fake", f"VERDICT: {verdict}"
        monkeypatch.setattr(g, "invoke_gemini", fake)
        assert g.run_stop_hook("m") == 0
        assert ('"block"' in capsys.readouterr().out) == (verdict == "NEEDS_FIX")


def test_first_verdict_line_decides():
    g = _tool("gemini_consult")
    assert not g.needs_fix("1. `VERDICT: PASS`\nNo issue warrants VERDICT: NEEDS_FIX.")
    assert g.needs_fix("**VERDICT:** NEEDS_FIX\nWould be VERDICT: PASS otherwise.")


def test_relay_needs_pushed_clean_work(monkeypatch):
    g = _tool("gemini_consult")
    state = {"rev-parse HEAD": "a" * 40, "rev-parse --abbrev-ref HEAD": "x/y", "status --porcelain": "",
             "branch -r --contains HEAD": "origin/x/y"}
    monkeypatch.setattr(g, "_git", lambda *a, **k: (0, state[" ".join(a)]))
    subject, body = g.relay_request(["--auto-diff"])
    assert "a" * 40 in body and "--auto-diff" in body and "runs/reviews" not in body
    for key, bad in (("status --porcelain", " M f"), ("branch -r --contains HEAD", "")):
        good, state[key] = state[key], bad
        assert g.relay_request(["--auto-diff"]) is None
        state[key] = good


def test_g0_needs_working_code_not_words(monkeypatch, tmp_path):
    """Comments that mention OSDT, or reworded KLASS comments, must not open the gate."""
    g = _tool("gate_check")
    (tmp_path / "c3" / "decode").mkdir(parents=True)
    pol = tmp_path / "c3" / "decode" / "policies.py"
    pol.write_text('# TODO: add osdt\nPOLICIES = {"klass": 1}\n')
    monkeypatch.setattr(g, "ROOT", tmp_path)
    assert g.registered_policies() == {"klass"}
    assert not g.check_test_file("klass", "tests/test_klass_reference.py", "needed")["ok"]


def test_skipped_suite_is_shown_as_skip_and_blocks_the_gate():
    g = _tool("gate_check")
    rep = g.evaluate_gate("G2", run_tests=False)
    suite = next(c for c in rep["checks"] if c["name"] == "pytest_suite")
    assert g._badge(suite) == "SKIP" and not rep["passed"]


@pytest.mark.parametrize("has_xdist", [True, False])
def test_the_suite_runs_in_parallel_only_where_xdist_is_installed(monkeypatch, has_xdist):
    g = _tool("gate_check")
    calls = []

    def fake_run(cmd, cwd=None, timeout=0):
        calls.append((cmd, timeout))
        return (0 if has_xdist else 1, "", "") if cmd[-1] == "import xdist" else (0, "3 passed", "")

    monkeypatch.setattr(g, "_python_for_pytest", lambda: "python")
    monkeypatch.setattr(g, "_run", fake_run)
    assert g.check_pytest(run_tests=True)["ok"]
    cmd, timeout = calls[-1]
    assert ("-n" in cmd) == has_xdist and timeout > 300


def test_auto_diff_never_calls_a_failed_diff_no_changes(monkeypatch):
    g = _tool("gemini_consult")
    monkeypatch.setattr(g, "_git", lambda *a, **k: (1, "") if a[0] == "diff" else (0, ""))
    with pytest.raises(SystemExit, match="NOTHING WAS REVIEWED"):
        g.collect_auto_diff_context()
    monkeypatch.setattr(g, "_git", lambda *a, **k: (0, ""))
    assert g.collect_auto_diff_context() == ("", "")


@pytest.mark.parametrize("name,call", [("gemini_consult", lambda m, c: m._git(*c[1:])[1]),
                                       ("gate_check", lambda m, c: m._run(c)[1])])
def test_git_output_is_read_as_utf8(name, call, tmp_path, monkeypatch):
    mod = _tool(name)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    (tmp_path / "a.txt").write_text("1 \u2113\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("2 \u2265\n", encoding="utf-8")
    cmd = ["git", "diff", "--no-index", str(tmp_path / "a.txt"), str(tmp_path / "b.txt")]
    out = call(mod, cmd)
    assert "1 \u2113" in out and "2 \u2265" in out
