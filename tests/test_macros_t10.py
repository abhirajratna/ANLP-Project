"""T10 for the paper: scripts/macros_t10.py on the committed T10 outputs."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
C2 = ROOT / "artifacts" / "c2"
NEWCOMMAND = re.compile(r"^\\newcommand\{\\([^}]*)\}\{(.*)\}$", re.M)
K = {1: "One", 2: "Two", 4: "Four", 8: "Eight"}
RHO = {0.0: "Zero", 0.25: "Quarter", 0.5: "Half", 0.75: "ThreeQuarters", 1.0: "One"}
RATE = {0.1: "PtOne", 0.2: "PtTwo", 0.3: "PtThree", 0.4: "PtFour", 0.5: "PtFive", 0.6: "PtSix",
        0.7: "PtSeven", 0.8: "PtEight", 0.9: "PtNine", 1.0: "One"}
RUNS = {"": "t10_local-110m_fp32_train110m-v3-kl.json", "Llada": "t10_llada-8b-base_fp16_main-kl.json"}
PAIRED = "t10_local-110m_fp32_train110m-v3-kl-paired.json"


def run(out: Path) -> list:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "macros_t10.py"), "--out", str(out)],
                   check=True, capture_output=True, text=True, cwd=ROOT)
    return NEWCOMMAND.findall(out.read_text())


def value(body: str) -> float:
    """The number a macro prints: \\ensuremath{-0.003} -> -0.003, 1{,}000 -> 1000."""
    return float(re.sub(r"[^0-9.+-]", "", body.replace("{,}", "")))


def test_every_macro_is_its_json_value(tmp_path):
    pairs = run(tmp_path / "macros_t10.tex")
    names = [n for n, _ in pairs]
    assert names and all(n.isascii() and n.isalpha() and n.startswith("CTwoTTen") for n in names)
    assert len(names) == len(set(names))
    mac = dict(pairs)
    for word, file in RUNS.items():
        rt = json.loads((C2 / file).read_text())["real_text"]
        assert mac[f"CTwoTTen{word}NDocs"] == str(rt["n_docs"])
        for key, tag in (("per_k_rates_below_1", ""), ("per_k", "AllRates")):
            for e in rt[key]:
                for q, short, tol in (("disagreement", "Dis", 5e-5), ("delta", "Delta", 5e-4),
                                      ("ce", "CE", 5e-3)):
                    name = f"CTwoTTen{word}{short}{tag}K{K[e['k']]}"
                    assert value(mac[name]) == pytest.approx(e[q]["mean"], abs=tol), name
                    for side, b in (("Lo", 0), ("Hi", 1)):
                        assert value(mac[name + side]) == pytest.approx(e[q]["ci95"][b], abs=tol)
        for e in rt["per_k_rate"]:
            if e["k"] > 1:
                name = f"CTwoTTen{word}DisK{K[e['k']]}Rate{RATE[e['rate']]}"
                assert value(mac[name]) == pytest.approx(e["disagreement"]["mean"], abs=5e-5)
        low = max(e["disagreement"]["mean"] for e in rt["per_k_rate"]
                  if e["k"] > 1 and e["rate"] <= 0.7)
        assert value(mac[f"CTwoTTen{word}DisMaxUpToRatePtSeven"]) == pytest.approx(low, abs=5e-5)
    # A negative number prints a minus, not a hyphen; a mean that can take either sign is signed.
    assert mac["CTwoTTenDeltaKOneLo"].startswith("\\ensuremath{-")
    assert mac["CTwoTTenDeltaKEight"].startswith("\\ensuremath{+")

    probe = json.loads((C2 / RUNS[""]).read_text())["probe_calibration"]
    for tag, word in (("ft110m-v3-visible", ""), ("ft110m-v3", "Alt")):
        sp = probe[tag]["spearman"]
        assert mac[f"CTwoTTen{word}ProbeSpearman"] == f"{sp['rho_s']:.2f}"
        assert (value(mac[f"CTwoTTen{word}ProbeSpearmanLo"]),
                value(mac[f"CTwoTTen{word}ProbeSpearmanHi"])) == pytest.approx(sp["ci95"], abs=5e-3)
        for c in probe[tag]["cells"]:
            name = f"CTwoTTen{word}ProbeDisatRho{RHO[c['rho']]}K{K[c['k']]}"
            assert value(mac[name]) == pytest.approx(c["disagreement"]["mean"], abs=5e-4)
    assert mac["CTwoTTenProbeNCells"] == str(probe["ft110m-v3-visible"]["spearman"]["n_cells"])


def test_committed_macros_are_current(tmp_path):
    assert NEWCOMMAND.findall((C2 / "macros_t10.tex").read_text()) == run(tmp_path / "m.tex")


def test_d_par_macros_are_their_json_values(tmp_path):
    mac = dict(run(tmp_path / "macros_t10.tex"))
    for word, file in RUNS.items():
        rt = json.loads((C2 / file).read_text())["real_text"]
        for key, tag in (("per_k_rates_below_1", ""), ("per_k", "AllRates")):
            for e in rt[key]:
                name = f"CTwoTTen{word}Dpar{tag}K{K[e['k']]}"
                assert value(mac[name]) == pytest.approx(e["D_par"]["mean"], abs=5e-5), name
                for side, b in (("Lo", 0), ("Hi", 1)):
                    assert value(mac[name + side]) == pytest.approx(e["D_par"]["ci95"][b], abs=5e-5)
        for e in rt["per_k_rate"]:
            if e["k"] > 1 and e["rate"] == 1.0:      # the all-[MASK] state: nats of order 1 to 10
                name = f"CTwoTTen{word}DparK{K[e['k']]}RateOne"
                assert value(mac[name]) == pytest.approx(e["D_par"]["mean"], abs=5e-3), name

    probe = json.loads((C2 / RUNS[""]).read_text())["probe_calibration"]
    paired = json.loads((C2 / PAIRED).read_text())["probe_calibration"]
    for tag, word in (("ft110m-v3-visible", ""), ("ft110m-v3", "Alt")):
        sp = probe[tag]["spearman_D_par"]
        gain = paired[tag]["spearman_D_par_minus_disagreement"]
        for name, mean, ci in ((f"CTwoTTen{word}ProbeSpearmanDpar", sp["rho_s"], sp["ci95"]),
                               (f"CTwoTTen{word}ProbeSpearmanGain", gain["diff"], gain["ci95"])):
            assert value(mac[name]) == pytest.approx(mean, abs=5e-3), name
            assert (value(mac[name + "Lo"]), value(mac[name + "Hi"])) == pytest.approx(ci, abs=5e-3)
        for c in probe[tag]["cells"]:
            name = f"CTwoTTen{word}ProbeDparRho{RHO[c['rho']]}K{K[c['k']]}"
            assert value(mac[name]) == pytest.approx(c["D_par_per_field"]["mean"], abs=5e-4), name


def test_paired_file_of_another_run_is_refused(tmp_path):
    for f in (*RUNS.values(), PAIRED):
        (tmp_path / f).write_text((C2 / f).read_text())
    d = json.loads((tmp_path / PAIRED).read_text())
    d["source_sha256"] = "0" * 64
    (tmp_path / PAIRED).write_text(json.dumps(d))
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "macros_t10.py"),
                        "--in-dir", str(tmp_path), "--out", str(tmp_path / "m.tex")],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode != 0 and "not computed from" in p.stderr


def test_d_par_has_a_macro_per_mask_rate_below_one(tmp_path):
    mac = dict(run(tmp_path / "macros_t10.tex"))
    for word, file in RUNS.items():
        rt = json.loads((C2 / file).read_text())["real_text"]
        for e in rt["per_k_rate"]:
            if e["k"] > 1 and e["rate"] < 1.0:
                name = f"CTwoTTen{word}DparK{K[e['k']]}Rate{RATE[e['rate']]}"
                assert value(mac[name]) == pytest.approx(e["D_par"]["mean"], abs=5e-4), name
                for side, b in (("Lo", 0), ("Hi", 1)):
                    assert value(mac[name + side]) == pytest.approx(e["D_par"]["ci95"][b], abs=5e-4)


TASKS = {"Gsm": "t10_llada-8b-instruct_fp16_c2-gsm8k", "Mbpp": "t10_llada-8b-instruct_fp16_c2-mbpp"}


def test_instruct_task_macros_are_their_artifact_values(tmp_path):
    import pandas as pd

    mac = dict(run(tmp_path / "macros_t10.tex"))
    for word, stem in TASKS.items():
        rt = json.loads((C2 / f"{stem}.json").read_text())["real_text"]
        pre = f"CTwoTTenInstruct{word}"
        assert value(mac[pre + "NDocs"]) == rt["n_docs"]
        for e in rt["per_k_rates_below_1"]:
            if e["k"] == 8:
                assert value(mac[pre + "DparKEight"]) == pytest.approx(e["D_par"]["mean"], abs=5e-5)
                assert value(mac[pre + "DparKEightLo"]) == pytest.approx(e["D_par"]["ci95"][0], abs=5e-5)
                assert value(mac[pre + "DisKEight"]) == pytest.approx(e["disagreement"]["mean"], abs=5e-5)
        for e in rt["per_k_rate"]:
            if e["k"] == 8 and e["rate"] in (0.9, 1.0):
                name = pre + "DparKEightRate" + RATE[e["rate"]]
                assert value(mac[name]) == pytest.approx(e["D_par"]["mean"], abs=5e-3), name
        df = pd.read_parquet(C2 / f"{stem}.text.parquet")
        low = df[(df.target_rate - 0.1).abs() < 1e-9].drop_duplicates("doc_id").mask_rate.mean()
        assert value(mac[pre + "RealisedRatePtOne"]) == pytest.approx(low, abs=5e-3)


def test_instruct_task_floor_macros_split_d_par_by_masked_count(tmp_path):
    """The appendix says low-rate D_par comes from states at the floor of masked positions."""
    pd = pytest.importorskip("pandas")
    mac = dict(run(tmp_path / "macros_t10.tex"))
    for word, stem in TASKS.items():
        df = pd.read_parquet(C2 / f"{stem}.text.parquet")
        state = (df[df["rank"] <= 8].groupby(["doc_id", "target_rate", "n_masked"]).kl.sum()
                 .reset_index())
        floor = state[(state.n_masked == 8) & ((state.target_rate - 0.1).abs() < 1e-9)]
        wide = state[(state.n_masked >= 17) & (state.target_rate < 0.5 + 1e-9)]
        pre = f"CTwoTTenInstruct{word}"
        assert value(mac[pre + "DparKEightFloorRatePtOne"]) == pytest.approx(floor.kl.mean(), abs=5e-4)
        assert value(mac[pre + "DparKEightWideMax"]) == pytest.approx(
            wide.groupby("target_rate").kl.mean().max(), abs=5e-5)
        # "more than half of the mean over rates 0.1-0.9 comes from rate 0.9"
        rt = json.loads((C2 / f"{stem}.json").read_text())["real_text"]
        by_rate = {e["rate"]: e["D_par"]["mean"] for e in rt["per_k_rate"] if e["k"] == 8}
        assert by_rate[0.9] > 0.5 * sum(v for r, v in by_rate.items() if r < 1.0)
