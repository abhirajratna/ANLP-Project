"""G3 from the traces to the paper's tables, in the order of slurm/submit_g3.sh, every step through its own main, on a toy
model (deviations 28, 32, 33, 35).  First up to the choice of C3b's version: fits, speed runs, grids, every development
problem, the check of the speeds, the choice.  Then what follows, for a budget and for the strict cutoff: OSDT schedule,
knob run, knobs, conformal levels, their check on split 0, sweep grid, sweep, scores, main test, tables."""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import add_crc_budgets as A
import add_published as AP
import c3b_adj_budget as J
import c3b_budget_transfer as T
import c3b_cut_budget as C
import c3b_dev as D
import c3b_feature_choice as F
import fit_c3a_calibrator as fit_a
import fit_c3b_calibrator as fit_b
import fit_c3b_strict as S
import g3_budget_table as BT
import g3_main_test as G
import g3_paper_outputs as P
import g3_score
import pick_knobs as K
import run_t12
from c3.provenance import sha256_file

BLOCK, GEN, N, MODEL = 16, 32, 12, "llada-8b-instruct"


@pytest.fixture
def one_thread():                             # the toy's tensors are tiny
    torch = pytest.importorskip("torch")
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def toy(boost=4.5, spread=1.5, moving=.002, wrong=-1.):
    """The toy of ``c3.traces.models`` without its loop over positions, and as sure of itself as ``boost`` says.  A share
    ``moving`` of its noise changes from step to step, the rest belongs to the problem.  The higher ``wrong``, the more
    often it prefers a wrong token, and less where it is sure.  With these values the real grids enclose every target."""
    import torch
    from c3.traces.models import ToyDiffusionLM

    class Fast(ToyDiffusionLM):
        def logits(self, x):
            out = []
            for row in x.cpu().numpy():
                n, at = (row.size, self.vocab_size + 2), np.arange(row.size)
                step, own = (np.random.default_rng(zlib.crc32(np.asarray(k).tobytes())).normal(size=n)
                             for k in (row, row[:5] if self.reference is None else self.reference))
                e = np.sqrt(moving) * step + np.sqrt(1 - moving) * own
                z = .3 * e[:, 2:]
                true = 10 + 7 * at % 50 if self.reference is None else np.resize(self.reference, row.size)
                tok = np.where(row == self.mask_token_id, true + (e[:, 1] + wrong > e[:, 0]), row) % self.vocab_size
                z[at, tok] += self.token_skill[tok] + boost + spread * e[:, 0]
                out.append(z)
            return torch.as_tensor(np.array(out), dtype=torch.float32)
    return Fast()


def decode_with(model, monkeypatch):
    """``run_t12.py`` decodes with ``model``; the answers are right in two cases of three."""
    import c3.traces.models as M
    from test_generate import ChatTok

    class Tok(ChatTok):
        def __call__(self, text, truncation=False, max_length=None, **k):
            return {"input_ids": super().__call__(text)["input_ids"][:max_length]}

        def decode(self, x, skip_special_tokens=True):
            return f"so #### {7 if sum(map(int, x)) % 3 else 8}"
    model.tokenizer = Tok()
    monkeypatch.setattr(M, "build_model", lambda *a, **k: model)
    monkeypatch.setattr(M, "set_deterministic", lambda seed: {})


def _traces(folder, task, n_docs, seed):
    from c3.traces.collect import CollectConfig, Document, collect

    rng, path = np.random.default_rng(seed), folder / f"{task}.parquet"
    collect(toy(), [Document(d, rng.integers(0, 50, GEN), dataset=task) for d in range(n_docs)],
            CollectConfig(decoder_k=(2, 4, 8), include_uniform=False, include_uniform_matched=False, block_length=BLOCK), path)
    path.with_suffix(".meta.json").write_text(json.dumps(
        {"dataset": task, "model": MODEL, "config": {"block_length": BLOCK, "decoder_k": [2, 4, 8]}}))
    man = folder / f"{task}.split.json"
    man.write_text(json.dumps({str(d): 0 for d in range(n_docs)}))
    man.with_suffix(".meta.json").write_text(json.dumps({"task": task}))
    return ["--traces", str(path), "--manifest", str(man)]


@pytest.fixture(scope="module")
def fits(tmp_path_factory):
    pytest.importorskip("torch")
    tmp = tmp_path_factory.mktemp("fits")
    train, test = _traces(tmp, "gsm8k-train", 60, 0), _traces(tmp, "gsm8k", 40, 1)
    argv, out = sys.argv, {k: str(tmp / f"g3_{MODEL}_fp16_{k}-gsm8k-train.json") for k in ("step1", "c3a", "c3b", "strict")}
    F.main([*train, "--n-boot", "50", "--folds", "2", "--out", out["step1"]])
    blocks = ["--n-boot", "50", "--active-block-only", "--block-length", str(BLOCK)]
    try:
        sys.argv = ["x", *train, *blocks, "--features", out["step1"], "--out", out["c3b"]]
        assert fit_b.main() == 0
        sys.argv = ["x", *train, *blocks, "--out", out["c3a"]]
        assert fit_a.main() == 0
    finally:
        sys.argv = argv
    S.main([*train, "--features", out["step1"], "--c3b", out["c3b"], "--out", out["strict"]])
    return out, train, test


@pytest.fixture
def bench(tmp_path, monkeypatch, one_thread):
    """(at, decode): at(name) is a path, decode(task, ...) is a run of run_t12.py on the first N problems."""
    def at(name):
        return str(tmp_path / name)
    decode_with(toy(), monkeypatch)
    for task, n in (("gsm8k-train", 7473), ("gsm8k", 1319)):
        Path(at(f"{task}.jsonl")).write_text("".join(json.dumps(
            {"doc_id": d, "task": task, "question": f"q{d}", "prompt": f"q{d}", "answer": "so #### 7"}) + "\n" for d in range(n)))
    Path(at("split.json")).write_text(json.dumps({str(d): 0 for d in range(7473)}))
    Path(at("split.meta.json")).write_text(json.dumps({"task": "gsm8k-train"}))
    Path(at("bg.jsonl")).write_text(json.dumps({"doc_id": "a", "text": "q1 q2 q3 " * 40}) + "\n")
    select = run_t12.select_records
    monkeypatch.setattr(run_t12, "select_records", lambda r, *a, **k: select(r[:N], *a, **k))
    monkeypatch.setitem(G.SIZE, "gsm8k", N)

    def decode(task, *args):
        monkeypatch.setattr(sys, "argv", [
            "run_t12.py", "--task", task, "--task-jsonl", at(f"{task}.jsonl"), "--gen-length", str(GEN), "--block-length",
            str(BLOCK), "--device", "cpu", *args])
        assert run_t12.main() == 0
    return at, decode


def test_from_the_traces_to_the_choice(fits, bench, monkeypatch, capsys):
    (out, *_), (at, decode) = fits, bench
    docs = list(range(N))
    Path(at("ids.json")).write_text(json.dumps({"task": "gsm8k-train", "doc_ids": docs}))
    monkeypatch.setattr(D, "DOC_IDS", Path(at("ids.json")))
    monkeypatch.setattr(D, "SPEED_N", N // 2)

    def run(name, grid, cals, *more):
        for s in range(1 if more else 2):                             # two shards without a limit
            decode("gsm8k-train", "--manifest", at("split.json"), "--half", "fit", "--doc-ids", at("ids.json"), "--configs", grid,
                   *(x for c in cals for x in ("--calibrator", out[c])), *more, "--shard", str(s),
                   "--num-shards", "1" if more else "2", "--out-dir", at(name))
        return at(name)
    runs = []
    for first, cals, more in (("g3_dev_speed", ["c3b"], []), ("g3_dev_speed_cut", ["c3b", "strict"], ["--strict", out["strict"]])):
        d = json.loads((ROOT / "prereg" / f"{first}.json").read_text())
        d["configs"] += [{"policy": "c3b_cut_strict", "tau": .003}] * bool(more)          # the toy needs it to reach 8
        Path(at(f"{first}.json")).write_text(json.dumps(d))
        how = [run(first, at(f"{first}.json"), cals, "--limit", str(N // 2)), "--calibrator", out["c3b"], *more,
               "--features", out["step1"], "--out"]
        grid, full = at(f"{first}.grid0.json"), []
        D.main(["grid", *how, grid])
        for i in range(1, 9):
            full.append(run(f"{first}-{i}", grid, cals))
            grid = at(f"{first}.grid{i}.json")
            D.main(["grid", *how, grid, "--full", *full])
            if not Path(grid).exists():
                break
        assert "every variant is within 5%" in capsys.readouterr().out
        runs.append(full)
    last = ["--task-jsonl", at("gsm8k-train.jsonl"), "--out", at("choice.json")]
    with pytest.raises(SystemExit, match="c3b_cut_strict"):           # nothing is scored without the cutoffs
        D.main(["choose", *runs[0], *last])
    D.main(["choose", *runs[0], *runs[1], *last])
    c = json.loads(Path(at("choice.json")).read_text())
    assert len(c["rows"]) == 8 and c["n_docs"] == c["n_finished_by_every_setting"] == N
    assert set(c["calibrator_sha256_by_kind"]) == {"position_logistic", D.STRICT}
    fair = {(r["policy"], r["adj"]): r["at_target"]["value"] for r in c["rows"] if r["at_target"]}
    assert (c["chosen"]["policy"], c["chosen"]["adj"]) == D.pick_version(fair)
    assert "chosen minus raw threshold, 8:" in capsys.readouterr().out


@pytest.mark.parametrize("version", ["c3b", "c3b_cut_strict"])
def test_from_the_choice_to_the_tables(fits, bench, version):
    (out, train, test), (at, decode) = fits, bench
    fit_half = ["--manifest", at("split.json"), "--half", "fit"]
    decode("gsm8k-train", *fit_half, "--limit", "1", "--profile-osdt", at("osdt.json"), "--out-dir", at("o"))
    frozen = [x for k in ("c3a", "c3b", "strict") for x in ("--calibrator", out[k])]
    frozen += ["--osdt-schedule", at("osdt.json"), "--unigram-docs", at("bg.jsonl")]

    decode("gsm8k-train", *fit_half, "--limit", "4", "--configs", str(ROOT / "prereg" / "g3_knobs.json"), *frozen,
           "--out-dir", at("knobs"))
    K.main([at("knobs"), "--out-dir", at("grids"), *(["--adj", "2"] if version == "c3b" else ["--version", version])])

    grid, transfer, sweep = at("grids/t12_grid_gsm8k-train.json"), at("transfer.json"), at(f"grids/g3_grid_{MODEL}_gsm8k.json")
    fit, budgets = out["c3b"], []
    if version == "c3b":                                     # the neighbour cost the choice may bring (deviation 32)
        J.main(["--fit", fit, *train, "--adj", "2", "--out", at("levels.json")])
    else:
        C.main(["--c3b", fit, "--strict", out["strict"], *train, "--out", at("levels.json")])
        fit = out["strict"]
    T.main(["--fit", fit, *test, "--budgets", at("levels.json"), "--n-boot", "200", "--out", transfer])
    A.main(["--grid", grid, "--transfer", transfer, "--out", at("with_budgets.json")])
    AP.main(["--grid", at("with_budgets.json"), "--task", "gsm8k", "--out", sweep])

    decode("gsm8k", "--half", "all", "--configs", sweep, *frozen, "--out-dir", at(f"runs/g3-sweep-{MODEL}-gsm8k"))
    Path(at("gsm8k.jsonl")).rename(at("gsm8k_test.jsonl"))
    Path(at("manifest.json")).write_text(json.dumps({"tasks": [{"task": "gsm8k", "sha256": sha256_file(at("gsm8k_test.jsonl"))}]}))
    lost = [x for m in G.MODELS for t in G.SIZE if (m, t) != (MODEL, "gsm8k") for x in ("--without", m, t, "not in this rehearsal")]
    assert g3_score.main(["--runs", at("runs"), "--tasks", at("."), "--task-manifest", at("manifest.json"), "--grids", at("grids"),
                          *lost, "--out", at("result.json")]) == 0
    P.main([at("result.json"), "--out-dir", at("tex")])
    BT.main([transfer, "--out-dir", at("tex")])

    g, r = (json.loads(Path(x).read_text()) for x in (sweep, at("result.json")))
    ours = [c for c in g["configs"] if c["policy"] in K.C3B]
    stands = [x for x in g["crc_budgets"]["levels"] if x["config_key"]]
    assert {c["policy"] for c in ours} == {version} and len(ours) == 4 + len({x["config_key"] for x in stands}) and stands
    assert {c.get("adj") for c in ours} == ({2.0} if version == "c3b" else {None})
    assert {c["policy"] for c in g["configs"]} == {*G.BASELINES, version}
    cell, name = r["detail"][f"{MODEL}/gsm8k"], f"{MODEL}/gsm8k"
    assert r["main"] is None and not r["cells"][name]["baselines_missing"] and r["version"] == version
    for part in ("full", "split1"):
        rows = [x for x in cell[part]["at_budget"] if x["config"]]
        assert [x["alpha"] for x in rows] == [x["alpha"] for x in stands] and all(x["tokens_per_step"] >= 1 for x in rows)
        assert all(x["guarantee"] == s["guarantee"] or part == "full" for x, s in zip(rows, stands))
        klass, tau = cell[part]["published"]
        assert klass["config"] == "klass[eps_kl=0.015,fallback=1,history=2,tau=0.6]" and tau["config"] == "threshold[tau=0.9]"
        assert klass["tokens_per_step"] >= 1 and klass["n_failed"] == 0
    tex = {f.name: f.read_text(encoding="utf-8") for f in Path(at("tex")).glob("*.tex")}
    assert {"g3_main.tex", "macros_g3.tex", "g3_baselines_llada.tex", "g3_settings_gsm8k.tex", "g3_guaranteed.tex", "g3_published.tex",
            "g3_budgets.tex", "macros_g3_budgets.tex"} <= set(tex) and not any("nan" in t for t in tex.values())
