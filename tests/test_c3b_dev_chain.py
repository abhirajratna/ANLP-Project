"""The commands of deviation 35 in the order they are run, each through its own main, on a toy model: the two fits,
the two speed runs, their grids, the decode of every development problem, the check of the speeds, the choice."""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import c3b_dev as D
import c3b_feature_choice as F
import fit_c3b_calibrator as fit
import fit_c3b_strict as S
import run_t12
from test_c3b_feature_choice import _toy

ARMS = ["--arms", "decoder:topk_conf:k2", "decoder:topk_conf:k4"]
DOCS, FIRST = [3 * d + 1 for d in range(12)], 6
BUDGETS = [{"policy": "c3b", "beta": b, "adj": a} for a in D.ADJ for b in (.3, 2., 20.)]
TAUS = (.9, .4, .1, .008)


@pytest.fixture
def one_thread():                             # the toy's tensors are tiny
    torch = pytest.importorskip("torch")
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def test_from_the_traces_to_the_choice(tmp_path, monkeypatch, capsys, one_thread):
    import torch
    import c3.traces.models as M
    from test_generate import ChatTok

    def call(main, *args):
        monkeypatch.setattr(sys, "argv", ["x", *map(str, args)])
        return main()

    # the calibrators, from the traces
    traces, man = _toy(tmp_path)
    traces.with_suffix(".meta.json").write_text(json.dumps(
        {"dataset": "gsm8k-train", "model": "toy", "config": {"block_length": 8}}))
    step1, plain, strict = (tmp_path / n for n in ("step1.json", "plain.json", "strict.json"))
    src = ["--traces", str(traces), "--manifest", str(man)]
    F.main([*src, *ARMS, "--n-boot", "50", "--folds", "2", "--out", str(step1)])
    assert call(fit.main, *src, *ARMS, "--n-boot", "50", "--active-block-only", "--block-length", "8",
                "--features", step1, "--out", plain) == 0
    S.main([*src, "--features", str(step1), "--c3b", str(plain), "--out", str(strict)])

    # the decoder
    task, split, ids = (tmp_path / n for n in ("task.jsonl", "dev.json", "ids.json"))
    task.write_text("".join(json.dumps({"doc_id": d, "task": "gsm8k-train", "question": f"q{d}", "prompt": f"q{d}",
                                        "answer": "so #### 7"}) + "\n" for d in range(7473)))
    split.write_text(json.dumps({str(d): 0 for d in range(7473)}))
    (tmp_path / "dev.meta.json").write_text(json.dumps({"task": "gsm8k-train"}))
    ids.write_text(json.dumps({"task": "gsm8k-train", "doc_ids": DOCS}))
    monkeypatch.setattr(D, "DOC_IDS", ids)
    monkeypatch.setattr(D, "SPEED_N", FIRST)

    class Tok(ChatTok):
        def decode(self, x, skip_special_tokens=True):
            return f"so #### {7 if sum(map(int, x)) % 3 else 8}"

    class Fast(M.ToyDiffusionLM):
        def logits(self, x):                  # the toy's law without its loop over positions
            out = []
            for row in x.cpu().numpy():
                rng = np.random.default_rng(zlib.crc32(row.tobytes()))
                z, at = rng.normal(0, .3, (row.size, self.vocab_size)), np.arange(row.size)
                tok = np.where(row == self.mask_token_id, 10 + 7 * at % 50, row) % self.vocab_size
                z[at, tok] += self.token_skill[tok] + .8 + rng.normal(0, 1.5, row.size)
                out.append(z)
            return torch.as_tensor(np.array(out), dtype=torch.float32)
    model = Fast()
    model.tokenizer = Tok()
    monkeypatch.setattr(M, "build_model", lambda *a, **k: model)
    monkeypatch.setattr(M, "set_deterministic", lambda seed: {})

    def decode(name, grid, cals, limit=0, shards=1):
        for s in range(shards):
            assert call(run_t12.main, "--model", "toy", "--task", "gsm8k-train", "--task-jsonl", task, "--manifest", split,
                        "--half", "fit", "--doc-ids", ids, "--configs", grid, "--gen-length", 32, "--block-length", 16,
                        "--device", "cpu", *(x for c in cals for x in ("--calibrator", c)),
                        *(["--limit", limit] if limit else []),
                        "--shard", s, "--num-shards", shards, "--out-dir", tmp_path / name) == 0
        return str(tmp_path / name)

    runs = []
    for name, first, cals, more in (
            ("budget", [*BUDGETS, *({"policy": "threshold", "tau": t} for t in TAUS)], [plain], []),
            ("cut", [{"policy": p, "tau": t} for p, _ in D.CUTS for t in TAUS], [plain, strict], ["--strict", str(strict)])):
        g = tmp_path / f"{name}.speed.json"
        g.write_text(json.dumps({"configs": first}))
        speed = decode(f"{name}-speed", g, cals, limit=FIRST)
        how = [speed, "--calibrator", str(plain), *more, "--features", str(step1), "--out"]
        out, full = tmp_path / f"{name}.grid0.json", []
        D.main(["grid", *how, str(out)])
        for i in range(1, 8):
            full.append(decode(f"{name}-{i}", out, cals, shards=2))
            out = tmp_path / f"{name}.grid{i}.json"
            D.main(["grid", *how, str(out), "--full", *full])
            if not out.exists():
                break
        assert "every variant is within 5%" in capsys.readouterr().out
        runs.append(full)

    with pytest.raises(SystemExit, match="c3b_cut_strict"):              # nothing is scored without the cutoffs
        D.main(["choose", *runs[0], "--task-jsonl", str(task), "--out", str(tmp_path / "no.json")])
    D.main(["choose", *runs[0], *runs[1], "--task-jsonl", str(task), "--out", str(tmp_path / "choice.json")])
    c = json.loads((tmp_path / "choice.json").read_text())
    assert len(c["rows"]) == 8 and c["n_docs"] == c["n_finished_by_every_setting"] == len(DOCS)
    assert set(c["calibrator_sha256_by_kind"]) == {"position_logistic", D.STRICT}
    fair = {(r["policy"], r["adj"]): r["at_target"]["value"] for r in c["rows"] if r["at_target"]}
    assert (c["chosen"]["policy"], c["chosen"]["adj"]) == D.pick_version(fair)
    assert "chosen minus raw threshold, 8:" in capsys.readouterr().out
