"""T12 driver: free-running generation (c3.decode.generate, scripts/run_t12.py).

The prompt, grid and resume logic run without torch; generation runs on the CPU toy.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from c3.decode.generate import (LMEVAL, cut_at_stop, cut_at_strings, first_stop, lmeval_contexts,
                                lmeval_prompt, stop_ids, task_prompt)
from c3.decode.policies import TopKConfidence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_t12  # noqa: E402


class ChatTok:
    """A tiny chat tokenizer: one id per character, <eot> = 1, EOS = 2."""
    eos_token_id = 2
    chat_template = "fake"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [10 + (ord(c) % 40) for c in text]}

    def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=True):
        # user turn: 3 ... 4; assistant turn: 5 ... <eot>; the generation prompt opens one
        if not tokenize:
            return "".join(f"<{m['role']}>{m['content']}" for m in msgs) + \
                ("<assistant>" if add_generation_prompt else "")
        ids = []
        for m in msgs:
            body = self(m["content"])["input_ids"]
            ids += [5] + body + [1] if m["role"] == "assistant" else [3] + body + [4]
        return ids + ([5] if add_generation_prompt else [])

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


def _recs(n=3):
    return [{"doc_id": i, "question": "q" * (i + 1), "answer": f"a #### {i}"} for i in range(n)]


# --------------------------------------------------------------------------- #
# prompts and stops (no torch)
# --------------------------------------------------------------------------- #

def test_cut_at_stop_and_strings():
    assert cut_at_stop([7, 8, 1, 9, 2], {1, 2}) == ([7, 8], True)
    assert cut_at_stop([7, 8], {1}) == ([7, 8], False)
    assert first_stop([7, 2, 1], {1, 2}) == 1 and first_stop([7], {1}) is None
    assert cut_at_strings("x = 4.\n\nQuestion: next", LMEVAL["gsm8k"]["until"]) == "x = 4.\n\n"
    assert cut_at_strings("no stop", None) == "no stop"


def test_prompt_and_stop_tokens_follow_the_chat_template():
    tok = ChatTok()
    p = task_prompt("gsm8k", {"question": "ab", "answer": "x #### 1", "doc_id": 0}, tok)
    assert p == [3, 10 + ord("a") % 40, 10 + ord("b") % 40, 4, 5]     # user turn + generation prompt
    assert stop_ids(tok) == {1, 2}


def test_lmeval_contexts_follow_lm_eval_gsm8k():
    pool = [{"question": f"P{i}", "answer": f"step {i}\n#### {i}"} for i in range(20)]
    recs = _recs(3)
    ctx = lmeval_contexts("gsm8k", recs, pool, k=2)
    first = ctx[0].split("\n\n")
    assert len(first) == 3 and first[-1] == "Question: q\nAnswer:"
    assert all(b.startswith("Question: P") and "\nAnswer: step " in b for b in first[:2])
    # one draw per question, in document order, from lm-eval's seed: reproducible and varied
    assert lmeval_contexts("gsm8k", recs[::-1], pool, k=2) == ctx
    assert ctx[0].split("\n\n")[:2] != ctx[1].split("\n\n")[:2]
    assert lmeval_contexts("gsm8k", recs, pool, k=0)[2] == "Question: qqq\nAnswer:"
    tok = ChatTok()
    assert lmeval_prompt(ctx[0], tok) == tok("<user>" + ctx[0] + "<assistant>")["input_ids"]


def test_lmeval_contexts_do_not_depend_on_the_number_of_shards():
    pool = [{"question": f"P{i}", "answer": f"step {i}\n#### {i}"} for i in range(20)]
    recs = [{"doc_id": i, "question": "q" * (i + 1)} for i in range(12)]
    full = run_t12.select_records(recs, None, "all", 10, 0, 1)
    one = run_t12.shard_contexts("gsm8k", full, full, pool, 3)
    two = {}
    for shard in (0, 1):
        mine = run_t12.select_records(recs, None, "all", 10, shard, 2)
        two.update(run_t12.shard_contexts("gsm8k", full, mine, pool, 3))
    assert one == two and sorted(two) == list(range(10))
    # what the driver did before: draws over the shard's own records change the examples
    own = lmeval_contexts("gsm8k", run_t12.select_records(recs, None, "all", 10, 1, 2), pool, 3)
    assert own[1] != one[1]


def test_main_draws_fewshot_examples_over_the_unsharded_selection(tmp_path):
    """The function main() calls for --prompt lmeval: a doc_id has the same context at
    --num-shards 1 and 2 (the sweep splits the problems over the GPUs; Ada's sanity run
    split them over 4 shards and drew different examples)."""
    import argparse
    import inspect

    assert "lmeval_shard_contexts(" in inspect.getsource(run_t12.main)      # wired in
    pool = tmp_path / "pool.jsonl"
    pool.write_text("\n".join(json.dumps({"question": f"P{i}", "answer": f"step {i}\n#### {i}"})
                              for i in range(30)))
    man = tmp_path / "split.json"
    man.write_text(json.dumps({str(i): i % 2 for i in range(40)}))
    tasks = [{"doc_id": i, "question": "q" * (i + 1), "answer": f"a #### {i}"} for i in range(40)]

    def contexts(shard, num_shards, limit=9):
        a = argparse.Namespace(task="gsm8k", manifest=str(man), half="fit", limit=limit,
                               fewshot=4, fewshot_jsonl=str(pool))
        mine = run_t12.select_records(tasks, a.manifest, a.half, a.limit, shard, num_shards)
        return run_t12.lmeval_shard_contexts(a, tasks, mine)

    one = contexts(0, 1)
    two = {**contexts(0, 2), **contexts(1, 2)}
    four = {}
    for sh in range(4):
        four.update(contexts(sh, 4))
    assert sorted(one) == [0, 2, 4, 6, 8, 10, 12, 14, 16] and one == two == four


def test_driver_selects_the_half_limit_and_shard(tmp_path):
    recs = [{"doc_id": i} for i in range(20)]
    man = tmp_path / "split.json"
    man.write_text(json.dumps({str(i): i % 2 for i in range(20)}))
    got = run_t12.select_records(recs, man, "report", 6, 0, 1)
    assert [r["doc_id"] for r in got] == [1, 3, 5, 7, 9, 11]
    got = run_t12.select_records(recs, man, "report", 6, 0, 3)      # shard 0 of 3
    assert [r["doc_id"] for r in got] == [3, 9]
    assert len(run_t12.select_records(recs, None, "all", 0, 0, 1)) == 20


def test_driver_grid_and_policies(tmp_path):
    g = tmp_path / "grid.json"
    g.write_text(json.dumps({"configs": [{"policy": "topk_conf", "k": 2},
                                         {"policy": "c3a", "alpha": 0.1}]}))
    cfgs = run_t12.load_configs(g)
    assert run_t12.config_key(cfgs[1]) == "c3a[alpha=0.1]"
    assert isinstance(run_t12.build_policy(cfgs[0]), TopKConfidence)
    with pytest.raises(SystemExit):
        run_t12.build_policy(cfgs[1])                       # C3a without a calibrator
    g.write_text(json.dumps([{"policy": "topk_conf", "k": 2}, {"policy": "topk_conf", "k": 2}]))
    with pytest.raises(SystemExit):
        run_t12.load_configs(g)
    g.write_text(json.dumps([{"policy": "beam", "k": 2}]))
    with pytest.raises(SystemExit):
        run_t12.load_configs(g)


def test_a_torn_last_line_is_cut_before_appending(tmp_path):
    p = tmp_path / "t12.shard0of1.jsonl"
    p.write_text(json.dumps({"config": "topk_conf[k=2]", "doc_id": 3}) + "\n{\"config\": \"top")
    run_t12.repair_tail(p)
    assert p.read_text().endswith("}\n") and run_t12.done_pairs(p) == {("topk_conf[k=2]", 3)}


# --------------------------------------------------------------------------- #
# generation and the sweep (CPU toy)
# --------------------------------------------------------------------------- #

def _meta(**kw):
    m = {"model": "toy", "model_revision": None, "precision": "fp32", "task": "gsm8k",
         "task_jsonl_sha256": None, "manifest_sha256": None, "half": "all", "gen_length": 16,
         "block_length": 8, "decoding": "greedy", "prompt": {"format": "chat", "fewshot": 0},
         "configs_sha256": "g", "calibrator_sha256": None, "c3a_clamp": False,
         "pc_sampler_variant": "position-only", "shard": 0, "num_shards": 1,
         "provenance": {"git_commit": "abc", "git_dirty": False}}
    m.update(kw)
    return m


def _read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


@pytest.mark.parametrize("k", [1, 2, 4])
def test_generation_fills_the_region_block_by_block(k):
    pytest.importorskip("torch")
    from c3.decode.generate import generate
    from c3.traces.models import ToyDiffusionLM

    rng = np.random.default_rng(0)
    prompt = rng.integers(10, 60, 8)
    model = ToyDiffusionLM(noise_dispersion=0.3)
    model.set_reference(np.concatenate([prompt, rng.integers(10, 60, 32)]))
    g = generate(model, prompt, TopKConfidence(k), stops={999}, gen_length=32, block_length=8)
    assert g["n_committed"] == 32 and g["n_forward"] == 32 // k
    assert g["tokens_per_step"] == pytest.approx(k)
    assert len(g["generated_ids"]) == 32 and g["stop_index"] is None
    assert g["completion_ids"] == g["generated_ids"] and not g["stopped"]
    assert np.bincount(g["commit_step"]).tolist() == [k] * (32 // k)
    assert np.isfinite(g["commit_ell"]).all() and g["commit_pi"] is None


def test_the_completion_stops_at_the_first_stop_token_and_keeps_every_id():
    torch = pytest.importorskip("torch")
    from c3.decode.generate import generate
    from c3.decode.policies import Threshold

    class Exact:
        """Predicts the reference token at every position, confidently."""
        mask_token_id, input_device, name = 63, None, "exact"

        def __init__(self, ref):
            self.ref = torch.as_tensor(ref)

        def logits(self, t):
            L = t.shape[1]
            out = torch.full((1, L, 64), -5.0)
            out[0, torch.arange(L), self.ref[:L]] = 5.0
            return out

    rng = np.random.default_rng(1)
    prompt = rng.integers(10, 60, 8)
    ref = np.concatenate([prompt, rng.integers(10, 60, 12), [1], rng.integers(10, 60, 19)])
    g = generate(Exact(ref), prompt, Threshold(0.5), stops={1}, gen_length=32, block_length=8)
    assert g["stopped"] and g["stop_index"] == 12
    assert g["completion_ids"] == ref[8:20].tolist() and g["generated_ids"] == ref[8:].tolist()
    assert g["n_forward"] == 4                              # every slot of a block clears 0.5


def _sweep(tmp_path, model, configs, meta=None, calibrators=None, **kw):
    tok = ChatTok()
    recs = _recs(3)
    prompts = {r["doc_id"]: task_prompt("gsm8k", r, tok) for r in recs}
    return run_t12.run_sweep(model, tok, recs, prompts, configs, tmp_path / "out", "t12.shard0of1",
                             meta or _meta(), calibrators=calibrators, **kw)


def test_sweep_is_problem_major_resumes_and_refuses_a_different_run(tmp_path):
    pytest.importorskip("torch")
    from c3.traces.models import ToyDiffusionLM

    model = ToyDiffusionLM(noise_dispersion=0.3)
    cfgs = [{"policy": "topk_conf", "k": 4}, {"policy": "threshold", "tau": 0.5}]
    path = _sweep(tmp_path, model, cfgs)
    recs = _read(path)
    assert [r["doc_id"] for r in recs] == [0, 0, 1, 1, 2, 2]      # problems outermost
    meta = json.loads((path.parent / "t12.shard0of1.meta.json").read_text())
    assert all(r["run_id"] == meta["run_id"] and r["precision"] == "fp32"
               and r["git_commit"] == "abc" and len(r["generated_ids"]) == 16 for r in recs)
    # a killed write, then a restart: nothing redone, nothing lost, the meta notes the start
    with path.open("a") as fh:
        fh.write('{"config": "topk_conf[k=4]", "doc_')
    _sweep(tmp_path, model, cfgs)
    assert len(_read(path)) == 6
    meta = json.loads((path.parent / "t12.shard0of1.meta.json").read_text())
    assert len(meta["starts"]) == 2
    # a different run into the same directory is refused
    with pytest.raises(SystemExit, match="precision"):
        _sweep(tmp_path, model, cfgs, _meta(precision="fp16"))
    other = _meta(provenance={"git_commit": "def", "git_dirty": False})
    with pytest.raises(SystemExit, match="git_commit"):
        _sweep(tmp_path, model, cfgs, other)
    _sweep(tmp_path, model, cfgs, other, allow_mixed_commits=True)   # allowed when asked


def test_a_failing_problem_is_recorded_and_the_sweep_goes_on(tmp_path):
    pytest.importorskip("torch")
    from c3.traces.models import ToyDiffusionLM

    class Overflows(ToyDiffusionLM):
        def logits(self, input_ids):
            if input_ids.shape[1] == len(task_prompt("gsm8k", _recs()[1], ChatTok())) + 16:
                raise FloatingPointError("toy (fp16): 3 non-finite logits")
            return super().logits(input_ids)

    path = _sweep(tmp_path, Overflows(), [{"policy": "topk_conf", "k": 4}])
    recs = _read(path)
    assert [r["error"] is None for r in recs] == [True, False, True]
    assert recs[1]["completion"] is None and "non-finite" in recs[1]["error"]


def _by_pair(path):
    return {(r["config"], r["doc_id"]): {k: v for k, v in r.items() if k not in ("seconds", "run_id")} for r in _read(path)}


def test_workers_decode_at_the_same_time_and_write_the_records_of_one(tmp_path):
    """Also C3a's log of each step, which a policy object holds: the workers must not share one."""
    pytest.importorskip("torch")
    import threading

    from c3.traces.models import ToyDiffusionLM
    from test_c3a_policy import _calibrator

    class Meets(ToyDiffusionLM):
        """Every pass waits until the other worker is in a pass too; alone it gives up after a while."""
        met, barrier = 0, threading.Barrier(2)

        def logits(self, input_ids):
            try:
                self.barrier.wait(.5)
                type(self).met += 1
            except threading.BrokenBarrierError:
                pass
            return super().logits(input_ids)

    cfgs = [{"policy": "c3a", "alpha": 0.3}, {"policy": "topk_conf", "k": 4}, {"policy": "klass", "tau": .3, "eps_kl": 1., "history": 2, "fallback": 1}]
    cal = {"context_logistic": _calibrator()}
    one = _sweep(tmp_path / "one", ToyDiffusionLM(noise_dispersion=0.3), cfgs, calibrators=cal)
    two = _sweep(tmp_path / "two", Meets(noise_dispersion=0.3), cfgs, calibrators=cal, workers=2)
    assert Meets.met > 10
    assert _by_pair(one) == _by_pair(two) and len(_read(two)) == 9
    workers = [json.loads((p.parent / "t12.shard0of1.meta.json").read_text())["starts"][0]["workers"] for p in (one, two)]
    assert workers == [1, 2]
    two.write_text("".join(two.read_text().splitlines(True)[:4]))                 # a job cut off, resumed by three
    _sweep(tmp_path / "two", ToyDiffusionLM(noise_dispersion=0.3), cfgs, calibrators=cal, workers=3)
    assert _by_pair(one) == _by_pair(two) and len(_read(two)) == 9


def test_an_error_in_one_worker_ends_the_run(tmp_path):
    pytest.importorskip("torch")
    from c3.traces.models import ToyDiffusionLM

    class Breaks(ToyDiffusionLM):
        says = "a bug"

        def logits(self, input_ids):
            if input_ids.shape[1] == len(task_prompt("gsm8k", _recs()[1], ChatTok())) + 16:
                raise RuntimeError(self.says)
            return super().logits(input_ids)

    cfg = [{"policy": "topk_conf", "k": 4}]
    with pytest.raises(RuntimeError, match="a bug"):
        _sweep(tmp_path / "a", Breaks(), cfg, workers=2)

    class Full(Breaks):
        says = "CUDA out of memory"

    # Alone it is a failure of this problem; beside another worker it may be the other's, so nothing is recorded.
    assert [r["error"] is None for r in _read(_sweep(tmp_path / "b", Full(), cfg))] == [True, False, True]
    with pytest.raises(SystemExit, match="--workers 1"):
        _sweep(tmp_path / "c", Full(), cfg, workers=2)
    assert all(r["error"] is None for r in _read(tmp_path / "c" / "out" / "t12.shard0of1.jsonl"))


def test_c3a_runs_through_the_sweep_and_logs_every_step(tmp_path):
    pytest.importorskip("torch")
    from c3.traces.models import ToyDiffusionLM
    from test_c3a_policy import _calibrator

    path = _sweep(tmp_path, ToyDiffusionLM(noise_dispersion=0.3), [{"policy": "c3a", "alpha": 0.3}],
                  calibrators={"context_logistic": _calibrator()})
    for r in _read(path):
        steps = r["c3a_steps"]
        assert len(steps) == r["n_forward"] and sum(s["n_commit"] for s in steps) == 16
        # The logged probability is the calibrator's at the logged ell and that step's state.
        want = [float(_calibrator().predict_arrays(np.array([e]), {
            k: v for k, v in steps[t].items() if k in ("median_ell", "mask_rate", "log_n_masked")})[0])
            for e, t in zip(r["commit_ell"], r["commit_step"])]
        assert r["commit_pi"] == pytest.approx(want, abs=1e-4)
        assert steps[0]["mask_rate"] == 1.0 and steps[0]["log_n_masked"] == pytest.approx(np.log(16))


# --------------------------------------------------------------------------- #
# C3a and C3b in one run: one calibrator per kind
# --------------------------------------------------------------------------- #

def _calibrator_files(tmp_path):
    """A saved calibrator of each kind, as the two fit scripts write them."""
    from c3.calibrators import PositionLogistic
    from test_c3a_policy import _calibrator

    rng = np.random.default_rng(4)
    ell, margin = rng.normal(0, 3, 1200), rng.uniform(0, 1, 1200)
    agree = (rng.uniform(size=1200) < 1 / (1 + np.exp(-(0.5 * ell + 2 * (margin - 0.5))))) * 1.0
    pos = PositionLogistic(position_features=("margin",), field_features=()).fit(
        ell, agree, {"margin": margin})
    paths = []
    for name, cal in (("a.json", _calibrator()), ("b.json", pos)):
        (tmp_path / name).write_text(json.dumps({"calibrator": cal.to_dict(),
                                                 "traces": {"dataset": "gsm8k-train",
                                                            "block_length": 8}}))
        paths.append(str(tmp_path / name))
    return paths


def test_a_block_progress_fit_is_refused_at_another_decode_length(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"calibrator": {"kind": "position_logistic"}, "gen_length": 256,
                             "field_features": ["block_progress"],
                             "traces": {"dataset": "gsm8k-train", "block_length": 32}}))
    run_t12.check_calibrators([str(f)], "gsm8k", "all", gen_length=256)
    with pytest.raises(SystemExit, match="256 slots"):
        run_t12.check_calibrators([str(f)], "gsm8k", "all", gen_length=128)


def test_each_calibrated_policy_gets_the_calibrator_of_its_kind(tmp_path):
    from c3.calibrators import ContextLogistic, PositionLogistic

    a, b = _calibrator_files(tmp_path)
    for paths in ([a, b], [b, a]):                       # the order of the flags is irrelevant
        cals = run_t12.load_calibrators(paths)
        c3a = run_t12.build_policy({"policy": "c3a", "alpha": 0.1}, cals)
        c3b = run_t12.build_policy({"policy": "c3b", "beta": 0.1}, cals)
        assert isinstance(c3a.calibrator, ContextLogistic)
        assert isinstance(c3b.calibrator, PositionLogistic)


def test_two_calibrators_of_one_kind_are_refused_naming_both(tmp_path):
    a, _ = _calibrator_files(tmp_path)
    copy = tmp_path / "a_again.json"
    copy.write_text(Path(a).read_text())
    with pytest.raises(SystemExit) as exc:
        run_t12.load_calibrators([a, str(copy)])
    assert a in str(exc.value) and str(copy) in str(exc.value)


@pytest.mark.parametrize("policy,have,kind,script", [
    ("c3b", 0, "position_logistic", "fit_c3b_calibrator.py"),
    ("c3a", 1, "context_logistic", "fit_c3a_calibrator.py")])
def test_a_missing_kind_is_refused_naming_the_fit_script(tmp_path, policy, have, kind, script):
    cals = run_t12.load_calibrators([_calibrator_files(tmp_path)[have]])
    knob = {"c3a": "alpha", "c3b": "beta"}[policy]
    with pytest.raises(SystemExit) as exc:
        run_t12.build_policy({"policy": policy, knob: 0.1}, cals)
    msg = str(exc.value)
    assert policy in msg and kind in msg and script in msg


def test_every_calibrated_policy_has_a_kind_and_an_unmapped_one_is_refused(tmp_path, monkeypatch):
    from c3.decode.policies import CALIBRATED

    assert set(CALIBRATED) <= set(run_t12.CALIBRATOR_KIND)
    cals = run_t12.load_calibrators(_calibrator_files(tmp_path))
    monkeypatch.delitem(run_t12.CALIBRATOR_KIND, "c3b")
    with pytest.raises(SystemExit, match="CALIBRATOR_KIND"):
        run_t12.build_policy({"policy": "c3b", "beta": 0.1}, cals)


def _run_main(tmp_path, monkeypatch, configs, calibrator_paths):
    """run_t12.main() on the CPU toy; returns the meta it wrote."""
    import c3.data.tasks
    import c3.traces.models

    def build(*args, **kw):
        model = c3.traces.models.ToyDiffusionLM(noise_dispersion=0.3)
        model.tokenizer = ChatTok()
        return model

    monkeypatch.setattr(c3.data.tasks, "load_task", lambda task, path=None: _recs(1))
    monkeypatch.setattr(c3.traces.models, "build_model", build)
    monkeypatch.setattr(c3.traces.models, "set_deterministic", lambda seed: {})
    grid = tmp_path / "grid.json"
    grid.write_text(json.dumps(configs))
    argv = ["run_t12.py", "--task", "gsm8k", "--half", "all", "--configs", str(grid),
            "--gen-length", "16", "--block-length", "8", "--out-dir", str(tmp_path / "out")]
    for p in calibrator_paths:
        argv += ["--calibrator", p]
    monkeypatch.setattr(sys, "argv", argv)
    assert run_t12.main() == 0
    assert all(r["error"] is None for r in _read(tmp_path / "out" / "t12.shard0of1.jsonl"))
    return json.loads((tmp_path / "out" / "t12.shard0of1.meta.json").read_text())


def test_one_calibrator_still_writes_a_string_digest(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    a, _ = _calibrator_files(tmp_path)
    meta = _run_main(tmp_path, monkeypatch, [{"policy": "c3a", "alpha": 0.3}], [a])
    digest = run_t12.sha256_file(a)
    assert isinstance(digest, str) and meta["calibrator_sha256"] == digest
    assert meta["calibrator"] == a
    assert meta["calibrator_sha256_by_kind"] == {"context_logistic": digest}


def test_one_run_scores_c3a_and_c3b_and_records_both_digests(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    a, b = _calibrator_files(tmp_path)
    meta = _run_main(tmp_path, monkeypatch,
                     [{"policy": "c3a", "alpha": 0.3}, {"policy": "c3b", "beta": 0.3}], [a, b])
    assert meta["calibrator_sha256"] is None and meta["calibrator"] is None
    assert meta["calibrator_sha256_by_kind"] == {"context_logistic": run_t12.sha256_file(a),
                                                 "position_logistic": run_t12.sha256_file(b)}
    assert meta["calibrator_by_kind"] == {"context_logistic": a, "position_logistic": b}


def test_resume_compares_the_digests_by_kind_and_accepts_an_older_meta(tmp_path):
    path = tmp_path / "t12.shard0of1.meta.json"
    two = {"context_logistic": "x", "position_logistic": "y"}
    run_t12.open_run(path, _meta(calibrator_sha256_by_kind=two), False)
    with pytest.raises(SystemExit, match="calibrator_sha256_by_kind"):    # both digests None
        run_t12.open_run(path, _meta(calibrator_sha256_by_kind={**two, "position_logistic": "z"}),
                         False)
    path.unlink()
    run_t12.open_run(path, _meta(calibrator_sha256="x"), False)           # no by-kind key
    new = _meta(calibrator_sha256="x", calibrator_sha256_by_kind={"context_logistic": "x"})
    assert len(run_t12.open_run(path, new, False)["starts"]) == 2
    with pytest.raises(SystemExit, match="calibrator_sha256"):
        run_t12.open_run(path, _meta(calibrator_sha256="w",
                                     calibrator_sha256_by_kind={"context_logistic": "w"}), False)


# --------------------------------------------------------------------------- #
# OSDT: Phase 1 to a file, the file into the sweep
# --------------------------------------------------------------------------- #

def _osdt_run(**over):
    run = {"model": "toy", "model_revision": None, "precision": "fp32", "task": "gsm8k",
           "gen_length": 16, "block_length": 8, "prompt": {"format": "chat", "fewshot": 0}}
    return {**run, **over}


def _profiled(tmp_path, doc_id=0, task="gsm8k-train"):
    from c3.traces.models import ToyDiffusionLM

    rec = _recs(3)[doc_id]
    path = tmp_path / "osdt.json"
    written = run_t12.profile_osdt_file(ToyDiffusionLM(noise_dispersion=0.3), rec,
                                        task_prompt("gsm8k", rec, ChatTok()), _osdt_run(task=task),
                                        path)
    return path, written


def test_a_profiled_schedule_survives_the_file_with_integer_blocks(tmp_path):
    """JSON makes the block keys strings.  Left so, OSDT.schedule.get(0) misses at every
    block and the policy is the static tau again, with no error."""
    pytest.importorskip("torch")
    path, written = _profiled(tmp_path)
    got = run_t12.load_osdt_schedule(path, _osdt_run())
    assert sorted(got["schedule"]) == [0, 1]                       # 16 tokens, blocks of 8
    assert {str(k): v for k, v in got["schedule"].items()} == written["schedule"]
    policy = run_t12.build_policy({"policy": "osdt", "kappa": 1.0, "eps": 0.0}, osdt=got)

    class Ctx:
        block, block_step = 1, 0
    assert policy.tau_eff(Ctx) == pytest.approx(got["schedule"][1])


@pytest.mark.parametrize("field,value", [("precision", "fp16"), ("task", "mbpp"),
                                         ("block_length", 32), ("model", "other")])
def test_a_schedule_from_another_setting_is_refused(tmp_path, field, value):
    pytest.importorskip("torch")
    path, _ = _profiled(tmp_path)
    with pytest.raises(SystemExit, match=field):
        run_t12.load_osdt_schedule(path, _osdt_run(**{field: value}))


def test_a_schedule_profiled_on_a_report_problem_is_refused(tmp_path):
    pytest.importorskip("torch")
    path, _ = _profiled(tmp_path, doc_id=1, task="gsm8k")
    with pytest.raises(SystemExit, match="split manifest"):
        run_t12.load_osdt_schedule(path, _osdt_run())
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"0": 0, "1": 1, "2": 0}))
    manifest.with_suffix(".meta.json").write_text(json.dumps({"task": "gsm8k"}))
    with pytest.raises(SystemExit, match="fit half"):
        run_t12.load_osdt_schedule(path, _osdt_run(), manifest)
    manifest.write_text(json.dumps({"0": 1, "1": 0, "2": 1}))
    assert run_t12.load_osdt_schedule(path, _osdt_run(), manifest)["doc_id"] == 1


def test_osdt_runs_through_the_sweep_and_is_refused_without_a_schedule(tmp_path):
    pytest.importorskip("torch")
    from c3.traces.models import ToyDiffusionLM

    cfg = [{"policy": "osdt", "kappa": 0.75, "eps": 0.2}]
    with pytest.raises(SystemExit, match="--osdt-schedule"):
        _sweep(tmp_path, ToyDiffusionLM(), cfg)
    assert not (tmp_path / "out").exists(), "a refused grid must not open a run"
    sched = run_t12.load_osdt_schedule(_profiled(tmp_path)[0], _osdt_run())
    recs = _read(_sweep(tmp_path, ToyDiffusionLM(noise_dispersion=0.3), cfg, osdt=sched))
    assert [r["error"] for r in recs] == [None] * 3 and all(r["n_committed"] == 16 for r in recs)


def test_humaneval_takes_mbpp_s_schedule_and_never_its_own(tmp_path):
    pytest.importorskip("torch")
    path, _ = _profiled(tmp_path, task="mbpp-train")
    assert run_t12.load_osdt_schedule(path, _osdt_run(task="humaneval"))["task"] == "mbpp-train"
    path, _ = _profiled(tmp_path, task="humaneval")
    with pytest.raises(SystemExit, match="task"):
        run_t12.load_osdt_schedule(path, _osdt_run(task="humaneval"))


def test_a_schedule_s_problem_is_checked_against_the_same_files(tmp_path):
    pytest.importorskip("torch")
    path, _ = _profiled(tmp_path, task="gsm8k")
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"0": 0}))
    manifest.with_suffix(".meta.json").write_text(json.dumps({"task": "gsm8k"}))
    assert run_t12.load_osdt_schedule(path, _osdt_run(), manifest)
    for f in ("task_jsonl_sha256", "manifest_sha256"):
        with pytest.raises(SystemExit, match=f):
            run_t12.load_osdt_schedule(path, _osdt_run(**{f: "other"}), manifest)
    with pytest.raises(SystemExit, match="gsm8k-train"):       # a full-test sweep
        run_t12.load_osdt_schedule(path, _osdt_run(), manifest, half="all")


@pytest.mark.parametrize("dataset,task,half,ok", [
    ("gsm8k", "gsm8k", "report", True), ("gsm8k", "gsm8k", "all", False),
    ("gsm8k-train", "gsm8k", "all", True), ("mbpp", "gsm8k", "report", False),
    ("mbpp-train", "humaneval", "all", True), ("gsm8k-train", "humaneval", "all", False),
    (None, "gsm8k", "report", False), ("humaneval", "humaneval", "all", False)])
def test_a_calibrator_must_be_fitted_on_this_task_s_fitting_data(tmp_path, dataset, task, half, ok):
    p = tmp_path / "cal.json"
    p.write_text(json.dumps({"traces": {"dataset": dataset}}))
    if ok:
        run_t12.check_calibrators([str(p)], task, half)
    else:
        with pytest.raises(SystemExit, match="fitted on"):
            run_t12.check_calibrators([str(p)], task, half)


def test_a_c3b_calibrator_without_block_decoded_traces_is_for_the_fit_half_only(tmp_path):
    p = tmp_path / "cal.json"

    def write(**traces):
        p.write_text(json.dumps({"calibrator": {"kind": "position_logistic"},
                                 "traces": {"dataset": "gsm8k-train", **traces}}))

    write()
    run_t12.check_calibrators([str(p)], "gsm8k", "fit")
    for half in ("report", "all"):
        with pytest.raises(SystemExit, match="block_length None"):
            run_t12.check_calibrators([str(p)], "gsm8k", half)
    write(block_length=32)
    run_t12.check_calibrators([str(p)], "gsm8k", "all")
    with pytest.raises(SystemExit, match="blocks of 64"):
        run_t12.check_calibrators([str(p)], "gsm8k", "all", None, 64)


def test_run_t12_refuses_the_train_manifest_for_a_test_run(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "run_t12.py", "--task", "gsm8k", "--half", "fit", "--configs", "x.json", "--out-dir",
        str(tmp_path), "--manifest", str(ROOT / "artifacts/split_manifest_gsm8k-train.json")])
    with pytest.raises(SystemExit, match="doc_ids collide"):
        run_t12.main()


def test_a_grid_is_refused_with_other_inputs_than_its_knobs_were_set_with(tmp_path):
    grid = tmp_path / "g.json"
    run = {"task": "gsm8k", "half": "report", "model": "m", "calibrator_sha256_by_kind": None}
    grid.write_text(json.dumps({"task": "gsm8k", "configs": [],
                                "calibration": {"osdt_schedule_sha256": "s1", "model": "m"}}))
    run_t12.check_grid_inputs(grid, {**run, "osdt_schedule_sha256": "s1"})
    with pytest.raises(SystemExit, match="osdt_schedule_sha256"):
        run_t12.check_grid_inputs(grid, {**run, "osdt_schedule_sha256": "s2"})
    with pytest.raises(SystemExit, match="set with model m"):
        run_t12.check_grid_inputs(grid, {**run, "osdt_schedule_sha256": "s1", "model": "n"})
    grid.write_text(json.dumps([]))                    # a bare list of configurations
    run_t12.check_grid_inputs(grid, {})


@pytest.mark.parametrize("task", ["gsm8k", "mbpp", "humaneval"])
def test_a_full_test_sweep_refuses_knobs_set_on_test_problems(tmp_path, task):
    run = {"task": task, "half": "all", "model": "m", "calibrator_sha256_by_kind": {"k": "c"},
           "osdt_schedule_sha256": None}
    for name in ("gsm8k", "mbpp"):                     # set on split 0 of the test sets
        with pytest.raises(SystemExit, match="fitted on"):
            run_t12.check_grid_inputs(ROOT / f"prereg/t12_grid_{name}.json", run)
    grid = tmp_path / "g.json"
    cal = {"model": "m", "calibrator_sha256_by_kind": {"k": "c"}}
    fit_task = "gsm8k-train" if task == "gsm8k" else "mbpp-train"
    grid.write_text(json.dumps({"task": fit_task, "configs": [], "calibration": cal}))
    run_t12.check_grid_inputs(grid, run)
    del cal["calibrator_sha256_by_kind"]
    grid.write_text(json.dumps({"task": fit_task, "configs": [], "calibration": cal}))
    with pytest.raises(SystemExit, match="calibrator_sha256_by_kind"):
        run_t12.check_grid_inputs(grid, run)


def test_a_calibrator_of_another_model_is_refused(tmp_path):
    p = tmp_path / "cal.json"
    p.write_text(json.dumps({"traces": {"dataset": "gsm8k-train", "model": "dream-7b-instruct"}}))
    run_t12.check_calibrators([str(p)], "gsm8k", "all", "dream-7b-instruct")
    with pytest.raises(SystemExit, match="decodes llada-8b-instruct"):
        run_t12.check_calibrators([str(p)], "gsm8k", "all", "llada-8b-instruct")


def test_the_train_manifest_selects_the_problems_the_test_set_does_not_repeat():
    recs = [{"doc_id": i} for i in range(464)]
    man = ROOT / "artifacts/split_manifest_mbpp-train.json"
    got = [r["doc_id"] for r in run_t12.select_records(recs, man, "fit", 0, 0, 1, train=True)]
    assert len(got) == 459 and not {1, 57, 72, 103, 271} & set(got)
    shards = [run_t12.select_records(recs, man, "fit", 0, s, 4, train=True) for s in range(4)]
    assert sorted(r["doc_id"] for s in shards for r in s) == got
    with pytest.raises(KeyError):                       # a test set's manifest must be complete
        run_t12.select_records(recs, man, "fit", 0, 0, 1)


def test_the_first_problems_schedule_keeps_its_name_when_more_are_profiled(tmp_path):
    got = [p.name for p in run_t12.profile_paths(tmp_path / "osdt_m_gsm8k-train.json", 3)]
    assert got == ["osdt_m_gsm8k-train.json", "osdt_m_gsm8k-train_p2.json", "osdt_m_gsm8k-train_p3.json"]


def test_profiling_needs_a_limit(monkeypatch):
    monkeypatch.setattr("sys.argv", ["run_t12.py", "--model", "llada-8b-instruct", "--precision", "fp16", "--task",
                                     "gsm8k-train", "--half", "fit", "--profile-osdt", "x.json",
                                     "--out-dir", "o", "--manifest", "m.json"])
    with pytest.raises(SystemExit, match="give --limit"):
        run_t12.main()
