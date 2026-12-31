"""G1: fitting and freezing the C3b per-position calibrator on the fit half of a trace.

Two things matter beyond the C3a pipeline these tests inherit.  The traces must really
carry the per-position columns -- ``read_trace_table`` skips names a file lacks, so a
trace collected before ``margin`` and ``entropy`` were recorded would quietly fit a C3b
that is C3a with extra steps.  And the headline diagnostic must be the *within-state*
ranking, since separating easy states from hard ones changes no commit.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from c3.calibrators import POSITION_FEATURES, PositionLogistic
from c3.sim.trajectories import simulate_design

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location(
        "fit_c3b", ROOT / "scripts" / "fit_c3b_calibrator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _trace(tmp_path, with_position_features=True):
    """A simulated trace plus per-position columns, margin carrying real signal."""
    df = simulate_design("noisy", n_docs=60, doc_len=64, ks=(2, 4), matched=False, seed=5)
    df["policy"] = np.where(df["mask_kind"] == "decoder", "topk_conf", "")
    # The simulator gives doc_len and span_start but not span_len; the generated span
    # runs to the end of the document, as it does in the real traces.
    df["span_len"] = df["doc_len"] - df["span_start"]
    if with_position_features:
        rng = np.random.default_rng(11)
        n = len(df)
        # margin tracks agreement beyond what ell explains, so a per-position fit has
        # something to find; entropy is noise, so a useless feature is covered too.
        df["margin"] = np.clip(0.5 + 0.35 * (df["agree"].to_numpy() - 0.5) * 2
                               + rng.normal(0, 0.12, n), 0.0, 1.0)
        df["entropy"] = rng.uniform(0.0, 5.0, n)
    path = tmp_path / "trace.parquet"
    df.to_parquet(path, index=False)
    docs = sorted(df["doc_id"].unique())
    man = tmp_path / "split_manifest_task.json"
    man.write_text(json.dumps({str(d): int(d % 2) for d in docs}))
    path.with_suffix(".meta.json").write_text(json.dumps({"dataset": "task"}))
    man.with_suffix(".meta.json").write_text(json.dumps({"task": "task"}))
    return df, path, man


def _run(path, man, out, *extra):
    return subprocess.run(
        [sys.executable, "scripts/fit_c3b_calibrator.py", "--traces", str(path),
         "--manifest", str(man), "--arms", "decoder:topk_conf:k2", "decoder:topk_conf:k4",
         "--n-boot", "100", "--out", str(out), *extra],
        cwd=ROOT, capture_output=True, text=True)


def test_fit_reads_only_the_fit_half_and_freezes_a_loadable_calibrator(tmp_path):
    df, path, man = _trace(tmp_path)
    out = tmp_path / "c3" / "toy_fp32_c3b-task.json"
    p = _run(path, man, out)
    assert p.returncode == 0, p.stderr

    rec = json.loads(out.read_text())
    fit_docs = [d for d in df["doc_id"].unique() if d % 2 == 0]
    dec = df[(df["mask_kind"] == "decoder") & df["doc_id"].isin(fit_docs)]
    assert rec["n_fit_docs"] == len(fit_docs) and rec["n_fit_positions"] == len(dec)
    assert rec["position_features"] == list(POSITION_FEATURES)
    assert rec["split"]["fit_half"] == 0 and "git_commit" in rec["provenance"]

    chk = rec["dev_check"]
    assert chk["n_dev_fit_docs"] + chk["n_dev_eval_docs"] == len(fit_docs)
    auc = chk["within_state_auc"]
    assert {"ell", "raw", "c3b", "c3a"} <= set(auc)
    assert auc["c3b"]["n_states"] > 0 and auc["c3b"]["n_pairs"] > 0
    # ell is C3a's order exactly, so these two must agree to numerical noise; if they
    # ever drifted apart the comparison C3b is judged on would be meaningless.
    assert auc["raw"]["macro"] == pytest.approx(auc["ell"]["macro"], abs=1e-9)

    cal = PositionLogistic.load(out)
    assert set(cal.used) == set(rec["feature_quantiles"])
    for name, q in rec["feature_quantiles"].items():
        r = cal.feature_ranges[name]
        assert r["min"] <= q["p05"] <= q["p50"] <= q["p95"] <= r["max"]
    assert rec["structural_features"] == ["log_dist_unmasked", "block_rel_pos"]
    got = cal.predict_arrays(np.array([-2.0, 0.0, 3.0]),
                             {"margin": 0.5, "entropy": 2.0, "median_ell": 0.5,
                              "mask_rate": 0.4, "log_n_masked": np.log(20),
                              "log_dist_unmasked": np.log1p([1.0, 3.0, 9.0]),
                              "block_rel_pos": [0.0, 0.5, 0.9]})
    assert np.all((got > 0) & (got < 1))


def test_margin_earns_its_place_on_the_within_state_ranking(tmp_path):
    """The trace is built so margin carries signal ell does not; the fit must find it."""
    _, path, man = _trace(tmp_path)
    out = tmp_path / "c3b.json"
    # Structural features off, so this isolates what margin alone is worth.
    assert _run(path, man, out, "--structural-features").returncode == 0
    auc = json.loads(out.read_text())["dev_check"]["within_state_auc"]
    assert auc["c3b"]["macro"] > auc["ell"]["macro"] + 0.02


def test_a_trace_without_the_per_position_columns_is_refused(tmp_path):
    """read_trace_table skips absent names, so this would otherwise fit a silent C3a."""
    _, path, man = _trace(tmp_path, with_position_features=False)
    p = _run(path, man, tmp_path / "x.json")
    assert p.returncode != 0
    out = p.stdout + p.stderr
    assert "margin" in out and "recollect" in out


def test_dropping_the_missing_feature_is_the_documented_way_out(tmp_path):
    _, path, man = _trace(tmp_path, with_position_features=False)
    out = tmp_path / "x.json"
    p = _run(path, man, out, "--position-features", "--structural-features")  # none at all
    assert p.returncode == 0, p.stderr
    rec = json.loads(out.read_text())
    assert rec["position_features"] == [] and rec["structural_features"] == []


def test_fit_refuses_when_no_fit_half_rows_match(tmp_path):
    _, path, man = _trace(tmp_path)
    p = _run(path, man, tmp_path / "x.json", "--arms", "decoder:topk_conf:k8")
    assert p.returncode != 0 and "no fit-half rows" in (p.stdout + p.stderr)


# ------------------------------------------------- the ranking metric itself


class _Rows:
    """The minimum within_state_auc reads: state ids and the agreement labels."""

    def __init__(self, state_id, agree):
        self.pos = type("P", (), {"state_id": np.asarray(state_id),
                                  "agree": np.asarray(agree, dtype=np.float64)})()


def test_within_state_auc_ignores_what_only_separates_states():
    """A score that ranks states perfectly but is flat inside each one changes no commit,
    and must read as chance.  A pooled AUC would call it perfect."""
    mod = _module()
    state = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    agree = np.array([1, 1, 1, 0, 1, 0, 0, 0])      # state 0 is the easy one
    score = np.where(state == 0, 9.0, 1.0)          # constant within each state
    got = mod.within_state_auc(score, _Rows(state, agree))
    assert got["macro"] == pytest.approx(0.5)
    assert got["n_states"] == 2


def test_within_state_auc_is_one_for_the_right_order_and_zero_for_the_reverse():
    mod = _module()
    state = np.array([0, 0, 0, 1, 1, 1])
    agree = np.array([1, 1, 0, 1, 0, 0])
    perfect = np.array([2.0, 1.0, 0.0, 2.0, 1.0, 0.0])
    assert mod.within_state_auc(perfect, _Rows(state, agree))["macro"] == pytest.approx(1.0)
    assert mod.within_state_auc(-perfect, _Rows(state, agree))["macro"] == pytest.approx(0.0)


def test_a_state_with_no_disagreement_contributes_no_pair():
    mod = _module()
    state = np.array([0, 0, 1, 1])
    agree = np.array([1, 1, 1, 0])                  # state 0 has no negative
    got = mod.within_state_auc(np.array([1.0, 2.0, 2.0, 1.0]), _Rows(state, agree))
    assert got["n_states"] == 1 and got["n_pairs"] == 1
    assert got["macro"] == pytest.approx(1.0)


# ------------------------------------------------- what beta actually buys


def test_budget_realisation_replays_the_policy_and_counts_the_errors():
    """A perfectly calibrated pi_hat must predict the errors it makes.

    Every position carries pi_hat = 0.9, so each commit is priced at 0.1; beta = 0.25
    buys two per state.  One of the two committed positions in each state disagrees, so
    the realised count is 1.0 against a predicted 0.2 -- a ratio of 5, which is what an
    over-confident calibrator looks like in this check.
    """
    mod = _module()
    state = np.array([0, 0, 0, 1, 1, 1])
    agree = np.array([1, 0, 1, 1, 0, 1])
    rows = _Rows(state, agree)
    got = mod.budget_realisation(np.full(6, 0.9), rows, [0.25])[0]
    assert got["mean_commit"] == pytest.approx(2.0)
    assert got["predicted_errors_per_step"] == pytest.approx(0.2)
    assert got["realised_errors_per_step"] == pytest.approx(1.0)
    assert got["ratio"] == pytest.approx(5.0)


def test_budget_realisation_is_honest_when_the_calibrator_is():
    """pi_hat equal to the truth: predicted and realised must agree up to sampling."""
    mod = _module()
    rng = np.random.default_rng(7)
    n_states, per = 400, 8
    state = np.repeat(np.arange(n_states), per)
    p = rng.uniform(0.75, 0.999, n_states * per)
    agree = (rng.uniform(size=p.size) < p).astype(float)
    got = mod.budget_realisation(p, _Rows(state, agree), [0.3])[0]
    assert got["ratio"] == pytest.approx(1.0, abs=0.25)


def test_a_bigger_budget_commits_more_and_predicts_more():
    mod = _module()
    rng = np.random.default_rng(8)
    state = np.repeat(np.arange(200), 6)
    p = rng.uniform(0.8, 0.99, state.size)
    agree = (rng.uniform(size=p.size) < p).astype(float)
    got = mod.budget_realisation(p, _Rows(state, agree), [0.05, 0.2, 0.6])
    assert [g["mean_commit"] for g in got] == sorted(g["mean_commit"] for g in got)
    assert [g["predicted_errors_per_step"] for g in got] == sorted(
        g["predicted_errors_per_step"] for g in got)


def test_the_diagnostic_uses_the_policy_rule_itself():
    """If these drifted apart the check would validate a rule the decoder does not use."""
    from c3.decode.policies import C3b, StepContext, budget_prefix

    p = np.array([0.95, 0.6, 0.99, 0.9])
    order, n, spent = budget_prefix(p, 0.2)
    got_order, got_n = C3b(beta=0.2, calibrator=_FixedP(p)).select(
        {"ell": np.zeros(4)}, StepContext(step=0, positions=np.arange(4)))
    assert list(got_order) == list(order) and got_n == n
    assert spent == pytest.approx(float(np.cumsum(1 - p[order])[n - 1]))


class _FixedP:
    def __init__(self, p):
        self.p = np.asarray(p, dtype=np.float64)
        self.used = []
        self.feature_ranges = None

    def predict_arrays(self, ell, feats):
        return self.p


def test_ties_score_a_half():
    """Two positions a policy cannot tell apart are a coin flip, not a win."""
    got = _module().within_state_auc(np.ones(4), _Rows([0, 0, 0, 0], [1, 1, 0, 0]))
    assert got["macro"] == pytest.approx(0.5)


# --------------------------------------------- the conformal budget's split


def test_the_calibrator_and_the_budget_use_disjoint_documents(tmp_path):
    """Split conformal, and the reason the guarantee means anything.

    If pi_hat were fitted on the documents beta is calibrated on, the calibration losses
    would come from a calibrator that had seen each of them while a report-half
    document's would not.  They would not be exchangeable, R_n would be optimistic and
    beta_hat would come out too large -- which is exactly what happened before this split
    went in: on the real MBPP fit half beta_hat at alpha = 0.025 fell from 0.3705 to
    0.2954 once the two halves were separated.
    """
    from c3.frame import hash_halves

    _, path, man = _trace(tmp_path)
    out = tmp_path / "c3b.json"
    assert _run(path, man, out).returncode == 0
    rec = json.loads(out.read_text())

    fit_docs = np.array(sorted(int(d) for d, h in json.loads(man.read_text()).items()
                               if int(h) == 0))
    half = hash_halves(fit_docs, rec["crc"]["conformal_seed"])
    model, calib = fit_docs[half == 0], fit_docs[half == 1]
    assert set(model) & set(calib) == set(), "the two halves overlap"
    assert rec["n_calibrator_docs"] == model.size
    assert rec["crc"]["levels"][0]["n_units"] == calib.size
    assert model.size + calib.size == rec["n_fit_docs"]


def test_the_conformal_seed_differs_from_the_dev_check_seed(tmp_path):
    """Sharing seed 1 would make the calibration half the dev-eval half, so the number
    reported as held-out and the number beta was tuned on would be the same rows."""
    _, path, man = _trace(tmp_path)
    out = tmp_path / "c3b.json"
    assert _run(path, man, out).returncode == 0
    assert json.loads(out.read_text())["crc"]["conformal_seed"] != 1


def test_the_split_cost_is_recorded_so_it_can_be_judged(tmp_path):
    _, path, man = _trace(tmp_path)
    out = tmp_path / "c3b.json"
    assert _run(path, man, out).returncode == 0
    cost = json.loads(out.read_text())["crc"]["split_cost"]
    assert cost["n_model_docs"] > 0 and cost["n_calibration_docs"] > 0
    assert 0.0 <= cost["frozen_top1_on_calibration_half"] <= 1.0
    assert "upper bound" in cost["note"]


# --- the active-block restriction -------------------------------------------------
# c3.decode.loop scores only the lowest masked block and drains it before the next
# begins; the traces have no blocks at all.  active_block_mask names the rows that
# survive that difference, so these pin down what it selects and that the structural
# features are still measured against the full canvas.

def _fit_mod():
    spec = importlib.util.spec_from_file_location(
        "fit_c3b", Path(__file__).resolve().parents[1] / "scripts" / "fit_c3b_calibrator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_active_block_is_the_lowest_masked_block_of_each_state():
    import pandas as pd

    mod = _fit_mod()
    df = pd.DataFrame({      # state 7 spans blocks 0/1/2; state 9 sits wholly in block 1
        "doc_id":     [3, 3, 3, 3, 3, 3],
        "state_id":   [7, 7, 7, 7, 9, 9],
        "position":   [10, 11, 70, 102, 45, 50],
        "span_start": [10, 10, 10, 10, 10, 10],
    })                       # offsets 0,1,60,92 -> blocks 0,0,1,2 | 35,40 -> blocks 1,1
    keep = mod.active_block_mask(df, 32)
    assert list(keep) == [True, True, False, False, True, True]


def test_a_state_entirely_inside_one_block_keeps_every_row():
    import pandas as pd

    mod = _fit_mod()
    df = pd.DataFrame({"doc_id": [2, 2, 2], "state_id": [1, 1, 1],
                       "position": [5, 6, 7], "span_start": [0, 0, 0]})
    assert mod.active_block_mask(df, 32).all()


def test_the_restriction_drops_rows_and_is_recorded(tmp_path):
    _, path, man = _trace(tmp_path)
    full, cut = tmp_path / "full.json", tmp_path / "cut.json"
    assert _run(path, man, full).returncode == 0
    assert _run(path, man, cut, "--active-block-only").returncode == 0
    a, b = json.loads(full.read_text()), json.loads(cut.read_text())
    assert b["active_block_only"] is True and a["active_block_only"] is False
    assert b["n_fit_positions"] < a["n_fit_positions"]
    assert b["n_fit_docs"] == a["n_fit_docs"], "whole documents must not be dropped"


def test_the_distance_is_measured_before_the_rows_are_dropped(tmp_path):
    """The canvas a distance is measured against is the state's full masked set.  If the
    restriction ran first, a dropped later block would look unmasked and every surviving
    distance would shrink, so the fitted coefficient would mean something the decoder
    never reproduces."""
    mod = _fit_mod()
    _, path, man = _trace(tmp_path)
    docs = sorted(int(d) for d, h in json.loads(Path(man).read_text()).items() if h == 0)
    kw = dict(structural=("log_dist_unmasked", "block_rel_pos"), block_length=32)
    full = mod.load_fit_rows(path, mod.ARMS, docs, POSITION_FEATURES, **kw)
    cut = mod.load_fit_rows(path, mod.ARMS, docs, POSITION_FEATURES,
                            active_block_only=True, **kw)
    import pandas as pd
    keep = mod.active_block_mask(pd.DataFrame({
        "doc_id": full.pos.doc_id, "state_id": full.pos.state_id,
        "position": full.pos.position,
        "span_start": np.zeros(len(full), np.int64)}), 10 ** 9)
    del keep  # the layout above is a single block; the real check is value equality
    kept = {(int(s), int(p)): float(v) for s, p, v in zip(
        cut.pos.state_id, cut.pos.position, cut.extra["log_dist_unmasked"])}
    for s, p, v in zip(full.pos.state_id, full.pos.position,
                       full.extra["log_dist_unmasked"]):
        got = kept.get((int(s), int(p)))
        if got is not None:
            assert got == pytest.approx(float(v)), (
                "a surviving row's distance changed when the others were dropped")


def test_a_state_id_shared_by_two_documents_is_two_states():
    """Concatenating two shards of a trace collection makes state ids collide across
    documents.  Grouping by the id alone would merge two canvases and give both the
    lower of their block indices -- here doc 7's row at offset 3 is in its own block 0,
    and doc 9's row at offset 6 is in its own block 0 too, so both are active.  Merged,
    doc 9's row would be measured against doc 7's span start, land in block 2, and be
    dropped."""
    import pandas as pd

    mod = _fit_mod()
    df = pd.DataFrame({"doc_id": [7, 9], "state_id": [4, 4],
                       "position": [3, 70], "span_start": [0, 64]})
    assert mod.active_block_mask(df, 32).tolist() == [True, True]


def test_two_states_of_one_document_may_not_share_a_span_start():
    """The pair rescues ids reused across documents.  One document whose rows carry two
    span starts is a corrupt trace, not a sharding artefact, and nothing downstream can
    tell which start a block index was measured from."""
    import pandas as pd

    mod = _fit_mod()
    df = pd.DataFrame({"doc_id": [7, 7], "state_id": [4, 4],
                       "position": [3, 70], "span_start": [0, 64]})
    with pytest.raises(SystemExit, match="more than one span_start"):
        mod.active_block_mask(df, 32)


def test_no_rows_keep_no_rows_rather_than_reducing_an_empty_block():
    """An arm filter can leave the table empty; that is nothing to keep, not a crash."""
    import pandas as pd

    mod = _fit_mod()
    df = pd.DataFrame({"doc_id": [], "state_id": [], "position": [], "span_start": []})
    assert mod.active_block_mask(df, 32).tolist() == []


@pytest.mark.parametrize("dataset,named", [("gsm8k", "gsm8k-train"), (None, "gsm8k"),
                                           ("gsm8k", None)])
def test_a_manifest_of_other_data_is_refused(tmp_path, dataset, named):
    """The train split's manifest calls every id fit, and its ids are the test set's ids."""
    _, path, man = _trace(tmp_path)
    path.with_suffix(".meta.json").write_text(json.dumps({"dataset": dataset}))
    if named is None:
        man.with_suffix(".meta.json").unlink()
    else:
        man.with_suffix(".meta.json").write_text(json.dumps({"task": named}))
    out = tmp_path / "out.json"
    p = subprocess.run([sys.executable, "scripts/fit_c3b_calibrator.py", "--traces", str(path),
                        "--manifest", str(man), "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True)
    assert p.returncode != 0 and "doc_ids collide" in p.stderr and not out.exists()


def test_a_block_decoded_trace_is_fitted_on_its_active_block_only(tmp_path):
    _, path, man = _trace(tmp_path)
    mp = Path(path).with_suffix(".meta.json")
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    mp.write_text(json.dumps({**meta, "config": {"block_length": 32}}))
    p = _run(path, man, tmp_path / "a.json")
    assert p.returncode != 0 and "--active-block-only" in p.stderr
    p = _run(path, man, tmp_path / "a.json", "--active-block-only", "--block-length", "16")
    assert p.returncode != 0 and "--block-length 32" in p.stderr
    p = _run(path, man, tmp_path / "a.json", "--active-block-only")
    assert p.returncode == 0, p.stderr
    assert json.loads((tmp_path / "a.json").read_text())["traces"]["block_length"] == 32


def test_the_active_block_fit_sees_the_state_features_the_decoder_computes(tmp_path):
    """End to end: a block-decoded trace against ``decode`` on the same reference."""
    torch = pytest.importorskip("torch")  # noqa: F841
    from c3.decode.loop import decode
    from c3.calibrators import BLOCK_FEATURES, CHANGE_FEATURES
    from c3.decode.policies import TopKConfidence
    from c3.traces.collect import CollectConfig, Document, collect
    from c3.traces.models import ToyDiffusionLM

    ref = np.random.default_rng(3).integers(0, 50, 24)
    path = tmp_path / "t.parquet"
    collect(ToyDiffusionLM(), [Document(0, ref, dataset="toy")],
            CollectConfig(decoder_k=(2,), include_uniform=False, include_uniform_matched=False,
                          block_length=8), path)
    rows = _fit_mod().load_fit_rows(str(path), ["decoder:topk_conf:k2"], [0], ("margin", *CHANGE_FEATURES),
                                    ("log_dist_unmasked", "block_rel_pos"), 8, active_block_only=True,
                                    block_features=BLOCK_FEATURES, gen_length=24)
    names = (*BLOCK_FEATURES, *CHANGE_FEATURES, "median_ell", "mask_rate", "log_n_masked", "log_dist_unmasked", "block_rel_pos", "margin")
    got = rows.features(names)

    class Spy(TopKConfidence):
        needs_state = needs_structural = needs_block_state = needs_change = True
        seen = []

        def select(self, stats, ctx):
            n = ctx.positions.size
            self.seen.append({**{k: np.full(n, v) for k, v in {**ctx.state, **ctx.block_state}.items()},
                              **{k: np.asarray(stats[k]) for k in names if k in stats}})
            return super().select(stats, ctx)

    model = ToyDiffusionLM()
    model.set_reference(ref)
    decode(model, np.full(24, model.mask_token_id), Spy(2), block_length=8, teacher=ref)
    for f in names:
        want = np.concatenate([s[f] for s in Spy.seen])
        assert got[f] == pytest.approx(want, abs=1e-4), f
    assert got["no_prev"].any() and not got["no_prev"].all() and got["top1_changed"].any()
