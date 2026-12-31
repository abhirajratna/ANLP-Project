"""The active-block audit of C3b's budgets, and the G1 benchmark that carries it."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import c3_g1_benchmark as bench
import c3b_active_block_audit as audit
from fit_c3b_calibrator import top1_gain
from c3.crc import budget_loss_matrix


class _Pos:
    def __init__(self, **kw):
        self.__dict__.update({k: np.asarray(v) for k, v in kw.items()})


class _Rows:
    def __init__(self, pos):
        self.pos = pos

    def select(self, m):
        return _Rows(_Pos(**{k: v[m] for k, v in self.pos.__dict__.items()}))

    def features(self, names):
        return {}


class _Cal:
    position_features = field_features = ()

    def predict_arrays(self, ell, feats):
        return 1.0 / (1.0 + np.exp(-ell))


def _rows():
    rng = np.random.default_rng(0)
    n = 240
    return _Rows(_Pos(ell=rng.normal(size=n), agree=(rng.random(n) < 0.7).astype(float),
                      state_id=np.repeat(np.arange(24), 10), doc_id=np.repeat(np.arange(6), 40)))


def test_budget_risk_scores_the_asked_documents_in_the_asked_order():
    rows, docs = _rows(), np.array([1, 4])
    keep = np.isin(rows.pos.doc_id, docs)
    p = _Cal().predict_arrays(rows.pos.ell[keep], {})
    want = [budget_loss_matrix(p, rows.pos.agree[keep], rows.pos.state_id[keep],
                               rows.pos.doc_id[keep], np.array([b]))[0].mean()
            for b in (0.8, 0.1, 0.3)]
    assert audit.budget_risk(_Cal(), rows, docs, [0.8, 0.1, 0.3]) == pytest.approx(want)


def _task(beta=0.8):
    return {"crc": {"holds_on_trace_rows": [{"alpha": 0.05, "beta_hat": beta}],
                    "no_guarantee": []}}


def _audit():
    side = {"top1_gain_over_ell": {}, "log_loss_gain_over_c3a": {}, "budget_realisation": []}
    return {"budget": [{"alpha": 0.05, "beta_hat": 0.8}], "first_step": {},
            "dev": {"all_rows": side, "active_block": side}}


def test_benchmark_offers_no_budget_for_decoding():
    t = _task()
    bench.add_audit(t, _audit())
    assert t["decode_budget"]["usable"] == []


def test_benchmark_refuses_the_audit_of_another_fit():
    with pytest.raises(SystemExit, match="other budgets"):
        bench.add_audit(_task(beta=0.9), _audit())


def test_top1_gain_counts_the_first_commit_of_each_state():
    # state 0: the base picks a wrong row and the score a right one; state 1: both right.
    pos = _Pos(ell=[0.0] * 4, agree=[0.0, 1.0, 1.0, 0.0], state_id=[0, 0, 1, 1], doc_id=[7, 7, 9, 9])
    g = top1_gain(np.array([0.1, 0.9, 0.9, 0.1]), np.array([0.9, 0.1, 0.9, 0.1]), _Rows(pos),
                  np.array([[1.0, 1.0], [2.0, 0.0]]), np.array([7, 9]))
    assert g["value"] == 0.5
    assert (g["n_states"], g["n_docs"]) == (2, 2)
    assert 0.5 <= g["ci"][0] <= g["ci"][1] <= 1.0
