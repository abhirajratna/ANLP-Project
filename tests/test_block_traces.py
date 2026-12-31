"""Block-decoded, teacher-forced traces: ``CollectConfig.block_length`` (CPU toy model)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from c3.assemble import load_traces
from c3.controls import distance_to_unmasked
from c3.decode.loop import decode
from c3.decode.policies import TopKConfidence
from c3.traces.collect import (BLOCK_COLUMNS, TRACE_COLUMNS, CollectConfig, Document,
                               arrow_schema, collect)
from c3.traces.masks import TeacherForcedTrajectory
from c3.traces.models import ToyDiffusionLM

ROOT = Path(__file__).resolve().parents[1]
B = 8
SPANS = ((5, 40), (12, 28), (0, 6), (3, 20))      # a cut last block, exact blocks, under one block


def _docs():
    rng = np.random.default_rng(3)
    return [Document(i, rng.integers(0, 60, max(e, 24)), span=(s, e), dataset="toy")
            for i, (s, e) in enumerate(SPANS)]


def _cfg(**kw):
    return CollectConfig(**{**dict(decoder_k=(3, 4), include_uniform=False,
                                   include_uniform_matched=False, block_length=B), **kw})


@pytest.fixture(scope="module")
def trace(tmp_path_factory):
    out = collect(ToyDiffusionLM(noise_dispersion=0.3), _docs(), _cfg(),
                  tmp_path_factory.mktemp("b") / "b.parquet", progress_every=0)
    return out, load_traces(out)


def test_every_step_commits_what_the_block_decoder_commits(trace):
    _, df = trace
    model = ToyDiffusionLM(noise_dispersion=0.3)
    for doc in _docs():
        model.set_reference(doc.ids)
        x = doc.ids.copy()
        x[doc.span[0]:doc.span[1]] = model.mask_token_id
        for k in (3, 4):
            res = decode(model, x, TopKConfidence(k), block_length=B, teacher=doc.ids)
            mine = df[(df.doc_id == doc.doc_id) & (df.k == k)]
            assert mine.step.nunique() == len(res.steps)
            for s in res.steps:
                st = mine[mine.step == s.step]
                assert set(st.position[st.committed]) == set(s.positions.tolist())
                assert set(st.active_block) == {s.block} and set(st.n_eligible) == {s.n_eligible}
                assert len(st) == s.n_masked


def test_only_eligible_rows_commit_and_they_rank_first(trace):
    _, df = trace
    assert not (df.committed & ~df.eligible).any()
    for (_, k), st in df.groupby(["state_id", "k"]):
        n = int(st.n_eligible.iloc[0])
        assert st.eligible.sum() == n and st.committed.sum() == min(k, n)
        assert sorted(st.commit_rank) == list(range(1, len(st) + 1))
        assert st.commit_rank[st.eligible].max() == n


def test_the_old_columns_still_cover_every_masked_position(trace):
    _, df = trace
    assert (df.groupby("state_id").position.transform("size") == df.n_masked).all()
    assert np.allclose(df.mask_rate, df.n_masked / df.span_len)
    first = df.step == 0
    assert df.delta_ell[first].isna().all()
    # Waiting blocks are scored at every step, so their change is known too.
    assert df.delta_ell[~first].notna().all()


def test_the_block_columns_describe_the_row_s_own_block(trace):
    _, df = trace
    assert ((df.position >= df.block_lo) & (df.position < df.block_hi)).all()
    assert (df.block_lo == df.span_start + df.block * B).all()
    assert (df.block_hi <= df.span_start + df.span_len).all()
    assert (df.eligible == (df.block == df.active_block)).all()
    assert (df.active_block == df.groupby("state_id").block.transform("min")).all()


def test_the_stored_rows_give_the_decoder_s_distances(trace):
    """The reason every masked position is stored: with the active block alone, a waiting
    block would count as visible."""
    _, df = trace
    st = df[(df.doc_id == 0) & (df.k == 4) & (df.step == 1)].sort_values("position")
    masked = np.zeros(int(st.doc_len.iloc[0]), bool)
    masked[st.position] = True
    seen = np.flatnonzero(~masked)
    want = [np.abs(seen - p).min() for p in st.position]
    n = np.zeros(len(st), np.int64)
    got = distance_to_unmasked(n, st.position.to_numpy(), st.doc_len.to_numpy())
    assert got.tolist() == want and max(want) > B


def test_with_the_option_off_nothing_changes(tmp_path):
    cfg = CollectConfig()
    assert "block_length" not in cfg.to_dict()
    assert tuple(arrow_schema(20).names) == TRACE_COLUMNS
    assert tuple(arrow_schema(20, True).names) == TRACE_COLUMNS + BLOCK_COLUMNS
    # One block over the whole span is the unblocked decoder, row for row.
    model = ToyDiffusionLM(noise_dispersion=0.3)
    a = load_traces(collect(model, _docs(), _cfg(block_length=None), tmp_path / "a.parquet",
                            progress_every=0))
    b = load_traces(collect(model, _docs(), _cfg(block_length=100), tmp_path / "b.parquet",
                            progress_every=0))
    assert not set(BLOCK_COLUMNS) & set(a.columns) and _cfg().to_dict()["block_length"] == B
    cols = [c for c in a.columns if c not in ("topk_ids", "topk_p")]
    assert a[cols].equals(b[cols])


@pytest.mark.parametrize("bad", [{"min_masked": 2}, {"block_length": 0}, {"include_uniform": True},
                                 {"include_uniform_matched": True}, {"include_decoder": False}])
def test_settings_that_do_not_fit_block_decoding_are_refused(bad):
    with pytest.raises(ValueError, match="block"):
        _cfg(**bad)


def test_the_trajectory_refuses_a_floor_inside_blocks():
    with pytest.raises(ValueError, match="min_masked"):
        TeacherForcedTrajectory(32, 4, min_masked=2, block_length=B)


def test_the_command_line_collects_and_merges_block_traces(tmp_path):
    def run(*extra):
        return subprocess.run([sys.executable, "scripts/collect_traces.py", "--model", "toy",
                               "--device", "cpu", "--limit", "3", "--max-tokens", "40",
                               "--decoder-k", "4", "--block-length", "8", "--no-uniform", "--resume",
                               "--out", str(tmp_path / "s"), *extra], cwd=ROOT,
                              capture_output=True, text=True)
    p = run()
    assert p.returncode != 0 and "include_uniform_matched" in p.stderr
    p = run("--no-uniform-matched")
    assert p.returncode == 0, p.stderr
    df = load_traces(tmp_path / "s.parquet")
    assert set(BLOCK_COLUMNS) <= set(df.columns) and set(df.mask_kind) == {"decoder"}
    meta = json.loads((tmp_path / "s.meta.json").read_text())
    assert meta["config"]["block_length"] == 8


def test_a_resume_with_other_documents_is_refused(tmp_path):
    from c3.traces.collect import Document, collect_shard
    from c3.traces.models import ToyDiffusionLM

    docs = [Document(i, np.arange(24) % 50, dataset="toy") for i in range(4)]
    cfg = CollectConfig(decoder_k=(8,), include_uniform=False, include_uniform_matched=False,
                        block_length=8)
    collect_shard(ToyDiffusionLM(), docs[:2], cfg, tmp_path / "t", dataset="toy")
    with pytest.raises(ValueError, match="does not ask for"):
        collect_shard(ToyDiffusionLM(), docs[1:], cfg, tmp_path / "t", dataset="toy", resume=True)
    collect_shard(ToyDiffusionLM(), docs, cfg, tmp_path / "t", dataset="toy", resume=True)
