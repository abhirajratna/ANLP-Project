"""Structural features for C3b: where a slot sits, not what its marginal looks like (G1).

On the real MBPP fit half, ``margin`` and ``entropy`` move the ranking almost not at all
(within-state AUC 0.7587 -> 0.7589, top-1 commit accuracy 0.8383 -> 0.8406): both are read
off the same marginal as ell, and ell is exactly logit(p_top1).  Adding
``log_dist_unmasked`` and ``block_rel_pos`` takes top-1 commit accuracy to 0.8737 and
drops the budget overshoot from 1.122 to 0.982.

All of which depends on the fit side and the decode side computing the same number.  The
fit reads the mask off the rows of a trace state (``c3.controls.distance_to_unmasked``);
the decoder reads it off ``x == mask_id``.  If those disagree on any configuration, a
fitted coefficient means one thing in the fit and another at decode, and nothing in the
pipeline would notice.  Most of this file is that equivalence.
"""
import numpy as np
import pytest

from c3.calibrators import distance_to_visible, structural_features
from c3.controls import distance_to_unmasked


def _trace_side(masked, doc_len=None):
    """What the trace analysis computes, given a state whose rows are ``masked``."""
    pos = np.flatnonzero(masked)
    n = doc_len if doc_len is not None else masked.size
    return distance_to_unmasked(np.zeros(pos.size, np.int64), pos,
                                np.full(pos.size, n, np.int64))


# ------------------------------------------------- the two sides must agree


@pytest.mark.parametrize("masked", [
    [1, 0, 0, 0],                      # a lone masked slot at the edge
    [0, 0, 0, 1],
    [0, 1, 1, 1, 0],                   # one run, anchored both sides
    [1, 1, 0, 1, 1],                   # two runs, each anchored on one side
    [0, 1, 0, 1, 0, 1, 0],             # alternating
    [1, 1, 1, 1, 0],                   # a run anchored only on the right
    [0, 1, 1, 1, 1],                   # ... and only on the left
    [1, 0, 1, 1, 1, 1, 1, 0, 1],       # a wide island between two anchors
])
def test_the_decoder_reads_the_same_distance_as_the_trace_analysis(masked):
    m = np.array(masked, dtype=bool)
    got = distance_to_visible(m)[np.flatnonzero(m)]
    assert list(got) == list(_trace_side(m))


def test_the_two_sides_agree_on_random_masks():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(2, 40))
        m = rng.uniform(size=n) < rng.uniform(0.1, 0.9)
        if not m.any() or m.all():
            continue
        got = distance_to_visible(m)[np.flatnonzero(m)]
        assert list(got) == list(_trace_side(m)), f"disagreed on {m.astype(int)}"


def test_a_fully_masked_canvas_gets_the_sequence_length():
    """The first step of a free-running decode: nothing is anchored yet.  The trace side
    returns the document length for such a state, and so must the decoder."""
    m = np.ones(8, dtype=bool)
    assert list(distance_to_visible(m)) == [8] * 8
    assert list(_trace_side(m)) == [8] * 8


def test_an_empty_canvas_is_not_an_error():
    assert distance_to_visible(np.zeros(0, dtype=bool)).size == 0


def test_distance_is_one_next_to_committed_context():
    m = np.array([0, 0, 1, 1, 1, 0], dtype=bool)   # prompt at 0-1, committed at 5
    d = distance_to_visible(m)
    assert d[2] == 1 and d[4] == 1 and d[3] == 2


# ------------------------------------------------------- the features themselves


def test_structural_features_are_computed_for_the_eligible_positions_only():
    m = np.array([0, 0, 1, 1, 1, 1], dtype=bool)
    f = structural_features(m, positions=np.array([2, 3]), block_lo=2, block_hi=6)
    assert set(f) == {"log_dist_unmasked", "block_rel_pos"}
    assert f["log_dist_unmasked"] == pytest.approx(np.log1p([1.0, 2.0]))
    assert f["block_rel_pos"] == pytest.approx([0.0, 0.25])


def test_the_whole_canvas_anchors_the_block_not_just_the_block():
    """A slot at the start of block 1 is anchored by the committed end of block 0.  Read
    through a block-sized window it would look unanchored, which is the mistake."""
    canvas = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=bool)   # block 0 filled, block 1 open
    f = structural_features(canvas, positions=np.array([4]), block_lo=4, block_hi=8)
    assert f["log_dist_unmasked"] == pytest.approx(np.log1p([1.0]))
    blind = structural_features(canvas[4:], positions=np.array([0]), block_lo=0, block_hi=4)
    assert blind["log_dist_unmasked"] == pytest.approx(np.log1p([4.0]))  # the wrong answer
    assert f["log_dist_unmasked"][0] < blind["log_dist_unmasked"][0]


def test_block_rel_pos_is_the_same_scale_in_every_block():
    canvas = np.zeros(64, dtype=bool)
    canvas[32:] = True
    a = structural_features(canvas, np.array([32, 47]), block_lo=32, block_hi=48)
    canvas2 = np.zeros(64, dtype=bool)
    canvas2[48:] = True
    b = structural_features(canvas2, np.array([48, 63]), block_lo=48, block_hi=64)
    assert a["block_rel_pos"] == pytest.approx(b["block_rel_pos"])
    assert a["block_rel_pos"][0] == 0.0


def test_a_degenerate_block_does_not_divide_by_zero():
    m = np.array([0, 1], dtype=bool)
    f = structural_features(m, positions=np.array([1]), block_lo=1, block_hi=1)
    assert np.all(np.isfinite(f["block_rel_pos"]))


def test_the_features_are_finite_on_a_fully_masked_first_step():
    m = np.ones(16, dtype=bool)
    f = structural_features(m, positions=np.arange(16), block_lo=0, block_hi=16)
    assert np.all(np.isfinite(f["log_dist_unmasked"]))
    assert f["log_dist_unmasked"][0] == pytest.approx(np.log1p(16.0))


# ------------------------------------------------------- end to end in the loop


def test_c3b_asks_the_loop_for_structural_features_only_when_it_uses_them():
    from c3.decode.policies import C3b

    class _Cal:
        def __init__(self, used):
            self.used, self.feature_ranges = list(used), None

        def predict_arrays(self, ell, feats):
            return np.full(np.asarray(ell).size, 0.9)

    assert C3b(beta=0.2, calibrator=_Cal(["margin"])).needs_structural is False
    assert C3b(beta=0.2, calibrator=_Cal(["log_dist_unmasked"])).needs_structural is True
    assert C3b(beta=0.2, calibrator=_Cal(["block_rel_pos"])).needs_structural is True


def test_the_loop_hands_them_over_per_position_and_they_change_as_the_canvas_fills():
    """They must arrive in ``stats`` (per position), and shrink as commits anchor the
    block -- a constant would mean the canvas was not being re-read."""
    pytest.importorskip("torch")
    from c3.decode.loop import decode
    from c3.traces.models import ToyDiffusionLM

    seen = []

    class _Spy:
        name = "spy"
        needs_structural = True

        def select(self, stats, ctx):
            seen.append((float(np.mean(stats["log_dist_unmasked"])),
                         np.asarray(stats["block_rel_pos"]).copy()))
            return np.arange(ctx.positions.size), 2

    rng = np.random.default_rng(0)
    x0 = rng.integers(0, 60, 40)
    model = ToyDiffusionLM(noise_dispersion=0.3)
    model.set_reference(x0)
    x = x0.copy()
    x[8:] = model.mask_token_id
    decode(model, x, _Spy(), block_length=16)

    assert seen, "the loop never ran a step"
    assert all(np.all((b >= 0) & (b <= 1)) for _, b in seen)
    first_block = [d for d, _ in seen[:4]]
    assert first_block[-1] < first_block[0], "distance did not fall as the block filled"
