"""Block-local state features (G1, C3a-Block).

C3a's calibrator was fitted on unblocked traces, so its ``mask_rate`` is the share of the
whole generated region still masked.  Under block decoding that is dominated by the blocks
not yet started, so it reads the position in the canvas rather than how unanchored the
block being decoded is.  These tests pin the block-local counterparts down, and in
particular that the two signals really do disagree.
"""
import numpy as np
import pytest

from c3.calibrators import block_field_features, state_field_features


def test_block_features_are_the_block_not_the_region():
    f = block_field_features(np.array([-1.0, -3.0, -5.0]), n_eligible=3, block_size=4,
                             block=2, n_blocks=8)
    assert f["block_median_ell"] == pytest.approx(-3.0)
    assert f["block_mask_rate"] == pytest.approx(0.75)        # 3 of the block's 4 slots
    assert f["log_n_eligible"] == pytest.approx(np.log(3))
    assert f["block_progress"] == pytest.approx(0.25)         # block 2 of 8


def test_a_single_eligible_slot_is_finite():
    f = block_field_features(np.array([-2.0]), n_eligible=1, block_size=32, block=0, n_blocks=8)
    assert f["log_n_eligible"] == 0.0                         # log(1), not log(0)
    assert f["block_mask_rate"] == pytest.approx(1 / 32)
    assert all(np.isfinite(v) for v in f.values())


def test_the_two_mask_rates_disagree_exactly_where_the_calibrator_was_misled():
    """A 256-token canvas in blocks of 32, at the first step of each block.

    Every token of the active block is masked, so the block rate is 1.0 throughout; the
    region-wide rate falls from 0.875 to 0.125 purely because later blocks are untouched.
    """
    region, block_size = 256, 32
    for b in range(8):
        n_masked_region = region - b * block_size          # earlier blocks are committed
        glob = state_field_features(np.array([-3.0]), n_masked_region, region)
        blk = block_field_features(np.array([-3.0] * block_size), block_size, block_size,
                                   b, 8)
        assert blk["block_mask_rate"] == 1.0
        assert glob["mask_rate"] == pytest.approx(1.0 - b / 8)
        if b:
            assert glob["mask_rate"] < blk["block_mask_rate"]


def _toy(block_length, policy):
    pytest.importorskip("torch")
    from c3.decode.loop import decode
    from c3.traces.models import ToyDiffusionLM

    rng = np.random.default_rng(0)
    x0 = rng.integers(0, 60, 40)
    model = ToyDiffusionLM(noise_dispersion=0.3)
    model.set_reference(x0)
    x = x0.copy()
    x[8:] = model.mask_token_id
    return decode(model, x, policy, block_length=block_length)


class _Spy:
    name = "spy"

    def __init__(self, needs_block_state=True, n=4):
        self.needs_block_state = needs_block_state
        self.seen = []
        self.n = n

    def select(self, stats, ctx):
        self.seen.append((ctx.block, ctx.block_step, ctx.block_state))
        return np.arange(ctx.positions.size), self.n


def test_every_block_starts_fully_masked_and_empties():
    spy = _Spy()
    _toy(16, spy)
    first = {}
    for block, step, st in spy.seen:
        assert set(st) == {"block_median_ell", "block_mask_rate", "log_n_eligible",
                           "block_progress"}
        first.setdefault(block, st)
    assert len(first) > 1, "the canvas did not split into blocks"
    for block, st in first.items():
        assert st["block_mask_rate"] == pytest.approx(1.0), f"block {block} did not start full"
    # Within a block the rate decreases as slots commit.
    for block in first:
        rates = [st["block_mask_rate"] for b, _, st in spy.seen if b == block]
        assert rates == sorted(rates, reverse=True)
        assert rates[-1] < 1.0


def test_block_progress_tracks_the_canvas_position_that_mask_rate_used_to_carry():
    spy = _Spy()
    _toy(16, spy)
    progress = {b: st["block_progress"] for b, _, st in spy.seen}
    assert sorted(progress) == list(range(len(progress)))
    assert [progress[b] for b in sorted(progress)] == sorted(progress.values())
    assert progress[0] == 0.0


def test_a_policy_that_does_not_ask_for_them_pays_nothing():
    spy = _Spy(needs_block_state=False)
    _toy(16, spy)
    assert spy.seen and all(st is None for _, _, st in spy.seen)
