"""KLASS against the official implementation (shkim0116/KLASS, NeurIPS 2025).

The reference sampler (``src/model/llada_klass.py``, ``stable_confident_decode``) scores
each position with

    kl_current_prev = (p_curr * (log(p_curr + eps) - log(p_prev + eps))).sum(-1)

i.e. ``KL(p_now || p_prev)``, and keeps ``kl_history`` / ``p_prev`` allocated once for the
whole sequence rather than per semi-autoregressive block.  KL is asymmetric, so the order
of the arguments decides which positions count as stable; these tests pin both properties
down on scripted logits so the direction cannot be flipped back unnoticed.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from c3.decode.loop import decode


class ScriptedLM:
    """A model whose logits for each forward pass are given in advance."""

    name = "scripted"
    precision = "fp32"
    input_device = None

    def __init__(self, scripts, mask_token_id):
        self.scripts = [np.asarray(s, dtype=np.float64) for s in scripts]
        self.mask_token_id = int(mask_token_id)
        self.calls = 0

    def logits(self, t):
        arr = self.scripts[min(self.calls, len(self.scripts) - 1)]
        self.calls += 1
        return torch.as_tensor(arr, dtype=torch.float32)[None, :, :]


class SpyLowest:
    """Commits the lowest eligible position each step and records the KL history."""

    needs_kl = True
    name = "spy"

    def __init__(self):
        self.seen = []

    def select(self, stats, ctx):
        self.seen.append({int(p): list(v) for p, v in ctx.kl_history.items()})
        return np.arange(ctx.positions.size), 1


def _logp(row, mask_id):
    """log-softmax of one position's logits with the mask token excluded, as decode does."""
    z = torch.as_tensor(np.asarray(row), dtype=torch.float32).clone()
    z[mask_id] = float("-inf")
    return torch.log_softmax(z, dim=-1).double()


def _kl(logp_a, logp_b):
    """KL(a || b) over the full vocabulary, skipping the -inf mask entry."""
    pa = logp_a.exp()
    terms = torch.where(pa > 0, pa * (logp_a - logp_b), torch.zeros_like(pa))
    return float(terms.sum())


def _script(vocab, length, mask_id, seed):
    """Per-step logits that move every position by a different, asymmetric amount."""
    rng = np.random.default_rng(seed)
    steps = []
    for s in range(6):
        row = rng.normal(0.0, 2.0, size=(length, vocab))
        # A sharpening drift: later steps concentrate mass, so KL(now||prev) and
        # KL(prev||now) differ substantially.
        row[:, 0] += 3.0 * s
        steps.append(row)
    return steps


def test_kl_is_current_given_previous_not_the_reverse():
    vocab, length, mask_id, prompt = 6, 8, 5, 4
    scripts = _script(vocab, length, mask_id, seed=7)
    x = np.arange(length) % 3
    x[prompt:] = mask_id

    spy = SpyLowest()
    model = ScriptedLM(scripts, mask_id)
    decode(model, x, spy, topk=3)

    # The last position survives every step, so it accumulates a KL per step after
    # the first.  Compare the recorded values with both directions, computed by hand.
    last = length - 1
    recorded = spy.seen[-1][last]
    assert len(recorded) >= 2, "the surviving position should accumulate a history"

    forward, reverse = [], []
    for s in range(1, len(recorded) + 1):
        now, prev = _logp(scripts[s][last], mask_id), _logp(scripts[s - 1][last], mask_id)
        forward.append(_kl(now, prev))          # KL(p_now || p_prev): the official direction
        reverse.append(_kl(prev, now))          # the direction we used to compute

    assert recorded == pytest.approx(forward, rel=1e-5, abs=1e-6)
    # The script is built so the two directions genuinely disagree; without that this
    # test would pass against either implementation.
    assert not np.allclose(forward, reverse, rtol=1e-3, atol=1e-4)
    assert recorded != pytest.approx(reverse, rel=1e-3, abs=1e-4)


def test_kl_history_is_not_reset_at_a_block_boundary():
    vocab, length, mask_id, prompt = 6, 8, 5, 4
    scripts = _script(vocab, length, mask_id, seed=11)
    x = np.arange(length) % 3
    x[prompt:] = mask_id                          # masked 4..7, blocks [4,5] and [6,7]

    spy = SpyLowest()
    model = ScriptedLM(scripts, mask_id)
    decode(model, x, spy, block_length=2, topk=3)

    # Once decoding has moved on to the second block, the first block's entries are
    # still there: the reference keeps one kl_history for the whole sequence.
    final = spy.seen[-1]
    assert 5 in final and final[5], "block 0's history was dropped when block 1 opened"
    assert any(p >= 6 for p in final), "block 1 recorded no history of its own"


def test_mask_token_never_makes_the_kl_nan():
    vocab, length, mask_id, prompt = 6, 8, 5, 4
    scripts = _script(vocab, length, mask_id, seed=3)
    for s in scripts:
        s[:, mask_id] = 40.0                      # the mask token dominates the raw logits
    x = np.arange(length) % 3
    x[prompt:] = mask_id

    spy = SpyLowest()
    decode(ScriptedLM(scripts, mask_id), x, spy, topk=3)
    values = [v for hist in spy.seen[-1].values() for v in hist]
    assert values, "no KL was recorded"
    assert all(np.isfinite(v) and v >= 0.0 for v in values)
