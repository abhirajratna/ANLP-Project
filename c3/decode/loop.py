"""The shared decode loop (plan v2 T8, T10, T11, T12; the contamination screen).

One step = one forward pass over the current sequence, per-position statistics
for the masked positions the decoder may commit now, the policy's choice
(``c3.decode.policies``), and the commit.  Three commit modes:

* free-running greedy (default): the committed slot takes the model's argmax --
  real generation, as T12 and the contamination screen need;
* ``sample=True``: a draw from the model's distribution at ``temperature``;
* teacher-forced (``teacher=`` the reference): the slot takes the *true* token.
  The decoder still chooses *which* slots by its own confidence, so this is the
  trajectory ``c3.traces.masks.TeacherForcedTrajectory`` records, and a test
  holds the two to the same commit sets.

Block-wise decoding (``block_length``, 32 is the LLaDA default): the generated
region is split into consecutive blocks and a block is decoded only once every
earlier block is fully committed; within a block the policy chooses among its
masked positions.  Without it the whole region is one block.

Each step records the committed positions, their confidence, ell, entropy and
margin, and |M_t| (masked positions in the whole sequence and in the active
block), which is what T5's native gap and T10's disagreement rates read.  KLASS
needs the full-vocabulary KL between consecutive steps' predictions; the loop
computes it exactly from the logits for the active block's positions, keeping
one previous log-distribution per position on the logits' device.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..calibrators import state_field_features
from .policies import StepContext
from .scoring import position_stats


@dataclass
class StepRecord:
    step: int
    block: int
    n_masked: int            # |M_t| over the whole sequence, before this step's commits
    n_eligible: int          # masked positions in the active block
    positions: np.ndarray    # committed, in the policy's order
    tokens: np.ndarray
    conf: np.ndarray
    ell: np.ndarray
    entropy: np.ndarray
    margin: np.ndarray
    p_true: np.ndarray       # NaN without a reference
    pi: np.ndarray | None = None    # the calibrated policies' probability; None for the others


@dataclass
class DecodeResult:
    tokens: np.ndarray
    steps: list = field(default_factory=list)   # empty unless record=True
    n_forward: int = 0
    n_committed: int = 0

    @property
    def tokens_per_step(self) -> float:
        """Tokens committed per forward pass: the speed axis T12 matches decoders on."""
        return self.n_committed / max(self.n_forward, 1)


def _blocks(region: np.ndarray, block_length: int | None) -> list[np.ndarray]:
    idx = np.flatnonzero(region)
    if block_length is None or idx.size == 0:
        return [idx]
    start = idx[0]
    return [b for b in (idx[(idx - start) // block_length == j]
                        for j in range(int((idx[-1] - start) // block_length) + 1)) if b.size]


def decode(model, x_init, policy, block_length: int | None = None, max_steps: int | None = None,
           teacher=None, sample: bool = False, temperature: float = 1.0, seed: int = 0,
           record: bool = True, topk: int = 20) -> DecodeResult:
    """Decode every masked slot of ``x_init`` (one sequence) with ``policy``."""
    import torch

    from ..calibrators import block_field_features, change_features, structural_features
    from ..traces.models import check_finite_logits

    x = np.array(x_init, dtype=np.int64, copy=True)
    mask_id = int(model.mask_token_id)
    region = x == mask_id
    ref = None if teacher is None else np.asarray(teacher, dtype=np.int64)
    blocks = _blocks(region, block_length)
    gen_start = int(np.flatnonzero(region)[0]) if region.any() else 0
    dev = getattr(model, "input_device", None)
    gen = torch.Generator().manual_seed(int(seed))
    needs_kl = bool(getattr(policy, "needs_kl", False))
    needs_state = bool(getattr(policy, "needs_state", False))
    needs_block_state = bool(getattr(policy, "needs_block_state", False))
    needs_structural = bool(getattr(policy, "needs_structural", False))
    needs_change = bool(getattr(policy, "needs_change", False))
    prev_ell, prev_top1 = np.full(x.size, np.nan), np.full(x.size, -1, np.int64)
    region_size = int(region.sum())
    prev_logp: dict[int, object] = {}
    kl_history: dict[int, list] = {}
    block_steps: dict[int, int] = {}      # block -> steps already taken in it (OSDT's schedule)
    res = DecodeResult(tokens=x)
    cap = max_steps if max_steps is not None else int(region.sum()) + 1

    for step in range(cap):
        masked = x == mask_id
        if not masked.any():
            break
        b = next(j for j, blk in enumerate(blocks) if masked[blk].any())
        eligible = np.zeros_like(masked)
        eligible[blocks[b][masked[blocks[b]]]] = True
        positions = np.flatnonzero(eligible)

        t = torch.as_tensor(x[None, :], dtype=torch.long)
        if dev is not None:
            t = t.to(dev)
        with torch.no_grad():
            lg = model.logits(t)
            check_finite_logits(lg, getattr(model, "name", "model"),
                                getattr(model, "precision", "na"), mask_token_id=mask_id)
            stats = position_stats(lg, eligible[None, :], mask_id,
                                   true_ids=None if ref is None else ref[None, :], topk=topk,
                                   chunk=256)
            if needs_structural:
                # Per-position, like everything else position_stats returns, but read off
                # the canvas instead of the logits: how far the slot is from any token
                # already decided, and where it falls in the block being filled.  The
                # whole canvas is passed, not the block -- a slot at a block's first
                # position is anchored by the committed end of the block before it, and a
                # block-sized view would call it unanchored.  No forward pass is involved.
                stats.update(structural_features(x == mask_id, positions,
                                                 int(blocks[b][0]), int(blocks[b][-1]) + 1))
            state = block_state = None
            if needs_block_state:
                # block_mask_rate is the share of the ACTIVE BLOCK still masked, which the
                # region-wide mask_rate cannot express under block decoding.
                block_state = block_field_features(stats["ell"], int(positions.size),
                                                   int(blocks[b].size), b, len(blocks))
            if needs_change:
                stats.update(change_features(stats["ell"], stats["top1"], prev_ell[positions],
                                             prev_top1[positions]))
                prev_ell[positions], prev_top1[positions] = stats["ell"], stats["top1"]
            if needs_state:
                # The field features the calibrator was fitted on: over every masked
                # position of the generated region (the traces have no blocks), with
                # the mask rate as a share of that region.
                every = stats if eligible.sum() == masked.sum() else position_stats(
                    lg, masked[None, :], mask_id, topk=topk, chunk=256)
                state = state_field_features(every["ell"], int(masked.sum()), region_size)
            if sample:
                z = lg[0, torch.as_tensor(positions, device=lg.device)].float()
                if 0 <= mask_id < z.shape[-1]:
                    z[:, mask_id] = float("-inf")
            if needs_kl:
                # Every masked position, not just the active block's: the reference keeps
                # p_prev and kl_history for the whole sequence, so a block's positions
                # arrive with history already accumulated and need one warm-up step
                # rather than two.  Costs memory (one log-prob row per masked position),
                # no extra forward pass.
                kl_pos = np.flatnonzero(masked)
                zk = lg[0, torch.as_tensor(kl_pos, device=lg.device)].float()
                if 0 <= mask_id < zk.shape[-1]:
                    zk[:, mask_id] = float("-inf")
                logp = torch.log_softmax(zk, dim=-1)
                for j, pos in enumerate(kl_pos.tolist()):
                    if pos in prev_logp:
                        old = prev_logp[pos]
                        # KL(p_now || p_prev), full vocabulary (KLASS Eq. 6).  This is the
                        # direction the official implementation uses -- llada_klass.py
                        # computes p_curr * (log p_curr - log p_prev) -- and KL is not
                        # symmetric, so the order decides which positions read as stable.
                        # The mask token is -inf in both, and 0 * (-inf - -inf) would be NaN.
                        now = logp[j]
                        p_now = now.exp()
                        terms = torch.where(p_now > 0, p_now * (now - old),
                                            torch.zeros_like(p_now))
                        kl = float(terms.sum().clamp_min(0.0))
                        kl_history.setdefault(pos, []).append(kl)
                    prev_logp[pos] = logp[j].clone()
        res.n_forward += 1

        block_step = block_steps.get(b, 0)
        ctx = StepContext(step=step, positions=positions, gen_start=gen_start,
                          kl_history=kl_history, state=state, block=b, block_step=block_step,
                          block_state=block_state)
        block_steps[b] = block_step + 1
        order, n_commit = policy.select(stats, ctx)
        n_commit = max(1, min(int(n_commit), positions.size))
        chosen = np.asarray(order[:n_commit], dtype=np.int64)
        commit = positions[chosen]
        if needs_change and n_commit == positions.size:
            # The next block's first step looks back at what its slots predict now, so they are scored
            # once, here.  The same topk as above: torch.topk breaks ties differently for another k, and
            # the traces hold this one's top token.
            ahead = next((blk[masked[blk]] for blk in blocks[b + 1:] if masked[blk].any()), None)
            if ahead is not None:
                look = np.zeros_like(masked)
                look[ahead] = True
                with torch.no_grad():
                    nxt = position_stats(lg, look[None, :], mask_id, topk=topk, chunk=256)
                prev_ell[ahead], prev_top1[ahead] = nxt["ell"], nxt["top1"]
        if ref is not None:
            tokens = ref[commit]
        elif sample:
            probs = torch.softmax(z[torch.as_tensor(chosen, device=z.device)] / temperature, dim=-1)
            tokens = torch.multinomial(probs.cpu(), 1, generator=gen)[:, 0].numpy()
        else:
            tokens = np.asarray(stats["top1"])[chosen]
        if np.any(x[commit] != mask_id):
            raise AssertionError("a policy tried to commit an unmasked slot")
        x[commit] = tokens
        res.n_committed += int(commit.size)
        for pos in commit.tolist():
            prev_logp.pop(pos, None)
        if record:
            pi = getattr(policy, "last_pi", None)
            res.steps.append(StepRecord(
                step=step, block=b, n_masked=int(masked.sum()), n_eligible=int(positions.size),
                positions=commit, tokens=np.asarray(tokens, dtype=np.int64),
                conf=np.asarray(stats["conf"])[chosen], ell=np.asarray(stats["ell"])[chosen],
                entropy=np.asarray(stats["entropy"])[chosen],
                margin=np.asarray(stats["margin"])[chosen],
                p_true=np.asarray(stats["p_true"])[chosen],
                pi=None if pi is None else np.asarray(pi)[chosen]))
    res.tokens = x
    return res
