"""Commit policies: which masked positions a decoder fills at each step (plan v2 T12).

Every policy sees the per-position statistics of one forward pass over the
positions it may commit (``c3.decode.scoring.position_stats``, rows in position
order) and returns ``(order, n_commit)``: indices into those rows, best first,
and how many of the first are committed now.  Returning the full order, not just
the chosen set, is what lets the trace record each position's commit rank.

Tokens-per-step convention.  Fixed-k policies commit exactly k per step, except
where fewer than k positions remain (the end of a block).  Threshold-type
policies (Fast-dLLM, EB-Sampler, KLASS) commit a data-dependent number, always
at least one.  T12 compares decoders at *matched average tokens per step* --
tokens committed / forward passes over the whole generation, as reported by
``DecodeResult.tokens_per_step`` -- sweeping each policy's own speed knob (k,
tau, gamma, ...) to hit the same averages.

Definitions follow the papers (checked against the arXiv versions, Sep 2026):

* ``TopKConfidence``  confidence top-k (LLaDA's low-confidence remasking,
  Nie et al. 2025, arXiv:2502.09992).  Ranked by the exact log-odds ell, which
  orders exactly as confidence but does not tie when float32 confidence
  saturates; remaining ties go to the lower position.
* ``Margin``  top-k by p_top1 - p_top2 (J. Kim et al. 2025, arXiv:2502.06768).
* ``Threshold``  Fast-dLLM parallel decoding (Wu et al. 2025, arXiv:2505.22618,
  Alg. 1): commit every position with c >= tau, and always the most confident one;
  tau = 0.9 in the paper.
* ``EntropyBounded``  EB-Sampler (Ben-Hamu et al. 2025, arXiv:2505.24857, Eq. 2):
  sort by entropy (ascending) and commit the largest prefix U with
  sum_{U} H - max_{U} H <= gamma; at least one.
* ``KLASS``  (S. H. Kim et al. 2025, arXiv:2511.05664, Eqs. 6-8): a position is
  stable if its full-vocabulary KL between consecutive steps' predictions stayed
  below eps_kl for the last n steps (n = 2 for text) and its confidence exceeds
  tau; all stable positions are committed, else the top-u by confidence.  u is
  not given in the paper; 1 here.  Per-task (tau, eps_kl) are in its Table 7.
* ``PCSampler``  (Huang et al. 2025, arXiv:2508.13021, Eq. 5): score =
  exp(-lambda * i) * min(-log p_D(x_hat), alpha) * confidence, with i the index in
  the generated region, p_D a background token-frequency distribution (a C4
  subset in the paper), lambda = 0.25 and alpha = 10; top-k by score.  Without
  ``log_freq`` the frequency factor is 1 and only the positional weight remains,
  which is recorded as ``variant = "position-only"``.

C3a (plan v2 T11, this project): commit n = #{eligible positions with
c_hat >= 1 - alpha}, at least one, taking them in the model's own order (ell), where
c_hat = pi_hat(ell, s) is a context-aware calibrator (``c3.calibrators.ContextLogistic``)
fitted on fit-half traces.  The state s is described by the decode-time field features
(``DECODE_FEATURES``), computed over every masked position of the generated region as
the traces do, not only over the active block (``needs_state``;
``c3.decode.loop.decode``).  C3a changes how many tokens are committed, not which.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class StepContext:
    """What a policy may know besides the current step's statistics."""

    step: int
    positions: np.ndarray                 # the rows' sequence positions, ascending
    gen_start: int = 0                    # first position of the generated region
    kl_history: dict = field(default_factory=dict)   # position -> recent KLs, newest last
    state: dict | None = None             # decode-time field features (policies with needs_state)
    block: int = 0                        # index of the active block (0 when undivided)
    block_step: int = 0                   # steps taken so far inside the active block
    block_state: dict | None = None       # active-block field features (needs_block_state)


def _stable_order(key: np.ndarray) -> np.ndarray:
    """Indices sorting ``key`` descending; ties keep position order."""
    return np.argsort(-np.asarray(key, dtype=np.float64), kind="stable")


@dataclass
class TopKConfidence:
    k: int
    adj: float = 0.0        # C3b's neighbour cost on the model's own confidence (deviation 32)
    name: str = "topk_conf"

    def select(self, stats, ctx):
        order = _stable_order(stats["ell"])
        if self.adj:
            conf = 1.0 / (1.0 + np.exp(-np.asarray(stats["ell"], dtype=np.float64)))
            order = budget_greedy(conf, ctx.positions, 0.0, self.adj)[0]
        return order, min(self.k, order.size)


@dataclass
class Margin:
    k: int
    name: str = "margin"

    def select(self, stats, ctx):
        order = _stable_order(stats["margin"])
        return order, min(self.k, order.size)


@dataclass
class Threshold:
    tau: float = 0.9
    name: str = "threshold"

    def select(self, stats, ctx):
        order = _stable_order(stats["ell"])
        n = int(np.sum(np.asarray(stats["conf"]) >= self.tau))
        return order, max(1, n)


@dataclass
class EntropyBounded:
    gamma: float
    name: str = "entropy_bounded"

    def select(self, stats, ctx):
        h = np.asarray(stats["entropy"], dtype=np.float64)
        order = np.argsort(h, kind="stable")
        # For the sorted prefix of length j the max is its last element, so the
        # bound is on the sum of the first j-1 entropies; it only grows with j.
        before = np.concatenate([[0.0], np.cumsum(h[order])[:-1]])
        return order, max(1, int(np.sum(before <= self.gamma + 1e-12)))


@dataclass
class KLASS:
    tau: float = 0.9
    eps_kl: float = 0.001
    history: int = 2
    fallback: int = 1
    name: str = "klass"
    needs_kl: bool = True

    def select(self, stats, ctx):
        conf = np.asarray(stats["conf"], dtype=np.float64)
        stable = np.zeros(conf.size, dtype=bool)
        # The reference gates on the step within the block (llada_klass.py:
        # ``if step >= kl_history_length - 1``), so a block that opens with its history
        # already full still spends one warm-up step before it may commit in parallel.
        warm = int(getattr(ctx, "block_step", self.history)) >= self.history - 1
        for j, pos in enumerate(ctx.positions):
            kl = ctx.kl_history.get(int(pos), [])
            stable[j] = (warm and len(kl) >= self.history
                         and all(v < self.eps_kl for v in kl[-self.history:])
                         and conf[j] > self.tau)
        by_conf = _stable_order(stats["ell"])
        if stable.any():
            order = np.concatenate([by_conf[stable[by_conf]], by_conf[~stable[by_conf]]])
            return order, int(stable.sum())
        return by_conf, min(self.fallback, by_conf.size)


_OSDT_STATS = {"mean": None, "q1": 0.25, "q2": 0.5, "median": 0.5, "q3": 0.75}


def osdt_schedule(profile, mode: str = "block", mu: str = "q1") -> dict:
    """OSDT's one-shot ``Calibrate``: a threshold per block, or per step within a block.

    ``profile`` is what the single profiling generation recorded: an iterable of
    ``(block, block_step, conf)``, ``conf`` being the eligible positions' confidences at
    that step.  Returns ``{block: tau}`` for ``mode="block"`` and ``{block: [tau, ...]}``,
    indexed by step within the block, for ``mode="step_block"``.

    The paper names mean, q1, q2 (median) and q3 as the statistic but gives no formula,
    so we take it over the group's pooled confidences with numpy's linear quantiles.  Its
    fifth option, "min-whisker", is undefined there and is not implemented.
    """
    if mu not in _OSDT_STATS:
        raise ValueError(f"unknown OSDT statistic {mu!r}; use one of {sorted(_OSDT_STATS)}")
    q = _OSDT_STATS[mu]

    def stat(vals):
        a = np.concatenate([np.asarray(v, dtype=np.float64).ravel() for v in vals])
        return float(a.mean()) if q is None else float(np.quantile(a, q))

    groups: dict = {}
    for block, block_step, conf in profile:
        key = int(block) if mode == "block" else (int(block), int(block_step))
        groups.setdefault(key, []).append(conf)
    if mode == "block":
        return {b: stat(v) for b, v in groups.items()}
    if mode != "step_block":
        raise ValueError(f"unknown OSDT mode {mode!r}; use 'block' or 'step_block'")
    out: dict = {}
    for (b, s), v in sorted(groups.items()):
        out.setdefault(b, {})[s] = stat(v)
    return {b: [d[s] for s in sorted(d)] for b, d in out.items()}


class OSDTProfiler:
    """Wraps a policy and records every eligible position's confidence per step.

    OSDT's Phase 1 calibrates on the confidence vector over all eligible masked slots.
    ``DecodeResult.steps[s].conf`` is *not* that vector -- it holds only the positions the
    step committed, which are the ones that cleared the static threshold -- so calibrating
    on it would put every quantile at or above that threshold and collapse the schedule to
    a constant.  Use this wrapper, or ``profile_osdt``, instead.
    """

    def __init__(self, inner):
        self.inner = inner
        self.name = f"profile[{getattr(inner, 'name', 'policy')}]"
        self.records: list[tuple[int, int, np.ndarray]] = []
        for attr in ("needs_kl", "needs_state"):
            if getattr(inner, attr, False):
                setattr(self, attr, True)

    def select(self, stats, ctx):
        self.records.append((int(getattr(ctx, "block", 0)), int(getattr(ctx, "block_step", 0)),
                             np.asarray(stats["conf"], dtype=np.float64).copy()))
        return self.inner.select(stats, ctx)


def profile_osdt(model, x_init, tau: float = 0.9, mode: str = "block", mu: str = "q1",
                 **decode_kw) -> dict:
    """OSDT Phase 1: one static-threshold generation, then ``Calibrate``.

    ``tau`` is the static cutoff the profiling run decodes with (Fast-dLLM's 0.9 in the
    paper).  Profile on a *fitting* prompt: calibrating on a held-out one would tune the
    schedule on the data the policy is later scored against.
    """
    from .loop import decode

    prof = OSDTProfiler(Threshold(tau=tau))
    decode(model, x_init, prof, **decode_kw)
    return osdt_schedule(prof.records, mode=mode, mu=mu)


@dataclass
class OSDT:
    """One-shot dynamic thresholding (Shen and Ro, arXiv:2511.02077, Algorithm 1).

    One profiling generation gives a threshold per block or per step within a block
    (``osdt_schedule``); every later prompt of the same task reuses it.  At decode time
    the stored threshold is capped and relaxed,

        tau_eff = min(tau, kappa) * (1 - eps)

    and every eligible position with ``conf > tau_eff`` is committed -- strict, as in the
    paper -- or the single most confident one when none clears it.

    Choices the paper leaves open: past the end of a step-block table we hold its last
    value, and a block with no entry falls back to ``tau``.  Its GSM8K configuration is
    mode="block", mu="q1", kappa=0.75, eps=0.20.
    """

    schedule: dict | None = None     # block -> tau, or block -> [tau indexed by block_step]
    tau: float = 0.9                 # used for a block the profile never saw
    kappa: float = 0.75
    eps: float = 0.2
    name: str = "osdt"

    def tau_eff(self, ctx) -> float:
        if self.schedule is None:
            # Without Phase 1 this is a static cutoff at min(tau, kappa) (1 - eps) wearing
            # OSDT's name, which would quietly turn the dynamic baseline into another
            # Threshold row.  run_t12's build_policy constructs policies straight from a
            # grid entry, so refusing here is what stops that reaching a results table.
            raise ValueError(
                "OSDT has no profiled schedule: run Phase 1 first (policies.profile_osdt, "
                "on a fit-split prompt).  A bare tau is a static threshold, not OSDT.")
        entry = self.schedule.get(int(getattr(ctx, "block", 0)))
        if isinstance(entry, (list, tuple, np.ndarray)):
            entry = (entry[min(int(getattr(ctx, "block_step", 0)), len(entry) - 1)]
                     if len(entry) else None)
        tau = self.tau if entry is None else float(entry)
        return min(tau, self.kappa) * (1.0 - self.eps)

    def select(self, stats, ctx):
        conf = np.asarray(stats["conf"], dtype=np.float64)
        order = _stable_order(stats["ell"])
        return order, max(1, int(np.sum(conf > self.tau_eff(ctx))))


@dataclass
class PCSampler:
    k: int
    lam: float = 0.25
    alpha: float = 10.0
    log_freq: np.ndarray | None = None    # log p_D(token), background unigram frequencies
    name: str = "pc_sampler"

    @property
    def variant(self) -> str:
        return "full" if self.log_freq is not None else "position-only"

    def weights(self, stats, ctx) -> np.ndarray:
        i = np.asarray(ctx.positions) - ctx.gen_start
        w = np.exp(-self.lam * i)
        if self.log_freq is not None:
            w = w * np.minimum(-np.asarray(self.log_freq)[np.asarray(stats["top1"])], self.alpha)
        return w

    def select(self, stats, ctx):
        score = self.weights(stats, ctx) * np.asarray(stats["conf"], dtype=np.float64)
        order = _stable_order(score)
        return order, min(self.k, order.size)


@dataclass
class C3a:
    """Commit the top-n positions by ell, n = #{c_hat >= 1 - alpha} (at least one).

    The ranking is the model's own (ell), as plan v2 defines C3a: the calibrator only
    sets how many are committed.  With ell x feature interactions c_hat need not be
    monotone in ell, so ranking by c_hat could change which tokens go first.

    The calibrator's ``feature_ranges`` (the fit-half range of each field feature,
    written by ``scripts/fit_c3a_calibrator.py``) mark the steps whose state lies
    outside the fitted range; ``clamp`` moves those features to the range's edge
    first.  With ``log`` a list, every step appends its state, n_commit and the
    out-of-range features, so the shift between fit states and decode states can be
    reported.
    """

    alpha: float
    calibrator: object = field(default=None, repr=False)
    clamp: bool = False
    log: list | None = field(default=None, repr=False)
    name: str = "c3a"
    needs_state: bool = True
    last_pi: object = field(default=None, init=False, repr=False)  # of the last step, for the record

    def state_features(self, ctx) -> tuple[dict, list]:
        """(the features the calibrator is given, the names outside its fit range)."""
        if ctx.state is None:
            raise ValueError("C3a needs the state's field features (StepContext.state)")
        st = dict(ctx.state)
        outside = []
        for name, r in (getattr(self.calibrator, "feature_ranges", None) or {}).items():
            if name in st and not r["min"] <= st[name] <= r["max"]:
                outside.append(name)
                if self.clamp:
                    st[name] = min(max(st[name], r["min"]), r["max"])
        return st, outside

    def calibrated(self, stats, ctx) -> tuple[np.ndarray, list]:
        """(c_hat for every row, the state features outside the fit range)."""
        if self.calibrator is None:
            raise ValueError("C3a needs a fitted calibrator")
        st, outside = self.state_features(ctx)
        return self.calibrator.predict_arrays(np.asarray(stats["ell"], dtype=np.float64),
                                              st), outside

    def select(self, stats, ctx):
        c, outside = self.calibrated(stats, ctx)
        self.last_pi = c
        n = max(1, int(np.sum(c >= 1.0 - self.alpha)))
        if self.log is not None:
            self.log.append({"step": int(ctx.step), **ctx.state, "n_eligible": int(c.size),
                             "n_commit": n, "outside": outside})
        return _stable_order(stats["ell"]), n


def budget_prefix(p: np.ndarray, beta: float) -> tuple[np.ndarray, int, float]:
    """C3b's rule: ``(order, n, spent)`` for the largest n with

        sum_{j <= n} (1 - pi_hat_(j))  <=  beta,

    at least one.  1 - pi_hat >= 0, so the running cost is non-decreasing and
    ``searchsorted`` finds n directly.

    Factored out because the fit-half diagnostic replays it to compare the budget a
    step spends against the errors it actually makes.  If the two implementations
    drifted apart, that check would be validating a rule the decoder does not use.
    """
    p = np.asarray(p, dtype=np.float64)
    order = _stable_order(p)
    spent = np.cumsum(1.0 - p[order])
    n = max(1, int(np.searchsorted(spent, beta, side="right")))
    return order, n, float(spent[n - 1])


def budget_greedy(p: np.ndarray, positions: np.ndarray, beta: float,
                  adj: float, full: bool = False) -> tuple:
    """``budget_prefix`` when a position next to one already chosen in this step costs more.

    A position's cost is ``(1 - pi_hat) * (1 + adj)`` if a direct neighbour (distance 1) was
    chosen before it in the same step, else ``1 - pi_hat``.  The cheapest position goes next, so
    a neighbour is put off, not only charged more.  Tokens committed in earlier steps do not
    count: the model has seen those.  The reason is C2's KL shift, on LLaDA-8B-Base decoding raw
    text without blocks: it is largest for a commit next to an earlier one of the same step.

    beta only decides where the sequence stops, never its order, so the sets committed at
    growing beta are nested, which the conformal calibration of beta needs.  ``full`` also returns
    the running cost after every position, so that calibration can replay many beta at once.
    """
    c = 1.0 - np.asarray(p, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.int64)
    near, left = np.zeros(c.size, dtype=bool), np.ones(c.size, dtype=bool)
    order, spent, total = [], [], 0.0
    for _ in range(c.size):
        cost = np.where(left, c * (1.0 + adj * near), np.inf)
        i = int(np.argmin(cost))                 # ties keep position order
        total += float(cost[i])
        order.append(i)
        spent.append(total)
        left[i] = False
        near |= np.abs(pos - pos[i]) == 1
    n = max(1, int(np.searchsorted(np.asarray(spent), beta, side="right")))
    out = np.asarray(order, dtype=np.int64), n, spent[n - 1]
    return (*out, np.asarray(spent)) if full else out


@dataclass
class C3b:
    """Rank by pi_hat per position, and commit while the step's expected errors fit ``beta``.

    Two changes from C3a, which this keeps separate so the ablation can tell them apart.

    *The order.*  C3a ranks by ell because its calibrator cannot do better: every
    position of a step gets the same field features, so within a step c_hat is a
    function of ell alone.  ``PositionLogistic`` adds per-position terms (margin,
    entropy) that differ across the positions of one step, so pi_hat can put a
    position with a clean single rival ahead of one with the same conf and a long
    tail.  The order is pi_hat's.

    *The count.*  C3a commits every position with c_hat >= 1 - alpha, a per-token
    rule under which the positions of a step never interact: ten at c_hat = 0.97 all
    go, and the step is expected to commit 0.3 wrong tokens.  C3b instead spends a
    budget, committing the largest n with

        sum_{j <= n} (1 - pi_hat_(j))  <=  beta,

    the expected number of wrong tokens in this step.  Those same ten positions cost
    0.30 together, so beta = 0.25 stops at eight.  It tightens exactly where C3a is loosest: wide steps
    early in a block, where many mediocre positions each clear 1 - alpha.

    At least one position is always committed; otherwise a step whose cheapest
    position already costs more than beta would stall the decode forever.  A forced step
    spends more than its budget, so beta x steps does NOT bound the expected wrong commits
    of a decode: the bound is beta x steps plus what the forced commits cost above beta.
    ``fit_c3b_calibrator.budget_realisation`` reports the share of forced steps.

    *Neighbours.*  With ``adj`` > 0 the step is filled by ``budget_greedy``, which charges a
    position more once its neighbour is in the same step.  A development variant (deviation 32);
    its conformal budgets come from ``scripts/c3b_adj_budget.py``, not from the fit.
    """

    beta: float
    calibrator: object = field(default=None, repr=False)
    clamp: bool = False     # unclamped is what the conformal budget was calibrated with
    log: list | None = field(default=None, repr=False)
    adj: float = 0.0        # extra cost next to a commit of the same step; 0 is the plain rule
    name: str = "c3b"
    last_pi: object = field(default=None, init=False, repr=False)  # of the last step, for the record

    def __post_init__(self) -> None:
        if not self.beta > 0:
            raise ValueError(f"beta must be positive, got {self.beta}")
        if not self.adj >= 0:
            raise ValueError(f"adj must be >= 0, got {self.adj}")

    def _used(self) -> list:
        return list(getattr(self.calibrator, "used", ()) or ())

    @property
    def needs_state(self) -> bool:
        """Only ask the loop for the region-wide features if the fit actually used one."""
        from ..frame import FIELD_FEATURES
        return any(n in FIELD_FEATURES for n in self._used())

    @property
    def needs_block_state(self) -> bool:
        from ..calibrators import BLOCK_FEATURES
        return any(n in BLOCK_FEATURES for n in self._used())

    @property
    def needs_change(self) -> bool:
        from ..calibrators import CHANGE_FEATURES
        return any(n in CHANGE_FEATURES for n in self._used())

    @property
    def needs_structural(self) -> bool:
        """Where the slots sit.  On the MBPP fit half these are what the ranking is
        actually made of: margin and entropy take top-1 commit accuracy from 0.8383 to
        0.8406, and adding these takes it to 0.8737."""
        from ..calibrators import STRUCTURAL_FEATURES
        return any(n in STRUCTURAL_FEATURES for n in self._used())

    def features(self, stats, ctx) -> tuple[dict, list]:
        """(every feature the calibrator wants, the names outside its fit range).

        A name present in ``stats`` is per-position and is taken from there; anything
        else is a per-state feature and comes from the step's state, the block's state
        last so a block feature wins a name collision.
        """
        state = {}
        if getattr(ctx, "state", None):
            state.update(ctx.state)
        if getattr(ctx, "block_state", None):
            state.update(ctx.block_state)
        ranges = getattr(self.calibrator, "feature_ranges", None) or {}
        feats, outside = {}, []
        for name in self._used():
            if name in stats:
                v = np.asarray(stats[name], dtype=np.float64)
            elif name in state:
                v = np.float64(state[name])
            else:
                raise ValueError(f"C3b's calibrator needs {name!r}, which is neither a "
                                 f"per-position statistic of this step nor in its state")
            r = ranges.get(name)
            if r is not None and (np.any(v < r["min"]) or np.any(v > r["max"])):
                outside.append(name)
                if self.clamp:
                    v = np.clip(v, r["min"], r["max"])
            feats[name] = v
        return feats, outside

    def calibrated(self, stats, ctx) -> tuple[np.ndarray, list]:
        """(pi_hat for every eligible position, the features outside the fit range)."""
        if self.calibrator is None:
            raise ValueError("C3b needs a fitted calibrator")
        feats, outside = self.features(stats, ctx)
        p = self.calibrator.predict_arrays(np.asarray(stats["ell"], dtype=np.float64), feats)
        if not np.all(np.isfinite(p)):
            raise ValueError("C3b's calibrator returned a non-finite pi_hat")
        return p, outside

    def take(self, p, ctx) -> tuple[np.ndarray, int, float]:
        """(order, how many to commit, their summed cost)."""
        if self.adj:
            return budget_greedy(p, ctx.positions, self.beta, self.adj)
        return budget_prefix(p, self.beta)

    def limit(self) -> dict:
        return {"budget": float(self.beta)}

    def select(self, stats, ctx):
        p, outside = self.calibrated(stats, ctx)
        self.last_pi = p
        order, n, spent = self.take(p, ctx)
        if self.log is not None:
            self.log.append({"step": int(ctx.step), "block": int(getattr(ctx, "block", 0)),
                             "n_eligible": int(p.size), "n_commit": n,
                             "spent": spent, **self.limit(),
                             "outside": outside})
        return order, n


@dataclass
class C3bCut(C3b):
    """C3b's pi_hat with a cutoff in place of the budget: commit every position with pi_hat >= ``tau``,
    at least one (deviation 35).  The threshold policy, on a calibrated probability that also sees margin,
    entropy and place.  The sets committed at falling tau are nested."""

    beta: float = field(default=float("inf"), init=False, repr=False)
    adj: float = field(default=0.0, init=False, repr=False)
    name: str = "c3b_cut"
    tau: float = field(kw_only=True)

    def __post_init__(self) -> None:
        if not 0 < self.tau < 1:
            raise ValueError(f"tau must be in (0, 1), got {self.tau}")

    def take(self, p, ctx) -> tuple[np.ndarray, int, float]:
        order = np.argsort(-p, kind="stable")
        n = max(1, int(np.sum(p >= self.tau)))
        return order, n, float(np.sum(1.0 - p[order[:n]]))

    def limit(self) -> dict:
        return {"tau": float(self.tau)}


@dataclass
class C3bCutStrict(C3bCut):
    """``C3bCut`` with the calibrator of deviation 34's strict label (``scripts/fit_c3b_strict.py``)."""

    name: str = "c3b_cut_strict"


POLICIES = {"topk_conf": TopKConfidence, "margin": Margin, "threshold": Threshold,
            "entropy_bounded": EntropyBounded, "klass": KLASS, "osdt": OSDT,
            "pc_sampler": PCSampler, "c3a": C3a, "c3b": C3b,
            "c3b_cut": C3bCut, "c3b_cut_strict": C3bCutStrict}
CALIBRATED = ("c3a", "c3b", "c3b_cut", "c3b_cut_strict")


def unigram_log_freq(token_arrays, vocab_size: int, smoothing: float = 1.0) -> np.ndarray:
    """log p_D over a vocabulary from token-id arrays, add-``smoothing``.

    PC-Sampler's p_D comes from a background corpus, which must not be the
    evaluation documents; build it from text the audit never scores.
    """
    counts = np.full(vocab_size, float(smoothing))
    for ids in token_arrays:
        counts += np.bincount(np.asarray(ids, dtype=np.int64), minlength=vocab_size)[:vocab_size]
    return np.log(counts / counts.sum())
