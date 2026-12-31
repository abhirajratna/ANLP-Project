"""OSDT, the one-shot dynamic threshold (Shen and Ro, arXiv:2511.02077, Algorithm 1).

Algorithm 1 profiles one generation, keeps a threshold per block (or per step within a
block), then for every later prompt commits ``{j : conf[j] > tau_eff}`` with

    tau <- min(tau, kappa);  tau_eff <- tau * (1 - eps)

falling back to the single most confident position when that set is empty.  These tests
pin the transform, the strict comparison and the fallback, which are what separate OSDT
from the fixed-cutoff Threshold baseline.
"""
import numpy as np
import pytest

from c3.decode.policies import POLICIES, OSDT, StepContext, osdt_schedule


def _ctx(block=0, block_step=0, n=4):
    return StepContext(step=block_step, positions=np.arange(n), block=block,
                       block_step=block_step)


def test_osdt_is_registered_as_a_policy():
    assert POLICIES["osdt"] is OSDT


def test_osdt_without_a_profiled_schedule_refuses_to_run():
    """run_t12's build_policy builds straight from a grid entry.

    An OSDT with no schedule is a static cutoff at min(tau, kappa)(1 - eps) under OSDT's
    name, which would put a second Threshold row in the results table and call it the
    dynamic baseline.  It has to fail loudly instead.
    """
    with pytest.raises(ValueError, match="Phase 1"):
        OSDT(kappa=0.75, eps=0.2).select({"ell": np.array([1.0]), "conf": np.array([0.99])},
                                         _ctx(n=1))


def test_threshold_is_capped_by_kappa_then_relaxed_by_eps():
    # tau above the cap: min(0.95, 0.75) * (1 - 0.2) = 0.60
    p = OSDT(schedule={0: 0.95}, kappa=0.75, eps=0.2)
    assert p.tau_eff(_ctx()) == pytest.approx(0.60)
    # tau below the cap is left alone, then relaxed: 0.5 * 0.8 = 0.40
    assert OSDT(schedule={0: 0.5}, kappa=0.75, eps=0.2).tau_eff(_ctx()) == pytest.approx(0.40)
    # eps = 0 means the cap alone decides
    assert OSDT(schedule={0: 0.9}, kappa=0.8, eps=0.0).tau_eff(_ctx()) == pytest.approx(0.8)


def test_commits_every_position_strictly_above_the_threshold():
    p = OSDT(schedule={0: 1.0}, kappa=0.75, eps=0.2)          # tau_eff = 0.60
    stats = {"ell": np.array([3.0, 2.0, 1.0, 0.0]),
             "conf": np.array([0.95, 0.80, 0.60, 0.10])}
    order, n = p.select(stats, _ctx())
    assert n == 2                       # 0.60 is NOT > 0.60: the paper's comparison is strict
    assert list(order[:2]) == [0, 1]


def test_falls_back_to_one_position_when_none_clears_it():
    p = OSDT(schedule={0: 1.0}, kappa=0.9, eps=0.0)           # tau_eff = 0.9
    stats = {"ell": np.array([1.0, 5.0, 2.0]), "conf": np.array([0.3, 0.7, 0.5])}
    order, n = p.select(stats, _ctx(n=3))
    assert n == 1 and order[0] == 1     # the most confident one, as IndexOfMax does


def test_a_block_schedule_applies_per_block_and_a_missing_block_uses_tau():
    p = OSDT(schedule={0: 0.9, 1: 0.5}, tau=0.8, kappa=1.0, eps=0.0)
    assert p.tau_eff(_ctx(block=0)) == pytest.approx(0.9)
    assert p.tau_eff(_ctx(block=1)) == pytest.approx(0.5)
    assert p.tau_eff(_ctx(block=7)) == pytest.approx(0.8)     # never profiled


def test_a_step_block_schedule_indexes_by_step_and_holds_its_last_value():
    p = OSDT(schedule={0: [0.9, 0.7, 0.5]}, kappa=1.0, eps=0.0)
    assert [p.tau_eff(_ctx(block_step=s)) for s in (0, 1, 2)] == pytest.approx([0.9, 0.7, 0.5])
    # Past the profiled run's length the paper says nothing; we hold the last value.
    assert p.tau_eff(_ctx(block_step=9)) == pytest.approx(0.5)


def test_calibrate_takes_the_statistic_over_the_group():
    profile = [(0, 0, [0.2, 0.4, 0.6, 0.8]), (0, 1, [0.9]), (1, 0, [0.1, 0.3])]
    by_block = osdt_schedule(profile, mode="block", mu="q2")
    assert by_block[0] == pytest.approx(np.quantile([0.2, 0.4, 0.6, 0.8, 0.9], 0.5))
    assert by_block[1] == pytest.approx(0.2)
    assert osdt_schedule(profile, mode="block", mu="mean")[1] == pytest.approx(0.2)
    assert osdt_schedule(profile, mode="block", mu="q1")[0] == pytest.approx(
        np.quantile([0.2, 0.4, 0.6, 0.8, 0.9], 0.25))

    per_step = osdt_schedule(profile, mode="step_block", mu="mean")
    assert per_step[0] == pytest.approx([np.mean([0.2, 0.4, 0.6, 0.8]), 0.9])
    assert per_step[1] == pytest.approx([0.2])

    with pytest.raises(ValueError):
        osdt_schedule(profile, mode="block", mu="min-whisker")   # undefined in the paper
    with pytest.raises(ValueError):
        osdt_schedule(profile, mode="per-token", mu="mean")


def test_the_gsm8k_configuration_from_the_paper_runs_end_to_end():
    torch = pytest.importorskip("torch")
    from c3.decode.loop import decode
    from c3.traces.models import ToyDiffusionLM

    rng = np.random.default_rng(0)
    x0 = rng.integers(0, 60, 40)
    model = ToyDiffusionLM(noise_dispersion=0.3)
    model.set_reference(x0)
    x = x0.copy()
    x[8:] = model.mask_token_id

    # Paper's GSM8K row: per-block schedule, mu = q1, kappa = 0.75, eps = 0.20.
    policy = OSDT(schedule={0: 0.9, 1: 0.8}, kappa=0.75, eps=0.2)
    res = decode(model, x, policy, block_length=16)
    committed = np.concatenate([s.positions for s in res.steps])
    assert sorted(committed.tolist()) == np.flatnonzero(x == model.mask_token_id).tolist()
    assert not np.any(res.tokens == model.mask_token_id)
    assert all(s.positions.size >= 1 for s in res.steps)


def test_profiling_records_every_eligible_slot_not_only_the_committed_ones():
    """The Phase 1 trap: StepRecord.conf holds only what the step committed.

    A static-threshold profiling run commits exactly the positions at or above tau, so a
    schedule calibrated on StepRecord.conf would have every quantile >= tau and collapse
    to a constant.  OSDTProfiler records the full eligible vector instead.
    """
    pytest.importorskip("torch")
    from c3.decode.loop import decode
    from c3.decode.policies import OSDTProfiler, Threshold, profile_osdt
    from c3.traces.models import ToyDiffusionLM

    rng = np.random.default_rng(4)
    x0 = rng.integers(0, 60, 40)
    model = ToyDiffusionLM(noise_dispersion=0.3)
    model.set_reference(x0)
    x = x0.copy()
    x[8:] = model.mask_token_id

    tau = 0.9
    prof = OSDTProfiler(Threshold(tau=tau))
    res = decode(model, x, prof, block_length=16)

    recorded = np.concatenate([c for _, _, c in prof.records])
    committed = np.concatenate([s.conf for s in res.steps])
    assert recorded.size > committed.size, "the profiler saw no more than it committed"
    assert recorded.min() < tau, "the eligible vector should include unconfident slots"

    from_profile = osdt_schedule(prof.records, mode="block", mu="q1")
    from_committed = osdt_schedule([(s.block, i, s.conf) for i, s in enumerate(res.steps)],
                                   mode="block", mu="q1")
    # The trap in numbers: calibrating on committed confidences sits far higher.
    assert min(from_profile.values()) < min(from_committed.values())

    sched = profile_osdt(model, x, tau=tau, mode="block", mu="q1", block_length=16)
    assert sched and all(np.isfinite(v) for v in sched.values())


def test_the_loop_reports_the_block_and_the_step_within_it():
    pytest.importorskip("torch")
    from c3.decode.loop import decode
    from c3.traces.models import ToyDiffusionLM

    seen = []

    class Spy:
        name = "spy"

        def select(self, stats, ctx):
            seen.append((ctx.block, ctx.block_step))
            return np.arange(ctx.positions.size), 1

    rng = np.random.default_rng(1)
    x0 = rng.integers(0, 60, 24)
    model = ToyDiffusionLM(noise_dispersion=0.3)
    model.set_reference(x0)
    x = x0.copy()
    x[8:] = model.mask_token_id

    decode(model, x, Spy(), block_length=8)
    # Blocks are decoded in order, and the counter restarts inside each one.
    assert [b for b, _ in seen] == sorted(b for b, _ in seen)
    for b in {b for b, _ in seen}:
        steps = [s for blk, s in seen if blk == b]
        assert steps == list(range(len(steps)))
