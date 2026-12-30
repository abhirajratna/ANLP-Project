# Gate G0 Checkpoint Packet — Repo Sync, Bus Reset, KLASS Bugfix & OSDT Baseline

- **Prepared by:** `parth`
- **Timestamp (UTC):** `2026-12-30T18:57:08Z`
- **Automated Gate Verdict:** **READY FOR ANTIGRAVITY SIGN-OFF**

## 1. Automated Verification Checks

| Check | Status | Detail |
|---|---|---|
| `git_branch` | **PASS** | on feature branch 'parth/g0-baselines-fix' |
| `holdout_split_integrity` | **PASS** | all split manifests intact |
| `pytest_suite` | **PASS** | ........................................s............................... [ 74%] ........................................................................ [ 84%] ..............sss....................................................... [ 95%] ................................                                         [100%] 676 passed, 4 skipped in 149.70s (0:02:29) |
| `klass_baseline_fixed` | **PASS** | tests/test_klass_reference.py: 5 passed in 1.19s |
| `dynamic_threshold_baseline` | **PASS** | tests/test_osdt_policy.py: 11 passed in 1.02s |

## 2. Live Paper & C3 Code Audit Snapshot

- **C3b per-position policy present:** `False`
- **Block-local state features present:** `False`
- **Dynamic threshold (OSDT) baseline present:** `True`
- **C1/Intro main-body figures:** `0`
- **Remaining `'code archive'` table punts:** `4`

## 3. Antigravity Review Prompt (Paste to Antigravity)

```text
Antigravity: Gate G0 (Repo Sync, Bus Reset, KLASS Bugfix & OSDT Baseline) packet is ready from parth.
Please run `python3 tools/gate_check.py check G0 --run-pytest`, inspect our branch diff and artifacts,
verify holdout integrity and statistical validity, and either APPROVE advancing to the next gate or list exact fixes.
```

## 4. Key Empirical & Scientific Summary

- **Branch / commit:** `parth/g0-baselines-fix` @ `1978925` (PR #89, based on `abhiraj/gemini-critique-step` (#88), not main)
- **Commits in this gate:** `0f1f274` KL direction, `2d2e871` block warm-up + OSDT Phase-1 profiler, `1978925` unprofiled-OSDT guard + pick_knobs knobs

### Measured changes vs the previous implementation

| What | Before | After | How measured |
|---|---|---|---|
| KLASS stability score | `KL(p_prev \|\| p_now)` = 0.208 | `KL(p_now \|\| p_prev)` = 0.034 | hand-computed on scripted logits, `tests/test_klass_reference.py` |
| Forward passes, 8 blocks x 32 | 24 | 17 | toy model, 256 masked tokens, confidence condition neutralised (`tau=0`) |
| Single-token steps | 16 | 9 | same run |

Both KLASS changes are faithfulness fixes against the official implementation
(`shkim0116/KLASS`, `src/model/llada_klass.py`), not tuning. The forward-pass
figure isolates the warm-up gate by switching the confidence condition off; the
saving on a real LLaDA run depends on how often KLASS batches at all and has
**not** been measured. It should not be quoted as a speedup.

### Decisions taken where the sources are silent

- OSDT's `Calibrate` statistic: taken over the group's pooled confidences (mean/q1/q2/q3).
  The paper's "min-whisker" option is undefined there and raises rather than guessing.
- A step past the end of a step-block table holds the table's last value; an unprofiled
  block falls back to `tau`.
- OSDT refuses to run without a profiled schedule, because `run_t12.build_policy`
  constructs policies straight from a grid entry and an unprofiled OSDT is a static
  threshold wearing OSDT's name.

### Open questions for Antigravity

1. **The paper's existing KLASS rows predate both fixes** and were produced by a different
   rule than the one we cite. They need regenerating before any KLASS number is quoted.
   This is the main consequence of G0 and it lands on section 6.
2. **Memory:** KL history is now kept for every masked position, not just the active
   block's: 256 log-prob rows instead of 32 against a ~126k vocabulary. Acceptable on a
   2080 Ti, or should the previous distribution be stored in half precision?
3. **OSDT cannot yet appear in a T12 table.** `prereg/t12_cal.json` does not calibrate it,
   and adding it is a prereg change needing a deviation entry. Does OSDT enter as a
   preregistered baseline, or as an explicitly exploratory one?
4. **Flaky under the new gate settings:** `gate_check` now runs `-n auto` (16 workers
   here). `tests/test_t12_watchdog.py::test_the_deadline_margin_is_added` failed once
   under that load and passed 3/3 alone and on two full reruns. It is a timing test and
   touches none of these files, but it will make the gate intermittent for everyone.
