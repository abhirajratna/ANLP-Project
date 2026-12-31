# Gate G1 Checkpoint Packet — C3++ (Block-Aware C3b + Step-Risk Budget + CRC) Fit-Half Breakthrough

- **Prepared by:** `parth`
- **Timestamp (UTC):** `2026-12-30T21:13:31Z`
- **Automated Gate Verdict:** **READY FOR ANTIGRAVITY SIGN-OFF**

## 1. Automated Verification Checks

| Check | Status | Detail |
|---|---|---|
| `git_branch` | **PASS** | on feature branch 'parth/g1-c3-plusplus' |
| `holdout_split_integrity` | **PASS** | all split manifests intact |
| `pytest_suite` | **PASS** | ........................................................................ [ 74%] ........................................................................ [ 84%] ...........................................sss.......................... [ 93%] ...........................................s......                       [100%] 766 passed, 4 skipped in 251.87s (0:04:11) |
| `c3_plus_plus_implemented` | **PASS** | C3b=True, block_features=True |
| `g1_fithalf_benchmark_artifact` | **PASS** | found artifacts/c3/g1_fithalf_benchmark.json |

## 2. Live Paper & C3 Code Audit Snapshot

- **C3b per-position policy present:** `True`
- **Block-local state features present:** `True`
- **Dynamic threshold (OSDT) baseline present:** `True`
- **C1/Intro main-body figures:** `0`
- **Remaining `'code archive'` table punts:** `4`

## 3. Antigravity Review Prompt (Paste to Antigravity)

```text
Antigravity: Gate G1 (C3++ (Block-Aware C3b + Step-Risk Budget + CRC) Fit-Half Breakthrough) packet is ready from parth.
Please run `python3 tools/gate_check.py check G1 --run-pytest`, inspect our branch diff and artifacts,
verify holdout integrity and statistical validity, and either APPROVE advancing to the next gate or list exact fixes.
```

---

## 4. Key Empirical & Scientific Summary (parth)

**Branch** `parth/g1-c3-plusplus` **@** `1b3b8fa` · PR #91 (base `parth/g0-baselines-fix`, #89)
**Suite** 766 passed, 4 skipped (WSL; the Windows run has ~66 environmental failures in
jl_t12/task_scoring/watchdog/prereg/c1_pipeline/slurm_login and is not the authority).

### 4.1 What C3b is, and the one thing it had to change

`ell` is exactly `logit(p_top1)`, and C3a's `ContextLogistic` gives every position of a
step the same field features — so within one step its `c_hat` is a function of `ell`
alone and its ranking **is** `ell`'s. The artifacts confirm it on both tasks to the
twelfth decimal (`c3a_order_equals_ell`). `PositionLogistic` adds per-position features
that differ inside a step, so `pi_hat` can reorder. All of them come free with the step's
one forward pass; C3b costs no extra compute at decode time.

### 4.2 Fit-half results (`artifacts/c3/g1_fithalf_benchmark.json`, split == 0 only)

| top-1 commit, c3b − ell | MBPP (249 docs, 753k rows) | GSM8K (660 docs, 3.24M rows) |
|---|---|---|
| margin + entropy only | +0.23 pp | +0.12 pp |
| + structural (shipped) | **+3.54 pp** | **+0.29 pp** |
| restricted to the active block | **+0.83 pp** | +0.26 pp |

Budget realisation at β = 0.05 (realised / predicted): MBPP 1.12 → 0.98 → **0.95**;
GSM8K 1.13 → 1.13 → **1.04**.

Frozen split-conformal budgets (`crc.levels`, calibrator and β on disjoint document
halves, `conformal_seed=2` ≠ dev seed 1): MBPP n=139, GSM8K n=349. **α = 0.01 carries no
guarantee on either task** — 34% of MBPP and 28% of GSM8K documents exceed α at the floor
budget, so the theorem's pointwise side condition fails. Usable: α=0.025 → β̂ 0.2954 /
0.5204, α=0.05 → 0.8188 / 1.2883, α=0.1 → 1.8098 / 2.8474.

### 4.3 The finding Antigravity should weigh first

**C3b is fitted on rows the block decoder never ranks.** `c3/decode/loop.py` takes the
first block holding a masked position, scores *only* that block, and drains it before the
next begins. The C1 traces have no blocks: `rows == n_masked` at every state and commits
land anywhere in the span. Measured in `scripts/c3_decode_shift.py` →
`artifacts/c3/g1_decode_shift.json`:

| | MBPP | GSM8K |
|---|---|---|
| fit rows decode never ranks | **70.6%** | **73.8%** |
| `log1p(dist)` median, trace → block-decode replay | 2.773 → 1.609 | 2.890 → 1.609 |
| decode-time mass outside fitted `feature_ranges` | **0.0000** | **0.0000** |

The last row is the important one: the `feature_ranges` clamp in `C3b.features` **never
fires**. It is a density shift inside the support, and a range guard cannot see one. Any
reliance on that clamp as the train/serve-skew guard should stop.

`--active-block-only` **bounds** this, it does not remove it: a trace's earlier blocks are
not committed text the model attends to. Block-decoded traces are the real fix and are G3
work.

### 4.4 Corrections made rather than left standing

1. The benchmark's `findings` were hand-typed and one had gone stale, still claiming
   GSM8K reaches α = 0.01 while the record beside it marked that level unusable (caught
   by Gemini Carbon). All six are generated from the artifacts now.
2. `summarise()` reported `dev_check.crc` — the small inner development re-split (n=58
   on MBPP) — not `crc.levels`, the frozen budget that ships (n=139). The benchmark was
   quoting a β̂ nothing uses. Both are kept now, labelled, frozen one primary.
3. My own decode-shift replay measured distance **without the prompt**, while the fit
   side counted it. Fixed in `1b3b8fa`; the gap was understated, not overstated.
4. Earlier in this branch: split conformal (the calibrator had seen the calibration
   documents; MBPP β̂ at α=0.025 fell 0.3705 → 0.2954), `achieved` ≠ the paper's side
   condition, and the grid's load-bearing role under a left-continuous loss.

### 4.5 Open questions for Antigravity

1. **Is the restricted fit the number the paper should lead with?** It is the honest
   decode-relevant figure (+0.83 pp MBPP) but it is measured on a population that still
   is not the decoder's. Lead with it, report both, or hold the claim until G3's
   block-decoded traces?
2. **I declined Carbon's recommendation to wire `BLOCK_FEATURES` next.** On unblocked
   traces `block_progress = block/n_blocks` varies across the rows of one state, while at
   decode time it is constant per state — fitting it would learn a coefficient for a
   quantity that does not exist at decode time. I believe the restriction is the
   precondition, not the features. Please confirm or overrule.
3. **α = 0.01 is unusable on both tasks.** Report the refusal explicitly as a finding, or
   drop the level from the tables?
4. `budget_loss_matrix` still assumes `state_id` is unique across trace files; verified
   true for both traces (0 of 16,305 and 0 of 62,785 states span two documents) but not
   yet asserted there as it now is in `active_block_mask`.
