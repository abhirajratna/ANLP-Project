# Gate G1 Checkpoint Packet — C3++ (Block-Aware C3b + Step-Risk Budget + CRC) Fit-Half Breakthrough

- **Prepared by:** `parth`
- **Timestamp (UTC):** `2026-12-30T21:13:31Z`
- **Corrected (UTC):** `2026-12-31`, after abhiraj's audit of PR #91. Sections 4.2 and 4.3 as signed off called the conformal budgets usable, gave the top-1 gains without intervals and said no feature leaves its fitted range. All three were wrong or incomplete; see 4.6.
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

### 4.2 Fit-half results (`artifacts/c3/g1_fithalf_benchmark_v3.json`, split == 0 only)

Top-1 commit accuracy, C3b minus the model's own order, in points, with 95% document-bootstrap intervals:

| | MBPP | GSM8K |
|---|---|---|
| margin + entropy only, all rows | +0.23 | +0.12 |
| + structural (shipped), all rows | +3.54 [2.92, 4.26] | +0.29 [0.14, 0.45] |
| + structural, **active block only** | **+0.85 [0.39, 1.37]** | **+0.27 [-0.01, 0.57]** |

The active block is what a block decoder ranks. There the gain is established on MBPP and **not on GSM8K**.
C3b's log-loss gain over C3a on the active block is 0.0013 [-0.0008, 0.0035] on MBPP, not established, and
0.0006 [0.00005, 0.0012] on GSM8K, small and just above 0.

Risk of the frozen split-conformal budgets on their calibration documents (139 MBPP, 349 GSM8K):

| alpha | MBPP beta | risk, all rows | risk, active block | GSM8K beta | risk, all rows | risk, active block |
|---|---|---|---|---|---|---|
| 0.025 | 0.2954 | 0.017 | 0.048 | 0.5204 | 0.021 | 0.062 |
| 0.05 | 0.8188 | 0.041 | 0.076 | 1.2883 | 0.047 | 0.107 |
| 0.1 | 1.8098 | 0.086 | 0.145 | 2.8474 | 0.091 | 0.183 |

**None of these budgets may be used for decoding.** They hold on the rows they were calibrated on and break their
alpha on the active block at every level. Recalibrated on active-block rows, beta is 0.1193 (MBPP) and 0.0124
(GSM8K) at alpha 0.05, and alpha 0.025 has no guarantee on either task. alpha = 0.01 has none in any version.

### 4.3 The finding Antigravity should weigh first

**C3b is fitted on rows the block decoder never ranks.** `c3/decode/loop.py` scores only the first block that still
holds a masked position. The C1 traces have no blocks. `scripts/c3_decode_shift.py`, now on the fit half only
(`artifacts/c3/g1_decode_shift_fit.json`):

| | MBPP | GSM8K |
|---|---|---|
| fit rows decode never ranks | **73.2%** | **71.9%** |
| `log1p(dist)` median, trace to block-decode replay | 2.833 to 1.609 | 2.890 to 1.609 |

`--active-block-only` bounds this and does not remove it: a trace's earlier blocks are not committed text the model
attends to. The G3 fits use block-decoded traces.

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
   decode-relevant figure (+0.85 pp MBPP) but it is measured on a population that still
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

### 4.6 What changed after sign-off (deviation 30)

1. The conformal budgets were called usable. They are not, for decoding (4.2).
2. The GSM8K top-1 gain has an interval that includes 0 on the active block.
3. The row "decode-time mass outside fitted `feature_ranges`: 0.0000" had no artifact and is false:
   the first step of a 256-token decode has `log_n_masked` = 5.545 and MBPP's fit ends at 5.533.
4. The first run of `c3_decode_shift.py` included 80 (MBPP) and 76 (GSM8K) report-half documents out of 150 each.
   It read no `agree` value. The script now requires the split manifests.
5. Beta times the number of steps is not a bound on wrong commits: 66% (MBPP) and 67% (GSM8K) of active-block steps at beta = 0.05 are forced.
6. The active-block numbers are a second version: the first took a state's median ell over the active block, the
   decoder over every masked position. The changes are small; deviation 30 lists both versions.

**Question for Antigravity:** does the G1 approval stand with the claim reduced to MBPP, and G3 measuring the rest?

### 4.7 Ruling (2026-12-31)

The co-PI ruling on the team bus (`20261231T132237Z-abhiraj-9c08`) answers 4.6: **G1 approval stands, with the claims as reduced in 4.2 and 4.6.**
The conformal budgets of this gate stay withdrawn for block decoding.

The same ruling holds back the full G3 test sweep until C3b has been developed further on train or split 0. The plan is
deviation 32: every variant is listed in advance and reported, the development check chooses between them and is not
repeated until something is significant, and no result is promised. 4.5's question 2 is settled there too: block features
are fitted on block-decoded train traces only, without `block_progress`.
