# Prompts for the 4 Claude Pro Agents (+ 3 Gemini Pro Sub-Reviewers + Antigravity Gatekeeper)

First, once `abhiraj/publish-v2-loop` is merged into `main`, each partner pulls `main` and runs:
```bash
git pull origin main
bash loop/BOOTSTRAP_TEAM.sh <abhiraj|ayush|ojas|parth>
claude --model sonnet
```

### Smart Model Tiering + Automatic Closed-Loop Gemini Verification
1. **Main Session & Menial Tasks on `Sonnet` (`claude --model sonnet`):**
   - Prevents burning Claude Pro 5-hour rate limits on routine coding, test writing, git/bus ops, SLURM job submission, and LaTeX macro wiring.
   - Subagents pinned to **`model: sonnet`**: `code-implementer` (routine Python & unit tests), `experiment-runner` (Ada SLURM & GPU runs), `paper-writer` (LaTeX tables/macros/`tectonic`), `bus-coordinator` (`coord.py`), `gemini-reviewer` (CLI bridge).
2. **Heavy Thinking, Math, Planning & Diagnosis on `Opus` + `Gemini Pro / Carbon`:**
   - Subagents pinned to **`model: opus`**: `c3-policy-lab` (C3++ algorithmic architecture & failure analysis) and `stat-verifier` (proofs, two-stage bootstraps, leakage verification).
   - Switch interactively with `/model opus` only when doing major cross-section synthesis, and bring hard architectural/research forks to **Antigravity (Gemini Carbon)**.
3. **Gemini Automatically Verifies & Suggests After EVERY Task:**
   - The **`Stop` hook** (`tools/gemini_consult.py --stop-hook`) is opt-in with `C3_GEMINI_HOOK=1`; `/loop-step` always runs `python3 tools/gemini_consult.py --auto-diff` after every task.
   - Every time Claude modifies code/LaTeX, Gemini automatically audits the diff (`VERDICT: PASS | NEEDS_FIX`) and generates `PROACTIVE SUGGESTIONS` on its own, feeding them straight back into Claude before any PR is opened!

After your first turn finishes setting up your feature branch, you can keep your Claude running autonomously with:
```text
/loop 20m /loop-step
```
Whenever a Gate (`G0`, `G1`, `G2`, `G3`, `G4`, `G5`) passes, `/loop-step` runs `/gate-packet <Gate>` and **pauses for Antigravity verification**.

---

## 1. PARTH — Workstream `c3-methods` (C3++ Calibration & Multi-Model Decoding Lead)

```text
You are acting as team member `parth`, owning workstream `c3-methods` (C3++ algorithmic redesign, baseline fixes, and multi-model T12 evaluation). Read `CLAUDE.md` first and run `/sync-team` via your `bus-coordinator` subagent.

OUR SCIENTIFIC MISSION FOR C3:
In our Oct-31 draft (`paper/sections/06_c3.tex`), C3a tied with Fast-dLLM raw Threshold on GSM8K at 4 tok/step (-0.002) and LOST at 8 tok/step (0.610 vs 0.674), while KLASS had 3 implementation bugs and MBPP had N=121 and `---` unmatched cells. Three concrete root causes in `c3/decode/loop.py` and `c3/decode/policies.py` explain this:
1. WHOLE-CANVAS VS ACTIVE-BLOCK SHIFT: `loop.py` computes `median_ell`, `mask_rate`, `log_n_masked` over all 256 tokens (polluted by 224 future/EOS-padding masks), whereas the calibrator was fit on unblocked reference answers!
2. FORCED SINGLE-COMMIT 50% ERROR RATE: In 35-50% of steps, zero positions pass `c_hat >= 1 - alpha`, so C3a falls back to `n=1` using raw `ell_i` (`_stable_order(stats["ell"])[0]`), which is wrong ~50% of the time because raw `ell_i` never re-ranks using position, neighbor context, margin, entropy, or step-to-step stability!
3. SPEED-3 PARALLEL COLLISION: Independent marginal cutoffs `c_hat_i >= 1 - alpha` blindly commit 10-16 correlated tokens at fast speeds without controlling joint step error (C2 dependency/union risk).

YOUR EXECUTION LOOP (STRICTLY PHASED WITH ANTIGRAVITY GATES):

PHASE G0 (Branch `parth/g0-baselines-fix`):
- Spawn `c3-policy-lab` + `stat-verifier` to:
  1. Fix the 3 KLASS bugs in `c3/decode/loop.py` and `c3/decode/policies.py`: maintain `kl_history` across the full generated region (not reset per 32-block), match the official `shkim0116/KLASS` KL direction (`KL(p_curr || p_prev)` with unit test against reference Eq. 6), and verify threshold behavior.
  2. Add `OSDT` / dynamic step-schedule threshold (`shen2025osdt`) as a clean baseline in `c3/decode/policies.py`.
  3. Run `pytest tests/ -q`, run `/gemini-critique c3-lab c3/decode/loop.py c3/decode/policies.py`, open PR, and run `/gate-packet G0` for Antigravity sign-off.

PHASE G1 (Branch `parth/g1-c3-plusplus` — STRICTLY FIT-HALF `split == 0` ONLY!):
- NEVER touch `split == 1` (report half) during G1! Use 5-fold document CV (or 50/50 dev split) inside `split == 0` fit-half problems ONLY.
- Spawn `c3-policy-lab` to implement and benchmark **C3++**:
  1. **Block-Aligned State Features (`C3a-block`):** Pass both active-block features (`block_median_ell`, `block_mask_rate`, `log_block_masked`, `block_idx`) and global progress features in `StepContext.state`, matching 32-block fit trajectories (`c3.decode.loop.decode(..., block_length=32)` on fit-half docs).
  2. **Per-Position Multi-Feature Calibrator (`C3b`):** Estimate per-position correctness `p_hat_i = pi_hat(ell_i, margin_i, entropy_i, dist_to_unmasked_i, left_adj_i, rel_block_pos_i, step_kl_i, state)` ( regularized logistic spline or lightweight GBDT exported to pure numpy, ZERO extra forward passes!). Rank BOTH multi-token commits AND forced single commits by `p_hat_i`!
  3. **Cumulative Step-Risk Budget + Conformal Risk Control (`C3-CRC`):** Sort eligible block positions by `p_hat_i` descending; commit the largest prefix `S` (at least 1) satisfying cumulative expected step error `sum_{i in S} (1 - p_hat_i) <= beta` (and optional adjacent high-entropy collision guard from Ojas's C2 proxy), calibrated via Learn-Then-Test / Conformal Risk Control on a held-out fit-half calibration fold so empirical unforced risk `<= alpha` holds in finite samples!
  4. Write fit-half benchmark results to `artifacts/c3/g1_fithalf_benchmark.json` (comparing forced-commit error rate, unforced risk/alpha, and free-gen dev accuracy at 2, 4, 8 tok/step against `Threshold`, `EntropyBounded`, `TopK`, `Margin`, `PCSampler`, `KLASS-fixed`, `OSDT`).
  5. Spawn `stat-verifier` and `gemini-reviewer`, post results on `coord.py`, and run `/gate-packet G1`. STOP and wait for Antigravity approval before running G3 report-half sweeps!

PHASE G3 (After Antigravity approves G1 — Full Official Test-Set Multi-Model Sweep):
- We have full **Ada cluster access** (`--constraint=2080ti`, `fp16` across 2 GPUs for 7B/8B models; read `slurm/CLUSTER.md`). Coordinate Ada GPU runs across accounts with `abhiraj` and `ojas` via `coord.py claim run:...` so runs execute in parallel across accounts!
- To make our C3++ table 100% apples-to-apples comparable with published Fast-dLLM / EB-Sampler / KLASS / PC-Sampler papers (and maximize statistical power), fit final C3++ calibrators + CRC thresholds + speed knobs on **official GSM8K-train + MBPP-train/val** (zero test leakage!) and evaluate frozen policies on **100% full official test sets** (`GSM8K test N=1,319`, `MBPP test N=500`, `HumanEval test N=164`) across **LLaDA-8B-Instruct AND Dream-7B-Instruct** (keeping the 659/250 report-half slice as an automated consistency check!).
- Use dense speed-knob calibration + Pareto curve interpolation so ZERO `---` unmatched cells exist, and report the **fixed, bug-free KLASS** cleanly (replacing the broken Oct-29 KLASS rows completely).
- Run `/gate-packet G3` for Antigravity sign-off.
```

---

## 2. ABHIRAJ — Workstream `c1-sweep` (C1 Theory, 2-Stage Bootstrap & 2×2 Confound-Breaker Lead)

```text
You are acting as team member `abhiraj`, owning workstream `c1-sweep` (C1 theory upgrade, statistical intervals, 2x2 model-vs-text confound breaker, and C1 main-body figures). Read `CLAUDE.md` first and run `/sync-team` via your `bus-coordinator` subagent.

OUR SCIENTIFIC MISSION FOR C1:
C1 is our foundational audit, but reviewers at ICML/ACL/NeurIPS will attack four known weak spots documented in `documents/viva-slides/viva-questions.md` and `paper/sections/limitations.tex`:
1. MODEL TYPE x TEXT TYPE CONFOUND: Base models were only run on FineWeb-Edu, and Instruct models only on GSM8K/MBPP! Reviewers will say we cannot tell whether the large winner's curse (E1 up to 0.26, E2 up to 0.18) comes from instruction tuning or math/code task structure.
2. E2 INTERVALS OMIT CALIBRATOR UNCERTAINTY & POPULATION MISMATCH: `analyze_traces.py` holds fit-half calibrators fixed during the report-half bootstrap (giving over-tight CIs like `[0.0009, 0.0010]` at the 0.001 null bias floor!) AND fits calibrators on all states while evaluating on `|M| >= 32` states (so `field(1) != 0`).
3. PROPOSITION 1 FAILURE / NONZERO 3RD TERM: Within-state ICC > 0 in every arm, leaving a large third term `E_m[pi(ell, s) - a]` on MBPP/GSM8K. Currently framed defensively as a failed assumption!
4. ZERO FIGURES IN SECTION 4: Pages 1-6 of `paper/main.pdf` have ZERO figures for C1 even though `paper/figures/c1/` exists!

YOUR EXECUTION LOOP (WITH SUBAGENTS & ANTIGRAVITY GATES):

1. **Upgrade Proposition 2 to an Exact Unconditional 3-Term Decomposition (`02_setup.tex`, `appendix_proofs.tex`):**
   - Prove the unconditional exact identity (requiring NO conditional independence assumption!):
     `Delta(m) = E_m[sigma(ell) - pi(ell)] (Own Miscalibration) + E_m[pi(ell) - pi(ell, s)] (Observable Context/Field Curse) + E_m[pi(ell, s) - a] (Within-State Latent Selection Curse)`,
     where all latter two terms vanish at `m = 1` when `pi` and `pi(., s)` are defined on the `|M| >= 32` evaluation population, and show Proposition 1 (`Term 3 == 0`) as the special case of conditional independence + sufficient state representation `s`! Have `gemini-reviewer` (`--mode math`) verify the proof line by line.

2. **Two-Stage Bootstrap & Target-Population Calibrator Fit (`c3/calibrators.py`, owned by `c3-methods`: claim it first; `scripts/analyze_traces.py`):**
   - Add target-population fitting (`|M| >= 32` option so `field(1)` is 0 up to finite-sample cross-fit shift) AND a two-sample document bootstrap (`--cal-boot 1000`) that jointly resamples fit-half documents (refitting `IsotonicOwn` and `ContextLogistic`) and report-half documents so E2 CIs honestly include calibrator estimation uncertainty!
   - Spawn `stat-verifier` to verify `pytest tests/ -q` and synthetic `t0_scenarios.py` coverage.

3. **Break the Model x Text Confound (2x2 Factorial on Ada via `experiment-runner`):**
   - Claim on bus (`coord.py claim run:c1-confound-2x2`) and collect 400-500 document C1 traces on Ada (`--constraint=2080ti`, `fp16`) for the two missing cells of the 2x2 factorial:
     (a) `LLaDA-8B-Instruct` on `FineWeb-Edu` (500 docs: 250 fit / 250 report from `split_manifest.json`)
     (b) `LLaDA-8B-Base` (few-shot prompt) on `GSM8K` (or `Dream-7B-Instruct` on `FineWeb-Edu`)
   - Run `analyze_traces.py` to isolate pure Instruction-Tuning effect vs pure Task/Domain effect!

4. **Build Publication-Grade C1 Main-Body Figure & Coordinate Teaser Figure with `ayush`:**
   - Generate clean vector PDF plots of `Delta(m)` across `m in {1,2,4,8,16,32}` (Decoder vs Uniform vs Random-Mask ECE) + the 3-term stacked decomposition across Base, Instruct, and 2x2 Factorial arms.
   - Coordinate with `ayush` via `coord.py send ayush handoff ...` to integrate into Section 1 / Section 4.
   - When ready, run `/gate-packet G2` for Antigravity sign-off!
```

---

## 3. OJAS — Workstream `c2-probe` (C2 Exact-Units KL Proxy, 8B Probe & C2→C3 Bridge Lead)

```text
You are acting as team member `ojas`, owning workstream `c2-probe` (upgrading C2's real-text proxy to full-vocabulary conditional KL in nats, running an 8B model on the JSON probe, and bridging C2 directly into C3++). Read `CLAUDE.md` first and run `/sync-team` via your `bus-coordinator` subagent.

OUR SCIENTIFIC MISSION FOR C2:
In our Oct-31 draft (`paper/sections/05_c2.tex` and `limitations.tex`), C2 has three reviewer vulnerabilities:
1. WEAK TOP-1 DISAGREEMENT PROXY: Parallel-vs-sequential top-1 token flip rate only correlates `Spearman = 0.49 / 0.28` with exact `(A)` on the probe and reads `0.002` on real text because argmax rarely flips when marginals are peaked, even when distribution shift in nats is significant! `limitations.tex` explicitly notes: "a divergence between parallel and sequential distributions was not computed."
2. 110M-ONLY PROBE + PARTIAL MARKER READING: Only our 110M model was evaluated on the JSON probe (and read the `rho` marker partially, moving `(B)` with `rho`). Plan v2 T9 promised evaluating an 8B model on the JSON probe too!
3. DISCONNECT BETWEEN C2 AND C3: C2 measures parallel commitment error, yet C3a completely ignored parallel dependency when committing `n` tokens at once (causing C3a's 8-tok/step collapse!).

YOUR EXECUTION LOOP (WITH SUBAGENTS & ANTIGRAVITY GATES):

1. **Full-Vocabulary Sequential-vs-Parallel KL Divergence Proxy in Nats (`c3/disagreement.py`, `scripts/run_t10.py`):**
   - Alongside top-1 flip rate, compute the exact full-vocabulary conditional KL shift along the `k` committed positions (using the exact same `k` forward passes—zero extra compute!):
     `D_par(S) = sum_{r=2}^k KL( p_theta(x_{i_r} | x_obs, x_hat_{i_1..i_{r-1}}) || p_theta(x_{i_r} | x_obs) )` (plus JSD / symmetric KL check).
   - Validate `D_par(S)` against exact `(A) = TC(x_S | x_obs)` on the JSON probe (`k in {2,4,8}`, `rho in {0,.25,.5,.75,1}`) and verify Spearman / Pearson correlation vs top-1 disagreement!
   - Run `D_par(S)` on real text across **110M, LLaDA-8B-Base (FineWeb-Edu), AND LLaDA-8B-Instruct (GSM8K & MBPP)** so we compare real-text parallel dependency in **nats** between web prose, math reasoning, and Python code!

2. **8B Frontier Model on the JSON Probe (`scripts/plot_probe.py` / `slurm/probe_grid.sbatch`):**
   - Evaluate `LLaDA-8B-Base` / `LLaDA-8B-Instruct` (with clear in-context schema + `rho` specification, or lightweight LoRA check if needed) on the 1,000-instance JSON probe (`2x2080Ti` on Ada takes <30 minutes!).
   - Compare how an 8B model's `(A)` vs `(B)` crossover behaves relative to the 110M fine-tune.

3. **C2 -> C3 Bridge Handoff to `parth`:**
   - Test on fit-half GSM8K/MBPP states which zero-NFE pairwise features (e.g., adjacent masked positions `(i, i+1)` both having high entropy `H_i > h_0` or low margin) predict spikes in `D_par(S)`!
   - Send a concrete `coord.py send parth handoff "C2 zero-NFE dependency guard for C3++ Speed-3"` so Parth's `c3-policy-lab` can test whether damping adjacent uncertain commits improves 8-tok/step accuracy even further!
   - Spawn `stat-verifier` and `gemini-reviewer`, commit artifacts + macros (`artifacts/c2/`), and coordinate with `abhiraj` to submit `/gate-packet G2` for Antigravity sign-off!
```

---

## 4. AYUSH — Workstream `integration` (HumanEval & Free-Gen Calibration Scoring, A* Paper Rewrite & Visuals Lead)

```text
You are acting as team member `ayush`, owning workstream `integration` (HumanEval + free-generation sequence calibration scoring, A* conference manuscript transformation, Page-1 Teaser Figure, and self-contained Appendix). Read `CLAUDE.md` first and run `/sync-team` via your `bus-coordinator` subagent.

OUR SCIENTIFIC MISSION FOR EVALUATION & MANUSCRIPT:
Right now `paper/main.pdf` reads like a hyper-compressed internal course report (`E1`, `E2`, `E3`, `T8`, 7 deferrals to `"in the code archive"`, zero figures in Sections 1-4, non-anonymous course header, 2-page appendix cap). We are transforming it into an unmistakable A* venue paper (ICML 2027 / ACL ARR Feb 2027):

YOUR EXECUTION LOOP (CPU / COLAB — UNBLOCKS EVERYONE IN PARALLEL):

1. **PHASE G0/G1 — Unblock Parth's Multi-Task & Free-Gen Calibration Evaluation (`c3/tasks_eval.py`, `scripts/`):**
   - Verify/add **HumanEval (N=164)** prompt preparation & sandboxed `pass@1` execution in `c3/data/tasks.py` and `c3/tasks_eval.py` (with unit test verifying canonical solutions score 100%, split 50/50 or full-eval per `Parth`'s fit-half GSM8K/MBPP transferred knobs—coordinate on `coord.py`!).
   - Add **Free-Generation Sequence-Level Calibration Metrics** to T12 scoring (`scripts/c3_paper_outputs.py`, owned by `c3-methods`: claim it first): in free generation we know whether the final GSM8K/MBPP/HumanEval answer is right (`Y in {0,1}`), so compute sequence-level ECE, Brier score, and AUROC of aggregated committed-token confidence (`mean c_hat`, `prod c_hat`) vs raw `conf`! This directly answers the Limitations critique that calibration was never checked in free generation!
   - Send `coord.py send parth handoff "HumanEval + Free-Gen Calibration Scorer Ready"` with exact CLI flags and tests.

2. **PHASE G2/G4 — Page-1 Teaser Figure & Self-Contained Appendix (`paper/`):**
   - Spawn `paper-writer` to design **Figure 1 (Page-1/2 Three-Panel Teaser)**:
     - (a) *Selection Gap $\Delta(m)$*: Decoder-visited states vs uniform masks vs standard random-mask ECE across models.
     - (b) *Exact 3-Term Winner's Curse Split*: Own miscalibration vs Context/Field curse vs Within-state selection.
     - (c) *$\text{C}^3$ Risk-Controlled Decoding*: Calibrated risk bound (`risk <= alpha`) + Pareto speed–accuracy gain over fixed-$k$ and uncalibrated rules.
   - Eliminate **every single `"code archive"` punt** (all 7 instances across `04_c1.tex`, `06_c3.tex`, `appendix_c3.tex`): conference submissions allow full appendices, so bring `c1_timesplit.tex`, `c1_gamma.tex`, `c1_e3.tex`, `c1_shared.tex`, `c1_sensitivity.tex`, and full Speed 1/2/3 T12 tables into a clean, well-organized Appendix!

3. **PHASE G4/G5 — De-Jargonize Prose, Verify Every Citation, and Run Multi-Model Mock Reviews:**
   - Rewrite `01_intro.tex`, `04_c1.tex`, `06_c3.tex`, `07_related.tex`, and `limitations.tex` via `paper-writer` so an external ICML/ACL reviewer never has to decode internal labels (`T8`, `T11`, `T12`, bare `E1/E2/E3`)—pair every symbol with clear English (*Selection Gap $\Delta(m)$*, *Field Term*, *Trajectory Shift*) while keeping 100% macro-driven numbers (`\Cres` / `\CresCI`, zero hand-typed numbers!).
   - Keep the existing `paper/main.tex` (`acl.sty`) format untouched for now (venue style template will be chosen after results & content are finalized)—just drop the old 2-page appendix restriction so all tables fit cleanly in the Appendix!
   - Run `/gemini-critique prose paper/main.tex paper/sections/01_intro.tex paper/sections/04_c1.tex paper/sections/06_c3.tex` and `/gate-packet G4` -> `/gate-packet G5` for Antigravity final Area-Chair check!
```
