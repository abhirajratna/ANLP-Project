# Deviations from plan v2 (documents/C3_Detailed_Plan_v2.pdf)

Recorded before the tag `prereg-v1`. Entry 16 discloses report-half rows that an
exploratory notebook read before the tag. Each entry gives what the plan says, what
was done, and why. Later deviations are appended with a date; nothing above them is
edited.

## Fixed before the freeze (12 Oct 2026)

1. **Contamination threshold seen before it was fixed in code.** Plan v2 T4 says to fix the
   flag threshold before looking, and suggests 32 of 50 tokens. That value was adopted on
   25 Sep, but it went into the code (`c3.CONTAM_THRESHOLD = 32`) only on 12 Oct. The
   screens on both base models ran on 29 Sep with `--threshold 32` passed by hand
   (`artifacts/contamination_*.json`, `threshold_source: "--threshold (not yet
   pre-registered)"`), so their results (2/1,979 and 1/1,976 flagged) were seen first.
   The threshold is the plan's suggested value, not one chosen after looking.

2. **fp16, not bfloat16, for the main 8B runs.** Plan v2 runs the 8B models in bfloat16.
   Ada's RTX 2080 Ti (compute 7.5) has no bfloat16, so the main runs use fp16 split over
   two cards (`device_map=auto`, 9 GiB each; user decision, 29 Sep). Every forward pass
   is checked for inf/NaN logits, and a document that overflows is left out and listed
   (`doc_ids_failed`), so the omission is visible. The T8 precision control compares
   4-bit with fp16, not with bfloat16.

3. **E3 for top-k decoders only.** Plan v2 Sec. 3.3 and T7 ask for decoder-induced
   states from every T12 decoder (top-k, threshold, margin, entropy). This sweep
   collects teacher-forced confidence top-k trajectories for k = 2, 4, 8 (the collection
   defaults). E3 is pre-registered for those arms. The other decoders' trajectories are
   not collected here.

4. **Non-determinism floor per model family.** Plan v2 T1 measures the floor once
   (LLaDA-8B-Base: 0, `artifacts/t2_pilot/floor_llada_base_fp16.json`). The declaration
   rule needs a floor for every arm, so the Dream floor is measured the same way
   (`slurm/submit_c1.sh floor dream-7b-base`) before any Dream arm is analysed. Each
   Instruct checkpoint uses its Base family's floor.

5. **Split for GSM8K and MBPP.** The plan's 50/50 rule ("documents are split 50/50 with a
   fixed seed") is applied to the task test sets with the same function and seed as
   FineWeb (`scripts/make_task_split.py`; `artifacts/split_manifest_{gsm8k,mbpp}.json`).

6. **One MBPP document excluded for length.** Task documents longer than 1,024 tokens
   (prompt plus answer) are excluded and listed in each run's metadata
   (`collect_traces.py --max-doc-tokens 1024`). Only MBPP test 482 is affected: 3,986
   tokens, 3,730 of them a prompt of test asserts holding a long literal. Every other
   task document is at most 943 tokens. The whole sequence goes through each forward
   pass, and 482's float32 logits (~1.9 GiB at LLaDA's vocabulary) do not fit a 2080 Ti
   beside the weights. The first LLaDA-Instruct MBPP run (job 17746) crashed with CUDA
   OOM on it after 450 documents. That run is kept, partial, at
   `/share1/abhiraj.ratna/traces/c1-llada-instruct-mbpp/` and is not used. MBPP is
   re-collected from scratch at one commit as `c1-llada-instruct-mbpp-v2`. Dream-Instruct
   MBPP carries the cap from the start.

## Added 24-25 Oct 2026, before the tag

Items 7-14 are reserved for the T13 ablation entries (branch `t13-ablations`).

15. **Eq. 2/3 bootstrap at 1,000 resamples.** Plan v2 Sec. 5 asks for 10,000 document
    resamples for every interval. The Eq. 2/3 interval (beta_z, gamma_k) refits the
    regression per resample: ~3.7 s on 150 documents with 8 CPUs (measured). On a whole
    FineWeb run (~120M rows) it takes ~310-475 s with one worker, where memory allows
    three workers; that figure is extrapolated from the 9M- and 30M-row jobs 36215, 36251
    and 36422, not measured on a whole run. At 10,000 that is weeks per run. It runs at
    1,000 in the primary run and in the T8 precision comparison's beta_z (Eq. 2 on
    winners), and at 200 in the two knot runs. Counting fixed costs and E1/E2, a knot run
    takes ~8-12 h and a whole FineWeb arm ~2.2-3.3 days. The knot runs are sensitivity
    panels and their intervals are descriptive: at 200 resamples an endpoint's Monte Carlo
    error is ~0.19 SE and p resolves only to 1/200, so nothing is declared from them. The
    contamination-clean, time-split and additive-calibrator runs report E1/E2 only
    (`--skip-regression`). Every other interval, including the E1 and E2 contrasts in the
    Holm families, stays at 10,000.

16. **Report-half rows read before the tag (disclosure).** On 24 Oct an exploratory
    notebook (`notebooks/c3_dorigo_methods.py`, PR #18; not part of this pre-registration)
    computed report-half statistics on `main-110m-v3` and `timesplit-110m-v3` before
    `prereg-v1` existed. Only ayush saw the numbers; they were not committed or shared.
    `main-110m-v3` is the `Mdlm` arm, a member of both Holm families. Since 2b72e12 the
    notebook reads the fit half only by default. Most frozen choices were posted on 23 Oct,
    before that run. Four were settled after it, on 25 Oct, and none depends on data:
    (a) the knot runs at 200 resamples (item 15; proposed by ojas on 23 Oct, accepted by
    abhiraj on 25 Oct); (b) the T8 precision beta_z at 1,000 resamples (item 15); (c) the
    claim rule: a family member is claimed only if it is declared AND rejected by Holm,
    which with every floor 0 is the Holm rejection alone, so it cannot change a result;
    (d) each Holm family's size is fixed at 7 labels x 2 arms = 14, and a missing member
    counts as p = 1, which can only make the test more conservative.

## Choices the plan leaves open, fixed here (for sign-off)

- E1/E2 Holm families: arms `uniform` and `decoder:topk_conf:k4` across models x datasets.
  k = 2, k = 8 and `uniform_matched` are exploratory.
- Context calibrator: interacted (ell x field features), the code default. Plan v2 T6(2)
  writes the additive form, which is reported as a sensitivity check.
- E3 joint test of the type terms: a sup-t test that the difference curve is zero, with
  the document bootstrap. A Wald test on the spline coefficients over-rejected on
  simulated nulls.
- T8 temperature: one temperature per mask-rate bin on the top-1 log-odds,
  c = sigma(ell / T), fitted by the NLL of correctness on the fit half. This is the
  primary row: it is exact from the trace and acts on the confidence Delta(m) uses. The
  softmax temperature (logits / T, rebuilt from the stored top-20 probabilities plus an
  even tail, fitted by true-token NLL) is a sensitivity row. The order was changed after
  a development run on 150 fit-half LLaDA-Base documents (job 18932, 13 Oct; no
  report-half document). There the softmax fit gave T = 0.86-0.95 in every bin and arm,
  sharpening confidences the model already reports nearly calibrated. The suspected
  cause is that the even tail makes sharpening look cheap: it spreads the residual mass
  over ~126k tokens, so raising it to 1/T > 1 makes it vanish. This could not be checked
  without the full logits.

## After the freeze

### Added 26 Oct 2026, after the prereg-v1 tag (6b4c25e)

17. **T12 decoder sweep: protocol fixed before any report-half generation (26 Oct 2026).**
    T12 is not a pre-registered endpoint (`documents/final-plan.md:55-56`) and `prereg-v1`
    freezes no T12 number. Its choices are fixed here, before any T12 report-half problem is
    decoded, so none can depend on a report-half result. Plan v2 T12 runs eight decoders on
    GSM8K, MBPP and HumanEval in bfloat16; the final plan defers (not run here) C3b and
    HumanEval, leaving seven decoders x three speeds on GSM8K and MBPP.
    - Fixed settings: LLaDA-8B-Instruct, zero-shot chat prompt, gen 256, block 32, greedy,
      fp16 (as item 2; the C3a calibrator's traces are fp16), on the report halves of
      `artifacts/split_manifest_{gsm8k,mbpp}.json`.
    - Platform: Jarvis Labs, 2x RTX PRO 6000 (Blackwell). A machine is not mixed within a
      task. The fit-half sanity reference ran on Ada (2080 Ti, fp16, lm-eval 5-shot) and
      scored 83.5 / 84.5 (top-k k=1 / threshold 0.9) against the published 79.3 / 79.2.
    - Speed of a configuration = 256 N / sum(NFE) over its N problems (total generated
      positions over total forward passes), not the mean of per-problem ratios.
    - Knobs are calibrated per task, on fit-half problems only (GSM8K and MBPP each from
      their own run of `prereg/t12_cal.json`, 32 configurations (after the extension below); 32 and 24 problems in
      `scripts/jarvis_t12.sh calibrate`). `scripts/pick_knobs.py` refuses any report-half
      record. top-k, margin and PC-Sampler are exact at k = 2, 4, 8 tokens per step.
      Threshold, entropy-bounded, KLASS and C3a knobs are interpolated, in log(speed), to
      2, 4 and 8 tokens per step. They are chosen by speed alone, never by fit-half accuracy.
    - Matching: for each C3a setting, each baseline is taken at its setting whose tokens per
      step is nearest, within +-10% of C3a's, else '---'. The tokens per step matched is each
      configuration's aggregate speed (256 N / sum(NFE)) in the report-half run of that
      task. Per-configuration accuracy carries a 95% Wilson interval. The difference is the
      paired accuracy difference on the shared doc_ids, with a 95% percentile CI from 2,000
      bootstrap resamples of problems (seed 20261030). There is no Holm family and no
      declaration rule: T12 numbers are exploratory.
    - KLASS: if its fastest calibrated setting cannot reach 8 tokens per step within +-10%
      (history 2 caps it at 32/3 = 10.7, and reaching 8 needs nearly every position stable
      by step 3), that setting takes the speed-3 slot. `pick_knobs.py` records
      `"unmatched_at_target": true` and the tokens per step achieved, and the speed-3
      comparison reads '---'.
    - Main-text table (primary operating point, chosen by parth on 26 Oct 2026, before any
      report-half generation): §6's matched-speed table shows, per task, the speed-2 slot
      (target 4 tokens per step), at the C3a alpha that `scripts/pick_knobs.py` writes to
      `prereg/t12_grid_<task>.json`; speeds 1 and 3 appear in full in the appendix figure and
      the code archive's results table, and no slot is chosen after a report-half number is read.
    - Grid extension (fit half only). The first fit-half calibration (375b079, 25
      configurations, Jarvis instance 550443, 1,400 records) could not reach 7.2 tokens per
      step for MBPP threshold, C3a and entropy-bounded, or for GSM8K entropy-bounded, so
      `pick_knobs.py` refused. Using those fit-half speeds only, the grid was extended to 32
      configurations (threshold tau 0.2 and 0.1; entropy-bounded gamma 10, 30 and 100; C3a
      alpha 0.75 and 0.9; `prereg/t12_cal.json` at 4435c13, sha256 7d58d9a0e633...) and
      recalibrated (run 7d58d9a0, 1,792 records, 0 errors) before any report-half
      generation. KLASS remains unmatched at speed 3 (4.77 and 4.32 tokens per step), as the
      KLASS rule allows.
    - Files: the calibration grid `prereg/t12_cal.json` is at branch `ayush/t12-grids`,
      commit `4435c13041227cfd3d6f13a6d424300c6b2b3092`; `scripts/pick_knobs.py` is at
      branch `parth/t12-driver`, commit `daff750c251f8e49fb62c40f8fad12b80cb4ee04`. The final per-task grids
      (`prereg/t12_grid_gsm8k.json`, `prereg/t12_grid_mbpp.json`) are committed before the
      report-half run, and their hashes are recorded on the coordination bus.
    - No T12 result changes any choice frozen in prereg-v1 or prereg-v1.1.
    - Amendment (28 Oct 2026, before any H200 report-half generation): no RTX PRO 6000
      container was free in Jarvis IN1 for most of 28 Oct, and the first report attempt (RTX
      PRO, 1 GPU, commit ffff6cb) was paused mid-run by a launcher fault (fixed in
      `parth/t12-jarvis-cli` 202fb7f). The report half is therefore run afresh with both
      tasks wholly on 1x H200 (Jarvis IN2), with the same code (ffff6cb), the same per-task
      grids and fp16. The fit-half knobs stay as calibrated on RTX PRO 6000: tokens per step
      is a forward-pass count and does not depend on the GPU, and matching uses each
      configuration's report-half speed. No task mixes machines. The first attempt's partial
      RTX PRO records are kept as an unreported cross-check.
    - Execution detail (recorded 28 Oct after the H200 launch; no change to decoding, knobs,
      grids or precision): one worker per GPU left the H200 ~44% idle (per-step Python
      bound), so the run uses 3 worker processes per GPU (`T12_WORKERS_PER_GPU`, commit
      a9abd7b on `ayush/t12-grids` = ffff6cb plus that option), and the two tasks run on
      separate 1x H200 instances (GSM8K and MBPP, each task wholly on one instance, 3
      shards). The 1-worker GSM8K start (213 records) is set aside unreported, like the RTX
      PRO attempt.
    - MBPP reduced N (recorded 28 Oct 2026, before any MBPP report-half record is scored or
      read): the MBPP instance (552094, renamed 552265 by Jarvis on resume; same disk) was
      paused at 19:30Z when the team's Jarvis wallet could fund only one task to the end, and
      GSM8K was given priority. The stop was set by the wallet and a clock time, not by any
      outcome. Problems are the outer loop of each shard, so the problems with all 21
      configurations form a prefix of each shard's fixed order (41, 39 and 41 problems).
      MBPP is reported on N = 121 of 250 problems; records of the incomplete problems are
      dropped. Accuracy, tokens per step, matching and the paired bootstrap all use that
      subset, and §6 states N per task (GSM8K 659, MBPP 121). The few seconds of MBPP records
      the GSM8K instance (552084) wrote after its task ended are excluded (one machine per
      task). Records: HF `ANLP-project/c3-traces-8b`, `t12/report-a9abd7b/mbpp/` (commit
      6c6113c); GSM8K, complete, at `t12/report-a9abd7b/gsm8k/` (commit 87aa056). If MBPP
      is later resumed on the same instance to 250, this bullet is withdrawn.
    - MBPP completion run (recorded 30 Oct 2026, after N = 121 was scored and before any
      record of the remaining 129 problems is scored): after a wallet top-up, the remaining
      MBPP problems are run on a second 1x H200 instance (same GPU type, commit a9abd7b, grid
      and 3 shards, 3 workers; a Jarvis VM, 555317, because no H200 container was free),
      resuming from the saved records (HF 6c6113c). Because this mixes two machines within a
      task, the §6 MBPP result stays N = 121 (the MBPP reduced-N bullet stands). The completed
      N = 250 run, if it finishes, is reported only as a sensitivity check (code archive):
      same metrics, same matching rule, and the same paired bootstrap, whatever it shows. It
      does not replace or change any number in the paper. Its outputs come from a separately
      tagged run of `c3_paper_outputs` (mixed-machine guard overridden only there) and never
      feed `artifacts/c3/macros_c3.tex`.
    - KLASS implementation differences (found 29 Oct, AFTER the GSM8K report half was
      scored; no code, knob or reported number changes): a review against the reference
      implementation (shkim0116/KLASS, `llada_klass.py`) found (A) our KL stability history
      covers only the active 32-token block (`c3/decode/loop.py`), so each block starts with
      two forced one-token steps, where the reference keeps history over all positions and
      forces about one; this lowers KLASS's speed at a given threshold, so the fixed knob
      path needed a lower confidence threshold (0.29 and 0.2 on GSM8K, 0.23 and 0.2 on MBPP, at
      the two faster settings; the published range is about 0.6) to reach them; (B) the KL is computed as KL(previous ||
      current), the reverse of the reference; (C) blocks are 32 tokens, not the paper's 64
      (a setting shared by every decoder). At its published thresholds our KLASS runs at
      about 2.6 tokens per step, as in the paper. KLASS's two faster rows are reported as
      computed and marked as off its published operating point; no comparison in the text
      rests on them. Any corrected-KLASS run would be exploratory and never replace these
      rows.

18. **Step order: E1/E2 banked before Eq. 2/3 (scheduling only).** The Eq. 2/3 FE bootstrap
    did not fit the 96 h Ada job cap on the 120M-row arms (measured: LladaBase job 39851,
    eq2_fe 5-8 min per resample per worker; DreamBase job 39510, eq3_fe ~100 s per resample
    per worker, first of 7 mask kinds still running after 16 h). Each arm's primary
    `c1/<Label>` command is therefore first run with `--skip-regression` into
    `prereg-v1-e1e2/` (`slurm/prereg_analysis.sbatch`, `C3_E1E2_ONLY=1`, PR #47). The E1/E2
    Holm families come only from the 10,000-draw reweighting bootstrap
    (`scripts/analyze_traces.py:154-196` at `prereg-v1`; bootstrap counts drawn once at
    `:401`), so their numbers are identical to a full run; Eq. 2/3 follows separately. No
    frozen choice changes.

19. **Eq. 2/3 bootstrap warm start.** From commits cc9cc85 and 51657cb (branch
    `abhiraj/eq23-warm-start`) each Eq. 2/3 bootstrap resample's IRLS starts from the
    full-sample fit instead of zero; estimator, ridge, tolerance, max_iter and resample
    seeds unchanged. The penalised objective is strictly concave, so a converged draw does
    not depend on where it started; against an independent high-precision solver warm draws
    are exact to <=2e-9 and CI endpoints move by <=3e-10. Where the frozen cold start hit
    max_iter, its draws were not optimal (errors up to 9e-2 on synthetic hard cases);
    unconverged point fits and draws are now restarted once from their last iterate, and any
    still unconverged are counted and marked §. `--eq-cold-start` reproduces `prereg-v1`
    output exactly. On real data (fit-half documents only; 50 and 200 documents of LladaBase
    decoder:topk_conf:k2; full-sample fit plus 10 bootstrap resamples each, using each tag's
    own code), the prereg-v1 cold start converged in every case but slowly: median 49 IRLS
    iterations (max 58) and about 270-340 step-halvings per fit, 16 s and 63 s per fit.
    Under prereg-v1.1 every resample converged in 5 iterations with no step-halving, 29-32
    times faster, and coefficients agreed with the cold fits to within 1.3e-12; the
    full-sample fits were identical. On the observed data the change is therefore a speed
    change only. Non-convergence was seen in synthetic hard cases only. Diagnostic scripts
    and output: ANLP-project/c3-traces-8b, diagnostics/fediag-2026-10-26/. The library default stays cold, so other callers (`run_controls`,
    `run_stage0`, `c3/sim`) are unchanged. Convergence of point fits and draws is now
    recorded (`point_converged`, `point_restarted`, `n_nonconverged_draws`).

### Added 30 Dec 2026, for the conference version

20. **C1: ECE/ICC mask bug, and a corrected E2 estimator.** Both change numbers in the
    31 Oct report. E1 (`Delta(m)` and its contrast) is bitwise unchanged.
    - **Bug.** `c3/endpoints/e1.py:winner_gap` edited the caller's `pos_mask` in place, so with
      `--pools mc` (the frozen command) `scripts/analyze_traces.py` computed ECE, smooth ECE,
      the residual ICC and the native gap only on states with at least 32 masked positions,
      while the report says all masked positions. Fixed; `tests/test_e2_boot.py` guards it.
    - **E2, three changes**, each opt-in in `scripts/analyze_traces.py`. The defaults stay those
      of `prereg-v1`. (i) `--calibrator-population eval`: calibrators are fitted on the states
      the averages keep (|M| >= 32), which makes the field term zero at m=1 as Proposition 1
      says. (ii) `--own-form spline`: pi(l) has the context model's own form; isotonic against
      logistic puts the difference between the forms into the field term. (iii) `--cal-boot`:
      intervals refit both calibrators on each resampled fit half.
    - **How they were chosen.** (ii) and (iii) from simulations with known truth: field-term
      intervals covered it in 0% (frozen), 2-8% ((iii) alone) and 96-98% ((ii)+(iii)) of 100
      runs of 600 documents. (i) follows from the definition of the m=1 population. The report
      half had already been read for the 31 Oct report, so the corrected E2 is a post hoc
      correction, not a pre-registered test. **Corrected 30 Dec 2026:** the 96-98% came from
      scratch runs and overstates the coverage. The committed script (`scripts/e2_coverage.py`,
      `artifacts/t0/e2_coverage_v1.json`, 100 runs of 600 documents) gives, for the E2 contrast,
      97% and 99% where the truth is 0, and 89% where the miscalibration depends on context: the
      corrected E2 still reads high there, by 0.0035 on a truth of 0.008.
    - **Seen before this entry was written:** an exploratory rerun of the four instruct arms
      (2,000 resamples). E2 kept its sign in all 8 cells; for LLaDA-8B-Instruct on MBPP, k=4
      decoder states, it fell from 0.036 to 0.008 with an interval that includes 0.
    - **Reporting.** The corrected E2 is the main result, with the frozen E2 beside it in the
      appendix for every arm.
    - **Result (30 Dec 2026, `artifacts/c1/corrected`, all ten arms).** E1 reproduces to
      rounding, the frozen E2 to 2e-7. The claim rule (declared, and Holm over the same 14
      cells) holds for 10 corrected E2 cells instead of 14. The four that drop out: k=4 decoder
      states of both base models and of LLaDA-8B-Instruct on MBPP (interval includes 0), and
      uniform states of LLaDA-8B-Instruct on GSM8K (declared, not rejected by Holm). The
      committed-token gap is 1.9 to 3.4 times the random-mask ECE (unrounded 1.86 to 3.41), not
      1.8 to 4.4.

21. **C1: a model x text 2x2 (new, exploratory).** Written, and revised after an internal audit,
    before any of its new traces was read. The seven arms pair base models with FineWeb-Edu and
    instruct models with tasks, so they cannot tell instruction tuning from the text.
    - **Cells.** LLaDA-8B {Base, Instruct} x {FineWeb-Edu, GSM8K}, fp16, documents 0-499 of each
      corpus, the C1 design unchanged. By the frozen manifests that is 248 fit and 252 report
      documents on GSM8K, and 245 and 248 on FineWeb-Edu, where 7 are under 256 tokens and are
      never collected; documents with no state of |M| >= 32 do not contribute, and the output
      counts those that do. GSM8K uses one plain-text prompt with the first four training
      examples, so both checkpoints read identical tokens. A document skipped for overflow in
      one cell is dropped from every cell of its text and listed. Base on FineWeb-Edu is taken
      from `c1-llada-base`. Its report half and that of the chat GSM8K arm were read for the
      31 Oct report.
    - **Quantities**, uniform and k=4 decoder states: E1 and its three parts (corrected
      settings of deviation 20), Delta(m) at each m, and E1 at matched mask rates: E1 within the
      bands (0.35, 0.55], (0.55, 0.75], (0.75, 1], averaged with equal weights. Effects: tuning
      on each text, text in each checkpoint, both main effects and the interaction, fixed in
      `scripts/c1_factorial.py` (`EFFECTS`). Also Instruct with the zero-shot chat prompt minus
      the four-shot prompt on the same questions, and the comparison the seven arms could make
      (Instruct chat GSM8K minus Base FineWeb-Edu).
    - **What the effects can mean.** "Text" is corpus, prompt and span length together. GSM8K
      answers average about 90 tokens against 256, so |M| >= 32 keeps higher mask rates there,
      and E1 grows with the mask rate in decoder states of the chat arm. Text effects and the
      interaction are therefore read from the matched-rate E1, with the plain one beside it.
      Tuning effects compare equal state sizes within a text. The chat comparison also changes
      the number of examples and the scored ending (end-of-turn token against a blank line) and
      shares documents, not masks. Either checkpoint may have seen GSM8K's training examples or
      questions.
    - **Inference.** 95% document-bootstrap intervals (10,000; two-stage 1,000 for the parts),
      paired within a text, independent across texts. No p-values, claims or Holm family. All
      effects are reported whatever their sign. One model family: nothing is said about Dream.

22. **C1: E1 by mask rate (new, exploratory).** Prompted by the audit of deviation 21. E1 is
    computed within the mask-rate bands (0, 0.35], (0.35, 0.55], (0.55, 0.75], (0.75, 0.9] and
    (0.9, 1] by `scripts/c1_mask_rate.py`, for every arm, both halves separately. The report
    halves of the four instruct arms had been looked at this way (2,000 resamples) before this
    entry was written: in k=4 decoder states E1 was +0.18 to +0.38 above a rate of 0.9 and
    between -0.05 and +0.04 below it. The band edges were chosen before that look, except 0.9,
    which was added for it. Intervals only, no claims. A decoding rule may use the fit halves
    only.

23. **C1: the whole winner's curse (new, exploratory).** By Proposition 1 the field term plus
    residual selection is the winner's curse, and the sum does not depend on the features the
    context calibrator uses. Its m = 32 minus m = 1 contrast (E1 minus the Own contrast) is
    reported with a two-stage interval for every primary cell, uniform and k=4 decoder states.
    The point estimates could be read off Table 2 before this entry was written; the intervals
    could not. Intervals only, no claims, no Holm family. Needed because the split between the
    two parts moved with the estimator (deviation 20), while their sum can move only through
    the own-confidence calibrator.

24. **C1: the whole winner's curse with more knots in the upper tail (new, exploratory
    sensitivity check).** Written before any of its results on real traces was computed. The
    spline pi_hat(l) of deviation 20 is linear in log-odds above its last knot, the 95th
    percentile of the scores, and most winners of large pools lie above it. In the simulated
    `context` world that alone makes the whole curse read low by 0.007 against a true 0.008. The
    runs with 5 and 13 knots end at the same percentile and cannot show it.
    - **Change.** Knots at the 98th, 99th and 99.8th percentiles are added to pi_hat(l)
      (`--own-form spline_tail`). Everything else is as in deviations 20 and 23. The knots were
      chosen on the simulation.
    - **Reported.** The Own and whole-curse contrasts (m = 32 minus m = 1) with two-stage
      intervals, for the seven arms of Table 2, uniform and k=4 decoder states, beside the
      values of deviation 23, whatever they show. Not reported: its E2 and residual-selection
      terms. The two calibrators no longer share a form, and in the simulation E2's error grew.
      E1, E2 and their Holm families do not change.
    - **Decision rule.** The paper says that a base model's growth in decoder states is mostly
      ordinary miscalibration only if Own is more than half of E1 with both sets of knots, and
      that an instruct arm has a winner's curse only if both intervals lie above 0.
    - **Result (30 Dec 2026, `artifacts/c1/corrected_tail`).** Both parts of the rule hold in k=4
      decoder states. Own is 186%, 76% and 130% of E1 for LLaDA-8B-Base, Dream-7B-Base and the
      110M model with 9 knots, and 183%, 74% and 120% with the added ones. All four instruct
      intervals of the whole curse lie above 0 with both. No contrast of the whole curse moves by
      more than 0.005. In simulation the added knots remove the bias (-0.0067 to +0.0002,
      `artifacts/t0/e2_coverage_tail_v1.json`), but they were chosen on that simulator.

25. **C1: the whole winner's curse in the 2x2 (new, exploratory).** Written after the result of
    deviation 21 (`artifacts/c1/c1_factorial_llada_fp16_v1.json`) was read. In k=4 decoder states
    of LLaDA-8B-Instruct on FineWeb-Edu, Own (+0.092) exceeds E1 (+0.040), so the whole
    curse is about -0.052; with the few-shot prompt on GSM8K it is about +0.007. The paper reports a positive
    curse for the four instruct arms, all of them on tasks with a chat prompt. Its scope therefore
    depends on these cells, and deviation 21 gave no interval for the sum of the two parts.
    - **Change.** `scripts/c1_factorial.py` also returns the whole curse (field term plus residual
      selection, from the same two-stage draws), and runs a second time with the tail knots of
      deviation 24 (`--own-form spline_tail`, Own and whole curse only). The rest is unchanged; the
      9-knot run must reproduce every number of the first.
    - **Reported.** Own and whole curse of every cell and effect, both masks, both sets of knots,
      whatever they show. Intervals only, no claims.
    - **Decision rule.** The paper calls the curse positive (negative) in a cell only if both
      intervals lie above (below) 0. Whatever the outcome, it does not call the curse a property of
      instruct models if any instruct cell fails to show it.
    - **Result (31 Dec 2026, `artifacts/c1/c1_factorial_llada_fp16_{v2,tail_v1}.json`).** The 9-knot
      run reproduces every number of the first. No whole-curse value moves by more than 0.0015 with
      the added knots, and both sets of knots agree on every cell's reading. In k=4 decoder states
      of LLaDA-8B-Instruct the curse is negative on FineWeb-Edu (-0.052 and -0.051), not detected on
      GSM8K with the few-shot prompt (+0.007, both intervals hold 0) and positive with the chat
      prompt (+0.023). LLaDA-8B-Base: slightly negative on FineWeb-Edu (-0.006), not detected on
      GSM8K. The paper therefore does not call the curse a property of instruct models. The chat minus
      few-shot difference holds 0, so the prompt is not shown to be the cause.
    - **Spline-free check (written after the result above, before it was run).** The negative curse on
      FineWeb-Edu is unexpected, and both fits are splines. `scripts/c1_binned_curse.py` replaces
      pi_hat(l) by accuracy in 60-quantile confidence bins of the fit half (edges from all positions and
      from the winners), and compares the raw accuracy of winners of 32 and of all positions by
      confidence band. If its interval in that cell does not lie below 0, the sentence leaves the paper.
    - **Result (31 Dec 2026, `artifacts/c1/c1_binned_curse_llada_fp16_v1.json`).** The sentence stays:
      -0.051 [-0.055, -0.047] in that cell. The other four cells agree with the spline (-0.006, +0.005,
      +0.007, +0.023, the same intervals on either side of 0). At confidence 0.5 to 0.7 the winners
      of 32 are right 48% of the time and all masked positions 32%, and winners are right more often in
      each of the seven bands from 0.3 to 0.999. (The edges give 117 to 119 bins, not 60: two
      sets of 60-quantiles, merged.)
26. **Section 6 (decoding) expanded beyond the frozen grid, for the v2 manuscript.** The
    pre-registered T12 grid (`prereg/t12_cal.json`) stands unchanged and every arm in it is
    still run and reported. Four things are added around it, none of which alters a frozen
    choice.
    (a) *KLASS was computing the KL backwards.* The reference implementation
    (`shkim0116/KLASS`, `src/model/llada_klass.py`) accumulates `p_curr * (log p_curr -
    log p_prev)`, i.e. `KL(p_now || p_prev)`; ours had the arguments the other way round,
    and KL is not symmetric, so the stability test was reading the wrong positions. Fixed
    at `0f1f274`, with the history kept for the whole sequence and one warm-up step per
    block at `2d2e871`. On a scripted case isolating the gate the two directions give 0.208
    and 0.034. Every KLASS number produced before the fix is withdrawn, not corrected: they
    are regenerated in the unified sweep, and none is quoted anywhere in v2.
    (b) *OSDT added as a baseline* (Shen & Ro, arXiv:2511.02077, Algorithm 1), with its
    threshold schedule profiled on fit-split data only. It is an addition to the comparison
    set, not a replacement for a pre-registered arm; `prereg/t12_cal.json` is untouched, and
    the code keeps the pre-registered seven mandatory while OSDT is calibrated only when
    present (`scripts/pick_knobs.py`, `ADAPTIVE_REQUIRED`). An unprofiled OSDT refuses to
    run rather than silently degrading to a static threshold.
    (c) *C3++ added*: a per-position ranker (`C3b`) over statistics the step's own forward
    pass already yields, a cumulative step-risk budget `sum_{j<=n} (1 - pi_hat_(j)) <= beta`,
    and a conformal calibration of beta (`c3/crc.py`). All design, fitting and knob choice
    is on `split == 0` only.
    (d) *Full official test splits.* v2 reports GSM8K-test (1319), MBPP-test (500) and
    HumanEval (164) in full, rather than the truncated runs the original schedule forced,
    so the numbers are directly comparable to published results. Because the policies were
    designed on `split == 0`, which is part of those test sets, every full-test table also
    reports the `split == 1` slice (GSM8K 659, MBPP 250) as the clean check.
    The reason for all four is that the work is now held to conference rather than course
    standards; none of them touches the fit/report split, the sign convention
    (Delta = conf - agree) or any pre-registered estimator.
27. **C1: mask rate, reported and used in the 2x2 (new, exploratory).** Written before the run of the
    second point. (26 is parth's, on section 6.)
    - **Deviation 22 was computed but left out of the paper.** Its results
      (`artifacts/c1/mask_rate`) bear on the headline: in k=4 decoder states of the four instruct
      arms E1 is +0.18 to +0.38 where more than 90% of the answer is masked and -0.05 to +0.04
      below that; in the base and 110M models it is not concentrated there. The abstract, the
      introduction and section 4 now say so, with a table of every arm.
    - **The 2x2's matched rates had one band from 0.75 to 1** (deviation 21), which joins these two
      regimes. Raised by parth in review of PR #87. `scripts/c1_factorial.py --fine-bands` adds the edge at 0.9 and also
      gives E1 and every effect inside each band. The edge comes from the look of deviation 22. In (0.35, 0.55] only GSM8K's longer
      answers contribute (191 of 249 documents).
    - **Decision rule.** The appendix keeps a statement on the text effect or the interaction in
      decoder states only if its sign, and that its interval excludes 0, are the same with three
      and with four bands. Otherwise it says that they depend on the bands. The values inside the bands are reported either way.
    - **Result** (Ada job 157492, `artifacts/c1/c1_factorial_llada_fp16_finebands_v1.json`; every E1 over
      all rates equals that of the three-band run exactly). k=4 decoder states, three bands then four:
      - text in Base +0.018 [0.009, 0.028], +0.019 [0.009, 0.028]: kept;
      - text in Instruct -0.025 [-0.037, -0.014], -0.010 [-0.021, 0.002]: **withdrawn, it depends on the
        bands**. It runs from -0.073 in (0.35, 0.55] to +0.067 above 0.9;
      - interaction -0.044 [-0.058, -0.030], -0.029 [-0.042, -0.015]: kept by the rule, but it is +0.041
        [0.011, 0.071] above 0.9, and the appendix says so;
      - tuning on GSM8K and the text main effect change sign and hold 0 with both; they were not stated.
      In uniform states only tuning on FineWeb-Edu changes (-0.012 [-0.015, -0.010], 0.000 [-0.004, 0.004]).
    - **The first-steps statement holds on the tasks only.** On FineWeb-Edu LLaDA-8B-Instruct's E1 is
      +0.030, +0.035, +0.032 and +0.074 from the lowest band to the highest. The abstract, the introduction and
      section 4 are worded accordingly.
    - **Added after an internal audit of the above:** what the band above 0.9 adds to the E1 of all states
      (`scripts/c1_mask_rate_share.py`, `artifacts/c1/mask_rate_share`; the bands' contributions sum to E1).
      Report halves of the instruct arms: 156% [124, 212] LLaDA GSM8K, 94% [87, 101] LLaDA MBPP, 90% [83, 98] Dream
      GSM8K, 101% [95, 108] Dream MBPP; fit halves 126%, 94%, 88%, 99%. The statements on the instruct models are for
      the arms' chat prompts: with the few-shot prompt LLaDA-8B-Instruct's curse on GSM8K is not detected.

28. **Section 6: final fits use the official train splits (31 Dec 2026, before any G3 run).**
    Deviation 26 reports the full test sets. Fitting on `split == 0` would then fit on part of
    the reported data, so the calibrators, conformal budgets, OSDT schedules and speed knobs
    of the final sweep are fitted on GSM8K train (7,473 problems) and MBPP train + validation
    (459 of 464). Five MBPP problems are left out because the test split repeats their text;
    `artifacts/split_manifest_mbpp-train.meta.json` lists them. The rule ignores case,
    punctuation and the word "python"; problems that are only similar remain. HumanEval has no
    training split and takes MBPP's fits. The fit-half (`split == 0`) results of G1 remain
    development results. The policies were still designed on `split == 0`, so the `split == 1`
    slice is reported beside every full-test number, as before.
    *GSM8K subset.* The calibrators and conformal budgets use a fixed random draw of 1,500
    GSM8K train problems (seed 20261231, `artifacts/c3/g3_fit_docs_gsm8k-train.json`), over
    twice the 660 of the G1 fits. MBPP uses all 459.
    *Conformal budgets.* The guarantee needs calibration and test problems to be exchangeable.
    Train against test is an assumption, and it may fail: the instruct models may have been
    tuned on GSM8K train, which would make the budget too loose on test. The guarantee is
    therefore stated as conditional on exchangeability. Before the knobs are frozen, the
    realised risk of each train-fitted budget is measured on `split == 0` of the test set. If
    the lower end of its 95% document-bootstrap interval is above alpha, the budget is
    recalibrated on `split == 0` alone, the calibrator stays as fitted on train, and the
    guarantee is claimed for `split == 1` only. Both budgets and both risks are reported.
    The risk is the loss the budget was calibrated with, on teacher-forced block-decoded
    traces. C3a and C3b are both fitted on the active-block rows of the block-decoded train
    traces; the calibrators frozen before G3 are not used in the final sweep. HumanEval has no such split, so MBPP's budget carries no guarantee there.
    `scripts/c3b_budget_transfer.py` applies this rule; it was written before any G3 trace existed.
    A recalibrated budget uses the documents that triggered it, so its guarantee is not exact given
    the trigger; the trigger needs high losses there, which make the budget smaller. If no budget
    can be recalibrated, that alpha has no budget and no guarantee. The check needs every
    `split == 0` document in every arm, except those the collection recorded as too long or
    non-finite, and at most 1% of them per arm (added 31 Dec 2026, before any trace was read by
    the check): above that it refuses, because the missing documents could decide the outcome.
    The token limit must be the one of the train traces. HumanEval takes the budget this rule gives MBPP, without a guarantee.
    A table row may cite an alpha only with the beta and the scope of guarantee in the output of
    that script; a recalibrated beta cites it on the `split == 1` slice, not on the full test set.
    `scripts/add_crc_budgets.py` adds these budgets to the sweep as rows of their own, beside the
    speed-matched ones, and its `claim()` returns the alphas and the scope a row may cite.

29. **C1 inside the decoder's block (new, exploratory; 31 Dec 2026).** Written, and revised after parth's and
    ojas's reviews, before any block-decoded trace was analysed (the last revision, 3aa0304, came two minutes after the
    collection jobs started). C1 draws its pools from every masked position
    of a state. A block decoder (section 6, blocks of 32) ranks only the masked positions of the first unfinished
    block, so the field its winner beats is smaller, and C1's traces do not visit its states.
    - *Data.* LLaDA-8B-Instruct, fp16, GSM8K test with the chat prompt, teacher-forced, decoded in blocks of 32
      with k = 2, 4 and 8 (`scripts/collect_traces.py --block-length 32`), both halves. The documents are not new:
      C1 has read their report half in other states.
    - *Quantity.* On states with at least 16 eligible positions: E1 = Delta(16) - Delta(1), Delta = conf - agree, with
      pools from the eligible positions (`block`), with pools from all masked positions of the same states (`span`),
      and their paired difference. 16 replaces C1's 32 because only a block's first state has 32 eligible positions.
      `scripts/c1_block.py`; exact pool expectations, 95% intervals from 10,000 document resamples.
    - *Rule for E1.* k = 4 on the report half decides. The pooled block E1 is above 0, below 0, or its interval holds
      0; in the last case the paper says that no change with the field is detected inside a block. The pooled value
      mixes full blocks with half-empty ones, whose most confident positions are gone. So the paper says that
      overconfidence grows (or falls) with the field inside a block only if E1 in full blocks (32 eligible) has the
      same sign with an interval that excludes 0. Otherwise it says that the effect depends on how full the block is,
      and gives E1 by fill (16-19, 20-23, 24-27, 28-31, 32). If the interval of the later blocks holds 0 or has the
      other sign, the sentence says "in the first block only". The result goes into Section 4 or the limitations in
      each case, with the span E1 beside it.
    - *Rule for the difference.* If the interval of block minus span excludes 0, the paper says that the smaller field
      shows less (or more) growth on the same states; otherwise it makes no comparison.
    - *Rule for the whole winner's curse in the block.* E1 minus own miscalibration, with pi_hat(l) fitted on the
      eligible rows of the fit half's states with at least 16 of them; intervals from 1,000 resamples with the refit.
      It is above 0, below 0 or holds 0 only if the two knot sets, `spline` (9 knots) and `spline_tail` (deviation 24),
      give the same of these three. If they differ, the paper says that the curse is not determined and prints both.
      If E1 is above 0 and both knot sets put the curse below 0, or both hold 0, the paper says that the growth is own
      miscalibration as far as we can tell; it does not say so when the curse is not determined. `decide()` in the
      script applies these rules.
    - *Not deciding.* k = 2 and 8 and the contrast at 32 are reported in the appendix. The contrast at 32 is given
      once: teacher-forced block starts are the same states for every k. No Holm family. Deviation 27 found most of
      this arm's E1 above a mask rate of 0.9, so we expect it mainly in the first block.
    - *Order.* The fit half is analysed first. After that the code may change only to fix an error, which is then listed
      here. The report half is run once. No decoding rule uses it; section 6 may use the fit half only. A group with
      fewer than 20 documents is recorded as missing. A trace that lacks a document is refused, unless the collection
      recorded it as too long or non-finite.
    - *Limits.* One model and one task. A teacher-forced span ends with the reference answer, while a decode has 256
      slots, so the states lack the blocks after the answer.
    - *Outcome (31 Dec 2026).* The fit half was analysed first (commit bb9dbb5, job 158446) and committed before the
      report half was run. The code did not change between them. The report half was run once (same commit, job 158462).
      Report half, k = 4, pools from the block: E1 is -0.027 [-0.034, -0.020] over all states, 0.042 [0.026, 0.058] in
      full blocks, and below 0 in each of the four other fill groups and in the later blocks. So the rule says "depends on
      how full the block is". The span E1 is 0.050 [0.043, 0.057] and block minus span -0.077 [-0.083, -0.070]: the smaller
      field shows less growth. The curse is -0.006 [-0.013, 0.001] and -0.007 [-0.014, 0.001]: it holds 0 with both knot
      sets. The sentence on own miscalibration is not used, as the pooled E1 is not above 0. The fit half gives the same
      E1 verdict. k = 2 and 8 also do; at k = 2 the curse is below 0 with both knot sets. Files:
      `artifacts/c1/block/c1_block_llada_instruct_gsm8k_{fit,report}_v1.json`; Section 4.1 and the appendix table.
      The full-block value mixes two opposite effects (found by ojas's agent in review of the result): Delta(32) - Delta(1) is
      0.164 [0.130, 0.197] in the first block and -0.054 [-0.075, -0.033] in later full blocks (fit half 0.200 and -0.041).
      The rule did not foresee this split, so the paper gives both values beside the rule's sentence.
      The table script was changed after the report half was read, only to print more of the stored values: the curse for
      k = 2 and 8, and the two rows of full blocks.

30. **Section 6: C3b's G1 results, corrected after abhiraj's audit (31 Dec 2026, before any G3 run).**
    (29 is abhiraj's, on block-decoded traces.) All numbers are from the fit half.
    - **Report-half documents were read for a design argument.** `scripts/c3_decode_shift.py`
      took no split manifest, so 80 of the 150 MBPP documents and 76 of the 150 GSM8K documents
      behind `artifacts/c3/g1_decode_shift.json` are from `split == 1`. It read their mask
      positions and the model's confidence, never `agree`. The argument was that C3b is fitted
      on rows a block decoder never ranks. The script now requires the manifests; on the fit half
      the share of such rows is 73.2% (MBPP) and 71.9% (GSM8K), against 70.6% and 73.8% before,
      and the conclusion stands (`artifacts/c3/g1_decode_shift_fit.json`). The policies and
      features were not changed by the rerun.
    - **No G1 conformal budget may be used for decoding.** The frozen budgets were calibrated on
      every masked row. On the active block, the only rows the decoder ranks, their risk exceeds
      alpha: at alpha = 0.05 it is 0.076 on MBPP and 0.107 on GSM8K
      (`scripts/c3b_active_block_audit.py`, `artifacts/c3/g1_active_block_{mbpp,gsm8k}_v2.json`).
      Budgets recalibrated on the active block are far smaller, and are diagnostics too, because
      these traces are not block-decoded. The final budgets are calibrated on block-decoded traces
      (deviation 28).
    - **The top-1 gain is established on MBPP only.** On the active block, C3b minus the model's own
      order is +0.85 points [0.39, 1.37] on MBPP and +0.27 [-0.01, 0.57] on GSM8K (95% document
      bootstrap, rankers held fixed). Its log-loss gain over C3a on the active block is
      0.0013 [-0.0008, 0.0035] on MBPP, not established, and 0.0006 [0.00005, 0.0012] on GSM8K.
    - **The active-block numbers above are a second version.** The first took a state's median ell
      over the active block alone, while the decoder takes it over every masked position. Found
      and fixed the same day, before any G3 trace was fitted (`PositionFrame.keep_state_median`; a
      test compares every feature of the fit with those of `decode`). The first version gave 0.075,
      +0.83 [0.37, 1.35], +0.26 [-0.01, 0.56], 0.0013 [-0.0010, 0.0037] and 0.0006
      [-0.00002, 0.0012]. Only the last changes its reading: its interval now excludes 0.
    - **Beta times the number of steps does not bound the expected wrong commits.** Every step
      commits at least one position, even when that position alone costs more than beta. At
      beta = 0.05 this is 66% (MBPP) and 67% (GSM8K) of the active-block steps.
    - **Matched-speed rows carry no conformal guarantee.** Deviation 26 sets beta to match a speed.
      Only rows run at a budget calibrated for an alpha fixed in advance may cite one, and every
      alpha asked for is reported, also those without a guarantee.
    - **The October report runs cannot be repeated from the current code.** `scripts/run_t12.py` now
      refuses a C3a or C3b calibrator from traces without blocks outside the fit half. The October
      sweep used such C3a calibrators, so `slurm/t12_report_ada.sh` and `scripts/jarvis_t12.sh` stop
      there. To repeat them, use the commit in each run's provenance stamp.
    - **Feature ranges.** The first step of a 256-token decode has `log_n_masked` = 5.545, above the
      5.533 that MBPP's fit saw (GSM8K's reaches it). C3b runs unclamped, as its budgets are
      calibrated; values outside the range are logged.
    - **Two limits of the features.** `block_rel_pos` divides by the length of the last block, which
      in a trace ends with the reference answer and in a decode at slot 256. The two structural
      features were chosen on the whole fit half, including the documents that calibrate the G1
      budgets; the final calibration uses train problems that played no part in that choice.

31. **Section 6: calibration of the whole answer (new, exploratory; 31 Dec 2026, before any decode recorded the
    confidences it needs).** Suggested by the co-PI review of G1. C1 and C2 measure single commits; this asks whether
    a decoder's committed confidence says that its final answer is right.
    - *Data.* The G3 sweep records. Each slot now keeps the log-odds of its token when it was committed, the step,
      and pi_hat for C3a and C3b (`c3/decode/generate.py`). Earlier records lack them and cannot be used.
    - *Confidence of an answer.* The geometric mean of its tokens' probabilities up to and including the first stop
      token. The arithmetic mean goes into the appendix. `raw` is the model's own probability, for every decoder;
      `own` is pi_hat for C3a and C3b.
    - *Measures.* AUROC, Brier score and ECE (10 equal-mass bins) against the answer being right, with 95% intervals
      from 10,000 resamples of problems; differences are paired. `c3/seqcal.py`, `scripts/seq_calibration.py`.
    - *Reading.* AUROC decides whether one decoder's confidence separates right from wrong answers better than
      another's; at equal speed, `raw` against `raw`. What the calibrator adds is `own` minus `raw` of the same
      decoder. A difference counts only if its interval excludes 0; otherwise the paper says that none is detected.
      `own` of C3b against `raw` of a baseline is not used as evidence for the commit rule, because it mixes the two.
    - *Beside it (added after abhiraj's review, same day, still before any such decode).* The AUROC of the answer's
      length alone, because the geometric mean may partly follow length, and the number of answers that never stop,
      which are scored over all 256 slots. A problem that fails under one decoder is left out for all of them, so
      accuracy here can differ from the table, which counts it as wrong; the number left out is reported.
    - *Limits.* pi_hat estimates agreement with the reference token, not the answer being right, so a low ECE or Brier
      score here would partly be a matter of scale, and a high one is not a failure of the token calibration. ECE is
      biased upwards on few problems. No Holm family. The clean slice is `split == 1`, as for accuracy.

32. **Section 6: C3b is developed further on train problems before the full sweep (31 Dec 2026, before any
    block-decoded train trace or development decode existed).** Asked for in the co-PI review of G1: the G1 version
    gains only +0.27 points [-0.01, 0.57] on GSM8K. The test sweep of deviation 28 waits for the choice below.
    - *Step 1, features, without decoding.* On the block-decoded train traces, active block only, cross-fitted by
      document inside the model half (`hash_halves`, `--conformal-seed` 2). The other half calibrates beta later
      and is not read here, as deviation 30 promises. The same holds for MBPP's 459. (F0) the G1 features; (F1) F0 with the block features (`c3/calibrators.py` BLOCK_FEATURES, without `block_progress`) in place of
      the features over all masked positions; (F2) F1 plus how much a position's prediction changed since the previous
      step: the change of ell, whether the top token changed, and an indicator where there is no previous step
      (the traces hold what this needs). Measured by log loss with 95% document-bootstrap intervals, by task; top-1
      commit accuracy is reported too. F1 is taken unless F0 is better by an interval that excludes 0. The reason to
      start from F1: F0 counts every masked position, at most the reference answer in a trace (median 90
      tokens on GSM8K, 51 on MBPP, on split 0 of the test sets) but 256 at the start of a decode, and a comparison on traces cannot see that
      shift. The features of the active block have one range in both. `block_progress` does not and is left out: a decode
      fills blocks 0 to 7, while in a sample of 50 MBPP answers 20 reach block 2 and 1 reaches block 7 (abhiraj's
      check of the features, which read no label). F2 replaces F1 only if its gain over F1
      excludes 0; if F0 beats F1, F0 is taken and F2 is not considered. Each model and task chooses on its own train
      traces, like the calibrators, which are fitted per model and task; step 2 uses LLaDA's choice on GSM8K.
    - *Step 2, neighbours, by decoding.* With those features: no penalty; adj = 2; adj = 8 (`budget_greedy`). A position
      costs (1 - pi_hat)(1 + adj) once a direct neighbour is chosen in the same step. On LLaDA-8B, FineWeb, C2's KL shift at
      distance 1 is 0.047 nats. At matched confidence it is 0.0136 for all other commits (3.4 times) and 0.0052 for
      those more than 16 away (9.0 times; `artifacts/c2/adjacency_llada-8b-base_fp16_main-kl-controls.json`). adj = 8 takes
      the second ratio as it is; adj = 2 is a milder value near the first. A KL shift is not an error probability, so
      neither is an estimate of the right penalty. Distance 2 also has a raised shift (0.029), which this rule ignores. That this shift causes C3a's loss at 8 tokens per step is a hypothesis.
    - *Problems.* 500 GSM8K train problems that no calibrator or budget is fitted on (seed 20261232,
      `artifacts/c3/g3_dev_docs_gsm8k-train.json`), LLaDA-8B-Instruct. Betas are set to 4 and 8 tokens per step from
      speed alone, on the first 50. The speeds on all 500 are read before any answer is scored; a variant more
      than 5% from its target gets a new beta and is decoded again, since a slower variant gains accuracy for
      that reason alone. The realised speeds are reported. If the pilot shows that 500 cost too much, the number is lowered before any
      accuracy is read. MBPP has no train problems left over; it takes GSM8K's adj. Dream takes LLaDA's.
      The paper says that adj was not tuned for MBPP or Dream.
    - *OSDT baseline* (added 31 Dec 2026, after the four schedules below existed and before any development decode).
      OSDT takes its thresholds from the first problem of the data, as its paper does (arXiv:2511.02077), and
      the paper argues that they are stable across inputs. Ours vary widely between blocks: LLaDA 0.12 to 0.97 on GSM8K and 0.11
      to 0.86 on MBPP; Dream 0.17 to 1.00 and 0.08 to 0.27. So: (a) the schedule of the first problem of the fit split is the one
      in the main table, whatever it scores. (b) Schedules are also made from the next four, so the five problems are
      GSM8K train 0, 1, 2, 3, 4 and MBPP train 0, 2, 3, 4, 5 (1 is left out by deviation 28). None of the GSM8K five is a fitting or development problem of C3b.
      The appendix prints all five schedules, the range of speeds each reaches, and each one's development accuracy with its
      own knobs set to the target speeds, within the 5% above; at one fixed eps the spread in accuracy would mostly be a
      spread in speed. No schedule is chosen by its score. (c) eps and kappa only lower a threshold, so a schedule may be unable to slow
      down to a target. Then the table gives OSDT at the reachable speed nearest the target and claims no comparison
      at the target; C3b and the threshold are also given at that speed, their knobs set by speed alone. The same holds for a target that is too fast.
      The paper's settings are block thresholds from the lower quartile, with kappa 0.75 and eps 0.20 on GSM8K and 0.80 and 0.10 on HumanEval. It has
      none for MBPP, where we take block and lower quartile as in both; kappa and eps come from our speed matching everywhere.
    - *Choice.* The smallest adj whose accuracy, averaged over the two speeds, is at most 1.0 point below the highest of
      the three. The accuracies compared are moved to the exact target speeds (added 31 Dec 2026, before any development
      decode; abhiraj): two variants 5% either side of a target are 10% apart, worth about 1.6 points at the threshold's
      October rate of 11.3 points per doubling from 4 to 8 tokens per step. The slope is accuracy per doubling of speed, the mean of the three C3b variants' own
      between their two settings, recomputed in every resample. Raw accuracies are reported beside, with the adj they would give. Speeds are taken over the problems that every
      decoded setting finished, at least 95% of the 500, or nothing is chosen; accuracy counts all 500. The resamples keep the
      measured speeds fixed. A problem that fails (non-finite logits, out of memory) counts as wrong for the variant it failed
      under, as in the final table; the number is reported. Threshold and
      top-k are decoded beside them, and top-k with the same neighbour cost (adj = 8), to tell whether a gain
      comes from C3b or from the penalty; it takes no part in the choice. With 500 problems a paired difference has a standard error of about 2
      points, so this chooses a version and proves nothing: it is run once, and is not a test that must come out
      significant. In abhiraj's simulation three equally good variants give adj > 0 in 36% to 45% of draws, so that
      adj was chosen is no evidence that it helps.
    - *Reporting.* Every variant is reported, also those that lose. The chosen one is run once on the full test sets
      and reported whatever it shows; the G1 version is not run beside it there.
    - *Guarantee.* The conformal loss is agreement with the reference token by token, on teacher-forced states, so it
      does not see the damage neighbours do to each other. If adj > 0 is chosen, the budget is calibrated with
      `budget_greedy`, whose committed sets are nested in beta, and the paper says what the guarantee leaves out. Written 1 Jan
      2027, before any development decode: `scripts/c3b_adj_budget.py` calibrates beta on the calibration half of the frozen fit, at the
      same levels; the grid of budgets is the fit's, continued at the same ratio to the first step at or above 1 + adj times its top (12.4 for adj 2, 38.6 for adj 8), because a position costs up to
      that much more. `scripts/c3b_budget_transfer.py` then checks these budgets as in deviation 28.

33. **Section 6: what the full test sweep has to show (31 Dec 2026; revised 1 Jan 2027 after abhiraj's and ojas's reviews;
    before any development decode, any fit on the train traces and any C3b decode of a `split == 1` problem).** Deviation 26 says
    what is run. It did not say which comparison is the result, at which speeds, or how several tests are handled. For the full
    sweep this replaces deviation 17's matching rule, resamples and main table, and its "no Holm family and no declaration rule";
    October's numbers keep them and stay exploratory.
    - *Known when this was written.* October's sweep of LLaDA on `split == 1` (GSM8K 659 problems, MBPP 121): C3a was level
      with the threshold at 2 and 4 tokens per step and 6.4 points below it at 8 on GSM8K, and level at all three speeds on MBPP,
      where at 8 the threshold solved only 9% and top-k 3%. C3b's results on the traces of `split == 0` (deviation 30) are known
      too. C3b's accuracy on `split == 1` is not, nor is anything on Dream.
    - *Question.* Does C3b, in the version deviation 32 chooses, answer more problems correctly than the raw
      threshold at the same speed? The threshold is the baseline because it needs no fitting and no decoder was clearly better in October.
    - *Quantity.* Accuracy of C3b minus accuracy of the threshold, averaged over 4 and 8 tokens per step. 2 is reported but
      left out: there the two gave nearly the same answers in October (standard error of the difference 0.1 points).
      A cell is a model and a task: LLaDA and Dream on GSM8K (1,319) and MBPP (500). HumanEval has 164 problems and no
      fitting data: it is reported whole, with MBPP's fits, and takes part in no test. The five MBPP train problems that repeat
      a test problem are in no fit (deviation 28).
    - *Settings.* C3b here means its speed-matched settings, four unless the next point adds one, aimed at 2, 4, 8 and 10 tokens per step from the train split.
      The threshold has the same four, so that 8 lies between two settings. Rows at a conformal budget never enter a line.
    - *Speed.* Each decoder's accuracy is read at exactly 4 and 8 tokens per step, on the straight line in log2(speed)
      between its two neighbouring settings on the same problems. If a target is outside, the line is extended by at
      most 10% of the target, and only from two settings whose speeds differ by at least 5%. Speeds are taken over
      the problems that every setting of the cell finished, at least 95% of them; accuracy counts all, a failure as wrong.
      Whether a target is reached is decided once per cell, on the full test set, and kept in every resample and on `split == 1`.
      All speeds are read before any answer is scored. If C3b or the threshold then misses 4 or 8 in a cell, it gets one more
      setting there, once. A missed target lies outside the line, so its knob is extrapolated, in the coordinates of
      `pick_knobs.py`: on the line through the decoder's setting nearest the target in this cell and the next one whose speed differs
      by at least 5%, log(speed) against the knob, extended to 10 tokens per step if the decoder is too slow for the target and to 2 if it is too fast; if it misses 4 and 8 on opposite sides, to 10. The new setting is decoded
      alone, on every problem of the cell, and joins the line as a fifth; the other settings stay and are not decoded again. It is the only
      setting fitted on test problems, `split == 1` included; it uses speeds and no answer, and the paper says where it was needed.
      No setting is added after an answer is scored.
    - *Missing parts.* A target that either of the two still misses is dropped for both, and the cell uses the other one; the paper
      says so. If a cell has neither, has too few finished problems or is missing, the main test is not made: the other
      cells are printed with intervals and without a claim. The weights never change.
    - *Main test, one.* The mean of the four cells, each with the same weight. Problems are resampled within a task, the
      same draw for both models and all decoders; accuracies, speeds and the interpolation are recomputed in each of 10,000
      resamples (fixed seed 20261231 in the script). Intervals are percentile intervals (`percentile_ci`), p-values two-sided (`boot_pvalue`).
      The paper says that C3b beats the threshold only if the 95% interval lies above 0 **and** the 90% interval of the same quantity
      on `split == 1` alone lies above 0. The first draft asked only for the same sign there, which protects against almost nothing: half of
      the full set is `split == 0`, on which C3b was designed. In abhiraj's simulation, an advantage of 1 point that exists on
      `split == 0` only would have been claimed in up to 24% of sweeps; with the interval it is about 5%, whatever happened on `split == 0`
      (127 of 2,200 simulated sweeps through the script itself, with such an advantage of 2 to 4 points).
      If the 95% interval lies above 0 and the 90% one does not, the paper gives both and says that the gain is not established on problems
      never used in the design. If the 95% interval lies below 0, the paper says that C3b is worse. If it holds 0, the
      paper says that no difference is detected and gives the interval. It does not say that the two are equal.
    - *Cells.* Tested only if the main claim, "beats" or "worse", is made, with Holm over the four at 0.05. A cell is claimed as a gain if its
      Holm p is at most 0.05 and its 90% interval on `split == 1` lies above 0, and as a loss on the Holm p alone. Otherwise cells are
      printed with intervals and carry no claim. The differences at 4 and at 8 stand beside each average, with both
      accuracies, and the paper says so if their signs differ: where both decoders mostly fail, as on MBPP at 8 in October, a difference means little.
    - *Other baselines.* Top-k, margin, entropy, KLASS, PC-Sampler, OSDT and C3a, at 2, 4 and 8: paired differences with 95%
      intervals, descriptive. A baseline that cannot reach a target (KLASS, perhaps OSDT) is taken at its end setting nearest the target
      (the same one for two targets if need be), and C3b and the threshold are read off their own lines at that setting's speed, in every resample. Nothing is decoded for
      it; this replaces the second half of deviation 32 (c). The table marks such a row.
      "C3b beats every baseline" is written only for a cell claimed as a gain, if every one of these differences at 4 and at 8 has its 95% interval
      above 0 and its 90% interval on `split == 1` above 0. All eight, the threshold included, must be in the cell. If a row is marked,
      the sentence names the speed.
    - *What it can detect.* From October's paired differences, the 95% interval alone finds a true gain with 80% power at about 2 to 4 points
      in a GSM8K cell, 2.5 to 4.5 in an MBPP cell (before Holm, which needs about 1.2 times more) and 1.2 to 2.6 for the mean of the four.
      The condition on `split == 1` raises these by about a quarter, to 1.5 to 3.2 for the mean. The lower ends take C3b to differ from the
      threshold as often as C3a did, the upper ends as often as a decoder with another ranking (entropy, margin). Dream is
      assumed to be like LLaDA. A smaller gain will most likely end without a claim.
    - *Slices.* Every number is given on the full test set and on `split == 1`, HumanEval's on the full set only.
    - *Deviation 31.* Its comparisons "at equal speed" take the settings aimed at the same target, and print both speeds.
    - *Once.* The analysis script is written and tested on made-up records before the sweep starts. The sweep is run once;
      a crashed or missing shard is run again with the same settings, a problem that fails inside a finished shard is not. A change to the
      script after the first answer is scored is listed here.

34. **Section 6: one more candidate for C3b, trained on a stricter label (2 Jan 2027, before the comparison below was run and before any
    development decode was scored).** Deviation 32 stays as it is; this adds a candidate to it or adds nothing.
    - *Why.* Sakurai et al. (arXiv:2610.31576, Oct 2026) train commit policies for LLaDA-8B-Instruct at our settings (256 tokens, blocks of 32)
      and compare two labels. Plain: the token equals the final one. Strict: the token and every token committed before it on the
      path are right, so that the whole jump stays on the path ("trajectory contraction"). At 32 forward passes (8 tokens per step) on GSM8K the strict label gives
      72.1 to 72.5% against 66.0 to 68.9%, at 64 passes no difference; on MBPP 53.6 to 54.1% against 49.4 to 50.4% at 64 passes (their Table 13, interpolated).
      C3b is trained on the plain kind. Their policy is a small transformer that sees all positions, so the gain may not carry over to C3b's logistic ranker.
    - *Known when this was written.* That paper's accuracies of other decoders on the full GSM8K and MBPP test sets, its Fast-dLLM threshold included. No accuracy of
      C3b on a development or test problem. Step 1 of deviation 32 used the same documents and chose the features by the plain label's log loss, which
      favours C3b as it is (added 2 Jan 2027, like the two additions below, after abhiraj's review and before any result was seen; the rule did not change).
    - *The label here.* On the train traces we have: 1 if the token is right and so is, at this state, every token of the block that the trace commits
      before it or in the same step (`safe_label` in `scripts/c3b_safe_label.py`). The path is the reference answer, not the model's own output as in the paper, so
      a state whose first commit is wrong has no positive.
    - *Comparison, without decoding.* On the model half of each train split, cross-fitted, with the features step 1 of deviation 32 chose: C3b as it is, and two candidates with the
      strict label, one that commits every position with pi_hat above a cutoff and one with C3b's budget. Measure: the share of steps that
      commit at least one wrong token when the rules commit equally many tokens per step, 4 on the states of the k = 4 decoder and 8 on those of k = 8.
      The raw threshold, top-k and the plain label with a cutoff are printed beside.
    - *Rule.* Read on LLaDA, GSM8K; the other three cells are reported. First the measure has to show what October's decoding showed at 4 tokens per step,
      that the threshold is ahead of top-k (95% document-bootstrap interval above 0); if not, it says nothing about decoding and nothing is added. Then the candidate with the larger
      gain over C3b, averaged over both speeds, is added if its 97.5% interval (two candidates) lies above 0. Otherwise nothing is added, and the paper reports the comparison.
    - *What a pass means* (added). The strict label is trained on nearly what the measure counts, a step without a wrong commit, so part of a gain is
      built in. A pass lets the candidate into the development run and is no evidence that it decodes better; the paper says so if it reports the comparison.
    - *If one is added.* Its cutoff or budget is set to 4 and 8 tokens per step on the first 50 development problems, by speed alone, and it is decoded on the 500 with the
      rules of deviation 32 (speeds read first, a setting more than 5% off decoded again). It replaces the variant that deviation 32 chooses only if its accuracy, averaged over the two speeds and
      moved to the exact targets with deviation 32's slope, is at least 1.0 point higher. It has no neighbour cost. MBPP and Dream take the same choice with their own fits. Its
      conformal levels are then calibrated on the calibration half and checked as in deviation 28 before the sweep.
    - *Cost of looking more often.* One more candidate makes it likelier that the chosen variant looks good on the 500 by luck: with the standard error of
      about 2 points of deviation 32, a candidate that is in truth equal is at least 1.0 point ahead about 3 times in 10 (added). Nothing is claimed from
      them; the main test of deviation 33 is unchanged and is still run once, with the version chosen.
    - *Reporting.* All candidates and both outcomes are reported, and the label is credited to Sakurai et al.

35. **Section 6: a cutoff is decoded with both labels, and how one is chosen (2 Jan 2027, after the comparison of deviation 34 and before any
    development answer was scored).** The rule of deviation 34 was applied as written and adds `safe_each`. This adds a second candidate.
    - *What the comparison gave* (`artifacts/c3/g3_safe_label_*.json`; share of steps with a wrong commit, mean of 4 and 8 tokens per step, in %). The rule reads
      the first column: C3b minus `safe_each` is +9.9 points [9.3, 10.5] (97.5%), and the known order of top-k and the threshold comes out.

      | | LLaDA GSM8K | LLaDA MBPP | Dream GSM8K | Dream MBPP |
      |---|---|---|---|---|
      | raw threshold | 37.8 | 49.9 | 48.2 | 55.1 |
      | plain label, cutoff (`plain_each`) | 39.5 | 51.1 | 47.3 | 52.6 |
      | strict label, cutoff (`safe_each`) | 39.4 | 50.9 | 48.2 | 53.5 |
      | C3b: plain label, budget | 49.3 | 60.2 | 57.5 | 61.6 |
      | strict label, budget | 50.1 | 60.7 | 59.9 | 62.8 |
      | top-k | 52.1 | 62.0 | 60.5 | 63.2 |

    - *What it means.* The gain comes from the cutoff, not from the label: with the plain label the same cutoff does as well. The raw threshold is still
      1.6 points better than `safe_each` on LLaDA, GSM8K [1.3, 1.9]. So neither the strict label nor calibration is credited with this gain.
    - *What it does not show.* That a cutoff decodes better. An audit made after the rule was fixed found that the rule is passed also when no decoder is better: in
      20 of 20 simulated cases `safe_each` was added. At an equal number of tokens, a rule that
      commits many in few steps has fewer steps with an error, whatever happens to the answer. The check with top-k and the threshold leans the same way. The intervals
      resample documents and keep the fitted probabilities fixed.
    - *Correction to 34.* "A state whose first commit is wrong has no positive" should read: a state with any wrong token in its first step has no positive.
    - *Change.* `plain_each` is decoded too and can be chosen: without it, a gain of the cutoff would be reported as a gain of the label. In the decoder the two are
      `c3b_cut` (C3b's own calibrator) and `c3b_cut_strict` (`scripts/fit_c3b_strict.py`: the same documents, features and weights, the strict label; nothing is
      written unless the same code with the plain label gives C3b's calibrator again). Both commit every position with pi_hat at or above tau, at least one.
    - *Settings.* As in 34: tau is set to 4 and 8 tokens per step on the first 50 development problems (`prereg/g3_dev_speed_cut.json`), by speed alone. Each setting is then
      decoded on the 500, and decoded again with a new tau if it is more than 5% off. Nothing is scored before all eight variants have both speeds (`c3b_dev.py choose` refuses).
    - *Choice* (`pick_version` in `scripts/c3b_dev.py`). First deviation 32's rule among the three budget variants. A cutoff replaces that variant if its accuracy, averaged
      over the two speeds and moved to the exact targets with the slope of the three, is at least 1.0 point higher. If this holds for both cutoffs, the plain label is taken, unless the
      strict one is at least 1.0 point better still. This replaces the last rule of 34, which knew one candidate. The raw threshold and top-k stay beside and cannot be chosen.
    - *Cost of looking.* If all versions are in truth equal, a cutoff is chosen by luck in 1 to 5 of 10 cases (standard error about 2 points; the more the three budget variants agree
      and the two cutoffs differ, the more often). That a cutoff was chosen is therefore no evidence that it helps. The main test of deviation 33 is unchanged and run once with the chosen version.
      (Corrected after abhiraj's review, before any development answer was scored: "3 to 5" had left out that a cutoff has to beat about the best of three.)
    - *Check against the raw threshold* (added at the same time). The co-PI ruling of 31 Dec asks that C3b beat the raw threshold on development problems before the sweep. `choose` prints the chosen
      version minus the raw threshold at 4, at 8 and averaged, at the exact speeds with 95% intervals. All three are reported whatever they say, and the co-PI decides with them in hand whether the
      sweep starts. They come from the problems that chose the version, so they lean in its favour. They are also coarse: at a standard error of 2 points, a true gain of 2 points gives an
      interval above 0 in about 1 of 6 cases. If the sweep does not start, the paper reports these numbers as development results and claims no gain. Nothing in the choice or in the main test changes.
    - *Rule for starting the sweep* (co-PI ruling of 2 Jan 2027, 05:05 UTC, before any development answer was scored). It reads the chosen version minus the raw threshold, averaged
      over 4 and 8 tokens per step at the exact speeds. `choose` applies it and prints the result (`sweep_rule`).
      1. *Sweep*: the difference is at least +1.0 point, and neither speed alone has its 95% interval wholly below 0.
      2. *Diagnose*: no sweep yet; the cause is looked for on train problems, for at most three days. This holds when the difference is below +1.0 point and its interval is not wholly
         below 0, and also when it is at least +1.0 point but one speed's interval lies wholly below 0.
      3. *Stop*: the interval of the averaged difference lies wholly below 0. There is no sweep with this C3b.

      This loosens the ruling of 31 Dec, which asked for a significant gain. The reason is the size of the run: an interval above 0 would be missed in 5 to 7 of 10 cases in which C3b really
      gains 2 points. The price is that the sweep often starts without a true gain. Share of cases in which each rule starts it, simulated with `pick_version` on the five versions
      (standard error 1.5 or 2 points; half or three quarters of its variance shared, because every version is compared with the same threshold run; none of our data; done twice, independently):

      | true gain | +1.0 point (the rule) | above 0 | 95% interval above 0 |
      |---|---|---|---|
      | -2 points | 5 to 20% | 17 to 38% | below 1% |
      | 0 | 39 to 60% | 66 to 80% | 5 to 9% |
      | +2 points | 84 to 94% | 94 to 99% | 30 to 52% |

      Without a true gain the difference shown is still +0.6 to +1.5 points on average, because the same problems choose the version. The second half of condition 1 almost never decides. So the rule
      says how GPU time is spent. That the sweep started is no evidence that C3b helps, and the paper does not use it as such; its claim rests on the main test of deviation 33 alone.
    - *Top-k and the whole answer* (same date). The ruling of 31 Dec also named top-k, and ECE and Brier score of the whole answer. Both are reported from the development runs beside the decision: the
      chosen version minus top-k at the exact speeds (`chosen_minus_topk`), and deviation 31's measures for the chosen version, the threshold and top-k.
      The ruling of 2 Jan names neither as a condition, and the co-PI confirmed at 05:52 UTC, still before any scoring, that neither is one.
    - *If a cutoff is chosen.* Its committed sets are nested in tau, so its conformal levels are calibrated in tau, on the calibration half, and checked as in deviation 28 before the
      sweep. It is then the threshold policy of Fast-dLLM on a calibrated probability that also sees margin, entropy, place and change, and the paper says so. MBPP and Dream take the same
      choice with their own fits.
    - *Known when this was written.* The numbers above, and the speeds of the budget variants and the threshold on the 50 problems. No accuracy of any of them.

36. **Section 6: KLASS gets three faster settings in the knob grid (2 Jan 2027, before any knob run was finished).** Deviation 33 names KLASS as a baseline that cannot reach 8 tokens
    per step and takes it at its nearest setting. That was October's implementation, whose history started anew in every block and cost two warm-up steps. Since `2d2e871` the history covers the
    whole answer, as in the reference, and a block costs one warm-up step. The rule can now finish a block in two steps, 16 tokens per step, and only our grid stopped early.
    - *Change.* `prereg/g3_knobs.json` goes on along KLASS's path: (tau, eps_kl) = (0.1, 1), (0.05, 3) and (0.02, 10), history 2 and fallback 1 as before. At the last one nearly
      every position counts as stable, so the setting for 8 lies between two of them. It is then matched on speed like the other baselines. The speed can jump between two neighbours (on
      that problem from 4.65 to 11.1), so the setting chosen for 8 may still miss it. Then deviation 33's nearest setting is used and the row is marked, and the paper does not say that KLASS cannot reach 8.
    - *What the paper says.* The authors' scripts (github.com/shkim0116/KLASS) use tau 0.6 to 0.9 and eps_kl 0.001 to 0.015: 0.6, 0.7 and 0.9 for LLaDA on GSM8K, MBPP and HumanEval, in blocks
      of 64, and 0.9, 0.9 and 0.8 for Dream. October's settings for 4 tokens per step (tau 0.29 and 0.23, eps_kl 0.17 and 0.25) were already outside that range, and the one for 8 is further out.
      The settings table shows all of them, and the text does not present the comparisons at 4 and 8 as KLASS as its authors use it. It also names the block length. (Range corrected after
      abhiraj's review, which found it: the first version had "about 0.6".)
    - *Known when this was written.* Speeds of 45 settings on one Dream GSM8K problem (Ada job 160175, stopped for this change; KLASS's fastest was at 4.65), and October's speeds. No accuracy.

37. **Section 6: a knob run can be extended, and the slowest setting may stand for 2 tokens per step (2 Jan 2027, before any knob run was finished).** Dream fills what is left of the 256 tokens
    after a short answer with end-of-text, a whole block per step at any cutoff. On the first four GSM8K problems its answers end at tokens 239, 90, 151 and 175, and the slowest threshold
    setting, tau 0.99, runs at 2.5 tokens per step. `pick_knobs.py` would have refused such a cell after 10 hours.
    - *Extension.* If a decoder's settings do not enclose a target on the 50 problems (2, 4 and 8; for the threshold and C3b also 10), it gets further settings along its path in a later run on the same
      problems (`submit_g3.sh knobs <grid>`, `pick_knobs.py --extend`). They are set from speeds alone and committed before that run. The script refuses a later run with another model, other
      problems or other inputs. Its code may be newer, so the grid names both commits, and its times per pass are left out, because its node may differ. So "the grid is extended by a PR" no longer means
      decoding a cell again.
    - *Still above 2.* If a decoder's slowest setting comes from such a later run, so that slower ones were tried, and is still more than 10% above 2, it takes that slot and is marked, as deviation 33 has it
      for OSDT. Without a later run the script refuses. 2 is descriptive and in no test. A decoder that misses 4 or 8 is not served in this way: deviation 33 says what happens to the cell.
    - *No rule for a missed 4.* If a decoder's slowest setting ran above 3.6 tokens per step, it would be picked for 2 and for 4, and the script would refuse the whole cell (only OSDT may hold one setting for
      two targets). MBPP's short answers made this possible on Dream. A pilot on ten of its train problems (`prereg/g3_dream_floor_pilot.json`, Ada job 160211, `artifacts/t12/g3-dream-floor-mbpp`; speeds
      only) says that it does not happen: the slowest settings of the grid run at 1.90 (threshold), 1.71 (entropy), 1.78 (C3b's budget), 1.73 and 1.50 (its two cutoffs), and at most at 3.2 on a single problem.
      KLASS, OSDT, C3a and the two neighbour costs were not in it. On Dream's GSM8K their slowest settings are slower than the threshold's (1.1 to 2.1 against 2.5, ten problems). Should the
      script refuse a cell for this reason after all, the rule is written then, from speeds and before any answer of the sweep exists.
    - *What the paper says.* Tokens per step count this padding. The paper gives, for every setting, the share of its forward passes that is spent after the end of the answer: passes in which every committed
      position lies after the first end-of-text token, over all passes; a problem that never stops counts as 0. Top-k, margin and PC-Sampler commit a fixed number everywhere, so a part of any
      lead that a decoder with a cutoff or a budget has over them on Dream comes from the padding, and the paper says so. The same can happen in the main comparison, so the text names the shares of C3b
      and of the threshold at 4 and at 8. They are read at exactly these speeds, off the same lines as the accuracies, because a setting may miss its target by 10% and the share rises with the speed. If the 95%
      interval of their difference, from the same resamples, excludes 0, the paper says that a part of the difference in accuracy can come from there. (Reading and criterion added after abhiraj's review.)
    - *Known when this was written.* Speeds on the first Dream GSM8K problems (Ada job 160191), on the ten MBPP problems of the pilot and on LLaDA's development problems. No accuracy.
    - *First use (2 Jan 2027).* Dream on GSM8K. On the 16 problems that job 160191 had finished, the slowest threshold setting runs at 2.45 tokens per step and the slowest entropy setting at 2.16.
      When the other 34 problems are drawn from these 16, the threshold stays above 2.2 in 3,999 of 4,000 draws and entropy in 1,224. Both get two slower settings, `prereg/g3_knobs_slow.json`: tau 0.999 and 0.9999,
      gamma 0.001 and 0.0002. They are decoded once job 160191 is done, on the same 50 problems. The other decoders of the sweep are at 2.0 or below; C3b is looked at when its version is chosen. No accuracy was read.
    - *Second use (2 Jan 2027).* The same cell, for C3b. The first use did what it was for: on all 50 problems the slowest threshold setting now runs at 1.74 and the slowest entropy setting at 1.67 (job 160390,
      `artifacts/t12/g3knobs-dream-7b-instruct-gsm8k-train-slow`). The chosen version, C3b without a neighbour cost, runs at 2.23 at its slowest (beta 0.05), just outside the 10%. It gets beta 0.02 and 0.005
      (`prereg/g3_knobs_slow_c3b.json`). From beta 0.05 to 0.15 its speed grows with about the fifth root of beta, so 2 should lie near beta 0.03. No accuracy of Dream was read; the version was chosen on LLaDA.

38. **Section 6: KLASS and Fast-dLLM's threshold also at their authors' settings (2 Jan 2027, before any knob run was finished).** The sweep compares decoders at equal speed, so we set
    each baseline's knobs to reach 4 and 8 tokens per step. For KLASS they are then far from those its authors use (deviation 36). A reader will also want to see the baselines as published.
    - *Change.* For every model and test task, HumanEval included, the sweep decodes two more settings. `prereg/g3_published.json` holds them, with the repository, commit and file each was read from:
      KLASS with (tau, eps_kl) = (0.6, 0.015), (0.7, 0.01) and (0.9, 0.01) for LLaDA on GSM8K, MBPP and HumanEval, and (0.9, 0.001), (0.9, 0.001) and (0.8, 0.001) for Dream; the threshold at
      0.9 everywhere. `scripts/add_published.py` adds them to the grid as the last step before the sweep. It makes one grid per test task, because MBPP and HumanEval share their fitted
      knobs but not KLASS's settings. The sweep is not submitted without them.
    - *What they are for.* To describe, not to test. Each row gives its speed, its accuracy, and the accuracy of C3b and of the threshold at that speed, each read off its own line; `---` if the
      line does not reach the speed. The rows enter no line, no speed slot and no verdict, and a problem that fails only in them still counts for the speeds of the main test. All twelve are shown
      whatever they say, and the paper claims neither a gain nor a loss from them.
    - *Where they differ from the published results.* They are the authors' knobs in our decoder: blocks of 32 tokens, no cache, our prompts and our scoring. KLASS's scripts use blocks of 64 on LLaDA and
      none on Dream, where more tokens can be committed in one pass. Its Dream scripts also set temperature 0.2 and top-p 0.95. Its rule still commits the most probable token, as we do, and takes the
      confidence before the temperature; the sample only decides which position is committed in a pass without a stable token, where we take the most confident one. Fast-dLLM's scripts
      have blocks of 32 on LLaDA, and on Dream only with its cache: without it, the Dream code looks at the whole answer and commits at most 32 tokens per pass plus what earlier passes left
      over. They cover GSM8K and HumanEval; MBPP takes the same 0.9. The caption says all this. (Dream's two differences added after abhiraj's review, before any sweep grid was written.)
    - *Conformal budgets.* Their table gets the share of passes after the end of the answer too, as deviation 37 promises for every setting.
    - *Known when this was written.* From Ada job 160191, the speeds of two of the twelve on seven or eight Dream GSM8K train problems: KLASS 1.9 and the threshold 3.2 tokens per step. C3b's line may
      not reach down to KLASS's there. From October's check of the decoder: the threshold at 0.9 on LLaDA was right on 169 of 200 GSM8K problems of split 0, with another prompt (Fast-dLLM's
      few-shot one). No accuracy of KLASS at any of these settings.

39. **Section 6: the sweep starts with C3b unchanged, although the development result did not reach the rule's +1.0 point (2 Jan 2027, after the development result and before any problem of the
    test sets was decoded for G3).** Deviation 35's rule said `diagnose`. It fixed no outcome for the end of the diagnosis. The co-PI then decided, with the numbers below in hand, to run the sweep once
    (8:31 UTC, and again at 10:13 UTC for the reason given below alone, expecting that the main test may show no gain).
    - *The development result* (LLaDA, 500 GSM8K train problems, `artifacts/t12/g3-dev-choice/`, scored twice independently). Chosen: C3b with the budget and no neighbour cost. Minus the raw threshold, in points
      at the exact speeds: -0.1 [-2.8, 2.4] averaged, +2.5 [-0.5, 5.5] at 4 tokens per step, -2.8 [-7.2, 1.6] at 8. Minus top-k: +13.2 [10.1, 16.3]. C3b is not shown to be better than the threshold.
    - *What the diagnosis found.* No error in the code was found. On the same records, after many looks: at 8 tokens per step C3b commits 9.6% of its tokens at a raw confidence below 0.5, the plain cutoff 7.7%, the strict
      cutoff 1.9% and the threshold 0.8%; at 4 all are below 1%. At beta 2.55 the budget also always pays for two tokens, and it committed at least three in all but 2 of the 15,206 passes of an answer with three or
      more open positions, so it cannot slow down where the model is unsure. Both are descriptions. Neither is tested as the cause.
    - *What is not done.* C3b is not changed: a floor on the raw confidence was considered and refused, because near 8 tokens per step it would turn C3b into the raw threshold. A second comparison on 1,000 unused train
      problems was proposed (PR #158) and refused: the co-PI takes the split between 4 and 8 for structural, expected the comparison to reach the rule's +1.0 point in only 11 to 18% of cases, and preferred to
      spend its 9.5 hours on the sweep. Nothing was decoded for either.
    - *Why the sweep runs all the same.* Section 6 needs it whatever C3b does: Dream and MBPP have no development run, and the tables of all decoders at equal speed, the conformal budgets (deviation 28), ECE,
      Brier score and AUROC of the whole answer (31), the corrected KLASS and OSDT (32, 36), the share of passes after the end of an answer (37), the published settings (38) and the transfer to HumanEval all come from it.
    - *What is not a reason.* That C3b would do better in the other cells: no decoding run has compared it with the threshold there, and the traces do not say so. Its most confident position of a step is right more
      often than the model's own on MBPP (0.85 points, deviation 30). But in deviation 35's comparison, which counts the steps with a wrong commit at equal speed on train traces, C3b with the budget has more of
      them than the threshold in all four cells: by 11.5 points on LLaDA GSM8K, 10.3 on LLaDA MBPP, 9.4 on Dream GSM8K and 6.5 on Dream MBPP (`threshold_minus` in
      `artifacts/c3/g3_safe_label_*.json`). The gains over the threshold on Dream there, 0.8 and 2.5 points, belong to the plain cutoff, which was not chosen. That measure does not say which rule decodes better (35).
    - *What does not change.* The main test of deviation 33: one test, run once, with the chosen version, whatever it gives. No setting, feature or version is chosen from test problems.
    - *What the paper says.* The development result stands beside the main test, with its intervals, also if the main test comes out in C3b's favour. The paper says that the sweep was started although the rule
      for it was not met. If the main test shows no gain, the paper says so in the abstract as well.
    - *Descriptions to come.* Before the sweep is scored, a script for the descriptions of the diagnosis (tokens per pass, commits below a raw confidence of 0.5, neighbours in one pass, accuracy when the least
      confident answers are left out) is committed and run on the 500. The same script then runs once on the sweep, for both models: on
      `split == 1` of GSM8K and MBPP, and on all of HumanEval, which has no split. It covers C3b, the threshold and top-k, each at its settings
      closest to 4 and to 8 tokens per step, found from the speeds alone. The descriptions are in no test and choose nothing.
    - *How the sweep is started.* The six pairs of model and test task may start on different days, each when its grid is committed. The decoder is the same for all: between the commits they run from, `c3/`, `scripts/run_t12.py`
      and `slurm/t12.sbatch` do not differ. Once one has started, all six are finished, whatever anyone thinks of C3b by then. No answer is scored before all six are complete (`g3_score.py` refuses).
    - *Known when this was written.* The development results, and speeds of Dream and LLaDA on train problems. No answer of Dream with G3's decoders was scored, and the sweep has not been submitted.
