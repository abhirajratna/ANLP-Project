# Gate G2 Checkpoint Packet — C1 2x2 Confound-Breaker + 2-Stage Bootstrap + C2 Full-KL Proxy

- **Prepared by:** `abhiraj`
- **Timestamp (UTC):** `2026-12-31T10:16:45Z`
- **Automated Gate Verdict:** **READY FOR ANTIGRAVITY SIGN-OFF**

## 1. Automated Verification Checks

| Check | Status | Detail |
|---|---|---|
| `git_branch` | **PASS** | on feature branch 'abhiraj/g2-integration' |
| `holdout_split_integrity` | **PASS** | all split manifests intact |
| `pytest_suite` | **PASS** |   Consider using tensor.detach() first. (Triggered internally at /pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:836.)     assert float(a) == float(b)  -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html 724 passed, 7 skipped, 2 warnings in 69.33s (0:01:09) |
| `c1_2x2_confound_breaker` | **PASS** | found 4 factorial artifact(s) |
| `c2_sequential_parallel_kl_proxy` | **PASS** | found 10 KL-proxy artifact(s) |

## 2. Live Paper & C3 Code Audit Snapshot

- **C3b per-position policy present:** `False`
- **Block-local state features present:** `False`
- **Dynamic threshold (OSDT) baseline present:** `False`
- **C1/Intro main-body figures:** `1`
- **Remaining `'code archive'` table punts:** `2`

## 3. Antigravity Review Prompt (Paste to Antigravity)

```text
Antigravity: Gate G2 (C1 2x2 Confound-Breaker + 2-Stage Bootstrap + C2 Full-KL Proxy) packet is ready from abhiraj.
Please run `python3 tools/gate_check.py check G2 --run-pytest`, inspect our branch diff and artifacts,
verify holdout integrity and statistical validity, and either APPROVE advancing to the next gate or list exact fixes.
```

## 4. Key Empirical & Scientific Summary

**What to inspect:** branch `abhiraj/g2-integration` at 5067c59 plus this packet. Apart from the packet its files are those of #90 at cb94901, which contains `main` with #86, #87, #88, #92 and #93. Since the first packet (3d92e2d) only comments, two sentences, one overwrite guard and #93 (KL by distance between commits) were added; no C1 number changed.

Sign: Delta = confidence minus accuracy, positive = overconfident. E1 = Delta(32) - Delta(1). All 2x2, mask-rate and curse results are exploratory and carry no claims.

**C1, model x text 2x2 (LLaDA-8B, k = 4 decoder states)**
- E1 is positive in all four cells, 0.006 to 0.040.
- The whole winner's curse of the Instruct model is -0.052 [-0.059, -0.046] on FineWeb-Edu, and 0.007 [-0.011, 0.026] on GSM8K with the few-shot prompt. The curse is therefore not a property of instruct models.
- New since the last review: a mask-rate edge at 0.9 (deviation 27, rule committed before the rerun). The text effect in Instruct is withdrawn: -0.025 [-0.037, -0.014] with three bands, -0.010 [-0.021, 0.002] with four. The text effect in Base stands. The interaction stands on average (-0.029 [-0.042, -0.015] with four bands) but is +0.041 [0.011, 0.071] above 0.9.

**C1, when in decoding (deviation 22; had been left out of the paper)**
- Instruct arms, chat prompts, GSM8K and MBPP: E1 is 0.180 to 0.383 while over 90% of the answer is masked, and -0.051 to 0.036 below. Those first steps contribute 90% to 156% of E1 (fit halves: 88% to 126%).
- Base and 110M models: 0.002 to 0.021 at every mask rate on the main documents.
- LLaDA-8B-Instruct on FineWeb-Edu does not follow the instruct pattern: 0.030 to 0.074 in every band measured.

**Two-stage bootstrap**
- One-step draws against full refits on real fp16 traces, 4 cells x 2 kinds of state: largest rms error 1.4% of an interval's width, spread ratio 0.996 to 1.020.

**C2, full-vocabulary KL proxy D_par (ojas, #92)**
- 110M, k = 8: 0.069 nats over mask rates 0.1 to 0.9. LLaDA-8B-Base: 0.063 [0.056, 0.071], where top-1 disagreement is 0.002.
- On the probe, D_par tracks the exact dependency error better than disagreement for `ft110m-v3-visible` only (gain in Spearman 0.41 [0.25, 0.59]; for `ft110m-v3` 0.15 [-0.21, 0.34]).
- abhiraj recomputed the 8B means, their intervals and both gains from the per-state files with separate code; they match.

**Checks:** 724 passed, 7 skipped, with the versions pinned in `pyproject.toml`. An internal audit (Claude, not Gemini) of the new C1 results found no error in the numbers; its wording points are fixed.

**Open points for Antigravity**
1. Is it right to keep the interaction in the appendix, given that it changes sign above 0.9?
2. The 0.9 edge was first chosen from the instruct arms' report halves. The paper discloses this and gives the fit-half values. Is that enough?
3. D_par in fp16 has no directly measured numerical floor. Indirectly, 10% of the 8B run's per-rank KLs below rate 1 are under 7e-7 nats, so rounding noise looks negligible.
4. #92's paper text is not written yet: the abstract still describes the older top-token proxy.
5. The two remaining "code archive" mentions are in the C3 sections, not in G2's scope.
