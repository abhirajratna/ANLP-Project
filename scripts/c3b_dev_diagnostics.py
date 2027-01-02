#!/usr/bin/env python3
"""Descriptions of how the decoders commit, for the C3b diagnosis (deviation 39).  No test, and nothing is chosen with them.

    python scripts/c3b_dev_diagnostics.py RUN [RUN2 ...] --verdicts verdicts.jsonl --half all \\
        --pair 'c3b[adj=0.0,beta=2.55]' 'threshold[tau=0.509]' --config 'topk_conf[k=8]' --out x.json

``--verdicts`` is ``score_t12.py --per-record``.  The settings described are those of every ``--pair`` and ``--config``, on
the problems that all of them finished.  On a test set: ``--half report --manifest SPLIT.json``.

Everything is about the answer: tokens up to and including the first stop token, and passes that commit at least one of them.
What was open in a pass follows from ``commit_step``: the positions of the block committed in this pass or later.

``passes``      tokens per pass where three or more positions were open (D1); ``one_or_two``: share of these passes.
``anchors``     share of tokens with no neighbour (distance 1) committed in an earlier pass; the first token has the prompt (D2).
``low``         tokens committed at a raw confidence below 0.5 in a pass of two or more: their share, accuracy of answers
                with and without one, and the AUROC of their number for a wrong answer (D3).
``neighbours``  share of neighbouring pairs of a block committed in one pass, how many of these are the same token twice, and
                the raw confidence of a token by where its nearest commit was (D4).  A record does not say which position a
                neighbour cost put off, only when each was committed.
``selective``   accuracy on the 80% and 90% most confident answers, and AURC: the error among the k most confident, averaged
                over k (lower is better), by the geometric mean of the raw or the decoder's own confidence (D5).
``pairs``       A minus B for the shares and for D5, and where the two answers first differ, by who is right (D2).

Intervals: 95%, problems resampled.  They hold for one number looked at alone; there are many here.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from c3.data.tasks import load_split  # noqa: E402
from c3.provenance import collect as provenance, sha256_file  # noqa: E402
from c3.seqcal import auroc, estimate, n_tokens, sequence_confidence  # noqa: E402
from c3.stats import doc_boot_counts  # noqa: E402
from score_t12 import read_records  # noqa: E402
from seq_calibration import HALF, join  # noqa: E402

LOW = 0.5
OPEN = 3
COVERAGE = (0.8, 0.9)
WHERE = ("same_pass", "earlier_pass", "none_yet")
OUTCOMES = ("both_right", "only_a", "only_b", "both_wrong")


def commits(rec: dict, block: int) -> dict:
    """One row per token of the answer, and one per pass that committed a part of it."""
    n, step = n_tokens(rec), np.asarray(rec["commit_step"])
    blk = np.arange(step.size) // block
    if any(np.unique(blk[step == s]).size > 1 for s in np.unique(step)):
        raise SystemExit(f"{rec['config']} doc {rec['doc_id']}: a pass commits in two blocks of {block}")
    size = np.array([(step == s).sum() for s in step[:n]])
    still = np.array([((blk == b) & (step >= s)).sum() for s, b in zip(step[:n], blk[:n])])
    _, first = np.unique(step[:n], return_index=True)
    left = np.r_[-1, step[:n - 1]]                              # the prompt stands before the first token
    right = np.r_[step[1:], np.iinfo(step.dtype).max][:n]
    at = step[:n]
    return {"p": 1 / (1 + np.exp(-np.asarray(rec["commit_ell"][:n], np.float64))), "size": size,
            "earlier": (left < at) | (right < at), "same": (left == at) | (right == at),
            "pass_size": size[first], "pass_open": still[first],
            "pair_same": (at[1:] == at[:-1]), "pair_block": blk[1:n] == blk[:n - 1],
            "pair_equal": np.diff(np.asarray(rec["generated_ids"][:n])) == 0, "ids": list(rec["generated_ids"][:n])}


def ratio(num, den, counts) -> tuple[float, np.ndarray]:
    """(sum / sum, its draws), problems resampled; NaN where nothing is counted."""
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.divide(num.sum(), den.sum())), (counts @ num) / (counts @ den)


def selective(conf, right, counts, chunk: int = 1000) -> dict:
    """``{metric: (value, draws)}``: accuracy at each coverage, and AURC.  ``counts`` are resample weights."""
    order = np.argsort(-np.asarray(conf, np.float64), kind="stable")
    wrong = 1 - np.asarray(right, np.float64)[order]
    out = {k: [] for k in (*(f"accuracy_at_{c:g}" for c in COVERAGE), "aurc")}
    for C in [np.ones((1, order.size)), *(counts[i:i + chunk] for i in range(0, len(counts), chunk))]:
        w = np.asarray(C, np.float64)[:, order]
        kept, n = np.cumsum(w, axis=1), w.sum(axis=1)
        risk = np.cumsum(w * wrong, axis=1) / np.maximum(kept, 1)
        for c in COVERAGE:
            last = (kept >= c * n[:, None] - 1e-9).argmax(axis=1)
            out[f"accuracy_at_{c:g}"].append(1 - risk[np.arange(len(w)), last])
        out["aurc"].append((w * risk).sum(axis=1) / n)
    return {k: (float(v[0][0]), np.concatenate(v[1:])) for k, v in out.items()}


def quantiles(x) -> list | None:
    return [round(float(q), 4) for q in np.quantile(x, [.1, .5, .9])] if len(x) else None


def describe(rows: dict, docs: list, block: int, counts) -> tuple[dict, dict, list]:
    """(the record of one setting, {name: (value, draws)} that pairs are formed of, its commits per problem)."""
    T = [commits(rows[d][0], block) for d in docs]
    y = np.array([rows[d][1] for d in docs], np.float64)
    tokens = [t["p"].size for t in T]
    wide = [t["pass_size"][t["pass_open"] >= OPEN] for t in T]
    low = np.array([((t["p"] < LOW) & (t["size"] > 1)).sum() for t in T], np.float64)
    pairs = [t["pair_same"] & t["pair_block"] for t in T]
    d = {"one_or_two": ratio([(w < OPEN).sum() for w in wide], [w.size for w in wide], counts),
         "unanchored": ratio([(~t["earlier"]).sum() for t in T], tokens, counts),
         "below_half": ratio([(t["p"] < LOW).sum() for t in T], tokens, counts),
         "low": ratio(low, tokens, counts),
         "pairs_in_one_pass": ratio([p.sum() for p in pairs], [t["pair_block"].sum() for t in T], counts)}
    for s in ("raw", "own"):
        conf = [sequence_confidence(rows[x][0], s) for x in docs]
        d.update({f"{s}_{k}": v for k, v in selective(conf, y, counts).items()})
    e = {k: estimate(*v) for k, v in d.items()}
    all_p, same, earlier = (np.concatenate([t[k] for t in T]) for k in ("p", "same", "earlier"))
    place = dict(zip(WHERE, (same, earlier & ~same, ~earlier & ~same)))
    both = sum(int(p.sum()) for p in pairs)
    has = low > 0
    rec = {"n_problems": len(docs), "accuracy": float(y.mean()), "n_tokens": int(sum(tokens)),
           "passes": {"n": int(sum(w.size for w in wide)), "one_or_two": e["one_or_two"],
                      "size": {str(k): v for k, v in sorted(Counter(np.concatenate(wide).tolist()).items())}},
           "anchors": {"unanchored": e["unanchored"]},
           "low": {"share": e["low"], "share_with_forced": e["below_half"], "per_answer": float(low.mean()),
                   "n_answers_with": int(has.sum()), "accuracy_with": estimate(*ratio(y * has, has, counts)) if has.any() else None,
                   "accuracy_without": estimate(*ratio(y * ~has, ~has, counts)) if not has.all() else None,
                   "auroc_for_wrong": estimate(auroc(low, 1 - y)[0], auroc(low, 1 - y, counts))},
           "neighbours": {"pairs_in_one_pass": e["pairs_in_one_pass"],
                          "same_token_among_them": (sum(int((p & t["pair_equal"]).sum()) for p, t in zip(pairs, T)) / both
                                                    if both else None),
                          "raw_confidence_10_50_90": {k: {"n": int(m.sum()), "quantiles": quantiles(all_p[m])}
                                                      for k, m in place.items()}},
           "selective": {s: {k[4:]: e[k] for k in e if k.startswith(s)} for s in ("raw", "own")}}
    return rec, d, T


def first_difference(A: list, B: list, ya, yb, block: int) -> dict:
    """Where the two answers part, for the problems of each outcome: the token index, and both tokens there."""
    rows = {k: [] for k in OUTCOMES}
    for a, b, p, q in zip(A, B, ya, yb):
        i = next((i for i, (x, z) in enumerate(zip(a["ids"], b["ids"])) if x != z), None)
        if i is None and len(a["ids"]) != len(b["ids"]):
            raise SystemExit("one answer is the start of the other, which a stop token cannot give")
        rows[OUTCOMES[(not p) * 2 + (not q)]].append((i, a, b))
    out = {}
    for k, r in rows.items():
        r, n = [x for x in r if x[0] is not None], len(r)
        out[k] = {"n": n, "n_same_answer": n - len(r), "token_10_50_90": quantiles([i for i, _, _ in r]),
                  "share_in_first_block": float(np.mean([i < block for i, _, _ in r])) if r else None}
        for name, j in (("a", 1), ("b", 2)):
            out[k][name] = {"raw_confidence_10_50_90": quantiles([x[j]["p"][x[0]] for x in r]),
                            "share_unanchored": float(np.mean([not x[j]["earlier"][x[0]] for x in r])) if r else None}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path, help="run_t12.py output directories")
    ap.add_argument("--verdicts", nargs="+", required=True, help="score_t12.py --per-record")
    ap.add_argument("--half", choices=["all", "fit", "report"], required=True)
    ap.add_argument("--manifest", default=None, help="the task's split; needed unless --half all")
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"))
    ap.add_argument("--config", action="append", default=[])
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: artefacts are append-only, choose a new name")
    if (a.half != "all") != bool(a.manifest):
        raise SystemExit("--manifest goes with --half fit or report")
    want = list(dict.fromkeys([c for p in a.pair for c in p] + a.config))
    if not want:
        raise SystemExit("name the settings: --pair A B, --config C")

    records, inputs, warnings = read_records(a.dirs)
    blocks = {json.loads(m.read_text(encoding="utf-8"))["block_length"] for x in a.dirs for m in x.glob("t12.shard*.meta.json")}
    if len(blocks) != 1:
        raise SystemExit(f"runs with block lengths {sorted(blocks)}")
    block = blocks.pop()
    records = [r for r in records if r["config"] in want]
    if a.half != "all":
        split = load_split(a.manifest, next(iter({r["task"] for r in records}), ""))
        records = [r for r in records if split.get(int(r["doc_id"])) == HALF[a.half]]
    if missing := set(want) - {r["config"] for r in records}:
        raise SystemExit(f"not in the records: {sorted(missing)}")
    names = {r["config"] for r in records}
    verdicts = [v for p in a.verdicts for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()
                if (v := json.loads(x))["config"] in names]
    task, by = join(records, verdicts)
    seen = set().union(*by.values())
    docs = sorted(d for d in seen if all(rows.get(d) is not None for rows in by.values()))
    if len(docs) < 2:
        raise SystemExit(f"{len(docs)} problems were finished by every setting; too few")
    counts = doc_boot_counts(len(docs), a.n_boot, label="c3b-diagnostics").astype(np.float64)
    got = {c: describe(by[c], docs, block, counts) for c in want}
    right = {c: [by[c][d][1] for d in docs] for c in want}
    pairs = []
    for p, q in a.pair:
        x, z = got[p][1], got[q][1]
        pairs.append({"a": p, "b": q, "a_minus_b": {k: estimate(x[k][0] - z[k][0], x[k][1] - z[k][1]) for k in x},
                      "first_difference": first_difference(got[p][2], got[q][2], right[p], right[q], block)})
    res = {"what": "Descriptions of the diagnosis of deviation 39; no test, and nothing is chosen with them", "task": task, "half": a.half,
           "block_length": block, "low": LOW, "n_docs": len(docs), "n_not_finished_by_all": len(seen) - len(docs), "n_boot": a.n_boot,
           "configs": {c: got[c][0] for c in want}, "pairs": pairs,
           "inputs": {"records": inputs, "manifest": a.manifest,
                      "verdicts": [{"path": p, "sha256": sha256_file(p)} for p in a.verdicts]},
           "warnings": warnings, "provenance": provenance()}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    for c, r in res["configs"].items():
        s = r["selective"]["raw"]
        print(f"[diag] {c:30s} acc {r['accuracy']:.3f} | 1 or 2 per pass {r['passes']['one_or_two']['value']:.3f} | below .5, not forced "
              f"{r['low']['share']['value']:.3f} | unanchored {r['anchors']['unanchored']['value']:.3f} | pairs in one pass "
              f"{r['neighbours']['pairs_in_one_pass']['value']:.3f} | acc at 80% {s['accuracy_at_0.8']['value']:.3f}, AURC {s['aurc']['value']:.3f}")
    print(f"[diag] {task} {a.half}: {len(docs)} problems, {len(seen) - len(docs)} left out -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
