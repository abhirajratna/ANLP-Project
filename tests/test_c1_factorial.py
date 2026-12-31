"""The 2x2: signs, pairing within a text, independence across texts, no fit/report leakage."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import c1_factorial as F  # noqa: E402

from c3.sim.positions import simulate_positions  # noqa: E402

F.MIN_DOCS = 10                  # the frames here have 15 documents a half
HALF = {t: {d: d % 2 for d in range(30)} for t in ("fineweb", "gsm8k")}
TEXT = {c: t for c, (_, t) in F.CELLS.items()}
# conf -> conf (1 + s) moves E1 by s G, with G = E_32[conf] - E_1[conf] the same in every cell,
# since all cells here share one frame.  The five s make every effect's value different.
SHIFT = {"base_fineweb": 0.0, "instruct_fineweb": .1, "base_gsm8k": .3, "instruct_gsm8k": .7,
         "instruct_gsm8k_chat": 1.5}
WANT = {"tuning_on_fineweb": .1, "tuning_on_gsm8k": .4, "text_in_base": .3, "text_in_instruct": .6,
        "tuning_main": .25, "text_main": .45, "interaction": .3, "chat_vs_fewshot_prompt": .8, "confounded": 1.5}


def base_frame():
    import pandas as pd
    parts = []
    for i, mask in enumerate(F.MASKS):
        d = simulate_positions("context", n_docs=30, states_per_doc=3, n_positions=64, seed=i)
        d = d[0] if isinstance(d, tuple) else d
        rate = np.array([.45, .65, .9])[d["state_id"].to_numpy() % 3]       # every band in every document
        parts.append(d.assign(arm=mask, mask_rate=rate))
    return pd.concat(parts, ignore_index=True)


def shifted(df, s):
    out = df.copy()
    u = out["arm"] == "uniform"                       # the decoder arm stays the same in every cell
    out.loc[u, "conf"] = out.loc[u, "conf"] * (1 + s)
    return out


@pytest.fixture(scope="module")
def frame():
    return base_frame()


@pytest.fixture(scope="module")
def result(frame):
    return F.analyse({c: shifted(frame, s) for c, s in SHIFT.items()}, TEXT, HALF, n_boot=200, cal_boot=60)


def test_every_effect_has_its_value_and_sign(result):
    r = result["by_mask_kind"]["uniform"]
    e1 = {c: v["E1"]["value"] for c, v in r["cells"].items()}
    G = e1["instruct_gsm8k_chat"] / 1.5 - e1["base_fineweb"] / 1.5
    assert G > 0.01 and set(r["effects"]) == set(WANT) == set(F.EFFECTS)
    for eff, w in WANT.items():
        assert r["effects"][eff]["E1"]["value"] == pytest.approx(w * G), eff


def test_the_mask_arms_are_not_swapped(result):
    dec = result["by_mask_kind"]["decoder:topk_conf:k4"]["effects"]
    for eff in ("tuning_on_fineweb", "tuning_on_gsm8k", "chat_vs_fewshot_prompt"):
        assert max(abs(x) for q in dec[eff].values() for x in (q["value"], *q["ci"])) < 1e-12


def test_texts_are_resampled_independently(result):
    """One frame for both texts: with shared resamples the text effect would have no width at all."""
    e = result["by_mask_kind"]["decoder:topk_conf:k4"]["effects"]["text_in_base"]["E1"]
    assert abs(e["value"]) < 1e-12 and e["ci"][0] < -1e-3 < 1e-3 < e["ci"][1]


def test_calibrators_see_only_the_fit_half(frame):
    """The field term uses labels only through the calibrators."""
    codes = np.arange(30)
    counts = F.doc_boot_counts(30, 60, seed=0, label="t")
    u = frame[frame["arm"] == "uniform"].reset_index(drop=True)

    def field(flip):
        d = u.copy()
        sel = d["doc_id"].isin(flip)
        d.loc[sel, "agree"] = 1 - d.loc[sel, "agree"]
        return F.cell(d, codes, counts, codes[::2], codes[1::2], 60)[0]["field"][0]
    assert field(codes[1::2]) == field([]) != field(codes[::2][:5])


def test_the_halves_come_from_the_manifest_values(frame, monkeypatch):
    seen = []
    real = F.cell
    monkeypatch.setattr(F, "cell", lambda d, codes, counts, fit, rep, *a: (seen.append((fit, rep)), real(d, codes, counts, fit, rep, *a))[1])
    F.analyse({"base_gsm8k": frame}, {"base_gsm8k": "gsm8k"}, HALF, 60, 60)
    fit, rep = seen[0]
    assert all(d % 2 == 0 for d in fit) and all(d % 2 == 1 for d in rep) and len(fit) == len(rep) == 15


def test_parts_carry_the_refitting_of_the_calibrators(frame, monkeypatch):
    u = frame[frame["arm"] == "uniform"].reset_index(drop=True)
    codes, counts = np.arange(30), F.doc_boot_counts(30, 60, seed=0, label="t")
    two = F.cell(u, codes, counts, codes[::2], codes[1::2], 60)[0]["field"]
    monkeypatch.setattr(F, "two_stage", lambda dec, *a, **k: dec)
    one = F.cell(u, codes, counts, codes[::2], codes[1::2], 60)[0]["field"]
    assert two[0] == pytest.approx(one[0]) and not np.allclose(two[1], one[1])


def test_matched_rates_weigh_the_bands_equally(result):
    r = result["by_mask_kind"]["uniform"]
    for c, info in r["contributing"].items():
        assert [b["n_docs"] for b in info["bands"]] == [15, 15, 15] and info["n_docs"] == 15
        assert r["cells"][c]["E1_matched"]["value"] == pytest.approx(np.mean([b["E1"] for b in info["bands"]]))


def test_matched_rates_remove_a_difference_in_state_mix(frame):
    """Dropping most high-rate states moves plain E1's state mix, not the bands' weights."""
    u = frame[frame["arm"] == "uniform"].reset_index(drop=True)
    codes, counts = np.arange(30), F.doc_boot_counts(30, 60, seed=0, label="t")
    hot = u["mask_rate"] > .75
    u.loc[hot, "conf"] = u.loc[hot, "conf"] * 1.5             # E1 depends on the mask rate
    more = u[hot].assign(state_id=u.loc[hot, "state_id"] + 10_000)    # and one arm has twice as many
    import pandas as pd
    a = F.cell(u, codes, counts, codes[::2], codes[1::2], 60)[0]
    b = F.cell(pd.concat([u, more], ignore_index=True), codes, counts, codes[::2], codes[1::2], 60)[0]
    assert abs(b["E1_matched"][0] - a["E1_matched"][0]) < 0.25 * abs(b["E1"][0] - a["E1"][0])


def test_parts_sum_to_e1(result):
    for r in result["by_mask_kind"].values():
        for e in [*r["cells"].values(), *r["effects"].values()]:
            assert e["delta_own"]["value"] + e["field"]["value"] + e["residual"]["value"] == pytest.approx(e["E1"]["value"])
            assert e["delta_32"]["value"] - e["delta_1"]["value"] == pytest.approx(e["E1"]["value"])


def test_a_document_missing_from_one_cell_is_dropped_from_its_text(frame):
    r = F.analyse({"base_gsm8k": frame, "instruct_gsm8k": frame[frame.doc_id != 5], "base_fineweb": frame},
                  TEXT, HALF, 60, 60)
    assert r["documents"]["gsm8k"]["dropped"] == [5] and r["documents"]["fineweb"]["dropped"] == []


def test_cells_with_different_masks_are_refused(frame):
    other = frame.assign(position=frame["position"] + 1)
    with pytest.raises(SystemExit, match="not paired"):
        F.analyse({"base_gsm8k": frame, "instruct_gsm8k": other}, TEXT, HALF, 60, 60)


def test_cells_are_the_runs_they_say():
    assert {c: r for c, (r, _) in F.CELLS.items()} == {
        "base_fineweb": "c1-llada-base", "instruct_fineweb": "c1x-llada-instruct-fineweb",
        "base_gsm8k": "c1x-llada-base-gsm8k-fewshot", "instruct_gsm8k": "c1x-llada-instruct-gsm8k-fewshot",
        "instruct_gsm8k_chat": "c1-llada-instruct-gsm8k"}
    ok = {"model": "llada-8b-base", "variant": "base", "dataset": "gsm8k", "precision": "fp16", "task_format": "fewshot"}
    F.check_meta("base_gsm8k", ok)
    F.check_meta("instruct_gsm8k_chat", {**ok, "variant": "instruct", "task_format": None})
    for bad in ({"variant": "instruct"}, {"task_format": None}, {"dataset": "fineweb"}, {"precision": "4bit"}):
        with pytest.raises(SystemExit):
            F.check_meta("base_gsm8k", {**ok, **bad})


def test_the_whole_curse_is_what_own_leaves_of_e1(frame):
    u = frame[frame["arm"] == "uniform"].reset_index(drop=True)
    codes, counts = np.arange(30), F.doc_boot_counts(30, 60, seed=0, label="t")
    main = F.cell(u, codes, counts, codes[::2], codes[1::2], 60)[0]
    tail = F.cell(u, codes, counts, codes[::2], codes[1::2], 60, own_form="spline_tail")[0]
    for c in (main, tail):
        assert c["curse"][0] == pytest.approx(c["E1"][0] - c["delta_own"][0])
        np.testing.assert_allclose(c["curse"][1], c["E1"][1][:60] - c["delta_own"][1])
    assert main["E1"][0] == tail["E1"][0] and main["delta_own"][0] != tail["delta_own"][0]
    # two calibrators of different forms: no field term, no residual
    assert not {"field", "residual"} & set(tail) and {"field", "residual"} <= set(main)


def test_fine_bands_give_e1_and_effects_inside_each_band(frame, monkeypatch):
    assert F.FINE_BANDS[-2:] == ((.75, .9), (.9, 1.0))
    monkeypatch.setattr(F, "FINE_BANDS", F.FINE_BANDS[:3])         # the frame has three rates
    r = F.analyse({c: shifted(frame, s) for c, s in SHIFT.items()}, TEXT, HALF, 60, 60, fine=True)["by_mask_kind"]["uniform"]
    names = [f"E1_rate_{lo}_{hi}" for lo, hi in F.FINE_BANDS[:3]]
    for c, info in r["contributing"].items():
        assert [r["cells"][c][n]["value"] for n in names] == [b["E1"] for b in info["bands"][:3]]
        assert [b["mean_rate"] for b in info["bands"][:3]] == pytest.approx([.45, .65, .9])
        assert "field" not in r["cells"][c]
    e = r["effects"]["tuning_on_gsm8k"][names[0]]["value"]
    assert e == pytest.approx(r["cells"]["instruct_gsm8k"][names[0]]["value"] - r["cells"]["base_gsm8k"][names[0]]["value"])


def test_a_thin_band_is_refused(frame, monkeypatch):
    monkeypatch.setattr(F, "MIN_DOCS", 16)
    with pytest.raises(SystemExit, match="only 15 documents"):
        F.analyse({"base_gsm8k": frame}, {"base_gsm8k": "gsm8k"}, HALF, 20, 20)
    with pytest.raises(SystemExit, match="some resamples"):
        F.summary(0.0, np.array([0.1, np.nan]))
