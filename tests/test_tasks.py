"""GSM8K/MBPP as teacher-forced documents: the question is never masked (T1 step 2)."""
from dataclasses import dataclass, field

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from c3.assemble import load_traces
from c3.data.tasks import (GSM8K_SHOTS, TASKS, end_of_turn_id, fewshot_prompt,
                           format_documents, question_answer, strip_calculator)
from c3.traces.collect import CollectConfig, collect
from c3.traces.models import ToyDiffusionLM


@dataclass
class SpyToy(ToyDiffusionLM):
    seen: list = field(default_factory=list)

    def logits(self, input_ids):
        self.seen.extend(input_ids.detach().cpu().numpy().copy())
        return super().logits(input_ids)


def _small_cfg(**kw):
    return CollectConfig(**{"mask_rates": (0.3, 0.7), "masks_per_rate": 2,
                            "decoder_k": (4, 8), **kw})



class StubChatTokenizer:
    """Character-level ids with a two-role chat template; 58 ends a turn."""

    chat_template = "stub"
    eos_token_id = 1

    def _enc(self, text):
        return [2 + (ord(c) % 50) for c in text]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self._enc(text)}

    def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=True):
        ids = []
        for m in msgs:
            ids += [55, 56 if m["role"] == "user" else 57] + self._enc(m["content"]) + [58]
        return ids + ([55, 57] if add_generation_prompt else [])


def test_task_documents_mask_only_the_answer(tmp_path):
    tok = StubChatTokenizer()
    assert end_of_turn_id(tok) == 58
    assert strip_calculator("3*2=<<3*2=6>>6 so") == "3*2=6 so"
    recs = [{"doc_id": 0, "question": "What is 3*2?", "answer": "3*2=<<3*2=6>>6\n#### 6"},
            {"doc_id": 1, "question": "And 4+4?", "answer": "4+4=<<4+4=8>>8\n#### 8"}]
    docs = format_documents("gsm8k", recs, tok)
    d = docs[0]
    prompt = tok.apply_chat_template([{"role": "user", "content": "What is 3*2?"}],
                                     add_generation_prompt=True)
    assert d.span == (len(prompt), len(prompt) + len("3*2=6\n#### 6") + 1)
    assert list(d.ids[:d.span[0]]) == prompt and d.ids[-1] == 58

    spy = SpyToy()
    df = load_traces(collect(spy, docs, _small_cfg(), tmp_path / "g.parquet", progress_every=0))
    assert set(df.dataset) == {"gsm8k"}
    for doc in docs:
        rows = df[df.doc_id == doc.doc_id]
        assert rows.position.min() >= doc.span[0] and rows.position.max() < doc.span[1]
    # No question token is ever masked in any input the model saw.
    starts = {len(d.ids): d.span[0] for d in docs}
    for x in spy.seen:
        s = starts[len(x)]
        assert not np.any(x[:s] == spy.mask_token_id)
    # Rates are fractions of the answer span.
    uni = df[df.mask_kind == "uniform"].groupby("state_id").first()
    assert np.allclose(uni.mask_rate, uni.n_masked / uni.span_len)


def test_task_documents_need_a_chat_template():
    tok = StubChatTokenizer()
    tok.chat_template = None
    with pytest.raises(ValueError, match="chat template"):
        format_documents("gsm8k", [{"doc_id": 0, "question": "q", "answer": "a"}], tok)


def test_task_specs_are_pinned_and_prompts_are_built():
    assert TASKS["gsm8k"].n == 1319 and TASKS["mbpp"].n == 500
    assert all(len(t.revision) == 40 for t in TASKS.values())
    q, a = question_answer("mbpp", {"text": "Add two numbers. ", "code": "def f(a,b):\r\n  return a+b",
                                    "test_list": ["assert f(1,2)==3", "assert f(0,0)==0"]})
    assert q.endswith("assert f(1,2)==3\nassert f(0,0)==0") and "\r" not in a


def test_fewshot_prompt_needs_no_chat_template_and_masks_only_the_answer():
    tok = StubChatTokenizer()
    tok.chat_template = None
    recs = [{"doc_id": 3, "question": "What is 3*2?", "answer": "3*2=<<3*2=6>>6\n#### 6"}]
    d = format_documents("gsm8k", recs, tok, prompt_format="fewshot")[0]
    prompt = tok._enc(fewshot_prompt("What is 3*2?"))
    assert list(d.ids[:d.span[0]]) == prompt
    assert list(d.ids[d.span[0]:d.span[1]]) == tok._enc(" 3*2=6\n#### 6\n\n")
    assert d.meta["prompt_format"] == "fewshot"
    # The scored answer has exactly the shape of the worked examples.
    text = fewshot_prompt("Q") + " A\n\n"
    assert text.count("Question: ") == text.count("\nAnswer: ") == len(GSM8K_SHOTS) + 1 == 5
    assert all("<<" not in a and "####" in a for _, a in GSM8K_SHOTS)
    with pytest.raises(ValueError):
        format_documents("mbpp", [], tok, prompt_format="fewshot")
    with pytest.raises(ValueError):
        format_documents("gsm8k", recs, tok)


def test_the_train_tasks_use_the_test_tasks_prompt_and_scoring():
    from c3.data.scoring import score
    from c3.data.tasks import base_task, fitted_on, question_answer, task_file

    rec = {"doc_id": 0, "question": "1 + 1?", "answer": "<<1+1=2>>2\n#### 2"}
    assert question_answer("gsm8k-train", rec) == question_answer("gsm8k", rec)
    assert score("gsm8k-train", rec, "#### 2") == score("gsm8k", rec, "#### 2")
    assert score("gsm8k-train", rec, "#### 2")["correct"]
    assert TASKS["gsm8k-train"].split == "train" and TASKS["mbpp-train"].n == 374 + 90
    assert [base_task(t) for t in ("mbpp-train", "mbpp")] == ["mbpp", "mbpp"]
    assert [fitted_on(t) for t in ("gsm8k", "mbpp-train", "humaneval")] == ["gsm8k", "mbpp", "mbpp"]
    assert task_file("gsm8k") == "gsm8k_test.jsonl" and task_file("gsm8k-train") == "gsm8k-train.jsonl"


def test_a_repeated_problem_is_found_through_case_punctuation_and_python():
    from c3.data.tasks import problem_key

    a = {"text": "Write a python function to add two numbers."}
    b = {"text": "Write a function to add  two numbers"}
    c = {"text": "Write a function to add three numbers"}
    assert problem_key("mbpp-train", a) == problem_key("mbpp", b) != problem_key("mbpp", c)


def test_the_committed_train_manifests_hold_no_report_half_and_no_test_problem():
    import json
    from pathlib import Path

    art = Path(__file__).resolve().parents[1] / "artifacts"
    for task, n_dup in (("gsm8k-train", 0), ("mbpp-train", 5)):
        split = json.loads((art / f"split_manifest_{task}.json").read_text())
        meta = json.loads((art / f"split_manifest_{task}.meta.json").read_text())
        dup = {int(k) for k in meta["excluded_repeated_in_test"]}
        assert set(split.values()) == {0} and len(dup) == n_dup
        assert {int(k) for k in split} == set(range(TASKS[task].n)) - dup


def test_the_fixed_gsm8k_train_subset_is_the_draw_it_names():
    import json
    from pathlib import Path

    import numpy as np

    d = json.loads((Path(__file__).resolve().parents[1]
                    / "artifacts/c3/g3_fit_docs_gsm8k-train.json").read_text())
    draw = np.random.default_rng(d["seed"]).choice(d["of"], size=d["n"], replace=False)
    assert d["of"] == TASKS[d["task"]].n and d["doc_ids"] == sorted(int(i) for i in draw)
    assert len(set(d["doc_ids"])) == d["n"] == 1500
