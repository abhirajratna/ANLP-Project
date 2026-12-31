"""T10 on GSM8K / MBPP: chat prompt + reference answer, masks on the answer only, fit half only."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from c3.data.tasks import format_documents
from c3.disagreement import load_task_documents, run_text, text_states
from c3.provenance import sha256_file
from c3.traces.models import ToyDiffusionLM

ROOT = Path(__file__).resolve().parents[1]
EOT = 1


class ChatTokenizer:
    """One token per word; a chat template that closes turns with EOT and, as LLaDA's does,
    opens an assistant header after the last message."""

    chat_template = "x"
    eos_token_id = EOT

    def __call__(self, text, add_special_tokens=False, **kw):
        return {"input_ids": [2 + len(w) % 50 for w in text.split()]}

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True):
        out = []
        for m in messages:
            out += [55, *self(m["content"])["input_ids"], EOT]
        return out + ([56] if add_generation_prompt or messages[-1]["role"] == "assistant" else [])


# doc_id -> (question words, answer words); 3 is a short answer, 5 a long prompt
SIZES = {0: (5, 20), 1: (4, 9), 2: (6, 30), 3: (5, 3), 4: (7, 12), 5: (200, 20), 6: (3, 15)}
HALF = {0: 0, 1: 1, 2: 0, 3: 0, 4: 0, 5: 0, 6: 1}


def _write(tmp_path, task="gsm8k", sha=True):
    corpus, manifest = tmp_path / f"{task}_test.jsonl", tmp_path / f"split_{task}.json"
    with corpus.open("w") as fh:
        for i, (q, a) in SIZES.items():
            if HALF[i] == 1:        # invalid JSON: parsing a report-half line would raise
                fh.write('{"doc_id": %d, "question": "REPORT HALF, NEVER PARSED\n' % i)
            else:
                rec = {"doc_id": i, "question": "q " * q, "answer": "ans " * a,
                       "text": "t " * q, "test_list": ["assert 1"], "code": "c " * a}
                fh.write(json.dumps(rec) + "\n")
    manifest.write_text(json.dumps({str(k): v for k, v in HALF.items()}))
    meta = {"task": task}
    if sha:
        meta["records_sha256"] = sha256_file(corpus)
    manifest.with_suffix(".meta.json").write_text(json.dumps(meta))
    return corpus, manifest


def _load(tmp_path, task="gsm8k", **kw):
    corpus, manifest = _write(tmp_path, task)
    return load_task_documents(task, corpus, manifest, ChatTokenizer(),
                               **{"max_doc_tokens": 100, **kw})


@pytest.mark.parametrize("task", ["gsm8k", "mbpp"])
def test_documents_are_the_trace_documents_of_the_fit_half(tmp_path, task):
    docs, info = _load(tmp_path, task)
    assert [d for d, _, _ in docs] == [0, 2, 4]
    recs = {d: {"doc_id": d, "question": "q " * q, "answer": "ans " * a, "text": "t " * q,
                "test_list": ["assert 1"], "code": "c " * a} for d, (q, a) in SIZES.items()}
    for did, ids, span in docs:
        (want,) = format_documents(task, [recs[did]], ChatTokenizer(), max_answer_tokens=256)
        assert np.array_equal(ids, want.ids) and span == want.span
    assert info["task"] == task and info["prompt_format"] == "chat"
    assert info["skipped_short"] == [3] and info["skipped_long"] == [5]
    assert info["n_skipped"] == 2 and info["n_fit_half"] == 5 and info["missing"] == []


def test_n_docs_takes_the_first_and_answers_are_truncated(tmp_path):
    docs, info = _load(tmp_path, n_docs=2, max_answer_tokens=16)
    assert [d for d, _, _ in docs] == [0, 2] and info["last_doc_id"] == 2
    assert [e - s for _, _, (s, e) in docs] == [16, 16] and info["truncated"] == [0, 2]


def test_a_manifest_of_another_task_or_other_records_is_refused(tmp_path):
    corpus, manifest = _write(tmp_path, "mbpp")
    with pytest.raises(SystemExit, match="split of mbpp"):
        load_task_documents("gsm8k", corpus, manifest, ChatTokenizer())
    corpus, manifest = _write(tmp_path, "gsm8k")
    corpus.write_text(corpus.read_text() + "\n")      # e.g. the train file under this manifest
    with pytest.raises(SystemExit, match="records"):
        load_task_documents("gsm8k", corpus, manifest, ChatTokenizer())


def test_masks_cover_answer_positions_only_with_the_floor(tmp_path):
    docs, _ = _load(tmp_path)
    states = text_states(docs)
    assert len(states) == 30
    spans = {d: s for d, _, s in docs}
    for st in states:
        s, e = spans[st.doc_id]
        at = np.flatnonzero(st.mask)
        assert at.min() >= s and at.max() < e and at.size >= 8
        assert st.rate == pytest.approx(at.size / (e - s))
        if st.target_rate == 1.0:
            assert at.size == e - s


def test_a_span_over_the_whole_document_is_the_raw_text_run():
    ids = np.arange(40) % 50
    model = ToyDiffusionLM()
    model.set_reference(ids)
    a = run_text(model, [(3, ids)], log=lambda s: None)
    b = run_text(model, [(3, ids, (0, 40))], log=lambda s: None)
    assert all(np.array_equal(a[c], b[c]) for c in a)


def _script():
    spec = importlib.util.spec_from_file_location("run_t10", ROOT / "scripts/run_t10.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _main(monkeypatch, *args):
    import c3.traces.models as models

    class Toy(ToyDiffusionLM):
        tokenizer = ChatTokenizer()

    monkeypatch.setattr(models, "build_model", lambda *a, **k: Toy())
    monkeypatch.setattr(sys, "argv", ["run_t10.py", "--device", "cpu", "--n-boot", "50", *args])
    assert _script().main() == 0


def test_the_script_records_the_task_and_leaves_raw_text_records_alone(tmp_path, monkeypatch):
    import pandas as pd

    corpus, manifest = _write(tmp_path)
    out = tmp_path / "out"
    _main(monkeypatch, "--task", "gsm8k", "--model", "llada-8b-instruct", "--run", "t",
          "--corpus", str(corpus), "--manifest", str(manifest), "--out-dir", str(out))
    rec = json.loads((out / "t10_llada-8b-instruct_fp32_t.json").read_text())
    assert rec["config"]["task"] == "gsm8k" and rec["config"]["max_doc_tokens"] == 1024
    d = rec["real_text"]["documents"]
    assert d["task"] == "gsm8k" and d["prompt_format"] == "chat" and d["n_skipped"] == 1
    assert d["doc_ids"] == [0, 2, 4, 5]
    assert "answer" in rec["assumptions"][0] and not any("FineWeb" in x for x in rec["assumptions"])
    df = pd.read_parquet(out / "t10_llada-8b-instruct_fp32_t.text.parquet")
    for did, g in df.groupby("doc_id"):
        q = SIZES[did][0]
        assert g.position.min() >= q + 3          # header, question, EOT, assistant header

    raw = tmp_path / "raw.jsonl"
    raw.write_text(json.dumps({"doc_id": 0, "text": "w " * 20}) + "\n")
    split = tmp_path / "raw_split.json"
    split.write_text(json.dumps({"0": 0}))
    _main(monkeypatch, "--run", "r", "--corpus", str(raw), "--manifest", str(split),
          "--n-docs", "1", "--max-tokens", "16", "--out-dir", str(out))
    rec = json.loads((out / "t10_local-110m_fp32_r.json").read_text())
    assert not {"task", "max_doc_tokens"} & set(rec["config"])
    assert rec["assumptions"] == _script().ASSUMPTIONS
    assert set(rec["real_text"]["documents"]) == {"doc_ids", "n_fit_half", "last_doc_id",
                                                  "skipped_short", "missing"}
