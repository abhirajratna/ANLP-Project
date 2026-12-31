"""GSM8K and MBPP as teacher-forced infilling documents (plan v2 Sec. 3.2, T1 step 2).

The question is the prompt and the reference answer is the masked target:
``chat_template(question) + answer + end-of-turn``, with only the answer and its
end-of-turn token maskable.  Masking the question would measure how well the
model reconstructs the task, not how calibrated its answer is.

Why the span is built this way rather than as "full rendering minus prompt":
LLaDA-8B-Instruct's template re-appends an assistant header after the last
message, so rendering [user, assistant] adds tokens that are not part of the
answer.  Instead the end-of-turn token is read off one probe rendering per
tokenizer (``<|eot_id|>`` for LLaDA, ``<|im_end|>`` for Dream) and appended to
the answer, which is exactly what the template emits after an assistant turn.

Two choices, both recorded in every document's ``meta``:

* GSM8K's ``<<48/2=24>>`` calculator annotations are stripped by default.  They
  are an artefact of the dataset's annotation tool, not text any model is asked
  to write, and teacher-forced tokens inside them would dominate the error rate.
* MBPP uses the prompt of the MBPP paper (task text plus the three test
  asserts), zero-shot, which is what the Instruct models' reported numbers use.

``prompt_format="fewshot"`` (GSM8K only) is for the model x text factorial of C1:
four fixed training examples as plain ``Question: ... Answer: ...`` text, no chat
tokens, so a base and an instruction-tuned checkpoint with one tokeniser read
identical inputs.  The answer's span then ends with the blank line that closes
every example, in place of the end-of-turn token.

Datasets are pinned to hub revisions so the 1,319 / 500 / 164 documents are
fixed; HumanEval is here only for T12's pass@1.
"""

from __future__ import annotations

import json
import os
import socket
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaskSpec:
    path: str
    config: str | None
    split: str
    revision: str        # hub commit, checked 2026-09-28
    n: int


TASKS = {
    "gsm8k": TaskSpec("openai/gsm8k", "main", "test",
                      "740312add88f781978c0658806c59bc2815b9866", 1319),
    "mbpp": TaskSpec("google-research-datasets/mbpp", "full", "test",
                     "4bb6404fdc6cacfda99d4ac4205087b89d32030c", 500),
    "humaneval": TaskSpec("openai/openai_humaneval", None, "test",
                          "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544", 164),
    # Fitting data for T12 on the full test sets: calibrators, CRC budgets, OSDT schedules
    # and speed knobs.  Same prompts and scoring as the test task; doc_ids index this split,
    # so they collide with the test task's and only the task name tells them apart.
    "gsm8k-train": TaskSpec("openai/gsm8k", "main", "train",
                            "740312add88f781978c0658806c59bc2815b9866", 7473),
    "mbpp-train": TaskSpec("google-research-datasets/mbpp", "full", "train+validation",
                           "4bb6404fdc6cacfda99d4ac4205087b89d32030c", 464),
}


def base_task(task: str) -> str:
    """The task whose prompt and scoring ``task`` uses: ``gsm8k-train`` -> ``gsm8k``."""
    return task.removesuffix("-train")


def fitted_on(task: str) -> str:
    """The base task whose fitting data serves ``task``.  HumanEval has no training split,
    so it takes MBPP's calibrators, schedules and knobs."""
    return "mbpp" if task == "humaneval" else base_task(task)


def load_split(manifest: str | Path, task: str | None) -> dict[int, int]:
    """``{doc_id: half}`` of a split manifest, refused unless it is ``task``'s own.

    The doc_ids of a task and its train split collide, so a manifest read against the other
    one's data marks report-half problems as fit without any id looking wrong.  The
    ``.meta.json`` beside the manifest names its task; without one it is refused too.
    """
    meta = Path(manifest).with_suffix(".meta.json")
    named = json.loads(meta.read_text()).get("task") if meta.exists() else None
    if task is None or named != task:
        raise SystemExit(f"{manifest} is the split of {named or 'an unnamed task'} ({meta.name}), "
                         f"the data is {task or 'unnamed'}: their doc_ids collide, so report-half "
                         f"problems could be read as fit")
    return {int(k): int(v) for k, v in json.loads(Path(manifest).read_text()).items()}


def problem_key(task: str, rec: dict) -> str:
    """The problem statement, lower-cased, punctuation and the word "python" dropped: MBPP
    repeats problems across its splits as "Write a function ..." / "Write a python function
    ..."."""
    text = rec["question"] if base_task(task) == "gsm8k" else rec["text"]
    return " ".join(w for w in re.sub(r"\W+", " ", text.lower()).split() if w != "python")


def task_file(task: str) -> str:
    """The JSONL name ``prepare_tasks.py`` writes and ``slurm/t12.sbatch`` reads."""
    return f"{task}.jsonl" if task.endswith("-train") else f"{task}_test.jsonl"

PROMPT_FORMATS = ("chat", "fewshot")

MBPP_PROMPT = ("You are an expert Python programmer, and here is your task: {text} "
               "Your code should pass these tests:\n\n{tests}")

# The first four records of GSM8K's train split at the pinned revision, calculator tags removed.
GSM8K_SHOTS = (
    ("Natalia sold clips to 48 of her friends in April, and then she sold half as many "
     "clips in May. How many clips did Natalia sell altogether in April and May?",
     "Natalia sold 48/2 = 24 clips in May.\nNatalia sold 48+24 = 72 clips altogether in "
     "April and May.\n#### 72"),
    ("Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of "
     "babysitting. How much did she earn?",
     "Weng earns 12/60 = $0.2 per minute.\nWorking 50 minutes, she earned 0.2 x 50 = "
     "$10.\n#### 10"),
    ("Betty is saving money for a new wallet which costs $100. Betty has only half of the "
     "money she needs. Her parents decided to give her $15 for that purpose, and her "
     "grandparents twice as much as her parents. How much more money does Betty need to "
     "buy the wallet?",
     "In the beginning, Betty has only 100 / 2 = $50.\nBetty's grandparents gave her 15 * "
     "2 = $30.\nThis means, Betty needs 100 - 50 - 30 - 15 = $5 more.\n#### 5"),
    ("Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and "
     "today, she read twice as many pages as yesterday. If she wants to read half of the "
     "remaining pages tomorrow, how many pages should she read?",
     "Maila read 12 x 2 = 24 pages today.\nSo she was able to read a total of 12 + 24 = 36 "
     "pages since yesterday.\nThere are 120 - 36 = 84 pages left to be read.\nSince she "
     "wants to read half of the remaining pages tomorrow, then she should read 84/2 = 42 "
     "pages.\n#### 42"),
)

_CALC = re.compile(r"<<[^<>]*>>")


def strip_calculator(answer: str) -> str:
    """Remove GSM8K's ``<<a*b=c>>`` annotations, keeping the surrounding text."""
    return _CALC.sub("", answer)


def question_answer(task: str, rec: dict, strip_calc: bool = True) -> tuple[str, str]:
    """The (prompt text, reference answer) pair of one raw record."""
    task = base_task(task)
    if task == "gsm8k":
        ans = rec["answer"]
        return rec["question"], strip_calculator(ans) if strip_calc else ans
    if task == "mbpp":
        q = MBPP_PROMPT.format(text=rec["text"].strip(), tests="\n".join(rec["test_list"]))
        return q, rec["code"].replace("\r\n", "\n").strip()
    if task == "humaneval":
        return rec["prompt"], rec["canonical_solution"]
    raise KeyError(f"unknown task {task!r}; known: {sorted(TASKS)}")


def load_task(task: str, jsonl: str | Path | None = None) -> list[dict]:
    """Raw records, each with a ``doc_id`` (its index in the split).

    Reads ``jsonl`` (as written by :func:`save_task`) when given, else the
    pinned hub revision via ``datasets``.
    """
    spec = TASKS[task]
    if jsonl is not None:
        with open(jsonl, encoding="utf-8") as fh:
            recs = [json.loads(line) for line in fh if line.strip()]
    else:
        from datasets import load_dataset

        ds = load_dataset(spec.path, spec.config, split=spec.split, revision=spec.revision)
        recs = [{"doc_id": i, **dict(r)} for i, r in enumerate(ds)]
    if len(recs) != spec.n:
        raise ValueError(f"{task}: {len(recs)} records, expected {spec.n}")
    return recs


def save_task(task: str, out: str | Path) -> dict:
    """Download a task split to JSONL; returns a small manifest (revision, count, hash)."""
    from ..provenance import sha256_file

    recs = load_task(task)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Two jobs may write it at once, from two nodes of a shared disk.
    tmp = out.with_name(f"{out.name}.{socket.gethostname()}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:   # one hash on every platform
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out)
    spec = TASKS[task]
    return {"task": task, "path": spec.path, "config": spec.config, "split": spec.split,
            "revision": spec.revision, "n": len(recs), "file": out.name,
            "sha256": sha256_file(out)}


def end_of_turn_id(tokenizer) -> int:
    """The token the chat template emits right after an assistant message."""
    probe = "x7q"
    user = [{"role": "user", "content": "hi"}]
    prompt = list(tokenizer.apply_chat_template(user, add_generation_prompt=True, tokenize=True))
    full = list(tokenizer.apply_chat_template(user + [{"role": "assistant", "content": probe}],
                                              tokenize=True))
    ans = list(tokenizer(probe, add_special_tokens=False)["input_ids"])
    j = len(prompt) + len(ans)
    if full[:len(prompt)] == prompt and full[len(prompt):j] == ans and len(full) > j:
        return int(full[j])
    if tokenizer.eos_token_id is None:
        raise ValueError("cannot find the end-of-turn token and the tokenizer has no EOS")
    return int(tokenizer.eos_token_id)


def fewshot_prompt(question: str) -> str:
    """The four fixed examples, then ``question``, up to and including ``Answer:``."""
    shots = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in GSM8K_SHOTS)
    return f"{shots}Question: {question}\nAnswer:"


def format_documents(task: str, records: list[dict], tokenizer, max_answer_tokens: int = 256,
                     strip_calc: bool = True, prompt_format: str = "chat"):
    """Records -> :class:`c3.traces.collect.Document` with the answer as the span.

    The answer is truncated to ``max_answer_tokens`` (the plan's generation
    length); a truncated answer loses its end-of-turn token (few-shot: its
    closing blank line).
    """
    from ..traces.collect import Document

    if prompt_format not in PROMPT_FORMATS:
        raise ValueError(f"unknown prompt format {prompt_format!r}; known: {PROMPT_FORMATS}")
    if prompt_format == "fewshot":
        if base_task(task) != "gsm8k" or not strip_calc:
            raise ValueError("the few-shot prompt exists for gsm8k with calculator tags stripped")
    elif not getattr(tokenizer, "chat_template", None):
        raise ValueError(f"{task}: the tokenizer has no chat template; plan v2 runs tasks "
                         f"on the Instruct checkpoints")
    eot = end_of_turn_id(tokenizer) if prompt_format == "chat" else None
    docs = []
    for rec in records:
        q, a = question_answer(task, rec, strip_calc)
        if prompt_format == "fewshot":
            prompt = list(tokenizer(fewshot_prompt(q), add_special_tokens=False)["input_ids"])
            answer = list(tokenizer(f" {a}\n\n", add_special_tokens=False)["input_ids"])
        else:
            prompt = list(tokenizer.apply_chat_template([{"role": "user", "content": q}],
                                                        add_generation_prompt=True, tokenize=True))
            answer = list(tokenizer(a, add_special_tokens=False)["input_ids"]) + [eot]
        truncated = len(answer) > max_answer_tokens
        answer = answer[:max_answer_tokens]
        docs.append(Document(
            doc_id=int(rec["doc_id"]), ids=prompt + answer,
            span=(len(prompt), len(prompt) + len(answer)), dataset=task,
            meta={"task_id": rec.get("task_id", rec["doc_id"]), "truncated": truncated, "prompt_format": prompt_format,
                  "strip_calculator": bool(strip_calc and base_task(task) == "gsm8k")}))
    return docs
