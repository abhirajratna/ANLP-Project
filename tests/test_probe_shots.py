"""In-context examples for a model that was not trained on the probe (run_probe.py --shots)."""
import re

import numpy as np
import pytest

from c3.probe.grid import prepare, score
from c3.probe.instances import eval_instances, serialize, shot_instances
from c3.probe.truth import MASKED
from tests.test_probe import toy_spec

PIECE = re.compile(r"[A-Za-z0-9_.]+|\n|.")


class Words:
    """A fast tokenizer that splits at punctuation, so every value is one token."""
    is_fast = True

    def __init__(self):
        self.vocab = {}

    def id(self, piece):
        return self.vocab.setdefault(piece, len(self.vocab))

    def __call__(self, text, **_):
        found = list(PIECE.finditer(text))
        return {"input_ids": [self.id(m.group()) for m in found],
                "offset_mapping": [m.span() for m in found]}


def setup():
    spec, tok = toy_spec(), Words()
    for s in spec.schemas:
        for f in s.fields:
            f.tokens["words"] = [tok.id(v) for v in f.values]
    return spec, tok, eval_instances(spec, per_rho=4)


def test_examples_share_schema_and_rho_and_do_not_depend_on_the_target_values():
    spec, _, instances = setup()
    inst = instances[-1]
    shots = shot_instances(spec, inst, 3)
    assert [(s.schema, s.rho) for s in shots] == [(inst.schema, inst.rho)] * 3
    other = type(inst)(inst.instance_id, inst.schema, inst.rho, np.zeros_like(inst.values))
    for a, b in zip(shots, shot_instances(spec, other, 3)):
        assert np.array_equal(a.values, b.values)
    assert len({tuple(s.values) for s in shot_instances(spec, inst, 20)}) > 1


def test_prepare_puts_examples_before_the_instance_and_masks_only_the_instance():
    spec, tok, instances = setup()
    plain = prepare(spec, instances, tok, "words")
    for p, q in zip(plain, prepare(spec, instances, tok, "words", shots=2)):
        sch = spec.schemas[p.inst.schema]
        prefix = "".join(serialize(sch, s.values, s.rho)[0] + "\n"
                         for s in shot_instances(spec, p.inst, 2))
        n = len(tok(prefix)["input_ids"])
        assert q.ids.tolist() == tok(prefix)["input_ids"] + p.ids.tolist()
        assert q.pos.tolist() == (p.pos + n).tolist()


def test_score_takes_the_softmax_of_the_masked_positions_only(monkeypatch):
    """With examples a sequence is ~850 tokens: the whole-sequence softmax does not fit in 11 GB."""
    torch = pytest.importorskip("torch")
    spec, tok, instances = setup()
    batch = prepare(spec, instances[:1], tok, "words", shots=2)
    n_fields = batch[0].pos.size

    class Fixed:
        mask_token_id, input_device = 0, "cpu"

        def logits(self, t):
            g = torch.Generator().manual_seed(0)
            return torch.randn(t.shape[0], t.shape[1], len(tok.vocab), generator=g)

    full = torch.log_softmax(Fixed().logits(torch.zeros((1, batch[0].ids.size))).index_fill(
        2, torch.tensor([0]), float("-inf")), dim=-1)
    seen, real = [], torch.log_softmax
    monkeypatch.setattr(torch, "log_softmax", lambda x, **kw: (seen.append(x.shape), real(x, **kw))[1])
    obs = np.full(n_fields, MASKED, dtype=np.int64)
    obs[0] = 0
    (res,) = score(Fixed(), batch, [obs])
    assert sum(int(np.prod(s[:-1])) for s in seen) == n_fields - 1
    assert sorted(res) == list(range(1, n_fields))
    for i, (logq, top) in res.items():
        row = full[0, int(batch[0].pos[i])]
        assert np.allclose(logq, row[torch.as_tensor(batch[0].cand[i])].numpy(), atol=1e-6)
        assert top == pytest.approx(float(row.max().exp()), abs=1e-6)


def test_long_sequences_run_in_smaller_batches(monkeypatch):
    """A batch of four 1,450-token sequences does not fit on an 11 GB card with half the model on it."""
    import c3.probe.grid as G
    spec, tok, instances = setup()
    prepared = prepare(spec, instances, tok, "words", shots=2)
    seen = []

    def fake(model, batch, obs):
        seen.append((len(batch), batch[0].ids.size))
        raise StopIteration

    monkeypatch.setattr(G, "score", fake)
    longest = max(p.ids.size for p in prepared)
    for budget, most in ((None, 4), (2 * longest, 2), (1, 1)):
        seen.clear()
        with pytest.raises(StopIteration):
            G.run_grid(None, spec, sorted(prepared, key=lambda p: -p.ids.size), ks=[1], rules=["random"],
                       batch_size=4, max_batch_tokens=budget, log=lambda s: None)
        n, length = seen[0]
        assert n <= most and (budget is None or n == 1 or n * length <= budget)
    sizes = []
    monkeypatch.setattr(G, "score", lambda m, b, o: (sizes.append(len(b) * b[0].ids.size),
                                                     [{i: (np.zeros(len(p.cand[i])), 0.5)
                                                       for i in np.flatnonzero(x == MASKED)}
                                                      for p, x in zip(b, o)])[1])
    rows = G.run_trajectories(None, spec, prepared, 99, "random", 0, batch_size=4,
                              max_batch_tokens=2 * longest)
    assert max(sizes) <= 2 * longest
    assert sorted(r["instance_id"] for r in rows) == [p.inst.instance_id for p in prepared]
