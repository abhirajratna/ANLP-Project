"""In-context examples for a model that was not trained on the probe (run_probe.py --shots)."""
import re

import numpy as np

from c3.probe.grid import prepare
from c3.probe.instances import eval_instances, serialize, shot_instances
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
