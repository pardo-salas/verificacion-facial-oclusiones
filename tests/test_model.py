import numpy as np
import pytest

from faceverif.data import make_pairs, split_by_identity
from faceverif.metrics import summarize
from faceverif.model import build


@pytest.mark.parametrize("name", ["v1_eigenfaces", "v2_lbp_regional"])
def test_model_separates_unseen_identities(synth, cfg, name):
    tr, _, te = split_by_identity(synth, 0.3, 0.15, seed=0)
    model = build(name, cfg).fit(tr.images, tr.labels)
    a, b, y = make_pairs(te, 300, "sin_oclusion", seed=1)
    s = model.score(a, b)
    assert summarize(y, s, 0.5)["auc"] > 0.8
    e = model.embed(te.images[:5])
    assert np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-6)


def test_training_is_deterministic(synth, cfg):
    tr, _, te = split_by_identity(synth, 0.3, 0.15, seed=0)
    s1 = build("v2_lbp_regional", cfg).fit(tr.images, tr.labels).score(te.images[:6], te.images[6:12])
    s2 = build("v2_lbp_regional", cfg).fit(tr.images, tr.labels).score(te.images[:6], te.images[6:12])
    assert np.allclose(s1, s2)


def test_v2_without_lda_works(synth, cfg):
    import copy
    c = copy.deepcopy(cfg)
    c["models"]["v2_lbp_regional"]["use_lda"] = False
    tr, _, te = split_by_identity(synth, 0.3, 0.15, seed=0)
    s = build("v2_lbp_regional", c).fit(tr.images, tr.labels)
    a, b, y = make_pairs(te, 200, "sin_oclusion", seed=1)
    assert summarize(y, s.score(a, b), 0.5)["auc"] > 0.8
