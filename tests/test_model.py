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


class _FakeSession:
    """Sustituye a ONNX Runtime: proyección aleatoria fija de la imagen alineada."""

    class _Inp:
        name, shape = "input.1", ["None", 3, 112, 112]

    def __init__(self):
        self.w = np.random.default_rng(0).normal(size=(3 * 112 * 112, 64)).astype(np.float32)

    def get_inputs(self):
        return [self._Inp()]

    def run(self, _, feeds):
        x = feeds["input.1"]
        assert x.shape[1:] == (3, 112, 112) and x.dtype == np.float32
        return [x.reshape(len(x), -1) @ self.w]


def test_arcface_wrapper_alignment_and_scoring(synth, tmp_path):
    import pickle

    from faceverif.model import ArcFaceVerifier
    onnx = tmp_path / "fake.onnx"
    onnx.write_bytes(b"no-es-un-modelo")
    m = ArcFaceVerifier(str(onnx)).fit(synth.images[:2])
    assert len(m.onnx_sha256_) == 64
    al = m.align(synth.images[0])
    assert al.shape == (112, 112) and 0 <= al.min() and al.max() <= 1
    # los ojos de la imagen origen caen en la plantilla ArcFace
    mat = m._matrix(*synth.images[0].shape)
    h, w = synth.images[0].shape
    eye = mat @ np.array([0.29 * w, 0.36 * h, 1])
    assert np.allclose(eye[:2], m.EYES_DST[0], atol=1e-6)
    m._sess, m._in, m._fixed_batch = _FakeSession(), "input.1", False
    s = m.score(synth.images[:4], synth.images[:4])
    assert np.allclose(s, 1, atol=1e-5)               # misma imagen -> coseno 1
    assert "_sess" not in pickle.loads(pickle.dumps(m)).__dict__
