import numpy as np

from faceverif.metrics import eer, far_frr, summarize, threshold_at_far


def test_perfect_separation():
    y = np.array([0] * 50 + [1] * 50)
    s = np.r_[np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)]
    m = summarize(y, s, 0.5)
    assert m["auc"] == 1.0 and m["eer"] == 0.0 and m["far"] == 0.0 and m["frr"] == 0.0


def test_random_scores_eer_near_half():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    assert abs(eer(y, rng.random(4000)) - 0.5) < 0.05


def test_threshold_respects_target_far():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(1000), np.ones(1000)]
    s = np.r_[rng.normal(0, 1, 1000), rng.normal(2, 1, 1000)]
    thr = threshold_at_far(y, s, 0.01)
    far, _ = far_frr(y, s, thr)
    assert far <= 0.01
