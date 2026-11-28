"""Métricas biométricas estándar (ISO/IEC 19795): AUC, EER, FAR, FRR, TAR@FAR."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def eer(y, s) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    k = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[k] + fnr[k]) / 2)


def threshold_at_far(y, s, target_far: float) -> float:
    """Umbral más bajo cuya tasa de falsos aceptados no supera target_far."""
    impostor = np.sort(np.asarray(s)[np.asarray(y) == 0])
    if len(impostor) == 0:
        return float(np.max(s))
    k = int(np.ceil((1 - target_far) * len(impostor))) - 1
    k = min(max(k, 0), len(impostor) - 1)
    return float(np.nextafter(impostor[k], np.inf))


def far_frr(y, s, thr: float):
    y = np.asarray(y)
    s = np.asarray(s)
    accept = s >= thr
    far = float(accept[y == 0].mean()) if np.any(y == 0) else 0.0
    frr = float((~accept[y == 1]).mean()) if np.any(y == 1) else 0.0
    return far, frr


def summarize(y, s, thr: float) -> dict:
    far, frr = far_frr(y, s, thr)
    return {"auc": float(roc_auc_score(y, s)), "eer": eer(y, s),
            "far": far, "frr": frr, "tar": 1 - frr, "n_pairs": int(len(y))}
