"""Carga de datos, partición por identidad y generación de pares de verificación."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .occlusion import apply_condition


@dataclass
class FaceDataset:
    images: np.ndarray   # (n, h, w) float32 en [0, 1]
    labels: np.ndarray   # (n,) int, identidad
    names: list[str]

    @property
    def shape(self) -> tuple[int, int]:
        return self.images.shape[1], self.images.shape[2]

    def fingerprint(self) -> str:
        """Hash del contenido: versiona los datos sin necesidad de guardarlos en Git."""
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.images, dtype=np.float32).tobytes())
        h.update(np.ascontiguousarray(self.labels, dtype=np.int64).tobytes())
        return h.hexdigest()


def load_lfw(min_faces_per_person: int, resize: float) -> FaceDataset:
    import time

    from sklearn.datasets import fetch_lfw_people

    for attempt in range(3):   # la descarga desde figshare falla de forma intermitente
        try:
            lfw = fetch_lfw_people(min_faces_per_person=min_faces_per_person, resize=resize,
                                   color=False, funneled=True)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(15 * (attempt + 1))
    images = lfw.images.astype(np.float32)
    images /= max(float(images.max()), 1.0)
    return FaceDataset(images, lfw.target.astype(int), list(lfw.target_names))


def make_synthetic(n_ids: int = 40, per_id: int = 12, shape=(125, 94), seed: int = 0) -> FaceDataset:
    """Rostros sintéticos (patrones suaves por identidad + ruido) para pruebas sin red.

    NO sustituyen a LFW para medir desempeño; sólo permiten probar el pipeline de punta a punta.
    """
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    face_mask = (((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2.2)) ** 2) <= 1
    imgs, labels = [], []
    for i in range(n_ids):
        freqs = rng.uniform(0.05, 0.35, size=(4, 2))
        phases = rng.uniform(0, 2 * np.pi, size=4)
        base = sum(np.sin(f[0] * yy + f[1] * xx + p) for f, p in zip(freqs, phases, strict=True))
        base = (base - base.min()) / (np.ptp(base) + 1e-9)
        base = 0.25 + 0.6 * base * face_mask
        for _ in range(per_id):
            img = base + rng.normal(0, 0.05, size=shape) + rng.uniform(-0.05, 0.05)
            imgs.append(np.clip(img, 0, 1))
            labels.append(i)
    return FaceDataset(np.asarray(imgs, dtype=np.float32), np.asarray(labels),
                       [f"sintetico_{i:03d}" for i in range(n_ids)])


def load_dataset(cfg: dict) -> FaceDataset:
    d = cfg["data"]
    if d["source"] == "lfw":
        return load_lfw(d["min_faces_per_person"], d["resize"])
    if d["source"] == "synthetic":
        return make_synthetic(seed=d["seed"])
    raise ValueError(f"Fuente de datos desconocida: {d['source']}")


def split_by_identity(ds: FaceDataset, test_frac: float, val_frac: float, seed: int):
    """Separa identidades (no imágenes): así medimos verificación de personas nunca vistas."""
    rng = np.random.default_rng(seed)
    ids = np.unique(ds.labels)
    rng.shuffle(ids)
    n_test = max(2, int(round(len(ids) * test_frac)))
    n_val = max(2, int(round(len(ids) * val_frac)))
    test_ids, val_ids, train_ids = ids[:n_test], ids[n_test:n_test + n_val], ids[n_test + n_val:]

    def subset(sel):
        m = np.isin(ds.labels, sel)
        return FaceDataset(ds.images[m], ds.labels[m], ds.names)

    return subset(train_ids), subset(val_ids), subset(test_ids)


def make_pairs(ds: FaceDataset, n_pairs: int, condition: str, seed: int):
    """Pares (enrolamiento limpio, sonda con condición). Mitad genuinos, mitad impostores.

    Refleja el caso real: la persona se registra sin cubrebocas y se verifica con él.
    """
    rng = np.random.default_rng(seed)
    by_id: dict[int, np.ndarray] = {}
    for lab in np.unique(ds.labels):
        idx = np.flatnonzero(ds.labels == lab)
        if len(idx) >= 2:
            by_id[int(lab)] = idx
    multi = list(by_id)
    all_idx = np.arange(len(ds.labels))
    a_idx, b_idx, y = [], [], []
    for k in range(n_pairs):
        if k % 2 == 0:
            lab = multi[rng.integers(len(multi))]
            i, j = rng.choice(by_id[lab], size=2, replace=False)
            y.append(1)
        else:
            i = rng.choice(all_idx)
            j = rng.choice(all_idx[ds.labels != ds.labels[i]])
            y.append(0)
        a_idx.append(i)
        b_idx.append(j)
    a = ds.images[a_idx]
    b = np.stack([apply_condition(ds.images[j], condition, rng) for j in b_idx])
    return a, b, np.asarray(y)
