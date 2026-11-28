"""Validación de datos: el pipeline se detiene si los datos no cumplen el contrato."""
from __future__ import annotations

import numpy as np

from .data import FaceDataset


class DataValidationError(Exception):
    pass


def validate_dataset(ds: FaceDataset, min_per_id: int = 2, expected_shape=None) -> dict:
    x, y = ds.images, ds.labels
    counts = np.bincount(y) if len(y) else np.array([])
    counts = counts[counts > 0]
    flat = x.reshape(len(x), -1)
    _, uniq_idx = np.unique(flat.round(4), axis=0, return_index=True)
    checks = {
        "n_images": int(len(x)),
        "n_identities": int(len(counts)),
        "shape": list(x.shape[1:]),
        "no_nan": bool(np.isfinite(x).all()),
        "range_ok": bool(x.min() >= 0.0 and x.max() <= 1.0),
        "labels_aligned": bool(len(x) == len(y)),
        "min_images_per_identity": int(counts.min()) if len(counts) else 0,
        "duplicate_fraction": float(1 - len(uniq_idx) / max(len(x), 1)),
        "mean_brightness": float(x.mean()),
        "std_brightness": float(x.std()),
        "blank_images": int((flat.std(axis=1) < 1e-3).sum()),
    }
    errors = []
    if not checks["no_nan"]:
        errors.append("hay valores NaN/inf")
    if not checks["range_ok"]:
        errors.append("píxeles fuera de [0, 1]")
    if not checks["labels_aligned"]:
        errors.append("imágenes y etiquetas desalineadas")
    if checks["min_images_per_identity"] < min_per_id:
        errors.append(f"identidades con menos de {min_per_id} imágenes")
    if checks["duplicate_fraction"] > 0.05:
        errors.append("más de 5 % de imágenes duplicadas")
    if checks["blank_images"] > 0:
        errors.append("imágenes en blanco")
    if expected_shape is not None and tuple(checks["shape"]) != tuple(expected_shape):
        errors.append(f"forma {checks['shape']} distinta de la esperada {list(expected_shape)}")
    checks["errors"] = errors
    checks["passed"] = not errors
    return checks


def validate_splits(train: FaceDataset, val: FaceDataset, test: FaceDataset) -> dict:
    a, b, c = (set(np.unique(d.labels)) for d in (train, val, test))
    leak = bool(a & b or a & c or b & c)
    if leak:
        raise DataValidationError("fuga de identidades entre particiones")
    return {"identity_leakage": leak, "train_ids": len(a), "val_ids": len(b), "test_ids": len(c)}


def validate_pairs(y: np.ndarray, tolerance: float = 0.05) -> dict:
    pos = float(np.mean(y))
    if abs(pos - 0.5) > tolerance:
        raise DataValidationError(f"pares desbalanceados: {pos:.2%} genuinos")
    return {"genuine_fraction": pos}
