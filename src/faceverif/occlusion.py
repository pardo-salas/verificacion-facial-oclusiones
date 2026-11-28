"""Oclusiones sintéticas: cubrebocas y lentes sobre rostros alineados (recorte LFW).

Geometría calibrada para el recorte por defecto de LFW en scikit-learn (filas 70-195,
columnas 78-172 de la imagen 250x250 "funneled"): ojos ~36 % de la altura,
nariz ~56 %, boca ~76 %. Se agrega variación aleatoria de posición, color y tipo.
"""
from __future__ import annotations

import numpy as np

CONDITIONS = ("sin_oclusion", "cubrebocas", "lentes", "cubrebocas_y_lentes")


def _grid(h: int, w: int):
    yy, xx = np.mgrid[0:h, 0:w]
    return yy / h, xx / w


def add_mask(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    h, w = img.shape
    yy, xx = _grid(h, w)
    top = 0.54 + rng.uniform(-0.03, 0.03)
    # borde superior curvo (más alto en el puente de la nariz)
    curve = top + 0.06 * ((xx - 0.5) / 0.5) ** 2
    region = (yy >= curve) & (xx > 0.06) & (xx < 0.94)
    if rng.random() < 0.6:
        tone = rng.uniform(0.6, 0.95)      # quirúrgico / claro
    else:
        tone = rng.uniform(0.08, 0.3)      # tela oscura
    texture = rng.normal(0, 0.02, size=img.shape)
    folds = 0.03 * np.sin(yy * h * 0.9)    # pliegues horizontales
    out[region] = np.clip(tone + texture + folds, 0, 1)[region]
    return out


def add_glasses(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    h, w = img.shape
    yy, xx = _grid(h, w)
    cy = 0.36 + rng.uniform(-0.02, 0.02)
    dx = rng.uniform(-0.02, 0.02)
    ry, rx = 0.085, 0.165
    sunglasses = rng.random() < 0.5
    frame_tone = rng.uniform(0.02, 0.15)
    for cx in (0.29 + dx, 0.71 + dx):
        d = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
        lens = d <= 1.0
        frame = (d > 0.75) & (d <= 1.25)
        if sunglasses:
            out[lens] = rng.uniform(0.03, 0.12)
        else:
            out[lens] = 0.7 * out[lens] + 0.3 * 0.85      # reflejo / menor contraste
        out[frame] = frame_tone
    bridge = (np.abs(yy - cy) < 0.02) & (xx > 0.43 + dx) & (xx < 0.57 + dx)
    out[bridge] = frame_tone
    return out


def apply_condition(img: np.ndarray, condition: str, rng: np.random.Generator) -> np.ndarray:
    if condition == "sin_oclusion":
        return img.copy()
    if condition == "cubrebocas":
        return add_mask(img, rng)
    if condition == "lentes":
        return add_glasses(img, rng)
    if condition == "cubrebocas_y_lentes":
        return add_glasses(add_mask(img, rng), rng)
    raise ValueError(f"Condición desconocida: {condition}")


def darken(img: np.ndarray, factor: float, rng: np.random.Generator) -> np.ndarray:
    """Iluminación baja: reduce brillo y agrega ruido de sensor proporcional."""
    noisy = img * factor + rng.normal(0, 0.02 * (2 - factor), img.shape)
    return np.clip(noisy, 0, 1)


def augment(images: np.ndarray, labels: np.ndarray, rng: np.random.Generator,
            low_light: bool = False):
    """Aumenta el entrenamiento con una copia por condición (entrenamiento consciente de oclusión).

    Con low_light=True agrega una copia extra con condición aleatoria e iluminación baja.
    """
    out_x, out_y = [images], [labels]
    for cond in CONDITIONS[1:]:
        out_x.append(np.stack([apply_condition(im, cond, rng) for im in images]))
        out_y.append(labels)
    if low_light:
        conds = rng.choice(CONDITIONS, size=len(images))
        out_x.append(np.stack([darken(apply_condition(im, c, rng), rng.uniform(0.5, 0.9), rng)
                               for im, c in zip(images, conds, strict=True)]))
        out_y.append(labels)
    return np.concatenate(out_x), np.concatenate(out_y)
