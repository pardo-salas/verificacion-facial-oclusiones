"""Modelos de verificación facial.

v1 (línea base): Eigenfaces (PCA blanqueado) + similitud coseno.
v2 (optimizado): descriptores LBP + HOG por regiones, proyección PCA -> LDA aprendida
con identidades, fusión de puntajes rostro completo / región periocular, y entrenamiento
aumentado con oclusiones sintéticas.
"""
from __future__ import annotations

import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .occlusion import augment


def _l2(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


class EigenfacesVerifier:
    name = "v1_eigenfaces"

    def __init__(self, n_components: int = 100, seed: int = 0):
        self.n_components = n_components
        self.seed = seed

    def fit(self, images, labels):
        x = images.reshape(len(images), -1)
        n = min(self.n_components, x.shape[0] - 1, x.shape[1])
        self.pipe_ = make_pipeline(StandardScaler(),
                                   PCA(n_components=n, whiten=True, random_state=self.seed))
        self.pipe_.fit(x)
        self.input_shape_ = images.shape[1:]
        return self

    def embed(self, images):
        return _l2(self.pipe_.transform(images.reshape(len(images), -1)))

    def score(self, a, b):
        return np.sum(self.embed(a) * self.embed(b), axis=1)


def _lbp_hist(img, points, radius, grid):
    codes = local_binary_pattern((img * 255).astype(np.uint8), points, radius, method="uniform")
    n_bins = points + 2
    gh, gw = grid
    h, w = img.shape
    feats = []
    for i in range(gh):
        for j in range(gw):
            cell = codes[i * h // gh:(i + 1) * h // gh, j * w // gw:(j + 1) * w // gw]
            hist, _ = np.histogram(cell, bins=n_bins, range=(0, n_bins))
            feats.append(hist / max(cell.size, 1))
    return np.concatenate(feats)


def _describe(img, points, radius, grid):
    lbp = _lbp_hist(img, points, radius, grid)
    hg = hog(img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
             feature_vector=True)
    return np.sqrt(np.concatenate([lbp, hg]))   # raíz de Hellinger


class RegionalLBPVerifier:
    name = "v2_lbp_regional"
    UPPER = 0.52   # fracción superior del rostro: frente, cejas, ojos

    def __init__(self, lbp_points=8, lbp_radius=1, grid=(6, 5), pca_components=200,
                 upper_weight=0.6, train_augmentation=True, low_light_augmentation=False,
                 use_lda=True, seed=0):
        self.lbp_points = lbp_points
        self.lbp_radius = lbp_radius
        self.grid = tuple(grid)
        self.pca_components = pca_components
        self.upper_weight = upper_weight
        self.train_augmentation = train_augmentation
        self.low_light_augmentation = low_light_augmentation
        self.use_lda = use_lda
        self.seed = seed

    def _regions(self, images):
        cut = int(round(images.shape[1] * self.UPPER))
        full = np.stack([_describe(im, self.lbp_points, self.lbp_radius, self.grid)
                         for im in images])
        upper_grid = (max(2, self.grid[0] // 2), self.grid[1])
        upper = np.stack([_describe(im[:cut], self.lbp_points, self.lbp_radius, upper_grid)
                          for im in images])
        return full, upper

    def _projector(self, x, labels):
        n_cls = len(np.unique(labels))
        n_pca = min(self.pca_components, x.shape[0] - n_cls, x.shape[1])
        if not self.use_lda:   # PCA blanqueado: generaliza mejor si LDA sobreajusta identidades
            return make_pipeline(StandardScaler(), PCA(n_components=max(n_pca, 2), whiten=True,
                                                       random_state=self.seed)).fit(x)
        pipe = make_pipeline(StandardScaler(),
                             PCA(n_components=max(n_pca, 2), random_state=self.seed),
                             LinearDiscriminantAnalysis())
        return pipe.fit(x, labels)

    def fit(self, images, labels):
        if self.train_augmentation:
            images, labels = augment(images, labels, np.random.default_rng(self.seed),
                                     low_light=self.low_light_augmentation)
        full, upper = self._regions(images)
        self.full_ = self._projector(full, labels)
        self.upper_ = self._projector(upper, labels)
        self.input_shape_ = images.shape[1:]
        return self

    def _embed_parts(self, images):
        full, upper = self._regions(images)
        return _l2(self.full_.transform(full)), _l2(self.upper_.transform(upper))

    def embed(self, images):
        f, u = self._embed_parts(images)
        return np.hstack([np.sqrt(1 - self.upper_weight) * f, np.sqrt(self.upper_weight) * u])

    def score(self, a, b):
        # producto punto del embedding concatenado = fusión ponderada de cosenos
        return np.sum(self.embed(a) * self.embed(b), axis=1)


def build(name: str, cfg: dict):
    seed = cfg["data"]["seed"]
    p = cfg["models"][name]
    if name == "v1_eigenfaces":
        return EigenfacesVerifier(n_components=p["n_components"], seed=seed)
    if name == "v2_lbp_regional":
        return RegionalLBPVerifier(lbp_points=p["lbp_points"], lbp_radius=p["lbp_radius"],
                                   grid=p["grid"], pca_components=p["pca_components"],
                                   upper_weight=p["upper_weight"],
                                   train_augmentation=cfg["occlusion"]["train_augmentation"],
                                   low_light_augmentation=cfg["occlusion"].get(
                                       "low_light_augmentation", False),
                                   use_lda=p.get("use_lda", True),
                                   seed=seed)
    raise ValueError(name)
