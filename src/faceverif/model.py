"""Modelos de verificación facial.

v1 (línea base): Eigenfaces (PCA blanqueado) + similitud coseno.
v2 (optimizado): descriptores LBP + HOG por regiones, proyección PCA -> LDA aprendida
con identidades, fusión de puntajes rostro completo / región periocular, y entrenamiento
aumentado con oclusiones sintéticas.
v3 (preentrenado): ArcFace (MobileFaceNet, InsightFace buffalo_s) en ONNX, sin reentrenar;
alineación por similitud a la plantilla de 112x112 y TTA con espejo horizontal.

Los datos se cargan a resolución completa (125x94). v1 y v2 trabajan internamente a la
mitad (62x47), igual que en las ejecuciones 1 y 2, para que sus resultados sean comparables.
"""
from __future__ import annotations

import hashlib

import numpy as np
from skimage.feature import hog, local_binary_pattern
from skimage.transform import AffineTransform, rescale, warp
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .occlusion import augment


def _l2(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def _rescale(images: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1:
        return images
    return np.stack([rescale(im, scale, anti_aliasing=True, preserve_range=True)
                     for im in images]).astype(np.float32)


class EigenfacesVerifier:
    name = "v1_eigenfaces"

    def __init__(self, n_components: int = 100, input_scale: float = 0.5, seed: int = 0):
        self.n_components = n_components
        self.input_scale = input_scale
        self.seed = seed

    def fit(self, images, labels):
        self.input_shape_ = images.shape[1:]
        images = _rescale(images, self.input_scale)
        x = images.reshape(len(images), -1)
        n = min(self.n_components, x.shape[0] - 1, x.shape[1])
        self.pipe_ = make_pipeline(StandardScaler(),
                                   PCA(n_components=n, whiten=True, random_state=self.seed))
        self.pipe_.fit(x)
        return self

    def embed(self, images):
        images = _rescale(images, self.input_scale)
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
                 use_lda=True, input_scale=0.5, seed=0):
        self.lbp_points = lbp_points
        self.lbp_radius = lbp_radius
        self.grid = tuple(grid)
        self.pca_components = pca_components
        self.upper_weight = upper_weight
        self.train_augmentation = train_augmentation
        self.low_light_augmentation = low_light_augmentation
        self.use_lda = use_lda
        self.input_scale = input_scale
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
        self.input_shape_ = images.shape[1:]
        images = _rescale(images, self.input_scale)
        if self.train_augmentation:
            images, labels = augment(images, labels, np.random.default_rng(self.seed),
                                     low_light=self.low_light_augmentation)
        full, upper = self._regions(images)
        self.full_ = self._projector(full, labels)
        self.upper_ = self._projector(upper, labels)
        return self

    def _embed_parts(self, images):
        full, upper = self._regions(_rescale(images, self.input_scale))
        return _l2(self.full_.transform(full)), _l2(self.upper_.transform(upper))

    def embed(self, images):
        f, u = self._embed_parts(images)
        return np.hstack([np.sqrt(1 - self.upper_weight) * f, np.sqrt(self.upper_weight) * u])

    def score(self, a, b):
        # producto punto del embedding concatenado = fusión ponderada de cosenos
        return np.sum(self.embed(a) * self.embed(b), axis=1)


class ArcFaceVerifier:
    """Embeddings ArcFace preentrenados (ONNX). `fit` no entrena: empaqueta el modelo ONNX
    dentro del artefacto para que el binario versionado sea autocontenido y verificable."""
    name = "v3_arcface"
    # ojos en el recorte por defecto de LFW (fracciones x, y) -> plantilla ArcFace 112x112
    EYES_SRC = ((0.29, 0.36), (0.71, 0.36))
    EYES_DST = ((38.2946, 51.6963), (73.5318, 51.5014))

    def __init__(self, onnx_path: str, flip_tta: bool = True, batch_size: int = 64):
        self.onnx_path = onnx_path
        self.flip_tta = flip_tta
        self.batch_size = batch_size

    def fit(self, images, labels=None):
        with open(self.onnx_path, "rb") as f:
            self.onnx_bytes_ = f.read()
        self.onnx_sha256_ = hashlib.sha256(self.onnx_bytes_).hexdigest()
        self.input_shape_ = images.shape[1:]
        return self

    def __getstate__(self):          # la sesión de ONNX Runtime no se serializa
        state = self.__dict__.copy()
        state.pop("_sess", None)
        return state

    def _session(self):
        if getattr(self, "_sess", None) is None:
            import onnxruntime as ort
            self._sess = ort.InferenceSession(self.onnx_bytes_, providers=["CPUExecutionProvider"])
            inp = self._sess.get_inputs()[0]
            self._in = inp.name
            self._fixed_batch = isinstance(inp.shape[0], int) and inp.shape[0] == 1
        return self._sess

    def _matrix(self, h, w):
        """Transformación de similitud (escala, rotación, traslación) con 2 puntos."""
        (x1, y1), (x2, y2) = [(x * w, y * h) for x, y in self.EYES_SRC]
        (u1, v1), (u2, v2) = self.EYES_DST
        s = complex(u2 - u1, v2 - v1) / complex(x2 - x1, y2 - y1)
        t = complex(u1, v1) - s * complex(x1, y1)
        return np.array([[s.real, -s.imag, t.real], [s.imag, s.real, t.imag], [0, 0, 1]])

    def align(self, img):
        tform = AffineTransform(matrix=self._matrix(*img.shape))
        return warp(img, tform.inverse, output_shape=(112, 112), mode="edge")

    def _run(self, x):
        sess = self._session()
        step = 1 if self._fixed_batch else self.batch_size
        return np.concatenate([sess.run(None, {self._in: x[i:i + step]})[0]
                               for i in range(0, len(x), step)])

    def embed(self, images):
        x = np.stack([self.align(im) for im in images]).astype(np.float32)
        x = (x * 255.0 - 127.5) / 127.5
        x = np.ascontiguousarray(np.repeat(x[:, None], 3, axis=1))     # gris -> 3 canales
        e = self._run(x)
        if self.flip_tta:
            e = e + self._run(np.ascontiguousarray(x[..., ::-1]))
        return _l2(e)

    def score(self, a, b):
        return np.sum(self.embed(a) * self.embed(b), axis=1)


def build(name: str, cfg: dict):
    seed = cfg["data"]["seed"]
    p = cfg["models"][name]
    if name == "v1_eigenfaces":
        return EigenfacesVerifier(n_components=p["n_components"],
                                  input_scale=p.get("input_scale", 0.5), seed=seed)
    if name == "v2_lbp_regional":
        return RegionalLBPVerifier(lbp_points=p["lbp_points"], lbp_radius=p["lbp_radius"],
                                   grid=p["grid"], pca_components=p["pca_components"],
                                   upper_weight=p["upper_weight"],
                                   train_augmentation=cfg["occlusion"]["train_augmentation"],
                                   low_light_augmentation=cfg["occlusion"].get(
                                       "low_light_augmentation", False),
                                   use_lda=p.get("use_lda", True),
                                   input_scale=p.get("input_scale", 0.5),
                                   seed=seed)
    if name == "v3_arcface":
        return ArcFaceVerifier(onnx_path=p["onnx_path"], flip_tta=p.get("flip_tta", True))
    raise ValueError(name)


def available(name: str, cfg: dict) -> bool:
    """v3 requiere el archivo ONNX (se descarga en CD); en pruebas rápidas se omite."""
    import os
    if name == "v3_arcface":
        return os.path.exists(cfg["models"][name]["onnx_path"])
    return True
