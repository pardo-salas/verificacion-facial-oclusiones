"""API de inferencia (Flask): /health, /verify, /metrics (formato Prometheus).

Supuesto: las imágenes llegan como rostros ya recortados y alineados (escala de grises o
color, PNG/JPEG en base64). La detección/alineación y la prueba de vida (anti-spoofing)
quedan fuera de este alcance y están documentadas como riesgo.
"""
from __future__ import annotations

import base64
import io
import os
import threading
import time
import uuid

import joblib
import numpy as np
from flask import Flask, jsonify, request
from PIL import Image

from . import audit

BUCKETS = (5, 10, 25, 50, 100, 250, 500, 1000)


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = 0
        self.errors = 0
        self.matches = 0
        self.score_sum = 0.0
        self.latency_sum = 0.0
        self.buckets = [0] * len(BUCKETS)

    def observe(self, latency_ms: float, score: float, match: bool):
        with self.lock:
            self.requests += 1
            self.matches += int(match)
            self.score_sum += score
            self.latency_sum += latency_ms
            for i, b in enumerate(BUCKETS):
                if latency_ms <= b:
                    self.buckets[i] += 1

    def render(self, version: str) -> str:
        lab = f'model_version="{version}"'
        lines = [
            "# TYPE faceverif_requests_total counter", f"faceverif_requests_total{{{lab}}} {self.requests}",
            "# TYPE faceverif_errors_total counter", f"faceverif_errors_total{{{lab}}} {self.errors}",
            "# TYPE faceverif_matches_total counter", f"faceverif_matches_total{{{lab}}} {self.matches}",
            "# TYPE faceverif_score_sum counter", f"faceverif_score_sum{{{lab}}} {self.score_sum:.6f}",
            "# TYPE faceverif_latency_ms histogram",
        ]
        for b, c in zip(BUCKETS, self.buckets, strict=True):
            lines.append(f'faceverif_latency_ms_bucket{{{lab},le="{b}"}} {c}')
        lines += [f'faceverif_latency_ms_bucket{{{lab},le="+Inf"}} {self.requests}',
                  f"faceverif_latency_ms_sum{{{lab}}} {self.latency_sum:.3f}",
                  f"faceverif_latency_ms_count{{{lab}}} {self.requests}"]
        return "\n".join(lines) + "\n"


def decode_image(b64: str, shape) -> np.ndarray:
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("L")
    h, w = shape
    if img.size != (w, h):
        img = img.resize((w, h), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def create_app(model_path: str | None = None, audit_path: str | None = None,
               version: str | None = None) -> Flask:
    model_path = model_path or os.environ.get("MODEL_PATH", "artifacts/models/v2_lbp_regional.joblib")
    audit_path = audit_path or os.environ.get("AUDIT_PATH", "audit/inference_audit.jsonl")
    bundle = joblib.load(model_path)
    model, thr = bundle["model"], float(bundle["threshold"])
    shape = tuple(bundle["input_shape"])
    version = version or os.environ.get("MODEL_VERSION", bundle["name"])
    metrics = Metrics()
    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify(status="ok", model_version=version, threshold=thr)

    @app.post("/verify")
    def verify():
        t = time.perf_counter()
        body = request.get_json(silent=True) or {}
        rid = str(body.get("request_id") or uuid.uuid4())
        try:
            a = decode_image(body["enrolled"], shape)[None]
            b = decode_image(body["probe"], shape)[None]
        except Exception as exc:  # entrada inválida: no se audita contenido, sólo el error
            with metrics.lock:
                metrics.errors += 1
            return jsonify(error=f"entrada inválida: {type(exc).__name__}", request_id=rid), 400
        score = float(model.score(a, b)[0])
        match = score >= thr
        lat = (time.perf_counter() - t) * 1000
        metrics.observe(lat, score, match)
        audit.log_event(audit_path, "verification", request_id=rid, model_version=version,
                        score=round(score, 5), threshold=round(thr, 5), match=match,
                        latency_ms=round(lat, 2), condition_hint=body.get("condition"))
        return jsonify(request_id=rid, match=match, score=score, threshold=thr,
                       model_version=version, latency_ms=lat)

    @app.get("/metrics")
    def prom():
        return metrics.render(version), 200, {"Content-Type": "text/plain; version=0.0.4"}

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
