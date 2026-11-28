"""Prueba de humo + carga ligera contra el contenedor desplegado.

Uso: python scripts/smoke_test.py --url http://localhost:8080 --pairs reports/smoke_pairs.npz
Falla (código 1) si el servicio no responde, si la latencia p95 supera el límite o si los
pares genuinos no puntúan, en promedio, más alto que los impostores.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
import urllib.request

import numpy as np
from PIL import Image


def b64(img):
    buf = io.BytesIO()
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def call(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        body = r.read().decode()
    return json.loads(body) if body.startswith("{") else body


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--pairs", default="reports/smoke_pairs.npz")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-p95-ms", type=float, default=300)
    ap.add_argument("--out", default="reports/smoke.json")
    args = ap.parse_args()

    for _ in range(30):
        try:
            health = call(f"{args.url}/health")
            break
        except Exception:
            time.sleep(1)
    else:
        print("el servicio no respondió /health")
        return 1
    print("health:", health)

    d = np.load(args.pairs)
    lat, gen, imp = [], [], []
    for r in range(args.rounds):
        for k, (a, b, y) in enumerate(zip(d["a"], d["b"], d["y"], strict=True)):
            t = time.perf_counter()
            res = call(f"{args.url}/verify", {"enrolled": b64(a), "probe": b64(b),
                                             "request_id": f"smoke-{r}-{k}", "condition": "cubrebocas"})
            lat.append((time.perf_counter() - t) * 1000)
            (gen if y == 1 else imp).append(res["score"])
    metrics_txt = call(f"{args.url}/metrics")
    report = {
        "health": health, "requests": len(lat),
        "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                       "max": float(np.max(lat))},
        "mean_score_genuine": float(np.mean(gen)), "mean_score_impostor": float(np.mean(imp)),
        "metrics_endpoint_ok": "faceverif_requests_total" in metrics_txt,
    }
    ok = (report["latency_ms"]["p95"] <= args.max_p95_ms
          and report["mean_score_genuine"] > report["mean_score_impostor"]
          and report["metrics_endpoint_ok"])
    report["passed"] = ok
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
