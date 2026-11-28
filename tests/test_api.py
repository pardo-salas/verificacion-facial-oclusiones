import base64
import io

import joblib
import numpy as np
import pytest
from PIL import Image

from faceverif.data import split_by_identity
from faceverif.model import build
from faceverif.serve import create_app


def _b64(img):
    buf = io.BytesIO()
    Image.fromarray((img * 255).astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture(scope="module")
def client(tmp_path_factory, synth, cfg):
    d = tmp_path_factory.mktemp("api")
    tr, _, _ = split_by_identity(synth, 0.3, 0.15, seed=0)
    model = build("v2_lbp_regional", cfg).fit(tr.images, tr.labels)
    path = d / "m.joblib"
    joblib.dump({"model": model, "threshold": 0.5, "name": "v2_lbp_regional",
                 "input_shape": list(tr.shape)}, path)
    app = create_app(str(path), str(d / "audit.jsonl"), version="v2_lbp_regional-test")
    app.config["audit_path"] = str(d / "audit.jsonl")
    return app.test_client(), app


def test_health(client):
    c, _ = client
    r = c.get("/health")
    assert r.status_code == 200 and r.json["model_version"] == "v2_lbp_regional-test"


def test_verify_same_person_matches(client, synth):
    c, app = client
    i, j = np.flatnonzero(synth.labels == synth.labels[0])[:2]
    r = c.post("/verify", json={"enrolled": _b64(synth.images[i]), "probe": _b64(synth.images[j]),
                                "request_id": "t1"})
    assert r.status_code == 200
    assert set(r.json) >= {"match", "score", "threshold", "model_version", "latency_ms"}
    log = open(app.config["audit_path"], encoding="utf-8").read()
    assert '"t1"' in log and "enrolled" not in log and "probe" not in log  # sin biometría


def test_verify_rejects_bad_input(client):
    c, _ = client
    assert c.post("/verify", json={"enrolled": "no-es-imagen"}).status_code == 400


def test_metrics_exposed(client):
    c, _ = client
    body = c.get("/metrics").data.decode()
    assert "faceverif_requests_total" in body and "faceverif_errors_total" in body
