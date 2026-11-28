"""Prueba de punta a punta del pipeline con datos sintéticos (sin red)."""
import json
import os

import yaml

from faceverif import audit, monitor, train


def test_train_and_monitor_end_to_end(tmp_path, cfg):
    params = tmp_path / "params.yaml"
    params.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    rep, art = tmp_path / "reports", tmp_path / "artifacts"
    reg, aud = tmp_path / "registry.json", tmp_path / "audit.jsonl"
    code = train.main(["--params", str(params), "--reports", str(rep), "--artifacts", str(art),
                       "--registry", str(reg), "--audit", str(aud)])
    assert code == 0
    metrics = json.loads((rep / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["models"]) == {"v1_eigenfaces", "v2_lbp_regional"}
    for f in ("roc_v2_lbp_regional.png", "comparacion_eer.png", "muestras_oclusion.png"):
        assert os.path.exists(rep / f)
    selected = metrics["decision"]["model_file"]
    cfg2 = dict(cfg, monitoring=dict(cfg["monitoring"], days=4))
    params.write_text(yaml.safe_dump(cfg2), encoding="utf-8")
    assert monitor.main(["--params", str(params), "--model", str(art / "models" / selected),
                         "--reports", str(rep), "--audit", str(aud), "--per-day", "100"]) == 0
    assert audit.verify_chain(str(aud))[0]
