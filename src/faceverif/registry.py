"""Registro de modelos ligero y versionado en Git (alternativa sin servidor a MLflow).

`registry/models.json` vive en el repositorio: cada versión queda ligada al commit, al
hash de los datos, a los parámetros y al hash SHA-256 del artefacto binario. El binario
se publica como artefacto/Release de GitHub, no dentro de Git.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone

STAGES = ("candidate", "staging", "production", "rejected", "archived")


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: str) -> dict:
    if not os.path.exists(path):
        return {"models": []}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(reg: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2, ensure_ascii=False)
        f.write("\n")


def next_version(reg: dict, model_name: str) -> str:
    n = sum(1 for m in reg["models"] if m["model_name"] == model_name)
    return f"{model_name}-{n + 1:03d}"


def register(path: str, model_name: str, artifact: str, metrics: dict, data_fingerprint: str,
             params: dict, git_sha: str, stage: str) -> dict:
    assert stage in STAGES
    reg = load(path)
    entry = {
        "version": next_version(reg, model_name),
        "model_name": model_name,
        "stage": stage,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "data_fingerprint": data_fingerprint,
        "params": params,
        "artifact_sha256": file_sha256(artifact),
        "metrics": metrics,
    }
    reg["models"].append(entry)
    save(reg, path)
    return entry


def current(reg: dict, stage: str = "production") -> dict | None:
    cands = [m for m in reg["models"] if m["stage"] == stage]
    return cands[-1] if cands else None


def set_stage(path: str, version: str, stage: str) -> dict:
    assert stage in STAGES
    reg = load(path)
    target = None
    for m in reg["models"]:
        if m["version"] == version:
            target = m
        elif stage in ("staging", "production") and m["stage"] == stage:
            m["stage"] = "archived"
    if target is None:
        raise KeyError(version)
    target["stage"] = stage
    save(reg, path)
    return target


def is_better(challenger: dict, champion: dict | None, key: str = "eer_compuesto") -> bool:
    """Champion/challenger: el retador sólo sustituye al campeón si reduce el EER compuesto
    (promedio del EER con oclusiones y del EER con iluminación baja)."""
    if champion is None:
        return True
    c, k = challenger["metrics"]["overall"], champion["metrics"]["overall"]
    key = key if key in c and key in k else "eer"
    return c[key] < k[key]
