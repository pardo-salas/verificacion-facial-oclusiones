"""Promoción GitOps: escribe el estado deseado del ambiente en deploy/environments/<env>.yaml.

El despliegue no se hace "a mano": se cambia el manifiesto en Git y el ambiente se
reconcilia contra él (en este proyecto, el job de despliegue lee el manifiesto). Así, cada
despliegue tiene autor, commit, revisión y se revierte con `git revert`.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

import yaml

from . import audit, registry


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["staging", "production"], required=True)
    ap.add_argument("--decision", default="reports/decision.json")
    ap.add_argument("--version", help="versión a promover (por defecto la candidata de decision.json)")
    ap.add_argument("--image", default="")
    ap.add_argument("--registry", default="registry/models.json")
    ap.add_argument("--audit", default="audit/pipeline_audit.jsonl")
    ap.add_argument("--actor", default="pipeline")
    args = ap.parse_args(argv)

    version = args.version
    if not version:
        with open(args.decision, encoding="utf-8") as f:
            decision = json.load(f)
        if not decision.get("selected") or not decision.get("beats_champion"):
            print(f"[promoción] sin cambios: {decision.get('reason')}")
            audit.log_event(args.audit, "promotion_skipped", env=args.env, reason=decision.get("reason"))
            return 0
        version = decision["selected"]

    entry = registry.set_stage(args.registry, version, args.env)
    manifest = {
        "environment": args.env,
        "model_version": entry["version"],
        "model_name": entry["model_name"],
        "model_file": f"{entry['model_name']}.joblib",
        "model_sha256": entry["artifact_sha256"],
        "threshold_source": "validación (FAR objetivo)",
        "image": args.image,
        "git_sha": entry["git_sha"],
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "promoted_by": args.actor,
        "metrics": {k: round(v, 4) for k, v in entry["metrics"]["overall"].items()
                    if isinstance(v, float)},
    }
    path = f"deploy/environments/{args.env}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Estado deseado del ambiente (GitOps). Generado por el pipeline; no editar a mano.\n")
        yaml.safe_dump(manifest, f, allow_unicode=True, sort_keys=False)
    audit.log_event(args.audit, "promotion", env=args.env, version=entry["version"],
                    sha256=entry["artifact_sha256"], actor=args.actor)
    print(f"[promoción] {entry['version']} -> {args.env} ({path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
