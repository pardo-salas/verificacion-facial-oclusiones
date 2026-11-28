"""Etapa de entrenamiento + evaluación + compuertas de calidad + registro.

Uso:  python -m faceverif.train --params params.yaml [--source synthetic]
Código de salida 1 si ningún modelo cumple las compuertas (detiene el pipeline de CD).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time

import joblib
import numpy as np
import yaml

from . import audit, registry
from .data import load_dataset, make_pairs, split_by_identity
from .data_checks import validate_dataset, validate_pairs, validate_splits
from .metrics import summarize, threshold_at_far
from .model import available, build
from .occlusion import CONDITIONS, apply_condition, darken


def git_sha() -> str:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def params_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def evaluate(model, ds, cfg, thr=None, seed_offset=0):
    """Puntajes por condición; si thr es None se calcula el umbral para el FAR objetivo."""
    n = cfg["data"]["pairs_per_condition"]
    seed = cfg["data"]["seed"] + seed_offset
    scores, labels, per_cond = {}, {}, {}
    for k, cond in enumerate(CONDITIONS):
        a, b, y = make_pairs(ds, n, cond, seed + k)
        validate_pairs(y)
        scores[cond], labels[cond] = model.score(a, b), y
    all_s = np.concatenate(list(scores.values()))
    all_y = np.concatenate(list(labels.values()))
    if thr is None:
        thr = threshold_at_far(all_y, all_s, cfg["operating_point"]["target_far"])
    for cond in CONDITIONS:
        per_cond[cond] = summarize(labels[cond], scores[cond], thr)
    overall = summarize(all_y, all_s, thr)
    # robustez: mezcla de condiciones con iluminación baja (no se usa para elegir el umbral)
    rng = np.random.default_rng(seed + 50)
    la, lb, ly = make_pairs(ds, n, "sin_oclusion", seed + 60)
    conds = rng.choice(CONDITIONS, size=len(lb))
    lb = np.stack([darken(apply_condition(im, c, rng), 0.6, rng) for im, c in zip(lb, conds, strict=True)])
    low = summarize(ly, model.score(la, lb), thr)
    overall["eer_compuesto"] = (overall["eer"] + low["eer"]) / 2
    return {"threshold": thr, "overall": overall, "by_condition": per_cond,
            "robustness": {"iluminacion_baja": low}}, scores, labels


def search_v2(cfg, train, val, reports_dir):
    """Búsqueda de hiperparámetros de v2 SÓLO con el conjunto de validación.

    El conjunto de prueba no participa: así la métrica final sigue siendo una estimación
    honesta del desempeño con personas nunca vistas.
    """
    cands = cfg.get("search", {}).get("v2_lbp_regional")
    if not cands:
        return None
    base = cfg["models"]["v2_lbp_regional"]
    small = copy.deepcopy(cfg)
    small["data"]["pairs_per_condition"] = cfg["search"].get("val_pairs_per_condition", 600)
    rows = []
    for k, cand in enumerate(cands):
        params = {**base, **cand}
        trial = copy.deepcopy(cfg)
        trial["models"]["v2_lbp_regional"] = params
        t = time.time()
        model = build("v2_lbp_regional", trial).fit(train.images, train.labels)
        m, _, _ = evaluate(model, val, small, seed_offset=100)
        rows.append({"candidate": k, "params": params, "val_auc": m["overall"]["auc"],
                     "val_eer": m["overall"]["eer"],
                     "val_eer_cubrebocas": m["by_condition"]["cubrebocas"]["eer"],
                     "seconds": time.time() - t})
        print(f"[búsqueda] cand {k}: {cand} -> AUC_val={m['overall']['auc']:.3f} "
              f"EER_val={m['overall']['eer']:.3f} ({rows[-1]['seconds']:.0f}s)", flush=True)
    best = min(rows, key=lambda r: r["val_eer"])
    out = {"candidates": rows, "best_params": best["params"], "best_val_eer": best["val_eer"]}
    with open(os.path.join(reports_dir, "busqueda_v2.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out


def check_gates(metrics: dict, gates: dict) -> list[str]:
    fails = []
    o = metrics["overall"]
    if o["auc"] < gates["min_auc_overall"]:
        fails.append(f"AUC {o['auc']:.3f} < {gates['min_auc_overall']}")
    if o["eer"] > gates["max_eer_overall"]:
        fails.append(f"EER {o['eer']:.3f} > {gates['max_eer_overall']}")
    m = metrics["by_condition"]["cubrebocas"]["eer"]
    if m > gates["max_eer_cubrebocas"]:
        fails.append(f"EER cubrebocas {m:.3f} > {gates['max_eer_cubrebocas']}")
    if o["far"] > gates["max_far_at_threshold"]:
        fails.append(f"FAR {o['far']:.3f} > {gates['max_far_at_threshold']}")
    return fails


def latency_ms(model, ds, n=200):
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ds.images), size=(n, 2))
    a, b = ds.images[idx[:, 0]], ds.images[idx[:, 1]]
    t = time.perf_counter()
    model.score(a, b)
    return (time.perf_counter() - t) * 1000 / n


def save_plots(results: dict, out_dir: str, sample_ds) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    from .occlusion import apply_condition

    for name, r in results.items():
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for cond in CONDITIONS:
            fpr, tpr, _ = roc_curve(r["labels"][cond], r["scores"][cond])
            ax.plot(fpr, tpr, label=f"{cond} (AUC {r['metrics']['by_condition'][cond]['auc']:.2f})")
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set(xlabel="FAR (tasa de falsos aceptados)", ylabel="TAR (tasa de aciertos)",
               title=f"ROC por condición - {name}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"roc_{name}.png"), dpi=130)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / max(len(results), 1)
    xs = np.arange(len(CONDITIONS))
    for k, (name, r) in enumerate(results.items()):
        vals = [r["metrics"]["by_condition"][c]["eer"] for c in CONDITIONS]
        bars = ax.bar(xs + (k - (len(results) - 1) / 2) * width, vals, width, label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(xs, CONDITIONS, fontsize=9)
    ax.set(ylabel="EER (menor es mejor)", title="Comparación de modelos por condición")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "comparacion_eer.png"), dpi=130)
    plt.close(fig)

    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(3, 4, figsize=(7, 6))
    for row in range(3):
        img = sample_ds.images[rng.integers(len(sample_ds.images))]
        for col, cond in enumerate(CONDITIONS):
            axes[row, col].imshow(apply_condition(img, cond, rng), cmap="gray", vmin=0, vmax=1)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(cond, fontsize=8)
    fig.suptitle("Oclusiones sintéticas aplicadas")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "muestras_oclusion.png"), dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--source", choices=["lfw", "synthetic"])
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--registry", default="registry/models.json")
    ap.add_argument("--audit", default="audit/pipeline_audit.jsonl")
    args = ap.parse_args(argv)

    with open(args.params, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.source:
        cfg = copy.deepcopy(cfg)
        cfg["data"]["source"] = args.source
    os.makedirs(args.reports, exist_ok=True)
    os.makedirs(os.path.join(args.artifacts, "models"), exist_ok=True)
    sha = git_sha()
    t0 = time.time()

    print(f"[datos] cargando fuente={cfg['data']['source']}", flush=True)
    ds = load_dataset(cfg)
    dv = validate_dataset(ds)
    train, val, test = split_by_identity(ds, cfg["data"]["test_identity_fraction"], 0.15,
                                         cfg["data"]["seed"])
    dv["splits"] = validate_splits(train, val, test)
    dv["fingerprint"] = ds.fingerprint()
    with open(os.path.join(args.reports, "data_validation.json"), "w", encoding="utf-8") as f:
        json.dump(dv, f, indent=2, ensure_ascii=False)
    print(f"[datos] {dv['n_images']} imágenes, {dv['n_identities']} identidades, "
          f"forma {dv['shape']}, validación={'OK' if dv['passed'] else dv['errors']}", flush=True)
    if not dv["passed"]:
        audit.log_event(args.audit, "data_validation_failed", git_sha=sha, errors=dv["errors"])
        return 1

    search = search_v2(cfg, train, val, args.reports)
    if search:
        cfg["models"]["v2_lbp_regional"] = search["best_params"]
        audit.log_event(args.audit, "hyperparameter_search", git_sha=sha,
                        best_params=search["best_params"], best_val_eer=search["best_val_eer"],
                        n_candidates=len(search["candidates"]))

    results = {}
    for name in cfg["models"]:
        if not available(name, cfg):
            print(f"[modelo] {name}: omitido (falta {cfg['models'][name].get('onnx_path')})", flush=True)
            continue
        ts = time.time()
        model = build(name, cfg).fit(train.images, train.labels)
        val_m, _, _ = evaluate(model, val, cfg, seed_offset=100)
        test_m, scores, labels = evaluate(model, test, cfg, thr=val_m["threshold"], seed_offset=200)
        path = os.path.join(args.artifacts, "models", f"{name}.joblib")
        joblib.dump({"model": model, "threshold": val_m["threshold"], "name": name,
                     "input_shape": list(train.shape)}, path, compress=3)
        test_m["latency_ms_per_pair"] = latency_ms(model, test)
        test_m["model_size_kb"] = os.path.getsize(path) / 1024
        test_m["train_seconds"] = time.time() - ts
        test_m["validation_threshold_far"] = val_m["overall"]["far"]
        test_m["gate_failures"] = check_gates(test_m, cfg["quality_gates"])
        results[name] = {"metrics": test_m, "scores": scores, "labels": labels, "path": path}
        o = test_m["overall"]
        print(f"[modelo] {name}: AUC={o['auc']:.3f} EER={o['eer']:.3f} FAR={o['far']:.3f} "
              f"FRR={o['frr']:.3f} lat={test_m['latency_ms_per_pair']:.2f} ms "
              f"compuertas={'OK' if not test_m['gate_failures'] else test_m['gate_failures']}",
              flush=True)

    save_plots(results, args.reports, test)
    # pares de identidades no vistas para la prueba de humo del contenedor desplegado
    sa, sb, sy = make_pairs(test, 40, "cubrebocas", cfg["data"]["seed"] + 500)
    np.savez_compressed(os.path.join(args.reports, "smoke_pairs.npz"), a=sa, b=sb, y=sy)
    metrics_out = {"git_sha": sha, "params_hash": params_hash(cfg), "data_source": cfg["data"]["source"],
                   "data_fingerprint": dv["fingerprint"],
                   "models": {n: r["metrics"] for n, r in results.items()}}

    reg = registry.load(args.registry)
    champion = registry.current(reg, "production")
    passing = [n for n, r in results.items() if not r["metrics"]["gate_failures"]]
    best = min(passing, key=lambda n: results[n]["metrics"]["overall"]["eer"]) if passing else None
    entries = {}
    for name, r in results.items():
        stage = "candidate" if name == best else "rejected"
        entry = registry.register(args.registry, name, r["path"], r["metrics"], dv["fingerprint"],
                                  cfg["models"][name], sha, stage)
        entries[name] = entry
        audit.log_event(args.audit, "model_registered", version=entry["version"], stage=stage,
                        git_sha=sha, artifact_sha256=entry["artifact_sha256"],
                        eer=r["metrics"]["overall"]["eer"],
                        gate_failures=r["metrics"]["gate_failures"])

    decision = {"selected": None, "reason": "ningún modelo cumple las compuertas de calidad"}
    if best:
        better = registry.is_better(entries[best], champion)
        decision = {
            "selected": entries[best]["version"],
            "model_file": os.path.basename(results[best]["path"]),
            "beats_champion": better,
            "champion": champion["version"] if champion else None,
            "reason": "cumple compuertas y mejora al campeón" if better
            else "cumple compuertas pero no mejora al campeón en producción",
        }
    metrics_out["decision"] = decision
    metrics_out["pipeline_seconds"] = time.time() - t0
    with open(os.path.join(args.reports, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.reports, "decision.json"), "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2, ensure_ascii=False)
    audit.log_event(args.audit, "training_run", git_sha=sha, params_hash=params_hash(cfg),
                    data_fingerprint=dv["fingerprint"], decision=decision)
    print(f"[decisión] {decision}", flush=True)
    return 0 if best else 1


if __name__ == "__main__":
    sys.exit(main())
