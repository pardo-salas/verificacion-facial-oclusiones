"""Monitoreo en operación (replay de tráfico simulado de producción).

Simula N días de verificaciones con identidades nunca vistas. A partir del día 8 cambia el
entorno: más personas con cubrebocas y lentes a la vez, y menor iluminación (turno nocturno).
Por día calcula:
  * PSI (Population Stability Index) de los puntajes y del brillo de las sondas vs. referencia
  * Tasa de rechazo, FRR y FAR sobre una muestra etiquetada (revisión manual del 100 % en la
    simulación; en producción real sería una muestra auditada)
  * Alertas según umbrales de params.yaml
Al final propone acciones basadas en los datos (recalibración de umbral / reentrenamiento).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import joblib
import numpy as np
import yaml

from . import audit
from .data import load_dataset, split_by_identity
from .metrics import far_frr, threshold_at_far
from .occlusion import CONDITIONS, apply_condition, darken

REFERENCE_MIX = {c: 0.25 for c in CONDITIONS}


def psi(reference, current, bins: int = 10) -> float:
    reference, current = np.asarray(reference), np.asarray(current)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(reference, edges)[0] / len(reference)
    c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def day_profile(day: int, days: int):
    """Mezcla de condiciones y factor de iluminación por día."""
    if day <= days // 2:
        return REFERENCE_MIX, 1.0
    k = (day - days // 2) / (days - days // 2)       # 0 -> 1 en la segunda mitad
    mix = {"sin_oclusion": 0.25 - 0.15 * k, "cubrebocas": 0.25, "lentes": 0.25 - 0.10 * k,
           "cubrebocas_y_lentes": 0.25 + 0.25 * k}
    return mix, 1.0 - 0.45 * k


def simulate_day(model, ds, mix, light, n, rng):
    by_id = {lab: np.flatnonzero(ds.labels == lab) for lab in np.unique(ds.labels)}
    multi = [lab for lab, idx in by_id.items() if len(idx) >= 2]
    conds = rng.choice(list(mix), size=n, p=np.array(list(mix.values())) / sum(mix.values()))
    a_idx, b_imgs, y = [], [], []
    for k in range(n):
        if k % 2 == 0:
            lab = multi[rng.integers(len(multi))]
            i, j = rng.choice(by_id[lab], size=2, replace=False)
            y.append(1)
        else:
            i = rng.integers(len(ds.labels))
            j = rng.choice(np.flatnonzero(ds.labels != ds.labels[i]))
            y.append(0)
        probe = apply_condition(ds.images[j], conds[k], rng)
        probe = darken(probe, light, rng)
        a_idx.append(i)
        b_imgs.append(probe)
    b = np.stack(b_imgs)
    return model.score(ds.images[a_idx], b), np.asarray(y), b.reshape(n, -1).mean(axis=1), conds


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--model", default="artifacts/models/v2_lbp_regional.joblib")
    ap.add_argument("--source", choices=["lfw", "synthetic"])
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--audit", default="audit/pipeline_audit.jsonl")
    ap.add_argument("--per-day", type=int, default=600)
    args = ap.parse_args(argv)

    with open(args.params, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.source:
        cfg["data"]["source"] = args.source
    mon = cfg["monitoring"]
    bundle = joblib.load(args.model)
    model, thr = bundle["model"], float(bundle["threshold"])
    ds = load_dataset(cfg)
    _, _, test = split_by_identity(ds, cfg["data"]["test_identity_fraction"], 0.15, cfg["data"]["seed"])
    rng = np.random.default_rng(cfg["data"]["seed"] + 999)

    ref_s, ref_y, ref_b, _ = simulate_day(model, test, REFERENCE_MIX, 1.0, args.per_day * 2, rng)
    _, ref_frr = far_frr(ref_y, ref_s, thr)
    frr_limit = ref_frr + mon["frr_alert_delta"]   # alerta relativa a la línea base, no absoluta
    days, all_s, all_y = [], [], []
    for d in range(1, mon["days"] + 1):
        mix, light = day_profile(d, mon["days"])
        s, y, bright, conds = simulate_day(model, test, mix, light, args.per_day, rng)
        far, frr = far_frr(y, s, thr)
        p_score, p_bright = psi(ref_s, s), psi(ref_b, bright)
        status = "ok"
        if p_score > mon["psi_alert"] or p_bright > mon["psi_alert"] or frr > frr_limit:
            status = "alerta"
        elif p_score > mon["psi_warning"] or p_bright > mon["psi_warning"]:
            status = "advertencia"
        days.append({"day": d, "light_factor": round(light, 3),
                     "mix": {k: round(v, 3) for k, v in mix.items()},
                     "psi_score": p_score, "psi_brightness": p_bright,
                     "rejection_rate": float(np.mean(s < thr)), "far": far, "frr": frr,
                     "status": status})
        all_s.append(s)
        all_y.append(y)
        print(f"[monitoreo] día {d:02d} luz={light:.2f} PSI_puntaje={p_score:.3f} "
              f"PSI_brillo={p_bright:.3f} FAR={far:.3f} FRR={frr:.3f} -> {status}", flush=True)

    drift_s = np.concatenate(all_s[mon["days"] // 2:])
    drift_y = np.concatenate(all_y[mon["days"] // 2:])
    recal_thr = threshold_at_far(drift_y, drift_s, cfg["operating_point"]["target_far"])
    far_now, frr_now = far_frr(drift_y, drift_s, thr)
    far_new, frr_new = far_frr(drift_y, drift_s, recal_thr)
    alerts = [d["day"] for d in days if d["status"] == "alerta"]
    actions = []
    if alerts:
        if frr_new < frr_now and far_new <= cfg["quality_gates"]["max_far_at_threshold"]:
            actions.append("recalibrar umbral con datos del periodo con deriva")
        if frr_now > frr_limit:
            actions.append("reentrenar con aumento de iluminación baja y más ejemplos con "
                           "cubrebocas+lentes")
        actions.append("revisar muestra de rechazos con el equipo de operación")
    report = {"model": bundle["name"], "threshold": thr, "reference_frr": ref_frr,
              "frr_alert_limit": frr_limit, "days": days, "alert_days": alerts,
              "drift_period": {"current_threshold": {"thr": thr, "far": far_now, "frr": frr_now},
                               "recalibrated": {"thr": recal_thr, "far": far_new, "frr": frr_new}},
              "recommended_actions": actions}
    os.makedirs(args.reports, exist_ok=True)
    with open(os.path.join(args.reports, "monitoring.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    _plot(days, mon, frr_limit, os.path.join(args.reports, "monitoreo.png"))
    audit.log_event(args.audit, "monitoring_run", model=bundle["name"], alert_days=alerts,
                    actions=actions)
    print(f"[monitoreo] días con alerta: {alerts}; acciones: {actions}", flush=True)
    with open(os.path.join(args.reports, "monitoring_alert.txt"), "w", encoding="utf-8") as f:
        f.write("1" if alerts else "0")
    return 0


def _plot(days, mon, frr_limit, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [d["day"] for d in days]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
    a1.plot(x, [d["psi_score"] for d in days], "o-", label="PSI puntajes")
    a1.plot(x, [d["psi_brightness"] for d in days], "s-", label="PSI brillo")
    a1.axhline(mon["psi_alert"], color="r", ls="--", lw=1, label="umbral alerta")
    a1.axhline(mon["psi_warning"], color="orange", ls=":", lw=1, label="umbral advertencia")
    a1.set(ylabel="PSI", title="Deriva de datos en operación simulada")
    a1.legend(fontsize=8)
    a2.plot(x, [d["frr"] for d in days], "o-", label="FRR")
    a2.plot(x, [d["far"] for d in days], "s-", label="FAR")
    a2.axhline(frr_limit, color="r", ls="--", lw=1, label="límite FRR (línea base + delta)")
    a2.set(xlabel="Día", ylabel="Tasa", title="Desempeño diario con umbral de operación")
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
