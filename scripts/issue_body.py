"""Genera el cuerpo del issue de alerta a partir de reports/monitoring.json."""
import json
import sys

r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "reports/monitoring.json", encoding="utf-8"))
dp = r["drift_period"]
print(f"Modelo `{r['model']}` con umbral {r['threshold']:.4f}.\n")
print(f"Días con alerta: {r['alert_days']}\n")
print(f"Periodo con deriva, umbral actual: FAR {dp['current_threshold']['far']:.3f}, "
      f"FRR {dp['current_threshold']['frr']:.3f}")
print(f"Umbral recalibrado: FAR {dp['recalibrated']['far']:.3f}, FRR {dp['recalibrated']['frr']:.3f}\n")
print("Acciones recomendadas:")
for a in r["recommended_actions"]:
    print(f"- {a}")
