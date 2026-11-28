"""Bitácora de auditoría append-only con encadenamiento de hashes.

Cada evento guarda el hash del evento anterior; alterar o borrar una línea rompe la cadena
y `verify_chain` lo detecta. Nunca se guardan imágenes ni embeddings (datos biométricos
sensibles según la LFPDPPP): sólo identificadores, puntajes, decisiones y versiones.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone

GENESIS = "0" * 64
_lock = threading.Lock()


def _hash(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _last_hash(path: str) -> str:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return GENESIS
    last = ""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                last = line
    return json.loads(last)["hash"] if last else GENESIS


def log_event(path: str, event_type: str, **payload) -> dict:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with _lock:
        record = {"ts": datetime.now(timezone.utc).isoformat(), "event": event_type,
                  "prev_hash": _last_hash(path), **payload}
        record["hash"] = _hash(record)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def verify_chain(path: str) -> tuple[bool, int]:
    """Devuelve (íntegra, número de eventos verificados)."""
    prev = GENESIS
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            stored = rec.pop("hash")
            if rec["prev_hash"] != prev or _hash(rec) != stored:
                return False, n
            prev = stored
            n += 1
    return True, n
