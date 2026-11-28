import json

from faceverif import audit, registry


def test_audit_chain_detects_tampering(tmp_path):
    p = str(tmp_path / "a.jsonl")
    for i in range(5):
        audit.log_event(p, "verification", request_id=str(i), score=0.5, match=True)
    assert audit.verify_chain(p) == (True, 5)
    lines = open(p, encoding="utf-8").read().splitlines()
    rec = json.loads(lines[2])
    rec["match"] = False                     # alguien altera una decisión
    lines[2] = json.dumps(rec)
    open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    ok, n = audit.verify_chain(p)
    assert not ok and n == 2


def test_registry_lifecycle(tmp_path):
    reg = str(tmp_path / "models.json")
    art = tmp_path / "m.bin"
    art.write_bytes(b"modelo")
    m1 = {"overall": {"eer": 0.20}}
    m2 = {"overall": {"eer": 0.15}}
    e1 = registry.register(reg, "v2", str(art), m1, "fp", {}, "sha1", "candidate")
    registry.set_stage(reg, e1["version"], "production")
    e2 = registry.register(reg, "v2", str(art), m2, "fp", {}, "sha2", "candidate")
    champ = registry.current(registry.load(reg))
    assert champ["version"] == "v2-001"
    assert registry.is_better(e2, champ)
    registry.set_stage(reg, e2["version"], "production")
    stages = {m["version"]: m["stage"] for m in registry.load(reg)["models"]}
    assert stages == {"v2-001": "archived", "v2-002": "production"}
    assert e1["artifact_sha256"] == registry.file_sha256(str(art))
