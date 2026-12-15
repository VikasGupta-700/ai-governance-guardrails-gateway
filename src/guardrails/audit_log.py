"""Tamper-evident ISO/IEC 42001 AIMS audit logger with hash chaining."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class AuditRecord:
    timestamp_utc: str
    tenant_id: str
    risk_tier: str
    decision: str
    injection_probability: float
    pii_entities_detected: Dict[str, int]
    prev_hash: str
    record_hash: str


class ImmutableAuditLog:
    """In-memory / JSONL-exportable hash-chained audit trail for AI governance."""

    def __init__(self) -> None:
        self._records: List[AuditRecord] = []
        self._last_hash = "0" * 64

    def append(
        self,
        tenant_id: str,
        risk_tier: str,
        decision: str,
        injection_probability: float,
        pii_entities_detected: Dict[str, int],
    ) -> AuditRecord:
        ts = datetime.now(timezone.utc).isoformat()
        payload: Dict[str, Any] = {
            "timestamp_utc": ts,
            "tenant_id": tenant_id,
            "risk_tier": risk_tier,
            "decision": decision,
            "injection_probability": injection_probability,
            "pii_entities_detected": pii_entities_detected,
            "prev_hash": self._last_hash,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        record = AuditRecord(**payload, record_hash=digest)
        self._records.append(record)
        self._last_hash = digest
        return record

    def verify_chain(self) -> bool:
        prev = "0" * 64
        for rec in self._records:
            if rec.prev_hash != prev:
                return False
            d = asdict(rec)
            expected_hash = d.pop("record_hash")
            computed = hashlib.sha256(json.dumps(d, sort_keys=True).encode("utf-8")).hexdigest()
            if computed != expected_hash:
                return False
            prev = expected_hash
        return True

    @property
    def records(self) -> List[AuditRecord]:
        return list(self._records)

    def export_jsonl(self, path: Path) -> int:
        """Write all audit records to a JSONL file and return record count."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for rec in self._records:
                f.write(json.dumps(asdict(rec), sort_keys=True) + "\n")
        return len(self._records)

    @classmethod
    def load_and_verify_jsonl(cls, path: Path) -> bool:
        """Reload an exported JSONL audit log and verify its SHA-256 hash chain."""
        log = cls()
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            log._records.append(AuditRecord(**json.loads(line)))
        return log.verify_chain()
