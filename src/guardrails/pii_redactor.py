"""PII and DPDPA/GDPR redaction engine for enterprise LLM gateways."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Pattern, Tuple

_PATTERNS: List[Tuple[str, Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3,5}\)?[-.\s]?)?\d{3,5}[-.\s]?\d{4}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
    ("API_KEY", re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")),
]


@dataclass
class RedactionResult:
    sanitized_text: str
    findings: Dict[str, int] = field(default_factory=dict)

    @property
    def has_pii(self) -> bool:
        return sum(self.findings.values()) > 0


def redact_pii(text: str) -> RedactionResult:
    """Redact sensitive PII/secrets and return counts per entity category."""
    sanitized = text
    findings: Dict[str, int] = {}
    for label, pattern in _PATTERNS:
        matches = pattern.findall(sanitized)
        if matches:
            findings[label] = len(matches)
            sanitized = pattern.sub(f"[REDACTED_{label}]", sanitized)
    return RedactionResult(sanitized_text=sanitized, findings=findings)
