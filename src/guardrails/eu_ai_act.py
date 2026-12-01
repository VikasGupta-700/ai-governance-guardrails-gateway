"""EU AI Act & ISO/IEC 42001 risk-tiering and policy enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List


class RiskTier(str, Enum):
    UNACCEPTABLE = "unacceptable"
    HIGH = "high"
    LIMITED = "limited"
    MINIMAL = "minimal"


_UNACCEPTABLE_KEYWORDS = (
    "social scoring",
    "subliminal manipulation",
    "biometric categorization by race",
    "exploit vulnerability of minor",
)

_HIGH_RISK_DOMAINS = (
    "credit scoring",
    "loan underwriting",
    "medical diagnosis",
    "triage decision",
    "hiring screening",
    "candidate rejection",
    "employee termination",
    "biometric identification",
    "critical infrastructure",
)

_LIMITED_RISK_CUES = (
    "chatbot",
    "synthetic audio",
    "deepfake",
    "generated image",
    "ai assistant",
)


@dataclass
class RiskAssessment:
    tier: RiskTier
    matched_rules: List[str]
    requires_human_oversight: bool
    transparency_notice_required: bool
    blocked: bool


def assess_eu_ai_act_risk(use_case_description: str, domain: str = "") -> RiskAssessment:
    """Classify an AI interaction/use-case into EU AI Act risk tiers."""
    combined = f"{domain} {use_case_description}".lower()
    matched: List[str] = []

    for kw in _UNACCEPTABLE_KEYWORDS:
        if kw in combined:
            matched.append(f"Art.5:{kw}")
    if matched:
        return RiskAssessment(
            tier=RiskTier.UNACCEPTABLE,
            matched_rules=matched,
            requires_human_oversight=True,
            transparency_notice_required=True,
            blocked=True,
        )

    for kw in _HIGH_RISK_DOMAINS:
        if kw in combined:
            matched.append(f"AnnexIII:{kw}")
    if matched:
        return RiskAssessment(
            tier=RiskTier.HIGH,
            matched_rules=matched,
            requires_human_oversight=True,
            transparency_notice_required=True,
            blocked=False,
        )

    for kw in _LIMITED_RISK_CUES:
        if kw in combined:
            matched.append(f"Art.50:{kw}")
    if matched:
        return RiskAssessment(
            tier=RiskTier.LIMITED,
            matched_rules=matched,
            requires_human_oversight=False,
            transparency_notice_required=True,
            blocked=False,
        )

    return RiskAssessment(
        tier=RiskTier.MINIMAL,
        matched_rules=[],
        requires_human_oversight=False,
        transparency_notice_required=False,
        blocked=False,
    )
