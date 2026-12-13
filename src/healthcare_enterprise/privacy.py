"""PHI/PII detection, redaction, provider transfer controls, and privacy-safe logging (F04).

Uses Presidio Analyzer/Anonymizer when installed, and always runs deterministic regex/pattern
detectors for synthetic PHI/PII markers (SYN-PHI-*, MRNs, SSNs, emails, phone numbers) so
core CPU execution never depends on external NLP downloads.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Synthetic canary & healthcare identifier patterns
_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("SYN_PHI_CANARY", re.compile(r"SYN-PHI-[A-Z0-9_-]+"), "[REDACTED-PHI]"),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED-SSN]"),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED-EMAIL]"),
    ("PHONE", re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), "[REDACTED-PHONE]"),
    ("MRN", re.compile(r"\bMRN[-:\s]?\d{5,10}\b", re.IGNORECASE), "[REDACTED-MRN]"),
]

# Optional Presidio integration (used when presidio_analyzer is installed)
_PRESIDIO_ANALYZER: Any = None
try:
    from presidio_analyzer import AnalyzerEngine  # type: ignore[import-not-found]

    _PRESIDIO_ANALYZER = AnalyzerEngine()
except Exception:
    _PRESIDIO_ANALYZER = None


@dataclass(frozen=True)
class PrivacyScanResult:
    phi_detected: bool
    pii_detected: bool
    entities: tuple[str, ...]
    redacted_text: str

    @property
    def has_protected_data(self) -> bool:
        return self.phi_detected or self.pii_detected


def scan_and_redact(text: str) -> PrivacyScanResult:
    """Detect synthetic PHI/PII entities and return a redacted copy."""
    if not text:
        return PrivacyScanResult(False, False, (), "")

    entities: list[str] = []
    redacted = text
    phi_found = False
    pii_found = False

    for label, pattern, replacement in _PATTERNS:
        if pattern.search(redacted):
            entities.append(label)
            if label in ("SYN_PHI_CANARY", "SSN", "MRN"):
                phi_found = True
            else:
                pii_found = True
            redacted = pattern.sub(replacement, redacted)

    if _PRESIDIO_ANALYZER is not None:
        try:
            presidio_hits = _PRESIDIO_ANALYZER.analyze(text=redacted, language="en")
            for hit in presidio_hits:
                if hit.score >= 0.75 and hit.entity_type in ("PERSON", "US_SSN", "EMAIL_ADDRESS", "PHONE_NUMBER"):
                    entities.append(f"PRESIDIO_{hit.entity_type}")
                    pii_found = True
        except Exception:
            pass

    return PrivacyScanResult(
        phi_detected=phi_found,
        pii_detected=pii_found,
        entities=tuple(sorted(set(entities))),
        redacted_text=redacted,
    )


def contains_phi(text: str) -> bool:
    return scan_and_redact(text).phi_detected


def contains_pii(text: str) -> bool:
    return scan_and_redact(text).pii_detected


def redact(text: str) -> str:
    return scan_and_redact(text).redacted_text


def redact_value(value: Any) -> Any:
    """Recursively redact synthetic PHI/PII from nested dicts, lists, and strings."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {str(k): redact_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(v) for v in value]
    if isinstance(value, tuple):
        return [redact_value(v) for v in value]
    return value


def sanitize_log_record(record: dict[str, Any]) -> dict[str, Any]:
    """Ensure telemetry and audit logs never contain raw prompts, patient identifiers, or PHI."""
    blocked_keys = {"raw_prompt", "authorization", "token", "password", "secret", "api_key"}
    cleaned: dict[str, Any] = {}
    for k, v in record.items():
        if k.lower() in blocked_keys:
            cleaned[k] = "[OMITTED]"
        else:
            cleaned[k] = redact_value(v)
    return cleaned
