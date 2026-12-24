"""Append-only Zero-PII JSONL audit logger aligned with FHIR AuditEvent / Provenance."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from src.core.schemas import AssessmentResult

DEFAULT_AUDIT_LOG_PATH = "logs/audit_events.jsonl"


def pseudonymize_id(raw_id: str | None, salt: str = "cdss-v2") -> str:
    """Return a deterministic 16-char SHA-256 pseudonym so raw IDs/PII never touch logs."""
    if not raw_id:
        return "anonymous"
    payload = f"{salt}:{raw_id.strip()}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


class AuditLogger:
    """Append-only JSONL audit trail (FHIR AuditEvent + Provenance shaped, zero PII)."""

    def __init__(self, log_path: Path | str | None = None) -> None:
        resolved = log_path or os.getenv("CDSS_AUDIT_LOG_PATH", DEFAULT_AUDIT_LOG_PATH)
        self.log_path = Path(resolved)

    def _append(self, record: dict[str, Any]) -> dict[str, Any]:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def log_assessment(
        self,
        result: AssessmentResult,
        *,
        subject_id: str | None = None,
    ) -> dict[str, Any]:
        """Log a completed assessment event with model/RAG provenance and zero PII."""
        advisory = result.advisory or {}
        warning_codes = [w.code for w in (*result.gate_decision.warnings, *result.ood_warnings)]
        record = {
            "resourceType": "AuditEvent",
            "event_type": "cdss_assessment",
            "recorded_utc": datetime.now(UTC).isoformat(),
            "assessment_id": result.assessment_id,
            "subject_pseudonym": pseudonymize_id(subject_id),
            "tier": result.tier,
            "gate_status": result.gate_decision.status,
            "eligible": result.gate_decision.eligible,
            "baseline_engines": sorted(
                {f"{e.engine}:{e.variant}" for e in result.baseline_estimates if e.applicable}
            ),
            "ml_fatal_risk_pct": result.ml_fatal_risk.risk_pct if result.ml_fatal_risk else None,
            "ml_model_version": result.ml_fatal_risk.model_version if result.ml_fatal_risk else None,
            "advisory_source": advisory.get("source"),
            "advisory_model": advisory.get("model_name"),
            "citations_verified": advisory.get("citations_verified"),
            "rag_chunk_ids": advisory.get("retrieved_chunk_ids", []),
            "prompt_hash": advisory.get("prompt_hash", ""),
            "contraindication_flags": advisory.get("contraindication_flags", []),
            "warning_codes": warning_codes,
        }
        return self._append(record)

    def log_clinician_decision(
        self,
        *,
        assessment_id: str,
        clinician_id: str,
        decision: Literal["confirmed", "overridden"],
        override_reason: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Log HITL clinician confirmation or override without persisting raw clinician identifiers."""
        record = {
            "resourceType": "AuditEvent",
            "event_type": "hitl_clinician_decision",
            "recorded_utc": datetime.now(UTC).isoformat(),
            "assessment_id": assessment_id,
            "clinician_pseudonym": pseudonymize_id(clinician_id, salt="cdss-v2-hcp"),
            "decision": decision,
            "override_reason": override_reason,
            "notes": notes,
        }
        return self._append(record)
