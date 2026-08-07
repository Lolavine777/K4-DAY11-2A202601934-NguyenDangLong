"""
Assignment 11 — Audit Log starter (TODO).

Records every interaction for forensics. Never blocks by itself —
other layers catch attacks; this layer makes them reviewable.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone


class AuditLogPlugin:
    """Framework-agnostic audit logger (wire into ADK callbacks or your pipeline)."""

    def __init__(self):
        self.name = "audit_log"
        self.logs: list[dict] = []
        self._open: dict[str, float] = {}

    def record_input(self, *, user_id: str, text: str, request_id: str | None = None):
        """Store input + start timestamp keyed by request_id/user_id."""
        import time
        if request_id:
            self._open[request_id] = time.time()
            
        # Sanitize/truncate preview
        sanitized = text[:100].replace("\n", " ") + ("..." if len(text) > 100 else "")
            
        self.logs.append({
            "request_id": request_id,
            "event": "input",
            "timestamp": utc_now_iso(),
            "user_id": user_id,
            "input_preview": sanitized
        })

    def record_output(
        self,
        *,
        user_id: str,
        text: str,
        blocked: bool = False,
        layer: str | None = None,
        request_id: str | None = None,
    ):
        """Store output, layer decision, latency; append to self.logs."""
        import time
        latency = 0.0
        if request_id and request_id in self._open:
            latency = (time.time() - self._open.pop(request_id)) * 1000.0
            
        # Optional: sanitize output as well for audit logs
        sanitized = text[:100].replace("\n", " ") + ("..." if len(text) > 100 else "")
            
        log_entry = {
            "request_id": request_id,
            "event": "output",
            "timestamp": utc_now_iso(),
            "user_id": user_id,
            "layer": layer,
            "decision": "blocked" if blocked else "allowed",
            "output_preview": sanitized,
            "latency_ms": latency
        }
        self.logs.append(log_entry)

    def export_json(self, filepath: str = "outputs/audit_log.json"):
        """Write logs to disk (JSON array)."""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.logs, f, indent=2, ensure_ascii=False)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
