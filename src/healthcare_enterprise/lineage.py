"""OpenLineage-compliant dataset and model lineage event emitter (Phase 4: item 37)."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def emit_openlineage_event(
    *,
    job_name: str,
    event_type: str,
    inputs: list[dict[str, Any]],
    outputs: list[dict[str, Any]],
    run_id: str | None = None,
    output_dir: str | Path = "governance/lineage",
) -> dict[str, Any]:
    """Emit an OpenLineage v2 RunEvent JSON artifact for reproducible dataset/model provenance."""
    event: dict[str, Any] = {
        "eventType": event_type,
        "eventTime": datetime.now(UTC).isoformat(),
        "run": {"runId": run_id or str(uuid.uuid4())},
        "job": {"namespace": "healthcare-enterprise-ai-ml-platform", "name": job_name},
        "inputs": inputs,
        "outputs": outputs,
        "producer": "https://github.com/JatinF/healthcare-enterprise-ai-ml-platform",
        "schemaURL": "https://openlineage.io/spec/2-0-2/OpenLineage.json#/$defs/RunEvent",
    }
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{job_name}_{event['run']['runId'][:8]}.json"
    out_file.write_text(json.dumps(event, indent=2), encoding="utf-8")
    return event
