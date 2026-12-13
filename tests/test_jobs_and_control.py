"""Tests for async jobs, outbox idempotency/DLQ, control plane kill-switch, demo, and repo contracts (F15, F18, F19)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from healthcare_enterprise.cli import cmd_demo
from healthcare_enterprise.config import PlatformConfig
from healthcare_enterprise.gateway import create_gateway_app
from healthcare_enterprise.identity import SYNTHETIC_TOKENS, TENANT_NORTHBRIDGE
from healthcare_enterprise.jobs import EventAndJobProcessor
from healthcare_enterprise.manifest import MANIFEST
from healthcare_enterprise.store import PlatformStore


def test_async_jobs_idempotency_and_outbox_dlq() -> None:
    store = PlatformStore("sqlite:///:memory:")
    proc = EventAndJobProcessor(store, max_retries=2)
    mle = SYNTHETIC_TOKENS["syn-mleng-northbridge"]

    job = proc.submit_job(actor=mle, job_type="embed", input_ref="dataset:v1", idempotency_key="job-k1")
    assert job["status"] == "queued"

    done = proc.execute_job(job["job_id"], lambda j: {"embedded": 12})
    assert done["status"] == "completed"
    assert done["result"] == {"embedded": 12}

    # Failing consumer triggers bounded retry -> DLQ on 2nd attempt
    def always_fail(evt: dict[str, object]) -> None:
        raise RuntimeError("transient downstream failure")

    r1 = proc.consume_outbox(consumer_group="grp-1", handler=always_fail)
    assert r1["failed"] == 1 and r1["dead_lettered"] == 0
    r2 = proc.consume_outbox(consumer_group="grp-1", handler=always_fail)
    assert r2["dead_lettered"] == 1
    assert len(store.list_dead_letters(TENANT_NORTHBRIDGE)) == 1
    store.close()


def test_control_plane_emergency_kill_switch_and_jobs_rest() -> None:
    store = PlatformStore("sqlite:///:memory:")
    app = create_gateway_app(store=store, config=PlatformConfig(database_url="sqlite:///:memory:"))
    client = TestClient(app)

    # Submit and fetch scoped job via REST
    sub = client.post(
        "/v1/jobs",
        json={"job_type": "evaluate", "input_ref": "golden-v1"},
        headers={"Authorization": "Bearer syn-mleng-northbridge", "Idempotency-Key": "j-rest-1"},
    )
    assert sub.status_code == 200
    job_id = sub.json()["job"]["job_id"]
    assert client.get(f"/v1/jobs/{job_id}", headers={"Authorization": "Bearer syn-mleng-northbridge"}).status_code == 200
    # Cross-tenant job read denied
    assert client.get(f"/v1/jobs/{job_id}", headers={"Authorization": "Bearer syn-clinician-southline"}).status_code == 403

    # Emergency disable model -> 503
    dis = client.post(
        "/v1/control/disable",
        json={"scope_type": "model", "scope_id": "local-clinical-synth-v1", "disabled": True, "reason": "incident"},
        headers={"Authorization": "Bearer syn-approver-northbridge"},
    )
    assert dis.status_code == 200
    blocked = client.post(
        "/v1/chat/completions",
        json={"model": "local-clinical-synth-v1", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer syn-clinician-northbridge"},
    )
    assert blocked.status_code == 503
    store.close()


def test_end_to_end_demo_and_manifest_contracts() -> None:
    demo = cmd_demo()
    assert demo["ingest_status"] == "accepted"
    assert demo["cited_rag_status"] == "approved"
    assert demo["unsafe_rag_status"] == "abstained"
    assert demo["review_final_state"] == "rejected"
    assert demo["cross_tenant_http_status"] == 403
    assert demo["failed_gate_blocked"] is True
    assert demo["rollback_restored_version"] == "1.0.0"

    assert len(MANIFEST) == 20
    ids = [m.id for m in MANIFEST]
    assert ids[0] == "F01" and ids[-1] == "F20"

    root = Path(__file__).resolve().parents[1]
    for proto in ("inference.proto", "retrieval.proto", "healthcare.proto", "evaluation.proto", "governance.proto"):
        assert (root / "proto" / proto).exists()
    assert (root / "docker-compose.yml").exists()
    assert (root / "infrastructure" / "helm" / "healthcare-ai" / "Chart.yaml").exists()
    assert (root / "infrastructure" / "terraform" / "aws-eks" / "main.tf").exists()
    assert (root / "services" / "healthcare-workflow-service-java" / "pom.xml").exists()
