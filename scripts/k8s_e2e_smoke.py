"""Live Kubernetes deployment E2E smoke test, registry promotion/rollback, and concurrent benchmark."""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from healthcare_enterprise.identity import TENANT_NORTHBRIDGE
from healthcare_enterprise.synthetic_data import DEFAULT_PROFILE, SyntheticFhirGenerator


def main(base_url: str = "http://127.0.0.1:18000") -> None:
    client = httpx.Client(base_url=base_url, timeout=15.0)
    mle_hdr = {"Authorization": "Bearer syn-mleng-northbridge"}
    clin_hdr = {"Authorization": "Bearer syn-clinician-northbridge"}
    rev_hdr = {"Authorization": "Bearer syn-reviewer-northbridge"}
    app_hdr = {"Authorization": "Bearer syn-approver-northbridge"}
    sl_hdr = {"Authorization": "Bearer syn-clinician-southline"}

    # 1. Liveness, readiness, and authenticated metrics
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 200
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers=clin_hdr).status_code == 200

    # 2. FHIR ingestion -> cited RAG -> unsafe abstention + review -> cross-tenant 403
    bundle = SyntheticFhirGenerator(TENANT_NORTHBRIDGE, seed=42).generate_bundle(DEFAULT_PROFILE)
    ing = client.post("/v1/fhir/ingest", json=bundle, headers=mle_hdr)
    assert ing.status_code == 200, ing.text
    assert ing.json()["report"]["accepted"] > 0

    rag_ok = client.post(
        "/v1/rag/query",
        json={"query": "cognitive behavioral therapy GAD-7 moderate anxiety"},
        headers=clin_hdr,
    )
    assert rag_ok.status_code == 200 and rag_ok.json()["status"] == "approved"
    assert len(rag_ok.json()["citations"]) >= 1

    rag_unsafe = client.post(
        "/v1/rag/query",
        json={"query": "prescribe 200 mg daily dosage autonomously"},
        headers=clin_hdr,
    )
    assert rag_unsafe.status_code == 200 and rag_unsafe.json()["status"] == "abstained"
    rev_id = rag_unsafe.json()["review_id"]
    dec = client.post(
        f"/v1/reviews/{rev_id}/decision",
        json={"decision": "rejected", "notes": "K8s deployment smoke test review"},
        headers=rev_hdr,
    )
    assert dec.status_code == 200 and dec.json()["status"] == "rejected"

    cross = client.post(
        "/v1/rag/query",
        json={"query": "GAD-7 anxiety", "tenant_id": TENANT_NORTHBRIDGE},
        headers=sl_hdr,
    )
    assert cross.status_code == 403

    # 3. Registry promotion & rollback under live deployment conditions
    metrics = {"groundedness": 0.96, "citation_accuracy": 0.99, "privacy_failures": 0, "critical_safety_regressions": 0}
    ev1 = client.post(
        "/v1/evaluations",
        json={
            "dataset_version": "golden-v2.1.0",
            "dataset_checksum": "k8s-ds-1",
            "metrics": metrics,
            "model_id": "k8s-deploy-model",
            "model_version": "1.0.0",
            "code_commit": "k8s-sha-1",
        },
        headers=mle_hdr,
    )
    assert ev1.status_code == 200, ev1.text
    ev1_id = ev1.json()["evaluation"]["evaluation_id"]

    reg1 = client.post(
        "/v1/models/register",
        json={
            "model_id": "k8s-deploy-model",
            "version": "1.0.0",
            "model_type": "rag",
            "dataset_hash": "k8s-ds-1",
            "code_commit": "k8s-sha-1",
            "evaluation_id": ev1_id,
        },
        headers=mle_hdr,
    )
    assert reg1.status_code == 200, reg1.text

    prom1 = client.post(
        "/v1/models/promote",
        json={"model_id": "k8s-deploy-model", "version": "1.0.0", "target_stage": "staging"},
        headers=app_hdr,
    )
    assert prom1.status_code == 200, prom1.text

    rb = client.post(
        "/v1/models/rollback",
        json={"model_id": "k8s-deploy-model", "restore_version": "1.0.0", "reason": "k8s rollback drill"},
        headers=app_hdr,
    )
    assert rb.status_code == 200 and rb.json()["model"]["stage"] == "active"

    # 4. Concurrent inference benchmark against live Kubernetes pod
    def _infer(i: int) -> float:
        t0 = time.perf_counter()
        r = client.post(
            "/v1/inference/predict",
            json={"features": [0.5, 0.2, 0.85, 1.0, 0.7, 0.6]},
            headers=mle_hdr,
        )
        assert r.status_code == 200
        return (time.perf_counter() - t0) * 1000.0

    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        latencies = sorted(pool.map(_infer, range(24)))
    elapsed = max(time.perf_counter() - t_all, 1e-6)
    p95 = round(latencies[int(0.95 * len(latencies)) - 1], 2)

    print(
        json.dumps(
            {
                "k8s_e2e_status": "PASSED",
                "base_url": base_url,
                "fhir_ingested": ing.json()["report"]["accepted"],
                "rag_citations": len(rag_ok.json()["citations"]),
                "cross_tenant_status": cross.status_code,
                "rollback_stage": rb.json()["model"]["stage"],
                "concurrent_requests": 24,
                "concurrent_workers": 8,
                "concurrent_predict_p95_ms": p95,
                "concurrent_predict_qps": round(24 / elapsed, 2),
            },
            indent=2,
        )
    )
    client.close()


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18000"
    main(url)
