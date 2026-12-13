"""Python SDK onboarding quickstart using in-process ASGI transport (no external server required)."""

from __future__ import annotations

import json

import httpx

from healthcare_enterprise.config import PlatformConfig
from healthcare_enterprise.gateway import create_gateway_app
from healthcare_enterprise.identity import TENANT_NORTHBRIDGE
from healthcare_enterprise.sdk import HealthcarePlatformClient
from healthcare_enterprise.store import PlatformStore
from healthcare_enterprise.synthetic_data import DEFAULT_PROFILE, SyntheticFhirGenerator


def main() -> None:
    store = PlatformStore("sqlite:///:memory:")
    app = create_gateway_app(store=store, config=PlatformConfig(database_url="sqlite:///:memory:"))
    transport = httpx.WSGITransport if hasattr(httpx, "WSGITransport") else None
    del transport  # ASGI app uses FastAPI TestClient or live uvicorn; demonstrate against TestClient
    from fastapi.testclient import TestClient

    client = TestClient(app)
    bundle = SyntheticFhirGenerator(TENANT_NORTHBRIDGE, seed=42).generate_bundle(DEFAULT_PROFILE)
    ingest = client.post("/v1/fhir/ingest", json=bundle, headers={"Authorization": "Bearer syn-mleng-northbridge"}).json()
    rag = client.post(
        "/v1/rag/query",
        json={"query": "CBT-I stimulus control sleep restriction protocol"},
        headers={"Authorization": "Bearer syn-clinician-northbridge"},
    ).json()
    print(json.dumps({"ingested": ingest["report"]["accepted"], "rag_status": rag["status"], "citations": len(rag["citations"])}, indent=2))
    store.close()


if __name__ == "__main__":
    main()
