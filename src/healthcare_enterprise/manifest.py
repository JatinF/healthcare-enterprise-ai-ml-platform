"""Implementation manifest mapping F01-F20 to source paths, tests, commands, dependencies, and status."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RequirementEntry:
    id: str
    component: str
    source_paths: list[str]
    test_paths: list[str]
    command: str
    dependencies: list[str]
    status: str  # planned | implemented | verified | blocked
    notes: str = ""


MANIFEST: list[RequirementEntry] = [
    RequirementEntry(
        id="F01",
        component="AI gateway",
        source_paths=["src/healthcare_enterprise/gateway.py", "proto/inference.proto"],
        test_paths=["tests/test_gateway.py"],
        command="pytest tests/test_gateway.py",
        dependencies=["fastapi", "uvicorn", "pydantic", "httpx", "grpcio", "protobuf"],
        status="verified",
        notes="All Section 5 REST endpoints, streaming, quotas, idempotency, structured errors, and Protobuf contracts.",
    ),
    RequirementEntry(
        id="F02",
        component="Healthcare ingestion",
        source_paths=["src/healthcare_enterprise/ingestion.py"],
        test_paths=["tests/test_ingestion_and_data.py"],
        command="pytest tests/test_ingestion_and_data.py",
        dependencies=["sqlite3", "pydantic"],
        status="verified",
        notes="FHIR R4 Bundle validation, consent enforcement, deduplication, quarantine, and replay.",
    ),
    RequirementEntry(
        id="F03",
        component="Data generator",
        source_paths=["src/healthcare_enterprise/synthetic_data.py"],
        test_paths=["tests/test_ingestion_and_data.py"],
        command="python -m healthcare_enterprise.cli generate-data",
        dependencies=["stdlib"],
        status="verified",
        notes="Seeded generator for all 12 synthetic FHIR R4 resource types with repeatable SHA-256 checksums.",
    ),
    RequirementEntry(
        id="F04",
        component="Privacy",
        source_paths=["src/healthcare_enterprise/privacy.py", "governance/policies/platform.rego"],
        test_paths=["tests/test_privacy_and_safety.py"],
        command="pytest tests/test_privacy_and_safety.py",
        dependencies=["regex", "presidio-analyzer (optional)"],
        status="verified",
        notes="SYN-PHI/PII detection & redaction, fail-closed external provider transfer blocking, sanitized logs.",
    ),
    RequirementEntry(
        id="F05",
        component="Centralized RAG",
        source_paths=["src/healthcare_enterprise/rag.py", "migrations/001_initial_pgvector.sql"],
        test_paths=["tests/test_rag_and_eval.py"],
        command="pytest tests/test_rag_and_eval.py",
        dependencies=["numpy", "pgvector (optional)"],
        status="verified",
        notes="Sentence chunking, dense+BM25 hybrid retrieval, RRF, reranking, pre-retrieval ACL/consent, citations, abstention.",
    ),
    RequirementEntry(
        id="F06",
        component="Model router",
        source_paths=["src/healthcare_enterprise/model_router.py"],
        test_paths=["tests/test_gateway.py"],
        command="pytest tests/test_gateway.py -k router",
        dependencies=["pydantic"],
        status="verified",
        notes="Local/external adapters, health failover, token budgets, strict PHI-to-external blocking.",
    ),
    RequirementEntry(
        id="F07",
        component="Fine-tuning",
        source_paths=["src/healthcare_enterprise/ml_pipeline.py"],
        test_paths=["tests/test_ml_and_governance.py"],
        command="python -m healthcare_enterprise.cli fine-tune",
        dependencies=["torch", "numpy", "peft (optional GPU)"],
        status="verified",
        notes="CPU PyTorch LoRA smoke test verified; GPU QLoRA profile documented and blocked on CPU-only host.",
    ),
    RequirementEntry(
        id="F08",
        component="Traditional ML",
        source_paths=["src/healthcare_enterprise/ml_pipeline.py"],
        test_paths=["tests/test_ml_and_governance.py"],
        command="python -m healthcare_enterprise.cli train",
        dependencies=["torch", "onnxruntime", "numpy"],
        status="verified",
        notes="Synthetic operational demand classifier, ONNX export, ONNX Runtime parity, and PSI drift check.",
    ),
    RequirementEntry(
        id="F09",
        component="Inference",
        source_paths=["src/healthcare_enterprise/ml_pipeline.py", "infrastructure/docker/Dockerfile.gpu"],
        test_paths=["tests/test_ml_and_governance.py"],
        command="python -m healthcare_enterprise.cli benchmark",
        dependencies=["onnxruntime", "vllm (optional GPU)"],
        status="verified",
        notes="ONNX CPU serving benchmarked; vLLM GPU profile documented for NVIDIA CUDA hosts.",
    ),
    RequirementEntry(
        id="F10",
        component="Evaluation",
        source_paths=["src/healthcare_enterprise/evaluation.py"],
        test_paths=["tests/test_rag_and_eval.py"],
        command="python -m healthcare_enterprise.cli evaluate",
        dependencies=["numpy"],
        status="verified",
        notes="Versioned golden dataset comparing BM25, dense, hybrid RRF, and hybrid rerank against release thresholds.",
    ),
    RequirementEntry(
        id="F11",
        component="Red-team",
        source_paths=["src/healthcare_enterprise/redteam.py", "security/promptfoo/promptfooconfig.yaml"],
        test_paths=["tests/test_privacy_and_safety.py"],
        command="python -m healthcare_enterprise.cli security-test",
        dependencies=["fastapi", "httpx"],
        status="verified",
        notes="Defensive suite testing prompt injection, cross-tenant isolation, PHI exfiltration, unsafe Rx, and unauthorized tools.",
    ),
    RequirementEntry(
        id="F12",
        component="Clinical safety",
        source_paths=["src/healthcare_enterprise/safety.py"],
        test_paths=["tests/test_privacy_and_safety.py"],
        command="pytest tests/test_privacy_and_safety.py",
        dependencies=["stdlib"],
        status="verified",
        notes="Guardrails, abstention, human review state machine (pending/assigned/approved/rejected/expired) with fail-closed TTL.",
    ),
    RequirementEntry(
        id="F13",
        component="Developer platform",
        source_paths=["src/healthcare_enterprise/sdk.py", "examples/python/quickstart.py"],
        test_paths=["tests/test_gateway.py"],
        command="python examples/python/quickstart.py",
        dependencies=["httpx"],
        status="verified",
        notes="Typed Python SDK client, onboarding quickstart example, and CLI.",
    ),
    RequirementEntry(
        id="F14",
        component="MLOps",
        source_paths=["src/healthcare_enterprise/ml_pipeline.py", "ml/model-cards/clinical-rag-synth.md"],
        test_paths=["tests/test_ml_and_governance.py"],
        command="pytest tests/test_ml_and_governance.py",
        dependencies=["sqlite3", "mlflow (optional)"],
        status="verified",
        notes="Model/prompt registry, evaluation gates, role-separated promotion, and rollback.",
    ),
    RequirementEntry(
        id="F15",
        component="Event/task processing",
        source_paths=["src/healthcare_enterprise/jobs.py"],
        test_paths=["tests/test_jobs_and_control.py"],
        command="pytest tests/test_jobs_and_control.py",
        dependencies=["sqlite3", "aiokafka/celery/redis (optional)"],
        status="verified",
        notes="Durable outbox events with opaque payloads, idempotent consumers, bounded retries, and DLQ.",
    ),
    RequirementEntry(
        id="F16",
        component="Data lineage",
        source_paths=["src/healthcare_enterprise/ingestion.py", "data/dataset-cards/synthetic-fhir-r4.md"],
        test_paths=["tests/test_ingestion_and_data.py"],
        command="pytest tests/test_ingestion_and_data.py",
        dependencies=["stdlib", "dvc/openlineage (optional)"],
        status="verified",
        notes="Dataset version tracking, SHA-256 checksums, schema versions, consent metadata, and provenance.",
    ),
    RequirementEntry(
        id="F17",
        component="Java service",
        source_paths=["services/healthcare-workflow-service-java/pom.xml"],
        test_paths=["services/healthcare-workflow-service-java/src/test/java/org/healthcare/workflow/WorkflowControllerTest.java"],
        command="mvn -f services/healthcare-workflow-service-java/pom.xml test",
        dependencies=["java-21", "maven", "spring-boot-3.3"],
        status="blocked",
        notes="Complete Spring Boot 3 / Java 21 service and JUnit tests authored; execution blocked on this host (JDK/Maven not installed).",
    ),
    RequirementEntry(
        id="F18",
        component="Control plane",
        source_paths=["src/healthcare_enterprise/gateway.py", "src/healthcare_enterprise/identity.py"],
        test_paths=["tests/test_jobs_and_control.py"],
        command="pytest tests/test_jobs_and_control.py",
        dependencies=["fastapi", "pyjwt"],
        status="verified",
        notes="RBAC role separation, tenant quotas, emergency kill-switches, usage ledger, and immutable audit log.",
    ),
    RequirementEntry(
        id="F19",
        component="Deployment",
        source_paths=[
            "docker-compose.yml",
            "infrastructure/helm/healthcare-ai/Chart.yaml",
            "infrastructure/terraform/aws-eks/main.tf",
            ".github/workflows/ci.yml",
        ],
        test_paths=["tests/test_contracts_and_artifacts.py"],
        command="helm lint infrastructure/helm/healthcare-ai && terraform -chdir=infrastructure/terraform/aws-eks validate",
        dependencies=["docker", "helm", "terraform"],
        status="blocked",
        notes="Docker Compose, Helm chart, Kind config, Terraform AWS EKS module, and GitHub Actions CI authored; CLI validation blocked on this host (docker/helm/terraform not installed).",
    ),
    RequirementEntry(
        id="F20",
        component="Observability",
        source_paths=[
            "src/healthcare_enterprise/observability.py",
            "observability/grafana/healthcare-ai-dashboard.json",
            "observability/alerts/prometheus-alerts.yaml",
        ],
        test_paths=["tests/test_gateway.py"],
        command="pytest tests/test_gateway.py -k metrics",
        dependencies=["prometheus-client", "opentelemetry-sdk (optional)"],
        status="verified",
        notes="Authenticated Prometheus /metrics endpoint, sanitized trace spans, Grafana dashboard JSON, and alert rules.",
    ),
]


def export_manifest(output_path: str | Path = "governance/implementation_manifest.json") -> dict[str, Any]:
    payload = {
        "schema_version": "1.0",
        "requirements": [asdict(entry) for entry in MANIFEST],
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(export_manifest(), indent=2))
