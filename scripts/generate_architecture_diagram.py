"""Generate the authoritative Enterprise Architecture Diagram in Excalidraw, SVG, and PNG formats.

Single source of truth for geometry, palette, borders (implementation evidence), and orthogonal flows.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

CANVAS_W = 2440
CANVAS_H = 1560

PALETTE: dict[str, dict[str, str]] = {
    "blue":   {"fill": "#EFF6FF", "stroke": "#2563EB", "text": "#1E3A8A", "band": "#DBEAFE"},
    "red":    {"fill": "#FEF2F2", "stroke": "#DC2626", "text": "#991B1B", "band": "#FEE2E2"},
    "purple": {"fill": "#F5F3FF", "stroke": "#7C3AED", "text": "#4C1D95", "band": "#EDE9FE"},
    "teal":   {"fill": "#F0FDFA", "stroke": "#0D9488", "text": "#115E59", "band": "#CCFBF1"},
    "orange": {"fill": "#FFF7ED", "stroke": "#EA580C", "text": "#9A3412", "band": "#FFEDD5"},
    "green":  {"fill": "#F0FDF4", "stroke": "#16A34A", "text": "#166534", "band": "#DCFCE7"},
    "gray":   {"fill": "#F8FAFC", "stroke": "#475569", "text": "#1E293B", "band": "#E2E8F0"},
}


@dataclass
class GroupBox:
    id: str
    title: str
    x: int
    y: int
    w: int
    h: int
    color: str
    border: str = "solid"  # solid | dashed | dotted
    subtitle: str = ""


@dataclass
class NodeBox:
    id: str
    label: str
    sublabel: str
    x: int
    y: int
    w: int
    h: int
    color: str
    border: str = "solid"  # solid | dashed | dotted


@dataclass
class Connector:
    id: str
    points: list[tuple[int, int]]
    color: str
    label: str = ""
    label_pos: tuple[int, int] | None = None
    dashed: bool = False


def build_architecture_model() -> tuple[list[GroupBox], list[NodeBox], list[Connector]]:
    groups: list[GroupBox] = [
        GroupBox("L1", "LAYER 1 — APPLICATION & DEVELOPER EXPERIENCE", 40, 118, 1890, 146, "blue", "solid"),
        GroupBox("L2", "LAYER 2 — ENTERPRISE AI GATEWAY & ZERO-TRUST SECURITY BOUNDARY", 40, 294, 1890, 158, "red", "solid", "Claim-Derived Multi-Tenant Isolation"),
        GroupBox("L3", "LAYER 3 — AI/ML EXECUTION PLATFORM & CLINICAL SAFETY", 40, 486, 1890, 212, "purple", "solid"),
        GroupBox("L4", "LAYER 4 — HEALTHCARE DATA, STORAGE & EVENT INFRASTRUCTURE", 40, 734, 1890, 178, "teal", "solid"),
        GroupBox("L5", "LAYER 5 — MLOPS & LLMOPS LIFECYCLE", 40, 948, 1890, 192, "orange", "solid"),
        GroupBox("L6", "LAYER 6 — CLOUD & PLATFORM INFRASTRUCTURE (OPTIONAL PROFILES)", 40, 1174, 1890, 158, "green", "dashed", "Local CPU Core Verified | Optional GPU & AWS EKS Profiles"),
        GroupBox("L7", "LAYER 7 — OBSERVABILITY & GOVERNANCE", 1968, 118, 432, 1214, "gray", "solid"),
    ]

    nodes: list[NodeBox] = []

    def add_row(items: list[tuple[str, str, str, str, str]], x0: int, y0: int, total_w: int, h: int, gap: int = 18) -> None:
        n = len(items)
        w = (total_w - gap * (n - 1)) // n
        for idx, (nid, label, sub, col, bdr) in enumerate(items):
            nodes.append(NodeBox(nid, label, sub, x0 + idx * (w + gap), y0, w, h, col, bdr))

    # Layer 1 (5 nodes)
    add_row(
        [
            ("n_clin_app", "Clinical Knowledge Assistant", "/console UI & Clinician Flows", "blue", "solid"),
            ("n_wf_app", "Healthcare Workflow Apps", "Java 21 Spring Boot Service", "blue", "dashed"),
            ("n_dev_plat", "Developer Self-Service", "Model, Dataset & Eval Catalogs", "blue", "solid"),
            ("n_sdks", "Python & Java SDKs", "Typed Clients (Java: Env-Dep)", "blue", "solid"),
            ("n_clients", "REST & gRPC/Protobuf Clients", "5 .proto Contracts + grpcio", "blue", "solid"),
        ],
        64, 166, 1842, 78, gap=20,
    )

    # Layer 2 (8 nodes)
    add_row(
        [
            ("n_gw", "FastAPI AI Gateway", "REST /v1/*, SSE & gRPC", "blue", "solid"),
            ("n_auth", "OAuth2 / OIDC Auth", "RS256 JWKS, iss/aud/exp", "red", "solid"),
            ("n_rbac", "RBAC & Tenant Isolation", "Claim-Derived Tenancy", "red", "solid"),
            ("n_consent", "Consent Management", "Provided/Withdrawn + Delete", "red", "solid"),
            ("n_phi", "PHI/PII Redaction", "SYN-PHI & Presidio Hook", "red", "solid"),
            ("n_opa", "Policy Enforcement", "OPA Rego & Tool Allowlist", "red", "solid"),
            ("n_rate", "Rate Limits & Idempotency", "Actor+Fingerprint Bound", "blue", "solid"),
            ("n_router", "Model Routing", "Fallback Policy + Failover", "blue", "solid"),
        ],
        64, 348, 1842, 84, gap=14,
    )

    # Layer 3 (2 sub-rows: Top RAG & Inference, Bottom Adapters & Clinical Safety)
    add_row(
        [
            ("n_rag", "Centralized RAG Engine", "Pre-Retrieval Tenant/Consent ACL", "purple", "solid"),
            ("n_embed", "Transformer Embeddings", "BGE/MiniLM (Opt) | Hash Baseline", "purple", "dashed"),
            ("n_hybrid", "Hybrid Search (RRF)", "Dense Cosine + BM25 Lexical", "purple", "solid"),
            ("n_rerank", "Reranking & Citations", "Cross-Encoder (Opt) + Entailment", "purple", "solid"),
            ("n_llm", "LLM Inference", "Local Adapter | Open-Weight/vLLM", "purple", "dashed"),
            ("n_tradml", "Traditional ML Inference", "PyTorch CPU / ONNX Runtime", "purple", "solid"),
        ],
        64, 534, 1842, 68, gap=16,
    )
    add_row(
        [
            ("n_adapters", "Model Provider Adapters", "Fail-Closed External PHI Block", "purple", "solid"),
            ("n_stream", "Streaming & Backpressure", "SSE Tokens, Timeouts, Semaphore", "purple", "solid"),
            ("n_safety", "Clinical Safety Guardrails", "Crisis, Rx, Injection, Citation Check", "red", "solid"),
            ("n_abstain", "Safe Abstention Engine", "Fail-Closed on Unsupported Claims", "red", "solid"),
            ("n_review", "Human-in-the-Loop Review", "pending -> assigned -> approved/expired", "red", "solid"),
        ],
        64, 616, 1842, 66, gap=18,
    )

    # Layer 4 (2 sub-rows of 5 nodes)
    add_row(
        [
            ("n_fhir", "Synthetic FHIR R4 Data", "12 Resource Types (Seeded)", "teal", "solid"),
            ("n_ingest", "Healthcare Ingestion", "Consent Filter, Dedup, Quarantine", "teal", "solid"),
            ("n_schema", "FHIR Schema Validation", "Bundle & Resource Checks", "teal", "solid"),
            ("n_pg", "PostgreSQL & pgvector", "SQLite Core | PG Adapter (Opt)", "teal", "dashed"),
            ("n_qdrant", "Qdrant Vector Store", "Optional Filtered Vector DB", "teal", "dashed"),
        ],
        64, 782, 1842, 54, gap=18,
    )
    add_row(
        [
            ("n_redis", "Redis Cache & Quotas", "Distributed Quotas & Broker", "teal", "dashed"),
            ("n_kafka", "Transactional Outbox / Kafka", "8 Opaque-Ref Domain Topics", "teal", "dashed"),
            ("n_celery", "Celery Workers & DLQ", "Bounded Retries & Idempotency", "teal", "dashed"),
            ("n_dvc", "Dataset Versioning (DVC)", "dvc.yaml + SHA-256 Checksums", "teal", "solid"),
            ("n_lineage", "Data Lineage (OpenLineage)", "v2 RunEvent Provenance", "teal", "solid"),
        ],
        64, 846, 1842, 54, gap=18,
    )

    # Layer 5 (2 sub-rows: Training/Registry + Evaluation/Deployment)
    add_row(
        [
            ("n_train", "ML Training Pipelines", "Operational Demand + Parity", "orange", "solid"),
            ("n_hf", "HF Transformers & LoRA", "SFT Splits + Unit CPU Smoke", "orange", "dashed"),
            ("n_qlora", "GPU QLoRA Fine-Tuning", "bitsandbytes + TRL (CUDA Req)", "orange", "dashed"),
            ("n_mlflow", "MLflow Tracking", "Experiments & Artifacts (Opt)", "orange", "dashed"),
            ("n_reg", "Model & Prompt Registry", "Tenant-Aware, Immutable SHA-256", "orange", "solid"),
        ],
        64, 996, 1842, 60, gap=18,
    )
    add_row(
        [
            ("n_eval", "Golden Dataset Evaluation", "360 Cases (120 Dev / 240 Test)", "orange", "solid"),
            ("n_redteam", "Automated AI Red-Teaming", "104 Adversarial Cases + Promptfoo", "red", "solid"),
            ("n_gates", "Model Promotion Gates", "Fail-Closed + Independent Approver", "orange", "solid"),
            ("n_canary", "Canary Deployment", "Progressive Rollout (Planned)", "orange", "dotted"),
            ("n_rollback", "Model Rollback & Kill-Switch", "Atomic Stage Transition + 503", "orange", "solid"),
        ],
        64, 1068, 1842, 58, gap=18,
    )

    # Layer 6 (7 nodes)
    add_row(
        [
            ("n_docker", "Docker Compose", "core / mlops / obs / gpu", "green", "dashed"),
            ("n_k8s", "Kubernetes & Kind", "Local Cluster & NetworkPolicy", "green", "dashed"),
            ("n_helm", "Helm & Argo CD", "Charts & GitOps Delivery", "green", "dashed"),
            ("n_nodes", "CPU & GPU Node Pools", "CPU Verified | NVIDIA CUDA Opt", "green", "dashed"),
            ("n_ci", "GitHub Actions CI", "Gates, pip-audit & CycloneDX SBOM", "green", "solid"),
            ("n_aws", "AWS Cloud & Amazon EKS", "Terraform IaC (No Auto-Apply)", "green", "dashed"),
            ("n_s3kms", "Amazon S3, ECR, IAM & KMS", "KMS CMK Encryption at Rest", "green", "dashed"),
        ],
        64, 1226, 1842, 84, gap=14,
    )

    # Layer 7 — Cross-cutting right rail (10 stacked cards)
    l7_items = [
        ("n_otel", "OpenTelemetry Tracing", "Sanitized Request Spans", "gray", "dashed"),
        ("n_prom", "Prometheus Metrics", "Authenticated /metrics Export", "gray", "solid"),
        ("n_graf", "Grafana Dashboards", "Ops, Latency & Safety Alerts", "gray", "dashed"),
        ("n_drift", "Model Drift Monitoring", "PSI Drift & Online/Batch Parity", "gray", "solid"),
        ("n_perf", "Performance Monitoring", "p95 Latency & QPS Benchmarks", "gray", "solid"),
        ("n_cost", "Cost & Usage Telemetry", "Per-Tenant Token & USD Ledger", "gray", "solid"),
        ("n_audit", "Immutable Audit Logging", "Redacted Correlation Evidence", "gray", "solid"),
        ("n_sec", "Healthcare Security Controls", "Zero-Trust, No PHI in Logs", "red", "solid"),
        ("n_hipaa", "HIPAA-Aligned Safeguards", "Control Map (Not Certified)", "gray", "solid"),
        ("n_soc2", "SOC 2 & NIST AI RMF", "Control Map & Risk Register", "gray", "solid"),
    ]
    y_cursor = 176
    for nid, label, sub, col, bdr in l7_items:
        nodes.append(NodeBox(nid, label, sub, 1992, y_cursor, 384, 98, col, bdr))
        y_cursor += 113

    # Helper to look up node geometry for exact zero-overlap arrow attachments
    by_id = {n.id: n for n in nodes}

    def right_mid(nid: str) -> tuple[int, int]:
        n = by_id[nid]
        return (n.x + n.w, n.y + n.h // 2)

    def left_mid(nid: str) -> tuple[int, int]:
        n = by_id[nid]
        return (n.x, n.y + n.h // 2)

    def bot_mid(nid: str) -> tuple[int, int]:
        n = by_id[nid]
        return (n.x + n.w // 2, n.y + n.h)

    def top_mid(nid: str) -> tuple[int, int]:
        n = by_id[nid]
        return (n.x + n.w // 2, n.y)

    # Orthogonal connectors routed strictly in inter-layer gutters (zero box crossings)
    connectors: list[Connector] = [
        # 1. Application -> Auth -> AI Gateway -> Governed AI Services
        Connector("c_app_gw", [bot_mid("n_clin_app"), (bot_mid("n_clin_app")[0], 274), (top_mid("n_gw")[0], 274), top_mid("n_gw")], "#2563EB", "1. App -> Auth -> AI Gateway", (268, 269)),
        Connector("c_gw_rag", [bot_mid("n_gw"), (bot_mid("n_gw")[0], 468), (top_mid("n_rag")[0], 468), top_mid("n_rag")], "#7C3AED", "2. Governed Query -> Hybrid RAG -> Rerank -> LLM", (236, 463)),
        Connector("c_rtr_ml", [bot_mid("n_router"), (bot_mid("n_router")[0], 468), (top_mid("n_tradml")[0], 468), top_mid("n_tradml")], "#7C3AED", "Routed Inference", (1575, 463)),

        # 2. Healthcare Data -> FHIR Validation -> Privacy -> Storage -> RAG Indexing (routed in y=714 gutter)
        Connector("c_fhir_rag", [top_mid("n_fhir"), (top_mid("n_fhir")[0], 714), (bot_mid("n_adapters")[0], 714), (bot_mid("n_adapters")[0], 698)], "#0D9488", "3. FHIR -> Validate -> Privacy -> Storage -> RAG Index", (270, 709)),
        Connector("c_pg_rag", [top_mid("n_pg"), (top_mid("n_pg")[0], 714), (980, 714), (980, 698)], "#0D9488", "Authorized Vector + Lexical Context", (1010, 709)),

        # 3. Unsafe / Unsupported Output -> Abstention -> Human Review (exact box-to-box edges)
        Connector("c_safe_abs", [right_mid("n_safety"), left_mid("n_abstain")], "#DC2626"),
        Connector("c_abs_rev", [right_mid("n_abstain"), left_mid("n_review")], "#DC2626"),

        # 4. Dataset -> Training -> Fine-Tuning -> Evaluation -> Registry -> Approval -> Deployment
        Connector("c_data_mlops", [bot_mid("n_dvc"), (bot_mid("n_dvc")[0], 928), (top_mid("n_train")[0], 928), top_mid("n_train")], "#EA580C", "4. Versioned Dataset -> Train / Fine-Tune -> Eval -> Registry -> Approval Gate", (340, 922)),

        # 5. Approved Model -> Serving routed cleanly via dedicated right gutter (x=1948, zero box crossings)
        Connector("c_gate_deploy", [right_mid("n_rollback"), (1948, right_mid("n_rollback")[1]), (1948, right_mid("n_router")[1]), right_mid("n_router")], "#16A34A", "Approved -> Serving", (1758, 922)),

        # 6. Failed Evaluation -> Blocked Promotion & Regression -> Rollback (routed in y=1154 gutter)
        Connector("c_fail_block", [bot_mid("n_eval"), (bot_mid("n_eval")[0], 1154), (bot_mid("n_gates")[0], 1154), bot_mid("n_gates")], "#DC2626", "5. Failed Eval -> Blocked Promotion | Regression -> Rollback", (360, 1149), dashed=True),
        Connector("c_reg_roll", [right_mid("n_canary"), left_mid("n_rollback")], "#DC2626", "", None, dashed=True),

        # 7. Cross-cutting Observability, Governance & Production Feedback
        Connector("c_obs_l2", [(1930, 370), (1968, 370)], "#475569", "", None, dashed=True),
        Connector("c_obs_l3", [(1930, 592), (1968, 592)], "#475569", "", None, dashed=True),
        Connector("c_obs_l4", [(1930, 825), (1968, 825)], "#475569", "", None, dashed=True),
        Connector("c_obs_l5", [(1968, 1044), (1930, 1044)], "#475569", "", None, dashed=True),
        Connector("c_obs_l6", [(1930, 1265), (1968, 1265)], "#475569", "", None, dashed=True),
    ]

    return groups, nodes, connectors


def _svg_dash(border: str) -> str:
    if border == "dashed":
        return ' stroke-dasharray="10,6"'
    if border == "dotted":
        return ' stroke-dasharray="3,5"'
    return ""


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_svg(groups: list[GroupBox], nodes: list[NodeBox], connectors: list[Connector]) -> str:
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {CANVAS_W} {CANVAS_H}" width="{CANVAS_W}" height="{CANVAS_H}" role="img">',
        "<title>Healthcare Enterprise AI/ML Platform system architecture</title>",
        "<defs>",
        '  <style>',
        '    .title { font-family: "Segoe UI", Inter, -apple-system, sans-serif; font-size: 32px; font-weight: 700; fill: #0F172A; }',
        '    .subtitle { font-family: "Segoe UI", Inter, -apple-system, sans-serif; font-size: 16px; font-weight: 500; fill: #475569; }',
        '    .badge { font-family: "Segoe UI", Inter, -apple-system, sans-serif; font-size: 13px; font-weight: 600; fill: #0F766E; }',
        '    .gtitle { font-family: "Segoe UI", Inter, -apple-system, sans-serif; font-size: 14px; font-weight: 700; letter-spacing: 0.6px; }',
        '    .gsub { font-family: "Segoe UI", Inter, -apple-system, sans-serif; font-size: 12px; font-weight: 600; fill: #64748B; }',
        '    .nlabel { font-family: "Segoe UI", Inter, -apple-system, sans-serif; font-size: 13.5px; font-weight: 700; }',
        '    .nsub { font-family: "Segoe UI", Inter, -apple-system, sans-serif; font-size: 11px; font-weight: 500; fill: #475569; }',
        '    .clabel { font-family: "Segoe UI", Inter, -apple-system, sans-serif; font-size: 11.5px; font-weight: 700; }',
        '    .legtitle { font-family: "Segoe UI", Inter, -apple-system, sans-serif; font-size: 13px; font-weight: 700; fill: #0F172A; }',
        '    .legtext { font-family: "Segoe UI", Inter, -apple-system, sans-serif; font-size: 12px; font-weight: 500; fill: #334155; }',
        '  </style>',
    ]
    for name, hx in [("blue", "#2563EB"), ("purple", "#7C3AED"), ("teal", "#0D9488"), ("orange", "#EA580C"), ("green", "#16A34A"), ("red", "#DC2626"), ("gray", "#475569")]:
        lines.append(
            f'  <marker id="arrow-{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 1 L 10 5 L 0 9 z" fill="{hx}"/></marker>'
        )
    lines.append("</defs>")

    # Background
    lines.append(f'<rect x="0" y="0" width="{CANVAS_W}" height="{CANVAS_H}" fill="#FAFBFD"/>')

    # Header bar
    lines.append(f'<rect x="40" y="20" width="{CANVAS_W - 80}" height="80" rx="12" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>')
    lines.append('<text x="68" y="57" font-family="Segoe UI, Arial, sans-serif" font-size="30" font-weight="700" fill="#0F172A">Healthcare Enterprise AI/ML Platform — System Architecture</text>')
    lines.append('<text x="68" y="84" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="500" fill="#475569">Governed Clinical RAG · Healthcare Interoperability · MLOps · Model Inference · AI Safety</text>')
    lines.append('<rect x="1844" y="38" width="532" height="42" rx="8" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.4"/>')
    lines.append('<text x="2110" y="64" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="600" fill="#0F766E">Synthetic FHIR R4 &amp; Fictional Data Only — Reference Architecture (v0.3.0)</text>')

    # Layer containers
    for g in groups:
        pal = PALETTE[g.color]
        dash = _svg_dash(g.border)
        lines.append(
            f'<rect x="{g.x}" y="{g.y}" width="{g.w}" height="{g.h}" rx="12" '
            f'fill="{pal["fill"]}" stroke="{pal["stroke"]}" stroke-width="2"{dash}/>'
        )
        lines.append(f'<rect x="{g.x + 1}" y="{g.y + 1}" width="{g.w - 2}" height="34" rx="11" fill="{pal["band"]}"/>')
        lines.append(f'<text x="{g.x + 18}" y="{g.y + 23}" class="gtitle" fill="{pal["text"]}">{_esc(g.title)}</text>')
        if g.subtitle:
            lines.append(f'<text x="{g.x + g.w - 18}" y="{g.y + 23}" text-anchor="end" class="gsub">{_esc(g.subtitle)}</text>')

    # Nodes
    for n in nodes:
        pal = PALETTE[n.color]
        dash = _svg_dash(n.border)
        lines.append(
            f'<rect x="{n.x}" y="{n.y}" width="{n.w}" height="{n.h}" rx="8" '
            f'fill="#FFFFFF" stroke="{pal["stroke"]}" stroke-width="1.8"{dash}/>'
        )
        # Left accent bar
        lines.append(f'<rect x="{n.x}" y="{n.y}" width="6" height="{n.h}" rx="3" fill="{pal["stroke"]}"/>')
        cx = n.x + n.w // 2 + 3
        cy1 = n.y + int(n.h * 0.43)
        cy2 = n.y + int(n.h * 0.74)
        lines.append(f'<text x="{cx}" y="{cy1}" text-anchor="middle" class="nlabel" fill="{pal["text"]}">{_esc(n.label)}</text>')
        lines.append(f'<text x="{cx}" y="{cy2}" text-anchor="middle" class="nsub">{_esc(n.sublabel)}</text>')

    # Connectors
    color_to_marker = {
        "#2563EB": "blue",
        "#7C3AED": "purple",
        "#0D9488": "teal",
        "#EA580C": "orange",
        "#16A34A": "green",
        "#DC2626": "red",
        "#475569": "gray",
    }
    for c in connectors:
        pts = " ".join(f"{x},{y}" for x, y in c.points)
        mname = color_to_marker.get(c.color, "gray")
        dash = ' stroke-dasharray="7,5"' if c.dashed else ""
        lines.append(
            f'<polyline points="{pts}" fill="none" stroke="{c.color}" stroke-width="2.4"{dash} '
            f'marker-end="url(#arrow-{mname})"/>'
        )
        if c.label and c.label_pos:
            lx, ly = c.label_pos
            tw = max(120, len(c.label) * 7 + 16)
            lines.append(f'<rect x="{lx - 6}" y="{ly - 14}" width="{tw}" height="20" rx="4" fill="#FAFBFD" fill-opacity="0.92"/>')
            lines.append(f'<text x="{lx}" y="{ly}" class="clabel" fill="{c.color}">{_esc(c.label)}</text>')

    # Compact Legend Band
    ly = 1362
    lines.append(f'<rect x="40" y="{ly}" width="{CANVAS_W - 80}" height="172" rx="12" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>')
    lines.append(f'<text x="64" y="{ly + 30}" class="legtitle">LEGEND — DOMAIN COLORS</text>')
    dom_items = [
        ("blue", "Applications & APIs"),
        ("purple", "AI/ML & Generative AI"),
        ("teal", "Healthcare Data & Storage"),
        ("orange", "MLOps & Model Lifecycle"),
        ("green", "Cloud Infrastructure"),
        ("red", "Security, Privacy & Safety"),
        ("gray", "Observability & Governance"),
    ]
    for idx, (col, txt) in enumerate(dom_items):
        lx = 64 + idx * 326
        pal = PALETTE[col]
        lines.append(f'<rect x="{lx}" y="{ly + 44}" width="22" height="16" rx="4" fill="{pal["fill"]}" stroke="{pal["stroke"]}" stroke-width="2"/>')
        lines.append(f'<text x="{lx + 32}" y="{ly + 57}" class="legtext">{_esc(txt)}</text>')

    lines.append(f'<text x="64" y="{ly + 96}" class="legtitle">IMPLEMENTATION EVIDENCE (BORDER STYLE)</text>')
    ev_items = [
        ("solid", "Solid Border: Implemented & Verified on CPU Core (28 tests, 360-case eval, 104-case red-team)"),
        ("dashed", "Dashed Border: Optional / Environment-Dependent Integration (PG/pgvector, Qdrant, Kafka, Redis, GPU, AWS EKS, Java)"),
        ("dotted", "Dotted Border: Planned / Partially Implemented (Progressive Canary Rollout)"),
    ]
    ex = 64
    for bdr, txt in ev_items:
        dash = _svg_dash(bdr)
        lines.append(f'<rect x="{ex}" y="{ly + 110}" width="34" height="18" rx="4" fill="#FFFFFF" stroke="#334155" stroke-width="2"{dash}/>')
        lines.append(f'<text x="{ex + 44}" y="{ly + 124}" class="legtext">{_esc(txt)}</text>')
        ex += 785 if bdr == "solid" else (895 if bdr == "dashed" else 600)

    lines.append(f'<text x="64" y="{ly + 156}" class="legtext">Arrows: Solid Colored = Primary Request, Data &amp; MLOps Flows  |  Dashed Red = Safety Abstention, Blocked Promotion &amp; Rollback  |  Dashed Gray = Cross-Cutting Telemetry, Audit &amp; Feedback</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def render_excalidraw(groups: list[GroupBox], nodes: list[NodeBox], connectors: list[Connector]) -> dict[str, Any]:
    """Generate a valid Excalidraw v2 JSON document mirroring the exact SVG layout."""
    elements: list[dict[str, Any]] = []
    seed_counter = 100

    def next_seed() -> int:
        nonlocal seed_counter
        seed_counter += 1
        return seed_counter

    def add_rect(eid: str, x: int, y: int, w: int, h: int, stroke: str, bg: str, border: str = "solid", sw: int = 2) -> None:
        elements.append({
            "id": eid,
            "type": "rectangle",
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "angle": 0,
            "strokeColor": stroke,
            "backgroundColor": bg,
            "fillStyle": "solid",
            "strokeWidth": sw,
            "strokeStyle": border,
            "roughness": 0,
            "opacity": 100,
            "groupIds": [],
            "frameId": None,
            "roundness": {"type": 3},
            "seed": next_seed(),
            "version": 1,
            "versionNonce": next_seed(),
            "isDeleted": False,
            "boundElements": None,
            "updated": 1734119800000,
            "link": None,
            "locked": False,
        })

    def add_text(eid: str, x: int, y: int, w: int, h: int, text: str, color: str, font_size: int = 14, align: str = "left") -> None:
        elements.append({
            "id": eid,
            "type": "text",
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "angle": 0,
            "strokeColor": color,
            "backgroundColor": "transparent",
            "fillStyle": "solid",
            "strokeWidth": 1,
            "strokeStyle": "solid",
            "roughness": 0,
            "opacity": 100,
            "groupIds": [],
            "frameId": None,
            "roundness": None,
            "seed": next_seed(),
            "version": 1,
            "versionNonce": next_seed(),
            "isDeleted": False,
            "boundElements": None,
            "updated": 1734119800000,
            "link": None,
            "locked": False,
            "text": text,
            "fontSize": font_size,
            "fontFamily": 2,
            "textAlign": align,
            "verticalAlign": "top",
            "containerId": None,
            "originalText": text,
            "lineHeight": 1.25,
        })

    # Header
    add_rect("hdr_box", 40, 20, CANVAS_W - 80, 80, "#CBD5E1", "#FFFFFF", "solid", 2)
    add_text("hdr_title", 68, 30, 1200, 40, "Healthcare Enterprise AI/ML Platform — System Architecture", "#0F172A", 28)
    add_text("hdr_sub", 68, 68, 1200, 24, "Governed Clinical RAG · Healthcare Interoperability · MLOps · Model Inference · AI Safety", "#475569", 15)

    for g in groups:
        pal = PALETTE[g.color]
        add_rect(f"g_{g.id}", g.x, g.y, g.w, g.h, pal["stroke"], pal["fill"], g.border, 2)
        add_text(f"gt_{g.id}", g.x + 16, g.y + 8, g.w - 32, 22, g.title, pal["text"], 14)

    for n in nodes:
        pal = PALETTE[n.color]
        add_rect(f"n_{n.id}", n.x, n.y, n.w, n.h, pal["stroke"], "#FFFFFF", n.border, 2)
        add_text(f"nt_{n.id}", n.x + 8, n.y + 10, n.w - 16, n.h - 14, f"{n.label}\n{n.sublabel}", pal["text"], 12, "center")

    for c in connectors:
        x0, y0 = c.points[0]
        rel_pts = [[px - x0, py - y0] for px, py in c.points]
        xs = [p[0] for p in rel_pts]
        ys = [p[1] for p in rel_pts]
        elements.append({
            "id": f"arr_{c.id}",
            "type": "arrow",
            "x": x0,
            "y": y0,
            "width": max(1, max(xs) - min(xs)),
            "height": max(1, max(ys) - min(ys)),
            "angle": 0,
            "strokeColor": c.color,
            "backgroundColor": "transparent",
            "fillStyle": "solid",
            "strokeWidth": 2,
            "strokeStyle": "dashed" if c.dashed else "solid",
            "roughness": 0,
            "opacity": 100,
            "groupIds": [],
            "frameId": None,
            "roundness": {"type": 2},
            "seed": next_seed(),
            "version": 1,
            "versionNonce": next_seed(),
            "isDeleted": False,
            "boundElements": None,
            "updated": 1734119800000,
            "link": None,
            "locked": False,
            "points": rel_pts,
            "lastCommittedPoint": None,
            "startBinding": None,
            "endBinding": None,
            "startArrowhead": None,
            "endArrowhead": "arrow",
            "elbowed": True,
        })
        if c.label and c.label_pos:
            lx, ly = c.label_pos
            add_text(f"cl_{c.id}", lx, ly - 12, 420, 18, c.label, c.color, 11)

    # Legend container in Excalidraw
    add_rect("legend_box", 40, 1362, CANVAS_W - 80, 172, "#CBD5E1", "#FFFFFF", "solid", 2)
    add_text(
        "legend_txt",
        64,
        1380,
        CANVAS_W - 128,
        140,
        "LEGEND — Colors: Blue (Apps/APIs) | Purple (AI/ML) | Teal (Healthcare Data) | Orange (MLOps) | Green (Cloud) | Red (Security/Safety) | Gray (Observability/Governance)\n"
        "Implementation Evidence: Solid Border = Implemented & Verified | Dashed Border = Optional / Environment-Dependent | Dotted Border = Planned / Partially Implemented\n"
        "Flows: Solid Colored = Request, Data & MLOps Flows | Dashed Red = Safety Abstention, Blocked Promotion & Rollback | Dashed Gray = Cross-Cutting Telemetry & Audit",
        "#334155",
        13,
    )

    return {
        "type": "excalidraw",
        "version": 2,
        "source": "https://github.com/JatinF/healthcare-enterprise-ai-ml-platform",
        "elements": elements,
        "appState": {
            "gridSize": 20,
            "viewBackgroundColor": "#FAFBFD",
        },
        "files": {},
    }


def main() -> None:
    out_dir = Path("docs/architecture")
    out_dir.mkdir(parents=True, exist_ok=True)

    groups, nodes, connectors = build_architecture_model()

    # 1. Excalidraw JSON
    excalidraw_doc = render_excalidraw(groups, nodes, connectors)
    excalidraw_path = out_dir / "enterprise-architecture.excalidraw"
    excalidraw_path.write_text(json.dumps(excalidraw_doc, indent=2), encoding="utf-8")

    # 2. Vector SVG
    svg_content = render_svg(groups, nodes, connectors)
    svg_path = out_dir / "enterprise-architecture.svg"
    svg_path.write_text(svg_content, encoding="utf-8")

    # 3. High-resolution PNG via PyMuPDF
    png_path = out_dir / "enterprise-architecture.png"
    doc = pymupdf.open(str(svg_path))
    pdf_bytes = doc.convert_to_pdf()
    pdf_doc = pymupdf.open("pdf", pdf_bytes)
    page = pdf_doc[0]
    pix = page.get_pixmap(matrix=pymupdf.Matrix(1.25, 1.25), alpha=False)
    pix.save(str(png_path))
    pdf_doc.close()
    doc.close()

    print(
        json.dumps(
            {
                "excalidraw": str(excalidraw_path),
                "excalidraw_elements": len(excalidraw_doc["elements"]),
                "svg": str(svg_path),
                "png": str(png_path),
                "png_size": [pix.width, pix.height],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
