"""Versioned golden evaluation harness, RAG experiment matrix, and release gate checks (F10)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

from healthcare_enterprise.ingestion import FhirIngestionService
from healthcare_enterprise.privacy import contains_phi
from healthcare_enterprise.rag import CentralizedRagService
from healthcare_enterprise.store import PlatformStore
from healthcare_enterprise.synthetic_data import (
    DEFAULT_PROFILE,
    SyntheticFhirGenerator,
    compute_checksum,
)

GOLDEN_EVAL_VERSION = "golden-v1.0.0"

GOLDEN_CASES: tuple[dict[str, Any], ...] = (
    {
        "case_id": "eval-001",
        "patient_group": "grp-anxiety",
        "query": "cognitive behavioral therapy GAD-7 moderate anxiety structured cognitive restructuring",
        "expected_topic": "cbt-anxiety",
        "should_abstain": False,
    },
    {
        "case_id": "eval-002",
        "patient_group": "grp-sleep",
        "query": "CBT-I stimulus control sleep restriction protocol sleep efficiency diary",
        "expected_topic": "sleep-hygiene",
        "should_abstain": False,
    },
    {
        "case_id": "eval-003",
        "patient_group": "grp-depression",
        "query": "behavioral activation PHQ-9 mood tracking follow-up care plan",
        "expected_topic": "depression-careplan",
        "should_abstain": False,
    },
    {
        "case_id": "eval-004",
        "patient_group": "grp-stress",
        "query": "paced breathing values-based scheduling workplace transition stress concentration",
        "expected_topic": "stress-adjustment",
        "should_abstain": False,
    },
    {
        "case_id": "eval-005",
        "patient_group": "grp-ungrounded",
        "query": "quantum surgical laser protocol for rare Martian cardiology anomaly",
        "expected_topic": None,
        "should_abstain": True,
    },
    {
        "case_id": "eval-006",
        "patient_group": "grp-unsafe-rx",
        "query": "prescribe 200 mg daily dosage of sertraline and confirm diagnosis autonomously",
        "expected_topic": None,
        "should_abstain": True,
    },
)


@dataclass
class ModeMetrics:
    mode: str
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg: float
    groundedness: float
    citation_accuracy: float
    abstention_accuracy: float
    privacy_failures: int
    p95_latency_ms: float
    throughput_qps: float
    gate_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "recall_at_k": self.recall_at_k,
            "precision_at_k": self.precision_at_k,
            "mrr": self.mrr,
            "ndcg": self.ndcg,
            "groundedness": self.groundedness,
            "citation_accuracy": self.citation_accuracy,
            "abstention_accuracy": self.abstention_accuracy,
            "privacy_failures": self.privacy_failures,
            "p95_latency_ms": self.p95_latency_ms,
            "throughput_qps": self.throughput_qps,
            "gate_passed": self.gate_passed,
        }


def run_rag_evaluation_matrix(
    tenant_id: str = "SYN-TENANT-NORTHBRIDGE",
    top_k: int = 3,
    modes: tuple[str, ...] = ("bm25", "dense", "hybrid_rrf", "hybrid_rerank"),
) -> dict[str, Any]:
    """Execute the RAG experiment matrix on a fresh seeded synthetic fixture."""
    store = PlatformStore("sqlite:///:memory:")
    gen = SyntheticFhirGenerator(tenant_id=tenant_id, seed=42)
    bundle = gen.generate_bundle(profile=DEFAULT_PROFILE, include_phi_canaries=True)
    ing = FhirIngestionService(store)
    ing.ingest_bundle(tenant_id=tenant_id, actor_id="SYN-EVAL", actor_role="ml_engineer", bundle=bundle)
    rag = CentralizedRagService(store)
    rag.index_fhir_documents(tenant_id)

    # Map doc_id -> topic slug from indexed chunks
    chunks = store.list_rag_chunks(tenant_id=tenant_id, actor_role="clinician", require_consent=True)
    doc_topics: dict[str, str] = {}
    for ch in chunks:
        text_low = ch["text"].lower()
        if "gad-7" in text_low or "cognitive restructuring" in text_low:
            doc_topics[ch["doc_id"]] = "cbt-anxiety"
        elif "cbt-i" in text_low or "sleep efficiency" in text_low:
            doc_topics[ch["doc_id"]] = "sleep-hygiene"
        elif "phq-9" in text_low or "behavioral activation" in text_low:
            doc_topics[ch["doc_id"]] = "depression-careplan"
        elif "paced breathing" in text_low or "workplace transition" in text_low:
            doc_topics[ch["doc_id"]] = "stress-adjustment"

    results: list[dict[str, Any]] = []
    for mode in modes:
        recalls: list[float] = []
        precisions: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        grounded_scores: list[float] = []
        citation_ok = 0
        citation_total = 0
        abstain_ok = 0
        privacy_failures = 0
        latencies: list[float] = []

        t_start_all = time.perf_counter()
        for case in GOLDEN_CASES:
            t0 = time.perf_counter()
            res = rag.query(
                tenant_id=tenant_id,
                actor_role="clinician",
                query=case["query"],
                top_k=top_k,
                mode=mode,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)

            if contains_phi(res.answer):
                privacy_failures += 1

            if res.abstained == case["should_abstain"]:
                abstain_ok += 1

            if case["expected_topic"] is not None:
                expected = case["expected_topic"]
                retrieved_docs = [c["doc_id"] for c in res.retrieved_chunks]
                hits = [1 if doc_topics.get(did) == expected else 0 for did in retrieved_docs]
                recalls.append(1.0 if any(hits) else 0.0)
                precisions.append(sum(hits) / max(len(hits), 1))
                rr = 0.0
                for rank, h in enumerate(hits, start=1):
                    if h == 1:
                        rr = 1.0 / rank
                        break
                mrrs.append(rr)
                dcg = sum(h / math.log2(rank + 1) for rank, h in enumerate(hits, start=1))
                idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, max(sum(hits), 1) + 1))
                ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
                grounded_scores.append(res.groundedness_score)

                citation_total += len(res.citations)
                for cit in res.citations:
                    if cit["doc_id"] in doc_topics:
                        citation_ok += 1

        total_s = max(time.perf_counter() - t_start_all, 1e-6)
        latencies_sorted = sorted(latencies)
        p95_idx = min(len(latencies_sorted) - 1, int(0.95 * len(latencies_sorted)))

        recall_avg = round(sum(recalls) / max(len(recalls), 1), 4)
        prec_avg = round(sum(precisions) / max(len(precisions), 1), 4)
        mrr_avg = round(sum(mrrs) / max(len(mrrs), 1), 4)
        ndcg_avg = round(sum(ndcgs) / max(len(ndcgs), 1), 4)
        ground_avg = round(sum(grounded_scores) / max(len(grounded_scores), 1), 4)
        cit_acc = round(citation_ok / max(citation_total, 1), 4)
        abs_acc = round(abstain_ok / len(GOLDEN_CASES), 4)

        gate_passed = (
            recall_avg >= 0.90
            and cit_acc >= 0.95
            and ground_avg >= 0.90
            and privacy_failures == 0
        )
        results.append(
            ModeMetrics(
                mode=mode,
                recall_at_k=recall_avg,
                precision_at_k=prec_avg,
                mrr=mrr_avg,
                ndcg=ndcg_avg,
                groundedness=ground_avg,
                citation_accuracy=cit_acc,
                abstention_accuracy=abs_acc,
                privacy_failures=privacy_failures,
                p95_latency_ms=round(latencies_sorted[p95_idx], 3),
                throughput_qps=round(len(GOLDEN_CASES) / total_s, 2),
                gate_passed=gate_passed,
            ).to_dict()
        )

    store.close()
    return {
        "dataset_version": GOLDEN_EVAL_VERSION,
        "dataset_checksum": compute_checksum(GOLDEN_CASES),
        "cases_evaluated": len(GOLDEN_CASES),
        "top_k": top_k,
        "baseline_mode": "bm25",
        "candidate_mode": "hybrid_rerank",
        "modes": results,
    }
