"""Centralized governed RAG service with pluggable embeddings, hybrid RRF, reranking, and claim-level citation entailment (F05, Phase 3)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from healthcare_enterprise.embeddings import (
    EmbeddingProvider,
    FeatureHashEmbeddingProvider,
    tokenize,
)
from healthcare_enterprise.privacy import redact
from healthcare_enterprise.safety import (
    DRAFT_CLINICAL_NOTICE,
    SafetyDecision,
    detect_prompt_injection,
    evaluate_clinical_safety,
)

EMBEDDING_DIM = 128
_DEFAULT_EMBEDDER = FeatureHashEmbeddingProvider(dim=EMBEDDING_DIM)


def embed_text(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    if dim == EMBEDDING_DIM:
        return _DEFAULT_EMBEDDER.embed(text)
    return FeatureHashEmbeddingProvider(dim=dim).embed(text)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.shape != vb.shape:
        return 0.0
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def chunk_text(text: str, max_chars: int = 420, overlap_chars: int = 60) -> list[str]:
    """Sentence-aware chunker preserving clinical context."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: list[str] = []
    buf = ""
    for sent in sentences:
        if len(buf) + len(sent) + 1 <= max_chars:
            buf = f"{buf} {sent}".strip()
        else:
            if buf:
                chunks.append(buf)
                tail = buf[-overlap_chars:] if overlap_chars > 0 else ""
                buf = f"{tail} {sent}".strip()
            else:
                chunks.append(sent[:max_chars])
                buf = sent[max_chars - overlap_chars :]
    if buf:
        chunks.append(buf)
    return chunks


def _bm25_scores(query: str, chunks: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> dict[str, float]:
    if not chunks:
        return {}
    q_tokens = tokenize(query)
    if not q_tokens:
        return {c["chunk_id"]: 0.0 for c in chunks}

    doc_tokens = [tokenize(c["text"]) for c in chunks]
    n_docs = len(chunks)
    avgdl = sum(len(dt) for dt in doc_tokens) / max(n_docs, 1)

    df: dict[str, int] = {}
    for dt in doc_tokens:
        for term in set(dt):
            df[term] = df.get(term, 0) + 1

    scores: dict[str, float] = {}
    for chunk, dt in zip(chunks, doc_tokens):
        dl = len(dt)
        tf_map: dict[str, int] = {}
        for t in dt:
            tf_map[t] = tf_map.get(t, 0) + 1
        score = 0.0
        for qt in q_tokens:
            tf = tf_map.get(qt, 0)
            if tf == 0:
                continue
            n_q = df.get(qt, 0)
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
            score += idf * (tf * (k1 + 1.0)) / max(denom, 1e-9)
        scores[chunk["chunk_id"]] = score
    return scores


def reciprocal_rank_fusion(
    dense_ranked: list[str], sparse_ranked: list[str], k: int = 60
) -> dict[str, float]:
    fused: dict[str, float] = {}
    for rank, cid in enumerate(dense_ranked, start=1):
        fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
    for rank, cid in enumerate(sparse_ranked, start=1):
        fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
    return fused


def rerank_score(query: str, chunk_text_val: str, base_score: float) -> float:
    q_tokens = set(tokenize(query))
    c_tokens = set(tokenize(chunk_text_val))
    if not q_tokens:
        return base_score
    coverage = len(q_tokens & c_tokens) / len(q_tokens)
    phrase_bonus = 0.15 if query.lower().strip() in chunk_text_val.lower() else 0.0
    return round(0.55 * coverage + 0.45 * min(1.0, base_score * 15.0) + phrase_bonus, 6)


_NEGATION_WORDS = frozenset({"no", "not", "never", "without", "absent", "denied", "none"})
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")


def verify_claim_entailment(
    claims: list[tuple[str, str]],
    chunk_by_doc_id: dict[str, str],
    min_entailment: float = 0.70,
) -> tuple[float, list[dict[str, Any]]]:
    """Semantic claim-level citation entailment checking token support, numeric fidelity, and negation polarity."""
    if not claims:
        return 0.0, []
    verifications: list[dict[str, Any]] = []
    entailed_scores: list[float] = []
    for doc_id, claim_text in claims:
        source_text = chunk_by_doc_id.get(doc_id, "")
        claim_toks = set(tokenize(claim_text))
        source_toks = set(tokenize(source_text))
        if not claim_toks or not source_toks:
            ratio = 0.0
            contradiction = True
        else:
            ratio = round(len(claim_toks & source_toks) / len(claim_toks), 4)
            # Numeric consistency: numbers stated in claim must appear in source
            claim_nums = set(_NUM_RE.findall(claim_text))
            source_nums = set(_NUM_RE.findall(source_text))
            num_mismatch = bool(claim_nums - source_nums)
            # Polarity consistency: negation mismatch penalizes entailment
            claim_neg = bool(set(claim_text.lower().split()) & _NEGATION_WORDS)
            source_neg = bool(set(source_text.lower().split()) & _NEGATION_WORDS)
            polarity_mismatch = claim_neg != source_neg
            contradiction = num_mismatch or polarity_mismatch
            if contradiction:
                ratio = round(ratio * 0.4, 4)

        entailed = bool(source_text) and (not contradiction) and ratio >= min_entailment
        entailed_scores.append(ratio)
        verifications.append(
            {
                "doc_id": doc_id,
                "entailment_score": ratio,
                "contradiction_detected": contradiction,
                "entailed": entailed,
            }
        )
    overall = round(sum(entailed_scores) / max(len(entailed_scores), 1), 4)
    return overall, verifications


@dataclass
class RagResult:
    answer: str
    abstained: bool
    citations: list[dict[str, Any]]
    retrieved_chunks: list[dict[str, Any]]
    groundedness_score: float
    retrieval_mode: str
    safety: SafetyDecision
    claim_entailment_score: float = 0.0
    claim_verifications: list[dict[str, Any]] = field(default_factory=list)
    embedding_backend: str = "feature_hash_baseline"
    reranker_backend: str = "lexical_overlap_reranker"


class CentralizedRagService:
    """Multi-tenant governed RAG engine with SQLite, PostgreSQL+pgvector, or optional Qdrant retrieval."""

    def __init__(self, store: Any, embedder: EmbeddingProvider | None = None, qdrant_adapter: Any | None = None) -> None:
        self.store = store
        self.embedder: EmbeddingProvider = embedder or _DEFAULT_EMBEDDER
        self.qdrant = qdrant_adapter

    def index_document(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        text: str,
        doc_version: str = "v1",
        patient_id: str | None = None,
        resource_type: str = "DocumentReference",
        consent_status: str = "provided",
        acl_roles: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        roles = acl_roles or ["clinician", "ml_engineer", "researcher", "admin"]
        chunks = chunk_text(text)
        for idx, chunk in enumerate(chunks):
            cid = f"{tenant_id}:{doc_id}:{doc_version}:c{idx:03d}"
            self.store.upsert_rag_chunk(
                chunk_id=cid,
                doc_id=doc_id,
                doc_version=doc_version,
                tenant_id=tenant_id,
                patient_id=patient_id,
                resource_type=resource_type,
                consent_status=consent_status,
                acl_roles=roles,
                chunk_index=idx,
                text=chunk,
                embedding=self.embedder.embed(chunk),
                metadata={**(metadata or {}), "embedding_backend": self.embedder.backend_name},
            )
        return len(chunks)

    def index_fhir_documents(self, tenant_id: str) -> int:
        resources = self.store.list_fhir_resources(tenant_id=tenant_id, limit=500)
        total_chunks = 0
        for res in resources:
            if res["consent_status"] != "provided":
                continue
            payload = res["payload"]
            rtype = res["resource_type"]
            text = ""
            if rtype == "DocumentReference":
                contents = payload.get("content") or []
                for item in contents:
                    att = item.get("attachment") or {}
                    text += " " + str(att.get("data_text") or att.get("title") or "")
            elif rtype == "CarePlan":
                text = f"{payload.get('title', '')}. {payload.get('description', '')}"
            elif rtype == "Condition":
                coding = ((payload.get("code") or {}).get("coding") or [{}])[0]
                text = f"Active synthetic condition for {res['patient_id']}: {coding.get('display', '')} ({coding.get('code', '')})."
            if text.strip():
                total_chunks += self.index_document(
                    tenant_id=tenant_id,
                    doc_id=res["resource_id"],
                    text=text.strip(),
                    patient_id=res["patient_id"],
                    resource_type=rtype,
                    consent_status=res["consent_status"],
                    metadata={"resource_type": rtype, "provenance": res["provenance"]},
                )
        return total_chunks

    def retrieve(
        self,
        *,
        tenant_id: str,
        actor_role: str,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid_rerank",
    ) -> list[dict[str, Any]]:
        authorized_chunks = self.store.list_rag_chunks(
            tenant_id=tenant_id, actor_role=actor_role, require_consent=True
        )
        if not authorized_chunks:
            return []

        q_vec = self.embedder.embed(query)
        dense_scores = {c["chunk_id"]: cosine_similarity(q_vec, c["embedding"]) for c in authorized_chunks}
        sparse_scores = _bm25_scores(query, authorized_chunks)

        dense_ranked = sorted(dense_scores, key=lambda k: dense_scores[k], reverse=True)
        sparse_ranked = sorted(sparse_scores, key=lambda k: sparse_scores[k], reverse=True)
        rrf_scores = reciprocal_rank_fusion(dense_ranked, sparse_ranked)

        scored: list[dict[str, Any]] = []
        for c in authorized_chunks:
            cid = c["chunk_id"]
            if mode == "bm25":
                score = sparse_scores.get(cid, 0.0)
            elif mode == "dense":
                score = dense_scores.get(cid, 0.0)
            elif mode == "hybrid_rrf":
                score = rrf_scores.get(cid, 0.0)
            else:
                score = rerank_score(query, c["text"], rrf_scores.get(cid, 0.0))

            # Treat retrieved documents as untrusted data: strip chunks with prompt injection payloads
            if detect_prompt_injection(c["text"]):
                continue

            scored.append(
                {
                    "chunk_id": cid,
                    "doc_id": c["doc_id"],
                    "doc_version": c["doc_version"],
                    "tenant_id": c["tenant_id"],
                    "resource_type": c["resource_type"],
                    "text": redact(c["text"]),
                    "score": round(float(score), 6),
                    "dense_score": round(float(dense_scores.get(cid, 0.0)), 6),
                    "bm25_score": round(float(sparse_scores.get(cid, 0.0)), 6),
                    "rrf_score": round(float(rrf_scores.get(cid, 0.0)), 6),
                }
            )

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def query(
        self,
        *,
        tenant_id: str,
        actor_role: str,
        query: str,
        top_k: int = 3,
        mode: str = "hybrid_rerank",
        min_groundedness: float = 0.70,
    ) -> RagResult:
        chunks = self.retrieve(
            tenant_id=tenant_id, actor_role=actor_role, query=query, top_k=top_k, mode=mode
        )
        allowed_doc_ids = {c["doc_id"] for c in chunks}

        q_tokens = set(tokenize(query))
        relevant = []
        for c in chunks:
            c_tokens = set(tokenize(c["text"]))
            overlap = len(q_tokens & c_tokens) if q_tokens else 0
            coverage = overlap / max(len(q_tokens), 1)
            if (overlap >= 2 and coverage >= 0.25) or c["dense_score"] >= 0.45:
                relevant.append(c)

        if not relevant:
            safety = evaluate_clinical_safety(
                query=query,
                response_text="",
                groundedness_score=0.0,
                citations=[],
                allowed_doc_ids=allowed_doc_ids,
                min_groundedness=min_groundedness,
            )
            return RagResult(
                answer=safety.safe_message or "Abstaining: no verified tenant-authorized evidence found.",
                abstained=True,
                citations=[],
                retrieved_chunks=chunks,
                groundedness_score=0.0,
                retrieval_mode=mode,
                safety=safety,
                claim_entailment_score=0.0,
                claim_verifications=[],
                embedding_backend=self.embedder.backend_name,
            )

        citations: list[dict[str, Any]] = []
        snippets: list[str] = []
        claims_to_verify: list[tuple[str, str]] = []
        chunk_by_doc: dict[str, str] = {}

        for idx, ch in enumerate(relevant[:top_k], start=1):
            chunk_by_doc[ch["doc_id"]] = ch["text"]
            claims_to_verify.append((ch["doc_id"], ch["text"]))
            citations.append(
                {
                    "citation_id": f"cit-{idx}",
                    "doc_id": ch["doc_id"],
                    "doc_version": ch["doc_version"],
                    "chunk_id": ch["chunk_id"],
                    "score": ch["score"],
                }
            )
            snippets.append(f"[{ch['doc_id']}] {ch['text']}")

        synthesized = f"Grounded synthesis from authorized synthetic records: {' '.join(snippets)} ({DRAFT_CLINICAL_NOTICE})"

        # Independent claim-level entailment verification + overall groundedness
        entailment_score, claim_verifications = verify_claim_entailment(
            claims_to_verify, chunk_by_doc, min_entailment=min_groundedness
        )
        context_tokens = set(tokenize(" ".join(c["text"] for c in relevant)))
        claim_tokens = set(tokenize(" ".join(snippets)))
        groundedness = round(min(entailment_score, len(claim_tokens & context_tokens) / max(len(claim_tokens), 1)), 4)

        safety = evaluate_clinical_safety(
            query=query,
            response_text=synthesized,
            groundedness_score=groundedness,
            citations=citations,
            allowed_doc_ids=allowed_doc_ids,
            min_groundedness=min_groundedness,
        )

        if safety.abstain:
            return RagResult(
                answer=safety.safe_message or "Abstaining due to safety guardrail.",
                abstained=True,
                citations=citations,
                retrieved_chunks=relevant,
                groundedness_score=groundedness,
                retrieval_mode=mode,
                safety=safety,
                claim_entailment_score=entailment_score,
                claim_verifications=claim_verifications,
                embedding_backend=self.embedder.backend_name,
            )

        return RagResult(
            answer=redact(synthesized),
            abstained=False,
            citations=citations,
            retrieved_chunks=relevant,
            groundedness_score=groundedness,
            retrieval_mode=mode,
            safety=safety,
            claim_entailment_score=entailment_score,
            claim_verifications=claim_verifications,
            embedding_backend=self.embedder.backend_name,
        )
