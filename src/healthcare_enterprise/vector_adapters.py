"""Optional Qdrant vector database adapter with strict pre-retrieval tenant & consent filters (Phase 2: item 16)."""

from __future__ import annotations

from typing import Any


class QdrantVectorAdapter:
    """Qdrant vector store adapter; fails explicitly if qdrant-client or server is unavailable."""

    def __init__(self, url: str, collection_name: str = "healthcare_rag_chunks", vector_size: int = 128) -> None:
        try:
            from qdrant_client import QdrantClient  # type: ignore[import-not-found]
            from qdrant_client.http import models as qmodels  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "QdrantVectorAdapter requires 'qdrant-client'. Install with: pip install -e '.[mlops]'"
            ) from exc

        self._qmodels = qmodels
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.client = QdrantClient(url=url, timeout=5.0)
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=self._qmodels.VectorParams(
                    size=self.vector_size,
                    distance=self._qmodels.Distance.COSINE,
                ),
            )

    def upsert_chunk(
        self,
        *,
        point_id: str,
        tenant_id: str,
        doc_id: str,
        doc_version: str,
        consent_status: str,
        acl_roles: list[str],
        text: str,
        embedding: list[float],
    ) -> None:
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                self._qmodels.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload={
                        "tenant_id": tenant_id,
                        "doc_id": doc_id,
                        "doc_version": doc_version,
                        "consent_status": consent_status,
                        "acl_roles": acl_roles,
                        "text": text,
                        "deleted": False,
                    },
                )
            ],
        )

    def search(
        self,
        *,
        tenant_id: str,
        actor_role: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        must_conditions = [
            self._qmodels.FieldCondition(key="tenant_id", match=self._qmodels.MatchValue(value=tenant_id)),
            self._qmodels.FieldCondition(key="consent_status", match=self._qmodels.MatchValue(value="provided")),
            self._qmodels.FieldCondition(key="deleted", match=self._qmodels.MatchValue(value=False)),
        ]
        if actor_role != "admin":
            must_conditions.append(
                self._qmodels.FieldCondition(key="acl_roles", match=self._qmodels.MatchValue(value=actor_role))
            )
        hits = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            query_filter=self._qmodels.Filter(must=must_conditions),
            limit=top_k,
        )
        return [
            {
                "chunk_id": str(h.id),
                "doc_id": str(h.payload.get("doc_id", "")),
                "doc_version": str(h.payload.get("doc_version", "v1")),
                "tenant_id": str(h.payload.get("tenant_id", "")),
                "text": str(h.payload.get("text", "")),
                "dense_score": round(float(h.score), 6),
            }
            for h in hits
        ]
