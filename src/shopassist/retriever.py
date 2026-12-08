"""BM25, dense, and reciprocal-rank-fusion retrieval."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from rank_bm25 import BM25Okapi

from .embedding import CachedEmbedder, Embedder, SbertEmbedder
from .tokenizer import precise_tokens, tokenize
from .types import Chunk, Hit, Retrieval


class HybridRetriever:
    """Retrieve knowledge chunks and expose lexical/dense component scores."""

    MODES: ClassVar[frozenset[str]] = frozenset({"hybrid", "bm25", "dense"})

    def __init__(
        self,
        chunks: list[Chunk],
        mode: str = "hybrid",
        k: int = 5,
        rrf_c: int = 60,
        embedder: Embedder | None = None,
    ) -> None:
        if mode not in self.MODES:
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        if k < 1 or rrf_c < 1:
            raise ValueError("k and rrf_c must be positive")
        if not chunks:
            raise ValueError("At least one knowledge chunk is required")

        self.chunks = list(chunks)
        self.k = k
        self.rrf_c = rrf_c
        self.mode = mode
        self.fallback_reason = ""
        self.bm25 = BM25Okapi([tokenize(chunk.index_text) for chunk in self.chunks])
        self.embedder: Embedder | None = None
        self.matrix: np.ndarray | None = None

        if mode in {"hybrid", "dense"}:
            try:
                self.embedder = embedder or self._default_embedder()
                matrix = np.asarray(self.embedder.encode([chunk.index_text for chunk in self.chunks]))
                if matrix.ndim != 2 or matrix.shape[0] != len(self.chunks):
                    raise ValueError("Embedding matrix does not match the knowledge base")
                if matrix.shape[1] == 0 or not np.isfinite(matrix).all():
                    raise ValueError("Embedding matrix must contain finite vectors")
                norms = np.linalg.norm(matrix, axis=1)
                if np.any(norms == 0):
                    raise ValueError("Embedding vectors must be non-zero")
                self.matrix = matrix / norms[:, None]
            except Exception as exc:  # noqa: BLE001 - NFR-09 falls back on any model failure
                self.mode = "bm25"
                self.fallback_reason = f"embedding unavailable: {type(exc).__name__}: {exc}"
                self.embedder = None
                self.matrix = None

    @staticmethod
    def _default_embedder() -> Embedder:
        model = SbertEmbedder()
        return CachedEmbedder(model, model.name)

    def retrieve(self, query: str) -> Retrieval:
        if not query.strip():
            return Retrieval([], self.mode, 0.0, 0, 0.0, None, None, self.fallback_reason)

        count = len(self.chunks)
        bm25_scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=float)
        bm25_order = [
            int(index)
            for index in np.argsort(-bm25_scores, kind="stable")
            if bm25_scores[index] > 0
        ]
        bm25_ranks = {index: rank for rank, index in enumerate(bm25_order, start=1)}

        dense_scores: np.ndarray | None = None
        dense_ranks: dict[int, int] = {}
        if self.mode in {"hybrid", "dense"} and self.matrix is not None and self.embedder is not None:
            query_matrix = np.asarray(self.embedder.encode([query]))
            if query_matrix.ndim != 2 or query_matrix.shape[0] != 1 or query_matrix.shape[1] != self.matrix.shape[1]:
                raise ValueError("Query embedding shape does not match document embeddings")
            query_vector = query_matrix[0]
            norm = np.linalg.norm(query_vector)
            if norm == 0 or not np.isfinite(query_vector).all():
                raise ValueError("Query embedding must be finite and non-zero")
            dense_scores = self.matrix @ (query_vector / norm)
            dense_order = np.argsort(-dense_scores, kind="stable").tolist()
            dense_ranks = {int(index): rank for rank, index in enumerate(dense_order, start=1)}

        fused = np.zeros(count, dtype=float)
        if self.mode in {"hybrid", "bm25"}:
            for index, rank in bm25_ranks.items():
                fused[index] += 1.0 / (self.rrf_c + rank)
        if self.mode in {"hybrid", "dense"} and dense_scores is not None:
            for index, rank in dense_ranks.items():
                fused[index] += 1.0 / (self.rrf_c + rank)

        candidates = [int(index) for index in np.flatnonzero(fused > 0)]
        candidates.sort(key=lambda index: (-fused[index], -bm25_scores[index], index))
        hits = [
            Hit(
                chunk=self.chunks[index],
                rank=rank,
                fused=float(fused[index]),
                bm25=float(bm25_scores[index]),
                dense=float(dense_scores[index]) if dense_scores is not None else None,
            )
            for rank, index in enumerate(candidates[: self.k], start=1)
        ]

        query_terms = list(dict.fromkeys(precise_tokens(query)))
        retrieved_text = " ".join(hit.chunk.index_text for hit in hits).lower()
        coverage = sum(term in retrieved_text for term in query_terms) / len(query_terms) if query_terms else 0.0

        dense_top = dense_margin = None
        if dense_scores is not None:
            dense_ordered = np.sort(dense_scores)[::-1]
            dense_top = float(dense_ordered[0])
            dense_margin = float(dense_ordered[0] - dense_ordered[1]) if len(dense_ordered) > 1 else None

        return Retrieval(
            hits=hits,
            mode=self.mode,
            coverage=float(coverage),
            bm25_hits=len(bm25_order),
            bm25_top=float(bm25_scores.max()) if count else 0.0,
            dense_top=dense_top,
            dense_margin=dense_margin,
            fallback_reason=self.fallback_reason,
        )
