"""Embedding providers and content-addressed vector caching."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalized vector per input text."""


class SbertEmbedder:
    """CPU-backed sentence-transformers adapter; model import stays lazy."""

    def __init__(self, name: str = "BAAI/bge-small-zh-v1.5") -> None:
        from sentence_transformers import SentenceTransformer

        self.name = name
        self.model = SentenceTransformer(name, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


class CachedEmbedder:
    """Cache vectors by model name and exact text, independent of file paths."""

    def __init__(self, inner: Embedder, model_name: str, cache_dir: str | Path = ".cache/emb") -> None:
        self.inner = inner
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, text: str) -> Path:
        key = hashlib.sha256(f"{self.model_name}\n{text}".encode("utf-8")).hexdigest()
        return self.cache_dir / f"{key}.npy"

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        paths = [self._path(text) for text in texts]
        vectors: list[np.ndarray | None] = [None] * len(texts)
        missing_by_path: dict[Path, list[int]] = {}
        for index, path in enumerate(paths):
            if path.exists():
                vectors[index] = np.load(path, allow_pickle=False)
            else:
                missing_by_path.setdefault(path, []).append(index)

        if missing_by_path:
            first_indices = [indices[0] for indices in missing_by_path.values()]
            computed = np.asarray(self.inner.encode([texts[i] for i in first_indices]))
            if computed.ndim != 2 or computed.shape[0] != len(first_indices):
                raise ValueError("Embedder returned an invalid matrix shape")
            for (path, indices), vector in zip(missing_by_path.items(), computed, strict=True):
                vector = np.asarray(vector)
                if not np.isfinite(vector).all():
                    raise ValueError("Embedder returned a non-finite vector")
                np.save(path, vector, allow_pickle=False)
                for index in indices:
                    vectors[index] = vector

        result = np.vstack([vector for vector in vectors if vector is not None])
        if not np.isfinite(result).all():
            raise ValueError("Cached embedding contains non-finite values")
        return result
