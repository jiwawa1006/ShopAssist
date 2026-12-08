import numpy as np

from shopassist.embedding import CachedEmbedder


class CountingEmbedder:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return np.asarray([[len(text), 1.0] for text in texts], dtype=float)


def test_cached_embedder_deduplicates_and_reuses_vectors(tmp_path):
    first_model = CountingEmbedder()
    first = CachedEmbedder(first_model, "test-model", tmp_path)
    vectors = first.encode(["退貨", "配送", "退貨"])

    assert first_model.calls == [["退貨", "配送"]]
    assert vectors.shape == (3, 2)
    assert np.array_equal(vectors[0], vectors[2])

    second_model = CountingEmbedder()
    second = CachedEmbedder(second_model, "test-model", tmp_path)
    cached = second.encode(["配送", "退貨"])
    assert second_model.calls == []
    assert np.array_equal(cached, vectors[[1, 0]])
