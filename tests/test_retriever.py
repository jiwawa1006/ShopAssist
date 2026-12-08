import numpy as np

from shopassist.kb_loader import load_kb
from shopassist.retriever import HybridRetriever
from shopassist.tokenizer import setup_jieba
from shopassist.types import Chunk

setup_jieba(user_dict_path="data/store_dict.txt")


class FakeEmbedder:
    def encode(self, texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append([lowered.count("退貨") + lowered.count("退款"), lowered.count("配送") + lowered.count("運費"), 1])
        values = np.asarray(vectors, dtype=float)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        return values / np.maximum(norms, 1e-12)


class BrokenEmbedder:
    def encode(self, texts):
        raise RuntimeError("model unavailable")


def test_fr02_all_modes_return_at_most_k_hits_and_report_scores():
    chunks = load_kb("kb")
    query = "退貨退款要怎麼申請"

    for mode in ("hybrid", "bm25", "dense"):
        result = HybridRetriever(chunks, mode=mode, k=5, embedder=FakeEmbedder()).retrieve(query)
        assert result.mode == mode
        assert len(result.hits) <= 5
        assert all(hit.rank > 0 and hit.fused > 0 for hit in result.hits)
        assert result.hits
    assert all(hit.dense is None for hit in HybridRetriever(chunks, mode="bm25").retrieve(query).hits)


def test_fr02_hybrid_score_is_sum_of_reciprocal_ranks():
    chunks = [
        Chunk("a#s01", "a", "1", "退貨", "退款", "如何辦理退貨退款"),
        Chunk("b#s01", "b", "1", "配送", "運費", "配送與運費說明"),
    ]
    retriever = HybridRetriever(chunks, mode="hybrid", k=2, rrf_c=60, embedder=FakeEmbedder())

    result = retriever.retrieve("退貨退款")
    dense = HybridRetriever(chunks, mode="dense", k=len(chunks), embedder=FakeEmbedder()).retrieve("退貨退款")
    bm25 = HybridRetriever(chunks, mode="bm25", k=len(chunks)).retrieve("退貨退款")
    dense_ranks = {hit.chunk.chunk_id: hit.rank for hit in dense.hits}
    bm25_ranks = {hit.chunk.chunk_id: hit.rank for hit in bm25.hits}
    for hit in result.hits:
        expected = 1 / (60 + dense_ranks[hit.chunk.chunk_id])
        if hit.chunk.chunk_id in bm25_ranks:
            expected += 1 / (60 + bm25_ranks[hit.chunk.chunk_id])
        assert hit.fused == expected


def test_fr02_bm25_returns_no_hits_without_shared_terms():
    chunks = [Chunk("a#s01", "a", "1", "退貨", "政策", "退貨申請與退款方式")]
    result = HybridRetriever(chunks, mode="bm25").retrieve("英文字串xyz")

    assert result.hits == []


def test_fr02_coverage_is_one_when_query_terms_are_present():
    chunks = [
        Chunk("a#s01", "a", "1", "配送", "免運", "宅配配送與免運門檻說明"),
        Chunk("b#s01", "b", "1", "帳號", "登入", "會員登入與密碼重設說明"),
        Chunk("c#s01", "c", "1", "商品", "規格", "商品材質尺寸及保固資訊"),
    ]
    result = HybridRetriever(chunks, mode="bm25").retrieve("配送免運")

    assert result.coverage == 1.0
    assert HybridRetriever(chunks, mode="bm25").retrieve("的 請問 可以").coverage == 0.0


def test_nfr09_embedding_failure_falls_back_to_bm25():
    chunks = [
        Chunk("a#s01", "a", "1", "退貨", "政策", "退貨申請與退款方式"),
        Chunk("b#s01", "b", "1", "帳號", "登入", "會員登入與密碼重設說明"),
        Chunk("c#s01", "c", "1", "商品", "規格", "商品材質尺寸及保固資訊"),
    ]
    retriever = HybridRetriever(chunks, mode="dense", embedder=BrokenEmbedder())

    result = retriever.retrieve("退貨申請")
    assert result.mode == "bm25"
    assert "model unavailable" in result.fallback_reason
    assert result.hits
