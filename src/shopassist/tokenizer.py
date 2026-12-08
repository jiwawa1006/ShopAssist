"""Traditional-Chinese tokenization helpers used by retrieval and coverage."""

from __future__ import annotations

import re

try:
    import jieba
except ImportError:  # pragma: no cover - used only in a minimal installation
    jieba = None


_PUNCTUATION = re.compile(r"[\s\W_]+", flags=re.UNICODE)
_FALLBACK_TOKEN = re.compile(r"[\u3400-\u9fff]+|[a-zA-Z0-9]+")
STOP_WORDS = {
    "的", "了", "嗎", "呢", "吧", "啊", "是", "在", "有", "和", "與", "或", "請問",
    "請", "我", "你", "您", "可以", "能", "能否", "要", "會", "什麼", "怎麼", "如何",
    "一個", "這個", "那個", "是否", "幾", "想", "問", "請問一下",
}


def setup_jieba(big_dict_path: str | None = None, user_dict_path: str | None = None) -> None:
    """Configure jieba dictionaries when the optional paths are supplied."""
    if jieba is None:
        if big_dict_path or user_dict_path:
            raise RuntimeError("jieba is required to load custom dictionaries")
        return
    if big_dict_path:
        jieba.set_dictionary(big_dict_path)
    if user_dict_path:
        jieba.load_userdict(user_dict_path)


def _fallback_cut(text: str) -> list[str]:
    # Keep unsegmented Han runs as tokens; jieba is preferred for Chinese search.
    return _FALLBACK_TOKEN.findall(text)


def _clean(tokens: list[str]) -> list[str]:
    cleaned = [token.lower().strip() for token in tokens]
    return [token for token in cleaned if token and not _PUNCTUATION.fullmatch(token) and token not in STOP_WORDS]


def tokenize(text: str) -> list[str]:
    """Return search-mode tokens for BM25."""
    if jieba is None:
        return _clean(_fallback_cut(text))
    return _clean(list(jieba.cut_for_search(text)))


def precise_tokens(text: str) -> list[str]:
    """Return precise-mode tokens for lexical coverage calculation."""
    if jieba is None:
        return _clean(_fallback_cut(text))
    return _clean(list(jieba.cut(text)))
