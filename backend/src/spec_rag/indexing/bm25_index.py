"""BM25 lexical index over the chunks' embed_text (the LexicalIndex adapter)."""

import re
from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from spec_rag.ports import Ranking
from spec_rag.schemas import Chunk, Spec

# Words, optional leading "#" (cause #9), joined by . - / (5.5.1.2, n2-ap, nas/as).
TOKEN_RE = re.compile(r"#?\w+(?:[.\-/]\w+)*")
PART_SEPARATORS = re.compile(r"[-/]")
# fmt: off
STOP_WORDS = frozenset({
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for", "by", "with", "from",
    "as", "into", "than", "then", "is", "are", "was", "were", "be", "been", "being", "it", "its",
    "this", "that", "these", "those", "which", "what", "when", "where", "who", "how", "does",
    "do", "did", "can", "could", "if", "there", "their", "such",
})
# fmt: on


def tokenize(text: str) -> list[str]:
    """Lowercase BM25 tokens: keeps #9, t3510, n2 and 5.5.1.2 whole; '-'/'/' tokens add parts."""
    tokens: list[str] = []
    for token in TOKEN_RE.findall(text.lower()):
        tokens.append(token)
        if PART_SEPARATORS.search(token):
            tokens.extend(part for part in PART_SEPARATORS.split(token) if part)
    return [token for token in tokens if token not in STOP_WORDS]


class BM25Index:
    """BM25Okapi built in memory at startup; spec filtering by masking scores."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._ids = [chunk.chunk_id for chunk in chunks]
        self._specs = np.array([chunk.spec for chunk in chunks])
        corpus = [tokenize(chunk.embed_text) for chunk in chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, k: int, specs: Sequence[Spec] | None = None) -> Ranking:
        """Return up to k (chunk_id, bm25 score) pairs, best first; scores <= 0 are dropped."""
        tokens = tokenize(query)
        if self._bm25 is None or k <= 0 or not tokens:
            return []
        scores = np.asarray(self._bm25.get_scores(tokens), dtype=float)
        if specs is not None:
            scores[~np.isin(self._specs, list(specs))] = -np.inf
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self._ids[i], float(scores[i])) for i in top if scores[i] > 0]
