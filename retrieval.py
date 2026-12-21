"""Hybrid retrieval: BM25 (lexical) + dense (LSA offline default, or sentence-transformers) fused with RRF."""
from __future__ import annotations
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize

_tok = re.compile(r"[a-z0-9]+")


def tokenize(t: str) -> list[str]:
    return [w for w in _tok.findall(t.lower()) if w not in ENGLISH_STOP_WORDS]


class HybridRetriever:
    def __init__(self, dense: str = "lsa", st_model: str = "BAAI/bge-m3", lsa_dim: int = 100, min_support: float = 0.12):
        self.dense_kind, self.st_model, self.lsa_dim, self.min_support = dense, st_model, lsa_dim, min_support

    def fit(self, texts: list[str]) -> "HybridRetriever":
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.tfidf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, stop_words="english")
        X = self.tfidf.fit_transform(texts)
        self.X = X
        if self.dense_kind == "st":
            from sentence_transformers import SentenceTransformer
            self.st = SentenceTransformer(self.st_model)
            self.D = self.st.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        else:
            self.svd = TruncatedSVD(n_components=min(self.lsa_dim, X.shape[1] - 1), random_state=0)
            self.D = normalize(self.svd.fit_transform(X))
        return self

    def _dense_q(self, q: str) -> np.ndarray:
        if self.dense_kind == "st":
            return self.st.encode([q], normalize_embeddings=True)[0]
        return normalize(self.svd.transform(self.tfidf.transform([q])))[0]

    @staticmethod
    def _rank(scores: np.ndarray, allowed: np.ndarray | None, top: int = 50) -> list[int]:
        s = scores.copy()
        if allowed is not None:
            s[~allowed] = -np.inf
        order = np.argsort(-s)[:top]
        return [int(i) for i in order if np.isfinite(s[i])]

    def search(self, query: str, k: int = 5, allowed: np.ndarray | None = None, mode: str = "hybrid") -> dict:
        qt = tokenize(query)
        bm = np.asarray(self.bm25.get_scores(qt)) if qt else np.zeros(self.D.shape[0])
        de = self.D @ self._dense_q(query)
        cos = (self.X @ self.tfidf.transform([query]).T).toarray().ravel()
        masked = cos if allowed is None else np.where(allowed, cos, 0.0)
        support = float(masked.max()) if masked.size else 0.0
        if mode == "bm25":
            ranks = [self._rank(bm, allowed)]
        elif mode == "dense":
            ranks = [self._rank(de, allowed)]
        else:
            ranks = [self._rank(bm, allowed), self._rank(de, allowed)]
        fused: dict[int, float] = {}
        for r in ranks:
            for pos, idx in enumerate(r):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (60 + pos)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        hits = [dict(idx=i, score=fused[i], bm25=float(bm[i]), dense=float(de[i]), tfidf=float(cos[i])) for i in top]
        return dict(hits=hits, support=support, refused=support < self.min_support or not hits)
