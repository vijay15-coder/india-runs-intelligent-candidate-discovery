"""
Semantic similarity between the job description and candidate profile text.

Default backend is TF-IDF + truncated SVD (LSA) cosine similarity: no network,
no GPU, fast on CPU, and fully reproducible inside the sandbox — which is what
the compute constraints require (5 min, 16 GB, CPU only, network off).

An optional sentence-transformers backend is supported for offline experiments
when model weights are already cached locally, but it is never required and the
ranker auto-falls back to TF-IDF if it is unavailable. Semantic similarity is
intentionally a SUPPORTING signal only — the JD warns that pure embedding match
is exactly the trap the dataset is built to punish.
"""
from __future__ import annotations

from typing import List

import numpy as np

try:
    from . import config
except ImportError:
    import config


class SemanticScorer:
    def __init__(self, prefer_transformer: bool = False):
        self.backend = "tfidf"
        self.model = None
        if prefer_transformer:
            self._try_transformer()

    def _try_transformer(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            self.backend = "transformer"
            print("[semantic] using cached transformer backend")
        except Exception as e:
            print(f"[semantic] transformer unavailable ({e}); using TF-IDF")
            self.backend = "tfidf"

    def score(self, job_text: str, profile_texts: List[str]) -> np.ndarray:
        if self.backend == "transformer":
            return self._transformer(job_text, profile_texts)
        return self._tfidf(job_text, profile_texts)

    def _transformer(self, job_text: str, profile_texts: List[str]) -> np.ndarray:
        emb = self.model.encode([job_text] + list(profile_texts),
                                batch_size=256, convert_to_numpy=True,
                                normalize_embeddings=True, show_progress_bar=False)
        job, prof = emb[0], emb[1:]
        sims = prof @ job
        return ((sims + 1.0) / 2.0).astype(np.float32)

    def _tfidf(self, job_text: str, profile_texts: List[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.preprocessing import normalize

        corpus = [job_text] + list(profile_texts)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=40000,
                              sublinear_tf=True, stop_words="english")
        X = vec.fit_transform(corpus)

        n_comp = int(min(128, max(2, min(X.shape) - 1)))
        svd = TruncatedSVD(n_components=n_comp, random_state=config.RANDOM_SEED)
        Z = normalize(svd.fit_transform(X))
        job, prof = Z[0], Z[1:]
        sims = prof @ job
        return ((sims + 1.0) / 2.0).astype(np.float32)
