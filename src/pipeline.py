"""
End-to-end ranking pipeline.

  load JD + candidates (stream) -> extract features -> semantic similarity
  -> score -> rank -> top-100 with reasoning -> validated submission frame.

Designed to complete the ranking step within the 5-minute CPU / 16 GB budget.
"""
from __future__ import annotations

import time
from typing import List, Optional

import numpy as np
import pandas as pd

try:
    from . import config, data_loader, features, scoring, reasoning
    from .semantic import SemanticScorer
except ImportError:
    import config, data_loader, features, scoring, reasoning
    from semantic import SemanticScorer


def _jd_focus_text(jd: str) -> str:
    """Augment the raw JD with the concrete target so TF-IDF emphasizes the
    real requirements rather than the JD's long narrative prose."""
    focus = (" embeddings retrieval ranking search recommendation system "
             "vector database semantic search information retrieval reranking "
             "python production machine learning nlp llm fine-tuning evaluation "
             "ndcg mrr applied ml product company ")
    return jd + " " + focus * 3


def run(candidates_path: Optional[str] = None,
        jd_path: Optional[str] = None,
        prefer_transformer: bool = False,
        limit: Optional[int] = None,
        verbose: bool = True) -> pd.DataFrame:
    t0 = time.time()
    jd = data_loader.load_job_description(jd_path)

    feats: List[dict] = []
    profile_texts: List[str] = []
    for i, cand in enumerate(data_loader.iter_candidates(candidates_path)):
        if limit and i >= limit:
            break
        f = features.extract(cand)
        feats.append(f)
        profile_texts.append(f["profile_text"])
    if verbose:
        print(f"[pipeline] extracted features for {len(feats):,} candidates "
              f"({time.time()-t0:.1f}s)")

    # Semantic similarity (supporting signal).
    sem = SemanticScorer(prefer_transformer=prefer_transformer)
    semantic = sem.score(_jd_focus_text(jd), profile_texts)
    if verbose:
        print(f"[pipeline] semantic scoring done via '{sem.backend}' "
              f"({time.time()-t0:.1f}s)")

    # Score each candidate.
    rows = []
    for f, s in zip(feats, semantic):
        sc = scoring.score_candidate(f, float(s))
        rows.append({**f, **sc})
    df = pd.DataFrame(rows)

    # Rank: descending score, tie-break by candidate_id ascending (matches the
    # validator's required tie-break rule).
    df = df.sort_values(["final_score", "candidate_id"],
                        ascending=[False, True], kind="mergesort").reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    if verbose:
        print(f"[pipeline] ranking complete ({time.time()-t0:.1f}s)")
    return df


def build_submission(ranked: pd.DataFrame, top_n: int = config.TOP_N) -> pd.DataFrame:
    top = ranked.head(top_n).copy().reset_index(drop=True)

    reasons = []
    for i, row in top.iterrows():
        f = row.to_dict()
        scores = {
            "role_score": row["role_score"], "skill_score": row["skill_score"],
            "system_score": row["system_score"], "semantic_score": row["semantic_score"],
            "experience_score": row["experience_score"],
        }
        reasons.append(reasoning.make_reasoning(f, scores, int(row["rank"])))
    top["reasoning"] = reasons

    # Enforce strictly non-increasing score with candidate_id-ascending ties
    # (defensive: scores are already sorted, this guards float rounding).
    scores = top["final_score"].round(6).to_numpy()
    for i in range(1, len(scores)):
        if scores[i] > scores[i - 1]:
            scores[i] = scores[i - 1]
    top["score"] = scores

    submission = top[["candidate_id", "rank", "score", "reasoning"]].copy()
    submission["rank"] = submission["rank"].astype(int)
    return submission
