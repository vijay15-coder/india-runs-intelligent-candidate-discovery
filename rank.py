#!/usr/bin/env python3
"""
Redrob Intelligent Candidate Discovery & Ranking — submission entry point.

Reproduce command (Stage-3 reproduction; CPU only, no network, <= 5 min):

    python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv

Produces a spec-compliant CSV: candidate_id,rank,score,reasoning with exactly
100 rows, ranks 1..100 unique, score non-increasing, ties broken by
candidate_id ascending.
"""
from __future__ import annotations

import argparse
import time

from src import config, pipeline


def main() -> None:
    p = argparse.ArgumentParser(description="Rank top-100 candidates for the JD")
    p.add_argument("--candidates", default=config.DEFAULT_CANDIDATES,
                   help="Path to candidates.jsonl or candidates.jsonl.gz")
    p.add_argument("--jd", default=config.DEFAULT_JD, help="Path to job description")
    p.add_argument("--out", default="submission.csv", help="Output CSV path")
    p.add_argument("--top", type=int, default=config.TOP_N)
    p.add_argument("--limit", type=int, default=None,
                   help="Only process the first N candidates (debug/sandbox)")
    p.add_argument("--transformer", action="store_true",
                   help="Use cached sentence-transformers backend if available")
    args = p.parse_args()

    t0 = time.time()
    ranked = pipeline.run(args.candidates, args.jd,
                          prefer_transformer=args.transformer, limit=args.limit)
    submission = pipeline.build_submission(ranked, top_n=args.top)
    submission.to_csv(args.out, index=False)

    print(f"\nWrote {len(submission)} rows to {args.out} "
          f"in {time.time()-t0:.1f}s (ranking step).")
    print("\nTop 10 preview:")
    for _, r in submission.head(10).iterrows():
        print(f"  {r['rank']:>3}. {r['candidate_id']}  score={r['score']:.4f}")
        print(f"       {r['reasoning']}")


if __name__ == "__main__":
    main()
