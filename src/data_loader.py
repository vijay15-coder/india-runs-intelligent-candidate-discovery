"""
Streaming loader for the Redrob candidate dataset.

Reads candidates.jsonl (or candidates.jsonl.gz) one record at a time so the
~465 MB / 100k-row pool fits comfortably under the 16 GB memory budget. Each
record follows candidate_schema.json (nested profile / career_history /
education / skills / redrob_signals).
"""
from __future__ import annotations

import gzip
import io
import json
import os
from typing import Iterator, List

try:
    from . import config
except ImportError:
    import config


def _open(path: str) -> io.TextIOBase:
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def iter_candidates(path: str = None) -> Iterator[dict]:
    """Yield candidate dicts from a .jsonl or .jsonl.gz file."""
    path = path or config.DEFAULT_CANDIDATES
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Candidate file not found: {path}\n"
            f"Place candidates.jsonl (or .jsonl.gz) there, or pass --candidates."
        )
    with _open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # Skip malformed lines rather than aborting the whole run.
                continue


def load_all(path: str = None) -> List[dict]:
    return list(iter_candidates(path))


def load_job_description(path: str = None) -> str:
    path = path or config.DEFAULT_JD
    if not os.path.exists(path):
        raise FileNotFoundError(f"Job description not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()
