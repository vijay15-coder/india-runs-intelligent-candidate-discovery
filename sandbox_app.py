"""
Sandbox demo (Streamlit) for the Redrob ranker.

Satisfies the submission spec's sandbox requirement (Section 10.5): upload a
small candidate sample (<=100, JSON list or JSONL) and the app ranks them
end-to-end on CPU in seconds, producing a downloadable spec-compliant CSV.

Run locally:
    pip install streamlit
    streamlit run sandbox_app.py

Deploy free on Streamlit Community Cloud or HuggingFace Spaces and use the
public URL as your `sandbox_link`.
"""
from __future__ import annotations

import io
import json

import pandas as pd
import streamlit as st

from src import data_loader, features, scoring, reasoning, pipeline
from src.semantic import SemanticScorer


def _read_uploaded(file) -> list:
    raw = file.read().decode("utf-8")
    raw = raw.strip()
    if not raw:
        return []
    # Accept either a JSON array or JSONL.
    if raw.lstrip().startswith("["):
        return json.loads(raw)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def main() -> None:
    st.set_page_config(page_title="Redrob Candidate Ranker", layout="wide")
    st.title("Intelligent Candidate Discovery & Ranking")
    st.caption("Role-first ranker for the Senior AI Engineer JD — "
               "keyword stuffing and honeypots are filtered out, not rewarded.")

    jd = data_loader.load_job_description()
    with st.expander("Job description (target role)"):
        st.text(jd[:4000])

    uploaded = st.file_uploader(
        "Upload a candidate sample (JSON array or JSONL, <=100 records)",
        type=["json", "jsonl"])

    use_sample = st.checkbox("Use bundled sample_candidates.json instead", value=not uploaded)

    if not uploaded and not use_sample:
        st.info("Upload a file or tick the sample box to run.")
        return

    if uploaded:
        candidates = _read_uploaded(uploaded)
    else:
        with open("data/sample_candidates.json", encoding="utf-8") as f:
            candidates = json.load(f)

    candidates = candidates[:100]
    st.write(f"Ranking **{len(candidates)}** candidates…")

    feats, texts = [], []
    for c in candidates:
        f = features.extract(c)
        feats.append(f)
        texts.append(f["profile_text"])

    sem = SemanticScorer()
    semantic = sem.score(pipeline._jd_focus_text(jd), texts)

    rows = []
    for f, s in zip(feats, semantic):
        rows.append({**f, **scoring.score_candidate(f, float(s))})
    df = pd.DataFrame(rows).sort_values(
        ["final_score", "candidate_id"], ascending=[False, True]).reset_index(drop=True)
    df["rank"] = range(1, len(df) + 1)

    top_n = min(100, len(df))
    submission = pipeline.build_submission(df, top_n=top_n)

    st.subheader(f"Top {top_n}")
    show = submission.merge(
        df[["candidate_id", "current_title", "role_score", "skill_score",
            "system_score", "honeypot"]], on="candidate_id", how="left")
    st.dataframe(show, use_container_width=True)

    csv = submission.to_csv(index=False).encode("utf-8")
    st.download_button("Download submission.csv", csv,
                       file_name="submission.csv", mime="text/csv")


if __name__ == "__main__":
    main()
