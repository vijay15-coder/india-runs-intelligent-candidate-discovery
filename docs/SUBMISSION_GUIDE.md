# Submission Guide

A checklist to take this repo from code to a valid, defensible submission.

## 1. Generate the ranking

```bash
pip install -r requirements.txt
python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
```

Runs the ranking step in ~2–3 min on CPU (limit: 5 min, 16 GB, no GPU/network).

## 2. Validate the format

```bash
python data/validate_submission.py submission.csv
```

Must print `Submission is valid.` The validator enforces:
- header exactly `candidate_id,rank,score,reasoning`
- exactly 100 data rows
- ranks 1–100 each once; unique `candidate_id`s
- `score` non-increasing by rank; equal scores tie-broken by `candidate_id` ascending

Before uploading, **rename** the file to your registered participant ID, e.g.
`team_xxx.csv` (the portal uses the filename stem as your ID).

## 3. Self-audit the top 100

```bash
python audit_top100.py            # honeypot rate, title mix, availability
```

Targets: **0 honeypots** (DQ at >10%), ~100% practitioner titles, high mean
recruiter-response-rate.

## 4. Prepare the GitHub repo

Include (already in this repo):
- `README.md` with the single reproduce command
- full `src/` source (no hidden/manual steps)
- `requirements.txt`
- `submission_metadata.yaml` at the repo root
- `docs/METHODOLOGY.md`

Do **not** commit `data/candidates.jsonl` (large; see `.gitignore`). Document in
the README that it must be placed in `data/`.

## 5. Stand up the sandbox (required)

```bash
pip install streamlit
streamlit run sandbox_app.py
```

Deploy free on **Streamlit Community Cloud** or **HuggingFace Spaces** and put
the public URL in `submission_metadata.yaml` → `sandbox_link`. It must accept a
≤100-candidate sample and produce a ranked CSV within the compute budget.

## 6. Fill in metadata

Edit `submission_metadata.yaml`: team name, contacts, `github_repo`,
`sandbox_link`, compute environment, honest AI-tools declaration, and the
≤200-word methodology summary.

## 7. Submit via the portal

Upload the CSV + metadata. **Three submissions max; the last valid one counts.**
There is no live leaderboard — rely on the local audits above, not trial uploads.

## 8. Be ready to defend it (Stages 3–5)

Know `src/scoring.py` cold: why role is weighted 0.42, why semantic is only 0.10,
how the stuffer collapse and honeypot kill-switch work, and how behavioral
availability modifies the score. The architecture is intentionally transparent
so every choice is explainable in the 30-minute interview.
