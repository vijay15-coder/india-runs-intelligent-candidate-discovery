# Intelligent Candidate Discovery & Ranking — Redrob Hackathon

A CPU-only, offline ranking system that finds the **top 100 candidates** for the
Redrob *Senior AI Engineer (Founding Team)* role from a pool of **100,000**
candidates.

The system is built around the single most important insight in the job
description:

> *"The right answer is not finding candidates whose skills section contains the
> most AI keywords. That's a trap we've explicitly built into the dataset."*

So this ranker does **not** trust self-listed skills. It reads what each
candidate actually **did** — the roles they held and the systems they built —
and treats the skills list as a low-trust secondary signal.

---

## Why this beats keyword matching

The provided `sample_submission.csv` is a naive baseline: it ranks *HR Managers*
and *Accountants* who happen to list 8 "AI core skills" at the very top, while
burying real ML engineers at ranks 27, 48, 75, 99. That is the failure mode the
dataset is designed to punish.

Our top 100 instead contains **100% genuine ML/AI practitioner titles**
(Recommendation Systems Engineer, Applied ML Engineer, Search Engineer, NLP
Engineer, …), **zero honeypots**, an average recruiter-response-rate of **0.77**,
and **~5.9 years of applied-ML tenure** — concentrated in India (Pune/Noida and
other Tier-1 cities), exactly as the JD asks.

---

## Architecture

```
candidates.jsonl ─▶ data_loader (stream)
                       │
                       ▼
                  features.extract            ← the intelligence layer
                       │   • classify every career role (ML / SWE / non-tech)
                       │   • applied-ML years from real tenure (not claims)
                       │   • system-building evidence (RAG/ranking/retrieval/recsys)
                       │   • TRUST-weighted skills (proficiency×duration×endorsements×assessment)
                       │   • behavioral availability + honeypot consistency checks
                       ▼
   semantic.SemanticScorer (TF-IDF + LSA, CPU, offline)  ── supporting signal only
                       │
                       ▼
                  scoring.score_candidate
                       │   final = blend(role, skill, system, semantic, experience)
                       │           × behavioral_availability_multiplier
                       │           × JD-negative_multipliers (consulting-only, CV/speech, location)
                       │           × honeypot_kill_switch
                       ▼
                  pipeline.rank ─▶ top 100 ─▶ reasoning ─▶ submission.csv
```

### Scoring components (each 0–1, see `src/config.py`)

| Component   | Weight | What it captures |
|-------------|:------:|------------------|
| `role`      | 0.42 | Career-based practitioner signal: titles actually held + applied-ML tenure. **Dominant by design.** |
| `system`    | 0.22 | Evidence of building ranking/retrieval/search/recsys systems — *gated* so noise can't rescue a non-practitioner. |
| `skill`     | 0.18 | Trust-weighted coverage of JD skill groups (retrieval/vector, embeddings/ranking, LLM/NLP, eval, …). |
| `semantic`  | 0.10 | TF-IDF/LSA similarity to the JD. Supporting only — pure semantic match is the trap. |
| `experience`| 0.08 | Closeness to the 5–9 / 6–8 yr band + applied-ML years. |

On top of the blend:
- **Behavioral availability multiplier** (0.60–1.10): an inactive, unresponsive,
  perfect-on-paper candidate is down-weighted (signals doc: "not actually
  available").
- **JD negatives**: consulting-only careers (×0.70), CV/speech/robotics-dominant
  skill mixes (×0.80), outside India without relocation (×0.82), preferred-city
  bonus (×1.05).
- **Keyword-stuffer collapse** (×0.20): non-technical career + no real ML history.
- **Honeypot kill-switch**: internally impossible profiles (career years ≫ stated
  experience, one job longer than the whole career, date/`duration_months`
  contradictions, "expert" skills with 0 months used) are forced to the bottom.

---

## Setup

```bash
pip install -r requirements.txt
```

Only `pandas`, `numpy`, `scikit-learn`, `scipy` are required. No GPU, no network.

Place the candidate pool at `data/candidates.jsonl` (or pass `--candidates`).
A gzipped `candidates.jsonl.gz` is also accepted.

## Reproduce the submission

```bash
python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
```

This is the single command for Stage-3 reproduction. It runs the **ranking step
in ~2–3 minutes on CPU** (well under the 5-minute / 16 GB / no-network budget)
and writes a spec-compliant CSV.

Validate before submitting:

```bash
python data/validate_submission.py submission.csv
# -> "Submission is valid."
```

## Output format

`submission.csv` — exactly 100 rows + header, columns in order:

```
candidate_id,rank,score,reasoning
```

- `rank`: each integer 1–100 exactly once.
- `score`: non-increasing with rank; ties broken by `candidate_id` ascending.
- `reasoning`: 1–2 grounded sentences citing specific profile facts, the JD
  connection, and honest concerns — generated from each candidate's real
  extracted features (no hallucination, varies per row).

## Sandbox demo

```bash
pip install streamlit
streamlit run sandbox_app.py
```

Upload a small JSON/JSONL sample (≤100 candidates) and the app ranks them
end-to-end in seconds — the lightweight reproducibility check required by the
submission spec (Section 10.5).

## Project structure

```
.
├── rank.py                 # entry point (reproduce command)
├── sandbox_app.py          # Streamlit demo for the hosted sandbox
├── requirements.txt
├── submission.csv          # generated top-100 ranking
├── submission_metadata.yaml
├── data/                   # JD, schema, sample, validator (candidates.jsonl goes here)
├── docs/
│   ├── METHODOLOGY.md
│   └── SUBMISSION_GUIDE.md
└── src/
    ├── config.py           # all tunable domain knowledge & weights
    ├── data_loader.py      # streaming JSONL / gz reader
    ├── features.py         # career analysis, skill trust, behavior, honeypots
    ├── semantic.py         # TF-IDF/LSA (transformer optional)
    ├── scoring.py          # component scores + final combination
    ├── reasoning.py        # grounded, varied reasoning strings
    └── pipeline.py         # orchestration + submission builder
```

## Technologies

Python 3.11 · pandas · numpy · scikit-learn (TF-IDF + TruncatedSVD) · Streamlit
(demo only). Optional `sentence-transformers` backend for offline experiments.

See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for the full write-up.
