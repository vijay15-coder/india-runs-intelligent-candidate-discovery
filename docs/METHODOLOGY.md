# Methodology — Intelligent Candidate Discovery & Ranking

## 1. Problem understanding

We rank the **top 100** candidates for one specific role — Redrob's *Senior AI
Engineer (Founding Team)* — out of a **100,000-candidate** pool. Scoring is
NDCG@10 (0.50) + NDCG@50 (0.30) + MAP (0.15) + P@10 (0.05) against a hidden
ground truth, with hard gates: a **>10% honeypot rate in the top 100 is an
automatic disqualification**, and the ranking step must reproduce on **CPU, no
network, ≤16 GB, ≤5 minutes**.

The job description is unusually explicit and is itself the specification. It
states plainly that **keyword matching is a trap**, that the decisive signal is
what a candidate *actually built*, that **plain-language candidates who never
say "RAG" can still be top fits**, and that **behavioral availability must be
weighed**. Our methodology operationalizes each of those statements.

## 2. Data analysis

We profiled all 100,000 records (see `candidate_schema.json`). Key findings:

- **Nested schema**: `profile`, `career_history[]`, `education[]`, `skills[]`
  (each with `proficiency`, `endorsements`, `duration_months`), and 23
  `redrob_signals` behavioral fields.
- **The pool is mostly noise for this role.** The most common current titles are
  *Business Analyst, HR Manager, Mechanical Engineer, Accountant* — each ~5–6k
  candidates. Only **~2,900** have an AI/ML-practitioner title and only **~470**
  also show system-building language in their career history. The JD predicted
  this: *"We're not expecting to find many matches in a 100K pool."*
- **Keyword stuffing is rampant.** Non-technical profiles routinely list 7–9
  "AI core skills." The `sample_submission.csv` baseline is fooled by exactly
  this, ranking an HR Manager #1.
- **Missingness**: `skill_assessment_scores` is often empty; `offer_acceptance_rate`
  and `github_activity_score` use `-1` sentinels; `ai_ml_experience` is implicit
  (must be derived from career tenure).
- **Honeypots** (~80) carry internal contradictions — career tenure far exceeding
  stated experience, a single job longer than the entire career, `duration_months`
  inconsistent with start/end dates, or "expert" skills with 0 months of use.

### Cleaning strategy
Lowercasing/whitespace normalization for all text; numeric coercion with median
fallback; `-1` sentinels treated as "unknown" rather than low values; dates
parsed defensively; malformed JSONL lines skipped. No row is dropped — every
candidate is scored.

## 3. Feature engineering (`src/features.py`)

The core idea: **derive signal from behavior and history, not self-reported
keywords.**

1. **Role classification.** Every `career_history` title is bucketed into
   `ml` / `swe` / `nontech` using JD-aligned patterns. We accumulate real tenure
   per bucket → `ml_years`, `swe_years`, `nontech_months`.
2. **System-building evidence.** Career descriptions, summary, and headline are
   scanned for strong phrases (*recommendation system, learning-to-rank, semantic
   search, retrieval-augmented, embeddings, reranking, fine-tuning*) and weaker
   ML phrases. This is what lets us **rescue plain-language Tier-5 candidates**.
3. **Skill TRUST.** Each listed skill earns trust from
   `0.40·proficiency + 0.40·min(duration/24mo,1) + 0.20·log-scaled endorsements`,
   boosted by a matching verified Redrob assessment, and **discounted ×0.30 when
   it claims expert/advanced mastery with 0 months of use** — a stuffing/honeypot
   tell. JD skill groups are then covered by their best-trusted match.
4. **Behavioral availability.** From the 23 signals we derive response rate,
   recency (days since `last_active`), interview-completion, completeness,
   open-to-work, and verification counts.
5. **Internal consistency.** Career-vs-experience excess, single-job excess,
   date/`duration_months` contradictions, future-dated jobs, education-timeline
   violations, and "expert-with-zero-usage" counts → a `honeypot` score.

## 4. Ranking architecture (`src/scoring.py`)

A transparent, auditable weighted blend — chosen over a black-box learned model
because the ground truth is hidden (no training labels) and Stage-5 requires us
to **defend every design choice**.

```
relevance = 0.42·role + 0.22·system + 0.18·skill + 0.10·semantic + 0.08·experience
final     = relevance
            × behavioral_availability_multiplier      # 0.60 – 1.10
            × negative_multipliers                    # consulting-only, CV/speech, location
            × keyword_stuffer_collapse                # ×0.20 if non-tech career + no ML history
            × honeypot_kill_switch                    # →0 if internally impossible
```

### Why these weights
- **Role dominates (0.42).** The JD's central instruction is to judge by what
  the candidate did. Role + tenure is the hardest signal to game.
- **System evidence is second (0.22) but gated.** Raw phrase-matching is noisy
  (a Marketing Manager's "ranked on the first page of search" is SEO, not IR).
  We multiply system evidence by 0.20 unless the candidate has real ML history
  or trusted ML/retrieval skills — neutralizing false positives while still
  rescuing genuine builders with non-obvious titles.
- **Skills are deliberately demoted (0.18) and trust-weighted**, because the raw
  skills array is the trap surface.
- **Semantic is only 0.10.** Pure embedding similarity is precisely what the JD
  warns against; we keep it as a tie-breaking context signal.

### Behavioral modifier
The signals doc frames availability as a *modifier on top of skill-match*, so we
apply it multiplicatively. A candidate inactive for 6 months with a 5% response
rate is pulled toward 0.60×; an engaged, responsive candidate gets up to 1.10×.

### Anti-gaming and honeypots
The stuffer collapse and honeypot kill-switch are defensive. In practice our
top-100 contains **0 honeypots** with no special-casing, because role-first
scoring naturally avoids impossible non-technical profiles — consistent with the
spec's expectation that *"a good ranking system will naturally avoid them."*

## 5. Scoring methodology / evaluation (`src/config.py`)

Because the competition has no labels, no leaderboard, and no public partition,
we validate **structurally** rather than by metric-chasing:

- **Format**: every run is checked with the official `validate_submission.py`.
- **Honeypot rate** in the top 100 (target 0; DQ at >10).
- **Title-class purity** of the top 100 (should be ~100% practitioner titles).
- **Availability** (mean recruiter-response-rate, recency) of the top 100.
- **Face validity** of the reasoning strings against the source profiles.

The official metrics (NDCG@10/@50, MAP, P@10) reward getting the *hardest* picks
right at the very top, which is why `role` and `system` — the signals most
correlated with true fit and least gameable — carry the most weight.

## 6. Explainability (`src/reasoning.py`)

Each `reasoning` string is assembled from the candidate's **actual** extracted
facts: current title and its class, total vs applied-ML years, concrete
system-building evidence, top trusted skill groups, preferred-location bonus,
and **honest concerns** (low response rate, inactivity, outside-India,
services-only, off-band experience). Wording varies with the candidate's signal
mix, and the concern tone scales with rank — satisfying all six Stage-4 reasoning
checks (specific facts, JD connection, honest concerns, no hallucination,
variation, rank consistency).

## 7. Assumptions

- The `REFERENCE_DATE` (2026-06-18) approximates "today" for recency.
- Title keywords reliably indicate role type at the population level.
- `duration_months` and dates are the source of truth for tenure; large
  contradictions indicate honeypots rather than data-entry slips.
- "AI experience" that is only recent LangChain/OpenAI wrapper work is captured
  indirectly via low `ml_years` and low trusted retrieval/ranking skills.

## 8. Limitations

- Pure-research-without-production and 18-month-no-code disqualifiers are only
  approximated (no explicit "last wrote code" field exists).
- Company prestige / product-vs-services beyond the consulting-firm list is not
  modeled in depth.
- TF-IDF semantics are shallower than a transformer; we accept this for offline
  reproducibility, and its weight is low by design.

## 9. Future improvements

- Cache transformer embeddings (bge-small / e5) **offline**, ship the vectors as
  a pre-computed artifact, and load them at ranking time for richer semantics
  within the same CPU budget.
- A small learning-to-rank model (LightGBM) over these component scores once a
  labeled validation slice exists, with the current weights as a strong prior.
- Company knowledge graph (product vs services, founding year) to sharpen both
  the consulting penalty and honeypot detection.
- Recruiter-facing dashboard: per-candidate score breakdown and shortlist export.
