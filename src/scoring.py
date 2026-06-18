"""
Component scoring and final ranking score.

Each candidate gets five component scores in [0,1]:

  role        - career-based practitioner signal (titles actually held + tenure)
  skill       - trust-weighted JD skill-group coverage
  system      - evidence of building ranking/retrieval/search/recsys systems,
                GATED so it can't rescue a non-practitioner with random matches
  semantic    - TF-IDF/embedding similarity to the JD (supporting only)
  experience  - closeness to the 5-9 / 6-8 yr band + applied-ML years

These are blended with config.SCORE_WEIGHTS, then adjusted by:
  - a keyword-stuffer collapse (non-technical career + no real ML history),
  - explicit JD negatives (consulting-only, off-target CV/speech, location),
  - a behavioral availability MULTIPLIER, and
  - a honeypot kill-switch (impossible profiles -> ~0).
"""
from __future__ import annotations

import numpy as np

try:
    from . import config
except ImportError:
    import config


def _role_score(f: dict) -> float:
    """Are they actually an ML/IR practitioner, judged by career not keywords?"""
    cls = f["current_class"]
    ml_years = f["ml_years"]
    swe_years = f["swe_years"]

    # Base from current role type.
    base = {"ml": 0.75, "swe": 0.45, "other": 0.25, "nontech": 0.10}[cls]

    # Reward genuine applied-ML tenure (the JD wants 4-5 yrs applied ML).
    ml_component = min(ml_years / config.ML_YEARS_IDEAL, 1.0) * 0.45

    # Some credit for software-engineering depth (can host ML system work).
    swe_component = min(swe_years / 6.0, 1.0) * 0.10

    score = 0.45 * base + ml_component + swe_component
    return float(min(score, 1.0))


def _skill_score(f: dict) -> float:
    groups = f["group_scores"]
    total_w = sum(s["weight"] for s in config.SKILL_GROUPS.values())
    weighted = sum(config.SKILL_GROUPS[g]["weight"] * groups.get(g, 0.0)
                   for g in config.SKILL_GROUPS) / total_w
    return float(min(weighted, 1.0))


def _system_score(f: dict) -> float:
    """Evidence of building the systems the JD cares about.

    GATING: raw evidence text is noisy in this dataset (non-technical profiles
    sometimes contain stray words like 'search' from SEO). We only let system
    evidence count when the candidate has a genuine practitioner footprint:
    an ML role in history OR trusted ML/retrieval skills. Otherwise it is
    heavily damped, which neutralizes keyword-stuffers while still rescuing
    real 'plain-language Tier-5' builders.
    """
    strong = f["strong_evidence"]
    weak = f["weak_evidence"]
    raw = min(strong / 3.0, 1.0) * 0.7 + min(weak / 4.0, 1.0) * 0.3

    has_ml_history = f["ml_years"] >= 1.0 or f["current_class"] in ("ml", "swe")
    groups = f["group_scores"]
    trusted_ml = max(groups.get("retrieval_vector", 0), groups.get("ranking_embeddings", 0),
                     groups.get("ml_core", 0), groups.get("llm_nlp", 0))
    gate = 1.0 if (has_ml_history or trusted_ml > 0.25) else 0.20
    return float(min(raw * gate, 1.0))


def _experience_score(f: dict) -> float:
    y = f["years_experience"]
    if y < config.EXP_MIN:
        band = max(0.0, y / config.EXP_MIN) * 0.5
    elif config.EXP_IDEAL_LOW <= y <= config.EXP_IDEAL_HIGH:
        band = 1.0
    elif y < config.EXP_IDEAL_LOW:
        band = 0.5 + 0.5 * (y - config.EXP_MIN) / max(config.EXP_IDEAL_LOW - config.EXP_MIN, 1e-6)
    else:
        over = y - config.EXP_IDEAL_HIGH
        span = max(config.EXP_MAX_USEFUL - config.EXP_IDEAL_HIGH, 1e-6)
        band = max(0.45, 1.0 - 0.55 * min(over / span, 1.0))
    ml_depth = min(f["ml_years"] / config.ML_YEARS_IDEAL, 1.0)
    return float(0.6 * band + 0.4 * ml_depth)


def _behavior_multiplier(f: dict) -> float:
    """Availability modifier in BEHAVIOR_MULT_RANGE. An inactive, unresponsive
    candidate is down-weighted regardless of how good they look on paper."""
    b = f["behavior"]
    # recency: full credit if active within ~30d, decaying to ~0 by ~270d.
    recency = max(0.0, 1.0 - (b["days_inactive"] - 30) / 240.0)
    recency = min(1.0, recency)
    components = [
        0.35 * b["recruiter_response_rate"],
        0.25 * recency,
        0.15 * b["interview_completion_rate"],
        0.10 * b["profile_completeness"],
        0.10 * b["open_to_work"],
        0.05 * min(b["verified"] / 3.0, 1.0),
    ]
    raw = sum(components)  # in [0,1]
    lo, hi = config.BEHAVIOR_MULT_RANGE
    return float(lo + (hi - lo) * raw)


def _negative_multiplier(f: dict) -> float:
    mult = 1.0
    # Consulting-only career.
    if f["consulting_only"]:
        mult *= 0.70
    # Off-target (CV/speech/robotics/unrelated) skills dominating with weak ML.
    trusted_ml = max(f["group_scores"].get("retrieval_vector", 0),
                     f["group_scores"].get("ranking_embeddings", 0),
                     f["group_scores"].get("ml_core", 0))
    if f["off_target"] >= 4 and trusted_ml < 0.2:
        mult *= 0.80
    # Location: no visa sponsorship outside India unless willing to relocate.
    if not f["in_india"] and not f["willing_relocate"]:
        mult *= 0.82
    elif f["in_preferred_city"]:
        mult *= 1.05
    return mult


def _stuffer_collapse(f: dict, base: float) -> float:
    """Keyword-stuffer guard: a non-technical career with no real ML history is
    not a fit no matter how many AI keywords are listed."""
    if (f["current_class"] == "nontech" and f["ml_years"] < 1.0
            and _role_score(f) < 0.30):
        return base * 0.20
    return base


def score_candidate(f: dict, semantic: float) -> dict:
    role = _role_score(f)
    skill = _skill_score(f)
    system = _system_score(f)
    experience = _experience_score(f)
    sem = float(semantic)

    w = config.SCORE_WEIGHTS
    base = (w["role"] * role + w["skill"] * skill + w["system"] * system
            + w["semantic"] * sem + w["experience"] * experience)

    base = _stuffer_collapse(f, base)
    base *= _negative_multiplier(f)
    base *= _behavior_multiplier(f)

    # Honeypot kill-switch: impossible profiles are forced to the bottom.
    hp = f["honeypot"]
    if hp >= 1.0:
        final = 0.0
    elif hp >= 0.5:
        final = base * 0.25
    else:
        final = base

    return {
        "role_score": round(role, 4),
        "skill_score": round(skill, 4),
        "system_score": round(system, 4),
        "semantic_score": round(sem, 4),
        "experience_score": round(experience, 4),
        "behavior_mult": round(_behavior_multiplier(f), 4),
        "final_score": float(max(0.0, min(1.0, final))),
    }
